import time
import numpy as np

try:
    from numba import njit, prange
except ImportError:
    njit = lambda *a, **kw: (a[0] if a and callable(a[0]) else (lambda f: f))
    prange = range

# -----------------------------------------------------------------------------------------------------
# Physical & Astronomical Constants (canonical units: km, kg, s, rad)
MU_E, R_E, W_E = 398600.4418, 6378.1366, 7.2921158553e-5          # Earth GM, equatorial radius, spin rate
MU_M, MU_S, W_C = 4902.79981, 132712442099.0, 1.0203759306204136e14  # Moon GM, Sun GM, Solar luminosity / c
J2, J3, C22, S22 = 1.08262668e-3, -2.5326613168e-6, 1.57446037e-6, -9.03803807e-7  # EGM96/2008 harmonics
RHO0, H0 = 1.3e9, 8.5                                                # Exponential atmosphere base density & scale height
D2R = np.pi / 180.0


@njit
def ephem_and_rot_scalar(jd, need_rot, need_moon, need_sun):
    """Scalar @njit Sun & Moon GCRS positions (km) and J2000->ITRS rotation scalars."""
    T = (jd - 2451545.0) / 36525.0
    sx = sy = sz = mx = my = mz = 0.0
    r00 = r01 = r02 = r10 = r11 = r12 = r20 = r21 = r22 = 0.0

    # 1. Precession matrix P = R3(-z) @ R2(theta) @ R3(-zeta) (needed for rotation or MOD->GCRS)
    za = ((2306.2181 * T + 0.30188 * T * T) / 3600.0) * D2R
    zb = ((2306.2181 * T + 1.09468 * T * T) / 3600.0) * D2R
    th = ((2004.3109 * T - 0.42665 * T * T) / 3600.0) * D2R
    cz, sz_a, cZ, sZ, ct, st = np.cos(za), np.sin(za), np.cos(zb), np.sin(zb), np.cos(th), np.sin(th)

    p00, p01, p02 = cZ * ct * cz - sZ * sz_a, cZ * ct * sz_a + sZ * cz, -cZ * st
    p10, p11, p12 = -sZ * ct * cz - cZ * sz_a, -sZ * ct * sz_a + cZ * cz, sZ * st
    p20, p21, p22 = st * cz, st * sz_a, ct

    # 2. Earth-fixed rotation R = R3(GMST) @ P
    if need_rot:
        gmst = (280.46061837 + 360.98564736629 * (jd - 2451545.0) + 0.000387933 * T * T) * D2R
        cg, sg = np.cos(gmst), np.sin(gmst)
        r00, r01, r02 = cg * p00 + sg * p10, cg * p01 + sg * p11, cg * p02 + sg * p12
        r10, r11, r12 = -sg * p00 + cg * p10, -sg * p01 + cg * p11, -sg * p02 + cg * p12
        r20, r21, r22 = p20, p21, p22

    # 3. Sun & Moon GCRS positions (guarded so unused ephemeris trig is skipped)
    if need_moon or need_sun:
        eps = (23.439291 - 0.0130042 * T) * D2R
        ce, se = np.cos(eps), np.sin(eps)
        m_s = (357.5291092 + 35999.05034 * T) * D2R

        if need_sun:
            lam_s = (280.460 + 36000.771 * T) * D2R
            l_s = lam_s + 1.914666471 * D2R * np.sin(m_s) + 0.019994643 * D2R * np.sin(2.0 * m_s)
            r_s = (1.000140612 - 0.016708617 * np.cos(m_s) - 0.000139589 * np.cos(2.0 * m_s)) * 149597870.7
            sxm, sym, szm = r_s * np.cos(l_s), r_s * ce * np.sin(l_s), r_s * se * np.sin(l_s)
            sx = p00 * sxm + p10 * sym + p20 * szm
            sy = p01 * sxm + p11 * sym + p21 * szm
            sz = p02 * sxm + p12 * sym + p22 * szm

        if need_moon:
            l_m = (218.32 + 481267.8813 * T) * D2R
            m_m = (134.96 + 477198.8676 * T) * D2R
            f_m = (93.27 + 483202.0175 * T) * D2R
            d_m = (297.85 + 445267.1115 * T) * D2R
            lon = (l_m + 6.29 * D2R * np.sin(m_m) - 1.27 * D2R * np.sin(m_m - 2.0 * d_m)
                   + 0.66 * D2R * np.sin(2.0 * d_m) + 0.21 * D2R * np.sin(2.0 * m_m)
                   - 0.19 * D2R * np.sin(m_s) - 0.11 * D2R * np.sin(2.0 * f_m))
            lat = (5.13 * D2R * np.sin(f_m) + 0.28 * D2R * np.sin(m_m + f_m)
                   - 0.28 * D2R * np.sin(f_m - m_m) - 0.17 * D2R * np.sin(f_m - 2.0 * d_m))
            par = (0.9508 + 0.0518 * np.cos(m_m) + 0.0095 * np.cos(m_m - 2.0 * d_m)
                   + 0.0078 * np.cos(2.0 * d_m) + 0.0028 * np.cos(2.0 * m_m)) * D2R
            r_m = R_E / np.sin(par)
            cl, sl, cb, sb = np.cos(lon), np.sin(lon), np.cos(lat), np.sin(lat)
            mxm, mym, mzm = r_m * cb * cl, r_m * (ce * cb * sl - se * sb), r_m * (se * cb * sl + ce * sb)
            mx = p00 * mxm + p10 * mym + p20 * mzm
            my = p01 * mxm + p11 * mym + p21 * mzm
            mz = p02 * mxm + p12 * mym + p22 * mzm

    return sx, sy, sz, mx, my, mz, r00, r01, r02, r10, r11, r12, r20, r21, r22


@njit
def accel_scalar(jd, x, y, z, vx, vy, vz, flags, cr, cd, am):
    """Zero-allocation @njit acceleration evaluator using hardware sqrt."""
    r2 = x * x + y * y + z * z
    rn = np.sqrt(r2)
    inv_r3 = 1.0 / (r2 * rn)
    ax, ay, az = -MU_E * x * inv_r3, -MU_E * y * inv_r3, -MU_E * z * inv_r3

    need_rot = flags[0] or flags[1] or flags[2]
    need_moon = flags[3]
    need_sun = flags[4] or flags[5]
    if need_rot or need_moon or need_sun:
        sx, sy, sz, mx, my, mz, r00, r01, r02, r10, r11, r12, r20, r21, r22 = ephem_and_rot_scalar(
            jd, need_rot, need_moon, need_sun
        )

    # 1. Earth non-spherical harmonics in ITRS, rotated back via R^T
    if need_rot:
        xe = r00 * x + r01 * y + r02 * z
        ye = r10 * x + r11 * y + r12 * z
        ze = r20 * x + r21 * y + r22 * z
        aex = aey = aez = 0.0
        r5 = r2 * r2 * rn

        if flags[0]:  # J2
            f = 1.5 * J2 * MU_E * R_E * R_E / r5
            c = 5.0 * (ze * ze / r2) - 1.0
            aex += f * xe * c
            aey += f * ye * c
            aez += f * ze * (c - 2.0)

        if flags[1]:  # J3
            f = 0.5 * MU_E * J3 * (R_E * R_E * R_E) / r5
            cp = ze / rn
            cp2 = cp * cp
            c3 = 5.0 * (7.0 * cp2 * cp - 3.0 * cp) / rn
            aex += f * xe * c3
            aey += f * ye * c3
            aez += f * (35.0 * cp2 * cp2 - 30.0 * cp2 + 3.0)

        if flags[2]:  # J22
            r7 = r5 * r2
            m3 = 3.0 * MU_E * R_E * R_E
            tt = C22 * (xe * xe - ye * ye) + 2.0 * S22 * xe * ye
            aex += m3 * ((2.0 * C22 * xe + 2.0 * S22 * ye) / r5 - 5.0 * xe * tt / r7)
            aey += m3 * ((-2.0 * C22 * ye + 2.0 * S22 * xe) / r5 - 5.0 * ye * tt / r7)
            aez += m3 * (-5.0 * ze * tt / r7)

        ax += r00 * aex + r10 * aey + r20 * aez
        ay += r01 * aex + r11 * aey + r21 * aez
        az += r02 * aex + r12 * aey + r22 * aez

    # 2. Moon third-body gravity (using r2 * sqrt(r2) instead of pow 1.5)
    if need_moon:
        dx, dy, dz = mx - x, my - y, mz - z
        dr2 = dx * dx + dy * dy + dz * dz
        rm2 = mx * mx + my * my + mz * mz
        inv_dr3 = 1.0 / (dr2 * np.sqrt(dr2))
        inv_rm3 = 1.0 / (rm2 * np.sqrt(rm2))
        ax += MU_M * (dx * inv_dr3 - mx * inv_rm3)
        ay += MU_M * (dy * inv_dr3 - my * inv_rm3)
        az += MU_M * (dz * inv_dr3 - mz * inv_rm3)

    # 3. Sun third-body gravity & conical-shadow SRP
    if need_sun:
        sn2 = sx * sx + sy * sy + sz * sz
        sn = np.sqrt(sn2)
        if flags[4]:  # Sun
            dx, dy, dz = sx - x, sy - y, sz - z
            dr2 = dx * dx + dy * dy + dz * dz
            inv_dr3 = 1.0 / (dr2 * np.sqrt(dr2))
            inv_sn3 = 1.0 / (sn2 * sn)
            ax += MU_S * (dx * inv_dr3 - sx * inv_sn3)
            ay += MU_S * (dy * inv_dr3 - sy * inv_sn3)
            az += MU_S * (dz * inv_dr3 - sz * inv_sn3)
        if flags[5]:  # SRP
            cos_th = min(1.0, max(-1.0, (x * sx + y * sy + z * sz) / (rn * sn)))
            if np.arccos(min(1.0, R_E / rn)) + np.arccos(min(1.0, R_E / sn)) > np.arccos(cos_th):
                p_srp = (W_C / sn2) * (cr * am) / sn
                ax -= p_srp * sx
                ay -= p_srp * sy
                az -= p_srp * sz

    # 4. Co-rotating exponential atmospheric drag
    if flags[6]:
        vrx, vry, vrz = vx + W_E * y, vy - W_E * x, vz
        vrn = np.sqrt(vrx * vrx + vry * vry + vrz * vrz)
        fd = -0.5 * RHO0 * np.exp(-(rn - R_E) / H0) * (cd * am) * vrn
        ax += fd * vrx
        ay += fd * vry
        az += fd * vrz

    return ax, ay, az


@njit
def _eval_poly(x, y, z, vx, vy, vz, ax, ay, az, jx, jy, jz, sx, sy, sz, cx, cy, cz, tau):
    """Register-only 5th-order position & 4th-order velocity Taylor polynomial."""
    t2 = tau * tau
    t3 = t2 * tau
    t4 = t2 * t2
    c2, c3, c4, c5 = 0.5 * t2, t3 / 6.0, t4 / 24.0, (t4 * tau) / 120.0
    return (
        x + vx * tau + ax * c2 + jx * c3 + sx * c4 + cx * c5,
        y + vy * tau + ay * c2 + jy * c3 + sy * c4 + cy * c5,
        z + vz * tau + az * c2 + jz * c3 + sz * c4 + cz * c5,
        vx + ax * tau + jx * c2 + sx * c3 + cx * c4,
        vy + ay * tau + jy * c2 + sy * c3 + cy * c4,
        vz + az * tau + jz * c2 + sz * c3 + cz * c4,
    )


@njit(parallel=True)
def _propagate_kernel(epoch_jd, svs, targets, order, flags, cr, cd, am, rtol, atol, h_init):
    """Multi-core parallel @njit adaptive 5th-order Taylor loop across M satellite rows."""
    M, n_t = svs.shape[0], targets.shape[0]
    out = np.empty((M, n_t, 6))

    for m in prange(M):
        x, y, z, vx, vy, vz = svs[m, 0], svs[m, 1], svs[m, 2], svs[m, 3], svs[m, 4], svs[m, 5]
        t, dt = 0.0, h_init

        for k in range(n_t):
            idx = order[k]
            tg = targets[idx]

            while abs(tg - t) > 1e-12:
                rem = tg - t
                h = (1.0 if rem >= 0.0 else -1.0) * min(abs(rem), dt)
                eps = min(2.0, 0.25 * abs(h))
                inv_12e, inv_12e2, inv_2e3 = 1.0 / (12.0 * eps), 1.0 / (12.0 * eps * eps), 1.0 / (2.0 * eps * eps * eps)

                ax, ay, az = accel_scalar(epoch_jd + t / 86400.0, x, y, z, vx, vy, vz, flags, cr, cd, am)
                jx = jy = jz = sx = sy = sz = cx = cy = cz = 0.0

                for _ in range(2):
                    s1 = _eval_poly(x, y, z, vx, vy, vz, ax, ay, az, jx, jy, jz, sx, sy, sz, cx, cy, cz, eps)
                    ap1x, ap1y, ap1z = accel_scalar(epoch_jd + (t + eps) / 86400.0, s1[0], s1[1], s1[2], s1[3], s1[4], s1[5], flags, cr, cd, am)

                    sm1 = _eval_poly(x, y, z, vx, vy, vz, ax, ay, az, jx, jy, jz, sx, sy, sz, cx, cy, cz, -eps)
                    am1x, am1y, am1z = accel_scalar(epoch_jd + (t - eps) / 86400.0, sm1[0], sm1[1], sm1[2], sm1[3], sm1[4], sm1[5], flags, cr, cd, am)

                    s2 = _eval_poly(x, y, z, vx, vy, vz, ax, ay, az, jx, jy, jz, sx, sy, sz, cx, cy, cz, 2.0 * eps)
                    ap2x, ap2y, ap2z = accel_scalar(epoch_jd + (t + 2.0 * eps) / 86400.0, s2[0], s2[1], s2[2], s2[3], s2[4], s2[5], flags, cr, cd, am)

                    sm2 = _eval_poly(x, y, z, vx, vy, vz, ax, ay, az, jx, jy, jz, sx, sy, sz, cx, cy, cz, -2.0 * eps)
                    am2x, am2y, am2z = accel_scalar(epoch_jd + (t - 2.0 * eps) / 86400.0, sm2[0], sm2[1], sm2[2], sm2[3], sm2[4], sm2[5], flags, cr, cd, am)

                    jx = (-ap2x + 8.0 * ap1x - 8.0 * am1x + am2x) * inv_12e
                    jy = (-ap2y + 8.0 * ap1y - 8.0 * am1y + am2y) * inv_12e
                    jz = (-ap2z + 8.0 * ap1z - 8.0 * am1z + am2z) * inv_12e

                    sx = (-ap2x + 16.0 * ap1x - 30.0 * ax + 16.0 * am1x - am2x) * inv_12e2
                    sy = (-ap2y + 16.0 * ap1y - 30.0 * ay + 16.0 * am1y - am2y) * inv_12e2
                    sz = (-ap2z + 16.0 * ap1z - 30.0 * az + 16.0 * am1z - am2z) * inv_12e2

                    cx = (ap2x - 2.0 * ap1x + 2.0 * am1x - am2x) * inv_2e3
                    cy = (ap2y - 2.0 * ap1y + 2.0 * am1y - am2y) * inv_2e3
                    cz = (ap2z - 2.0 * ap1z + 2.0 * am1z - am2z) * inv_2e3

                nx, ny, nz, nvx, nvy, nvz = _eval_poly(x, y, z, vx, vy, vz, ax, ay, az, jx, jy, jz, sx, sy, sz, cx, cy, cz, h)

                ah = abs(h)
                c_pos, c_vel = (ah ** 5) / 120.0, (ah ** 4) / 24.0
                sq = (
                    (cx * c_pos / (atol + rtol * max(abs(x), abs(nx)))) ** 2
                    + (cy * c_pos / (atol + rtol * max(abs(y), abs(ny)))) ** 2
                    + (cz * c_pos / (atol + rtol * max(abs(z), abs(nz)))) ** 2
                    + (cx * c_vel / (atol + rtol * max(abs(vx), abs(nvx)))) ** 2
                    + (cy * c_vel / (atol + rtol * max(abs(vy), abs(nvy)))) ** 2
                    + (cz * c_vel / (atol + rtol * max(abs(vz), abs(nvz)))) ** 2
                )
                err = np.sqrt(sq / 6.0)

                if err <= 1.0 or ah <= 1e-3:
                    x, y, z, vx, vy, vz = nx, ny, nz, nvx, nvy, nvz
                    t += h
                if ah == dt or err > 1.0:
                    dt *= min(2.5, max(0.2, 0.9 * (max(err, 1e-16) ** -0.2)))

            out[m, idx, 0], out[m, idx, 1], out[m, idx, 2] = x, y, z
            out[m, idx, 3], out[m, idx, 4], out[m, idx, 5] = vx, vy, vz

    return out


class TaylorPropagatorFast:
    """Self-contained, multi-core @njit adaptive 5th-order Taylor propagator (row-major)."""

    def __init__(self, cr=1.0, cd=1.0, a_over_m=1e-6):
        self.cr, self.cd, self.am = float(cr), float(cd), float(a_over_m)
        self.active = {"j2", "j3", "j22", "moon", "sun", "srp", "drag"}

    def propagate(self, epoch_jd, sv, target_jds, rtol=1e-10, atol=1e-12, h_init=60.0):
        targets = (np.asarray(target_jds, dtype=np.float64) - float(epoch_jd)) * 86400.0
        order = np.argsort(targets)
        cur = np.asarray(sv, dtype=np.float64)
        single = cur.ndim == 1
        svs = cur[None, :] if single else cur

        flags = np.array([k in self.active for k in ("j2", "j3", "j22", "moon", "sun", "srp", "drag")], dtype=np.bool_)
        out = _propagate_kernel(
            float(epoch_jd), svs, targets, order, flags,
            self.cr, self.cd, self.am, float(rtol), float(atol), float(h_init)
        )
        return out[0] if single else out


def compare_constellation_to_dop853(epoch_jd, svs, target_jds, active=None, cr=1.3, cd=1.0, a_over_m=2.0e-8, h_init=60.0):
    """Benchmark TaylorPropagatorFast against NumericalPropagator's DOP853."""
    import astropy.time
    from NumericalPropagator.propagator import propagator

    svs = np.atleast_2d(np.asarray(svs, dtype=np.float64))
    M = svs.shape[0]
    active = {"j2", "j3", "j22", "moon", "sun", "srp"} if active is None else set(active)

    tp = TaylorPropagatorFast(cr=cr, cd=cd, a_over_m=a_over_m)
    tp.active = active

    # Warm up @njit compilation so timing reflects steady-state execution
    _ = tp.propagate(epoch_jd, svs[:2], target_jds[:2], rtol=1e-10, atol=1e-12, h_init=h_init)

    t0 = time.perf_counter()
    taylor_states = tp.propagate(epoch_jd, svs, target_jds, rtol=1e-10, atol=1e-12, h_init=h_init)
    dt_taylor = (time.perf_counter() - t0) * 1000.0

    epoch = astropy.time.Time(epoch_jd, format="jd", scale="utc")
    dates = astropy.time.Time(target_jds, format="jd", scale="utc")
    dp = propagator(dates.min(), dates.max())
    dp.C_R, dp.C_D, dp.AoverM = cr, cd, a_over_m
    for name, fn in [("j2", dp.addJ2), ("j3", dp.addJ3), ("j22", dp.addJ22),
                     ("moon", dp.addMoon), ("sun", dp.addSun), ("srp", dp.addSRP),
                     ("drag", dp.addAtmosphereExponential)]:
        if name in active:
            fn()

    t0 = time.perf_counter()
    dop_states = np.stack([dp.propagate_sv(epoch, svs[i], dates) for i in range(M)], axis=0)
    dt_dop = (time.perf_counter() - t0) * 1000.0

    pos_err_m = np.linalg.norm(taylor_states[:, :, :3] - dop_states[:, :, :3], axis=2) * 1000.0
    vel_err_ms = np.linalg.norm(taylor_states[:, :, 3:] - dop_states[:, :, 3:], axis=2) * 1000.0

    print(f"Mixed Constellation Comparison ({M} satellites, {len(target_jds)} epochs):")
    print(f"  TaylorFast v2 runtime : {dt_taylor:8.1f} ms ({dt_taylor / M:.2f} ms/sat)")
    print(f"  DOP853 loop runtime   : {dt_dop:8.1f} ms ({dt_dop / M:.2f} ms/sat)")
    print(f"  Speedup vs DOP853     : {dt_dop / dt_taylor:8.2f}x")
    print(f"  Max pos delta (all)   : {np.max(pos_err_m):8.4f} m (mean final: {np.mean(pos_err_m[:, -1]):.4f} m)")
    print(f"  Max vel delta (all)   : {np.max(vel_err_ms):8.6f} m/s (mean final: {np.mean(vel_err_ms[:, -1]):.6f} m/s)")
    return taylor_states, dop_states, pos_err_m


if __name__ == "__main__":
    epoch_jd = 2461390.5
    target_jds = epoch_jd + np.linspace(0.0, 2.0, 97)
    radii = np.array([6778.14] * 5 + [26578.14] * 5 + [42164.14] * 5)
    incs = np.radians([51.6] * 5 + [55.0] * 5 + [0.05] * 5)
    ang = np.tile(np.linspace(0.0, 2.0 * np.pi, 5, endpoint=False), 3)
    v_circ = np.sqrt(MU_E / radii)

    svs = np.column_stack([
        radii * np.cos(ang), radii * np.sin(ang), np.zeros_like(radii),
        -v_circ * np.cos(incs) * np.sin(ang), v_circ * np.cos(incs) * np.cos(ang), v_circ * np.sin(incs),
    ])

    compare_constellation_to_dop853(epoch_jd, svs, target_jds)
