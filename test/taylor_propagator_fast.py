import time
import numpy as np
from numba import njit

# -----------------------------------------------------------------------------------------------------
# Physical & Astronomical Constants (canonical units: km, kg, s, rad)
MU_E, R_E, W_E = 398600.4418, 6378.1366, 7.2921158553e-5          # Earth GM, equatorial radius, spin rate
MU_M, MU_S, W_C = 4902.79981, 132712442099.0, 1.0203759306204136e14  # Moon GM, Sun GM, Solar luminosity / c
J2, J3, C22, S22 = 1.08262668e-3, -2.5326613168e-6, 1.57446037e-6, -9.03803807e-7  # EGM96/2008 harmonics
RHO0, H0 = 1.3e9, 8.5                                                # Exponential atmosphere base density & scale height
D2R = np.pi / 180.0


@njit
def ephem_and_rot_scalar(jd):
    """Scalar @njit Sun & Moon GCRS positions (km) and J2000->ITRS rotation matrix R (3, 3)."""
    T = (jd - 2451545.0) / 36525.0

    # 1. Analytical solar position in Mean Equator of Date (MOD)
    lam_s = (280.460 + 36000.771 * T) * D2R
    m_s = (357.5291092 + 35999.05034 * T) * D2R
    l_s = lam_s + 1.914666471 * D2R * np.sin(m_s) + 0.019994643 * D2R * np.sin(2.0 * m_s)
    r_s = (1.000140612 - 0.016708617 * np.cos(m_s) - 0.000139589 * np.cos(2.0 * m_s)) * 149597870.7
    eps = (23.439291 - 0.0130042 * T) * D2R
    ce, se = np.cos(eps), np.sin(eps)
    sx_m = r_s * np.cos(l_s)
    sy_m = r_s * ce * np.sin(l_s)
    sz_m = r_s * se * np.sin(l_s)

    # 2. Analytical lunar position in MOD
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
    mx_m = r_m * cb * cl
    my_m = r_m * (ce * cb * sl - se * sb)
    mz_m = r_m * (se * cb * sl + ce * sb)

    # 3. IAU J2000 precession angles (zeta, z, theta) + GMST
    za = ((2306.2181 * T + 0.30188 * T * T) / 3600.0) * D2R
    zb = ((2306.2181 * T + 1.09468 * T * T) / 3600.0) * D2R
    th = ((2004.3109 * T - 0.42665 * T * T) / 3600.0) * D2R
    gmst = (280.46061837 + 360.98564736629 * (jd - 2451545.0) + 0.000387933 * T * T) * D2R

    cz, sz = np.cos(za), np.sin(za)
    cZ, sZ = np.cos(zb), np.sin(zb)
    ct, st = np.cos(th), np.sin(th)
    cg, sg = np.cos(gmst), np.sin(gmst)

    # Precession matrix P = R3(-z) @ R2(theta) @ R3(-zeta)
    p00 = cZ * ct * cz - sZ * sz
    p01 = cZ * ct * sz + sZ * cz
    p02 = -cZ * st
    p10 = -sZ * ct * cz - cZ * sz
    p11 = -sZ * ct * sz + cZ * cz
    p12 = sZ * st
    p20 = st * cz
    p21 = st * sz
    p22 = ct

    # Rotate Sun and Moon from MOD back into J2000/GCRS via P^T
    sun = np.array([
        p00 * sx_m + p10 * sy_m + p20 * sz_m,
        p01 * sx_m + p11 * sy_m + p21 * sz_m,
        p02 * sx_m + p12 * sy_m + p22 * sz_m,
    ])
    moon = np.array([
        p00 * mx_m + p10 * my_m + p20 * mz_m,
        p01 * mx_m + p11 * my_m + p21 * mz_m,
        p02 * mx_m + p12 * my_m + p22 * mz_m,
    ])

    # Earth-fixed rotation R = R3(GMST) @ P
    R = np.empty((3, 3))
    R[0, 0] = cg * p00 + sg * p10
    R[0, 1] = cg * p01 + sg * p11
    R[0, 2] = cg * p02 + sg * p12
    R[1, 0] = -sg * p00 + cg * p10
    R[1, 1] = -sg * p01 + cg * p11
    R[1, 2] = -sg * p02 + cg * p12
    R[2, 0] = p20
    R[2, 1] = p21
    R[2, 2] = p22
    return sun, moon, R


@njit
def accel_scalar(jd, x, y, z, vx, vy, vz, flags, cr, cd, am):
    """Zero-allocation @njit acceleration evaluator for a single state at Julian Date jd."""
    r2 = x * x + y * y + z * z
    rn = np.sqrt(r2)
    inv_r3 = 1.0 / (r2 * rn)

    # 1. Central two-body gravity
    ax = -MU_E * x * inv_r3
    ay = -MU_E * y * inv_r3
    az = -MU_E * z * inv_r3

    sun, moon, R = ephem_and_rot_scalar(jd)

    # 2. Earth non-spherical harmonics in ITRS, rotated back via R^T
    if flags[0] or flags[1] or flags[2]:
        xe = R[0, 0] * x + R[0, 1] * y + R[0, 2] * z
        ye = R[1, 0] * x + R[1, 1] * y + R[1, 2] * z
        ze = R[2, 0] * x + R[2, 1] * y + R[2, 2] * z
        aex, aey, aez = 0.0, 0.0, 0.0
        r5 = r2 * r2 * rn

        if flags[0]:  # J2
            f = 1.5 * J2 * MU_E * R_E * R_E / r5
            c = 5.0 * (ze * ze / r2) - 1.0
            aex += f * xe * c
            aey += f * ye * c
            aez += f * ze * (c - 2.0)

        if flags[1]:  # J3
            f = 0.5 * MU_E * J3 * (R_E ** 3) / r5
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

        ax += R[0, 0] * aex + R[1, 0] * aey + R[2, 0] * aez
        ay += R[0, 1] * aex + R[1, 1] * aey + R[2, 1] * aez
        az += R[0, 2] * aex + R[1, 2] * aey + R[2, 2] * aez

    # 3. Moon third-body gravity
    if flags[3]:
        dx, dy, dz = moon[0] - x, moon[1] - y, moon[2] - z
        dr3 = (dx * dx + dy * dy + dz * dz) ** 1.5
        rm3 = (moon[0] * moon[0] + moon[1] * moon[1] + moon[2] * moon[2]) ** 1.5
        ax += MU_M * (dx / dr3 - moon[0] / rm3)
        ay += MU_M * (dy / dr3 - moon[1] / rm3)
        az += MU_M * (dz / dr3 - moon[2] / rm3)

    # 4. Sun third-body gravity & conical-shadow SRP
    if flags[4] or flags[5]:
        sn2 = sun[0] * sun[0] + sun[1] * sun[1] + sun[2] * sun[2]
        sn = np.sqrt(sn2)
        if flags[4]:  # Sun
            dx, dy, dz = sun[0] - x, sun[1] - y, sun[2] - z
            dr3 = (dx * dx + dy * dy + dz * dz) ** 1.5
            sn3 = sn2 * sn
            ax += MU_S * (dx / dr3 - sun[0] / sn3)
            ay += MU_S * (dy / dr3 - sun[1] / sn3)
            az += MU_S * (dz / dr3 - sun[2] / sn3)
        if flags[5]:  # SRP
            cos_th = (x * sun[0] + y * sun[1] + z * sun[2]) / (rn * sn)
            if cos_th > 1.0:
                cos_th = 1.0
            elif cos_th < -1.0:
                cos_th = -1.0
            r_ratio = R_E / rn
            if r_ratio > 1.0:
                r_ratio = 1.0
            s_ratio = R_E / sn
            if s_ratio > 1.0:
                s_ratio = 1.0
            if np.arccos(r_ratio) + np.arccos(s_ratio) > np.arccos(cos_th):
                p_srp = (W_C / sn2) * (cr * am) / sn
                ax -= p_srp * sun[0]
                ay -= p_srp * sun[1]
                az -= p_srp * sun[2]

    # 5. Co-rotating exponential atmospheric drag
    if flags[6]:
        vrx = vx + W_E * y
        vry = vy - W_E * x
        vrz = vz
        vrn = np.sqrt(vrx * vrx + vry * vry + vrz * vrz)
        fd = -0.5 * RHO0 * np.exp(-(rn - R_E) / H0) * (cd * am) * vrn
        ax += fd * vrx
        ay += fd * vry
        az += fd * vrz

    return ax, ay, az


@njit
def _eval_poly(r, v, a, j, s, cr, tau):
    """Evaluate 5th-order position & 4th-order velocity Taylor polynomial at scalar offset tau."""
    t2 = tau * tau
    t3 = t2 * tau
    t4 = t2 * t2
    t5 = t4 * tau
    c2, c3, c4, c5 = 0.5 * t2, t3 / 6.0, t4 / 24.0, t5 / 120.0
    rx = r[0] + v[0] * tau + a[0] * c2 + j[0] * c3 + s[0] * c4 + cr[0] * c5
    ry = r[1] + v[1] * tau + a[1] * c2 + j[1] * c3 + s[1] * c4 + cr[1] * c5
    rz = r[2] + v[2] * tau + a[2] * c2 + j[2] * c3 + s[2] * c4 + cr[2] * c5
    vx = v[0] + a[0] * tau + j[0] * c2 + s[0] * c3 + cr[0] * c4
    vy = v[1] + a[1] * tau + j[1] * c2 + s[1] * c3 + cr[1] * c4
    vz = v[2] + a[2] * tau + j[2] * c2 + s[2] * c3 + cr[2] * c4
    return rx, ry, rz, vx, vy, vz


@njit
def _propagate_kernel(epoch_jd, svs, targets, order, flags, cr, cd, am, rtol, atol, h_init):
    """Compiled @njit adaptive 5th-order Taylor loop across all M satellite rows."""
    M = svs.shape[0]
    n_t = targets.shape[0]
    out = np.empty((M, n_t, 6))

    for m in range(M):
        cur = svs[m].copy()
        t = 0.0
        dt = h_init

        for k in range(n_t):
            idx = order[k]
            tg = targets[idx]

            while abs(tg - t) > 1e-12:
                rem = tg - t
                sgn = 1.0 if rem >= 0.0 else -1.0
                h = sgn * min(abs(rem), dt)
                eps = min(2.0, 0.25 * abs(h))

                r = cur[:3]
                v = cur[3:]
                ax, ay, az = accel_scalar(epoch_jd + t / 86400.0, r[0], r[1], r[2], v[0], v[1], v[2], flags, cr, cd, am)
                a = np.array([ax, ay, az])
                j = np.zeros(3)
                s = np.zeros(3)
                crk = np.zeros(3)

                inv_12e = 1.0 / (12.0 * eps)
                inv_12e2 = 1.0 / (12.0 * eps * eps)
                inv_2e3 = 1.0 / (2.0 * eps * eps * eps)

                for _ in range(2):
                    x1, y1, z1, vx1, vy1, vz1 = _eval_poly(r, v, a, j, s, crk, eps)
                    ap1 = accel_scalar(epoch_jd + (t + eps) / 86400.0, x1, y1, z1, vx1, vy1, vz1, flags, cr, cd, am)

                    xm1, ym1, zm1, vxm1, vym1, vzm1 = _eval_poly(r, v, a, j, s, crk, -eps)
                    am1 = accel_scalar(epoch_jd + (t - eps) / 86400.0, xm1, ym1, zm1, vxm1, vym1, vzm1, flags, cr, cd, am)

                    x2, y2, z2, vx2, vy2, vz2 = _eval_poly(r, v, a, j, s, crk, 2.0 * eps)
                    ap2 = accel_scalar(epoch_jd + (t + 2.0 * eps) / 86400.0, x2, y2, z2, vx2, vy2, vz2, flags, cr, cd, am)

                    xm2, ym2, zm2, vxm2, vym2, vzm2 = _eval_poly(r, v, a, j, s, crk, -2.0 * eps)
                    am2 = accel_scalar(epoch_jd + (t - 2.0 * eps) / 86400.0, xm2, ym2, zm2, vxm2, vym2, vzm2, flags, cr, cd, am)

                    for d_i in range(3):
                        j[d_i] = (-ap2[d_i] + 8.0 * ap1[d_i] - 8.0 * am1[d_i] + am2[d_i]) * inv_12e
                        s[d_i] = (-ap2[d_i] + 16.0 * ap1[d_i] - 30.0 * a[d_i] + 16.0 * am1[d_i] - am2[d_i]) * inv_12e2
                        crk[d_i] = (ap2[d_i] - 2.0 * ap1[d_i] + 2.0 * am1[d_i] - am2[d_i]) * inv_2e3

                nx, ny, nz, nvx, nvy, nvz = _eval_poly(r, v, a, j, s, crk, h)
                nxt = np.array([nx, ny, nz, nvx, nvy, nvz])

                # Embedded 5th-order truncation error estimate
                ah = abs(h)
                c_pos = (ah ** 5) / 120.0
                c_vel = (ah ** 4) / 24.0
                sq_sum = 0.0
                for d_i in range(3):
                    ep = crk[d_i] * c_pos
                    tp = atol + rtol * max(abs(cur[d_i]), abs(nxt[d_i]))
                    sq_sum += (ep / tp) ** 2

                    ev = crk[d_i] * c_vel
                    tv = atol + rtol * max(abs(cur[d_i + 3]), abs(nxt[d_i + 3]))
                    sq_sum += (ev / tv) ** 2

                err = np.sqrt(sq_sum / 6.0)
                if err <= 1.0 or ah <= 1e-3:
                    cur = nxt
                    t += h

                if abs(h) == dt or err > 1.0:
                    e_safe = err if err > 1e-16 else 1e-16
                    fac = 0.9 * (e_safe ** -0.2)
                    if fac < 0.2:
                        fac = 0.2
                    elif fac > 2.5:
                        fac = 2.5
                    dt *= fac

            out[m, idx] = cur

    return out


class TaylorPropagatorFast:
    """Self-contained, @njit-compiled adaptive 5th-order Taylor propagator (row-major)."""

    def __init__(self, cr=1.0, cd=1.0, a_over_m=1e-6):
        self.cr, self.cd, self.am = float(cr), float(cd), float(a_over_m)
        self.active = {"j2", "j3", "j22", "moon", "sun", "srp", "drag"}

    def propagate(self, epoch_jd, sv, target_jds, rtol=1e-10, atol=1e-12, h_init=60.0):
        targets = (np.asarray(target_jds, dtype=np.float64) - float(epoch_jd)) * 86400.0
        order = np.argsort(targets)
        cur = np.asarray(sv, dtype=np.float64)
        single = cur.ndim == 1
        svs = cur[None, :] if single else cur

        order_names = ("j2", "j3", "j22", "moon", "sun", "srp", "drag")
        flags = np.array([name in self.active for name in order_names], dtype=np.bool_)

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

    # Warm up @njit compilation on 1 satellite / 2 epochs so benchmark reflects steady-state speed
    _ = tp.propagate(epoch_jd, svs[0], target_jds[:2], rtol=1e-10, atol=1e-12, h_init=h_init)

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
    print(f"  TaylorFast runtime   : {dt_taylor:8.1f} ms ({dt_taylor / M:.2f} ms/sat)")
    print(f"  DOP853 loop runtime  : {dt_dop:8.1f} ms ({dt_dop / M:.2f} ms/sat)")
    print(f"  Speedup vs DOP853    : {dt_dop / dt_taylor:8.2f}x")
    print(f"  Max pos delta (all)  : {np.max(pos_err_m):8.4f} m (mean final: {np.mean(pos_err_m[:, -1]):.4f} m)")
    print(f"  Max vel delta (all)  : {np.max(vel_err_ms):8.6f} m/s (mean final: {np.mean(vel_err_ms[:, -1]):.6f} m/s)")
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
