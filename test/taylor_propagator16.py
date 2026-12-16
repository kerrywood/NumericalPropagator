import time
import numpy as np

# -----------------------------------------------------------------------------------------------------
# Physical & Astronomical Constants (canonical units: km, kg, s, rad)
MU_E, R_E, W_E = 398600.4418, 6378.1366, 7.2921158553e-5          # Earth GM, equatorial radius, spin rate
MU_M, MU_S, W_C = 4902.79981, 132712442099.0, 1.0203759306204136e14  # Moon GM, Sun GM, Solar luminosity / c
J2, J3, C22, S22 = 1.08262668e-3, -2.5326613168e-6, 1.57446037e-6, -9.03803807e-7  # EGM96/2008 harmonics
RHO0, H0 = 1.3e9, 8.5                                                # Exponential atmosphere base density & scale height


def ephem_and_rot(jd):
    """Compute Sun & Moon GCRS positions (N, 3) in km and J2000->ITRS rotation matrices (N, 3, 3)."""
    # 1. Centuries elapsed since J2000.0 (2000-01-01 12:00 TT/UTC)
    T = (np.asarray(jd, dtype=float) - 2451545.0) / 36525.0
    d, N = np.deg2rad, T.size

    # 2. Analytical solar position in Mean Equator of Date (MOD), shape (N, 3)
    lam_s, m_s = d(280.460 + 36000.771 * T), d(357.5291092 + 35999.05034 * T)
    l_s = lam_s + d(1.914666471) * np.sin(m_s) + d(0.019994643) * np.sin(2 * m_s)
    r_s = (1.000140612 - 0.016708617 * np.cos(m_s) - 0.000139589 * np.cos(2 * m_s)) * 149597870.7
    eps = d(23.439291 - 0.0130042 * T)  # Mean obliquity of the ecliptic
    sun = r_s[:, None] * np.column_stack([np.cos(l_s), np.cos(eps) * np.sin(l_s), np.sin(eps) * np.sin(l_s)])

    # 3. Analytical lunar position in MOD, shape (N, 3)
    l_m, m_m = d(218.32 + 481267.8813 * T), d(134.96 + 477198.8676 * T)
    f_m, d_m = d(93.27 + 483202.0175 * T), d(297.85 + 445267.1115 * T)
    lon = (l_m + d(6.29) * np.sin(m_m) - d(1.27) * np.sin(m_m - 2 * d_m) + d(0.66) * np.sin(2 * d_m)
           + d(0.21) * np.sin(2 * m_m) - d(0.19) * np.sin(m_s) - d(0.11) * np.sin(2 * f_m))
    lat = d(5.13) * np.sin(f_m) + d(0.28) * np.sin(m_m + f_m) - d(0.28) * np.sin(f_m - m_m) - d(0.17) * np.sin(f_m - 2 * d_m)
    r_m = R_E / np.sin(d(0.9508 + 0.0518 * np.cos(m_m) + 0.0095 * np.cos(m_m - 2 * d_m) + 0.0078 * np.cos(2 * d_m) + 0.0028 * np.cos(2 * m_m)))
    cl, sl, cb, sb = np.cos(lon), np.sin(lon), np.cos(lat), np.sin(lat)
    moon = r_m[:, None] * np.column_stack([cb * cl, np.cos(eps) * cb * sl - np.sin(eps) * sb, np.sin(eps) * cb * sl + np.cos(eps) * sb])

    # 4. Earth orientation: IAU J2000 precession angles (zeta, z, theta) + Greenwich Mean Sidereal Time
    za = d((2306.2181 * T + 0.30188 * T**2) / 3600)
    zb = d((2306.2181 * T + 1.09468 * T**2) / 3600)
    th = d((2004.3109 * T - 0.42665 * T**2) / 3600)
    gmst = d(280.46061837 + 360.98564736629 * (jd - 2451545.0) + 0.000387933 * T**2)
    cz, sz, cZ, sZ, ct, st, cg, sg = np.cos(za), np.sin(za), np.cos(zb), np.sin(zb), np.cos(th), np.sin(th), np.cos(gmst), np.sin(gmst)
    z0, o1 = np.zeros(N), np.ones(N)

    # Compose 3-2-3 precession matrix P (N, 3, 3) and Earth-fixed rotation R = R3(GMST) @ P
    R3_z = np.array([[cZ, sZ, z0], [-sZ, cZ, z0], [z0, z0, o1]]).transpose(2, 0, 1)
    R2_th = np.array([[ct, z0, -st], [z0, o1, z0], [st, z0, ct]]).transpose(2, 0, 1)
    R3_za = np.array([[cz, sz, z0], [-sz, cz, z0], [z0, z0, o1]]).transpose(2, 0, 1)
    R3_gm = np.array([[cg, sg, z0], [-sg, cg, z0], [z0, z0, o1]]).transpose(2, 0, 1)
    P = R3_z @ R2_th @ R3_za
    R = R3_gm @ P

    # Rotate Sun and Moon from MOD back into J2000/GCRS via P^T
    sun = np.einsum("nji,nj->ni", P, sun)
    moon = np.einsum("nji,nj->ni", P, moon)
    return sun, moon, R


class TaylorPropagator:
    def __init__(self, cr=1.0, cd=1.0, a_over_m=1e-6):
        self.cr, self.cd, self.am = cr, cd, a_over_m
        self.active = {"j2", "j3", "j22", "moon", "sun", "srp", "drag"}

    def _accel_batch(self, jds, states):
        """Evaluate total inertial acceleration (N, 3) for N state rows (N, 6) at Julian Dates (N,)."""
        r, v = states[:, :3], states[:, 3:]
        r2 = np.sum(r * r, axis=1, keepdims=True)
        rn = np.sqrt(r2)

        # 1. Central two-body gravity (-mu * r / r^3)
        a = -MU_E * r / (r2 * rn)
        sun, moon, R = ephem_and_rot(jds)

        # 2. Earth non-spherical gravity harmonics (evaluated in Earth-fixed ITRS frame, rotated back via R^T)
        if self.active & {"j2", "j3", "j22"}:
            re = np.einsum("nij,nj->ni", R, r)  # Rotate GCRS positions (N, 3) into ITRS
            xe, ye, ze = re[:, 0:1], re[:, 1:2], re[:, 2:3]
            ae, r5 = np.zeros_like(r), r2 * r2 * rn
            if "j2" in self.active:
                f, c = 1.5 * J2 * MU_E * R_E**2 / r5, 5.0 * (ze * ze / r2) - 1.0
                ae += f * np.hstack([xe * c, ye * c, ze * (c - 2.0)])
            if "j3" in self.active:
                f, cp = 0.5 * MU_E * J3 * R_E**3 / r5, ze / rn
                c3 = 5.0 * (7.0 * cp**3 - 3.0 * cp) / rn
                ae += f * np.hstack([xe * c3, ye * c3, 35.0 * cp**4 - 30.0 * cp**2 + 3.0])
            if "j22" in self.active:
                tt = C22 * (xe * xe - ye * ye) + 2.0 * S22 * xe * ye
                ae += 3.0 * MU_E * R_E**2 * np.hstack([
                    (2.0 * C22 * xe + 2.0 * S22 * ye) / r5 - 5.0 * xe * tt / (r5 * r2),
                    (-2.0 * C22 * ye + 2.0 * S22 * xe) / r5 - 5.0 * ye * tt / (r5 * r2),
                    -5.0 * ze * tt / (r5 * r2),
                ])
            a += np.einsum("nji,nj->ni", R, ae)  # Rotate ITRS acceleration back to GCRS

        # 3. Third-body gravitational perturbations (Battin/Curtis direct minus indirect terms)
        if "moon" in self.active:
            dr = moon - r
            a += MU_M * (dr / np.linalg.norm(dr, axis=1, keepdims=True) ** 3 - moon / np.linalg.norm(moon, axis=1, keepdims=True) ** 3)
        if "sun" in self.active:
            dr = sun - r
            a += MU_S * (dr / np.linalg.norm(dr, axis=1, keepdims=True) ** 3 - sun / np.linalg.norm(sun, axis=1, keepdims=True) ** 3)

        # 4. Solar radiation pressure with conical line-of-sight Earth shadow check
        if "srp" in self.active:
            sn = np.linalg.norm(sun, axis=1, keepdims=True)
            cos_th = np.sum(r * sun, axis=1, keepdims=True) / (rn * sn)
            lit = (np.arccos(np.clip(R_E / rn, -1.0, 1.0)) + np.arccos(np.clip(R_E / sn, -1.0, 1.0))) > np.arccos(np.clip(cos_th, -1.0, 1.0))
            a -= lit * (W_C / sn**2) * (self.cr * self.am) * (sun / sn)

        # 5. Co-rotating exponential atmospheric drag (v_rel = v - omega_earth x r)
        if "drag" in self.active:
            vr = np.column_stack([v[:, 0] + W_E * r[:, 1], v[:, 1] - W_E * r[:, 0], v[:, 2]])
            a -= 0.5 * RHO0 * np.exp(-(rn - R_E) / H0) * (self.cd * self.am) * np.linalg.norm(vr, axis=1, keepdims=True) * vr
        return a

    def propagate(self, epoch_jd, sv, target_jds, rtol=1e-10, atol=1e-12, h_init=60.0):
        """Propagate 1 state (6,) or M satellite rows (M, 6) from epoch_jd to target_jds."""
        # 1. Convert target Julian Dates to seconds from epoch and sort chronologically
        targets = (np.asarray(target_jds, dtype=float) - float(epoch_jd)) * 86400.0
        order = np.argsort(targets)

        # 2. Normalize state shape to row-major (M, 6) and initialize per-satellite clocks and step sizes
        cur = np.asarray(sv, dtype=float)
        single = cur.ndim == 1
        cur = cur[None, :].copy() if single else cur.copy()
        M = cur.shape[0]
        out = np.empty((M, len(targets), 6))
        t = np.zeros(M)
        dt = np.full(M, float(h_init))
        stencil = np.array([-2.0, -1.0, 1.0, 2.0])

        def series(r, v, a, j, s, cr, tau):
            """Evaluate 5th-order position & 4th-order velocity Taylor polynomial for r..cr (K, 3) at tau (K, S)."""
            t2, t_u = tau * tau, tau[..., None]
            t2_u = t2[..., None]
            return np.concatenate([
                r[:, None] + v[:, None] * t_u + a[:, None] * (t2_u / 2.0) + j[:, None] * (t2_u * t_u / 6.0) + s[:, None] * (t2_u**2 / 24.0) + cr[:, None] * (t2_u**2 * t_u / 120.0),
                v[:, None] + a[:, None] * t_u + j[:, None] * (t2_u / 2.0) + s[:, None] * (t2_u * t_u / 6.0) + cr[:, None] * (t2_u**2 / 24.0),
            ], axis=2)

        # 3. March all satellites forward/backward to each requested output timestamp
        for idx in order:
            tg = float(targets[idx])
            while np.any(np.abs(tg - t) > 1e-12):
                # Subset only satellites that have not yet reached tg
                act = np.where(np.abs(tg - t) > 1e-12)[0]
                K = act.size
                rem = tg - t[act]
                h = np.sign(rem) * np.minimum(np.abs(rem), dt[act])  # Clamp step to remaining interval

                # Choose finite-difference stencil spacing eps and evaluate base acceleration a(t)
                eps = np.minimum(2.0, 0.25 * np.abs(h))
                taus = eps[:, None] * stencil[None, :]  # Shape (K, 4): [-2e, -e, +e, +2e]
                c_sub, t_sub = cur[act], t[act]
                r, v = c_sub[:, :3], c_sub[:, 3:]
                a = self._accel_batch(epoch_jd + t_sub / 86400.0, c_sub)

                # Iteratively solve for jerk (j), snap (s), and crackle (cr) via 4-point central differences
                j = s = cr = np.zeros_like(r)
                eps_u = eps[:, None]
                for _ in range(2):
                    st_4k = series(r, v, a, j, s, cr, taus).reshape(K * 4, 6)
                    jds_4k = (epoch_jd + (t_sub[:, None] + taus) / 86400.0).reshape(K * 4)
                    am2, am1, ap1, ap2 = self._accel_batch(jds_4k, st_4k).reshape(K, 4, 3).transpose(1, 0, 2)
                    j = (-ap2 + 8.0 * ap1 - 8.0 * am1 + am2) / (12.0 * eps_u)
                    s = (-ap2 + 16.0 * ap1 - 30.0 * a + 16.0 * am1 - am2) / (12.0 * eps_u**2)
                    cr = (ap2 - 2.0 * ap1 + 2.0 * am1 - am2) / (2.0 * eps_u**3)

                # Advance candidate states and estimate 5th-order truncation error from crackle
                nxt = series(r, v, a, j, s, cr, h[:, None])[:, 0, :]
                h_u = np.abs(h)[:, None]
                err_vec = np.hstack([cr * (h_u**5 / 120.0), cr * (h_u**4 / 24.0)])
                tol = atol + rtol * np.maximum(np.abs(c_sub), np.abs(nxt))
                err = np.sqrt(np.mean((err_vec / tol) ** 2, axis=1))

                # Accept steps meeting tolerance and update per-satellite adaptive step sizes dt
                ok = (err <= 1.0) | (np.abs(h) <= 1e-3)
                cur[act[ok]] = nxt[ok]
                t[act[ok]] += h[ok]
                upd = (np.abs(h) == dt[act]) | (err > 1.0)
                dt[act[upd]] *= np.clip(0.9 * np.where(err[upd] > 0, err[upd], 1e-16) ** -0.2, 0.2, 2.5)
            out[:, idx, :] = cur

        # Return (n_dates, 6) for single satellite input, or (M, n_dates, 6) for batch input
        return out[0] if single else out


def compare_constellation_to_dop853(epoch_jd, svs, target_jds, active=None, cr=1.3, cd=1.0, a_over_m=2.0e-8, h_init=60.0):
    """Benchmark TaylorPropagator batch execution against NumericalPropagator's DOP853."""
    import astropy.time
    from NumericalPropagator.propagator import propagator

    svs = np.atleast_2d(np.asarray(svs, dtype=float))
    M = svs.shape[0]
    active = {"j2", "j3", "j22", "moon", "sun", "srp"} if active is None else set(active)

    # 1. Propagate all M satellites simultaneously with TaylorPropagator
    tp = TaylorPropagator(cr=cr, cd=cd, a_over_m=a_over_m)
    tp.active = active
    t0 = time.perf_counter()
    taylor_states = tp.propagate(epoch_jd, svs, target_jds, rtol=1e-10, atol=1e-12, h_init=h_init)
    dt_taylor = (time.perf_counter() - t0) * 1000.0

    # 2. Configure DOP853 propagator with matching force model and propagate sequentially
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

    # 3. Compute and print position/velocity deltas and wall-clock speedup
    pos_err_m = np.linalg.norm(taylor_states[:, :, :3] - dop_states[:, :, :3], axis=2) * 1000.0
    vel_err_ms = np.linalg.norm(taylor_states[:, :, 3:] - dop_states[:, :, 3:], axis=2) * 1000.0

    print(f"Mixed Constellation Comparison ({M} satellites, {len(target_jds)} epochs):")
    print(f"  Taylor batch runtime : {dt_taylor:8.1f} ms ({dt_taylor / M:.2f} ms/sat)")
    print(f"  DOP853 loop runtime  : {dt_dop:8.1f} ms ({dt_dop / M:.2f} ms/sat)")
    print(f"  Speedup vs DOP853    : {dt_dop / dt_taylor:8.2f}x")
    print(f"  Max pos delta (all)  : {np.max(pos_err_m):8.4f} m (mean final: {np.mean(pos_err_m[:, -1]):.4f} m)")
    print(f"  Max vel delta (all)  : {np.max(vel_err_ms):8.6f} m/s (mean final: {np.mean(vel_err_ms[:, -1]):.6f} m/s)")
    return taylor_states, dop_states, pos_err_m


if __name__ == "__main__":
    # Build a 15-satellite mixed LEO (400 km) + MEO (20,200 km) + GEO (35,786 km) test constellation
    epoch_jd = 2461390.5
    target_jds = epoch_jd + np.linspace(0.0, 2.0, 97)  # 2 days at 30-minute intervals
    radii = np.array([6778.14] * 5 + [26578.14] * 5 + [42164.14] * 5)
    incs = np.radians([51.6] * 5 + [55.0] * 5 + [0.05] * 5)
    ang = np.tile(np.linspace(0.0, 2.0 * np.pi, 5, endpoint=False), 3)
    v_circ = np.sqrt(MU_E / radii)

    svs = np.column_stack([
        radii * np.cos(ang), radii * np.sin(ang), np.zeros_like(radii),
        -v_circ * np.cos(incs) * np.sin(ang), v_circ * np.cos(incs) * np.cos(ang), v_circ * np.sin(incs),
    ])

    compare_constellation_to_dop853(epoch_jd, svs, target_jds)
