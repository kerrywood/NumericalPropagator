import time
import numpy as np

# -----------------------------------------------------------------------------------------------------
# Physical & Astronomical Constants (canonical units: km, kg, s, rad)
MU_E, R_E, W_E = 398600.4418, 6378.1366, 7.2921158553e-5          # Earth GM, equatorial radius, spin rate
MU_M, MU_S, W_C = 4902.79981, 132712442099.0, 1.0203759306204136e14  # Moon GM, Sun GM, Solar luminosity / c
J2, J3, C22, S22 = 1.08262668e-3, -2.5326613168e-6, 1.57446037e-6, -9.03803807e-7  # EGM96/2008 harmonics
RHO0, H0 = 1.3e9, 8.5                                                # Exponential atmosphere base density & scale height


def ephem_and_rot(jd):
    """Compute Sun & Moon GCRS positions (km) and 3x3 J2000->ITRS rotation matrices for N Julian Dates."""
    # 1. Centuries elapsed since J2000.0 (2000-01-01 12:00 TT/UTC)
    T = (np.asarray(jd, dtype=float) - 2451545.0) / 36525.0
    d, N = np.deg2rad, T.size

    # 2. Analytical solar position (Almanac / Vallado low-precision equations)
    lam_s, m_s = d(280.460 + 36000.771 * T), d(357.5291092 + 35999.05034 * T)
    l_s = lam_s + d(1.914666471) * np.sin(m_s) + d(0.019994643) * np.sin(2 * m_s)
    r_s = (1.000140612 - 0.016708617 * np.cos(m_s) - 0.000139589 * np.cos(2 * m_s)) * 149597870.7
    eps = d(23.439291 - 0.0130042 * T)  # Mean obliquity of the ecliptic
    sun = r_s * np.vstack([np.cos(l_s), np.cos(eps) * np.sin(l_s), np.sin(eps) * np.sin(l_s)])

    # 3. Analytical lunar position (ecliptic longitude, latitude, horizontal parallax -> GCRS)
    l_m, m_m = d(218.32 + 481267.8813 * T), d(134.96 + 477198.8676 * T)
    f_m, d_m = d(93.27 + 483202.0175 * T), d(297.85 + 445267.1115 * T)
    lon = (l_m + d(6.29) * np.sin(m_m) - d(1.27) * np.sin(m_m - 2 * d_m) + d(0.66) * np.sin(2 * d_m)
           + d(0.21) * np.sin(2 * m_m) - d(0.19) * np.sin(m_s) - d(0.11) * np.sin(2 * f_m))
    lat = d(5.13) * np.sin(f_m) + d(0.28) * np.sin(m_m + f_m) - d(0.28) * np.sin(f_m - m_m) - d(0.17) * np.sin(f_m - 2 * d_m)
    r_m = R_E / np.sin(d(0.9508 + 0.0518 * np.cos(m_m) + 0.0095 * np.cos(m_m - 2 * d_m) + 0.0078 * np.cos(2 * d_m) + 0.0028 * np.cos(2 * m_m)))
    cl, sl, cb, sb = np.cos(lon), np.sin(lon), np.cos(lat), np.sin(lat)
    moon = r_m * np.vstack([cb * cl, np.cos(eps) * cb * sl - np.sin(eps) * sb, np.sin(eps) * cb * sl + np.cos(eps) * sb])

    # 4. Earth orientation: IAU J2000 precession angles (zeta, z, theta) + Greenwich Mean Sidereal Time
    za = d((2306.2181 * T + 0.30188 * T**2) / 3600)
    zb = d((2306.2181 * T + 1.09468 * T**2) / 3600)
    th = d((2004.3109 * T - 0.42665 * T**2) / 3600)
    gmst = d(280.46061837 + 360.98564736629 * (jd - 2451545.0) + 0.000387933 * T**2)
    cz, sz, cZ, sZ, ct, st, cg, sg = np.cos(za), np.sin(za), np.cos(zb), np.sin(zb), np.cos(th), np.sin(th), np.cos(gmst), np.sin(gmst)
    z0, o1 = np.zeros(N), np.ones(N)

    # Compose 3-2-3 precession matrix P = R3(-z) @ R2(theta) @ R3(-zeta), then spin R = R3(GMST) @ P
    P = np.einsum("ijn,jkn->ikn", np.array([[cZ, sZ, z0], [-sZ, cZ, z0], [z0, z0, o1]]),
        np.einsum("ijn,jkn->ikn", np.array([[ct, z0, -st], [z0, o1, z0], [st, z0, ct]]),
                                  np.array([[cz, sz, z0], [-sz, cz, z0], [z0, z0, o1]])))
    R = np.einsum("ijn,jkn->ikn", np.array([[cg, sg, z0], [-sg, cg, z0], [z0, z0, o1]]), P)

    # in GCRS
    sun = np.einsum("jin,jn->in", P, sun)    # Rotate MOD -> J2000/GCRS
    moon = np.einsum("jin,jn->in", P, moon)  # Rotate MOD -> J2000/GCRS

    return sun, moon, R


class TaylorPropagator:
    def __init__(self, cr=1.0, cd=1.0, a_over_m=1e-6):
        self.cr, self.cd, self.am = cr, cd, a_over_m
        self.active = {"j2", "j3", "j22", "moon", "sun", "srp", "drag"}

    def _accel_batch(self, jds, states):
        """Evaluate total inertial acceleration (3, N) for N state columns at corresponding Julian Dates."""
        r, v = states[:3], states[3:]
        r2 = np.sum(r * r, axis=0)
        rn = np.sqrt(r2)

        # 1. Central two-body gravity (-mu * r / r^3)
        a = -MU_E * r / (r2 * rn)
        sun, moon, R = ephem_and_rot(jds)

        # 2. Earth non-spherical gravity harmonics (evaluated in Earth-fixed ITRS frame, rotated back via R^T)
        if self.active & {"j2", "j3", "j22"}:
            xe, ye, ze = np.einsum("ijn,jn->in", R, r)  # Rotate GCRS positions into ITRS
            ae, r5 = np.zeros_like(r), r2 * r2 * rn
            if "j2" in self.active:
                f, c = 1.5 * J2 * MU_E * R_E**2 / r5, 5.0 * (ze * ze / r2) - 1.0
                ae += f * np.vstack([xe * c, ye * c, ze * (c - 2.0)])
            if "j3" in self.active:
                f, cp = 0.5 * MU_E * J3 * R_E**3 / r5, ze / rn
                c3 = 5.0 * (7.0 * cp**3 - 3.0 * cp) / rn
                ae += f * np.vstack([xe * c3, ye * c3, 35.0 * cp**4 - 30.0 * cp**2 + 3.0])
            if "j22" in self.active:
                tt = C22 * (xe * xe - ye * ye) + 2.0 * S22 * xe * ye
                ae += 3.0 * MU_E * R_E**2 * np.vstack([
                    (2.0 * C22 * xe + 2.0 * S22 * ye) / r5 - 5.0 * xe * tt / (r5 * r2),
                    (-2.0 * C22 * ye + 2.0 * S22 * xe) / r5 - 5.0 * ye * tt / (r5 * r2),
                    -5.0 * ze * tt / (r5 * r2),
                ])
            a += np.einsum("jin,jn->in", R, ae)  # Rotate ITRS acceleration back to GCRS

        # 3. Third-body gravitational perturbations (Battin/Curtis direct minus indirect terms)
        if "moon" in self.active:
            dr = moon - r
            a += MU_M * (dr / np.linalg.norm(dr, axis=0) ** 3 - moon / np.linalg.norm(moon, axis=0) ** 3)
        if "sun" in self.active:
            dr = sun - r
            a += MU_S * (dr / np.linalg.norm(dr, axis=0) ** 3 - sun / np.linalg.norm(sun, axis=0) ** 3)

        # 4. Solar radiation pressure with cylindrical/conical line-of-sight Earth shadow check
        if "srp" in self.active:
            sn = np.linalg.norm(sun, axis=0)
            lit = (np.arccos(np.clip(R_E / rn, -1.0, 1.0)) + np.arccos(np.clip(R_E / sn, -1.0, 1.0))) > np.arccos(np.clip(np.sum(r * sun, axis=0) / (rn * sn), -1.0, 1.0))
            a -= lit * (W_C / sn**2) * (self.cr * self.am) * (sun / sn)

        # 5. Co-rotating exponential atmospheric drag (v_rel = v - omega_earth x r)
        if "drag" in self.active:
            vr = np.vstack([v[0] + W_E * r[1], v[1] - W_E * r[0], v[2]])
            a -= 0.5 * RHO0 * np.exp(-(rn - R_E) / H0) * (self.cd * self.am) * np.linalg.norm(vr, axis=0) * vr
        return a

    def propagate(self, epoch_jd, sv, target_jds, rtol=1e-10, atol=1e-12, h_init=60.0):
        """Propagate 1 or M satellites from epoch_jd to target_jds using adaptive 5th-order Taylor steps."""
        # 1. Convert target Julian Dates to seconds from epoch and sort chronologically
        targets = (np.asarray(target_jds, dtype=float) - float(epoch_jd)) * 86400.0
        order = np.argsort(targets)

        # 2. Normalize state shape to (6, M) and initialize per-satellite clocks and step sizes
        cur = np.asarray(sv, dtype=float)
        single = cur.ndim == 1
        cur = cur[:, None].copy() if single else cur.T.copy()
        M = cur.shape[1]
        out = np.empty((len(targets), 6, M))
        t = np.zeros(M)
        dt = np.full(M, float(h_init))
        stencil = np.array([-2.0, -1.0, 1.0, 2.0])

        def series(r, v, a, j, s, cr, tau):
            """Evaluate 5th-order position & 4th-order velocity Taylor polynomial at offsets tau."""
            t2 = tau * tau
            return np.vstack([
                r[:, None] + v[:, None] * tau + a[:, None] * (t2 / 2.0) + j[:, None] * (t2 * tau / 6.0) + s[:, None] * (t2**2 / 24.0) + cr[:, None] * (t2**2 * tau / 120.0),
                v[:, None] + a[:, None] * tau + j[:, None] * (t2 / 2.0) + s[:, None] * (t2 * tau / 6.0) + cr[:, None] * (t2**2 / 24.0),
            ])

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
                taus = stencil[:, None] * eps[None, :]  # Shape (4, K): [-2e, -e, +e, +2e]
                c_sub, t_sub = cur[:, act], t[act]
                r, v = c_sub[:3], c_sub[3:]
                a = self._accel_batch(epoch_jd + t_sub / 86400.0, c_sub)

                # Iteratively solve for jerk (j), snap (s), and crackle (cr) via 4-point central differences
                j = s = cr = np.zeros_like(r)
                for _ in range(2):
                    st_4k = series(r, v, a, j, s, cr, taus).reshape(6, 4 * K)
                    jds_4k = (epoch_jd + (t_sub[None, :] + taus) / 86400.0).reshape(4 * K)
                    am2, am1, ap1, ap2 = self._accel_batch(jds_4k, st_4k).reshape(3, 4, K).transpose(1, 0, 2)
                    j = (-ap2 + 8.0 * ap1 - 8.0 * am1 + am2) / (12.0 * eps)
                    s = (-ap2 + 16.0 * ap1 - 30.0 * a + 16.0 * am1 - am2) / (12.0 * eps**2)
                    cr = (ap2 - 2.0 * ap1 + 2.0 * am1 - am2) / (2.0 * eps**3)

                # Advance candidate states and estimate 5th-order truncation error from crackle
                nxt = series(r, v, a, j, s, cr, h[None, :])[:, 0, :]
                err_vec = np.vstack([cr * (np.abs(h) ** 5 / 120.0), cr * (np.abs(h) ** 4 / 24.0)])
                tol = atol + rtol * np.maximum(np.abs(c_sub), np.abs(nxt))
                err = np.sqrt(np.mean((err_vec / tol) ** 2, axis=0))

                # Accept steps meeting tolerance and update per-satellite adaptive step sizes dt
                ok = (err <= 1.0) | (np.abs(h) <= 1e-3)
                cur[:, act[ok]] = nxt[:, ok]
                t[act[ok]] += h[ok]
                upd = (np.abs(h) == dt[act]) | (err > 1.0)
                dt[act[upd]] *= np.clip(0.9 * np.where(err[upd] > 0, err[upd], 1e-16) ** -0.2, 0.2, 2.5)
            out[idx] = cur

        # Return (n_dates, 6) for single satellite input, or (M, n_dates, 6) for batch input
        return out[..., 0] if single else out.transpose(2, 0, 1)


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
