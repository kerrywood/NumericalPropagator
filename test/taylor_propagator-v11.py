import time
import numpy as np

MU_E, R_E, W_E = 398600.4418, 6378.1366, 7.2921158553e-5
MU_M, MU_S, W_C = 4902.79981, 132712442099.0, 1.0203759306204136e14
J2, J3, C22, S22 = 1.08262668e-3, -2.5326613168e-6, 1.57446037e-6, -9.03803807e-7
RHO0, H0 = 1.3e9, 8.5


def ephem_and_rot(jd):
    # Pure-NumPy analytical Sun, Moon, and J2000->ITRS rotation (precession + GMST)
    T = (np.asarray(jd, dtype=float) - 2451545.0) / 36525.0
    d, N = np.deg2rad, T.size

    lam_s, m_s = d(280.460 + 36000.771 * T), d(357.5291092 + 35999.05034 * T)
    l_s = lam_s + d(1.914666471) * np.sin(m_s) + d(0.019994643) * np.sin(2 * m_s)
    r_s = (1.000140612 - 0.016708617 * np.cos(m_s) - 0.000139589 * np.cos(2 * m_s)) * 149597870.7
    eps = d(23.439291 - 0.0130042 * T)
    sun = r_s * np.vstack([np.cos(l_s), np.cos(eps) * np.sin(l_s), np.sin(eps) * np.sin(l_s)])

    l_m, m_m = d(218.32 + 481267.8813 * T), d(134.96 + 477198.8676 * T)
    f_m, d_m = d(93.27 + 483202.0175 * T), d(297.85 + 445267.1115 * T)
    lon = (l_m + d(6.29) * np.sin(m_m) - d(1.27) * np.sin(m_m - 2 * d_m) + d(0.66) * np.sin(2 * d_m)
           + d(0.21) * np.sin(2 * m_m) - d(0.19) * np.sin(m_s) - d(0.11) * np.sin(2 * f_m))
    lat = d(5.13) * np.sin(f_m) + d(0.28) * np.sin(m_m + f_m) - d(0.28) * np.sin(f_m - m_m) - d(0.17) * np.sin(f_m - 2 * d_m)
    r_m = R_E / np.sin(d(0.9508 + 0.0518 * np.cos(m_m) + 0.0095 * np.cos(m_m - 2 * d_m) + 0.0078 * np.cos(2 * d_m) + 0.0028 * np.cos(2 * m_m)))
    cl, sl, cb, sb = np.cos(lon), np.sin(lon), np.cos(lat), np.sin(lat)
    moon = r_m * np.vstack([cb * cl, np.cos(eps) * cb * sl - np.sin(eps) * sb, np.sin(eps) * cb * sl + np.cos(eps) * sb])

    # IAU 1976/2006 J2000 precession (zeta, z, theta) + GMST sidereal rotation
    za, zb, th = d((2306.2181 * T + 0.30188 * T**2) / 3600), d((2306.2181 * T + 1.09468 * T**2) / 3600), d((2004.3109 * T - 0.42665 * T**2) / 3600)
    gmst = d(280.46061837 + 360.98564736629 * (jd - 2451545.0) + 0.000387933 * T**2)
    cz, sz, cZ, sZ, ct, st, cg, sg = np.cos(za), np.sin(za), np.cos(zb), np.sin(zb), np.cos(th), np.sin(th), np.cos(gmst), np.sin(gmst)
    z0, o1 = np.zeros(N), np.ones(N)
    P = np.einsum("ijn,jkn->ikn", np.array([[cZ, sZ, z0], [-sZ, cZ, z0], [z0, z0, o1]]),
        np.einsum("ijn,jkn->ikn", np.array([[ct, z0, -st], [z0, o1, z0], [st, z0, ct]]),
                                  np.array([[cz, sz, z0], [-sz, cz, z0], [z0, z0, o1]])))
    R = np.einsum("ijn,jkn->ikn", np.array([[cg, sg, z0], [-sg, cg, z0], [z0, z0, o1]]), P)
    return sun, moon, R


class TaylorPropagator:
    def __init__(self, cr=1.0, cd=1.0, a_over_m=1e-6):
        self.cr, self.cd, self.am = cr, cd, a_over_m
        self.active = {"j2", "j3", "j22", "moon", "sun", "srp", "drag"}

    def _accel_batch(self, jds, states):
        r, v = states[:3], states[3:]
        r2 = np.sum(r * r, axis=0)
        rn = np.sqrt(r2)
        a = -MU_E * r / (r2 * rn)
        sun, moon, R = ephem_and_rot(jds)

        if self.active & {"j2", "j3", "j22"}:
            xe, ye, ze = np.einsum("ijn,jn->in", R, r)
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
            a += np.einsum("jin,jn->in", R, ae)

        if "moon" in self.active:
            dr = moon - r
            a += MU_M * (dr / np.linalg.norm(dr, axis=0) ** 3 - moon / np.linalg.norm(moon, axis=0) ** 3)
        if "sun" in self.active:
            dr = sun - r
            a += MU_S * (dr / np.linalg.norm(dr, axis=0) ** 3 - sun / np.linalg.norm(sun, axis=0) ** 3)
        if "srp" in self.active:
            sn = np.linalg.norm(sun, axis=0)
            lit = (np.arccos(np.clip(R_E / rn, -1.0, 1.0)) + np.arccos(np.clip(R_E / sn, -1.0, 1.0))) > np.arccos(np.clip(np.sum(r * sun, axis=0) / (rn * sn), -1.0, 1.0))
            a -= lit * (W_C / sn**2) * (self.cr * self.am) * (sun / sn)
        if "drag" in self.active:
            vr = np.vstack([v[0] + W_E * r[1], v[1] - W_E * r[0], v[2]])
            a -= 0.5 * RHO0 * np.exp(-(rn - R_E) / H0) * (self.cd * self.am) * np.linalg.norm(vr, axis=0) * vr
        return a

    def propagate(self, epoch_jd, sv, target_jds, rtol=1e-10, atol=1e-12, h_init=60.0):
        targets = (np.asarray(target_jds, dtype=float) - float(epoch_jd)) * 86400.0
        order = np.argsort(targets)
        cur = np.asarray(sv, dtype=float)
        single = cur.ndim == 1
        cur = cur[:, None].copy() if single else cur.T.copy()
        M = cur.shape[1]
        out = np.empty((len(targets), 6, M))
        t, dt, stencil = 0.0, float(h_init), np.array([-2.0, -1.0, 1.0, 2.0])

        def series(r, v, a, j, s, cr, tau):
            t2 = tau * tau
            return np.vstack([
                r[..., None] + v[..., None] * tau + a[..., None] * (t2 / 2.0) + j[..., None] * (t2 * tau / 6.0) + s[..., None] * (t2**2 / 24.0) + cr[..., None] * (t2**2 * tau / 120.0),
                v[..., None] + a[..., None] * tau + j[..., None] * (t2 / 2.0) + s[..., None] * (t2 * tau / 6.0) + cr[..., None] * (t2**2 / 24.0),
            ])

        for idx in order:
            tg = float(targets[idx])
            while abs(tg - t) > 1e-12:
                h = np.sign(tg - t) * min(abs(tg - t), dt)
                eps = min(2.0, 0.25 * abs(h))
                taus = stencil * eps
                r, v = cur[:3], cur[3:]
                a = self._accel_batch(np.full(M, epoch_jd + t / 86400.0), cur)
                j = s = cr = np.zeros_like(r)
                for _ in range(2):
                    st_4m = series(r, v, a, j, s, cr, taus).transpose(0, 2, 1).reshape(6, 4 * M)
                    am2, am1, ap1, ap2 = self._accel_batch(np.repeat(epoch_jd + (t + taus) / 86400.0, M), st_4m).reshape(3, 4, M).transpose(1, 0, 2)
                    j = (-ap2 + 8.0 * ap1 - 8.0 * am1 + am2) / (12.0 * eps)
                    s = (-ap2 + 16.0 * ap1 - 30.0 * a + 16.0 * am1 - am2) / (12.0 * eps**2)
                    cr = (ap2 - 2.0 * ap1 + 2.0 * am1 - am2) / (2.0 * eps**3)

                nxt = series(r, v, a, j, s, cr, np.array([h]))[..., 0]
                err_vec = np.vstack([cr * (abs(h) ** 5 / 120.0), cr * (abs(h) ** 4 / 24.0)])
                tol = atol + rtol * np.maximum(np.abs(cur), np.abs(nxt))
                err = np.max(np.sqrt(np.mean((err_vec / tol) ** 2, axis=0)))
                if err <= 1.0 or abs(h) <= 1e-3:
                    cur, t = nxt, t + h
                if abs(h) == dt or err > 1.0:
                    dt *= np.clip(0.9 * (err if err > 0 else 1e-16) ** -0.2, 0.2, 2.5)
            out[idx] = cur
        return out[..., 0] if single else out.transpose(2, 0, 1)


def compare_constellation_to_dop853(epoch_jd, svs, target_jds, active=None, cr=1.3, cd=1.0, a_over_m=2.0e-8, h_init=120.0):
    import astropy.time
    from NumericalPropagator.propagator import propagator

    svs = np.atleast_2d(np.asarray(svs, dtype=float))
    M = svs.shape[0]
    active = {"j2", "j3", "j22", "moon", "sun", "srp"} if active is None else set(active)

    tp = TaylorPropagator(cr=cr, cd=cd, a_over_m=a_over_m)
    tp.active = active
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

    print(f"Constellation Comparison ({M} satellites, {len(target_jds)} epochs):")
    print(f"  Taylor batch runtime : {dt_taylor:8.1f} ms ({dt_taylor / M:.2f} ms/sat)")
    print(f"  DOP853 loop runtime  : {dt_dop:8.1f} ms ({dt_dop / M:.2f} ms/sat)")
    print(f"  Speedup vs DOP853    : {dt_dop / dt_taylor:8.2f}x")
    print(f"  Max pos delta (all)  : {np.max(pos_err_m):8.4f} m (mean final: {np.mean(pos_err_m[:, -1]):.4f} m)")
    print(f"  Max vel delta (all)  : {np.max(vel_err_ms):8.6f} m/s (mean final: {np.mean(vel_err_ms[:, -1]):.6f} m/s)")
    return taylor_states, dop_states, pos_err_m


if __name__ == "__main__":
    epoch_jd = 2461390.5  # 2026-12-16 00:00:00 UTC
    target_jds = epoch_jd + np.linspace(0.0, 5.0, 241)
    v_geo, inc = np.sqrt(MU_E / 42164.14), np.radians(0.05)

    n_sats = 25
    ang = np.linspace(0.0, 2.0 * np.pi, n_sats, endpoint=False)
    svs = np.column_stack([
        42164.14 * np.cos(ang), 42164.14 * np.sin(ang), np.zeros(n_sats),
        -v_geo * np.cos(inc) * np.sin(ang), v_geo * np.cos(inc) * np.cos(ang), np.full(n_sats, v_geo * np.sin(inc)),
    ])

    compare_constellation_to_dop853(epoch_jd, svs, target_jds)
