import time
import numpy as np
import astropy.time
import astropy.units as u
from astropy.coordinates import GCRS, ITRS, CartesianRepresentation, get_body
from scipy.interpolate import CubicSpline

MU_E, R_E, W_E = 398600.4418, 6378.1366, 7.2921158553e-5
MU_M, MU_S, W_C = 4902.79981, 132712442099.0, 1.0203759306204136e14
J2, J3, C22, S22 = 1.08262668e-3, -2.5326613168e-6, 1.57446037e-6, -9.03803807e-7
RHO0, H0 = 1.3e9, 8.5


class TaylorPropagator:
    def __init__(self, cr=1.0, cd=1.0, a_over_m=1e-6):
        self.cr, self.cd, self.am = cr, cd, a_over_m
        self.active = {"j2", "j3", "j22", "moon", "sun", "srp", "drag"}
        self._cache = None

    def _build_ephem(self, t0, t1, epoch):
        if self._cache and self._cache[0] <= t0 and self._cache[1] >= t1:
            if self._cache[2] == epoch:
                return
            dates, sun, moon, rot = self._cache[3:]
        else:
            span = (t1 - t0).to_value(u.s) + 86400.0
            n = max(4, int(np.ceil(span / 600.0)) + 1)
            dates = (t0 - 43200.0 * u.s) + np.arange(n) * 600.0 * u.s
            sun = get_body("sun", dates).cartesian.xyz.to_value(u.km)
            moon = get_body("moon", dates).cartesian.xyz.to_value(u.km)
            rot = np.empty((3, 3, n))
            for i, b in enumerate(np.eye(3)):
                rep = CartesianRepresentation(
                    np.full(n, b[0]) * u.km, np.full(n, b[1]) * u.km, np.full(n, b[2]) * u.km
                )
                rot[:, i, :] = (
                    GCRS(rep, obstime=dates)
                    .transform_to(ITRS(obstime=dates))
                    .cartesian.xyz.to_value(u.km)
                )

        self._cache = (t0, t1, epoch, dates, sun, moon, rot)
        ts = (dates - epoch).to_value(u.s)
        self.sun_sp = CubicSpline(ts, sun, axis=1)
        self.moon_sp = CubicSpline(ts, moon, axis=1)
        self.rot_sp = CubicSpline(ts, rot, axis=2)

    def _accel_batch(self, ts, states):
        # Evaluates N states (shape 6xN) simultaneously across satellites & stencil points
        r, v = states[:3], states[3:]
        x, y, z = r
        r2 = np.sum(r * r, axis=0)
        rn = np.sqrt(r2)
        a = -MU_E * r / (r2 * rn)

        if self.active & {"j2", "j3", "j22"}:
            R = self.rot_sp(ts)  # shape (3, 3, N)
            re = np.einsum("ijn,jn->in", R, r)
            xe, ye, ze = re
            ae = np.zeros_like(r)
            r5 = r2 * r2 * rn
            if "j2" in self.active:
                f = 1.5 * J2 * MU_E * R_E**2 / r5
                c = 5.0 * (ze * ze / r2) - 1.0
                ae += f * np.vstack([xe * c, ye * c, ze * (c - 2.0)])
            if "j3" in self.active:
                f = 0.5 * MU_E * J3 * R_E**3 / r5
                cp = ze / rn
                c3 = 5.0 * (7.0 * cp**3 - 3.0 * cp) / rn
                ae += f * np.vstack([xe * c3, ye * c3, 35.0 * cp**4 - 30.0 * cp**2 + 3.0])
            if "j22" in self.active:
                r7 = r5 * r2
                m3 = 3.0 * MU_E * R_E**2
                tt = C22 * (xe * xe - ye * ye) + 2.0 * S22 * xe * ye
                ae += m3 * np.vstack([
                    (2.0 * C22 * xe + 2.0 * S22 * ye) / r5 - 5.0 * xe * tt / r7,
                    (-2.0 * C22 * ye + 2.0 * S22 * xe) / r5 - 5.0 * ye * tt / r7,
                    -5.0 * ze * tt / r7,
                ])
            a += np.einsum("jin,jn->in", R, ae)

        if "moon" in self.active:
            rm = self.moon_sp(ts)
            dr = rm - r
            a += MU_M * (dr / np.linalg.norm(dr, axis=0) ** 3 - rm / np.linalg.norm(rm, axis=0) ** 3)

        if self.active & {"sun", "srp"}:
            rs = self.sun_sp(ts)
            sn = np.linalg.norm(rs, axis=0)
            if "sun" in self.active:
                dr = rs - r
                a += MU_S * (dr / np.linalg.norm(dr, axis=0) ** 3 - rs / sn**3)
            if "srp" in self.active:
                th = np.arccos(np.clip(np.sum(r * rs, axis=0) / (rn * sn), -1.0, 1.0))
                lit = (
                    np.arccos(np.clip(R_E / rn, -1.0, 1.0))
                    + np.arccos(np.clip(R_E / sn, -1.0, 1.0))
                ) > th
                a -= lit * (W_C / sn**2) * (self.cr * self.am) * (rs / sn)

        if "drag" in self.active:
            vr = np.vstack([v[0] + W_E * y, v[1] - W_E * x, v[2]])
            a -= (
                0.5
                * RHO0
                * np.exp(-(rn - R_E) / H0)
                * (self.cd * self.am)
                * np.linalg.norm(vr, axis=0)
                * vr
            )
        return a

    def propagate(self, epoch, sv, dates, rtol=1e-10, atol=1e-12, h_init=60.0):
        epoch, dates = astropy.time.Time(epoch), astropy.time.Time(dates)
        self._build_ephem(min(epoch, dates.min()), max(epoch, dates.max()), epoch)
        targets = (dates - epoch).to_value(u.s)
        order = np.argsort(targets)

        cur = np.asarray(sv, dtype=float)
        single = cur.ndim == 1
        cur = cur[:, None].copy() if single else cur.T.copy()  # shape (6, M)
        M = cur.shape[1]
        out = np.empty((len(targets), 6, M))
        t, dt = 0.0, float(h_init)
        stencil = np.array([-2.0, -1.0, 1.0, 2.0])

        def series(r, v, a, j, s, cr, tau):
            # r..cr: (3, M), tau: (S,) -> returns (6, M, S)
            t2 = tau * tau
            return np.vstack([
                r[..., None] + v[..., None] * tau + a[..., None] * (t2 / 2.0)
                + j[..., None] * (t2 * tau / 6.0) + s[..., None] * (t2**2 / 24.0)
                + cr[..., None] * (t2**2 * tau / 120.0),
                v[..., None] + a[..., None] * tau + j[..., None] * (t2 / 2.0)
                + s[..., None] * (t2 * tau / 6.0) + cr[..., None] * (t2**2 / 24.0),
            ])

        for idx in order:
            tg = float(targets[idx])
            while abs(tg - t) > 1e-12:
                h = np.sign(tg - t) * min(abs(tg - t), dt)
                eps = min(2.0, 0.25 * abs(h))
                taus = stencil * eps
                ts_4m = np.repeat(t + taus, M)
                r, v = cur[:3], cur[3:]
                a = self._accel_batch(np.full(M, t), cur)
                j = s = cr = np.zeros_like(r)
                for _ in range(2):
                    st_4m = series(r, v, a, j, s, cr, taus).transpose(0, 2, 1).reshape(6, 4 * M)
                    am2, am1, ap1, ap2 = self._accel_batch(ts_4m, st_4m).reshape(3, 4, M).transpose(1, 0, 2)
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


if __name__ == "__main__":
    # Vectorized 5-Day Constellation Benchmark: 25 GEO satellites propagated simultaneously
    epoch = astropy.time.Time("2026-12-16T00:00:00", scale="utc")
    dates = epoch + np.linspace(0.0, 5.0 * 86400.0, 241) * u.s
    v_geo = np.sqrt(MU_E / 42164.14)
    inc = np.radians(0.05)

    n_sats = 25
    angles = np.linspace(0.0, 2.0 * np.pi, n_sats, endpoint=False)
    svs = np.column_stack([
        42164.14 * np.cos(angles),
        42164.14 * np.sin(angles),
        np.zeros(n_sats),
        -v_geo * np.cos(inc) * np.sin(angles),
        v_geo * np.cos(inc) * np.cos(angles),
        np.full(n_sats, v_geo * np.sin(inc)),
    ])

    tp = TaylorPropagator(cr=1.3, cd=1.0, a_over_m=2.0e-8)
    tp.active = {"j2", "j3", "j22", "moon", "sun", "srp"}

    t0 = time.perf_counter()
    states_25 = tp.propagate(epoch, svs, dates, rtol=1e-10, atol=1e-12, h_init=120.0)
    dt_batch = (time.perf_counter() - t0) * 1000.0

    # 2nd call reuses cached ephemeris automatically (zero astropy overhead)
    t0 = time.perf_counter()
    states_1 = tp.propagate(epoch, svs[0], dates, rtol=1e-10, atol=1e-12, h_init=120.0)
    dt_single_cached = (time.perf_counter() - t0) * 1000.0

    # 3rd call shifts epoch within the cached window without re-querying astropy
    shifted_epoch = epoch + 1.0 * u.day
    t0 = time.perf_counter()
    states_shifted = tp.propagate(shifted_epoch, states_1[48], dates[48:], rtol=1e-10, atol=1e-12, h_init=120.0)
    dt_shifted = (time.perf_counter() - t0) * 1000.0

    print(f"5-Day GEO Constellation ({n_sats} satellites):")
    print(f"  Output shape                : {states_25.shape} (n_sats, n_dates, 6)")
    print(f"  25-sat batch (cold cache)   : {dt_batch:.1f} ms ({dt_batch / n_sats:.2f} ms / sat)")
    print(f"  1-sat call (warm cache)     : {dt_single_cached:.1f} ms")
    print(f"  4-day shifted epoch (warm)  : {dt_shifted:.1f} ms (max delta vs ref: {np.max(np.abs(states_shifted - states_1[48:])):.3e})")
    print(f"  Max batch vs 1-sat delta    : {np.max(np.abs(states_25[0] - states_1)):.3e}")
