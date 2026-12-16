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

    def _build_ephem(self, t0, t1, epoch):
        span = (t1 - t0).to_value(u.s) + 86400.0
        n = max(4, int(np.ceil(span / 600.0)) + 1)
        dates = (t0 - 43200.0 * u.s) + np.arange(n) * 600.0 * u.s
        ts = (dates - epoch).to_value(u.s)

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

        self.sun_sp = CubicSpline(ts, sun, axis=1)
        self.moon_sp = CubicSpline(ts, moon, axis=1)
        self.rot_sp = CubicSpline(ts, rot, axis=2)

    def _accel_batch(self, ts, states):
        # Evaluates N states (shape 6xN) simultaneously to amortize spline & numpy overhead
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
        out = np.empty((len(targets), 6))
        t, cur, dt = 0.0, np.asarray(sv, dtype=float).copy(), float(h_init)
        stencil = np.array([-2.0, -1.0, 1.0, 2.0])

        def series(r, v, a, j, s, cr, tau):
            t2 = tau * tau
            return np.vstack([
                r[:, None] + np.outer(v, tau) + np.outer(a, t2 / 2.0)
                + np.outer(j, t2 * tau / 6.0) + np.outer(s, t2**2 / 24.0)
                + np.outer(cr, t2**2 * tau / 120.0),
                v[:, None] + np.outer(a, tau) + np.outer(j, t2 / 2.0)
                + np.outer(s, t2 * tau / 6.0) + np.outer(cr, t2**2 / 24.0),
            ])

        for idx in order:
            tg = float(targets[idx])
            while abs(tg - t) > 1e-12:
                h = np.sign(tg - t) * min(abs(tg - t), dt)
                eps = min(2.0, 0.25 * abs(h))
                taus = stencil * eps
                r, v = cur[:3], cur[3:]
                a = self._accel_batch(np.array([t]), cur[:, None])[:, 0]
                j = s = cr = np.zeros(3)
                for _ in range(2):
                    am2, am1, ap1, ap2 = self._accel_batch(t + taus, series(r, v, a, j, s, cr, taus)).T
                    j = (-ap2 + 8.0 * ap1 - 8.0 * am1 + am2) / (12.0 * eps)
                    s = (-ap2 + 16.0 * ap1 - 30.0 * a + 16.0 * am1 - am2) / (12.0 * eps**2)
                    cr = (ap2 - 2.0 * ap1 + 2.0 * am1 - am2) / (2.0 * eps**3)

                nxt = series(r, v, a, j, s, cr, np.array([h]))[:, 0]
                err_vec = np.hstack([cr * (abs(h) ** 5 / 120.0), cr * (abs(h) ** 4 / 24.0)])
                tol = atol + rtol * np.maximum(np.abs(cur), np.abs(nxt))
                err = np.sqrt(np.mean((err_vec / tol) ** 2))
                if err <= 1.0 or abs(h) <= 1e-3:
                    cur, t = nxt, t + h
                if abs(h) == dt or err > 1.0:
                    dt *= np.clip(0.9 * (err if err > 0 else 1e-16) ** -0.2, 0.2, 2.5)
            out[idx] = cur
        return out


if __name__ == "__main__":
    # 5-Day GEO Benchmark (r ~ 42,164 km, i = 0.05 deg) vs. DOP853
    epoch = astropy.time.Time("2026-12-16T00:00:00", scale="utc")
    dates = epoch + np.linspace(0.0, 5.0 * 86400.0, 241) * u.s
    v_geo = np.sqrt(MU_E / 42164.14)
    inc = np.radians(0.05)
    sv0 = np.array([42164.14, 0.0, 0.0, 0.0, v_geo * np.cos(inc), v_geo * np.sin(inc)])

    tp = TaylorPropagator(cr=1.3, cd=1.0, a_over_m=2.0e-8)
    tp.active = {"j2", "j3", "j22", "moon", "sun", "srp"}

    t0 = time.perf_counter()
    taylor_states = tp.propagate(epoch, sv0, dates, rtol=1e-10, atol=1e-12, h_init=120.0)
    dt_taylor = (time.perf_counter() - t0) * 1000.0

    print(f"5-Day GEO Propagation ({dt_taylor:.1f} ms wall-clock):")
    try:
        from NumericalPropagator.propagator import propagator

        dp = propagator(epoch, dates[-1])
        dp.C_R, dp.AoverM = 1.3, 2.0e-8
        dp.addJ2()
        dp.addJ3()
        dp.addJ22()
        dp.addMoon()
        dp.addSun()
        dp.addSRP()

        t0 = time.perf_counter()
        dop_states = dp.propagate_sv(epoch, sv0, dates)
        dt_dop = (time.perf_counter() - t0) * 1000.0

        pos_err = np.linalg.norm(taylor_states[:, :3] - dop_states[:, :3], axis=1) * 1000.0
        vel_err = np.linalg.norm(taylor_states[:, 3:] - dop_states[:, 3:], axis=1) * 1000.0
        print(f"  DOP853 wall-clock    : {dt_dop:.1f} ms")
        print(f"  Max position delta   : {np.max(pos_err):.4f} m")
        print(f"  Final position delta : {pos_err[-1]:.4f} m")
        print(f"  Final velocity delta : {vel_err[-1]:.6f} m/s")
    except ImportError:
        print("  Final GEO state (5d):", taylor_states[-1])
