import numpy as np
from numba import njit, prange

MU_E, R_E, W_E = 398600.4418, 6378.1366, 7.2921158553e-5
MU_M, MU_S, W_C = 4902.79981, 132712442099.0, 1.0203759306204136e14
J2, J3, C22, S22 = 1.08262668e-3, -2.5326613168e-6, 1.57446037e-6, -9.03803807e-7
RHO0, H0, D2R = 1.3e9, 8.5, np.pi / 180.0

@njit
def rz(v, a):
    c, s = np.cos(a), np.sin(a)
    return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2]])

@njit
def ry(v, a):
    c, s = np.cos(a), np.sin(a)
    return np.array([c * v[0] - s * v[2], v[1], s * v[0] + c * v[2]])

@njit
def accel(jd, r, v, flg, cr, cd, am):
    rn = np.linalg.norm(r)
    r2 = rn * rn
    a = -MU_E * r / (r2 * rn)
    T = (jd - 2451545.0) / 36525.0

    za = ((2306.2181 * T + 0.30188 * T * T) / 3600.0) * D2R
    zb = ((2306.2181 * T + 1.09468 * T * T) / 3600.0) * D2R
    th = ((2004.3109 * T - 0.42665 * T * T) / 3600.0) * D2R
    mod2g = lambda u: rz(ry(rz(u, zb), -th), za)

    if flg & 7:  # J2, J3, J22
        gmst = (280.46061837 + 360.98564736629 * (jd - 2451545.0) + 3.87933e-4 * T * T) * D2R
        re = rz(rz(ry(rz(r, -za), th), -zb), gmst)
        xe, ye, ze = re
        ae = np.zeros(3)
        r5 = r2 * r2 * rn
        if flg & 1:
            f = 1.5 * J2 * MU_E * R_E * R_E / r5
            c = 5.0 * (ze * ze / r2) - 1.0
            ae += f * np.array([xe * c, ye * c, ze * (c - 2.0)])
        if flg & 2:
            f = 0.5 * MU_E * J3 * (R_E ** 3) / r5
            cp = ze / rn
            c3 = 5.0 * (7.0 * cp ** 3 - 3.0 * cp) / rn
            ae += f * np.array([xe * c3, ye * c3, 35.0 * cp ** 4 - 30.0 * cp * cp + 3.0])
        if flg & 4:
            m3 = 3.0 * MU_E * R_E * R_E
            tt = C22 * (xe * xe - ye * ye) + 2.0 * S22 * xe * ye
            ae += m3 * (np.array([2.0 * (C22 * xe + S22 * ye), 2.0 * (-C22 * ye + S22 * xe), 0.0]) / r5 - 5.0 * re * tt / (r5 * r2))
        a += mod2g(rz(ae, -gmst))

    eps = (23.439291 - 0.0130042 * T) * D2R
    ce, se = np.cos(eps), np.sin(eps)
    ms = (357.5291092 + 35999.05034 * T) * D2R

    if flg & 8:  # Moon
        lm = (218.32 + 481267.8813 * T) * D2R
        mm = (134.96 + 477198.8676 * T) * D2R
        fm = (93.27 + 483202.0175 * T) * D2R
        dm = (297.85 + 445267.1115 * T) * D2R
        lon = lm + D2R * (6.29 * np.sin(mm) - 1.27 * np.sin(mm - 2 * dm) + 0.66 * np.sin(2 * dm) + 0.21 * np.sin(2 * mm) - 0.19 * np.sin(ms) - 0.11 * np.sin(2 * fm))
        lat = D2R * (5.13 * np.sin(fm) + 0.28 * np.sin(mm + fm) - 0.28 * np.sin(fm - mm) - 0.17 * np.sin(fm - 2 * dm))
        par = D2R * (0.9508 + 0.0518 * np.cos(mm) + 0.0095 * np.cos(mm - 2 * dm) + 0.0078 * np.cos(2 * dm) + 0.0028 * np.cos(2 * mm))
        rm = R_E / np.sin(par)
        cl, sl, cb, sb = np.cos(lon), np.sin(lon), np.cos(lat), np.sin(lat)
        m = mod2g(rm * np.array([cb * cl, ce * cb * sl - se * sb, se * cb * sl + ce * sb]))
        d = m - r
        a += MU_M * (d / np.linalg.norm(d) ** 3 - m / np.linalg.norm(m) ** 3)

    if flg & 48:  # Sun & SRP
        ls = (280.460 + 36000.771 * T) * D2R + D2R * (1.914666471 * np.sin(ms) + 0.019994643 * np.sin(2 * ms))
        rs = (1.000140612 - 0.016708617 * np.cos(ms) - 0.000139589 * np.cos(2 * ms)) * 149597870.7
        s = mod2g(rs * np.array([np.cos(ls), ce * np.sin(ls), se * np.sin(ls)]))
        sn = np.linalg.norm(s)
        if flg & 16:
            d = s - r
            a += MU_S * (d / np.linalg.norm(d) ** 3 - s / (sn ** 3))
        if flg & 32:
            cth = min(1.0, max(-1.0, np.dot(r, s) / (rn * sn)))
            if np.arccos(min(1.0, R_E / rn)) + np.arccos(min(1.0, R_E / sn)) > np.arccos(cth):
                a -= (W_C / (sn ** 3)) * (cr * am) * s

    if flg & 64:  # Drag
        vr = np.array([v[0] + W_E * r[1], v[1] - W_E * r[0], v[2]])
        a -= 0.5 * RHO0 * np.exp(-(rn - R_E) / H0) * (cd * am) * np.linalg.norm(vr) * vr

    return a

@njit
def step_poly(r, v, a, j, s, c, t):
    t2, t3, t4, t5 = t * t, t ** 3, t ** 4, t ** 5
    nr = r + v * t + a * t2 / 2 + j * t3 / 6 + s * t4 / 24 + c * t5 / 120
    nv = v + a * t + j * t2 / 2 + s * t3 / 6 + c * t4 / 24
    return nr, nv

@njit(parallel=True)
def propagate(epoch_jd, svs, targets, flg=127, cr=1.0, cd=1.0, am=1e-6, rtol=1e-10, atol=1e-12, h_init=60.0):
    M, n_t = svs.shape[0], targets.shape[0]
    order = np.argsort(targets)
    out = np.empty((M, n_t, 6))
    for m in prange(M):
        r, v = svs[m, :3].copy(), svs[m, 3:].copy()
        t, dt = 0.0, h_init
        for k in range(n_t):
            idx = order[k]
            tg = targets[idx]
            while abs(tg - t) > 1e-12:
                rem = tg - t
                h = np.sign(rem) * min(abs(rem), dt)
                e = min(2.0, 0.25 * abs(h))
                a = accel(epoch_jd + t / 86400.0, r, v, flg, cr, cd, am)
                j = s = c = np.zeros(3)
                for _ in range(2):
                    ap1 = accel(epoch_jd + (t + e) / 86400.0, *step_poly(r, v, a, j, s, c, e), flg, cr, cd, am)
                    am1 = accel(epoch_jd + (t - e) / 86400.0, *step_poly(r, v, a, j, s, c, -e), flg, cr, cd, am)
                    ap2 = accel(epoch_jd + (t + 2 * e) / 86400.0, *step_poly(r, v, a, j, s, c, 2 * e), flg, cr, cd, am)
                    am2 = accel(epoch_jd + (t - 2 * e) / 86400.0, *step_poly(r, v, a, j, s, c, -2 * e), flg, cr, cd, am)
                    j = (-ap2 + 8 * ap1 - 8 * am1 + am2) / (12 * e)
                    s = (-ap2 + 16 * ap1 - 30 * a + 16 * am1 - am2) / (12 * e * e)
                    c = (ap2 - 2 * ap1 + 2 * am1 - am2) / (2 * e ** 3)
                nr, nv = step_poly(r, v, a, j, s, c, h)
                ah = abs(h)
                err_r = c * (ah ** 5 / 120.0) / (atol + rtol * np.maximum(np.abs(r), np.abs(nr)))
                err_v = c * (ah ** 4 / 24.0) / (atol + rtol * np.maximum(np.abs(v), np.abs(nv)))
                err = np.sqrt((np.sum(err_r ** 2) + np.sum(err_v ** 2)) / 6.0)
                if err <= 1.0 or ah <= 1e-3:
                    r, v, t = nr, nv, t + h
                if ah == dt or err > 1.0:
                    dt *= min(2.5, max(0.2, 0.9 * max(err, 1e-16) ** -0.2))
            out[m, idx, :3], out[m, idx, 3:] = r, v
    return out


if __name__ == "__main__":
    from sgp4.api import Satrec, jday

    # 1. Sample ISS TLE & propagation grid (0 to 24 hours in 15-min steps)
    l1 = "1 25544U 98067A   26350.50000000  .00016717  00000-0  30142-3 0  9991"
    l2 = "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.49815350481234"
    sat = Satrec.twoline2rv(l1, l2)
    jd0 = sat.jdsatepoch + sat.jdsatepochF
    ts = np.linspace(0.0, 86400.0, 97)

    # 2. Propagate SGP4 and rotate TEME -> J2000 (precession + equation of equinoxes)
    sgp4_j2k = np.empty((len(ts), 6))
    for i, t in enumerate(ts):
        jd = jd0 + t / 86400.0
        _, r_t, v_t = sat.sgp4(jd, 0.0)
        T = (jd - 2451545.0) / 36525.0
        za = ((2306.2181 * T + 0.30188 * T * T) / 3600.0) * D2R
        zb = ((2306.2181 * T + 1.09468 * T * T) / 3600.0) * D2R
        th = ((2004.3109 * T - 0.42665 * T * T) / 3600.0) * D2R
        om = (125.04 - 1934.136 * T) * D2R
        eqeq = (-0.00478 * np.sin(om) * np.cos(23.439 * D2R)) * D2R
        rot = lambda u: rz(ry(rz(rz(np.array(u), -eqeq), zb), -th), za)
        sgp4_j2k[i, :3], sgp4_j2k[i, 3:] = rot(r_t), rot(v_t)

    # 3. Propagate Taylor from the exact TLE initial J2000 state & compare
    tay = propagate(jd0, sgp4_j2k[0:1], ts, flg=127, am=2.2e-8)[0]
    err_km = np.linalg.norm(tay[:, :3] - sgp4_j2k[:, :3], axis=1)
    print(f"24h ISS TLE vs Taylor | Max delta: {err_km.max():.3f} km | Final delta: {err_km[-1]:.3f} km")

    rev = propagate(jd0, tay[-1:], np.array([0.0]), flg=63)[0, 0]  # flg=63 disables non-conservative drag
    print(f"24h round-trip closure error: {np.linalg.norm(rev[:3] - sgp4_j2k[0, :3]) * 1e6:.3f} mm")

