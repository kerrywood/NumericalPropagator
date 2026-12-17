import time
import numpy as np

try:
    from numba import njit
except ImportError:
    njit = lambda *a, **kw: (a[0] if a and callable(a[0]) else (lambda f: f))

MU_E, R_E, W_E = 398600.4418, 6378.1366, 7.2921158553e-5
MU_M, MU_S, W_C = 4902.79981, 132712442099.0, 1.0203759306204136e14
J2, J3, C22, S22 = 1.08262668e-3, -2.5326613168e-6, 1.57446037e-6, -9.03803807e-7
RHO0, H0, D2R = 1.3e9, 8.5, np.pi / 180.0

@njit
def rz(v, a):
    c, s = np.cos(a), np.sin(a)
    out = np.empty_like(v)
    out[:, 0], out[:, 1], out[:, 2] = c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1], v[:, 2]
    return out

@njit
def ry(v, a):
    c, s = np.cos(a), np.sin(a)
    out = np.empty_like(v)
    out[:, 0], out[:, 1], out[:, 2] = c * v[:, 0] - s * v[:, 2], v[:, 1], s * v[:, 0] + c * v[:, 2]
    return out

@njit
def mod2g(u, za, zb, th):
    return rz(ry(rz(u, zb), -th), za)

@njit
def ephem(jd, flg):
    T = (jd - 2451545.0) / 36525.0
    za = ((2306.2181 * T + 0.30188 * T * T) / 3600.0) * D2R
    zb = ((2306.2181 * T + 1.09468 * T * T) / 3600.0) * D2R
    th = ((2004.3109 * T - 0.42665 * T * T) / 3600.0) * D2R
    eps = (23.439291 - 0.0130042 * T) * D2R
    ce, se = np.cos(eps), np.sin(eps)
    ms = (357.5291092 + 35999.05034 * T) * D2R
    m = np.zeros((1, 3))
    s = np.zeros((1, 3))
    if flg & 8:
        lm, mm = (218.32 + 481267.8813 * T) * D2R, (134.96 + 477198.8676 * T) * D2R
        fm, dm = (93.27 + 483202.0175 * T) * D2R, (297.85 + 445267.1115 * T) * D2R
        lon = lm + D2R * (6.29 * np.sin(mm) - 1.27 * np.sin(mm - 2 * dm) + 0.66 * np.sin(2 * dm) + 0.21 * np.sin(2 * mm) - 0.19 * np.sin(ms) - 0.11 * np.sin(2 * fm))
        lat = D2R * (5.13 * np.sin(fm) + 0.28 * np.sin(mm + fm) - 0.28 * np.sin(fm - mm) - 0.17 * np.sin(fm - 2 * dm))
        par = D2R * (0.9508 + 0.0518 * np.cos(mm) + 0.0095 * np.cos(mm - 2 * dm) + 0.0078 * np.cos(2 * dm) + 0.0028 * np.cos(2 * mm))
        rm = R_E / np.sin(par)
        cl, sl, cb, sb = np.cos(lon), np.sin(lon), np.cos(lat), np.sin(lat)
        mv = np.empty((1, 3))
        mv[0, 0], mv[0, 1], mv[0, 2] = rm * cb * cl, rm * (ce * cb * sl - se * sb), rm * (se * cb * sl + ce * sb)
        m = mod2g(mv, za, zb, th)
    if flg & 48:
        ls = (280.460 + 36000.771 * T) * D2R + D2R * (1.914666471 * np.sin(ms) + 0.019994643 * np.sin(2 * ms))
        rs = (1.000140612 - 0.016708617 * np.cos(ms) - 0.000139589 * np.cos(2 * ms)) * 149597870.7
        sv = np.empty((1, 3))
        sv[0, 0], sv[0, 1], sv[0, 2] = rs * np.cos(ls), rs * ce * np.sin(ls), rs * se * np.sin(ls)
        s = mod2g(sv, za, zb, th)
    return T, za, zb, th, m, s

@njit
def accel(jd, r, v, flg, cr, cd, am, T, za, zb, th, m, s):
    r2 = np.sum(r * r, axis=1).reshape((-1, 1))
    rn = np.sqrt(r2)
    a = -MU_E * r / (r2 * rn)

    if flg & 7:
        gmst = (280.46061837 + 360.98564736629 * (jd - 2451545.0) + 3.87933e-4 * T * T) * D2R
        re = rz(rz(ry(rz(r, -za), th), -zb), gmst)
        xe, ye, ze = re[:, 0:1], re[:, 1:2], re[:, 2:3]
        ae = np.zeros_like(r)
        r5 = r2 * r2 * rn
        if flg & 1:
            f = 1.5 * J2 * MU_E * R_E * R_E / r5
            c = 5.0 * (ze * ze / r2) - 1.0
            ae[:, 0:1] += f * xe * c; ae[:, 1:2] += f * ye * c; ae[:, 2:3] += f * ze * (c - 2.0)
        if flg & 2:
            f = 0.5 * MU_E * J3 * (R_E ** 3) / r5
            cp = ze / rn
            c3 = 5.0 * (7.0 * cp ** 3 - 3.0 * cp) / rn
            ae[:, 0:1] += f * xe * c3; ae[:, 1:2] += f * ye * c3; ae[:, 2:3] += f * (35.0 * cp ** 4 - 30.0 * cp * cp + 3.0)
        if flg & 4:
            m3 = 3.0 * MU_E * R_E * R_E
            tt = C22 * (xe * xe - ye * ye) + 2.0 * S22 * xe * ye
            ae[:, 0:1] += m3 * (2.0 * (C22 * xe + S22 * ye) / r5 - 5.0 * xe * tt / (r5 * r2))
            ae[:, 1:2] += m3 * (2.0 * (-C22 * ye + S22 * xe) / r5 - 5.0 * ye * tt / (r5 * r2))
            ae[:, 2:3] += m3 * (-5.0 * ze * tt / (r5 * r2))
        a += mod2g(rz(ae, -gmst), za, zb, th)

    if flg & 8:
        d = m - r
        d2 = np.sum(d * d, axis=1).reshape((-1, 1))
        m2 = np.sum(m * m)
        a += MU_M * (d / (d2 * np.sqrt(d2)) - m / (m2 * np.sqrt(m2)))

    if flg & 48:
        sn2 = np.sum(s * s)
        sn = np.sqrt(sn2)
        if flg & 16:
            d = s - r
            d2 = np.sum(d * d, axis=1).reshape((-1, 1))
            a += MU_S * (d / (d2 * np.sqrt(d2)) - s / (sn2 * sn))
        if flg & 32:
            for i in range(r.shape[0]):
                cth = min(1.0, max(-1.0, (r[i, 0] * s[0, 0] + r[i, 1] * s[0, 1] + r[i, 2] * s[0, 2]) / (rn[i, 0] * sn)))
                if np.arccos(min(1.0, R_E / rn[i, 0])) + np.arccos(min(1.0, R_E / sn)) > np.arccos(cth):
                    a[i] -= (W_C / (sn2 * sn)) * (cr * am) * s[0]

    if flg & 64:
        vr = v.copy()
        vr[:, 0] += W_E * r[:, 1]; vr[:, 1] -= W_E * r[:, 0]
        vrn = np.sqrt(np.sum(vr * vr, axis=1)).reshape((-1, 1))
        a -= 0.5 * RHO0 * np.exp(-(rn - R_E) / H0) * (cd * am) * vrn * vr

    return a

@njit
def step_poly(r, v, a, j, s, t):
    t2 = t * t; t3 = t2 * t
    return (r + v * t + a * (0.5 * t2) + j * (t3 / 6.0) + s * (t2 * t2 / 24.0),
            v + a * t + j * (0.5 * t2) + s * (t3 / 6.0))

@njit
def _prop_batch(epoch_jd, svs, targets, flg, cr, cd, am, rtol, atol, h_init):
    M, n_t = svs.shape[0], len(targets)
    order = np.argsort(targets)
    ts = targets[order]
    out = np.empty((M, n_t, 6))
    r, v = svs[:, :3].copy(), svs[:, 3:].copy()
    t, dt, k, dt_max = 0.0, float(h_init), 0, float(h_init) * 4.0

    while k < n_t:
        tg = ts[k]
        if abs(tg - t) <= 1e-12:
            out[:, order[k], :3], out[:, order[k], 3:] = r, v
            k += 1; continue
        sgn = 1.0 if tg >= t else -1.0
        h = sgn * dt
        e = min(1.5, 0.2 * abs(h))
        jd0 = epoch_jd + t / 86400.0
        T, za, zb, th, m, s_vec = ephem(jd0, flg)
        a = accel(jd0, r, v, flg, cr, cd, am, T, za, zb, th, m, s_vec)
        ap1 = accel(jd0 + e / 86400.0, r + v * e + 0.5 * a * e * e, v + a * e, flg, cr, cd, am, T, za, zb, th, m, s_vec)
        am1 = accel(jd0 - e / 86400.0, r - v * e + 0.5 * a * e * e, v - a * e, flg, cr, cd, am, T, za, zb, th, m, s_vec)
        j = (ap1 - am1) / (2.0 * e)
        s = (ap1 - 2.0 * a + am1) / (e * e)
        nr, nv = step_poly(r, v, a, j, s, h)
        ah = abs(h)
        err_r = s * (ah ** 4 / 24.0) / (atol + rtol * np.maximum(np.abs(r), np.abs(nr)))
        err_v = s * (ah ** 3 / 6.0) / (atol + rtol * np.maximum(np.abs(v), np.abs(nv)))
        err = float(np.max(np.sqrt((np.sum(err_r ** 2, axis=1) + np.sum(err_v ** 2, axis=1)) / 6.0)))
        if err <= 1.0 or ah <= 1e-3:
            while k < n_t and sgn * (ts[k] - (t + h)) <= 1e-12:
                pr, pv = step_poly(r, v, a, j, s, ts[k] - t)
                out[:, order[k], :3], out[:, order[k], 3:] = pr, pv
                k += 1
            r, v, t = nr, nv, t + h
        dt = min(dt_max, dt * min(1.5, max(0.2, 0.9 * max(err, 1e-16) ** -0.25)))
    return out

def propagate(epoch_jd, svs, targets, flg=127, cr=1.0, cd=1.0, am=1e-6, rtol=1e-9, atol=1e-11, h_init=None):
    svs = np.atleast_2d(np.array(svs, dtype=float))
    targets = np.asarray(targets, dtype=float)
    out = np.empty((svs.shape[0], len(targets), 6))
    r0 = np.linalg.norm(svs[:, :3], axis=1)
    for mask in (r0 < 10000.0, (r0 >= 10000.0) & (r0 < 30000.0), r0 >= 30000.0):
        if np.any(mask):
            h0 = h_init if h_init is not None else 45.0 * (np.min(r0[mask]) / R_E) ** 1.5
            out[mask] = _prop_batch(epoch_jd, svs[mask], targets, int(flg), float(cr), float(cd), float(am), float(rtol), float(atol), float(h0))
    return out

if __name__ == "__main__":
    a, inc = 6878.14, np.radians(51.6)
    v0, P = np.sqrt(MU_E / a), 2.0 * np.pi * np.sqrt(a ** 3 / MU_E)
    sv0 = np.array([[a, 0.0, 0.0, 0.0, v0 * np.cos(inc), v0 * np.sin(inc)]])
    sv1 = propagate(2461390.5, sv0, [P], flg=0)[0, 0]
    print("2-body closure : %.3f mm" % (np.linalg.norm(sv1[:3] - sv0[0, :3]) * 1e6))

    sv2 = propagate(2461390.5, sv0, [86400.0], flg=1)[0, 0]
    h = np.cross(sv2[:3], sv2[3:])
    print("J2 RAAN num/ana: %.4f / %.4f deg" % (np.degrees(np.arctan2(h[0], -h[1])), np.degrees(-1.5 * J2 * (R_E / a) ** 2 * (2 * np.pi / P) * np.cos(inc) * 86400.0)))

    r = np.array([6778.14, 26578.14, 42164.14])
    mix = np.column_stack([r, np.zeros(3), np.zeros(3), np.zeros(3), np.sqrt(MU_E / r), np.zeros(3)])
    _ = propagate(2461390.5, mix, [10.0], flg=127, am=2e-8)
    t0 = time.time()
    out = propagate(2461390.5, mix, np.linspace(0.0, 172800.0, 8641), flg=127, am=2e-8)
    print("3-bin dense 48h: %.1f ms | %s" % ((time.time() - t0) * 1000, out.shape))
