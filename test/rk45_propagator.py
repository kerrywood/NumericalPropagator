import time
import numpy as np

MU_E, R_E, W_E = 398600.4418, 6378.1366, 7.2921158553e-5
MU_M, MU_S, W_C = 4902.79981, 132712442099.0, 1.0203759306204136e14
J2, J3, C22, S22 = 1.08262668e-3, -2.5326613168e-6, 1.57446037e-6, -9.03803807e-7
RHO0, H0, D2R = 1.3e9, 8.5, np.pi / 180.0

def rz(v, a):
    c, s = np.cos(a), np.sin(a)
    out = np.empty_like(v)
    out[:, 0], out[:, 1], out[:, 2] = c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1], v[:, 2]
    return out

def ry(v, a):
    c, s = np.cos(a), np.sin(a)
    out = np.empty_like(v)
    out[:, 0], out[:, 1], out[:, 2] = c * v[:, 0] - s * v[:, 2], v[:, 1], s * v[:, 0] + c * v[:, 2]
    return out

def mod2g(u, za, zb, th):
    return rz(ry(rz(u, zb), -th), za)

def ephem(jd, flg):
    T = (jd - 2451545.0) / 36525.0
    za = ((2306.2181 * T + 0.30188 * T * T) / 3600.0) * D2R
    zb = ((2306.2181 * T + 1.09468 * T * T) / 3600.0) * D2R
    th = ((2004.3109 * T - 0.42665 * T * T) / 3600.0) * D2R
    eps = (23.439291 - 0.0130042 * T) * D2R
    ce, se = np.cos(eps), np.sin(eps)
    ms = (357.5291092 + 35999.05034 * T) * D2R
    m = s = None
    if flg & 8:
        lm, mm = (218.32 + 481267.8813 * T) * D2R, (134.96 + 477198.8676 * T) * D2R
        fm, dm = (93.27 + 483202.0175 * T) * D2R, (297.85 + 445267.1115 * T) * D2R
        lon = lm + D2R * (6.29 * np.sin(mm) - 1.27 * np.sin(mm - 2 * dm) + 0.66 * np.sin(2 * dm) + 0.21 * np.sin(2 * mm) - 0.19 * np.sin(ms) - 0.11 * np.sin(2 * fm))
        lat = D2R * (5.13 * np.sin(fm) + 0.28 * np.sin(mm + fm) - 0.28 * np.sin(fm - mm) - 0.17 * np.sin(fm - 2 * dm))
        par = D2R * (0.9508 + 0.0518 * np.cos(mm) + 0.0095 * np.cos(mm - 2 * dm) + 0.0078 * np.cos(2 * dm) + 0.0028 * np.cos(2 * mm))
        rm = R_E / np.sin(par)
        cl, sl, cb, sb = np.cos(lon), np.sin(lon), np.cos(lat), np.sin(lat)
        m = mod2g(rm * np.array([[cb * cl, ce * cb * sl - se * sb, se * cb * sl + ce * sb]]), za, zb, th)
    if flg & 48:
        ls = (280.460 + 36000.771 * T) * D2R + D2R * (1.914666471 * np.sin(ms) + 0.019994643 * np.sin(2 * ms))
        rs = (1.000140612 - 0.016708617 * np.cos(ms) - 0.000139589 * np.cos(2 * ms)) * 149597870.7
        s = mod2g(rs * np.array([[np.cos(ls), ce * np.sin(ls), se * np.sin(ls)]]), za, zb, th)
    return T, za, zb, th, m, s

def accel(jd, r, v, flg, cr, cd, am, T, za, zb, th, m, s):
    r2 = np.sum(r * r, axis=1, keepdims=True)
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
        d2 = np.sum(d * d, axis=1, keepdims=True)
        m2 = float(np.sum(m * m))
        a += MU_M * (d / (d2 * np.sqrt(d2)) - m / (m2 * np.sqrt(m2)))

    if flg & 48:
        sn2 = float(np.sum(s * s))
        sn = np.sqrt(sn2)
        if flg & 16:
            d = s - r
            d2 = np.sum(d * d, axis=1, keepdims=True)
            a += MU_S * (d / (d2 * np.sqrt(d2)) - s / (sn2 * sn))
        if flg & 32:
            cth = np.clip(np.dot(r, s[0]) / (rn[:, 0] * sn), -1.0, 1.0)
            lit = (np.arccos(np.minimum(1.0, R_E / rn[:, 0])) + np.arccos(min(1.0, R_E / sn))) > np.arccos(cth)
            a[lit] -= (W_C / (sn2 * sn)) * (cr * am) * s[0]

    if flg & 64:
        vr = v.copy()
        vr[:, 0] += W_E * r[:, 1]; vr[:, 1] -= W_E * r[:, 0]
        a -= 0.5 * RHO0 * np.exp(-(rn - R_E) / H0) * (cd * am) * np.sqrt(np.sum(vr * vr, axis=1, keepdims=True)) * vr

    return a

def _rk45_batch(epoch_jd, svs, targets, flg, cr, cd, am, rtol, atol, h_init):
    M, n_t = svs.shape[0], len(targets)
    order = np.argsort(targets)
    ts = targets[order]
    out = np.empty((M, n_t, 6))
    r, v = svs[:, :3].copy(), svs[:, 3:].copy()
    t, dt, k = 0.0, float(h_init), 0
    eph = ephem(epoch_jd, flg)
    a1 = accel(epoch_jd, r, v, flg, cr, cd, am, *eph)

    while k < n_t:
        if abs(ts[k] - t) <= 1e-12:
            out[:, order[k], :3], out[:, order[k], 3:] = r, v
            k += 1; continue
        sgn = 1.0 if ts[k] >= t else -1.0
        h = sgn * dt
        jd0 = epoch_jd + t / 86400.0
        f = lambda c, dr, dv: accel(jd0 + c * h / 86400.0, r + h * dr, v + h * dv, flg, cr, cd, am, *eph)

        v2 = v + (1.0/5.0)*h*a1; a2 = f(1.0/5.0, (1.0/5.0)*v, (1.0/5.0)*a1)
        v3 = v + h*((3.0/40.0)*a1 + (9.0/40.0)*a2); a3 = f(3.0/10.0, (3.0/40.0)*v + (9.0/40.0)*v2, (3.0/40.0)*a1 + (9.0/40.0)*a2)
        v4 = v + h*((44.0/45.0)*a1 - (56.0/15.0)*a2 + (32.0/9.0)*a3); a4 = f(4.0/5.0, (44.0/45.0)*v - (56.0/15.0)*v2 + (32.0/9.0)*v3, (44.0/45.0)*a1 - (56.0/15.0)*a2 + (32.0/9.0)*a3)
        v5 = v + h*((19372.0/6561.0)*a1 - (25360.0/2187.0)*a2 + (64448.0/6561.0)*a3 - (212.0/729.0)*a4); a5 = f(8.0/9.0, (19372.0/6561.0)*v - (25360.0/2187.0)*v2 + (64448.0/6561.0)*v3 - (212.0/729.0)*v4, (19372.0/6561.0)*a1 - (25360.0/2187.0)*a2 + (64448.0/6561.0)*a3 - (212.0/729.0)*a4)
        v6 = v + h*((9017.0/3168.0)*a1 - (355.0/33.0)*a2 + (46732.0/5247.0)*a3 + (49.0/176.0)*a4 - (5103.0/18656.0)*a5); a6 = f(1.0, (9017.0/3168.0)*v - (355.0/33.0)*v2 + (46732.0/5247.0)*v3 + (49.0/176.0)*v4 - (5103.0/18656.0)*v5, (9017.0/3168.0)*a1 - (355.0/33.0)*a2 + (46732.0/5247.0)*v3 + (49.0/176.0)*a4 - (5103.0/18656.0)*a5)

        nr = r + h * ((35.0/384.0)*v + (500.0/1113.0)*v3 + (125.0/192.0)*v4 - (2187.0/6784.0)*v5 + (11.0/84.0)*v6)
        nv = v + h * ((35.0/384.0)*a1 + (500.0/1113.0)*a3 + (125.0/192.0)*a4 - (2187.0/6784.0)*a5 + (11.0/84.0)*a6)
        eph_e = ephem(jd0 + h / 86400.0, flg)
        a7 = accel(jd0 + h / 86400.0, nr, nv, flg, cr, cd, am, *eph_e)

        er = h * ((71.0/57600.0)*v - (71.0/16695.0)*v3 + (71.0/1920.0)*v4 - (17253.0/339200.0)*v5 + (22.0/525.0)*v6 - (1.0/40.0)*nv)
        ev = h * ((71.0/57600.0)*a1 - (71.0/16695.0)*a3 + (71.0/1920.0)*a4 - (17253.0/339200.0)*a5 + (22.0/525.0)*a6 - (1.0/40.0)*a7)
        sc_r = atol + rtol * np.maximum(np.abs(r), np.abs(nr))
        sc_v = atol + rtol * np.maximum(np.abs(v), np.abs(nv))
        err = float(np.max(np.sqrt((np.sum((er / sc_r) ** 2, axis=1) + np.sum((ev / sc_v) ** 2, axis=1)) / 6.0)))

        if err <= 1.0 or abs(h) <= 1e-3:
            end = k
            while end < n_t and sgn * (ts[end] - (t + h)) <= 1e-12:
                end += 1
            if end > k:
                s = ((ts[k:end] - t) / h)[:, None, None]
                s2 = s * s; s3 = s2 * s
                pr = (2*s3 - 3*s2 + 1)*r + (s3 - 2*s2 + s)*h*v + (-2*s3 + 3*s2)*nr + (s3 - s2)*h*nv
                pv = (2*s3 - 3*s2 + 1)*v + (s3 - 2*s2 + s)*h*a1 + (-2*s3 + 3*s2)*nv + (s3 - s2)*h*a7
                out[:, order[k:end], :3] = np.swapaxes(pr, 0, 1)
                out[:, order[k:end], 3:] = np.swapaxes(pv, 0, 1)
                k = end
            r, v, a1, eph, t = nr, nv, a7, eph_e, t + h
        dt *= min(2.5, max(0.2, 0.9 * max(err, 1e-16) ** -0.2))
    return out

def propagate(epoch_jd, svs, targets, flg=127, cr=1.0, cd=1.0, am=1e-6, rtol=1e-8, atol=1e-10, h_init=None):
    svs = np.atleast_2d(np.array(svs, dtype=float))
    targets = np.asarray(targets, dtype=float)
    out = np.empty((svs.shape[0], len(targets), 6))
    r0 = np.linalg.norm(svs[:, :3], axis=1)
    v0 = np.linalg.norm(svs[:, 3:], axis=1)
    a_sma = 1.0 / np.maximum(1e-9, 2.0 / r0 - (v0 * v0) / MU_E)
    rp = a_sma * (1.0 - np.sqrt(np.maximum(0.0, 1.0 - np.sum(np.cross(svs[:, :3], svs[:, 3:]) ** 2, axis=1) / (MU_E * a_sma))))
    for mask in (rp < 10000.0, (rp >= 10000.0) & (rp < 30000.0), rp >= 30000.0):
        if np.any(mask):
            h0 = h_init if h_init is not None else 60.0 * (np.min(rp[mask]) / R_E) ** 1.5
            out[mask] = _rk45_batch(epoch_jd, svs[mask], targets, flg, cr, cd, am, rtol, atol, h0)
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

    # 3-bin dense 48h test including GTO (rp=6678 km, ra=42164 km) + MEO + GEO
    r_p = np.array([6678.14, 26578.14, 42164.14])
    r_a = np.array([42164.14, 26578.14, 42164.14])
    v_p = np.sqrt(MU_E * (2.0 / r_p - 2.0 / (r_p + r_a)))
    mix = np.column_stack([r_p, np.zeros(3), np.zeros(3), np.zeros(3), v_p, np.zeros(3)])
    t0 = time.time()
    out = propagate(2461390.5, mix, np.linspace(0.0, 172800.0, 8641), flg=127, am=2e-8)
    print("GTO/MEO/GEO 48h: %.1f ms | %s" % ((time.time() - t0) * 1000, out.shape))
