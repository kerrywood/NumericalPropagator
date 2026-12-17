import time
import numpy as np
from sgp4.api import Satrec

# ==============================================================================
# 1. PHYSICAL & ASTRODYNAMIC CONSTANTS (Units: km, s, kg, rad)
# ==============================================================================
MU_E, R_E, W_E = 398600.4418, 6378.1366, 7.2921158553e-5          # Earth GM, equatorial radius, rotation rate
MU_M, MU_S, W_C = 4902.79981, 132712442099.0, 1.0203759306204136e14  # Moon GM, Sun GM, solar radiation constant (P_sun * AU^2)
J2, J3, J4, C22, S22 = 1.08262668e-3, -2.5326613168e-6, -1.61962159e-6, 1.57446037e-6, -9.03803807e-7  # Earth gravity harmonics
D2R = np.pi / 180.0

# Piecewise exponential atmosphere table (Vallado Table 8-4, converted to kg/km^3)
ATMO_TABLE = np.array([
    [   0.0, 1.225e9,   7.249],
    [  25.0, 3.899e7,   6.349],
    [  30.0, 1.774e7,   6.682],
    [  40.0, 3.972e6,   7.554],
    [  50.0, 1.057e6,   8.382],
    [  60.0, 3.206e5,   7.714],
    [  70.0, 8.770e4,   6.549],
    [  80.0, 1.905e4,   5.799],
    [  90.0, 3.396e3,   5.382],
    [ 100.0, 5.297e2,   5.877],
    [ 110.0, 9.661e1,   7.263],
    [ 120.0, 2.438e1,   9.473],
    [ 130.0, 8.484e0,  12.636],
    [ 140.0, 3.845e0,  16.149],
    [ 150.0, 2.070e0,  22.523],
    [ 180.0, 5.464e-1, 29.740],
    [ 200.0, 2.789e-1, 37.105],
    [ 250.0, 7.248e-2, 45.546],
    [ 300.0, 2.418e-2, 53.628],
    [ 350.0, 9.518e-3, 53.298],
    [ 400.0, 3.725e-3, 58.515],
    [ 450.0, 1.585e-3, 60.828],
    [ 500.0, 6.967e-4, 63.822],
    [ 600.0, 1.454e-4, 71.835],
    [ 700.0, 3.614e-5, 88.667],
    [ 800.0, 1.170e-5, 124.64],
    [ 900.0, 5.245e-6, 181.05],
    [1000.0, 3.019e-6, 268.00],
])
_ATMO_H0 = ATMO_TABLE[:, 0].copy()
_ATMO_RHO0 = ATMO_TABLE[:, 1].copy()
_ATMO_INV_H = (1.0 / ATMO_TABLE[:, 2]).copy()

def atmo_density(h):
    """Vectorized piecewise exponential atmospheric density (kg/km^3) for altitude `h` (km)."""
    idx = np.clip(np.searchsorted(_ATMO_H0, h, side="right") - 1, 0, len(_ATMO_H0) - 1)
    rho = _ATMO_RHO0[idx] * np.exp(-(np.maximum(h, 0.0) - _ATMO_H0[idx]) * _ATMO_INV_H[idx])
    return np.where(h > 2500.0, 0.0, rho)

# Bitmask flags to toggle individual perturbation forces
class F:
    NONE, J2, J3, J22, MOON, SUN, SRP, DRAG = 0, 1, 2, 4, 8, 16, 32, 64
    GRAV, BODY, ALL = 7, 24, 127

# ==============================================================================
# 2. FUSED 3x3 ROTATIONS & EPHEMERIS
# ==============================================================================
def _rot_mod2g(za, zb, th):
    """Build single 3x3 orthogonal matrix transforming Mean-of-Date (MOD) -> J2000."""
    ca, sa = np.cos(za), np.sin(za)
    cb, sb = np.cos(zb), np.sin(zb)
    ct, st = np.cos(th), np.sin(th)
    return np.array([
        [ca*ct*cb - sa*sb,  ca*ct*sb + sa*cb, -ca*st],
        [-sa*ct*cb - ca*sb, -sa*ct*sb + ca*cb,  sa*st],
        [st*cb,             st*sb,             ct],
    ])

def _rot_j2e(za, zb, th, gmst):
    """Build single 3x3 orthogonal matrix transforming J2000 -> Earth-Fixed (ECEF)."""
    cg, sg = np.cos(gmst), np.sin(gmst)
    R_g2m = _rot_mod2g(za, zb, th).T
    R_m2e = np.array([[cg, sg, 0.0], [-sg, cg, 0.0], [0.0, 0.0, 1.0]])
    return R_m2e @ R_g2m

def ephem(jd, flg):
    """Compute J2000 precession angles and Sun/Moon J2000 positions (km) at Julian Date `jd`."""
    T = (jd - 2451545.0) / 36525.0
    za = ((2306.2181 * T + 0.30188 * T * T) / 3600.0) * D2R
    zb = ((2306.2181 * T + 1.09468 * T * T) / 3600.0) * D2R
    th = ((2004.3109 * T - 0.42665 * T * T) / 3600.0) * D2R
    eps = (23.439291 - 0.0130042 * T) * D2R
    ce, se = np.cos(eps), np.sin(eps)
    ms = (357.5291092 + 35999.05034 * T) * D2R
    m = s = None

    if flg & (F.MOON | F.SUN | F.SRP):
        R_m2g = _rot_mod2g(za, zb, th)
        if flg & F.MOON:
            lm, mm = (218.32 + 481267.8813 * T) * D2R, (134.96 + 477198.8676 * T) * D2R
            fm, dm = (93.27 + 483202.0175 * T) * D2R, (297.85 + 445267.1115 * T) * D2R
            lon = lm + D2R * (6.29 * np.sin(mm) - 1.27 * np.sin(mm - 2 * dm) + 0.66 * np.sin(2 * dm) + 0.21 * np.sin(2 * mm) - 0.19 * np.sin(ms) - 0.11 * np.sin(2 * fm))
            lat = D2R * (5.13 * np.sin(fm) + 0.28 * np.sin(mm + fm) - 0.28 * np.sin(fm - mm) - 0.17 * np.sin(fm - 2 * dm))
            par = D2R * (0.9508 + 0.0518 * np.cos(mm) + 0.0095 * np.cos(mm - 2 * dm) + 0.0078 * np.cos(2 * dm) + 0.0028 * np.cos(2 * mm))
            rm = R_E / np.sin(par)
            cl, sl, cb, sb = np.cos(lon), np.sin(lon), np.cos(lat), np.sin(lat)
            m = R_m2g @ (rm * np.array([cb * cl, ce * cb * sl - se * sb, se * cb * sl + ce * sb]))

        if flg & (F.SUN | F.SRP):
            ls = (280.460 + 36000.771 * T) * D2R + D2R * (1.914666471 * np.sin(ms) + 0.019994643 * np.sin(2 * ms))
            rs = (1.000140612 - 0.016708617 * np.cos(ms) - 0.000139589 * np.cos(2 * ms)) * 149597870.7
            s = R_m2g @ (rs * np.array([np.cos(ls), ce * np.sin(ls), se * np.sin(ls)]))

    return T, za, zb, th, m, s

# ==============================================================================
# 3. OPTIMIZED COWELL PERTURBATION ACCELERATION MODEL
# ==============================================================================
def accel(jd, r, v, flg, cr, cd, am, T, za, zb, th, m, s):
    """Compute total inertial J2000 acceleration (km/s^2) using fused 3x3 rotations and inline norms."""
    rx, ry_, rz_ = r[:, 0], r[:, 1], r[:, 2]
    r2 = rx * rx + ry_ * ry_ + rz_ * rz_
    rn = np.sqrt(r2)
    inv_r3 = -MU_E / (r2 * rn)
    a = r * inv_r3[:, None]

    # --- Non-Spherical Earth Gravity (Zonal J2, J3, J4 & Tesseral C22/S22) ---
    if flg & F.GRAV:
        gmst = (280.46061837 + 360.98564736629 * (jd - 2451545.0) + 3.87933e-4 * T * T) * D2R
        R_j2e = _rot_j2e(za, zb, th, gmst)
        re = r @ R_j2e.T
        xe, ye, ze = re[:, 0], re[:, 1], re[:, 2]
        ae = np.zeros_like(r)
        r5 = r2 * r2 * rn
        inv_r5 = 1.0 / r5

        if flg & F.J2:
            f = (1.5 * J2 * MU_E * R_E * R_E) * inv_r5
            ze2_r2 = (ze * ze) / r2
            c = 5.0 * ze2_r2 - 1.0
            ae[:, 0] += f * xe * c
            ae[:, 1] += f * ye * c
            ae[:, 2] += f * ze * (c - 2.0)

            f4 = (-0.625 * MU_E * J4 * (R_E ** 4)) * (inv_r5 / r2)
            p4_xy = 63.0 * ze2_r2 * ze2_r2 - 42.0 * ze2_r2 + 3.0
            ae[:, 0] += f4 * xe * p4_xy
            ae[:, 1] += f4 * ye * p4_xy
            ae[:, 2] += f4 * ze * (63.0 * ze2_r2 * ze2_r2 - 70.0 * ze2_r2 + 15.0)

        if flg & F.J3:
            f = (0.5 * MU_E * J3 * (R_E ** 3)) * inv_r5
            cp = ze / rn
            c3 = 5.0 * (7.0 * cp * cp * cp - 3.0 * cp) / rn
            ae[:, 0] += f * xe * c3
            ae[:, 1] += f * ye * c3
            ae[:, 2] += f * (35.0 * cp * cp * cp * cp - 30.0 * cp * cp + 3.0)

        if flg & F.J22:
            m3 = 3.0 * MU_E * R_E * R_E
            tt = C22 * (xe * xe - ye * ye) + 2.0 * S22 * xe * ye
            inv_r7 = inv_r5 / r2
            ae[:, 0] += m3 * (2.0 * (C22 * xe + S22 * ye) * inv_r5 - 5.0 * xe * tt * inv_r7)
            ae[:, 1] += m3 * (2.0 * (-C22 * ye + S22 * xe) * inv_r5 - 5.0 * ye * tt * inv_r7)
            ae[:, 2] += m3 * (-5.0 * ze * tt * inv_r7)

        a += ae @ R_j2e

    # --- Third-Body Lunar Gravity ---
    if flg & F.MOON:
        dx, dy, dz = m[0] - rx, m[1] - ry_, m[2] - rz_
        d2 = dx * dx + dy * dy + dz * dz
        m2 = m[0] * m[0] + m[1] * m[1] + m[2] * m[2]
        m_term = m / (m2 * np.sqrt(m2))
        inv_d3 = 1.0 / (d2 * np.sqrt(d2))
        a[:, 0] += MU_M * (dx * inv_d3 - m_term[0])
        a[:, 1] += MU_M * (dy * inv_d3 - m_term[1])
        a[:, 2] += MU_M * (dz * inv_d3 - m_term[2])

    # --- Third-Body Solar Gravity & Conical Umbra/Penumbra SRP ---
    if flg & (F.SUN | F.SRP):
        sn2 = s[0] * s[0] + s[1] * s[1] + s[2] * s[2]
        sn = np.sqrt(sn2)
        dx, dy, dz = s[0] - rx, s[1] - ry_, s[2] - rz_
        d2 = dx * dx + dy * dy + dz * dz
        dsn = np.sqrt(d2)

        if flg & F.SUN:
            s_term = s / (sn2 * sn)
            inv_d3 = 1.0 / (d2 * dsn)
            a[:, 0] += MU_S * (dx * inv_d3 - s_term[0])
            a[:, 1] += MU_S * (dy * inv_d3 - s_term[1])
            a[:, 2] += MU_S * (dz * inv_d3 - s_term[2])

        if flg & F.SRP:
            a_s = np.arcsin(np.minimum(1.0, 696000.0 / dsn))
            a_e = np.arcsin(np.minimum(1.0, R_E / rn))
            r_dot_ds = rx * dx + ry_ * dy + rz_ * dz
            th_es = np.arccos(np.clip(-r_dot_ds / (rn * dsn), -1.0, 1.0))
            nu = np.ones_like(dsn)
            nu[th_es <= np.maximum(0.0, a_e - a_s)] = 0.0
            p = (th_es > np.abs(a_e - a_s)) & (th_es < (a_e + a_s))
            if np.any(p):
                x = (th_es[p]**2 + a_s[p]**2 - a_e[p]**2) / (2.0 * th_es[p])
                y = np.sqrt(np.maximum(0.0, a_s[p]**2 - x**2))
                A = a_s[p]**2 * np.arccos(np.clip(x / a_s[p], -1.0, 1.0)) + a_e[p]**2 * np.arccos(np.clip((th_es[p] - x) / a_e[p], -1.0, 1.0)) - th_es[p] * y
                nu[p] = 1.0 - A / (np.pi * a_s[p]**2)
            srp_fac = (W_C / (d2 * dsn)) * (cr * am) * nu
            a[:, 0] -= srp_fac * dx
            a[:, 1] -= srp_fac * dy
            a[:, 2] -= srp_fac * dz

    # --- Atmospheric Drag ---
    if flg & F.DRAG:
        rho = atmo_density(rn - R_E)
        if np.any(rho > 0.0):
            vrx = v[:, 0] + W_E * ry_
            vry = v[:, 1] - W_E * rx
            vrz = v[:, 2]
            vr_norm = np.sqrt(vrx * vrx + vry * vry + vrz * vrz)
            drag_fac = 0.5 * rho * (cd * am) * vr_norm
            a[:, 0] -= drag_fac * vrx
            a[:, 1] -= drag_fac * vry
            a[:, 2] -= drag_fac * vrz

    return a

# ==============================================================================
# 4. ADAPTIVE DORMAND-PRINCE RK45 INTEGRATOR WITH SUB-BATCH CHUNKING
# ==============================================================================
def _rk45_batch(epoch_jd, svs, targets, flg, cr, cd, am, rtol, atol, h_init):
    """Integrate a batch of M state vectors `svs` to `targets` (seconds from epoch)."""
    M, n_t = svs.shape[0], len(targets)
    order = np.argsort(targets)
    ts = targets[order]
    out = np.empty((M, n_t, 6))
    r, v = svs[:, :3].copy(), svs[:, 3:].copy()
    t, dt, k = 0.0, float(h_init), 0
    rejected = False

    a1 = accel(epoch_jd, r, v, flg, cr, cd, am, *ephem(epoch_jd, flg))

    while k < n_t:
        if abs(ts[k] - t) <= 1e-12:
            out[:, order[k], :3], out[:, order[k], 3:] = r, v
            k += 1
            continue

        sgn = 1.0 if ts[k] >= t else -1.0
        h = sgn * dt
        jd0 = epoch_jd + t / 86400.0

        def f(c, dr, dv):
            jdc = jd0 + c * h / 86400.0
            return accel(jdc, r + h * dr, v + h * dv, flg, cr, cd, am, *ephem(jdc, flg))

        v2 = v + (1/5)*h*a1
        a2 = f(1/5, (1/5)*v, (1/5)*a1)

        v3 = v + h*((3/40)*a1 + (9/40)*a2)
        a3 = f(3/10, (3/40)*v + (9/40)*v2, (3/40)*a1 + (9/40)*a2)

        v4 = v + h*((44/45)*a1 - (56/15)*a2 + (32/9)*a3)
        a4 = f(4/5, (44/45)*v - (56/15)*v2 + (32/9)*v3, (44/45)*a1 - (56/15)*a2 + (32/9)*a3)

        v5 = v + h*((19372/6561)*a1 - (25360/2187)*a2 + (64448/6561)*a3 - (212/729)*a4)
        a5 = f(8/9, (19372/6561)*v - (25360/2187)*v2 + (64448/6561)*v3 - (212/729)*v4,
               (19372/6561)*a1 - (25360/2187)*a2 + (64448/6561)*a3 - (212/729)*a4)

        v6 = v + h*((9017/3168)*a1 - (355/33)*a2 + (46732/5247)*a3 + (49/176)*a4 - (5103/18656)*a5)
        a6 = f(1.0, (9017/3168)*v - (355/33)*v2 + (46732/5247)*v3 + (49/176)*v4 - (5103/18656)*v5,
               (9017/3168)*a1 - (355/33)*a2 + (46732/5247)*a3 + (49/176)*a4 - (5103/18656)*a5)

        nr = r + h * ((35/384)*v + (500/1113)*v3 + (125/192)*v4 - (2187/6784)*v5 + (11/84)*v6)
        nv = v + h * ((35/384)*a1 + (500/1113)*a3 + (125/192)*a4 - (2187/6784)*a5 + (11/84)*a6)

        jd_e = jd0 + h / 86400.0
        a7 = accel(jd_e, nr, nv, flg, cr, cd, am, *ephem(jd_e, flg))

        er = h * ((71/57600)*v - (71/16695)*v3 + (71/1920)*v4 - (17253/339200)*v5 + (22/525)*v6 - (1/40)*nv)
        ev = h * ((71/57600)*a1 - (71/16695)*a3 + (71/1920)*a4 - (17253/339200)*a5 + (22/525)*a6 - (1/40)*a7)
        sc_r = atol + rtol * np.maximum(np.abs(r), np.abs(nr))
        sc_v = atol + rtol * np.maximum(np.abs(v), np.abs(nv))
        err_vec = ((er / sc_r) ** 2).sum(axis=1) + ((ev / sc_v) ** 2).sum(axis=1)
        err = float(np.sqrt(err_vec.max() / 6.0))

        if err <= 1.0 or abs(h) <= 1e-3:
            end = k
            while end < n_t and sgn * (ts[end] - (t + h)) <= 1e-12:
                end += 1
            if end > k:
                s = ((ts[k:end] - t) / h)[:, None, None]
                s2, s3 = s * s, s * s * s
                s4, s5 = s2 * s2, s3 * s2

                h2 = h * h
                c0 = 1.0 - 10.0*s3 + 15.0*s4 - 6.0*s5
                c1 = h * (s - 6.0*s3 + 8.0*s4 - 3.0*s5)
                c2 = 0.5 * h2 * (s2 - 3.0*s3 + 3.0*s4 - s5)
                c3 = 10.0*s3 - 15.0*s4 + 6.0*s5
                c4 = h * (-4.0*s3 + 7.0*s4 - 3.0*s5)
                c5 = 0.5 * h2 * (s3 - 2.0*s4 + s5)
                pr = c0*r + c1*v + c2*a1 + c3*nr + c4*nv + c5*a7

                b1 = s * (1.0 + s * (-1337/480 + s * (1039/360 + s * (-1163/1152))))
                b3 = s2 * (4216/1113 + s * (-18728/3339 + s * (7580/3339)))
                b4 = s2 * (-27/16 + s * (9/2 + s * (-415/192)))
                b5 = s2 * (2187/8480 + s * (-2673/2120 + s * (8991/6784)))
                b6 = s2 * (-33/35 + s * (319/105 + s * (-187/84)))
                b7 = s2 * (5/4 + s * (-7/2 + s * (5/2)))
                pv = v + h * (b1*a1 + b3*a3 + b4*a4 + b5*a5 + b6*a6 + b7*a7)

                out[:, order[k:end], :3] = np.swapaxes(pr, 0, 1)
                out[:, order[k:end], 3:] = np.swapaxes(pv, 0, 1)
                k = end

            r, v, a1, t = nr, nv, a7, t + h
            max_fac = 1.0 if rejected else 2.5
            rejected = False
        else:
            max_fac = 1.0
            rejected = True

        dt *= min(max_fac, max(0.2, 0.9 * max(err, 1e-16) ** -0.2))

    return out

def propagate(epoch_jd, svs, targets, flg=F.ALL, cr=1.0, cd=1.0, am=1e-6, rtol=1e-8, atol=1e-10, h_init=None, chunk_size=32):
    """Group satellites by altitude and sub-batch into `chunk_size` chunks to prevent eclipse step-throttling."""
    svs = np.atleast_2d(np.array(svs, dtype=float))
    targets = np.asarray(targets, dtype=float)
    out = np.empty((svs.shape[0], len(targets), 6))
    r0 = np.linalg.norm(svs[:, :3], axis=1)
    v0 = np.linalg.norm(svs[:, 3:], axis=1)
    a_sma = 1.0 / np.maximum(1e-9, 2.0 / r0 - (v0 * v0) / MU_E)
    rp = a_sma * (1.0 - np.sqrt(np.maximum(0.0, 1.0 - np.sum(np.cross(svs[:, :3], svs[:, 3:]) ** 2, axis=1) / (MU_E * a_sma))))
    for mask in (rp < 10000.0, (rp >= 10000.0) & (rp < 30000.0), rp >= 30000.0):
        idx = np.flatnonzero(mask)
        if len(idx) > 0:
            phase = np.arctan2(svs[idx, 2], np.hypot(svs[idx, 0], svs[idx, 1]))
            idx = idx[np.argsort(phase)]
            for start in range(0, len(idx), chunk_size):
                sub = idx[start:start + chunk_size]
                h0 = h_init if h_init is not None else 60.0 * (np.min(rp[sub]) / R_E) ** 1.5
                out[sub] = _rk45_batch(epoch_jd, svs[sub], targets, flg, cr, cd, am, rtol, atol, h0)
    return out

# ==============================================================================
# 5. TLE INITIALIZATION (SGP4 Osculating State + TEME -> J2000 Frame Rotation)
# ==============================================================================
def tle_to_sv(l1, l2):
    """Evaluate TLE at epoch via SGP4 (TEME) and rotate to J2000/GCRF via Equation of Equinoxes + Precession."""
    sat = Satrec.twoline2rv(l1, l2)
    jd = sat.jdsatepoch + sat.jdsatepochF
    _, r, v = sat.sgp4(sat.jdsatepoch, sat.jdsatepochF)
    T, za, zb, th, _, _ = ephem(jd, 0)
    om = (125.04452 - 1934.136261 * T) * D2R
    L = (280.4665 + 36000.7698 * T) * D2R
    eps = (23.439291 - 0.0130042 * T) * D2R
    dpsi = (-17.20 * np.sin(om) - 1.32 * np.sin(2 * L)) / 3600.0 * D2R
    eq = dpsi * np.cos(eps)
    cg, sg = np.cos(-eq), np.sin(-eq)
    R_teme2mod = np.array([[cg, sg, 0.0], [-sg, cg, 0.0], [0.0, 0.0, 1.0]])
    R_tot = _rot_mod2g(za, zb, th) @ R_teme2mod
    sv = np.concatenate([R_tot @ np.array(r), R_tot @ np.array(v)])
    return jd, sv, sat.a * R_E, sat.ecco, sat.inclo

# ==============================================================================
# 6. BENCHMARK & ACCURACY VERIFICATION
# ==============================================================================
def make_constellation(n_sats, seed=42):
    rng = np.random.default_rng(seed)
    n_leo = int(0.7 * n_sats)
    n_meo = int(0.2 * n_sats)
    n_geo = n_sats - n_leo - n_meo
    a = np.concatenate([rng.uniform(R_E + 400.0, R_E + 1200.0, n_leo), rng.uniform(20000.0, 27000.0, n_meo), rng.normal(42164.0, 50.0, n_geo)])
    ecc = np.concatenate([rng.uniform(0.0, 0.02, n_leo), rng.uniform(0.0, 0.03, n_meo), rng.uniform(0.0, 0.002, n_geo)])
    inc = np.concatenate([rng.uniform(0.0, np.pi, n_leo), rng.uniform(0.8, 1.1, n_meo), rng.uniform(0.0, 0.05, n_geo)])
    raan, argp, nu = rng.uniform(0.0, 2.0 * np.pi, n_sats), rng.uniform(0.0, 2.0 * np.pi, n_sats), rng.uniform(0.0, 2.0 * np.pi, n_sats)
    p = a * (1.0 - ecc ** 2)
    rm = p / (1.0 + ecc * np.cos(nu))
    rx_p, ry_p = rm * np.cos(nu), rm * np.sin(nu)
    fac = np.sqrt(MU_E / p)
    vx_p, vy_p = -fac * np.sin(nu), fac * (ecc + np.cos(nu))
    cO, sO, ci, si, cw, sw = np.cos(raan), np.sin(raan), np.cos(inc), np.sin(inc), np.cos(argp), np.sin(argp)
    r = np.column_stack([(cO*cw - sO*sw*ci)*rx_p + (-cO*sw - sO*cw*ci)*ry_p, (sO*cw + cO*sw*ci)*rx_p + (-sO*sw + cO*cw*ci)*ry_p, (sw*si)*rx_p + (cw*si)*ry_p])
    v = np.column_stack([(cO*cw - sO*sw*ci)*vx_p + (-cO*sw - sO*cw*ci)*vy_p, (sO*cw + cO*sw*ci)*vx_p + (-sO*sw + cO*cw*ci)*vy_p, (sw*si)*vx_p + (cw*si)*vy_p])
    return np.hstack([r, v])

if __name__ == "__main__":
    epoch_jd = 2461000.5
    targets = np.arange(0.0, 86400.0 + 60.0, 60.0)
    _ = propagate(epoch_jd, make_constellation(4), [0.0, 600.0], flg=F.ALL)

    print("=== Optimized Batch Scaling Benchmark (1.0 day, 1441 pts/sat, F.ALL) ===")
    print(f"{'Batch (M)':>10} | {'Wall Time (s)':>13} | {'ms / sat':>10} | {'Sat-Days / sec':>15}")
    print("-" * 58)
    for M in (1, 10, 100, 500, 1000, 2500):
        svs = make_constellation(M)
        t0 = time.perf_counter()
        _ = propagate(epoch_jd, svs, targets, flg=F.ALL, am=2e-8)
        dt = time.perf_counter() - t0
        print(f"{M:10d} | {dt:13.4f} | {(dt / M) * 1000.0:10.3f} | {M / dt:15.1f}")
