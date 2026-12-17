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
# Columns: [base altitude h0 (km), nominal density rho0 (kg/km^3), scale height H (km)]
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

def atmo_density(h):
    """Vectorized piecewise exponential atmospheric density (kg/km^3) for altitude `h` (km)."""
    idx = np.clip(np.searchsorted(ATMO_TABLE[:, 0], h, side="right") - 1, 0, len(ATMO_TABLE) - 1)
    h0, rho0, H = ATMO_TABLE[idx, 0], ATMO_TABLE[idx, 1], ATMO_TABLE[idx, 2]
    rho = rho0 * np.exp(-(np.maximum(h, 0.0) - h0) / H)
    return np.where(h > 2500.0, 0.0, rho)

# Bitmask flags to toggle individual perturbation forces
class F:
    NONE, J2, J3, J22, MOON, SUN, SRP, DRAG = 0, 1, 2, 4, 8, 16, 32, 64
    GRAV, BODY, ALL = 7, 24, 127  # Preset combinations: non-spherical gravity (7), 3rd-body (24), all forces (127)

# ==============================================================================
# 2. COORDINATE TRANSFORMATIONS & LOW-PRECISION EPHEMERIS
# ==============================================================================
def rz(v, a):
    """Passive rotation of Nx3 vectors `v` around the Z-axis by angle `a` (rad)."""
    c, s = np.cos(a), np.sin(a)
    o = np.empty_like(v)
    o[:, 0], o[:, 1], o[:, 2] = c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1], v[:, 2]
    return o

def ry(v, a):
    """Passive rotation of Nx3 vectors `v` around the Y-axis by angle `a` (rad)."""
    c, s = np.cos(a), np.sin(a)
    o = np.empty_like(v)
    o[:, 0], o[:, 1], o[:, 2] = c * v[:, 0] - s * v[:, 2], v[:, 1], s * v[:, 0] + c * v[:, 2]
    return o

def mod2g(u, za, zb, th):
    """Transform vectors from Mean-of-Date (MOD) to J2000/GCRF via IAU-76 precession angles."""
    return rz(ry(rz(u, zb), -th), za)

def ephem(jd, flg):
    """Compute J2000 precession angles and Sun/Moon J2000 positions (km) at Julian Date `jd`."""
    T = (jd - 2451545.0) / 36525.0  # Julian centuries since J2000.0
    # IAU 1976 precession angles (zeta, z, theta) in radians
    za = ((2306.2181 * T + 0.30188 * T * T) / 3600.0) * D2R
    zb = ((2306.2181 * T + 1.09468 * T * T) / 3600.0) * D2R
    th = ((2004.3109 * T - 0.42665 * T * T) / 3600.0) * D2R
    eps = (23.439291 - 0.0130042 * T) * D2R  # Mean obliquity of the ecliptic
    ce, se = np.cos(eps), np.sin(eps)
    ms = (357.5291092 + 35999.05034 * T) * D2R  # Mean anomaly of the Sun
    m = s = None

    # Analytical lunar ephemeris (ecliptic longitude/latitude/parallax -> MOD -> J2000)
    if flg & F.MOON:
        lm, mm = (218.32 + 481267.8813 * T) * D2R, (134.96 + 477198.8676 * T) * D2R
        fm, dm = (93.27 + 483202.0175 * T) * D2R, (297.85 + 445267.1115 * T) * D2R
        lon = lm + D2R * (6.29 * np.sin(mm) - 1.27 * np.sin(mm - 2 * dm) + 0.66 * np.sin(2 * dm) + 0.21 * np.sin(2 * mm) - 0.19 * np.sin(ms) - 0.11 * np.sin(2 * fm))
        lat = D2R * (5.13 * np.sin(fm) + 0.28 * np.sin(mm + fm) - 0.28 * np.sin(fm - mm) - 0.17 * np.sin(fm - 2 * dm))
        par = D2R * (0.9508 + 0.0518 * np.cos(mm) + 0.0095 * np.cos(mm - 2 * dm) + 0.0078 * np.cos(2 * dm) + 0.0028 * np.cos(2 * mm))
        rm = R_E / np.sin(par)
        cl, sl, cb, sb = np.cos(lon), np.sin(lon), np.cos(lat), np.sin(lat)
        m = mod2g(rm * np.array([[cb * cl, ce * cb * sl - se * sb, se * cb * sl + ce * sb]]), za, zb, th)

    # Analytical solar ephemeris (ecliptic true longitude & AU distance -> MOD -> J2000)
    if flg & (F.SUN | F.SRP):
        ls = (280.460 + 36000.771 * T) * D2R + D2R * (1.914666471 * np.sin(ms) + 0.019994643 * np.sin(2 * ms))
        rs = (1.000140612 - 0.016708617 * np.cos(ms) - 0.000139589 * np.cos(2 * ms)) * 149597870.7
        s = mod2g(rs * np.array([[np.cos(ls), ce * np.sin(ls), se * np.sin(ls)]]), za, zb, th)
    return T, za, zb, th, m, s

# ==============================================================================
# 3. COWELL PERTURBATION ACCELERATION MODEL (Vectorized across M satellites)
# ==============================================================================
def accel(jd, r, v, flg, cr, cd, am, T, za, zb, th, m, s):
    """Compute total inertial J2000 acceleration (km/s^2) for Mx3 positions `r` and velocities `v`."""
    r2 = np.sum(r * r, axis=1, keepdims=True)
    rn = np.sqrt(r2)
    a = -MU_E * r / (r2 * rn)  # Central two-body Earth point-mass gravity

    # --- Non-Spherical Earth Gravity (Zonal J2, J3, J4 & Tesseral C22/S22) ---
    if flg & F.GRAV:
        # Rotate position from J2000 -> MOD -> Earth-Fixed (ECEF) using GMST
        gmst = (280.46061837 + 360.98564736629 * (jd - 2451545.0) + 3.87933e-4 * T * T) * D2R
        re = rz(rz(ry(rz(r, -za), th), -zb), gmst)
        xe, ye, ze = re[:, 0:1], re[:, 1:2], re[:, 2:3]
        ae = np.zeros_like(r)
        r5 = r2 * r2 * rn

        if flg & F.J2:  # Earth's primary equatorial bulge (oblateness)
            f = 1.5 * J2 * MU_E * R_E * R_E / r5
            c = 5.0 * (ze * ze / r2) - 1.0
            ae[:, 0:1] += f * xe * c; ae[:, 1:2] += f * ye * c; ae[:, 2:3] += f * ze * (c - 2.0)

            # J4 higher-order zonal harmonic (north-south symmetric flattening)
            f4 = -0.625 * MU_E * J4 * (R_E ** 4) / (r5 * r2)
            cp2 = (ze * ze) / r2
            ae[:, 0:1] += f4 * xe * (63.0 * cp2 * cp2 - 42.0 * cp2 + 3.0)
            ae[:, 1:2] += f4 * ye * (63.0 * cp2 * cp2 - 42.0 * cp2 + 3.0)
            ae[:, 2:3] += f4 * ze * (63.0 * cp2 * cp2 - 70.0 * cp2 + 15.0)

        if flg & F.J3:  # Pear-shaped north-south asymmetry
            f = 0.5 * MU_E * J3 * (R_E ** 3) / r5
            cp = ze / rn
            c3 = 5.0 * (7.0 * cp ** 3 - 3.0 * cp) / rn
            ae[:, 0:1] += f * xe * c3; ae[:, 1:2] += f * ye * c3; ae[:, 2:3] += f * (35.0 * cp ** 4 - 30.0 * cp * cp + 3.0)

        if flg & F.J22:  # Equatorial ellipticity (longitude-dependent, drives GEO drift)
            m3 = 3.0 * MU_E * R_E * R_E
            tt = C22 * (xe * xe - ye * ye) + 2.0 * S22 * xe * ye
            ae[:, 0:1] += m3 * (2.0 * (C22 * xe + S22 * ye) / r5 - 5.0 * xe * tt / (r5 * r2))
            ae[:, 1:2] += m3 * (2.0 * (-C22 * ye + S22 * xe) / r5 - 5.0 * ye * tt / (r5 * r2))
            ae[:, 2:3] += m3 * (-5.0 * ze * tt / (r5 * r2))

        # Rotate gravity perturbation back from ECEF -> MOD -> J2000
        a += mod2g(rz(ae, -gmst), za, zb, th)

    # --- Third-Body Lunar Gravity (Direct pull on sat minus indirect pull on Earth) ---
    if flg & F.MOON:
        d = m - r
        d2 = np.sum(d * d, axis=1, keepdims=True)
        m2 = float(np.sum(m * m))
        a += MU_M * (d / (d2 * np.sqrt(d2)) - m / (m2 * np.sqrt(m2)))

    # --- Third-Body Solar Gravity & Conical Umbra/Penumbra Solar Radiation Pressure ---
    if flg & (F.SUN | F.SRP):
        sn2 = float(np.sum(s * s))
        sn = np.sqrt(sn2)
        ds = s[0] - r  # Satellite-to-Sun vector
        d2 = np.sum(ds * ds, axis=1, keepdims=True)
        dsn = np.sqrt(d2[:, 0])

        if flg & F.SUN:
            a += MU_S * (ds / (d2 * np.sqrt(d2)) - s / (sn2 * sn))

        if flg & F.SRP:
            # Conical shadow model: compute apparent radii of Sun (a_s), Earth (a_e), and separation (th_es)
            a_s = np.arcsin(np.minimum(1.0, 696000.0 / dsn))
            a_e = np.arcsin(np.minimum(1.0, R_E / rn[:, 0]))
            th_es = np.arccos(np.clip(-np.sum(r * ds, axis=1) / (rn[:, 0] * dsn), -1.0, 1.0))
            nu = np.ones_like(dsn)  # Sunlight fraction: 1.0 = full sun, 0.0 = total umbra
            nu[th_es <= np.maximum(0.0, a_e - a_s)] = 0.0  # Full umbra
            p = (th_es > np.abs(a_e - a_s)) & (th_es < (a_e + a_s))  # Penumbra (partial disk overlap)
            if np.any(p):
                x = (th_es[p]**2 + a_s[p]**2 - a_e[p]**2) / (2.0 * th_es[p])
                y = np.sqrt(np.maximum(0.0, a_s[p]**2 - x**2))
                A = a_s[p]**2 * np.arccos(np.clip(x / a_s[p], -1.0, 1.0)) + a_e[p]**2 * np.arccos(np.clip((th_es[p] - x) / a_e[p], -1.0, 1.0)) - th_es[p] * y
                nu[p] = 1.0 - A / (np.pi * a_s[p]**2)
            a -= (W_C / (dsn * dsn * dsn))[:, None] * (cr * am) * nu[:, None] * ds

    # --- Atmospheric Drag (Co-rotating 28-layer piecewise exponential atmosphere) ---
    if flg & F.DRAG:
        rho = atmo_density(rn[:, 0] - R_E)[:, None]
        if np.any(rho > 0.0):
            vr = v.copy()  # Relative velocity with respect to rotating atmosphere (v - omega_E x r)
            vr[:, 0] += W_E * r[:, 1]; vr[:, 1] -= W_E * r[:, 0]
            a -= 0.5 * rho * (cd * am) * np.sqrt(np.sum(vr * vr, axis=1, keepdims=True)) * vr

    return a

# ==============================================================================
# 4. ADAPTIVE DORMAND-PRINCE RK45 INTEGRATOR WITH QUINTIC/DOPRI45 DENSE OUTPUT
# ==============================================================================
def _rk45_batch(epoch_jd, svs, targets, flg, cr, cd, am, rtol, atol, h_init):
    """Integrate a batch of M state vectors `svs` to sorted/unsorted `targets` (seconds from epoch)."""
    M, n_t = svs.shape[0], len(targets)
    order = np.argsort(targets)
    ts = targets[order]
    out = np.empty((M, n_t, 6))
    r, v = svs[:, :3].copy(), svs[:, 3:].copy()
    t, dt, k = 0.0, float(h_init), 0
    rejected = False

    # Initial FSAL (First Same As Last) acceleration evaluation
    a1 = accel(epoch_jd, r, v, flg, cr, cd, am, *ephem(epoch_jd, flg))

    while k < n_t:
        if abs(ts[k] - t) <= 1e-12:
            out[:, order[k], :3], out[:, order[k], 3:] = r, v
            k += 1
            continue

        sgn = 1.0 if ts[k] >= t else -1.0  # Supports both forward and backward propagation
        h = sgn * dt
        jd0 = epoch_jd + t / 86400.0

        # Evaluate acceleration at intermediate stage time `c*h` with updated Sun/Moon ephemeris
        def f(c, dr, dv):
            jdc = jd0 + c * h / 86400.0
            return accel(jdc, r + h * dr, v + h * dv, flg, cr, cd, am, *ephem(jdc, flg))

        # 6 internal Dormand-Prince RK5(4) stages
        v2 = v + (1/5)*h*a1
        a2 = f(1/5, (1/5)*v, (1/5)*a1)

        v3 = v + h*((3/40)*a1 + (9/40)*a2)
        a3 = f(3/10, (3/40)*v + (9/40)*v2, (3/40)*a1 + (9/40)*a2)

        v4 = v + h*((44/45)*a1 - (56/15)*a2 + (32/9)*a3)
        a4 = f(4/5, (44/45)*v - (56/15)*v2 + (32/9)*v3, (44/45)*a1 - (56/15)*a2 + (32/9)*a3)

        v5 = v + h*((19372/6561)*a1 - (25360/2187)*a2 + (64448/6561)*a3 - (212/729)*a4)
        a5 = f(8/9, (19372/6561)*v - (25360/2187)*v2 + (64448/6561)*v3 - (212/729)*v4,
               (19372/6561)*a1 - (25360/2187)*a2 + (64448/6561)*v3 - (212/729)*v4)

        v6 = v + h*((9017/3168)*a1 - (355/33)*a2 + (46732/5247)*a3 + (49/176)*a4 - (5103/18656)*a5)
        a6 = f(1.0, (9017/3168)*v - (355/33)*v2 + (46732/5247)*v3 + (49/176)*v4 - (5103/18656)*v5,
               (9017/3168)*a1 - (355/33)*a2 + (46732/5247)*a3 + (49/176)*a4 - (5103/18656)*a5)

        # 5th-order candidate position and velocity at t + h
        nr = r + h * ((35/384)*v + (500/1113)*v3 + (125/192)*v4 - (2187/6784)*v5 + (11/84)*v6)
        nv = v + h * ((35/384)*a1 + (500/1113)*a3 + (125/192)*a4 - (2187/6784)*a5 + (11/84)*a6)

        # 7th stage (FSAL: becomes `a1` of next step if accepted)
        jd_e = jd0 + h / 86400.0
        a7 = accel(jd_e, nr, nv, flg, cr, cd, am, *ephem(jd_e, flg))

        # Embedded 4th-order error estimate across all M satellites
        er = h * ((71/57600)*v - (71/16695)*v3 + (71/1920)*v4 - (17253/339200)*v5 + (22/525)*v6 - (1/40)*nv)
        ev = h * ((71/57600)*a1 - (71/16695)*a3 + (71/1920)*a4 - (17253/339200)*a5 + (22/525)*a6 - (1/40)*a7)
        sc_r = atol + rtol * np.maximum(np.abs(r), np.abs(nr))
        sc_v = atol + rtol * np.maximum(np.abs(v), np.abs(nv))
        err = float(np.max(np.sqrt((np.sum((er / sc_r) ** 2, axis=1) + np.sum((ev / sc_v) ** 2, axis=1)) / 6.0)))

        if err <= 1.0 or abs(h) <= 1e-3:
            # Interpolate any requested target timestamps falling inside [t, t + h]
            end = k
            while end < n_t and sgn * (ts[end] - (t + h)) <= 1e-12:
                end += 1
            if end > k:
                s = ((ts[k:end] - t) / h)[:, None, None]
                s2, s3 = s * s, s * s * s
                s4, s5 = s2 * s2, s3 * s2

                # 5th-order Quintic Hermite interpolation for position (uses r, v, a1 and nr, nv, a7)
                h2 = h * h
                c0 = 1.0 - 10.0*s3 + 15.0*s4 - 6.0*s5
                c1 = h * (s - 6.0*s3 + 8.0*s4 - 3.0*s5)
                c2 = 0.5 * h2 * (s2 - 3.0*s3 + 3.0*s4 - s5)
                c3 = 10.0*s3 - 15.0*s4 + 6.0*s5
                c4 = h * (-4.0*s3 + 7.0*s4 - 3.0*s5)
                c5 = 0.5 * h2 * (s3 - 2.0*s4 + s5)
                pr = c0*r + c1*v + c2*a1 + c3*nr + c4*nv + c5*a7

                # 4th-order Dormand-Prince dense output polynomial for velocity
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
            max_fac = 1.0 if rejected else 2.5  # Prevent step-size oscillation right after a rejection
            rejected = False
        else:
            max_fac = 1.0
            rejected = True

        dt *= min(max_fac, max(0.2, 0.9 * max(err, 1e-16) ** -0.2))

    return out

def propagate(epoch_jd, svs, targets, flg=F.ALL, cr=1.0, cd=1.0, am=1e-6, rtol=1e-8, atol=1e-10, h_init=None):
    """Group satellites into LEO, MEO, and GEO/HEO altitude regimes so fast LEO orbits don't throttle GEO step sizes."""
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
    eq = dpsi * np.cos(eps)  # Equation of the Equinoxes (TEME -> MOD)
    sv = np.hstack([mod2g(rz(np.array([r]), -eq), za, zb, th)[0],
                    mod2g(rz(np.array([v]), -eq), za, zb, th)[0]])
    return jd, sv, sat.a * R_E, sat.ecco, sat.inclo

# ==============================================================================
# 6. VALIDATION & BENCHMARK SUITE
# ==============================================================================
TLES = {
    "LEO (ISS)": (
        "1 25544U 98067A   26350.50000000  .00016717  00000-0  10270-3 0  9005",
        "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.49815350482192",
    ),
    "MEO (GPS BIIR-2)": (
        "1 24876U 97035A   26350.50000000 -.00000042  00000-0  00000-0 0  9991",
        "2 24876  55.4408 118.2314 0091234  45.1234 315.4321  2.00562345198765",
    ),
    "GEO (GOES-16)": (
        "1 41866U 16071A   26350.50000000 -.00000215  00000-0  00000-0 0  9998",
        "2 41866   0.0412 271.8451 0001123 185.4321 174.5679  1.00271234 36854",
    ),
}

if __name__ == "__main__":
    jds, svs, meta = [], [], []
    for name, (l1, l2) in TLES.items():
        jd, sv, a, ecc, inc = tle_to_sv(l1, l2)
        jds.append(jd); svs.append(sv); meta.append((name, a, ecc, inc))

    epoch_jd = jds[0]
    svs = np.array(svs)

    # Test 1: Verify RK45 energy conservation under pure 2-body gravity over 24h
    out_2b = propagate(epoch_jd, svs, [0.0, 86400.0], flg=F.NONE)
    print("=== 2-Body Specific Energy Drift (24h) ===")
    for i, (name, a, ecc, inc) in enumerate(meta):
        e0 = 0.5 * np.dot(out_2b[i, 0, 3:], out_2b[i, 0, 3:]) - MU_E / np.linalg.norm(out_2b[i, 0, :3])
        e1 = 0.5 * np.dot(out_2b[i, 1, 3:], out_2b[i, 1, 3:]) - MU_E / np.linalg.norm(out_2b[i, 1, :3])
        print(f"{name:<18} | a={a:8.1f} km | dE/E = {abs(e1 - e0)/abs(e0):.2e}")

    # Test 2: Compare numerical J2 RAAN regression against analytical secular rate
    out_j2 = propagate(epoch_jd, svs, [0.0, 86400.0], flg=F.J2)
    print("\n=== J2 Nodal Regression over 24h (Num vs Ana) ===")
    for i, (name, a, ecc, inc) in enumerate(meta):
        h0 = np.cross(out_j2[i, 0, :3], out_j2[i, 0, 3:])
        h1 = np.cross(out_j2[i, 1, :3], out_j2[i, 1, 3:])
        raan0 = np.arctan2(h0[0], -h0[1])
        raan1 = np.arctan2(h1[0], -h1[1])
        draan_num = np.degrees((raan1 - raan0 + np.pi) % (2 * np.pi) - np.pi)
        n = np.sqrt(MU_E / a**3)
        p = a * (1.0 - ecc**2)
        draan_ana = np.degrees(-1.5 * J2 * (R_E / p)**2 * n * np.cos(inc) * 86400.0)
        print(f"{name:<18} | Num: {draan_num:+8.4f} deg | Ana: {draan_ana:+8.4f} deg")

    # Test 3: Measure total perturbation displacement from 2-body over 24h
    out_all = propagate(epoch_jd, svs, [86400.0], flg=F.ALL, am=2e-8)
    print("\n=== Total Perturbation Position Delta vs 2-Body (24h) ===")
    for i, (name, a, _, _) in enumerate(meta):
        dr = np.linalg.norm(out_all[i, 0, :3] - out_2b[i, 1, :3])
        print(f"{name:<18} | |dr| = {dr:10.3f} km")

    # Test 4: End-to-end 24h position residual against SGP4/SDP4
    print("\n=== Numerical vs SGP4 Position Error (24h) ===")
    for i, (name, (l1, l2)) in enumerate(TLES.items()):
        sat = Satrec.twoline2rv(l1, l2)
        _, r_teme, _ = sat.sgp4(sat.jdsatepoch + 1.0, sat.jdsatepochF)
        T, za, zb, th, _, _ = ephem(epoch_jd + 1.0, 0)
        eq = ((-17.20 * np.sin((125.04452 - 1934.136261 * T) * D2R) - 1.32 * np.sin(2 * (280.4665 + 36000.7698 * T) * D2R)) / 3600.0 * D2R) * np.cos((23.439291 - 0.0130042 * T) * D2R)
        print(f"{name:<18} | err = {np.linalg.norm(out_all[i, 0, :3] - mod2g(rz(np.array([r_teme]), -eq), za, zb, th)[0]):8.3f} km")
