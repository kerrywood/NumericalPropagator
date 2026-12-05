import time
import logging
import numpy as np
from numba import njit
import astropy.time
import astropy.coordinates
import astropy.units as u

from NumericalPropagator.perturbations import (
    J2,
    J3,
    EarthK,
    EarthR,
    MoonK,
    SunK,
    WdivcC,
    rho0C,
    H0C,
)

# Unnormalized EGM96 degree-2, order-2 tesseral gravity coefficients & Earth rotation rate
C22_DEFAULT = 1.57446037e-6
S22_DEFAULT = -9.03803807e-7
OMEGA_EARTH = 7.292115146706979e-5  # rad/s


def _compute_gmst_rad(epoch: astropy.time.Time) -> float:
    """Greenwich Mean Sidereal Time (rad) at epoch."""
    return float(epoch.sidereal_time("mean", "greenwich").to_value(u.rad))

@njit(cache=True)
def _jet_mul(a: np.ndarray, b: np.ndarray, k: int) -> float:
    s = 0.0
    for j in range(k + 1):
        s += a[j] * b[k - j]
    return s


@njit(cache=True)
def _jet_sqrt_step(u_jet: np.ndarray, s_jet: np.ndarray, k: int) -> float:
    if k == 0:
        return np.sqrt(u_jet[0])
    s = 0.0
    for j in range(1, k):
        s += s_jet[j] * s_jet[k - j]
    return (u_jet[k] - s) / (2.0 * s_jet[0])


@njit(cache=True)
def _jet_inv_step(s_jet: np.ndarray, inv_jet: np.ndarray, k: int) -> float:
    if k == 0:
        return 1.0 / s_jet[0]
    s = 0.0
    for j in range(1, k + 1):
        s += s_jet[j] * inv_jet[k - j]
    return -s / s_jet[0]


@njit(cache=True)
def _jet_exp_step(u_jet: np.ndarray, e_jet: np.ndarray, k: int) -> float:
    if k == 0:
        return np.exp(u_jet[0])
    s = 0.0
    for j in range(1, k + 1):
        s += j * u_jet[j] * e_jet[k - j]
    return s / k


@njit(cache=True)
def _jet_sincos_step(
    theta_jet: np.ndarray, sin_jet: np.ndarray, cos_jet: np.ndarray, k: int
):
    if k == 0:
        sin_jet[0] = np.sin(theta_jet[0])
        cos_jet[0] = np.cos(theta_jet[0])
        return
    s_sin = 0.0
    s_cos = 0.0
    for j in range(1, k + 1):
        dth = j * theta_jet[j]
        s_sin += dth * cos_jet[k - j]
        s_cos -= dth * sin_jet[k - j]
    sin_jet[k] = s_sin / k
    cos_jet[k] = s_cos / k


@njit(cache=True)
def _eval_chebyshev_taylor_jit(
    t_center: float,
    order: int,
    deg: int,
    t_starts: np.ndarray,
    t_ends: np.ndarray,
    coeffs: np.ndarray,
) -> np.ndarray:
    n_seg = len(t_starts)
    seg_idx = n_seg - 1
    for i in range(n_seg):
        if t_center <= t_ends[i]:
            seg_idx = i
            break

    t0 = t_starts[seg_idx]
    t1 = t_ends[seg_idx]
    mid = 0.5 * (t0 + t1)
    scale = 2.0 / (t1 - t0)
    u0 = (t_center - mid) * scale

    T = np.zeros((deg + 1, order + 1))
    T[0, 0] = 1.0
    if deg >= 1:
        T[1, 0] = u0
        if order >= 1:
            T[1, 1] = scale

    for m in range(2, deg + 1):
        for k in range(order + 1):
            val = 2.0 * u0 * T[m - 1, k] - T[m - 2, k]
            if k >= 1:
                val += 2.0 * scale * T[m - 1, k - 1]
            T[m, k] = val

    out = np.zeros((3, order + 1))
    for axis in range(3):
        for k in range(order + 1):
            acc = 0.0
            for m in range(deg + 1):
                acc += coeffs[seg_idx, axis, m] * T[m, k]
            out[axis, k] = acc
    return out


@njit(cache=True)
def _los_margin(r_sat: np.ndarray, r_sun: np.ndarray, R: float) -> float:
    r1_sq = r_sat[0] * r_sat[0] + r_sat[1] * r_sat[1] + r_sat[2] * r_sat[2]
    r2_sq = r_sun[0] * r_sun[0] + r_sun[1] * r_sun[1] + r_sun[2] * r_sun[2]
    r1 = np.sqrt(r1_sq)
    r2 = np.sqrt(r2_sq)
    dot = r_sat[0] * r_sun[0] + r_sat[1] * r_sun[1] + r_sat[2] * r_sun[2]
    cos_theta = min(1.0, max(-1.0, dot / (r1 * r2)))
    theta = np.arccos(cos_theta)
    theta1 = np.arccos(min(1.0, max(-1.0, R / r1)))
    theta2 = np.arccos(min(1.0, max(-1.0, R / r2)))
    return (theta1 + theta2) - theta


@njit(cache=True)
def _eval_poly_state(Y: np.ndarray, dt: float) -> np.ndarray:
    order = Y.shape[1] - 1
    out = np.empty(6)
    for idx in range(6):
        acc = Y[idx, order]
        for k in range(order - 1, -1, -1):
            acc = acc * dt + Y[idx, k]
        out[idx] = acc
    return out


@njit(cache=True)
def _find_shadow_crossing_jit(
    Y: np.ndarray,
    t_curr: float,
    dt_full: float,
    R: float,
    sun_deg: int,
    sun_starts: np.ndarray,
    sun_ends: np.ndarray,
    sun_coeffs: np.ndarray,
) -> float:
    y0 = _eval_poly_state(Y, 0.0)
    sun0 = _eval_chebyshev_taylor_jit(t_curr, 0, sun_deg, sun_starts, sun_ends, sun_coeffs)[:, 0]
    f_lo = _los_margin(y0[:3], sun0, R)

    lo = 0.0
    hi = dt_full
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        ym = _eval_poly_state(Y, mid)
        sunm = _eval_chebyshev_taylor_jit(
            t_curr + mid, 0, sun_deg, sun_starts, sun_ends, sun_coeffs
        )[:, 0]
        f_mid = _los_margin(ym[:3], sunm, R)
        if f_lo * f_mid <= 0.0:
            hi = mid
        else:
            lo = mid
            f_lo = f_mid
    return 0.5 * (lo + hi)

@njit(cache=True)
def _compute_taylor_coeffs_jit(
    t0: float,
    y0: np.ndarray,
    order: int,
    mu: float,
    R: float,
    use_j2: bool,
    j2_val: float,
    use_j22: bool,
    gmst0: float,
    omega_e: float,
    c22: float,
    s22: float,
    use_j3: bool,
    j3_val: float,
    use_drag: bool,
    c_d: float,
    a_over_m: float,
    h0: float,
    rho0: float,
    use_moon: bool,
    moon_k: float,
    moon_deg: int,
    moon_starts: np.ndarray,
    moon_ends: np.ndarray,
    moon_coeffs: np.ndarray,
    use_sun: bool,
    sun_k: float,
    use_srp: bool,
    c_r: float,
    wdivc: float,
    srp_nu: float,
    sun_deg: int,
    sun_starts: np.ndarray,
    sun_ends: np.ndarray,
    sun_coeffs: np.ndarray,
) -> np.ndarray:
    """Computes Taylor series coefficients Y[6, order + 1] via automatic differentiation."""
    N = order + 1
    Y = np.zeros((6, N))
    for i in range(6):
        Y[i, 0] = y0[i]

    # Allocate all working jet arrays unconditionally outside the loop for Numba SSA safety
    r2 = np.zeros(N)
    r = np.zeros(N)
    inv_r = np.zeros(N)
    inv_r2 = np.zeros(N)
    inv_r3 = np.zeros(N)
    inv_r5 = np.zeros(N)
    inv_r6 = np.zeros(N)
    inv_r7 = np.zeros(N)
    z_over_r = np.zeros(N)
    z2_r2 = np.zeros(N)
    z3_r3 = np.zeros(N)
    z4_r4 = np.zeros(N)

    # J2 working jets
    xr5_jet = np.zeros(N)
    yr5_jet = np.zeros(N)
    zr5_jet = np.zeros(N)
    j2_xy_bracket = np.zeros(N)
    j2_z_bracket = np.zeros(N)

    # J3 working jets
    j3_xy_poly = np.zeros(N)
    j3_z_poly = np.zeros(N)
    xr6_jet = np.zeros(N)
    yr6_jet = np.zeros(N)

    # J22 working jets
    theta_jet = np.zeros(N)
    sin_2th = np.zeros(N)
    cos_2th = np.zeros(N)
    A_jet = np.zeros(N)
    B_jet = np.zeros(N)
    x2_m_y2 = np.zeros(N)
    two_xy = np.zeros(N)
    j22_rad_num = np.zeros(N)
    j22_rad = np.zeros(N)
    j22_ang_x = np.zeros(N)
    j22_ang_y = np.zeros(N)
    if use_j22:
        theta_jet[0] = 2.0 * (gmst0 + omega_e * t0)
        if order >= 1:
            theta_jet[1] = 2.0 * omega_e

    # Drag working jets
    v2 = np.zeros(N)
    vmag = np.zeros(N)
    alt_arg = np.zeros(N)
    rho_jet = np.zeros(N)
    rho_v = np.zeros(N)

    # Moon working jets
    dm_vec = np.zeros((3, N))
    dm2 = np.zeros(N)
    dm = np.zeros(N)
    inv_dm = np.zeros(N)
    inv_dm2 = np.zeros(N)
    inv_dm3 = np.zeros(N)
    m_r2 = np.zeros(N)
    m_r = np.zeros(N)
    inv_mr = np.zeros(N)
    inv_mr2 = np.zeros(N)
    inv_mr3 = np.zeros(N)
    if use_moon:
        moon_jet = _eval_chebyshev_taylor_jit(t0, order, moon_deg, moon_starts, moon_ends, moon_coeffs)
    else:
        moon_jet = np.zeros((3, N))

    # Sun & SRP working jets
    ds_vec = np.zeros((3, N))
    ds2 = np.zeros(N)
    ds = np.zeros(N)
    inv_ds = np.zeros(N)
    inv_ds2 = np.zeros(N)
    inv_ds3 = np.zeros(N)
    rsun2 = np.zeros(N)
    rsun = np.zeros(N)
    inv_rsun = np.zeros(N)
    inv_rsun2 = np.zeros(N)
    inv_rsun3 = np.zeros(N)
    need_sun_eph = use_sun or (use_srp and srp_nu > 0.0)
    if need_sun_eph:
        sun_jet = _eval_chebyshev_taylor_jit(t0, order, sun_deg, sun_starts, sun_ends, sun_coeffs)
    else:
        sun_jet = np.zeros((3, N))

    need_r5 = use_j2 or use_j3 or use_j22
    need_r7 = use_j22

    for k in range(order):
        r2[k] = (
            _jet_mul(Y[0], Y[0], k)
            + _jet_mul(Y[1], Y[1], k)
            + _jet_mul(Y[2], Y[2], k)
        )
        r[k] = _jet_sqrt_step(r2, r, k)
        inv_r[k] = _jet_inv_step(r, inv_r, k)
        inv_r2[k] = _jet_mul(inv_r, inv_r, k)
        inv_r3[k] = _jet_mul(inv_r2, inv_r, k)

        if need_r5:
            inv_r5[k] = _jet_mul(inv_r3, inv_r2, k)
        if need_r7:
            inv_r7[k] = _jet_mul(inv_r5, inv_r2, k)

        # Two-Body gravity: -mu * r_vec / r^3
        ax = -mu * _jet_mul(Y[0], inv_r3, k)
        ay = -mu * _jet_mul(Y[1], inv_r3, k)
        az = -mu * _jet_mul(Y[2], inv_r3, k)

        # J2 & J3 shared terms
        if use_j2 or use_j3:
            z_over_r[k] = _jet_mul(Y[2], inv_r, k)
            z2_r2[k] = _jet_mul(z_over_r, z_over_r, k)

        # J2 zonal perturbation
        if use_j2:
            c_j2 = 1.5 * j2_val * mu * (R * R)
            xr5_jet[k] = _jet_mul(Y[0], inv_r5, k)
            yr5_jet[k] = _jet_mul(Y[1], inv_r5, k)
            zr5_jet[k] = _jet_mul(Y[2], inv_r5, k)
            j2_xy_bracket[k] = 5.0 * z2_r2[k] - (1.0 if k == 0 else 0.0)
            j2_z_bracket[k] = 5.0 * z2_r2[k] - (3.0 if k == 0 else 0.0)
            ax += c_j2 * _jet_mul(xr5_jet, j2_xy_bracket, k)
            ay += c_j2 * _jet_mul(yr5_jet, j2_xy_bracket, k)
            az += c_j2 * _jet_mul(zr5_jet, j2_z_bracket, k)

        # J3 zonal perturbation
        if use_j3:
            z3_r3[k] = _jet_mul(z2_r2, z_over_r, k)
            z4_r4[k] = _jet_mul(z2_r2, z2_r2, k)
            inv_r6[k] = _jet_mul(inv_r3, inv_r3, k)
            xr6_jet[k] = _jet_mul(Y[0], inv_r6, k)
            yr6_jet[k] = _jet_mul(Y[1], inv_r6, k)
            j3_xy_poly[k] = 5.0 * (7.0 * z3_r3[k] - 3.0 * z_over_r[k])
            j3_z_poly[k] = 3.0 * (
                (35.0 / 3.0) * z4_r4[k]
                - 10.0 * z2_r2[k]
                + (1.0 if k == 0 else 0.0)
            )
            c_j3 = 0.5 * mu * j3_val * (R ** 3)
            ax += c_j3 * _jet_mul(xr6_jet, j3_xy_poly, k)
            ay += c_j3 * _jet_mul(yr6_jet, j3_xy_poly, k)
            az += c_j3 * _jet_mul(inv_r5, j3_z_poly, k)

        # J22 (C22, S22) tesseral perturbation
        if use_j22:
            _jet_sincos_step(theta_jet, sin_2th, cos_2th, k)
            A_jet[k] = c22 * cos_2th[k] - s22 * sin_2th[k]
            B_jet[k] = c22 * sin_2th[k] + s22 * cos_2th[k]
            x2_m_y2[k] = _jet_mul(Y[0], Y[0], k) - _jet_mul(Y[1], Y[1], k)
            two_xy[k] = 2.0 * _jet_mul(Y[0], Y[1], k)
            j22_rad_num[k] = _jet_mul(A_jet, x2_m_y2, k) + _jet_mul(B_jet, two_xy, k)
            j22_rad[k] = _jet_mul(j22_rad_num, inv_r7, k)
            j22_ang_x[k] = _jet_mul(A_jet, Y[0], k) + _jet_mul(B_jet, Y[1], k)
            j22_ang_y[k] = _jet_mul(B_jet, Y[0], k) - _jet_mul(A_jet, Y[1], k)
            c_j22 = 3.0 * mu * (R * R)
            ax += c_j22 * (
                2.0 * _jet_mul(j22_ang_x, inv_r5, k)
                - 5.0 * _jet_mul(Y[0], j22_rad, k)
            )
            ay += c_j22 * (
                2.0 * _jet_mul(j22_ang_y, inv_r5, k)
                - 5.0 * _jet_mul(Y[1], j22_rad, k)
            )
            az += c_j22 * (-5.0 * _jet_mul(Y[2], j22_rad, k))

        # Exponential atmospheric drag
        if use_drag:
            v2[k] = (
                _jet_mul(Y[3], Y[3], k)
                + _jet_mul(Y[4], Y[4], k)
                + _jet_mul(Y[5], Y[5], k)
            )
            vmag[k] = _jet_sqrt_step(v2, vmag, k)
            alt_arg[k] = -(r[k] - (R if k == 0 else 0.0)) / h0
            rho_jet[k] = _jet_exp_step(alt_arg, rho_jet, k)
            rho_v[k] = _jet_mul(rho_jet, vmag, k)
            drag_c = -0.5 * rho0 * c_d * a_over_m
            ax += drag_c * _jet_mul(rho_v, Y[3], k)
            ay += drag_c * _jet_mul(rho_v, Y[4], k)
            az += drag_c * _jet_mul(rho_v, Y[5], k)

        # Third-body Moon gravity
        if use_moon:
            for d in range(3):
                dm_vec[d, k] = moon_jet[d, k] - Y[d, k]
            dm2[k] = (
                _jet_mul(dm_vec[0], dm_vec[0], k)
                + _jet_mul(dm_vec[1], dm_vec[1], k)
                + _jet_mul(dm_vec[2], dm_vec[2], k)
            )
            dm[k] = _jet_sqrt_step(dm2, dm, k)
            inv_dm[k] = _jet_inv_step(dm, inv_dm, k)
            inv_dm2[k] = _jet_mul(inv_dm, inv_dm, k)
            inv_dm3[k] = _jet_mul(inv_dm2, inv_dm, k)
            ax += moon_k * _jet_mul(dm_vec[0], inv_dm3, k)
            ay += moon_k * _jet_mul(dm_vec[1], inv_dm3, k)
            az += moon_k * _jet_mul(dm_vec[2], inv_dm3, k)

            m_r2[k] = (
                _jet_mul(moon_jet[0], moon_jet[0], k)
                + _jet_mul(moon_jet[1], moon_jet[1], k)
                + _jet_mul(moon_jet[2], moon_jet[2], k)
            )
            m_r[k] = _jet_sqrt_step(m_r2, m_r, k)
            inv_mr[k] = _jet_inv_step(m_r, inv_mr, k)
            inv_mr2[k] = _jet_mul(inv_mr, inv_mr, k)
            inv_mr3[k] = _jet_mul(inv_mr2, inv_mr, k)
            ax -= moon_k * _jet_mul(moon_jet[0], inv_mr3, k)
            ay -= moon_k * _jet_mul(moon_jet[1], inv_mr3, k)
            az -= moon_k * _jet_mul(moon_jet[2], inv_mr3, k)

        # Third-body Sun gravity
        if use_sun:
            for d in range(3):
                ds_vec[d, k] = sun_jet[d, k] - Y[d, k]
            ds2[k] = (
                _jet_mul(ds_vec[0], ds_vec[0], k)
                + _jet_mul(ds_vec[1], ds_vec[1], k)
                + _jet_mul(ds_vec[2], ds_vec[2], k)
            )
            ds[k] = _jet_sqrt_step(ds2, ds, k)
            inv_ds[k] = _jet_inv_step(ds, inv_ds, k)
            inv_ds2[k] = _jet_mul(inv_ds, inv_ds, k)
            inv_ds3[k] = _jet_mul(inv_ds2, inv_ds, k)
            ax += sun_k * _jet_mul(ds_vec[0], inv_ds3, k)
            ay += sun_k * _jet_mul(ds_vec[1], inv_ds3, k)
            az += sun_k * _jet_mul(ds_vec[2], inv_ds3, k)

        if need_sun_eph:
            rsun2[k] = (
                _jet_mul(sun_jet[0], sun_jet[0], k)
                + _jet_mul(sun_jet[1], sun_jet[1], k)
                + _jet_mul(sun_jet[2], sun_jet[2], k)
            )
            rsun[k] = _jet_sqrt_step(rsun2, rsun, k)
            inv_rsun[k] = _jet_inv_step(rsun, inv_rsun, k)
            inv_rsun2[k] = _jet_mul(inv_rsun, inv_rsun, k)
            inv_rsun3[k] = _jet_mul(inv_rsun2, inv_rsun, k)

        if use_sun:
            ax -= sun_k * _jet_mul(sun_jet[0], inv_rsun3, k)
            ay -= sun_k * _jet_mul(sun_jet[1], inv_rsun3, k)
            az -= sun_k * _jet_mul(sun_jet[2], inv_rsun3, k)

        # Solar Radiation Pressure (exact nu = 1.0 or 0.0 between shadow events)
        if use_srp and srp_nu > 0.0:
            srp_c = -srp_nu * wdivc * c_r * a_over_m
            ax += srp_c * _jet_mul(sun_jet[0], inv_rsun3, k)
            ay += srp_c * _jet_mul(sun_jet[1], inv_rsun3, k)
            az += srp_c * _jet_mul(sun_jet[2], inv_rsun3, k)

        # Advance state Taylor coefficients: y^[k+1] = f^[k] / (k + 1)
        inv_kp1 = 1.0 / (k + 1)
        Y[0, k + 1] = Y[3, k] * inv_kp1
        Y[1, k + 1] = Y[4, k] * inv_kp1
        Y[2, k + 1] = Y[5, k] * inv_kp1
        Y[3, k + 1] = ax * inv_kp1
        Y[4, k + 1] = ay * inv_kp1
        Y[5, k + 1] = az * inv_kp1

    return Y


@njit(cache=True)
def _integrate_segment_jit(
    t_start: float,
    t_end: float,
    y_start: np.ndarray,
    t_evals: np.ndarray,
    eval_indices: np.ndarray,
    out_states: np.ndarray,
    order: int,
    tol: float,
    mu: float,
    R: float,
    use_j2: bool,
    j2_val: float,
    use_j22: bool,
    gmst0: float,
    omega_e: float,
    c22: float,
    s22: float,
    use_j3: bool,
    j3_val: float,
    use_drag: bool,
    c_d: float,
    a_over_m: float,
    h0: float,
    rho0: float,
    use_moon: bool,
    moon_k: float,
    moon_deg: int,
    moon_starts: np.ndarray,
    moon_ends: np.ndarray,
    moon_coeffs: np.ndarray,
    use_sun: bool,
    sun_k: float,
    use_srp: bool,
    c_r: float,
    wdivc: float,
    sun_deg: int,
    sun_starts: np.ndarray,
    sun_ends: np.ndarray,
    sun_coeffs: np.ndarray,
):
    direction = 1.0 if t_end >= t_start else -1.0
    t_curr = t_start
    y_curr = y_start.copy()

    n_eval = len(t_evals)
    ptr = 0
    while ptr < n_eval and (t_evals[ptr] - t_curr) * direction <= 0.0:
        out_states[eval_indices[ptr]] = y_curr
        ptr += 1

    srp_nu = 1.0
    if use_srp:
        sun0 = _eval_chebyshev_taylor_jit(t_curr, 0, sun_deg, sun_starts, sun_ends, sun_coeffs)[:, 0]
        srp_nu = 1.0 if _los_margin(y_curr[:3], sun0, R) > 0.0 else 0.0

    inv_p_m1 = 1.0 / (order - 1)
    inv_p = 1.0 / order
    safety = 0.85

    while (t_end - t_curr) * direction > 1e-12:
        Y = _compute_taylor_coeffs_jit(
            t_curr, y_curr, order, mu, R,
            use_j2, j2_val, use_j22, gmst0, omega_e, c22, s22,
            use_j3, j3_val, use_drag, c_d, a_over_m, h0, rho0,
            use_moon, moon_k, moon_deg, moon_starts, moon_ends, moon_coeffs,
            use_sun, sun_k, use_srp, c_r, wdivc, srp_nu,
            sun_deg, sun_starts, sun_ends, sun_coeffs,
        )

        norm_inf = 0.0
        norm_pm1 = 0.0
        norm_p = 0.0
        for i in range(6):
            v0 = abs(Y[i, 0])
            vp1 = abs(Y[i, order - 1])
            vp = abs(Y[i, order])
            if v0 > norm_inf:
                norm_inf = v0
            if vp1 > norm_pm1:
                norm_pm1 = vp1
            if vp > norm_p:
                norm_p = vp

        scale_tol = tol * max(1.0, norm_inf)
        h1 = (scale_tol / norm_pm1) ** inv_p_m1 if norm_pm1 > 1e-300 else 1e6
        h2 = (scale_tol / norm_p) ** inv_p if norm_p > 1e-300 else 1e6
        h_mag = safety * min(h1, h2)

        rem = abs(t_end - t_curr)
        if h_mag > rem:
            h_mag = rem
        dt = direction * h_mag
        t_next = t_curr + dt
        y_next = _eval_poly_state(Y, dt)

        crossed_shadow = False
        if use_srp:
            sun_next = _eval_chebyshev_taylor_jit(
                t_next, 0, sun_deg, sun_starts, sun_ends, sun_coeffs
            )[:, 0]
            nu_next = 1.0 if _los_margin(y_next[:3], sun_next, R) > 0.0 else 0.0
            if nu_next != srp_nu:
                dt_cross = _find_shadow_crossing_jit(
                    Y, t_curr, dt, R, sun_deg, sun_starts, sun_ends, sun_coeffs
                )
                dt = dt_cross
                t_next = t_curr + dt
                y_next = _eval_poly_state(Y, dt)
                crossed_shadow = True

        while ptr < n_eval and (t_evals[ptr] - t_next) * direction <= 1e-12:
            dt_eval = t_evals[ptr] - t_curr
            out_states[eval_indices[ptr]] = _eval_poly_state(Y, dt_eval)
            ptr += 1

        t_curr = t_next
        y_curr = y_next
        if crossed_shadow:
            srp_nu = 1.0 - srp_nu


class SmoothChebyshevEphemeris:
    def __init__(
        self,
        body_name: str,
        epoch: astropy.time.Time,
        d_start: astropy.time.Time,
        d_end: astropy.time.Time,
        segment_days: float = 2.0,
        deg: int = 16,
    ):
        self.deg = deg
        t_min = min(epoch.jd, d_start.jd) - 0.5
        t_max = max(epoch.jd, d_end.jd) + 0.5
        n_segs = max(1, int(np.ceil((t_max - t_min) / segment_days)))
        edges_jd = np.linspace(t_min, t_max, n_segs + 1)

        nodes = np.cos(np.pi * (2 * np.arange(deg + 1) + 1) / (2 * (deg + 1)))
        V = np.polynomial.chebyshev.chebvander(nodes, deg)
        V_inv = np.linalg.inv(V)

        self.t_starts = np.empty(n_segs, dtype=np.float64)
        self.t_ends = np.empty(n_segs, dtype=np.float64)
        self.coeffs = np.empty((n_segs, 3, deg + 1), dtype=np.float64)

        for i in range(n_segs):
            jd0, jd1 = edges_jd[i], edges_jd[i + 1]
            t0_sec = (astropy.time.Time(jd0, format="jd") - epoch).to_value(u.s)
            t1_sec = (astropy.time.Time(jd1, format="jd") - epoch).to_value(u.s)
            self.t_starts[i] = t0_sec
            self.t_ends[i] = t1_sec

            sample_jds = 0.5 * (jd0 + jd1) + 0.5 * (jd1 - jd0) * nodes
            sample_times = astropy.time.Time(sample_jds, format="jd")
            xyz = astropy.coordinates.get_body(body_name, sample_times).cartesian.xyz.to_value(u.km)
            for axis in range(3):
                self.coeffs[i, axis] = V_inv @ xyz[axis]


class taylor_propagator:
    def __init__(
        self,
        date1: astropy.time.Time = None,
        date2: astropy.time.Time = None,
        order: int = 20,
        tol: float = 1e-15,
        C_R: float = 1.0,
        AoverM: float = 1e-6,
        C_D: float = 1.0,
        K: float = EarthK,
    ):
        self.order = order
        self.tol = tol
        self.K = K
        self.C_R = C_R
        self.AoverM = AoverM
        self.C_D = C_D
        self.C22 = C22_DEFAULT
        self.S22 = S22_DEFAULT
        self._gmst0 = None
        self.active_forces = set()

        self._epoch = None
        self._atime1 = astropy.time.Time("2000-01-01") if date1 is None else astropy.time.Time(date1)
        self._atime2 = astropy.time.Time("2000-01-02") if date2 is None else astropy.time.Time(date2)
        self._moon_eph = None
        self._sun_eph = None

    def getActiveForces(self):
        return sorted(self.active_forces)

    def clearForces(self):
        self.active_forces.clear()

    def addJ2(self):
        self.active_forces.add("j2")

    def addJ22(self, epoch: astropy.time.Time = None, C22: float = C22_DEFAULT, S22: float = S22_DEFAULT):
        self.C22 = C22
        self.S22 = S22
        if epoch is not None:
            self._gmst0 = _compute_gmst_rad(astropy.time.Time(epoch))
        self.active_forces.add("j22")

    def addJ3(self):
        self.active_forces.add("j3")

    def addMoon(self):
        self.active_forces.add("moon")

    def addSun(self):
        self.active_forces.add("sun")

    def addSRP(self, C_R: float = None, AoverM: float = None):
        if C_R is not None:
            self.C_R = C_R
        if AoverM is not None:
            self.AoverM = AoverM
        self.active_forces.add("srp")

    def addAtmosphereExponential(self, C_D: float = None, AoverM: float = None):
        if C_D is not None:
            self.C_D = C_D
        if AoverM is not None:
            self.AoverM = AoverM
        self.active_forces.add("drag")

    def addAll(self, epoch: astropy.time.Time = None):
        self.addMoon()
        self.addSun()
        self.addJ2()
        self.addJ22(epoch=epoch)
        self.addJ3()
        self.addSRP()
        self.addAtmosphereExponential()

    def _ensure_ephemeris(self, epoch: astropy.time.Time, d_min: astropy.time.Time, d_max: astropy.time.Time):
        need_moon = "moon" in self.active_forces
        need_sun = "sun" in self.active_forces or "srp" in self.active_forces
        if not (need_moon or need_sun):
            return

        t_min_req = (d_min - epoch).to_value(u.s)
        t_max_req = (d_max - epoch).to_value(u.s)
        epoch_changed = self._epoch is None or abs((epoch - self._epoch).to_value(u.s)) > 1e-9

        moon_oob = (
            self._moon_eph is None
            or t_min_req < self._moon_eph.t_starts[0]
            or t_max_req > self._moon_eph.t_ends[-1]
        )
        sun_oob = (
            self._sun_eph is None
            or t_min_req < self._sun_eph.t_starts[0]
            or t_max_req > self._sun_eph.t_ends[-1]
        )

        if need_moon and (epoch_changed or moon_oob):
            self._moon_eph = SmoothChebyshevEphemeris("moon", epoch, d_min, d_max)
        if need_sun and (epoch_changed or sun_oob):
            self._sun_eph = SmoothChebyshevEphemeris("sun", epoch, d_min, d_max)

        self._epoch = epoch
        self._atime1 = min(self._atime1, d_min)
        self._atime2 = max(self._atime2, d_max)


    def propagate_sv(
        self,
        epoch: astropy.time.Time,
        sv: np.ndarray,
        dates: astropy.time.Time,
    ) -> np.ndarray:
        if not isinstance(epoch, astropy.time.Time):
            epoch = astropy.time.Time(epoch)
        if not isinstance(dates, astropy.time.Time):
            dates = astropy.time.Time(dates)

        sv = np.ascontiguousarray(sv, dtype=np.float64)
        offset_s = np.atleast_1d((dates - epoch).to_value(u.s)).astype(np.float64)

        d_min = min(epoch, dates.min())
        d_max = max(epoch, dates.max())
        self._ensure_ephemeris(epoch, d_min, d_max)

        if "j22" in self.active_forces and self._gmst0 is None:
            self._gmst0 = _compute_gmst_rad(epoch)
        gmst0 = 0.0 if self._gmst0 is None else self._gmst0

        dummy_starts = np.zeros(1, dtype=np.float64)
        dummy_ends = np.ones(1, dtype=np.float64)
        dummy_coeffs = np.zeros((1, 3, 17), dtype=np.float64)

        use_moon = "moon" in self.active_forces
        use_sun = "sun" in self.active_forces
        use_srp = "srp" in self.active_forces

        m_deg = self._moon_eph.deg if use_moon else 16
        m_starts = self._moon_eph.t_starts if use_moon else dummy_starts
        m_ends = self._moon_eph.t_ends if use_moon else dummy_ends
        m_coeffs = self._moon_eph.coeffs if use_moon else dummy_coeffs

        s_deg = self._sun_eph.deg if (use_sun or use_srp) else 16
        s_starts = self._sun_eph.t_starts if (use_sun or use_srp) else dummy_starts
        s_ends = self._sun_eph.t_ends if (use_sun or use_srp) else dummy_ends
        s_coeffs = self._sun_eph.coeffs if (use_sun or use_srp) else dummy_coeffs

        out_states = np.empty((len(offset_s), 6), dtype=np.float64)

        fwd_mask = offset_s >= 0.0
        if np.any(fwd_mask):
            fwd_idx = np.where(fwd_mask)[0]
            order_fwd = np.argsort(offset_s[fwd_idx])
            sorted_idx = fwd_idx[order_fwd]
            sorted_t = offset_s[sorted_idx]
            _integrate_segment_jit(
                0.0, float(sorted_t[-1]), sv, sorted_t, sorted_idx, out_states,
                self.order, self.tol, self.K, EarthR,
                "j2" in self.active_forces, J2,
                "j22" in self.active_forces, gmst0, OMEGA_EARTH, self.C22, self.S22,
                "j3" in self.active_forces, J3,
                "drag" in self.active_forces, self.C_D, self.AoverM, H0C, rho0C,
                use_moon, MoonK, m_deg, m_starts, m_ends, m_coeffs,
                use_sun, SunK, use_srp, self.C_R, WdivcC,
                s_deg, s_starts, s_ends, s_coeffs,
            )

        bwd_mask = offset_s < 0.0
        if np.any(bwd_mask):
            bwd_idx = np.where(bwd_mask)[0]
            order_bwd = np.argsort(-offset_s[bwd_idx])
            sorted_idx = bwd_idx[order_bwd]
            sorted_t = offset_s[sorted_idx]
            _integrate_segment_jit(
                0.0, float(sorted_t[-1]), sv, sorted_t, sorted_idx, out_states,
                self.order, self.tol, self.K, EarthR,
                "j2" in self.active_forces, J2,
                "j22" in self.active_forces, gmst0, OMEGA_EARTH, self.C22, self.S22,
                "j3" in self.active_forces, J3,
                "drag" in self.active_forces, self.C_D, self.AoverM, H0C, rho0C,
                use_moon, MoonK, m_deg, m_starts, m_ends, m_coeffs,
                use_sun, SunK, use_srp, self.C_R, WdivcC,
                s_deg, s_starts, s_ends, s_coeffs,
            )

        return out_states


if __name__ == "__main__":
    from NumericalPropagator.propagator import propagator

    epoch = astropy.time.Time("2025-06-21T00:00:00", scale="utc")
    #epoch = astropy.time.Time("2025-03-20T00:00:00", scale="utc")
    dates = epoch + np.linspace(0, 5, 501) * u.day

    sv_leo = np.array([7000.0, 0.0, 0.0, 0.0, 7.546, 0.0], dtype=np.float64)
    tp = taylor_propagator(epoch, dates[-1], order=20, tol=1e-15)
    _ = tp.propagate_sv(epoch, sv_leo, dates[:5])

    t0_wall = time.perf_counter()
    traj_tb = tp.propagate_sv(epoch, sv_leo, dates)
    dt_tb_ms = (time.perf_counter() - t0_wall) * 1000.0

    energies = 0.5 * np.linalg.norm(traj_tb[:, 3:], axis=1) ** 2 - EarthK / np.linalg.norm(traj_tb[:, :3], axis=1)
    rel_drift = np.max(np.abs(energies - energies[0])) / np.abs(energies[0])
    print(f"Taylor (order=20) 5-day Two-Body rel energy drift: {rel_drift:.3e} ({dt_tb_ms:.2f} ms)")

    sv_geo = np.array([42164.0, 0.0, 0.0, 0.0, 3.07466, 0.0], dtype=np.float64)
    tp_geo = taylor_propagator(epoch, dates[-1], order=20, tol=1e-15, C_R=1.3, AoverM=2e-8)
    tp_geo.addJ2()
    tp_geo.addJ22(epoch=epoch)
    tp_geo.addJ3()
    tp_geo.addMoon()
    tp_geo.addSun()
    tp_geo.addSRP()
    _ = tp_geo.propagate_sv(epoch, sv_geo, dates[:5])

    t0_wall = time.perf_counter()
    traj_taylor = tp_geo.propagate_sv(epoch, sv_geo, dates)
    dt_geo_ms = (time.perf_counter() - t0_wall) * 1000.0

    dop_geo = propagator(epoch, dates[-1])
    dop_geo.C_R = 1.3
    dop_geo.AoverM = 2e-8

    dop_geo.addJ2()
    dop_geo.addJ22(epoch=epoch)
    dop_geo.addJ3()
    dop_geo.addMoon()
    dop_geo.addSun()
    dop_geo.addSRP()

    t0_wall = time.perf_counter()
    traj_dop = dop_geo.propagate_sv(epoch, sv_geo, dates)
    dt_dop_ms = (time.perf_counter() - t0_wall) * 1000.0

    methods = {
        "j2": "addJ2",
        "j22": "addJ22",
        "j3": "addJ3",
        "moon": "addMoon",
        "sun": "addSun",
        "srp": "addSRP",
    }
    for name, fn in methods.items():
        t_test = taylor_propagator(epoch, dates[-1], order=20, tol=1e-15, C_R=1.3, AoverM=2e-8)
        d_test = propagator(epoch, dates[-1])
        d_test.C_R, d_test.AoverM = 1.3, 2e-8
        kwargs = {"epoch": epoch} if name == "j22" else {}
        getattr(t_test, fn)(**kwargs)
        getattr(d_test, fn)(**kwargs)
        a_taylor = t_test.propagate_sv(epoch, sv_geo, epoch + np.array([0.0, 10.0]) * u.s)[1, 3:]
        a_dop = d_test.propagate_sv(epoch, sv_geo, epoch + np.array([0.0, 10.0]) * u.s)[1, 3:]
        print(f"Force {name:4s} 10s dv diff: {np.linalg.norm(a_taylor - a_dop)*1000:.6e} m/s")

    for name, fn in methods.items():
        t_test = taylor_propagator(epoch, dates[-1], order=20, tol=1e-15, C_R=1.3, AoverM=2e-8)
        d_test = propagator(epoch, dates[-1])
        d_test.C_R, d_test.AoverM = 1.3, 2e-8
        kwargs = {"epoch": epoch} if name == "j22" else {}
        getattr(t_test, fn)(**kwargs)
        getattr(d_test, fn)(**kwargs)
        p_taylor = t_test.propagate_sv(epoch, sv_geo, dates)[:, :3]
        p_dop = d_test.propagate_sv(epoch, sv_geo, dates)[:, :3]
        print(f"Force {name:4s} 5-day max pos diff: {np.max(np.linalg.norm(p_taylor - p_dop, axis=1))*1000:.6f} m")


    
    max_diff_m = np.max(np.linalg.norm(traj_taylor[:, :3] - traj_dop[:, :3], axis=1)) * 1000.0
    print(f"Warm 5-day Full-Force GEO Runtime - Taylor: {dt_geo_ms:.2f} ms | DOP853: {dt_dop_ms:.2f} ms")
    print(f"Max 5-day GEO position difference (Taylor vs. DOP853): {max_diff_m:.6f} m")
