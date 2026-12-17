from numba import njit as jit
import numpy as np

from NumericalPropagator.poliastro.linalg import norm
from NumericalPropagator.poliastro.events import line_of_sight as line_of_sight_fast


@jit
def _eval_cubic_spline_3d(t0, x_knots, coeffs):
    """
    Evaluate a 1D-parameterized, 3-component SciPy CubicSpline inside @njit.

    Parameters
    ----------
    t0 : float
        Evaluation offset (s).
    x_knots : numpy.ndarray, shape (M,)
        Spline breakpoints (sorted ascending).
    coeffs : numpy.ndarray, shape (4, M - 1, 3)
        Piecewise cubic coefficients from scipy.interpolate.CubicSpline.c
        (where axis 0 is degree [3, 2, 1, 0], axis 1 is interval, axis 2 is [x, y, z]).
    """
    n_intervals = x_knots.shape[0] - 1
    if t0 < x_knots[0] or t0 > x_knots[n_intervals]:
        raise ValueError("Spline evaluation time t0 is outside cached knot range.")

    # Binary search for interval i such that x_knots[i] <= t0 <= x_knots[i + 1]
    idx = np.searchsorted(x_knots, t0, side="right") - 1
    if idx < 0:
        idx = 0
    elif idx >= n_intervals:
        idx = n_intervals - 1

    dt = t0 - x_knots[idx]
    out = np.empty(3, dtype=np.float64)
    for d in range(3):
        c0 = coeffs[0, idx, d]
        c1 = coeffs[1, idx, d]
        c2 = coeffs[2, idx, d]
        c3 = coeffs[3, idx, d]
        out[d] = ((c0 * dt + c1) * dt + c2) * dt + c3
    return out


@jit
def J2_perturbation(t0, state, k, J2, R):
    r"""Calculates J2_perturbation acceleration (km/s2)."""
    x, y, z = state[:3]
    r = norm(state[:3])
    factor = 1.5 * J2 * k * (R**2) / (r**5)
    z_r_sq = (z / r) ** 2
    ax = factor * x * (5.0 * z_r_sq - 1.0)
    ay = factor * y * (5.0 * z_r_sq - 1.0)
    az = factor * z * (5.0 * z_r_sq - 3.0)
    return np.array([ax, ay, az])


@jit
def J3_perturbation(t0, state, k, J3, R):
    r"""Calculates J3_perturbation acceleration (km/s2)."""
    r_vec = state[:3]
    r = norm(r_vec)

    factor = (1.0 / 2.0) * k * J3 * (R**3) / (r**5)
    cos_phi = r_vec[2] / r

    a_x = 5.0 * r_vec[0] / r * (7.0 * cos_phi**3 - 3.0 * cos_phi)
    a_y = 5.0 * r_vec[1] / r * (7.0 * cos_phi**3 - 3.0 * cos_phi)
    a_z = 3.0 * (35.0 / 3.0 * cos_phi**4 - 10.0 * cos_phi**2 + 1)
    return np.array([a_x, a_y, a_z]) * factor


@jit
def atmospheric_drag_exponential(
    t0, state, k, R, C_D, A_over_m, H0, rho0, omega_earth=7.2921158553e-05
):
    r"""Calculates atmospheric drag acceleration (km/s2) with a co-rotating atmosphere."""
    x, y, z = state[0], state[1], state[2]
    vx, vy, vz = state[3], state[4], state[5]

    H = np.sqrt(x * x + y * y + z * z)

    # Atmosphere velocity: omega x r = [-omega * y, omega * x, 0]
    v_rel_x = vx + omega_earth * y
    v_rel_y = vy - omega_earth * x
    v_rel_z = vz

    v_rel = np.sqrt(v_rel_x * v_rel_x + v_rel_y * v_rel_y + v_rel_z * v_rel_z)
    B = C_D * A_over_m
    rho = rho0 * np.exp(-(H - R) / H0)

    factor = -0.5 * rho * B * v_rel
    return np.array([factor * v_rel_x, factor * v_rel_y, factor * v_rel_z])


@jit
def atmospheric_drag(t0, state, k, C_D, A_over_m, rho):
    r"""Calculates atmospheric drag acceleration (km/s2)."""
    v_vec = state[3:]
    v = norm(v_vec)
    B = C_D * A_over_m

    return -(1.0 / 2.0) * rho * B * v * v_vec


@jit
def third_body_fast(t0, state, k, k_third, x_knots, coeffs):
    r"""Numba @njit third-body acceleration (km/s2) using pre-computed spline arrays."""
    body_r = _eval_cubic_spline_3d(t0, x_knots, coeffs)
    delta_r = body_r - state[:3]
    d_norm = norm(delta_r)
    b_norm = norm(body_r)
    return (
        k_third * delta_r / (d_norm * d_norm * d_norm)
        - k_third * body_r / (b_norm * b_norm * b_norm)
    )


@jit
def radiation_pressure_fast(t0, state, k, R, C_R, A_over_m, Wdivc_s, x_knots, coeffs):
    r"""Numba @njit solar radiation pressure acceleration (km/s2) using pre-computed spline arrays."""
    r_star = _eval_cubic_spline_3d(t0, x_knots, coeffs)
    r_sat = state[:3]
    r_star_norm = norm(r_star)
    P_s = Wdivc_s / (r_star_norm * r_star_norm)

    nu = 1.0 if line_of_sight_fast(r_sat, r_star, R) > 0.0 else 0.0
    return -nu * P_s * (C_R * A_over_m) * r_star / r_star_norm


def third_body(t0, state, k, k_third, perturbation_body):
    r"""Calculate third body acceleration (km/s2) from a Python callable."""
    body_r = perturbation_body(t0)
    delta_r = body_r - state[:3]
    return (
        k_third * delta_r / norm(delta_r) ** 3
        - k_third * body_r / norm(body_r) ** 3
    )


def radiation_pressure(t0, state, k, R, C_R, A_over_m, Wdivc_s, star):
    r"""Calculates radiation pressure acceleration (km/s2) from a Python callable."""
    r_star = star(t0)
    r_sat = state[:3]
    P_s = Wdivc_s / (norm(r_star) ** 2)

    nu = float(line_of_sight_fast(r_sat, r_star, R) > 0)
    return -nu * P_s * (C_R * A_over_m) * r_star / norm(r_star)
