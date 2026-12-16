from numba import njit as jit
import numpy as np

from NumericalPropagator.poliastro.linalg import norm
from NumericalPropagator.poliastro.events import line_of_sight as line_of_sight_fast


@jit
def J2_perturbation(t0, state, k, J2, R):
    r"""Calculates J2_perturbation acceleration (km/s2).

    .. math::

        ec{p} = rac{3}{2}rac{J_{2}\mu R^{2}}{r^{4}}\left [rac{x}{r}\left ( 5rac{z^{2}}{r^{2}}-1 ight )ec{i} + rac{y}{r}\left ( 5rac{z^{2}}{r^{2}}-1 ight )ec{j} + rac{z}{r}\left ( 5rac{z^{2}}{r^{2}}-3 ight )ec{k}ight]

    .. versionadded:: 0.9.0

    Parameters
    ----------
    t0 : float
        Current time (s)
    state : numpy.ndarray
        Six component state vector [x, y, z, vx, vy, vz] (km, km/s).
    k : float
        Standard Gravitational parameter. (km^3/s^2)
    J2 : float
        Oblateness factor
    R : float
        Attractor radius

    Notes
    -----
    The J2 accounts for the oblateness of the attractor. The formula is given in
    Howard Curtis, (12.30)

    """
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
    r"""Calculates J3_perturbation acceleration (km/s2).

    Parameters
    ----------
    t0 : float
        Current time (s)
    state : numpy.ndarray
        Six component state vector [x, y, z, vx, vy, vz] (km, km/s).
    k : float
        Standard Gravitational parameter. (km^3/s^2)
    J3 : float
        Oblateness factor
    R : float
        Attractor radius

    Notes
    -----
    The J3 accounts for the oblateness of the attractor. The formula is given in
    Howard Curtis, problem 12.8
    This perturbation has not been fully validated, see https://github.com/poliastro/poliastro/pull/398

    """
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
    r"""Calculates atmospheric drag acceleration (km/s2) with a co-rotating atmosphere.

    .. math::

        ec{p} = -rac{1}{2}ho v_{rel}\left ( rac{C_{d}A}{m} ight )ec{v_{rel}}

    Parameters
    ----------
    t0 : float
        Current time (s)
    state : numpy.ndarray
        Six component state vector [x, y, z, vx, vy, vz] (km, km/s).
    k : float
        Standard Gravitational parameter (km^3/s^2).
    R : float
        Radius of the attractor (km)
    C_D : float
        Dimensionless drag coefficient ()
    A_over_m : float
        Frontal area/mass of the spacecraft (km^2/kg)
    H0 : float
        Atmospheric scale height, (km)
    rho0 : float
        Exponent density pre-factor, (kg / km^3)
    omega_earth : float, optional
        Angular rotation rate of the attractor around +Z (rad/s). Defaults to Earth's rate.

    Notes
    -----
    Accounts for atmospheric co-rotation via v_rel = v - omega x r.
    """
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
    r"""Calculates atmospheric drag acceleration (km/s2).

    .. math::

        ec{p} = -rac{1}{2}ho v_{rel}\left ( rac{C_{d}A}{m} ight )ec{v_{rel}}

    .. versionadded:: 1.14

    Parameters
    ----------
    t0 : float
        Current time (s).
    state : numpy.ndarray
        Six component state vector [x, y, z, vx, vy, vz] (km, km/s).
    k : float
        Standard Gravitational parameter (km^3/s^2)
    C_D : float
        Dimensionless drag coefficient ()
    A_over_m : float
        Frontal area/mass of the spacecraft (km^2/kg)
    rho : float
        Air density at corresponding state (kg/km^3)

    Notes
    -----
    This function provides the acceleration due to atmospheric drag, as
    computed by a model from poliastro.earth.atmosphere

    """
    v_vec = state[3:]
    v = norm(v_vec)
    B = C_D * A_over_m

    return -(1.0 / 2.0) * rho * B * v * v_vec


def third_body(t0, state, k, k_third, perturbation_body):
    r"""Calculate third body acceleration (km/s2).

    .. math::

        ec{p} = \mu_{m}\left ( rac{ec{r_{m/s}}}{r_{m/s}^3} - rac{ec{r_{m}}}{r_{m}^3} ight )

    Parameters
    ----------
    t0 : float
        Current time (s).
    state : numpy.ndarray
        Six component state vector [x, y, z, vx, vy, vz] (km, km/s).
    k : float
        Standard Gravitational parameter of the attractor (km^3/s^2).
    k_third : float
        Standard Gravitational parameter of the third body (km^3/s^2).
    perturbation_body : callable
        A callable object returning the position of the body that causes the perturbation
        in the attractor frame.

    Notes
    -----
    This formula is taken from Howard Curtis, section 12.10. As an example, a third body could be
    the gravity from the Moon acting on a small satellite.

    """
    body_r = perturbation_body(t0)
    delta_r = body_r - state[:3]
    return (
        k_third * delta_r / norm(delta_r) ** 3
        - k_third * body_r / norm(body_r) ** 3
    )


def radiation_pressure(t0, state, k, R, C_R, A_over_m, Wdivc_s, star):
    r"""Calculates radiation pressure acceleration (km/s2).

    .. math::

        ec{p} = -
u rac{S}{c} \left ( rac{C_{r}A}{m} ight )rac{ec{r}}{r}

    Parameters
    ----------
    t0 : float
        Current time (s).
    state : numpy.ndarray
        Six component state vector [x, y, z, vx, vy, vz] (km, km/s).
    k : float
        Standard Gravitational parameter (km^3/s^2).
    R : float
        Radius of the attractor.
    C_R : float
        Dimensionless radiation pressure coefficient, 1 < C_R < 2 ().
    A_over_m : float
        Effective spacecraft area/mass of the spacecraft (km^2/kg).
    Wdivc_s : float
        Total star emitted power divided by the speed of light (kg km/s^2).
    star : callable
        A callable object returning the position of radiating star
        in the attractor frame.

    Notes
    -----
    This function provides the acceleration due to star light pressure. We follow
    Howard Curtis, section 12.9

    """
    r_star = star(t0)
    r_sat = state[:3]
    P_s = Wdivc_s / (norm(r_star) ** 2)

    nu = float(line_of_sight_fast(r_sat, r_star, R) > 0)
    return -nu * P_s * (C_R * A_over_m) * r_star / norm(r_star)
