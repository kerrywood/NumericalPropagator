"""
Verification script comparing:
1. New GCRS <-> ITRS J22 acceleration vs. legacy GMST-only J22 acceleration
2. New GCRS <-> ITRS J2 & J3 zonal accelerations vs. legacy GCRS-aligned J2 & J3
3. New co-rotating atmospheric drag vs. legacy inertial-velocity drag
4. Full 24-hour LEO propagation position/velocity differences (broken down by J2/J3 vs J22+Drag)
"""

import numpy as np
from numba import njit
import astropy.time
import astropy.units as u
import pandas as pd

from NumericalPropagator import body_position
from NumericalPropagator.perturbations import (
    J2_perturbation_itrs,
    J3_perturbation_itrs,
    J22_perturbation,
    J2,
    J3,
    C22,
    S22,
    OMEGA_EARTH,
    EarthK,
    EarthR,
    H0C,
    rho0C,
)
from NumericalPropagator.poliastro.perturbations import (
    J2_perturbation,
    J3_perturbation,
    atmospheric_drag_exponential,
)
from NumericalPropagator.propagator import propagator


# -----------------------------------------------------------------------------------------------------
# Legacy implementations preserved for side-by-side comparison
# -----------------------------------------------------------------------------------------------------
@njit
def legacy_J22_perturbation(
    t0: float,
    state: np.ndarray,
    k: float,
    R: float,
    gmst0: float,
    omega_earth: float = OMEGA_EARTH,
    c22: float = C22,
    s22: float = S22,
) -> np.ndarray:
    x, y, z = state[0], state[1], state[2]
    r2 = x * x + y * y + z * z
    r = np.sqrt(r2)
    r5 = r2 * r2 * r
    r7 = r5 * r2

    theta = gmst0 + omega_earth * t0
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    x_ef = cos_t * x + sin_t * y
    y_ef = -sin_t * x + cos_t * y
    z_ef = z

    mu_r2 = 3.0 * k * (R * R)
    x2_y2 = x_ef * x_ef - y_ef * y_ef
    xy2 = 2.0 * x_ef * y_ef
    tess_term = c22 * x2_y2 + s22 * xy2

    ax_ef = mu_r2 * (
        (2.0 * c22 * x_ef + 2.0 * s22 * y_ef) / r5 - 5.0 * x_ef * tess_term / r7
    )
    ay_ef = mu_r2 * (
        (-2.0 * c22 * y_ef + 2.0 * s22 * x_ef) / r5 - 5.0 * y_ef * tess_term / r7
    )
    az_ef = mu_r2 * (-5.0 * z_ef * tess_term / r7)

    ax = cos_t * ax_ef - sin_t * ay_ef
    ay = sin_t * ax_ef + cos_t * ay_ef
    az = az_ef
    return np.array([ax, ay, az])


@njit
def legacy_atmospheric_drag_exponential(t0, state, k, R, C_D, A_over_m, H0, rho0):
    H = np.sqrt(state[0] ** 2 + state[1] ** 2 + state[2] ** 2)
    v_vec = state[3:]
    v = np.sqrt(v_vec[0] ** 2 + v_vec[1] ** 2 + v_vec[2] ** 2)
    B = C_D * A_over_m
    rho = rho0 * np.exp(-(H - R) / H0)
    return -0.5 * rho * B * v * v_vec


# -----------------------------------------------------------------------------------------------------
def run_verification():
    epoch = astropy.time.Time("2026-12-16T00:00:00", scale="utc")
    # 400 km circular LEO state (km, km/s)
    r0 = np.array([6778.1366, 0.0, 0.0], dtype=np.float64)
    v_circ = np.sqrt(EarthK / np.linalg.norm(r0))
    inc = np.deg2rad(28.5)
    v0 = np.array([0.0, v_circ * np.cos(inc), v_circ * np.sin(inc)], dtype=np.float64)
    state = np.hstack([r0, v0])

    rotator = body_position.get_gcrs_to_itrs(
        epoch - 1 * u.day, epoch + 1 * u.day, epoch=epoch
    )
    gmst0 = float(epoch.sidereal_time("mean", "greenwich").to_value(u.rad))
    t_test = 3600.0
    R_mat = rotator(t_test)

    # 1. Single-point J2 & J3 comparison (ITRS pole vs GCRS J2000 pole)
    a_j2_new = J2_perturbation_itrs(t_test, state, EarthK, EarthR, R_mat, J2)
    a_j2_old = J2_perturbation(t_test, state, EarthK, J2, EarthR)
    j2_diff = np.linalg.norm(a_j2_new - a_j2_old)
    j2_rel = j2_diff / np.linalg.norm(a_j2_new)

    a_j3_new = J3_perturbation_itrs(t_test, state, EarthK, EarthR, R_mat, J3)
    a_j3_old = J3_perturbation(t_test, state, EarthK, J3, EarthR)
    j3_diff = np.linalg.norm(a_j3_new - a_j3_old)
    j3_rel = j3_diff / np.linalg.norm(a_j3_new)

    print("=== 1. J2 & J3 Zonal Acceleration Comparison (t = +3600 s) ===")
    print(f"J2 New (ITRS) : {a_j2_new} km/s^2")
    print(f"J2 Old (GCRS) : {a_j2_old} km/s^2")
    print(f"J2 Abs diff   : {j2_diff:.3e} km/s^2 ({j2_rel * 100:.4f}% relative)")
    print(f"J3 New (ITRS) : {a_j3_new} km/s^2")
    print(f"J3 Old (GCRS) : {a_j3_old} km/s^2")
    print(f"J3 Abs diff   : {j3_diff:.3e} km/s^2 ({j3_rel * 100:.4f}% relative)\n")

    # 2. Single-point J22 comparison (GCRS <-> ITRS vs GMST-only)
    a_j22_new = J22_perturbation(state, EarthK, EarthR, R_mat)
    a_j22_old = legacy_J22_perturbation(t_test, state, EarthK, EarthR, gmst0)
    j22_diff = np.linalg.norm(a_j22_new - a_j22_old)
    j22_rel = j22_diff / np.linalg.norm(a_j22_new)

    print("=== 2. J22 Tesseral Acceleration Comparison (t = +3600 s) ===")
    print(f"J22 New (ITRS): {a_j22_new} km/s^2")
    print(f"J22 Old (GMST): {a_j22_old} km/s^2")
    print(f"J22 Abs diff  : {j22_diff:.3e} km/s^2 ({j22_rel * 100:.4f}% relative)\n")

    # 3. Single-point Atmospheric Drag comparison (co-rotating vs inertial)
    C_D = 2.2
    AoverM = 1e-8  # 0.01 m^2/kg = 1e-8 km^2/kg

    a_drag_new = atmospheric_drag_exponential(
        t_test, state, EarthK, EarthR, C_D, AoverM, H0C, rho0C, OMEGA_EARTH
    )
    a_drag_old = legacy_atmospheric_drag_exponential(
        t_test, state, EarthK, EarthR, C_D, AoverM, H0C, rho0C
    )
    drag_diff = np.linalg.norm(a_drag_new - a_drag_old)
    drag_mag_reduction = (
        1.0 - np.linalg.norm(a_drag_new) / np.linalg.norm(a_drag_old)
    ) * 100.0

    print("=== 3. Atmospheric Drag Comparison (400 km LEO, i=28.5 deg) ===")
    print(f"New (Co-rotating): {a_drag_new} km/s^2 (|a| = {np.linalg.norm(a_drag_new):.3e})")
    print(f"Old (Inertial)   : {a_drag_old} km/s^2 (|a| = {np.linalg.norm(a_drag_old):.3e})")
    print(f"Abs diff         : {drag_diff:.3e} km/s^2")
    print(f"Drag reduction   : {drag_mag_reduction:.2f}% (expected ~10-11% for prograde 28.5 deg LEO)\n")

    # 4. 24-Hour Propagation Comparison: J2 + J3 only (ITRS vs GCRS)
    dates = astropy.time.Time(
        pd.date_range(epoch.to_datetime(), (epoch + 1 * u.day).to_datetime(), freq="10min")
    )

    p_zonal_new = propagator(epoch, epoch + 1 * u.day)
    p_zonal_new.addJ2()
    p_zonal_new.addJ3()
    traj_zonal_new = p_zonal_new.propagate_sv(epoch, state, dates)

    p_zonal_old = propagator(epoch, epoch + 1 * u.day)
    p_zonal_old.forces["j2"] = lambda t0, s, k: J2_perturbation(t0, s, k, J2, EarthR)
    p_zonal_old.forces["j3"] = lambda t0, s, k: J3_perturbation(t0, s, k, J3, EarthR)
    traj_zonal_old = p_zonal_old.propagate_sv(epoch, state, dates)

    zonal_pos_diff_km = np.linalg.norm(traj_zonal_new[:, :3] - traj_zonal_old[:, :3], axis=1)
    zonal_vel_diff_ms = np.linalg.norm(traj_zonal_new[:, 3:] - traj_zonal_old[:, 3:], axis=1) * 1000.0

    print("=== 4. 24-Hour LEO Delta: J2 + J3 Only (ITRS vs. GCRS) ===")
    print(f"Final position delta : {zonal_pos_diff_km[-1] * 1000.0:.2f} m ({zonal_pos_diff_km[-1]:.4f} km)")
    print(f"Max position delta   : {np.max(zonal_pos_diff_km) * 1000.0:.2f} m ({np.max(zonal_pos_diff_km):.4f} km)")
    print(f"Final velocity delta : {zonal_vel_diff_ms[-1]:.4f} m/s\n")

    # 5. 24-Hour Propagation Comparison: Combined J2 + J3 + J22 + Drag (New vs. Legacy)
    p_full_new = propagator(epoch, epoch + 1 * u.day)
    p_full_new.C_D = C_D
    p_full_new.AoverM = AoverM
    p_full_new.addJ2()
    p_full_new.addJ3()
    p_full_new.addJ22()
    p_full_new.addAtmosphereExponential()
    traj_full_new = p_full_new.propagate_sv(epoch, state, dates)

    p_full_old = propagator(epoch, epoch + 1 * u.day)
    p_full_old.forces["j2"] = lambda t0, s, k: J2_perturbation(t0, s, k, J2, EarthR)
    p_full_old.forces["j3"] = lambda t0, s, k: J3_perturbation(t0, s, k, J3, EarthR)
    p_full_old.forces["j22"] = lambda t0, s, k: legacy_J22_perturbation(t0, s, k, EarthR, gmst0)
    p_full_old.forces["drag"] = lambda t0, s, k: legacy_atmospheric_drag_exponential(
        t0, s, k, EarthR, C_D, AoverM, H0C, rho0C
    )
    traj_full_old = p_full_old.propagate_sv(epoch, state, dates)

    full_pos_diff_km = np.linalg.norm(traj_full_new[:, :3] - traj_full_old[:, :3], axis=1)
    full_vel_diff_ms = np.linalg.norm(traj_full_new[:, 3:] - traj_full_old[:, 3:], axis=1) * 1000.0

    print("=== 5. 24-Hour LEO Delta: Combined J2 + J3 + J22 + Drag (New vs. Legacy) ===")
    print(f"Final position delta : {full_pos_diff_km[-1] * 1000.0:.2f} m ({full_pos_diff_km[-1]:.4f} km)")
    print(f"Max position delta   : {np.max(full_pos_diff_km) * 1000.0:.2f} m ({np.max(full_pos_diff_km):.4f} km)")
    print(f"Final velocity delta : {full_vel_diff_ms[-1]:.4f} m/s")


if __name__ == "__main__":
    run_verification()
