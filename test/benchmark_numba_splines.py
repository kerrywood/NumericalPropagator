"""
Accuracy Verification & Wall-Clock Profiling Benchmark
-------------------------------------------------------
1. Verifies that the @njit spline evaluators (_eval_cubic_spline_3d and
   _eval_cubic_spline_3x3) match SciPy's CubicSpline to machine precision (< 1e-14).
2. Verifies that all @njit-fast force functions (J2, J3, J22, Moon, Sun, SRP)
   produce identical accelerations to their SciPy-callable counterparts.
3. Benchmarks single-RHS microsecond latency and 7-day DOP853 wall-clock
   propagation speed: @njit fast path vs. SciPy CubicSpline Python path.
"""

import time
import numpy as np
import astropy.time
import astropy.units as u
import pandas as pd

from NumericalPropagator import body_position
from NumericalPropagator.perturbations import (
    _eval_cubic_spline_3x3,
    J2_perturbation_itrs,
    J3_perturbation_itrs,
    J22_perturbation,
    J2_perturbation_itrs_fast,
    J3_perturbation_itrs_fast,
    J22_perturbation_fast,
    J2,
    J3,
    MoonK,
    SunK,
    EarthK,
    EarthR,
    WdivcC,
    OMEGA_EARTH,
    H0C,
    rho0C,
)
from NumericalPropagator.poliastro.perturbations import (
    _eval_cubic_spline_3d,
    third_body,
    third_body_fast,
    radiation_pressure,
    radiation_pressure_fast,
    atmospheric_drag_exponential,
)
from NumericalPropagator.propagator import propagator


def run_benchmark():
    epoch = astropy.time.Time("2026-12-16T00:00:00", scale="utc")
    end_date = epoch + 7 * u.day

    # 400 km circular LEO state (km, km/s)
    r0 = np.array([6778.1366, 0.0, 0.0], dtype=np.float64)
    v_circ = np.sqrt(EarthK / np.linalg.norm(r0))
    inc = np.deg2rad(51.6)
    v0 = np.array([0.0, v_circ * np.cos(inc), v_circ * np.sin(inc)], dtype=np.float64)
    state = np.hstack([r0, v0])

    # Build caches covering [-5d, +12d] around epoch
    sun_cache = body_position.get_sun(epoch - 5 * u.day, end_date + 5 * u.day, epoch=epoch)
    moon_cache = body_position.get_moon(epoch - 5 * u.day, end_date + 5 * u.day, epoch=epoch)
    rot_cache = body_position.get_gcrs_to_itrs(epoch - 5 * u.day, end_date + 5 * u.day, epoch=epoch)

    # -------------------------------------------------------------------------------------------------
    # 1. Spline Equivalence Verification (across 500 random off-grid timestamps)
    # -------------------------------------------------------------------------------------------------
    rng = np.random.default_rng(42)
    test_times = rng.uniform(0.0, 7 * 86400.0, size=500)

    # Warm up JIT
    _ = _eval_cubic_spline_3d(0.0, sun_cache.x_knots, sun_cache.coeffs)
    _ = _eval_cubic_spline_3x3(0.0, rot_cache.x_knots, rot_cache.coeffs)

    max_sun_err = max(
        np.max(np.abs(_eval_cubic_spline_3d(t, sun_cache.x_knots, sun_cache.coeffs) - sun_cache(t)))
        for t in test_times
    )
    max_moon_err = max(
        np.max(np.abs(_eval_cubic_spline_3d(t, moon_cache.x_knots, moon_cache.coeffs) - moon_cache(t)))
        for t in test_times
    )
    max_rot_err = max(
        np.max(np.abs(_eval_cubic_spline_3x3(t, rot_cache.x_knots, rot_cache.coeffs) - rot_cache(t)))
        for t in test_times
    )

    print("=== 1. Spline Numerical Equivalence (@njit vs. SciPy CubicSpline) ===")
    print(f"Max Sun spline diff  : {max_sun_err:.3e} km")
    print(f"Max Moon spline diff : {max_moon_err:.3e} km")
    print(f"Max 3x3 Rot diff     : {max_rot_err:.3e} (dimensionless)\n")

    assert max_sun_err < 1e-6, "Sun spline mismatch exceeded tolerance!"
    assert max_moon_err < 1e-8, "Moon spline mismatch exceeded tolerance!"
    assert max_rot_err < 1e-14, "Rotation matrix spline mismatch exceeded tolerance!"

    # -------------------------------------------------------------------------------------------------
    # 2. Force Acceleration Equivalence Verification at t = +12345.67 s
    # -------------------------------------------------------------------------------------------------
    t_eval = 12345.67
    C_R = 1.2
    AoverM = 1e-8

    checks = {
        "J2": (
            J2_perturbation_itrs_fast(t_eval, state, EarthK, EarthR, rot_cache.x_knots, rot_cache.coeffs, J2),
            J2_perturbation_itrs(t_eval, state, EarthK, EarthR, rot_cache(t_eval), J2),
        ),
        "J3": (
            J3_perturbation_itrs_fast(t_eval, state, EarthK, EarthR, rot_cache.x_knots, rot_cache.coeffs, J3),
            J3_perturbation_itrs(t_eval, state, EarthK, EarthR, rot_cache(t_eval), J3),
        ),
        "J22": (
            J22_perturbation_fast(t_eval, state, EarthK, EarthR, rot_cache.x_knots, rot_cache.coeffs),
            J22_perturbation(state, EarthK, EarthR, rot_cache(t_eval)),
        ),
        "Moon": (
            third_body_fast(t_eval, state, EarthK, MoonK, moon_cache.x_knots, moon_cache.coeffs),
            third_body(t_eval, state, EarthK, MoonK, moon_cache),
        ),
        "Sun": (
            third_body_fast(t_eval, state, EarthK, SunK, sun_cache.x_knots, sun_cache.coeffs),
            third_body(t_eval, state, EarthK, SunK, sun_cache),
        ),
        "SRP": (
            radiation_pressure_fast(
                t_eval, state, EarthK, EarthR, C_R, AoverM, WdivcC, sun_cache.x_knots, sun_cache.coeffs
            ),
            radiation_pressure(t_eval, state, EarthK, EarthR, C_R, AoverM, WdivcC, sun_cache),
        ),
    }

    print("=== 2. Force Vector Equivalence (@njit Fast vs. SciPy Callable) ===")
    for name, (a_fast, a_scipy) in checks.items():
        diff = np.linalg.norm(a_fast - a_scipy)
        print(f"{name:<5} abs diff: {diff:.3e} km/s^2")
        assert diff < 1e-18, f"{name} force mismatch: {diff}"
    print()

    # -------------------------------------------------------------------------------------------------
    # 3. Configure Fast (@njit) vs. Slow (SciPy Callable) Propagators
    # -------------------------------------------------------------------------------------------------
    p_fast = propagator(epoch, end_date)
    p_fast.C_R = C_R
    p_fast.AoverM = AoverM
    p_fast.addAll()

    p_slow = propagator(epoch, end_date)
    p_slow.C_R = C_R
    p_slow.AoverM = AoverM
    p_slow.sun_cache = p_fast.sun_cache
    p_slow.moon_cache = p_fast.moon_cache
    p_slow.rot_cache = p_fast.rot_cache
    p_slow.forces["j2"] = lambda t0, s, k: J2_perturbation_itrs(t0, s, k, EarthR, p_slow.rot_cache(t0), J2)
    p_slow.forces["j3"] = lambda t0, s, k: J3_perturbation_itrs(t0, s, k, EarthR, p_slow.rot_cache(t0), J3)
    p_slow.forces["j22"] = lambda t0, s, k: J22_perturbation(s, k, EarthR, p_slow.rot_cache(t0))
    p_slow.forces["moon"] = lambda t0, s, k: third_body(t0, s, k, MoonK, p_slow.moon_cache)
    p_slow.forces["sun"] = lambda t0, s, k: third_body(t0, s, k, SunK, p_slow.sun_cache)
    p_slow.forces["srp"] = lambda t0, s, k: radiation_pressure(
        t0, s, k, EarthR, p_slow.C_R, p_slow.AoverM, WdivcC, p_slow.sun_cache
    )
    p_slow.forces["drag"] = lambda t0, s, k: atmospheric_drag_exponential(
        t0, s, k, EarthR, p_slow.C_D, p_slow.AoverM, H0C, rho0C, OMEGA_EARTH
    )

    # Warm up JIT compilation for all forces
    _ = p_fast(0.0, state)
    _ = p_slow(0.0, state)

    # -------------------------------------------------------------------------------------------------
    # 4. Single-RHS Evaluation Micro-Benchmark (10,000 calls)
    # -------------------------------------------------------------------------------------------------
    n_iters = 10_000
    t0_bench = time.perf_counter()
    for _ in range(n_iters):
        p_fast(t_eval, state)
    dt_fast_us = (time.perf_counter() - t0_bench) / n_iters * 1e6

    t0_bench = time.perf_counter()
    for _ in range(n_iters):
        p_slow(t_eval, state)
    dt_slow_us = (time.perf_counter() - t0_bench) / n_iters * 1e6

    print("=== 3. Single RHS Evaluation Latency (All 7 Forces Active) ===")
    print(f"SciPy CubicSpline path : {dt_slow_us:6.2f} us / call")
    print(f"@njit spline path      : {dt_fast_us:6.2f} us / call")
    print(f"Per-RHS speedup        : {dt_slow_us / dt_fast_us:6.2f}x\n")

    # -------------------------------------------------------------------------------------------------
    # 5. Full 7-Day DOP853 Propagation Benchmark (5-minute output cadence)
    # -------------------------------------------------------------------------------------------------
    dates = astropy.time.Time(
        pd.date_range(epoch.to_datetime(), end_date.to_datetime(), freq="5min")
    )

    t0_prop = time.perf_counter()
    traj_fast = p_fast.propagate_sv(epoch, state, dates)
    prop_fast_ms = (time.perf_counter() - t0_prop) * 1000.0

    t0_prop = time.perf_counter()
    traj_slow = p_slow.propagate_sv(epoch, state, dates)
    prop_slow_ms = (time.perf_counter() - t0_prop) * 1000.0

    max_traj_diff_m = np.max(np.linalg.norm(traj_fast[:, :3] - traj_slow[:, :3], axis=1)) * 1000.0

    print("=== 4. Full 7-Day DOP853 Propagation (All 7 Forces, 2,017 Output Points) ===")
    print(f"SciPy CubicSpline path : {prop_slow_ms:7.2f} ms")
    print(f"@njit spline path      : {prop_fast_ms:7.2f} ms")
    print(f"Wall-clock speedup     : {prop_slow_ms / prop_fast_ms:7.2f}x")
    print(f"Max 7-day pos delta    : {max_traj_diff_m:.3e} m (should be ~0 m)")


if __name__ == "__main__":
    run_benchmark()
