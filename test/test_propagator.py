import numpy as np
import astropy.time
import astropy.units as u
import astropy.coordinates as coord
from sgp4.api import Satrec

from NumericalPropagator.propagator import propagator
from NumericalPropagator.perturbations import EarthK


def state_to_elements(rv: np.ndarray, mu: float = EarthK):
    """Convert Cartesian ECI state vector [rx, ry, rz, vx, vy, vz] (km, km/s) to classical orbital elements."""
    r, v = rv[:3], rv[3:]
    r_norm, v_norm = np.linalg.norm(r), np.linalg.norm(v)
    h = np.cross(r, v)
    h_norm = np.linalg.norm(h)
    inc = np.arccos(np.clip(h[2] / h_norm, -1.0, 1.0))

    n_vec = np.cross([0.0, 0.0, 1.0], h)
    raan = np.arctan2(n_vec[1], n_vec[0]) % (2.0 * np.pi)

    e_vec = ((v_norm**2 - mu / r_norm) * r - np.dot(r, v) * v) / mu
    ecc = np.linalg.norm(e_vec)
    sma = 1.0 / (2.0 / r_norm - v_norm**2 / mu)
    return sma, ecc, np.degrees(inc), np.degrees(raan)


def tle_to_gcrs(line1: str, line2: str, times: astropy.time.Time) -> np.ndarray:
    """Propagate a TLE with SGP4 at given Astropy Time(s) and transform TEME -> GCRS (km, km/s)."""
    sat = Satrec.twoline2rv(line1, line2)
    is_scalar = times.isscalar
    if is_scalar:
        times = astropy.time.Time([times])

    jd1 = np.asarray(times.ut1.jd1, dtype=np.float64)
    jd2 = np.asarray(times.ut1.jd2, dtype=np.float64)
    err, r_teme, v_teme = sat.sgp4_array(jd1, jd2)

    if np.any(err != 0):
        bad = np.where(err != 0)[0][0]
        raise RuntimeError(f"SGP4 error code {err[bad]} at index {bad}")

    teme_coord = coord.TEME(
        x=r_teme[:, 0] * u.km,
        y=r_teme[:, 1] * u.km,
        z=r_teme[:, 2] * u.km,
        v_x=v_teme[:, 0] * (u.km / u.s),
        v_y=v_teme[:, 1] * (u.km / u.s),
        v_z=v_teme[:, 2] * (u.km / u.s),
        obstime=times,
    )
    gcrs_coord = teme_coord.transform_to(coord.GCRS(obstime=times))

    pos = gcrs_coord.cartesian.xyz.to_value(u.km).T
    vel = gcrs_coord.velocity.d_xyz.to_value(u.km / u.s).T
    states = np.hstack([pos, vel])
    return states[0] if is_scalar else states


def test_two_body_conservation():
    print("--- Test 1: 10-Day Two-Body Energy & Angular Momentum Conservation ---")
    epoch = astropy.time.Time("2025-01-01T00:00:00", scale="utc")
    dates = epoch + np.linspace(0, 10, 201) * u.day

    a0 = 7078.137  # km (~700 km altitude)
    inc0 = np.radians(98.186)
    v0 = np.sqrt(EarthK / a0)
    sv0 = np.array([a0, 0.0, 0.0, 0.0, v0 * np.cos(inc0), v0 * np.sin(inc0)])

    prop = propagator(epoch, dates[-1])
    prop.clearForces()
    traj = prop.propagate_sv(epoch, sv0, dates)

    r_norms = np.linalg.norm(traj[:, :3], axis=1)
    v_norms = np.linalg.norm(traj[:, 3:], axis=1)
    energies = 0.5 * v_norms**2 - EarthK / r_norms
    rel_energy_drift = np.max(np.abs(energies - energies[0])) / np.abs(energies[0])

    h_vecs = np.cross(traj[:, :3], traj[:, 3:])
    h_norms = np.linalg.norm(h_vecs, axis=1)
    rel_h_drift = np.max(np.abs(h_norms - h_norms[0])) / h_norms[0]

    print(f"Max relative energy drift:           {rel_energy_drift:.3e} (expected < 1e-10)")
    print(f"Max relative angular momentum drift: {rel_h_drift:.3e} (expected < 1e-10)\n")


def test_sso_j2_precession():
    print("--- Test 2: Sun-Synchronous Orbit J2 RAAN Precession ---")
    epoch = astropy.time.Time("2025-01-01T00:00:00", scale="utc")
    dates = epoch + np.linspace(0, 10, 101) * u.day

    a0 = 7078.137  # km
    inc0 = np.radians(98.186)
    v0 = np.sqrt(EarthK / a0)
    sv0 = np.array([a0, 0.0, 0.0, 0.0, v0 * np.cos(inc0), v0 * np.sin(inc0)])

    prop = propagator(epoch, dates[-1])
    prop.clearForces()
    prop.addJ2()
    traj = prop.propagate_sv(epoch, sv0, dates)

    _, _, _, raan_start = state_to_elements(traj[0])
    _, _, _, raan_end = state_to_elements(traj[-1])
    raan_rate = ((raan_end - raan_start + 180.0) % 360.0 - 180.0) / 10.0

    print(f"Simulated RAAN drift: {raan_rate:+.4f} deg/day (expected ~ +0.9856 deg/day)\n")


def test_lageos1_vs_sgp4():
    print("--- Test 3: 5-Day LAGEOS-1 (J2 + J3 + Moon + Sun + SRP) vs. SGP4 ---")
    # LAGEOS-1 (NORAD 08820) sample TLE (high-altitude ~5900 km circular orbit, negligible drag)
    line1 = "1 08820U 76039A   25001.50000000  .00000010  00000-0  00000-0 0  9991"
    line2 = "2 08820 109.8450 120.4500 0044500 250.1200 109.5000  6.38664950112345"

    sat = Satrec.twoline2rv(line1, line2)
    epoch = astropy.time.Time(sat.jdsatepoch, sat.jdsatepochF, format="jd", scale="utc")
    dates = epoch + np.linspace(0, 5, 121) * u.day  # 1-hour steps for 5 days

    # Reference SGP4 trajectory converted from TEME -> GCRS
    sgp4_gcrs = tle_to_gcrs(line1, line2, dates)
    sv0 = sgp4_gcrs[0]

    # Numerical propagation with full conservative + third-body + SRP model (no drag at 5900 km)
    # LAGEOS-1 physical constants: A/m ~ 6.9e-10 km^2/kg, C_R ~ 1.13
    prop = propagator(epoch, dates[-1])
    prop.clearForces()
    prop.C_R = 1.13
    prop.AoverM = 6.9e-10
    prop.addJ2()
    prop.addJ3()
    prop.addMoon()
    prop.addSun()
    prop.addSRP()

    num_gcrs = prop.propagate_sv(epoch, sv0, dates)

    pos_diff = np.linalg.norm(num_gcrs[:, :3] - sgp4_gcrs[:, :3], axis=1)
    vel_diff = np.linalg.norm(num_gcrs[:, 3:] - sgp4_gcrs[:, 3:], axis=1)

    print(f"Initial position mismatch: {pos_diff[0] * 1000:.3f} m")
    print(f"Max 5-day position diff vs SGP4: {np.max(pos_diff):.3f} km")
    print(f"Final 5-day position diff vs SGP4: {pos_diff[-1]:.3f} km")
    print(f"Final 5-day velocity diff vs SGP4: {vel_diff[-1] * 1000:.3f} m/s\n")


if __name__ == "__main__":
    test_two_body_conservation()
    test_sso_j2_precession()
    test_lageos1_vs_sgp4()
