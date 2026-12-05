import numpy as np
import astropy.time
import astropy.units as u
import astropy.coordinates as coord
from sgp4.api import Satrec

from NumericalPropagator.propagator import propagator
from NumericalPropagator.perturbations import EarthK


def tle_to_gcrs(line1: str, line2: str, epochs: astropy.time.Time) -> np.ndarray:
    """Propagate a TLE with SGP4 (SDP4 for deep-space) and transform TEME -> GCRS."""
    sat = Satrec.twoline2rv(line1, line2)
    is_scalar = epochs.isscalar
    if is_scalar:
        epochs = astropy.time.Time([epochs])

    states = []
    for t in epochs:
        err, r_teme, v_teme = sat.sgp4(t.ut1.jd1, t.ut1.jd2)
        if err != 0:
            raise RuntimeError(f"SGP4 propagation error {err} at {t.iso}")
        teme = coord.TEME(
            x=r_teme[0] * u.km,
            y=r_teme[1] * u.km,
            z=r_teme[2] * u.km,
            v_x=v_teme[0] * (u.km / u.s),
            v_y=v_teme[1] * (u.km / u.s),
            v_z=v_teme[2] * (u.km / u.s),
            obstime=t,
        )
        gcrs = teme.transform_to(coord.GCRS(obstime=t))
        pos = gcrs.cartesian.xyz.to_value(u.km)
        vel = gcrs.velocity.d_xyz.to_value(u.km / u.s)
        states.append(np.concatenate([pos, vel]))

    arr = np.array(states)
    return arr[0] if is_scalar else arr


def state_to_elements(rv: np.ndarray, mu: float = EarthK):
    """Compute classical osculating orbital elements (a [km], e, i [deg], RAAN [deg])."""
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


def decompose_ric(r_ref: np.ndarray, v_ref: np.ndarray, dr: np.ndarray) -> np.ndarray:
    """Project position difference vector dr into Radial, In-Track, Cross-Track (RIC) frame."""
    r_hat = r_ref / np.linalg.norm(r_ref)
    h_vec = np.cross(r_ref, v_ref)
    c_hat = h_vec / np.linalg.norm(h_vec)
    i_hat = np.cross(c_hat, r_hat)
    return np.array([np.dot(dr, r_hat), np.dot(dr, i_hat), np.dot(dr, c_hat)])


def test_geo_vs_sgp4():
    print("--- GEO Benchmark: 5-Day GOES-16 (J2 + J3 + Moon + Sun + SRP) vs. SGP4 ---")
    # GOES-16 (NORAD 41866) geostationary TLE at ~75.2 deg W
    line1 = "1 41866U 16071A   25001.50000000 -.00000180  00000-0  00000-0 0  9995"
    line2 = "2 41866   0.0150 265.4320 0001200 145.2000 214.8000  1.00270150 29654"

    sat = Satrec.twoline2rv(line1, line2)
    epoch = astropy.time.Time(sat.jdsatepoch, sat.jdsatepochF, format="jd", scale="utc")
    dates = epoch + np.linspace(0, 5, 121) * u.day  # 1-hour steps over 5 days

    sgp4_states = tle_to_gcrs(line1, line2, dates)
    sv0 = np.ascontiguousarray(sgp4_states[0])

    # Typical GEO spacecraft: A/m ~ 0.02 m^2/kg = 2e-8 km^2/kg, C_R ~ 1.3
    prop = propagator(epoch, dates[-1])
    prop.AoverM = 2.0e-8
    prop.C_R = 1.3
    prop.addJ2()
    prop.addJ3()
    prop.addMoon()
    prop.addSun()
    prop.addSRP()

    num_states = prop.propagate_sv(epoch, sv0, dates)
    assert num_states is not None, "Numerical propagation failed!"

    pos_diff = num_states[:, :3] - sgp4_states[:, :3]
    vel_diff = num_states[:, 3:] - sgp4_states[:, 3:]
    pos_err_km = np.linalg.norm(pos_diff, axis=1)
    vel_err_ms = np.linalg.norm(vel_diff, axis=1) * 1000.0

    ric_final = decompose_ric(sgp4_states[-1, :3], sgp4_states[-1, 3:], pos_diff[-1])
    sma0, ecc0, inc0, _ = state_to_elements(num_states[0])
    sma1, ecc1, inc1, _ = state_to_elements(num_states[-1])

    print(f"Initial position mismatch:    {pos_err_km[0] * 1000:.3f} m")
    print(f"Initial SMA / Ecc / Inc:      {sma0:.3f} km / {ecc0:.6f} / {inc0:.4f} deg")
    print(f"Final   SMA / Ecc / Inc:      {sma1:.3f} km / {ecc1:.6f} / {inc1:.4f} deg")
    print(f"Max   5-day pos diff vs SGP4: {np.max(pos_err_km):.3f} km")
    print(f"Final 5-day pos diff vs SGP4: {pos_err_km[-1]:.3f} km")
    print(
        f"Final RIC diff (R, I, C):     "
        f"[{ric_final[0]:+.3f}, {ric_final[1]:+.3f}, {ric_final[2]:+.3f}] km"
    )
    print(f"Final 5-day vel diff vs SGP4: {vel_err_ms[-1]:.3f} m/s")


if __name__ == "__main__":
    test_geo_vs_sgp4()
