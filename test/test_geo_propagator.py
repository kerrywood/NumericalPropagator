import numpy as np
import astropy.time
import astropy.units as u
import astropy.coordinates as coord
from sgp4.api import Satrec

from NumericalPropagator.propagator import propagator
from NumericalPropagator.perturbations import EarthK


def state_to_elements(rv: np.ndarray, mu: float = EarthK):
    r, v = rv[:3], rv[3:]
    r_norm, v_norm = np.linalg.norm(r), np.linalg.norm(v)
    h = np.cross(r, v)
    h_norm = np.linalg.norm(h)
    inc = np.arccos(np.clip(h[2] / h_norm, -1.0, 1.0))
    e_vec = ((v_norm**2 - mu / r_norm) * r - np.dot(r, v) * v) / mu
    ecc = np.linalg.norm(e_vec)
    sma = 1.0 / (2.0 / r_norm - v_norm**2 / mu)
    return sma, ecc, np.degrees(inc)


def eci_to_ric_error(r_ref: np.ndarray, v_ref: np.ndarray, r_test: np.ndarray) -> np.ndarray:
    u_r = r_ref / np.linalg.norm(r_ref)
    h = np.cross(r_ref, v_ref)
    u_c = h / np.linalg.norm(h)
    u_i = np.cross(u_c, u_r)
    dr = r_test - r_ref
    return np.array([np.dot(dr, u_r), np.dot(dr, u_i), np.dot(dr, u_c)])


def tle_to_gcrs_trajectory(line1: str, line2: str, dates: astropy.time.Time) -> np.ndarray:
    sat = Satrec.twoline2rv(line1, line2)
    states = np.zeros((len(dates), 6), dtype=np.float64)
    for i, dt in enumerate(dates):
        err, r_teme, v_teme = sat.sgp4(dt.ut1.jd1, dt.ut1.jd2)
        if err != 0:
            raise RuntimeError(f"SGP4 error code {err} at {dt.iso}")
        teme = coord.TEME(
            x=r_teme[0] * u.km,
            y=r_teme[1] * u.km,
            z=r_teme[2] * u.km,
            v_x=v_teme[0] * (u.km / u.s),
            v_y=v_teme[1] * (u.km / u.s),
            v_z=v_teme[2] * (u.km / u.s),
            obstime=dt,
        )
        gcrs = teme.transform_to(coord.GCRS(obstime=dt))
        states[i, :3] = gcrs.cartesian.xyz.to_value(u.km)
        states[i, 3:] = gcrs.velocity.d_xyz.to_value(u.km / u.s)
    return states


def run_geo_benchmark():
    print("--- GEO Benchmark: 5-Day GOES-16 (J2 + J22 + J3 + Moon + Sun + SRP) vs. SGP4 ---")
    line1 = "1 41866U 16071A   25001.50000000 -.00000180  00000-0  00000-0 0  9998"
    line2 = "2 41866   0.0450 265.1200 0000950 145.3000 210.4500  1.00270120 29654"

    sat = Satrec.twoline2rv(line1, line2)
    epoch = astropy.time.Time(sat.jdsatepoch + sat.jdsatepochF, format="jd", scale="utc")
    dates = epoch + np.linspace(0.0, 5.0, 241) * u.day

    sgp4_states = tle_to_gcrs_trajectory(line1, line2, dates)
    sv0 = sgp4_states[0]

    prop = propagator(epoch, dates[-1])
    prop.C_R = 1.3
    prop.AoverM = 2.0e-8  # 0.02 m^2/kg in km^2/kg
    prop.addJ2()
    prop.addJ22(epoch=epoch)
    prop.addJ3()
    prop.addMoon()
    prop.addSun()
    prop.addSRP()

    num_states = prop.propagate_sv(epoch, sv0, dates)

    pos_diff = np.linalg.norm(num_states[:, :3] - sgp4_states[:, :3], axis=1)
    vel_diff = np.linalg.norm(num_states[:, 3:] - sgp4_states[:, 3:], axis=1)
    ric_final = eci_to_ric_error(sgp4_states[-1, :3], sgp4_states[-1, 3:], num_states[-1, :3])

    sma0, ecc0, inc0 = state_to_elements(num_states[0])
    sma1, ecc1, inc1 = state_to_elements(num_states[-1])

    print(f"Initial position mismatch:    {pos_diff[0] * 1000.0:.3f} m")
    print(f"Initial SMA / Ecc / Inc:      {sma0:.3f} km / {ecc0:.6f} / {inc0:.4f} deg")
    print(f"Final   SMA / Ecc / Inc:      {sma1:.3f} km / {ecc1:.6f} / {inc1:.4f} deg")
    print(f"Max   5-day pos diff vs SGP4: {np.max(pos_diff):.3f} km")
    print(f"Final 5-day pos diff vs SGP4: {pos_diff[-1]:.3f} km")
    print(
        f"Final RIC diff (R, I, C):     [{ric_final[0]:+.3f}, {ric_final[1]:+.3f}, {ric_final[2]:+.3f}] km"
    )
    print(f"Final 5-day vel diff vs SGP4: {vel_diff[-1] * 1000.0:.3f} m/s")


if __name__ == "__main__":
    run_geo_benchmark()
