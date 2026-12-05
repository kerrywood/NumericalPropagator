import logging
import numpy as np

import astropy.time
import astropy.units as u

from NumericalPropagator.poliastro.perturbations import (
    third_body,
    J2_perturbation,
    J3_perturbation,
    radiation_pressure,
    atmospheric_drag_exponential,
)
from NumericalPropagator.poliastro.base import func_twobody
from NumericalPropagator import body_position

# -----------------------------------------------------------------------------------------------------
# Constants: canonical units are km, kg, and s
J2     = 0.00108262668
J3     = -2.5326613168e-06
EarthK = 398600.4418
EarthR = 6378.1366
MoonK  = 4902.79981
SunK   = 132712442099.00002
# Solar radiation pressure W/c at 1 AU in kg / (km * s^2) (~4.56e-6 N/m^2 = 4.56e-3 kg/(km*s^2))
#WdivcC = 0.004561336
WdivcC = 102037593062041.36
rho0C  = 1300000000.0  # kg / km^3
H0C    = 8.5           # km


# -----------------------------------------------------------------------------------------------------
class perturbations:
    def __init__(
        self,
        D1: astropy.time.Time,
        D2: astropy.time.Time,
        C_R: float = 1.0,
        AoverM: float = 1e-6,
        C_D: float = 1.0,
        K: float = EarthK,
        BUFFER: float = 5.0,
    ):
        self.forces = {}
        self.twobody = func_twobody
        self._atime1 = D1
        self._atime2 = D2
        self.moon_cache = None
        self.sun_cache = None
        self.C_R = C_R        # Used when SRP is active
        self.AoverM = AoverM  # Area-to-mass ratio in km^2 / kg
        self.C_D = C_D        # Used for atmospheric drag
        self.K = K
        self._buffer = BUFFER
        self.set_dates(D1, D2)

    def set_dates(self, D1: astropy.time.Time, D2: astropy.time.Time):
        self._atime1 = D1
        self._atime2 = D2
        self.setSunCache(force_refresh=True)
        self.setMoonCache(force_refresh=True)

    @property
    def max_offset(self) -> float:
        return (self._atime2 - self._atime1).to_value(u.s)

    def getActiveForces(self):
        return sorted(self.forces.keys())

    def clearForces(self):
        self.forces.clear()

    def clearJ2(self):
        self.forces.pop("j2", None)

    def clearJ3(self):
        self.forces.pop("j3", None)

    def addJ2(self):
        self.forces["j2"] = lambda t0, state, k: J2_perturbation(t0, state, k, J2, EarthR)

    def addJ3(self):
        self.forces["j3"] = lambda t0, state, k: J3_perturbation(t0, state, k, J3, EarthR)

    def setSunCache(self, force_refresh: bool = False):
        if self.sun_cache is None or force_refresh:
            self.sun_cache = body_position.get_sun(
                self._atime1, self._atime2 + self._buffer * u.day
            )

    def setMoonCache(self, force_refresh: bool = False):
        if self.moon_cache is None or force_refresh:
            self.moon_cache = body_position.get_moon(
                self._atime1, self._atime2 + self._buffer * u.day
            )

    def addMoon(self):
        self.setMoonCache()
        # Look up self.moon_cache dynamically so set_dates() updates are respected
        self.forces["moon"] = lambda t0, state, k: third_body(
            t0, state, k, MoonK, self.moon_cache
        )

    def addSun(self):
        self.setSunCache()
        # Look up self.sun_cache dynamically so set_dates() updates are respected
        self.forces["sun"] = lambda t0, state, k: third_body(
            t0, state, k, SunK, self.sun_cache
        )

    def addSRP(self):
        self.setSunCache()
        # radiation_pressure(t0, state, k, R, C_R, A_over_m, Wdivc_s, star)
        self.forces["srp"] = lambda t0, state, k: radiation_pressure(
            t0, state, k, EarthR, self.C_R, self.AoverM, WdivcC, self.sun_cache
        )

    def addAtmosphereExponential(self, C_D: float = None, AoverM: float = None):
        if C_D is not None:
            self.C_D = C_D
        if AoverM is not None:
            self.AoverM = AoverM
        self.forces["drag"] = lambda t0, state, k: atmospheric_drag_exponential(
            t0, state, k, EarthR, self.C_D, self.AoverM, H0C, rho0C
        )

    def addAll(self):
        self.addMoon()
        self.addSun()
        self.addJ2()
        self.addJ3()
        self.addSRP()
        self.addAtmosphereExponential()

    def __call__(self, t0: float, state: np.ndarray) -> np.ndarray:
        state = np.ascontiguousarray(state)
        rv = self.twobody(t0, state, self.K)
        for name, force_fn in self.forces.items():
            try:
                rv[3:] += force_fn(t0, state, self.K)
            except Exception as e:
                logging.error("Error evaluating force '%s' at t0=%s: %s", name, t0, e)
                raise
        return rv


# -------------------------------------------------------------------------------------------------
if __name__ == "__main__":
    ST = astropy.time.Time.now()
    ET = ST + 1 * u.day
    P = perturbations(ST, ET)
    FAKE_STATE = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0], dtype=np.float64)
    P.addAll()
    for X in np.arange(0, P.max_offset, 60):
        print(X, P(X, FAKE_STATE))
