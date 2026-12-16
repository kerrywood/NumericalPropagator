import logging
import numpy as np
from numba import njit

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
J2          = 0.00108262668
J3          = -2.5326613168e-06
# Unnormalized EGM96/EGM2008 degree-2, order-2 tesseral coefficients
C22         = 1.57446037e-06
S22         = -9.03803807e-07
OMEGA_EARTH = 7.2921158553e-05  # rad / s

EarthK      = 398600.4418
EarthR      = 6378.1366
MoonK       = 4902.79981
SunK        = 132712442099.00002
# Total solar power divided by c in kg * km / s^2 (radiation_pressure divides by r_sun^2)
WdivcC      = 102037593062041.36
rho0C       = 1300000000.0  # kg / km^3
H0C         = 8.5           # km


# -----------------------------------------------------------------------------------------------------
@njit
def J2_perturbation_itrs(
    t0: float,
    state: np.ndarray,
    k: float,
    R: float,
    R_gcrs2itrs: np.ndarray,
    j2: float = J2,
) -> np.ndarray:
    """Calculates Earth J2 zonal acceleration in GCRS (km/s^2) via ITRS frame rotation."""
    state_ef = np.empty(6, dtype=np.float64)
    state_ef[:3] = R_gcrs2itrs @ state[:3]
    state_ef[3:] = 0.0
    a_ef = J2_perturbation(t0, state_ef, k, j2, R)
    return R_gcrs2itrs.T @ a_ef


@njit
def J3_perturbation_itrs(
    t0: float,
    state: np.ndarray,
    k: float,
    R: float,
    R_gcrs2itrs: np.ndarray,
    j3: float = J3,
) -> np.ndarray:
    """Calculates Earth J3 zonal acceleration in GCRS (km/s^2) via ITRS frame rotation."""
    state_ef = np.empty(6, dtype=np.float64)
    state_ef[:3] = R_gcrs2itrs @ state[:3]
    state_ef[3:] = 0.0
    a_ef = J3_perturbation(t0, state_ef, k, j3, R)
    return R_gcrs2itrs.T @ a_ef


@njit
def J22_perturbation(
    state: np.ndarray,
    k: float,
    R: float,
    R_gcrs2itrs: np.ndarray,
    c22: float = C22,
    s22: float = S22,
) -> np.ndarray:
    """Calculates Earth degree-2, order-2 tesseral (C22, S22) acceleration in GCRS (km/s^2)."""
    r_gcrs = state[:3]
    r2 = r_gcrs[0] * r_gcrs[0] + r_gcrs[1] * r_gcrs[1] + r_gcrs[2] * r_gcrs[2]
    r = np.sqrt(r2)
    r5 = r2 * r2 * r
    r7 = r5 * r2

    # Rotate inertial GCRS position into Earth-fixed ITRS frame
    r_ef = R_gcrs2itrs @ r_gcrs
    x_ef, y_ef, z_ef = r_ef[0], r_ef[1], r_ef[2]

    mu_r2 = 3.0 * k * (R * R)
    x2_y2 = x_ef * x_ef - y_ef * y_ef
    xy2 = 2.0 * x_ef * y_ef
    tess_term = c22 * x2_y2 + s22 * xy2

    # Gradient of U_22 = (3 * mu * R^2 / r^5) * (C22*(x^2 - y^2) + 2*S22*x*y) in ITRS
    ax_ef = mu_r2 * (
        (2.0 * c22 * x_ef + 2.0 * s22 * y_ef) / r5 - 5.0 * x_ef * tess_term / r7
    )
    ay_ef = mu_r2 * (
        (-2.0 * c22 * y_ef + 2.0 * s22 * x_ef) / r5 - 5.0 * y_ef * tess_term / r7
    )
    az_ef = mu_r2 * (-5.0 * z_ef * tess_term / r7)

    a_ef = np.array([ax_ef, ay_ef, az_ef])

    # Rotate acceleration back to inertial GCRS frame via R^T
    return R_gcrs2itrs.T @ a_ef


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
        self._epoch = D1
        self._gmst0 = self._compute_gmst(D1)
        self.moon_cache = None
        self.sun_cache = None
        self.rot_cache = None
        self.C_R = C_R        # Used when SRP is active
        self.AoverM = AoverM  # Area-to-mass ratio in km^2 / kg
        self.C_D = C_D        # Used for atmospheric drag
        self.K = K
        self._buffer = BUFFER
        self.set_dates(D1, D2, epoch=D1)

    @staticmethod
    def _compute_gmst(epoch: astropy.time.Time) -> float:
        if not isinstance(epoch, astropy.time.Time):
            epoch = astropy.time.Time(epoch)
        return float(epoch.sidereal_time("mean", "greenwich").to_value(u.rad))

    def set_epoch(self, epoch: astropy.time.Time):
        if not isinstance(epoch, astropy.time.Time):
            epoch = astropy.time.Time(epoch)
        self._epoch = epoch
        self._gmst0 = self._compute_gmst(epoch)

    def set_dates(
        self,
        D1: astropy.time.Time,
        D2: astropy.time.Time,
        epoch: astropy.time.Time = None,
    ):
        self._atime1 = D1
        self._atime2 = D2
        if epoch is not None:
            self.set_epoch(epoch)
        elif self._epoch is None:
            self.set_epoch(D1)
        self.setSunCache(force_refresh=True)
        self.setMoonCache(force_refresh=True)
        self.setRotCache(force_refresh=True)

    @property
    def max_offset(self) -> float:
        return (self._atime2 - self._atime1).to_value(u.s)

    def getActiveForces(self):
        return sorted(self.forces.keys())

    def clearForces(self):
        self.forces.clear()

    def clearJ2(self):
        self.forces.pop("j2", None)

    def clearJ22(self):
        self.forces.pop("j22", None)

    def clearJ3(self):
        self.forces.pop("j3", None)

    def addJ2(self):
        self.setRotCache()
        self.forces["j2"] = lambda t0, state, k: J2_perturbation_itrs(
            t0, state, k, EarthR, self.rot_cache(t0), J2
        )

    def addJ22(self):
        self.setRotCache()
        self.forces["j22"] = lambda t0, state, k: J22_perturbation(
            state, k, EarthR, self.rot_cache(t0)
        )

    def addJ3(self):
        self.setRotCache()
        self.forces["j3"] = lambda t0, state, k: J3_perturbation_itrs(
            t0, state, k, EarthR, self.rot_cache(t0), J3
        )

    def setSunCache(self, force_refresh: bool = False):
        if self.sun_cache is None or force_refresh:
            self.sun_cache = body_position.get_sun(
                self._atime1 - self._buffer * u.day,
                self._atime2 + self._buffer * u.day,
                epoch=self._epoch,
            )

    def setMoonCache(self, force_refresh: bool = False):
        if self.moon_cache is None or force_refresh:
            self.moon_cache = body_position.get_moon(
                self._atime1 - self._buffer * u.day,
                self._atime2 + self._buffer * u.day,
                epoch=self._epoch,
            )

    def setRotCache(self, force_refresh: bool = False):
        if self.rot_cache is None or force_refresh:
            self.rot_cache = body_position.get_gcrs_to_itrs(
                self._atime1 - self._buffer * u.day,
                self._atime2 + self._buffer * u.day,
                epoch=self._epoch,
            )

    def addMoon(self):
        self.setMoonCache()
        self.forces["moon"] = lambda t0, state, k: third_body(
            t0, state, k, MoonK, self.moon_cache
        )

    def addSun(self):
        self.setSunCache()
        self.forces["sun"] = lambda t0, state, k: third_body(
            t0, state, k, SunK, self.sun_cache
        )

    def addSRP(self):
        self.setSunCache()
        self.forces["srp"] = lambda t0, state, k: radiation_pressure(
            t0, state, k, EarthR, self.C_R, self.AoverM, WdivcC, self.sun_cache
        )

    def addAtmosphereExponential(self, C_D: float = None, AoverM: float = None):
        if C_D is not None:
            self.C_D = C_D
        if AoverM is not None:
            self.AoverM = AoverM
        self.forces["drag"] = lambda t0, state, k: atmospheric_drag_exponential(
            t0, state, k, EarthR, self.C_D, self.AoverM, H0C, rho0C, OMEGA_EARTH
        )

    def addAll(self):
        self.addMoon()
        self.addSun()
        self.addJ2()
        self.addJ22()
        self.addJ3()
        self.addSRP()
        self.addAtmosphereExponential()

    def __call__(self, t0: float, state: np.ndarray) -> np.ndarray:
        state = np.ascontiguousarray(state, dtype=np.float64)
        rv = self.twobody(t0, state, self.K)
        for name, force_fn in self.forces.items():
            try:
                rv[3:] += force_fn(t0, state, self.K)
            except Exception as e:
                logging.error("Error evaluating force '%s' at t0=%s: %s", name, t0, e)
                raise
        return rv
