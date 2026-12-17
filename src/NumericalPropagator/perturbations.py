import logging
import numpy as np
from numba import njit

import astropy.time
import astropy.units as u

from NumericalPropagator.poliastro.perturbations import (
    _eval_cubic_spline_3d,
    third_body_fast,
    J2_perturbation,
    J3_perturbation,
    radiation_pressure_fast,
    atmospheric_drag_exponential,
)
from NumericalPropagator.poliastro.base import func_twobody
from NumericalPropagator.poliastro.events import line_of_sight as line_of_sight_fast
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

# Dummy fallback arrays so Numba always sees valid float64 arrays even when a cache is uninitialized
_DUMMY_KNOTS = np.array([0.0, 1.0], dtype=np.float64)
_DUMMY_COEFFS_3D = np.zeros((4, 1, 3), dtype=np.float64)
_DUMMY_COEFFS_3X3 = np.zeros((4, 1, 3, 3), dtype=np.float64)


# -----------------------------------------------------------------------------------------------------
@njit
def _eval_cubic_spline_3x3(t0: float, x_knots: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """
    Evaluate a 1D-parameterized 3x3 rotation-matrix SciPy CubicSpline inside @njit.
    """
    n_intervals = x_knots.shape[0] - 1
    if t0 < x_knots[0] or t0 > x_knots[n_intervals]:
        raise ValueError("Rotation spline evaluation time t0 is outside cached knot range.")

    idx = np.searchsorted(x_knots, t0, side="right") - 1
    if idx < 0:
        idx = 0
    elif idx >= n_intervals:
        idx = n_intervals - 1

    dt = t0 - x_knots[idx]
    out = np.empty((3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            c0 = coeffs[0, idx, i, j]
            c1 = coeffs[1, idx, i, j]
            c2 = coeffs[2, idx, i, j]
            c3 = coeffs[3, idx, i, j]
            out[i, j] = ((c0 * dt + c1) * dt + c2) * dt + c3
    return out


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

    r_ef = R_gcrs2itrs @ r_gcrs
    x_ef, y_ef, z_ef = r_ef[0], r_ef[1], r_ef[2]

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

    a_ef = np.array([ax_ef, ay_ef, az_ef])
    return R_gcrs2itrs.T @ a_ef


@njit
def J2_perturbation_itrs_fast(
    t0: float,
    state: np.ndarray,
    k: float,
    R: float,
    x_knots: np.ndarray,
    coeffs: np.ndarray,
    j2: float = J2,
) -> np.ndarray:
    """Zero-Python-overhead @njit J2 acceleration in GCRS using rotation spline arrays."""
    R_gcrs2itrs = _eval_cubic_spline_3x3(t0, x_knots, coeffs)
    return J2_perturbation_itrs(t0, state, k, R, R_gcrs2itrs, j2)


@njit
def J3_perturbation_itrs_fast(
    t0: float,
    state: np.ndarray,
    k: float,
    R: float,
    x_knots: np.ndarray,
    coeffs: np.ndarray,
    j3: float = J3,
) -> np.ndarray:
    """Zero-Python-overhead @njit J3 acceleration in GCRS using rotation spline arrays."""
    R_gcrs2itrs = _eval_cubic_spline_3x3(t0, x_knots, coeffs)
    return J3_perturbation_itrs(t0, state, k, R, R_gcrs2itrs, j3)


@njit
def J22_perturbation_fast(
    t0: float,
    state: np.ndarray,
    k: float,
    R: float,
    x_knots: np.ndarray,
    coeffs: np.ndarray,
    c22: float = C22,
    s22: float = S22,
) -> np.ndarray:
    """Zero-Python-overhead @njit J22 acceleration in GCRS using rotation spline arrays."""
    R_gcrs2itrs = _eval_cubic_spline_3x3(t0, x_knots, coeffs)
    return J22_perturbation(state, k, R, R_gcrs2itrs, c22, s22)


# -----------------------------------------------------------------------------------------------------
@njit
def _fused_rhs_kernel(
    t0: float,
    state: np.ndarray,
    k: float,
    R_body: float,
    use_j2: bool,
    use_j3: bool,
    use_j22: bool,
    use_moon: bool,
    use_sun: bool,
    use_srp: bool,
    use_drag: bool,
    j2: float,
    j3: float,
    c22: float,
    s22: float,
    k_moon: float,
    k_sun: float,
    c_r: float,
    a_over_m: float,
    w_div_c: float,
    c_d: float,
    h0: float,
    rho0: float,
    omega_earth: float,
    rot_knots: np.ndarray,
    rot_coeffs: np.ndarray,
    moon_knots: np.ndarray,
    moon_coeffs: np.ndarray,
    sun_knots: np.ndarray,
    sun_coeffs: np.ndarray,
) -> np.ndarray:
    """
    Single fused @njit right-hand-side derivative kernel for DOP853.

    Evaluates:
      - Two-body central gravity
      - R_gcrs2itrs(t0) ONCE (shared across J2, J3, and J22)
      - r_sun(t0) ONCE (shared across Sun third-body gravity and SRP)
      - r_moon(t0) ONCE (for Moon third-body gravity)
      - Co-rotating exponential atmospheric drag
    Zero Python function call boundaries and minimal heap allocations per step.
    """
    x = state[0]
    y = state[1]
    z = state[2]
    vx = state[3]
    vy = state[4]
    vz = state[5]

    r2 = x * x + y * y + z * z
    r = np.sqrt(r2)
    r3 = r2 * r
    inv_r3 = 1.0 / r3

    ax = -k * x * inv_r3
    ay = -k * y * inv_r3
    az = -k * z * inv_r3

    # 1. Earth harmonics in ITRS (evaluate R_gcrs2itrs ONCE for J2, J3, J22)
    if use_j2 or use_j3 or use_j22:
        R_mat = _eval_cubic_spline_3x3(t0, rot_knots, rot_coeffs)
        x_ef = R_mat[0, 0] * x + R_mat[0, 1] * y + R_mat[0, 2] * z
        y_ef = R_mat[1, 0] * x + R_mat[1, 1] * y + R_mat[1, 2] * z
        z_ef = R_mat[2, 0] * x + R_mat[2, 1] * y + R_mat[2, 2] * z

        ax_ef = 0.0
        ay_ef = 0.0
        az_ef = 0.0

        r5 = r2 * r3
        inv_r5 = 1.0 / r5

        if use_j2:
            f_j2 = 1.5 * j2 * k * (R_body * R_body) * inv_r5
            z_r_sq = (z_ef * z_ef) / r2
            c_xy = 5.0 * z_r_sq - 1.0
            ax_ef += f_j2 * x_ef * c_xy
            ay_ef += f_j2 * y_ef * c_xy
            az_ef += f_j2 * z_ef * (5.0 * z_r_sq - 3.0)

        if use_j3:
            f_j3 = 0.5 * k * j3 * (R_body * R_body * R_body) * inv_r5
            inv_r = 1.0 / r
            cos_phi = z_ef * inv_r
            cos_phi2 = cos_phi * cos_phi
            c3_xy = 5.0 * inv_r * (7.0 * cos_phi2 * cos_phi - 3.0 * cos_phi)
            ax_ef += f_j3 * x_ef * c3_xy
            ay_ef += f_j3 * y_ef * c3_xy
            az_ef += f_j3 * (35.0 * cos_phi2 * cos_phi2 - 30.0 * cos_phi2 + 3.0)

        if use_j22:
            r7 = r5 * r2
            inv_r7 = 1.0 / r7
            mu_r2_3 = 3.0 * k * (R_body * R_body)
            tess_term = c22 * (x_ef * x_ef - y_ef * y_ef) + 2.0 * s22 * x_ef * y_ef
            ax_ef += mu_r2_3 * (
                (2.0 * c22 * x_ef + 2.0 * s22 * y_ef) * inv_r5 - 5.0 * x_ef * tess_term * inv_r7
            )
            ay_ef += mu_r2_3 * (
                (-2.0 * c22 * y_ef + 2.0 * s22 * x_ef) * inv_r5 - 5.0 * y_ef * tess_term * inv_r7
            )
            az_ef += mu_r2_3 * (-5.0 * z_ef * tess_term * inv_r7)

        # Rotate combined ITRS harmonic acceleration back to GCRS via R^T
        ax += R_mat[0, 0] * ax_ef + R_mat[1, 0] * ay_ef + R_mat[2, 0] * az_ef
        ay += R_mat[0, 1] * ax_ef + R_mat[1, 1] * ay_ef + R_mat[2, 1] * az_ef
        az += R_mat[0, 2] * ax_ef + R_mat[1, 2] * ay_ef + R_mat[2, 2] * az_ef

    # 2. Moon third-body gravity
    if use_moon:
        m_pos = _eval_cubic_spline_3d(t0, moon_knots, moon_coeffs)
        mx, my, mz = m_pos[0], m_pos[1], m_pos[2]
        dx = mx - x
        dy = my - y
        dz = mz - z
        d2 = dx * dx + dy * dy + dz * dz
        d3 = d2 * np.sqrt(d2)
        m2 = mx * mx + my * my + mz * mz
        m3 = m2 * np.sqrt(m2)
        ax += k_moon * (dx / d3 - mx / m3)
        ay += k_moon * (dy / d3 - my / m3)
        az += k_moon * (dz / d3 - mz / m3)

    # 3. Sun third-body gravity + SRP (evaluate r_sun ONCE)
    if use_sun or use_srp:
        s_pos = _eval_cubic_spline_3d(t0, sun_knots, sun_coeffs)
        sx, sy, sz = s_pos[0], s_pos[1], s_pos[2]
        s2 = sx * sx + sy * sy + sz * sz
        s_norm = np.sqrt(s2)
        s3 = s2 * s_norm

        if use_sun:
            dx = sx - x
            dy = sy - y
            dz = sz - z
            d2 = dx * dx + dy * dy + dz * dz
            d3 = d2 * np.sqrt(d2)
            ax += k_sun * (dx / d3 - sx / s3)
            ay += k_sun * (dy / d3 - sy / s3)
            az += k_sun * (dz / d3 - sz / s3)

        if use_srp:
            r_sat = state[:3]
            if line_of_sight_fast(r_sat, s_pos, R_body) > 0.0:
                p_s = w_div_c / s2
                srp_factor = -p_s * (c_r * a_over_m) / s_norm
                ax += srp_factor * sx
                ay += srp_factor * sy
                az += srp_factor * sz

    # 4. Co-rotating exponential atmospheric drag
    if use_drag:
        v_rel_x = vx + omega_earth * y
        v_rel_y = vy - omega_earth * x
        v_rel_z = vz
        v_rel = np.sqrt(v_rel_x * v_rel_x + v_rel_y * v_rel_y + v_rel_z * v_rel_z)
        rho = rho0 * np.exp(-(r - R_body) / h0)
        drag_factor = -0.5 * rho * (c_d * a_over_m) * v_rel
        ax += drag_factor * v_rel_x
        ay += drag_factor * v_rel_y
        az += drag_factor * v_rel_z

    out = np.empty(6, dtype=np.float64)
    out[0] = vx
    out[1] = vy
    out[2] = vz
    out[3] = ax
    out[4] = ay
    out[5] = az
    return out


# -----------------------------------------------------------------------------------------------------
class perturbations:
    _BUILTIN_KEYS = frozenset({"j2", "j3", "j22", "moon", "sun", "srp", "drag"})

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
        self.forces["j2"] = None

    def addJ22(self):
        self.setRotCache()
        self.forces["j22"] = None

    def addJ3(self):
        self.setRotCache()
        self.forces["j3"] = None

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
        self.forces["moon"] = None

    def addSun(self):
        self.setSunCache()
        self.forces["sun"] = None

    def addSRP(self):
        self.setSunCache()
        self.forces["srp"] = None

    def addAtmosphereExponential(self, C_D: float = None, AoverM: float = None):
        if C_D is not None:
            self.C_D = C_D
        if AoverM is not None:
            self.AoverM = AoverM
        self.forces["drag"] = None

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
        f = self.forces

        # Fast-path: execute all built-in forces in a single @njit kernel call
        use_j2 = "j2" in f and f["j2"] is None
        use_j3 = "j3" in f and f["j3"] is None
        use_j22 = "j22" in f and f["j22"] is None
        use_moon = "moon" in f and f["moon"] is None
        use_sun = "sun" in f and f["sun"] is None
        use_srp = "srp" in f and f["srp"] is None
        use_drag = "drag" in f and f["drag"] is None

        rot_knots = self.rot_cache.x_knots if self.rot_cache is not None else _DUMMY_KNOTS
        rot_coeffs = self.rot_cache.coeffs if self.rot_cache is not None else _DUMMY_COEFFS_3X3
        moon_knots = self.moon_cache.x_knots if self.moon_cache is not None else _DUMMY_KNOTS
        moon_coeffs = self.moon_cache.coeffs if self.moon_cache is not None else _DUMMY_COEFFS_3D
        sun_knots = self.sun_cache.x_knots if self.sun_cache is not None else _DUMMY_KNOTS
        sun_coeffs = self.sun_cache.coeffs if self.sun_cache is not None else _DUMMY_COEFFS_3D

        rv = _fused_rhs_kernel(
            t0,
            state,
            self.K,
            EarthR,
            use_j2,
            use_j3,
            use_j22,
            use_moon,
            use_sun,
            use_srp,
            use_drag,
            J2,
            J3,
            C22,
            S22,
            MoonK,
            SunK,
            self.C_R,
            self.AoverM,
            WdivcC,
            self.C_D,
            H0C,
            rho0C,
            OMEGA_EARTH,
            rot_knots,
            rot_coeffs,
            moon_knots,
            moon_coeffs,
            sun_knots,
            sun_coeffs,
        )

        # Support any custom user-injected callables in self.forces (e.g., legacy benchmarks)
        for name, force_fn in f.items():
            if force_fn is not None:
                try:
                    rv[3:] += force_fn(t0, state, self.K)
                except Exception as e:
                    logging.error("Error evaluating custom force '%s' at t0=%s: %s", name, t0, e)
                    raise

        return rv
