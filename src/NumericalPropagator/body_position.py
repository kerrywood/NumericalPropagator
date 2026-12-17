import logging
import numpy as np
import scipy.interpolate
import astropy.time
import astropy.coordinates
from astropy.coordinates import GCRS, ITRS, CartesianRepresentation
import astropy.units as u


# -----------------------------------------------------------------------------------------------------
class body_position:
    """
    Smooth cubic-spline ephemeris interpolator for third-body perturbations.

    Evaluates body positions in GCRS (km) relative to an explicit t = 0 reference
    epoch so that DOP853 sees a C2-continuous forcing function without step-rounding
    discontinuities. Exposes contiguous `(x_knots, coeffs)` arrays for `@njit` lookup.
    """

    def __init__(
        self,
        body_fun: callable,
        D1: astropy.time.Time,
        D2: astropy.time.Time,
        spacing: float = 600.0,
        epoch: astropy.time.Time = None,
    ):
        self._D1 = D1 if isinstance(D1, astropy.time.Time) else astropy.time.Time(D1)
        self._D2 = D2 if isinstance(D2, astropy.time.Time) else astropy.time.Time(D2)
        if epoch is None:
            self._epoch = self._D1
        else:
            self._epoch = epoch if isinstance(epoch, astropy.time.Time) else astropy.time.Time(epoch)

        self.spacing = float(spacing)
        self.body_fun = body_fun

        total_span_s = (self._D2 - self._D1).to_value(u.s)
        if total_span_s <= 0:
            raise ValueError(f"D2 ({self._D2.isot}) must be strictly after D1 ({self._D1.isot}).")

        # Ensure grid covers at least 4 points (for CubicSpline) and extends past D2
        n_steps = max(4, int(np.ceil(total_span_s / self.spacing)) + 1)
        grid_offsets_from_d1 = np.arange(n_steps, dtype=np.float64) * self.spacing
        self._adates = self._D1 + grid_offsets_from_d1 * u.s

        # Offsets in seconds relative to the propagation epoch (t = 0)
        self.offset_secs = (self._adates - self._epoch).to_value(u.s)
        self.min_offset = float(self.offset_secs[0])
        self.max_offset = float(self.offset_secs[-1])
        self.N = len(self.offset_secs)

        # Shape: (3, N) in km (GCRS)
        self.eph = body_fun(self._adates).cartesian.xyz.to_value(u.km)

        # C2-continuous cubic spline avoids 1-second step discontinuities in DOP853
        self.interp = scipy.interpolate.CubicSpline(
            self.offset_secs, self.eph, axis=1, extrapolate=False
        )
        # Contiguous Numba-ready arrays: x_knots (N,), coeffs (4, N-1, 3)
        self.x_knots = np.ascontiguousarray(self.interp.x, dtype=np.float64)
        self.coeffs = np.ascontiguousarray(self.interp.c, dtype=np.float64)

        logging.info(
            "Initialized body_position: %d points, %.1fs spacing, range [%.1f, %.1f]s, func=%s",
            self.N,
            self.spacing,
            self.min_offset,
            self.max_offset,
            body_fun.__name__,
        )

    def __call__(self, sec: float) -> np.ndarray:
        if sec < self.min_offset or sec > self.max_offset:
            raise ValueError(
                f"{self.body_fun.__name__} lookup at t={sec:.3f}s is outside "
                f"cached range [{self.min_offset:.3f}s, {self.max_offset:.3f}s]."
            )
        return self.interp(sec)


# -----------------------------------------------------------------------------------------------------
class gcrs_to_itrs_rotator:
    """
    Smooth cubic-spline interpolator for the 3x3 GCRS -> ITRS rotation matrix R(t).

    Evaluates R(t) at offset t (seconds from epoch) using full IAU 2006/2000A
    precession, nutation, Earth rotation angle, and polar motion from Astropy.
    Exposes contiguous `(x_knots, coeffs)` arrays for zero-overhead `@njit` lookup.
    """

    def __init__(
        self,
        D1: astropy.time.Time,
        D2: astropy.time.Time,
        spacing: float = 600.0,
        epoch: astropy.time.Time = None,
    ):
        self._D1 = D1 if isinstance(D1, astropy.time.Time) else astropy.time.Time(D1)
        self._D2 = D2 if isinstance(D2, astropy.time.Time) else astropy.time.Time(D2)
        if epoch is None:
            self._epoch = self._D1
        else:
            self._epoch = epoch if isinstance(epoch, astropy.time.Time) else astropy.time.Time(epoch)

        self.spacing = float(spacing)

        total_span_s = (self._D2 - self._D1).to_value(u.s)
        if total_span_s <= 0:
            raise ValueError(f"D2 ({self._D2.isot}) must be strictly after D1 ({self._D1.isot}).")

        n_steps = max(4, int(np.ceil(total_span_s / self.spacing)) + 1)
        grid_offsets = np.arange(n_steps, dtype=np.float64) * self.spacing
        self._adates = self._D1 + grid_offsets * u.s

        self.offset_secs = (self._adates - self._epoch).to_value(u.s)
        self.min_offset = float(self.offset_secs[0])
        self.max_offset = float(self.offset_secs[-1])
        self.N = len(self.offset_secs)

        # Columns of R(t) are the GCRS basis vectors transformed into ITRS
        R_grid = np.empty((3, 3, n_steps), dtype=np.float64)
        for col_idx, basis in enumerate(np.eye(3)):
            rep = CartesianRepresentation(
                np.full(n_steps, basis[0]) * u.km,
                np.full(n_steps, basis[1]) * u.km,
                np.full(n_steps, basis[2]) * u.km,
            )
            gcrs_frame = GCRS(rep, obstime=self._adates)
            itrs_xyz = gcrs_frame.transform_to(ITRS(obstime=self._adates)).cartesian.xyz.to_value(u.km)
            R_grid[:, col_idx, :] = itrs_xyz

        # Re-orthogonalize via SVD at grid points to prevent numerical drift
        for i in range(n_steps):
            U, _, Vt = np.linalg.svd(R_grid[:, :, i])
            R_grid[:, :, i] = U @ Vt

        self.interp = scipy.interpolate.CubicSpline(
            self.offset_secs, R_grid, axis=2, extrapolate=False
        )
        # Contiguous Numba-ready arrays: x_knots (N,), coeffs (4, N-1, 3, 3)
        self.x_knots = np.ascontiguousarray(self.interp.x, dtype=np.float64)
        self.coeffs = np.ascontiguousarray(self.interp.c, dtype=np.float64)

        logging.info(
            "Initialized gcrs_to_itrs_rotator: %d points, %.1fs spacing, range [%.1f, %.1f]s",
            self.N,
            self.spacing,
            self.min_offset,
            self.max_offset,
        )

    def __call__(self, sec: float) -> np.ndarray:
        if sec < self.min_offset or sec > self.max_offset:
            raise ValueError(
                f"GCRS->ITRS lookup at t={sec:.3f}s is outside "
                f"cached range [{self.min_offset:.3f}s, {self.max_offset:.3f}s]."
            )
        return self.interp(sec)


# -----------------------------------------------------------------------------------------------------
def moon_callable(X: astropy.time.Time):
    return astropy.coordinates.get_body("moon", X)


def sun_callable(X: astropy.time.Time):
    return astropy.coordinates.get_body("sun", X)


def get_moon(
    D1: astropy.time.Time,
    D2: astropy.time.Time,
    spacing: float = 600.0,
    epoch: astropy.time.Time = None,
) -> body_position:
    return body_position(moon_callable, D1, D2, spacing=spacing, epoch=epoch)


def get_sun(
    D1: astropy.time.Time,
    D2: astropy.time.Time,
    spacing: float = 600.0,
    epoch: astropy.time.Time = None,
) -> body_position:
    return body_position(sun_callable, D1, D2, spacing=spacing, epoch=epoch)


def get_gcrs_to_itrs(
    D1: astropy.time.Time,
    D2: astropy.time.Time,
    spacing: float = 600.0,
    epoch: astropy.time.Time = None,
) -> gcrs_to_itrs_rotator:
    return gcrs_to_itrs_rotator(D1, D2, spacing=spacing, epoch=epoch)


# -----------------------------------------------------------------------------------------------------
if __name__ == "__main__":
    ST = astropy.time.Time.now()
    ET = ST + 1 * u.day
    moon = get_moon(ST, ET)
    rot = get_gcrs_to_itrs(ST, ET)
    print("Moon position at t=3600s (km):", moon(3600.0))
    print("GCRS->ITRS at t=3600s:\n", rot(3600.0))
