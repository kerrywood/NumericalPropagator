import logging
import numpy as np
import scipy.interpolate
import astropy.time
import astropy.coordinates
import astropy.units as u


# -----------------------------------------------------------------------------------------------------
class body_position:
    """
    Smooth cubic-spline ephemeris interpolator for third-body perturbations.

    Evaluates body positions in GCRS (km) relative to an explicit t = 0 reference
    epoch so that DOP853 sees a C2-continuous forcing function without step-rounding
    discontinuities.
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


# -----------------------------------------------------------------------------------------------------
if __name__ == "__main__":
    ST = astropy.time.Time.now()
    ET = ST + 1 * u.day
    moon = get_moon(ST, ET)
    print("Moon position at t=3600s (km):", moon(3600.0))
