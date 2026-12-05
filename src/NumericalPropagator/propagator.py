import logging
import numpy as np
import astropy.time
import astropy.units as u
import pandas as pd
from scipy.integrate import DOP853, solve_ivp

import NumericalPropagator.perturbations


# -----------------------------------------------------------------------------------------------------
class propagator(NumericalPropagator.perturbations.perturbations):
    def __init__(
        self,
        date1: astropy.time.Time = None,
        date2: astropy.time.Time = None,
    ):
        if date1 is None:
            date1 = astropy.time.Time("2000-01-01")
        elif not isinstance(date1, astropy.time.Time):
            date1 = astropy.time.Time(date1)

        if date2 is None:
            date2 = astropy.time.Time("2000-01-02")
        elif not isinstance(date2, astropy.time.Time):
            date2 = astropy.time.Time(date2)

        super().__init__(date1, date2)

    def propagate_sv(
        self,
        epoch: astropy.time.Time,
        sv: np.ndarray,
        dates: astropy.time.Time,
    ):
        if not isinstance(epoch, astropy.time.Time):
            epoch = astropy.time.Time(epoch)
        if not isinstance(dates, astropy.time.Time):
            dates = astropy.time.Time(dates)

        sv = np.asarray(sv, dtype=np.float64)
        offset_s = (dates - epoch).to_value(u.s)

        # Ensure perturbation ephemerides cover the full window [min_date, max_date]
        # AND stay anchored to epoch as t = 0
        min_date = min(epoch, dates.min())
        max_date = max(epoch, dates.max())

        needs_reset = (
            min_date < self._atime1
            or max_date > self._atime2
            or getattr(self, "_epoch", None) != epoch
        )
        if needs_reset:
            logging.info("Resetting perturbation range and anchoring t=0 to epoch %s", epoch.isot)
            self._epoch = epoch
            self.set_dates(min_date, max_date)
            # Re-anchor Sun/Moon interpolators explicitly to epoch (t = 0)
            if hasattr(self, "sun_cache") and self.sun_cache is not None:
                self.sun_cache = NumericalPropagator.perturbations.body_position.get_sun(
                    self._atime1, self._atime2 + self._buffer * u.day, epoch=epoch
                )
            if hasattr(self, "moon_cache") and self.moon_cache is not None:
                self.moon_cache = NumericalPropagator.perturbations.body_position.get_moon(
                    self._atime1, self._atime2 + self._buffer * u.day, epoch=epoch
                )

        # Integrate from t = 0.0 (epoch) across the full span of requested offsets
        t_start = min(0.0, float(np.min(offset_s)))
        t_end = max(0.0, float(np.max(offset_s)))

        result = solve_ivp(
            self,
            (t_start, t_end),
            sv,
            args=(),
            rtol=1e-10,
            atol=1e-12,
            method=DOP853,
            dense_output=True,
            events=None,
        )
        if not result.success:
            logging.error("Propagation failed: %s", result.message)
            return None

        return np.vstack(result.sol(offset_s)).T


# =====================================================================================================
if __name__ == "__main__":
    P = propagator()
    P.addAll()
    print("Active forces:", P.getActiveForces())

    epoch = astropy.time.Time.now()
    dates = astropy.time.Time(
        pd.date_range(epoch.to_datetime(), (epoch + 5 * u.day).to_datetime(), freq="5min")
    )
    ans = P.propagate_sv(
        epoch,
        np.array([7000.0, 0.0, 0.0, 0.0, 7.0, 0.0]),
        dates,
    )
    print(ans)
