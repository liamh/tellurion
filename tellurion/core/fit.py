"""The result of an orbit fit."""

import astropy.units as u
import numpy as np

from tellurion.core.measurements import (
    _fields,
    _present,
    _sighting_series,
    _structured,
)

# Residuals are small, so they are in smaller units than the measurements
_RESIDUAL_UNITS = {
    "azim": u.arcsec,
    "elev": u.arcsec,
    "rtasc": u.arcsec,
    "decl": u.arcsec,
    "range": u.m,
    "rangerate": u.m / u.s,
}


class Fit:
    """An orbit fitted to measurements, from `fit`.

    Attributes
    ----------
    state : `~tellurion.PositionVelocityT`
        The fitted state, at the epoch of the starting state. Pass it to
        `tellurion.propagate` to predict the orbit, or to `fit` to start
        another fit.
    covariance : `~numpy.ndarray`
        The 6×6 covariance of ``state``, in its frame. Rows and columns are in
        the order x, y, z, vx, vy, vz, in meters and meters per second, as in
        a state transition matrix. The array does not carry units. If the fit
        estimated the drag coefficient, that is a seventh row and column.
    measurements : `Measurements`
        The measurements the orbit was fitted to.
    residuals : `~astropy.units.Quantity`
        Measured minus computed values, as a structured quantity with the
        fields of ``measurements.obs``. Angles are in arcseconds, range in
        meters and range rate in m/s. It is masked where a sighting lacks a
        measurement that others have.
    iterations : int
        The number of iterations the fit took.
    forceenv : `~tellurion.ForceEnvironment`
        The forces of the fit, with the fitted drag coefficient if it estimated
        one. Pass them to `tellurion.propagate` with ``state``.
    rejected : `~numpy.ndarray`
        Which measurements the fit rejected, as a structured array of booleans
        with the fields of ``measurements.obs``, such as ``rejected["range"]``.
        They are still in ``measurements`` and ``residuals``.

    Examples
    --------
    >>> import astropy.units as u
    >>> import tellurion as tell
    >>> from tellurion import od
    >>> orbit = tell.sample_orbit("leo2")
    >>> maui = tell.Station(tell.lla(20.7 * u.deg, -156.3 * u.deg, 3 * u.km), "Maui")
    >>> tracking = od.simulate(orbit, maui, 6 * u.hour, sigma={"range": 10 * u.m})
    >>> fit = od.fit(tracking, orbit)
    >>> fit.residuals["range"].unit
    Unit("m")
    >>> fit.ephemeris(elapsed=False, reftime=None).colnames
    ['time', 'station', 'range_residual', 'range_sigma']
    """

    def __init__(
        self,
        state,
        covariance,
        measurements,
        residuals,
        iterations,
        forceenv,
        rejected,
    ):
        self.state = state
        self.covariance = covariance
        self.measurements = measurements
        self.residuals = residuals
        self.iterations = iterations
        self.forceenv = forceenv
        self.rejected = rejected

    @property
    def dragcoef(self):
        """The fitted drag coefficient, or None if the fit didn't estimate it."""
        if len(self.covariance) == 6:
            return None
        return self.forceenv.drag.coefficient

    @property
    def sigma(self):
        """The 1-sigma uncertainty of the result, as a structured Quantity.

        Its ``position`` and ``velocity`` have the uncertainty of each
        component of `state`, in m and m/s: the square roots of the
        covariance's diagonal. If the fit estimated the drag coefficient,
        ``dragcoef`` has its uncertainty. They come from the uncertainties of
        the measurements, and assume that the forces are right.
        """
        deviations = np.sqrt(np.diag(self.covariance))
        fields = [("position", float, 3), ("velocity", float, 3)]
        units = [u.m, u.m / u.s]
        if self.dragcoef is not None:
            fields.append(("dragcoef", float))
            units.append(u.one)
        values = np.empty((), dtype=fields)
        values["position"], values["velocity"] = deviations[:3], deviations[3:6]
        if self.dragcoef is not None:
            values["dragcoef"] = deviations[6]
        return u.Quantity(
            values, u.StructuredUnit(tuple(units), names=values.dtype.names)
        )

    @property
    def rms(self):
        """The weighted root-mean-square residual, a number without a unit.

        Each residual is divided by its measurement's uncertainty first. Near
        1, the orbit agrees with the measurements as well as their errors
        allow. If it is much more, the forces don't describe the satellite's
        motion well enough, or the errors are larger than was said. Rejected
        measurements don't count.
        """
        sigma = _fields(self.measurements.sigma)
        ratios = [
            _present((column / sigma[name])[~self.rejected[name]]).to_value(u.one)
            for name, column in _fields(self.residuals).items()
        ]
        return float(np.sqrt(np.mean(np.concatenate(ratios) ** 2)))

    def ephemeris(self, elapsed=True, reftime="epoch"):
        """Create an Astropy time series of the residuals.

        Parameters
        ----------
        elapsed, reftime : optional
            Which time columns to add, as in `Measurements.ephemeris`.

        Returns
        -------
        `~astropy.timeseries.TimeSeries`
            One row for each sighting, with its ``time``, the name of its
            ``station``, and each quantity's residual and the measurement's
            uncertainty, such as ``range_residual`` and ``range_sigma``.
        """
        sigma = _fields(self.measurements.sigma)
        columns = {}
        for name, column in _fields(self.residuals).items():
            columns[f"{name}_residual"] = column
            columns[f"{name}_sigma"] = sigma[name].to(column.unit)
        return _sighting_series(
            self.measurements, columns, dict.fromkeys(columns, ".4g"), elapsed, reftime
        )

    def __repr__(self):
        sigma = self.sigma
        position, velocity = (
            np.linalg.norm(sigma[name]) for name in ("position", "velocity")
        )
        return (
            f"Fit: {len(self.measurements)} sightings"
            f"{_rejected_text(self.rejected)}, weighted RMS "
            f"residual {self.rms:.3g} after {self.iterations} iterations\n"
            f"{self.state}\n"
            f"1-sigma uncertainty: position {position:.3g}, velocity {velocity:.3g}"
            + (
                ""
                if self.dragcoef is None
                else f"\ndrag coefficient {self.dragcoef:.4g}, with 1-sigma "
                f"uncertainty {sigma['dragcoef'].value:.2g}"
            )
        )


def _rejected_text(rejected):
    """For a title, such as ", 3 measurements rejected"."""
    # A direction is one measurement, though it has two angles
    count = sum(
        int(np.sum(rejected[name]))
        for name in rejected.dtype.names
        if name not in ("azim", "rtasc")
    )
    return f", {count} measurement{'' if count == 1 else 's'} rejected" if count else ""


def _state_sigma(covariance):
    """The uncertainty of a state's position and velocity, or of many states'."""
    deviations = np.sqrt(np.diagonal(covariance, axis1=-2, axis2=-1))
    values = np.empty(
        deviations.shape[:-1], dtype=[("position", float, 3), ("velocity", float, 3)]
    )
    values["position"] = deviations[..., :3]
    values["velocity"] = deviations[..., 3:6]
    return u.Quantity(
        values, u.StructuredUnit((u.m, u.m / u.s), names=values.dtype.names)
    )


def _residuals(measurements, computed):
    """Measured minus computed values, as a structured quantity."""
    result = {}
    for name, column in _fields(measurements.obs).items():
        # Subtracting a NaN keeps the mask
        difference = column - computed[name]
        if name in ("azim", "rtasc"):
            difference = (difference + 180 * u.deg) % (360 * u.deg) - 180 * u.deg
        result[name] = difference.to(_RESIDUAL_UNITS[name])
    return _structured(result)
