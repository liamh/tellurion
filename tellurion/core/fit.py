"""The result of an orbit fit."""

import astropy.units as u
import numpy as np

from tellurion.core.measurements import (
    _VECTORS,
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
    "twoway_range": u.m,
    "twoway_rangerate": u.m / u.s,
    "turnaround_range": u.m,
    "fourway_range": u.m,
    "bistatic_range": u.m,
    "bistatic_rangerate": u.m / u.s,
    "tdoa": u.ns,
    "fdoa": u.Hz,
    "position": u.m,
    "velocity": u.m / u.s,
}
# What a station's bias can be in, which includes the error of its clock
_BIAS_UNITS = {
    name: unit for name, unit in _RESIDUAL_UNITS.items() if name not in _VECTORS
} | {"clock": u.ms}
# How far a station is from where it was said to be
_AXES = ("east", "north", "up")


class Fit:
    """An orbit fitted to measurements, from `fit`.

    Attributes
    ----------
    state : `~tellurion.PositionVelocityT`
        The fitted state, at the epoch of the starting state. Pass it to
        `tellurion.propagate` to predict the orbit, or to `fit` to start
        another fit.
    covariance : `Covariance`
        The covariance of ``state``. Its ``to`` method gives it in other axes or
        as orbital elements, and ``propagate`` at other times. Its ``matrix`` is
        6×6, in meters and meters per second. What else the fit estimated, such as
        the drag coefficient, adds rows and columns.
    measurements : `Measurements`
        The measurements the orbit was fitted to.
    residuals : `~astropy.units.Quantity`
        Measured minus computed values, as a structured quantity with the
        fields of ``measurements.obs``. Angles are in arcseconds, distances in
        meters, speeds in m/s and time differences in nanoseconds. It is masked
        where a sighting lacks a measurement that others have.
    history : `~astropy.units.Quantity`
        What each iteration came to, the start's first: a structured quantity with
        its ``rms``, and the ``position`` and ``velocity`` of its state.
    residual_history : `~astropy.units.Quantity`
        The residuals of each iteration, the start's first, with the fields of
        ``residuals``. They are masked where the fit left out a measurement.
    propagator : str
        The propagator of the fit, such as ``"numerical"``. Use it with ``forceenv``
        to predict the orbit.
    mean_elements : `~tellurion.MeanElementSetT` or None
        The fitted TLE, if the propagator was ``"sgp4"``. Pass it to
        `tellurion.propagate` instead of ``state``.
    forceenv : `~tellurion.ForceEnvironment`
        The forces of the fit, with the fitted drag coefficient if it estimated
        one. Pass them to `tellurion.propagate` with ``state``.
    rejected : `~numpy.ndarray`
        Which measurements the fit rejected, as a structured array of booleans
        with the fields of ``measurements.obs``, such as ``rejected["range"]``.
        They are still in ``measurements`` and ``residuals``.
    parameters : dict
        What the fit estimated besides the orbit: each value by its name, which is
        ``"dragcoef"`` or ``"bstar"``, the name of a station and a bias, such as
        ``"Maui range_bias"``, or the name of a station and ``east``, ``north`` or
        ``up``, for how far the fit moved it. ``covariance`` and ``sigma`` use the
        same names.
    bias : dict
        The biases of each station, given and fitted, such as
        ``bias["Maui"]["range"]``. Pass it to another `fit` or `kalman`.
    stations : dict
        The stations by name, with the locations that the fit estimated.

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
        covariance,
        measurements,
        residuals,
        history,
        residual_history,
        forceenv,
        propagator,
        mean_elements,
        rejected,
        parameters,
        bias,
        stations,
    ):
        self.state = covariance.state
        self.covariance = covariance
        self.measurements = measurements
        self.residuals = residuals
        self.history = history
        self.residual_history = residual_history
        self.forceenv = forceenv
        self.propagator = propagator
        self.mean_elements = mean_elements
        self.rejected = rejected
        self.parameters = parameters
        self.bias = bias
        self.stations = stations

    @property
    def iterations(self):
        """The number of iterations the fit took."""
        return len(self.history) - 1

    @property
    def dragcoef(self):
        """The fitted drag coefficient, or None if the fit didn't estimate it."""
        if "dragcoef" not in self.covariance.names:
            return None
        return self.forceenv.drag.coefficient

    @property
    def _located(self):
        """The stations whose location the fit estimated, by name."""
        return {
            name: station
            for name, station in self.stations.items()
            if f"{name} {_AXES[0]}" in self.parameters
        }

    @property
    def sigma(self):
        """The 1-sigma uncertainty of the result, as a structured Quantity.

        Its ``position`` and ``velocity`` have the uncertainty of each
        component of `state`, in m and m/s: the square roots of the
        covariance's diagonal. What else the fit estimated has the names of
        ``parameters``, such as ``sigma["dragcoef"]``. They come from the
        uncertainties of the measurements, and assume that the forces are right.
        """
        return self.covariance.sigma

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
        return float(np.sqrt(np.mean(np.concatenate(ratios, axis=None) ** 2)))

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
            + "".join(
                f"\n{'drag coefficient' if name == 'dragcoef' else name} {value:.4g}, "
                f"with 1-sigma uncertainty {sigma[name]:.2g}"
                for name, value in self.parameters.items()
            )
        )


def _parameter_unit(name):
    """The unit of something a fit estimates, by its name in the covariance."""
    what = name.rpartition(" ")[2]
    if what == "dragcoef":
        return u.one
    if what == "bstar":
        return u.earthRad**-1
    return u.m if what in _AXES else _BIAS_UNITS[what.removesuffix("_bias")]


def _si(unit):
    """The SI unit without a scale: radians for arcseconds."""
    return u.CompositeUnit(1, unit.si.bases, unit.si.powers)


def _rejected_text(rejected):
    """For a title, such as ", 3 measurements rejected"."""
    # A direction is one measurement, though it has two angles, and so are a
    # position and a velocity
    count = sum(
        int(np.sum(rejected[name]))
        for name in rejected.dtype.names
        if name not in ("azim", "rtasc", "velocity")
    )
    return f", {count} measurement{'' if count == 1 else 's'} rejected" if count else ""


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
