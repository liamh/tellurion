"""The result of sequential orbit determination."""

import astropy.units as u
import numpy as np

from tellurion.core.fit import _rejected_text
from tellurion.core.measurements import _fields, _present, _sighting_series


class Filtered:
    """Orbits from a Kalman filter, one at each sighting, from `kalman`.

    Attributes
    ----------
    states : `~tellurion.PositionVelocityT`
        The estimated state at the time of each sighting. A filtered state
        uses the measurements up to then, and a smoothed one uses all of them.
    covariances : `Covariance`
        The covariance of each state. Its ``matrix`` has shape (n, 6, 6).
    measurements : `Measurements`
        The measurements the filter used.
    innovations : `~astropy.units.Quantity`
        Measured minus predicted values, where the prediction uses only earlier
        measurements. It is a structured quantity with the fields of
        ``measurements.obs``, in arcseconds, meters, m/s, nanoseconds and
        hertz. It is masked where a sighting lacks a measurement that others have.
    innovation_sigma : `~astropy.units.Quantity`
        The 1-sigma uncertainty the filter expects of each innovation, from
        that of the predicted state and of the measurement.
    residuals : `~astropy.units.Quantity`
        Measured minus computed values for the estimated ``states``.
    rejected : `~numpy.ndarray`
        Which measurements the filter rejected, as a structured array of
        booleans with the fields of ``measurements.obs``.
    forceenv : `~tellurion.ForceEnvironment`
        The forces. Pass them to `tellurion.propagate` with ``state``.
    smoothed : bool
        Whether the states are smoothed.
    bias : dict
        The biases that the filter allowed for, as in `Fit`.

    Examples
    --------
    >>> import astropy.units as u
    >>> import tellurion as tell
    >>> from tellurion import od
    >>> orbit = tell.sample_orbit("leo2")
    >>> maui = tell.Station(tell.lla(20.7 * u.deg, -156.3 * u.deg, 3 * u.km), "Maui")
    >>> tracking = od.simulate(orbit, maui, 6 * u.hour, sigma={"range": 10 * u.m})
    >>> filtered = od.kalman(
    ...     tracking, orbit, sigma={"position": 1 * u.km, "velocity": 1 * u.m / u.s}
    ... )
    >>> len(filtered.states) == len(tracking)
    True
    >>> filtered.sigmas["position"].shape == (len(tracking), 3)
    True
    >>> filtered.ephemeris(elapsed=False, reftime=None).colnames
    ['time', 'station', 'range_innovation', 'range_sigma']
    """

    def __init__(
        self,
        covariances,
        measurements,
        innovations,
        innovation_sigma,
        residuals,
        rejected,
        forceenv,
        smoothed,
        bias,
        located,
    ):
        self.states = covariances.state
        self.covariances = covariances
        self.measurements = measurements
        self.innovations = innovations
        self.innovation_sigma = innovation_sigma
        self.residuals = residuals
        self.rejected = rejected
        self.forceenv = forceenv
        self.smoothed = smoothed
        self.bias = bias
        # Stations that a fit moved, for the next filter
        self._located = located

    @property
    def state(self):
        """The state at the last sighting, which uses every measurement."""
        return self.states[-1]

    @property
    def covariance(self):
        """The `Covariance` of `state`."""
        return self.covariances[-1]

    @property
    def sigma(self):
        """The 1-sigma uncertainty of `state`, as a structured Quantity.

        Its ``position`` and ``velocity`` have the uncertainty of each
        component.
        """
        return self.covariance.sigma

    @property
    def sigmas(self):
        """The 1-sigma uncertainty of each of ``states``, like `sigma`."""
        return self.covariances.sigma

    @property
    def rms(self):
        """The root-mean-square innovation, each divided by its uncertainty.

        Near 1, the predictions are as good as the filter believes. If it is
        much more, the filter is too sure of itself: the forces may be wrong,
        or the process noise too small. Rejected measurements don't count.
        """
        sigma = _fields(self.innovation_sigma)
        ratios = [
            _present((column / sigma[name])[~self.rejected[name]]).to_value(u.one)
            for name, column in _fields(self.innovations).items()
        ]
        return float(np.sqrt(np.mean(np.concatenate(ratios, axis=None) ** 2)))

    def ephemeris(self, elapsed=True, reftime="epoch"):
        """Create an Astropy time series of the innovations.

        For one of the states, use ``states.ephemeris()``.

        Parameters
        ----------
        elapsed, reftime : optional
            Which time columns to add, as in `Measurements.ephemeris`.

        Returns
        -------
        `~astropy.timeseries.TimeSeries`
            One row for each sighting, with its ``time``, the name of its
            ``station``, and each quantity's innovation and the uncertainty
            that the filter expects of it, such as ``range_innovation`` and
            ``range_sigma``.
        """
        sigma = _fields(self.innovation_sigma)
        columns = {}
        for name, column in _fields(self.innovations).items():
            columns[f"{name}_innovation"] = column
            columns[f"{name}_sigma"] = sigma[name]
        return _sighting_series(
            self.measurements, columns, dict.fromkeys(columns, ".4g"), elapsed, reftime
        )

    def __repr__(self):
        sigma = self.sigma
        position, velocity = (
            np.linalg.norm(sigma[name]) for name in ("position", "velocity")
        )
        return (
            f"{'Smoothed' if self.smoothed else 'Filtered'}: "
            f"{len(self.measurements)} sightings{_rejected_text(self.rejected)}, "
            f"weighted RMS innovation {self.rms:.3g}\n"
            f"last state {self.state}\n"
            f"1-sigma uncertainty: position {position:.3g}, velocity {velocity:.3g}"
        )
