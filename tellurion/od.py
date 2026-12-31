"""Orbit determination: from a station's measurements to an orbit.

``import tellurion`` does not import this module; import it when you need
it::

    from tellurion import od

    tracking = od.simulate(
        orbit, stations, 12 * u.hour, step=30 * u.s, sigma={"angles": 20 * u.arcsec}
    )

Importing it does not start Java. The first function that computes something
with Orekit does.
"""

import astropy.units as u

from tellurion.core.fit import Fit
from tellurion.core.measurements import Measurements

__all__ = ["Fit", "Measurements", "fit", "gauss", "simulate"]


def fit(measurements, start, *, forceenv=None):
    """Fit an orbit to measurements, by batch least squares.

    It adjusts the starting state until the measurements computed from the
    orbit are as close as possible to the real ones, each weighted by its
    uncertainty.

    Parameters
    ----------
    measurements : `Measurements`
        The measurements, from any stations and passes. Each needs an
        uncertainty, its ``sigma``.
    start : `~tellurion.PositionVelocityT` or `~tellurion.ElementSetT`
        A first estimate of the orbit, such as `gauss` gives, or the
        ``state`` of an earlier fit. The fitted state is at the same time.
    forceenv : `~tellurion.ForceEnvironment`, optional
        The forces on the satellite, as for `tellurion.propagate`. The
        default is two-body motion. Point-mass bodies are not supported.

    Returns
    -------
    `Fit`
        The fitted state, its covariance, and the residuals.

    Raises
    ------
    ValueError
        If the measurements lack uncertainties or are too few to determine an
        orbit, or if the fit doesn't converge.

    Notes
    -----
    Only the orbit is estimated. The forces, including drag, are taken as
    given, and so are the stations' locations.

    A start that is too far from the real orbit may not converge, or may
    converge to a wrong orbit, with a large `Fit.rms`. It is best to fit one
    pass first, and then start from the result to fit them all.

    The covariance follows from the uncertainties of the measurements. It
    doesn't include errors in the forces, so when `Fit.rms` is much more than
    1 the real errors are larger.

    Examples
    --------
    >>> import astropy.units as u
    >>> import tellurion as tell
    >>> from tellurion import od
    >>> orbit = tell.sample_orbit("leo2")
    >>> maui = tell.Station(tell.lla(20.7 * u.deg, -156.3 * u.deg, 3 * u.km), "Maui")
    >>> tracking = od.simulate(
    ...     orbit,
    ...     maui,
    ...     6 * u.hour,
    ...     sigma={"angles": 20 * u.arcsec, "range": 10 * u.m},
    ...     seed=1,
    ... )
    >>> one_pass = tracking.passes()[0]
    >>> first = od.fit(one_pass, od.gauss(one_pass))
    >>> final = od.fit(tracking, first.state)
    >>> print(tell.elementval(final.state, "inc").round(3))
    28.5 deg
    >>> final.rms < 1.2
    True
    """
    # Imported here: it starts Java
    from tellurion.ork import leastsquares  # noqa: PLC0415

    return leastsquares.fit(measurements, start, forceenv)


def gauss(measurements):
    """Find an orbit from the angles of three sightings, by Gauss's method.

    This is a first estimate, which needs no earlier knowledge of the orbit.

    Parameters
    ----------
    measurements : `Measurements`
        Sightings with azimuth and elevation from one pass, of which the
        first, the last and the one nearest the middle in time are used. To
        choose others, select three sightings first, such as
        ``one_pass[[2, 5, 8]]``. Three sightings may be from any stations.
        Range, range rate and uncertainties are not used.

    Returns
    -------
    `~tellurion.PositionVelocityT`
        The satellite's state at the middle sighting, in the Earth-centered
        inertial frame EME2000.

    Raises
    ------
    ValueError
        If there are fewer than three sightings with angles, or more than
        three from more than one pass, or if no closed orbit fits them.

    Warns
    -----
    UserWarning
        If the orbit passes below the Earth's surface.

    Notes
    -----
    The method assumes two-body motion, and approximates it with the first
    terms of a series in time. The approximation gets worse as the sightings
    get farther apart. When they are close together, errors in the angles
    matter more instead. An arc in between is best, for a low orbit often a
    minute or two each side of the middle.

    Light time is not corrected for.

    Examples
    --------
    >>> import astropy.units as u
    >>> import tellurion as tell
    >>> from tellurion import od
    >>> orbit = tell.sample_orbit("leo2")
    >>> maui = tell.Station(tell.lla(20.7 * u.deg, -156.3 * u.deg, 3 * u.km), "Maui")
    >>> tracking = od.simulate(
    ...     orbit, maui, 1 * u.hour, sigma={"angles": 1 * u.arcsec}, seed=1
    ... )
    >>> state = od.gauss(tracking[[4, 6, 8]])
    >>> state.time == tracking.time[6]
    True
    >>> print(tell.elementval(state, "inc").round(1))
    28.5 deg
    """
    # Imported here: it starts Java
    from tellurion.ork import iod  # noqa: PLC0415

    return iod.gauss(measurements)


def simulate(
    orbit, stations, duration, *, sigma, step=30 * u.s, forceenv=None, seed=None
):
    """Simulate tracking a satellite from ground stations.

    The orbit is propagated, and each station measures the satellite whenever
    it is above the station's minimum elevation, with random errors.

    Parameters
    ----------
    orbit : `~tellurion.PositionVelocityT` or element set
        The true orbit: anything `tellurion.propagate` takes as an initial
        state. Tracking starts at its epoch.
    stations : `~tellurion.Station` or sequence of `~tellurion.Station`
        The stations, with different names. Each one's ``minimum_elevation``
        sets how low it can see.
    duration : `~astropy.units.Quantity`
        How long to track, such as ``12*u.hour``.
    sigma : dict
        What the stations measure, and how well: the 1-sigma uncertainty of
        each quantity, with the keys `Measurements` uses. For example,
        ``{"angles": 20*u.arcsec, "rangerate": 5*u.cm/u.s}`` measures azimuth,
        elevation and range rate, but not range. A number without a unit is in
        `~tellurion.prefunits`: degrees, kilometers or km/s.
    step : `~astropy.units.Quantity`, optional
        Time between sightings during a pass, 30 seconds by default.
    forceenv : `~tellurion.ForceEnvironment`, optional
        The forces on the satellite, as for `tellurion.propagate`. The
        default is two-body motion. Point-mass bodies are not supported.
    seed : int, optional
        Gives the same random errors each time. By default they differ.

    Returns
    -------
    `Measurements`
        The sightings of every station, in time order, with their
        uncertainties.

    Raises
    ------
    ValueError
        If no station ever sees the satellite, or an argument is not valid.

    Notes
    -----
    The errors are Gaussian and independent, with the given uncertainties and
    no bias. Measurements are one-way, and dated when the station receives the
    signal. They include light time, the time the signal took to arrive, in
    which a low satellite moves tens of meters. `tellurion.state_to_observation`
    leaves it out, so the two differ slightly. Neither includes refraction or
    other effects of the atmosphere.

    Range rate is the satellite's velocity relative to the station, along the
    line of sight.

    Examples
    --------
    >>> import astropy.units as u
    >>> import tellurion as tell
    >>> from tellurion import od
    >>> maui = tell.Station(tell.lla(20.7 * u.deg, -156.3 * u.deg, 3 * u.km), "Maui")
    >>> tracking = od.simulate(
    ...     tell.sample_orbit("leo2"),
    ...     maui,
    ...     6 * u.hour,
    ...     sigma={"angles": 20 * u.arcsec, "range": 10 * u.m},
    ...     seed=1,
    ... )
    >>> tracking.obs.dtype.names
    ('azim', 'elev', 'range')
    >>> len(tracking.passes())
    4
    """
    # Imported here: it starts Java
    from tellurion.ork import measurements  # noqa: PLC0415

    return measurements.simulate(
        orbit,
        stations,
        duration,
        sigma=sigma,
        step=step,
        forceenv=forceenv,
        seed=seed,
    )
