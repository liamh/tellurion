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

from tellurion.core.measurements import Measurements

__all__ = ["Measurements", "gauss", "simulate"]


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
