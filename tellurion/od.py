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

from tellurion.core.covariance import Covariance
from tellurion.core.filtered import Filtered
from tellurion.core.fit import Fit
from tellurion.core.measurements import Measurements
from tellurion.core.space_observer import SpaceObserver

__all__ = [
    "Covariance",
    "Filtered",
    "Fit",
    "Measurements",
    "SpaceObserver",
    "fit",
    "gauss",
    "gibbs",
    "gooding",
    "herrick_gibbs",
    "kalman",
    "laplace",
    "simulate",
]


def fit(
    measurements,
    start,
    *,
    forceenv=None,
    propagator="auto",
    estimate=None,
    corrections=None,
    bias=None,
    reject=None,
    tolerance=1 * u.mm,
    max_iterations=50,
    optimizer="levenberg-marquardt",
):
    """Fit an orbit to measurements, by batch least squares.

    It adjusts the starting state until the measurements computed from the
    orbit are as close as possible to the real ones, each weighted by its
    uncertainty.

    Parameters
    ----------
    measurements : `Measurements`
        The measurements, from any stations and passes. Each needs an
        uncertainty, its ``sigma``.
    start : `~tellurion.PositionVelocityT` or element set
        A first estimate of the orbit, such as `gauss` gives, or the
        ``state`` of an earlier fit. The fitted state is at the same time. To
        fit a TLE, it can be a `~tellurion.MeanElementSetT`.
    forceenv : `~tellurion.ForceEnvironment`, optional
        The forces on the satellite, as for `tellurion.propagate`. The
        default is two-body motion. Point-mass bodies are not supported.
    propagator : str, optional
        How to propagate the orbit, with the names that `tellurion.propagate` uses:

        - ``"numerical"`` or ``"dsst"``, with the forces in ``forceenv``;
        - ``"keplerian"``, for two-body motion;
        - ``"sgp4"``, to fit a TLE, which doesn't use ``forceenv``;
        - ``"auto"``, the default: SGP4 for a `~tellurion.MeanElementSetT`,
          Keplerian if ``forceenv`` has no gravity field, and otherwise numerical.
    estimate : str, sequence of str or dict, optional
        What to estimate besides the orbit. By default, only the orbit.

        - ``"dragcoef"``: the drag coefficient, starting from the one in
          ``forceenv``, which must have drag. For numerical and DSST.
        - ``"bstar"``: the drag term of a TLE, for SGP4.
        - ``"range_bias"``, ``"rangerate_bias"`` and so on: a constant error of
          that quantity, for each station. ``"angles_bias"`` is for azimuth and
          elevation, and ``"radec_bias"`` for right ascension and declination.
        - ``"clock_bias"``: the error of a station's clock.
        - ``"location"``: how far to the east, north and up a station is from
          where it was said to be.

        Those of stations are for every station. To choose, give a dictionary with
        the names of stations, such as
        ``{"range_bias": ["Maui", "Diego"], "location": "Maui"}``.
    corrections : str, sequence of str or dict, optional
        Effects that the measurements have in them, which the fit allows for,
        as `simulate` takes them, such as ``"troposphere"`` or
        ``{"ionosphere": 2.2*u.GHz}``. By default, none but light time.
    bias : dict, optional
        Biases that are known, as `simulate` takes them, or the ``bias`` of an
        earlier fit. One that is estimated starts from here.
    reject : float, optional
        Leave out measurements that are off by more than this many times their
        uncertainty, such as 5. By default, every measurement counts.
    tolerance : `~astropy.units.Quantity`, optional
        The fit is done when an iteration changes no component of the position by
        more than this length, and the velocity by no more than has the same
        effect on the orbit's energy. The default is 1 mm.
    max_iterations : int, optional
        How many iterations to try before giving up. The default is 50.
    optimizer : {"levenberg-marquardt", "gauss-newton"}, optional
        How to find the next state to try. Gauss-Newton takes the whole step that
        the derivatives suggest. Levenberg-Marquardt, the default, shortens a step
        that makes the residuals larger.

    Returns
    -------
    `Fit`
        The fitted state, its covariance, and the residuals. Its ``forceenv``
        has the fitted drag coefficient, its ``bias`` the biases, its
        ``stations`` the locations, and its ``parameters`` all of them.

    Raises
    ------
    ValueError
        If the measurements lack uncertainties or are too few to determine an
        orbit, or if the fit doesn't converge.

    Notes
    -----
    The forces are taken as given, and so are the stations' locations and their
    clocks, except for what there is to estimate.

    The more a fit estimates, the more and the more varied the measurements it
    needs. What they can't tell apart gets a large uncertainty in `Fit.sigma`, or
    the fit fails: for instance, a one-way range is off by the speed of light times
    the clock's error, so ``"range_bias"`` and ``"clock_bias"`` of one station do
    nearly the same. Estimate one thing at a time to see what matters. At least
    one station must have a location and a clock that are known, unless there are
    right ascensions or positions.

    Drag depends on the product of the drag coefficient, the area and the
    density of the atmosphere, divided by the mass. An error in any of these
    changes the fitted coefficient, so it can differ from the satellite's true
    one and still describe the motion well. It needs enough drag and tracking:
    if its uncertainty, ``Fit.sigma["dragcoef"]``, is as large as the
    coefficient, the measurements don't determine it. With hardly any drag,
    the fit can also fail.

    A start that is too far from the real orbit may not converge, or may
    converge to a wrong orbit, with a large `Fit.rms`. It is best to fit one
    pass first, and then start from the result to fit them all.

    Brouwer-Lyddane is not available, because Orekit's derivatives for it are wrong
    in a fit.

    With ``reject``, the orbit is fitted, measurements far from it are left out,
    and it is fitted again, until the same ones are left out. Each time, all of
    them are looked at again. While the typical residual of a quantity is more
    than its uncertainty, because the orbit isn't good yet or the forces are
    wrong, ``reject`` is a multiple of that typical residual instead. Azimuth
    and elevation are left out together, and so are right ascension and
    declination. `Fit.rejected` says which were. Look at them: a pattern in
    time may be a real effect, such as a maneuver, and not bad measurements.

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

    return leastsquares.fit(
        measurements,
        start,
        forceenv=forceenv,
        propagator=propagator,
        estimate=estimate,
        corrections=corrections,
        bias=bias,
        reject=reject,
        tolerance=tolerance,
        max_iterations=max_iterations,
        optimizer=optimizer,
    )


def gauss(measurements, *, spacing=None):
    """Find an orbit from the angles of three sightings, by Gauss's method.

    This is a first estimate, which needs no earlier knowledge of the orbit.

    Parameters
    ----------
    measurements : `Measurements`
        Sightings with directions (azimuth and elevation, or right ascension
        and declination) from one pass, of which the first, the last and the
        one nearest the middle in time are used. To choose others, select three
        sightings first, such as ``one_pass[[2, 5, 8]]``. Three sightings may
        be from any stations. Range, range rate and uncertainties are not used.
    spacing : `~astropy.units.Quantity`, optional
        Use the sightings nearest to this time before and after the middle one,
        instead of the first and last, such as ``1*u.min``. A number without a
        unit is in seconds.

    Returns
    -------
    `~tellurion.PositionVelocityT`
        The satellite's state at the middle sighting, in the Earth-centered
        inertial frame EME2000.

    Raises
    ------
    ValueError
        If there are fewer than three sightings with angles, or more than
        three from more than one pass, or if no closed orbit fits them, or if
        ``spacing`` doesn't suit the sightings.

    Warns
    -----
    UserWarning
        If the orbit passes below the Earth's surface.

    See Also
    --------
    gooding : More accurate when the sightings are far apart.
    gibbs, herrick_gibbs : Use positions, when the range is measured too.
    fit : Improve the orbit with all of the measurements.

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

    return iod.gauss(measurements, spacing)


def gibbs(positions, *, spacing=None):
    """Find an orbit from three positions, by the Gibbs method.

    A radar that measures range as well as direction gives a satellite's
    position. Two-body motion stays in one plane, on a conic section with a
    focus at the Earth's center, and three positions are enough to find it.

    Parameters
    ----------
    positions : `~tellurion.PositionT` or `Measurements`
        Three positions, as a series; or `Measurements` with azimuth, elevation
        and range, which give positions. From more than three, the first, the
        last and the one nearest the middle in time are used. More than three
        sightings must be from one pass. The velocity in a
        `~tellurion.PositionVelocityT` is not used.
    spacing : `~astropy.units.Quantity`, optional
        Use the positions nearest to this time before and after the middle one,
        instead of the first and last, such as ``1*u.min``. A number without a
        unit is in seconds.

    Returns
    -------
    `~tellurion.PositionVelocityT`
        The satellite's state at the middle position, in the frame of the
        positions, or EME2000 for `Measurements`.

    Raises
    ------
    ValueError
        If there are fewer than three positions, or they are not in an
        Earth-centered inertial frame, or not nearly in one plane with the
        Earth's center, or if no closed orbit fits them, or if ``spacing``
        doesn't suit them.

    Warns
    -----
    UserWarning
        If the orbit passes below the Earth's surface.

    See Also
    --------
    herrick_gibbs : Better when the positions are close together.
    tellurion.lambert : The orbit between two positions, from the time between.
    tellurion.observation_to_position : Positions from a radar's measurements.

    Notes
    -----
    The method is exact for two-body motion, and uses only the geometry: the
    times don't affect the velocity. When the positions are close together,
    they are almost in a straight line, and small errors in them make large
    errors in the velocity.

    Light time is not corrected for.

    Examples
    --------
    >>> import astropy.units as u
    >>> import tellurion as tell
    >>> from tellurion import od
    >>> orbit = tell.sample_orbit("leo2")
    >>> maui = tell.Station(tell.lla(20.7 * u.deg, -156.3 * u.deg, 3 * u.km), "Maui")
    >>> radar = od.simulate(
    ...     orbit,
    ...     maui,
    ...     1 * u.hour,
    ...     sigma={"angles": 20 * u.arcsec, "range": 10 * u.m},
    ...     seed=1,
    ... )
    >>> state = od.gibbs(radar)
    >>> print(tell.elementval(state, "inc").round(1))
    28.5 deg
    """
    # Imported here: it starts Java
    from tellurion.ork import iod  # noqa: PLC0415

    return iod.gibbs(positions, spacing)


def gooding(measurements, *, spacing=None):
    """Find an orbit from the angles of three sightings, by Gooding's method.

    Like `gauss`, it needs no earlier knowledge of the orbit. It is more
    accurate when the sightings are far apart, because it doesn't approximate
    the motion between them.

    Parameters
    ----------
    measurements : `Measurements`
        Sightings with directions from one pass, of the kinds and chosen as
        for `gauss`. Three sightings may be from any stations. If more than one orbit
        passes through the three, the other sightings decide between them.
        Range, range rate and uncertainties are not used.
    spacing : `~astropy.units.Quantity`, optional
        Use the sightings nearest to this time before and after the middle one,
        instead of the first and last, such as ``1*u.min``. A number without a
        unit is in seconds.

    Returns
    -------
    `~tellurion.PositionVelocityT`
        The satellite's state at the middle sighting, in the Earth-centered
        inertial frame EME2000.

    Raises
    ------
    ValueError
        If there are fewer than three sightings with angles, or more than
        three from more than one pass, or if no closed orbit fits them, or if
        ``spacing`` doesn't suit the sightings.

    Warns
    -----
    UserWarning
        If the orbit passes below the Earth's surface, or if only three
        sightings are given and more than one orbit passes through them.

    See Also
    --------
    gauss : The classical method, for sightings close together.
    fit : Improve the orbit with all of the measurements.

    Notes
    -----
    The method guesses the distance to the satellite at the first and last
    sightings, and finds the orbit between those two positions by solving
    Lambert's problem. That orbit is usually in the wrong direction at the
    middle sighting. The distances are then corrected, step by step, until it
    is right. Several first guesses are tried, from 1000 to 60,000 km.

    Three directions can have more than one solution, most often when a high
    satellite is tracked for hours. Not every one may be found, so check the
    result with `fit`: a wrong orbit has a large `Fit.rms`. The satellite must
    go less than once around the Earth between the first sighting and the last.

    The method is that of R. H. Gooding, "A new procedure for the solution of
    the classical problem of minimal orbit determination from three lines of
    sight", Celestial Mechanics and Dynamical Astronomy 66 (1996) 387-423.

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
    >>> state = od.gooding(tracking)
    >>> print(tell.elementval(state, "inc").round(1))
    28.5 deg
    """
    # Imported here: it starts Java
    from tellurion.ork import iod  # noqa: PLC0415

    return iod.gooding(measurements, spacing)


def herrick_gibbs(positions, *, spacing=None):
    """Find an orbit from three close positions, by the Herrick-Gibbs method.

    It does the same as `gibbs`, for positions that are too close together for
    that method, such as those of a short radar track.

    Parameters
    ----------
    positions : `~tellurion.PositionT` or `Measurements`
        Three positions, as a series; or `Measurements` with azimuth, elevation
        and range, which give positions. From more than three, the first, the
        last and the one nearest the middle in time are used. More than three
        sightings must be from one pass. The velocity in a
        `~tellurion.PositionVelocityT` is not used.
    spacing : `~astropy.units.Quantity`, optional
        Use the positions nearest to this time before and after the middle one,
        instead of the first and last, such as ``1*u.min``. A number without a
        unit is in seconds.

    Returns
    -------
    `~tellurion.PositionVelocityT`
        The satellite's state at the middle position, in the frame of the
        positions, or EME2000 for `Measurements`.

    Raises
    ------
    ValueError
        If there are fewer than three positions, or they are not in an
        Earth-centered inertial frame, or not nearly in one plane with the
        Earth's center, or if no closed orbit fits them, or if ``spacing``
        doesn't suit them.

    Warns
    -----
    UserWarning
        If the orbit passes below the Earth's surface.

    See Also
    --------
    gibbs : Better when the positions are far apart.
    tellurion.observation_to_position : Positions from a radar's measurements.

    Notes
    -----
    The method finds the velocity from the positions and their times, with the
    first terms of a series. The approximation gets worse as the positions
    get farther apart.

    Light time is not corrected for.

    Examples
    --------
    >>> import astropy.units as u
    >>> import tellurion as tell
    >>> from tellurion import od
    >>> orbit = tell.sample_orbit("leo2")
    >>> maui = tell.Station(tell.lla(20.7 * u.deg, -156.3 * u.deg, 3 * u.km), "Maui")
    >>> radar = od.simulate(
    ...     orbit,
    ...     maui,
    ...     1 * u.hour,
    ...     sigma={"angles": 20 * u.arcsec, "range": 10 * u.m},
    ...     seed=1,
    ... )
    >>> state = od.herrick_gibbs(radar, spacing=30 * u.s)
    >>> print(tell.elementval(state, "inc").round(1))
    28.5 deg
    """
    # Imported here: it starts Java
    from tellurion.ork import iod  # noqa: PLC0415

    return iod.herrick_gibbs(positions, spacing)


def kalman(
    measurements,
    start,
    *,
    sigma=None,
    noise=None,
    forceenv=None,
    corrections=None,
    bias=None,
    reject=None,
    method="extended",
    smooth=False,
):
    """Follow an orbit with a Kalman filter, one measurement at a time.

    The filter keeps an estimate of the state and of its uncertainty. It
    propagates both to the next measurement, compares that with the prediction,
    and corrects the state. The less certain the prediction is, compared with
    the measurement, the larger the correction.

    Parameters
    ----------
    measurements : `Measurements`
        The measurements, with their uncertainties.
    start : `Fit`, `Filtered`, `Covariance`, state or element set
        The state to start from, not later than the first measurement. The
        result of `fit` or of an earlier `kalman` comes with its uncertainty and
        forces, and a `Covariance` with its uncertainty. Leave out the
        measurements that it has already used.
    sigma : dict, optional
        The 1-sigma uncertainty of the starting state, such as
        ``{"position": 10*u.km, "velocity": 10*u.m/u.s}``, in each component.
        It is required unless ``start`` has one.
    noise : `~astropy.units.Quantity`, optional
        The process noise, which stands for forces that aren't in
        ``forceenv``: the spectral density of a random acceleration, in units
        such as m²/s³. In a time t, it adds ``sqrt(noise*t)`` to the
        uncertainty of each component of velocity. By default there is none.
    forceenv : `~tellurion.ForceEnvironment`, optional
        The forces on the satellite, as for `fit`. The default is those of
        ``start``, if it has any, and otherwise two-body motion.
    corrections : str, sequence of str or dict, optional
        Effects that the measurements have in them, as for `fit`.
    bias : dict, optional
        The stations' biases, as `simulate` takes them. The default is those of
        ``start``, if it is a fit or an earlier filter.
    reject : float, optional
        Ignore measurements that are off from their prediction by more than
        this many times the uncertainty that the filter expects, such as 5. By
        default, every measurement counts.
    method : {"extended", "unscented"}, optional
        How to propagate the uncertainty. The extended filter, the default,
        linearizes the motion around the estimated orbit. The unscented filter
        propagates 13 states around it instead. It is slower, and does better
        from a poor start, such as one that is 100 km off.
    smooth : bool, optional
        If True, go back through the measurements from the last one, so that
        each state uses all of them, later ones included. This is the
        Rauch-Tung-Striebel smoother. By default, each state uses only the
        measurements up to its time.

    Returns
    -------
    `Filtered`
        The state at each sighting, with its covariance, and how far each
        measurement was from its prediction.

    Raises
    ------
    ValueError
        If the measurements lack uncertainties or start before the starting
        state, or if the filter fails.

    See Also
    --------
    fit : Fit one orbit to all of the measurements.

    Notes
    -----
    Without process noise the filter gets more certain with every measurement.
    If the forces aren't quite right, it then trusts its wrong prediction more
    than the measurements, and drifts away from the true orbit. `Filtered.rms`
    much larger than 1 is the sign. Some process noise keeps it open to new
    measurements, and makes the state less certain.

    Only the state is estimated. The drag coefficient, biases and locations of
    stations that `fit` estimated are used as they are, without their
    uncertainty.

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
    >>> first, *later = tracking.passes()
    >>> fit = od.fit(first, orbit)
    >>> filtered = od.kalman(later[0], fit)
    >>> bool(filtered.sigma["position"].max() < 50 * u.m < fit.sigma["position"].max())
    True
    """
    # Imported here: it starts Java
    from tellurion.ork import kalman  # noqa: PLC0415

    return kalman.kalman(
        measurements,
        start,
        sigma,
        noise,
        forceenv,
        method,
        smooth,
        corrections,
        bias,
        reject,
    )


def laplace(measurements, *, spacing=None):
    """Find an orbit from the angles of three sightings, by Laplace's method.

    Like `gauss`, it needs no earlier knowledge of the orbit. For a low
    satellite it is much less accurate than `gauss` or `gooding`; it is
    included mainly to compare with them.

    Parameters
    ----------
    measurements : `Measurements`
        Sightings with directions from one pass, of the kinds and chosen as
        for `gauss`, but all from one station. Range, range rate and uncertainties
        are not used.
    spacing : `~astropy.units.Quantity`, optional
        Use the sightings nearest to this time before and after the middle one,
        instead of the first and last, such as ``1*u.min``. A number without a
        unit is in seconds.

    Returns
    -------
    `~tellurion.PositionVelocityT`
        The satellite's state at the middle sighting, in the Earth-centered
        inertial frame EME2000.

    Raises
    ------
    ValueError
        If there are fewer than three sightings with angles, or they are from
        more than one pass or station, or if no closed orbit fits them, or if
        ``spacing`` doesn't suit the sightings.

    Warns
    -----
    UserWarning
        If the orbit passes below the Earth's surface.

    See Also
    --------
    gauss, gooding : More accurate for a low satellite.
    fit : Improve the orbit with all of the measurements.

    Notes
    -----
    The method estimates how fast the direction to the satellite changes, and
    how that rate changes, from the three directions. With the two-body
    equation of motion, those give the distance and the velocity. The
    direction to a low satellite changes too fast for three sightings to
    give these rates well.

    Light time is not corrected for.

    Examples
    --------
    >>> import astropy.units as u
    >>> import tellurion as tell
    >>> from tellurion import od
    >>> orbit = tell.sample_orbit("geo1")
    >>> diego = tell.Station(tell.lla(-7.3 * u.deg, 72.4 * u.deg, 0 * u.km), "Diego")
    >>> tracking = od.simulate(
    ...     orbit,
    ...     diego,
    ...     6 * u.hour,
    ...     step=20 * u.min,
    ...     sigma={"angles": 1 * u.arcsec},
    ...     seed=1,
    ... )
    >>> state = od.laplace(tracking, spacing=40 * u.min)
    >>> bool(abs(tell.elementval(state, "sma") - 42164 * u.km) < 500 * u.km)
    True
    """
    # Imported here: it starts Java
    from tellurion.ork import iod  # noqa: PLC0415

    return iod.laplace(measurements, spacing)


def simulate(
    orbit,
    stations,
    duration,
    *,
    sigma,
    step=30 * u.s,
    second_station=None,
    transmit_freq=None,
    forceenv=None,
    corrections=None,
    bias=None,
    seed=None,
):
    """Simulate tracking a satellite, from ground stations or on board.

    The orbit is propagated, and each station measures the satellite whenever
    it is above the station's minimum elevation, with random errors. Or a
    receiver on the satellite measures its position all the time.

    Parameters
    ----------
    orbit : `~tellurion.PositionVelocityT` or element set
        The true orbit: anything `tellurion.propagate` takes as an initial
        state. Tracking starts at its epoch.
    stations : `~tellurion.Station` or `SpaceObserver`, or a sequence of them
        The stations, with different names. Each one's ``minimum_elevation``
        sets how low it can see; a `SpaceObserver` sees past the Earth's edge. None
        for a receiver on the satellite.
    duration : `~astropy.units.Quantity`
        How long to track, such as ``12*u.hour``.
    sigma : dict
        What the stations measure, and how well: the 1-sigma uncertainty of
        each quantity, with the keys `Measurements` uses. For example,
        ``{"angles": 20*u.arcsec, "rangerate": 5*u.cm/u.s}`` measures azimuth,
        elevation and range rate, but not range, and ``{"radec": 1*u.arcsec}``
        measures right ascension and declination, in the GCRF.
        ``{"position": 10*u.m}``, with or without ``"velocity"``, is for a
        receiver on the satellite, such as a GPS receiver, also in the GCRF. A
        number without a unit is in `~tellurion.prefunits`: degrees, kilometers
        or km/s.
    step : `~astropy.units.Quantity`, optional
        Time between sightings during a pass, or between positions, 30 seconds
        by default.
    second_station : `~tellurion.Station` or `SpaceObserver`, optional
        The other station of each of ``stations``, for ``turnaround_range``,
        ``bistatic_range``, ``bistatic_rangerate``, ``tdoa`` and ``fdoa``, as
        `Measurements` describes. Both must see the satellite. For
        ``fourway_range`` it is the relay, which the station and the satellite must
        both see. Simulate that one separately from others.
    transmit_freq : `~astropy.units.Quantity`, optional
        The frequency that the satellite sends, for ``fdoa``.
    forceenv : `~tellurion.ForceEnvironment`, optional
        The forces on the satellite, as for `tellurion.propagate`. The
        default is two-body motion. Point-mass bodies are not supported.
    corrections : str, sequence of str or dict, optional
        Effects to include in the measurements, as real ones have. None is
        included by default but light time. ``"ionosphere"`` needs the signal's
        frequency, in a dictionary, such as
        ``{"troposphere": True, "ionosphere": 2.2*u.GHz}``.

        - ``"troposphere"``: the lower atmosphere slows a radio signal, which
          adds to range and range rate, and to ``tdoa`` as the difference between
          the two stations. It isn't included in ``fdoa``.
        - ``"ionosphere"``: the electrons of the upper atmosphere delay a radio
          signal too, the more the lower its frequency. It adds to range and to
          the differences of arrival, and changes range rate.
        - ``"refraction"``: the atmosphere bends the signal, so the satellite
          looks higher than it is. It adds to elevation.
        - ``"aberration"``: right ascension and declination are measured
          against catalog stars, which the Earth's motion around the Sun
          displaces.
    bias : dict, optional
        Constant errors of the measurements, which are measured minus true values,
        such as ``{"range": 20*u.m}`` for every station, or
        ``{"Maui": {"range": 20*u.m}}`` for some. Directions have one for each
        angle, such as ``"azim"``. ``"clock"`` is the time a station's clock shows
        minus the true time.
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
    The errors are Gaussian and independent, with the given uncertainties, and
    any ``bias`` is added to them. A station's measurements are dated when it
    receives the signal.
    They include light time, the time the signal took to arrive, in which a low
    satellite moves tens of meters. `tellurion.state_to_observation` leaves it
    out, so the two differ slightly. ``range`` and ``rangerate`` are from a signal
    that the satellite sends, and ``twoway_range`` and ``twoway_rangerate`` from
    one that the station sends, and the satellite returns at once. With a second
    station, the time is when the signal arrives at the first. Positions
    are where the satellite is at that time.

    ``corrections`` uses simple models of a standard atmosphere, adjusted to
    the station's height: Saastamoinen's, as modified in Orekit, for the delay
    of radio signals, and Saemundsson's for refraction, which is for visible
    light. At sea level, radio signals bend about a tenth more. The
    real atmosphere changes with the weather. The model of the ionosphere is
    NeQuick 2, as the ITU recommends, with the Sun's radio flux averaged over 81
    days. The real one changes from day to day too.
    The ionosphere delays a signal's modulation, which measures range, and advances
    its carrier by as much. Range rate and ``fdoa`` are taken to be from the
    carrier's Doppler shift, so a growing delay makes the range rate smaller.
    Orekit gives range rate the opposite sign, that of the modulation.

    A station sees the satellite when it is geometrically above the minimum
    elevation, with or without refraction.

    A station measures right ascension and declination whenever the satellite
    is above its minimum elevation, even in daylight or with the satellite in
    the Earth's shadow, when a real telescope couldn't see it.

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
        second_station=second_station,
        transmit_freq=transmit_freq,
        forceenv=forceenv,
        corrections=corrections,
        bias=bias,
        seed=seed,
    )
