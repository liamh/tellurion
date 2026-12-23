Earth Observations
==================

An **Earth observation** is a measurement made from a fixed point on Earth.
It has an observing location and an epoch, and may contain any subset of:

* **Azimuth** (``azim``): angle around the local horizon, measured clockwise
  from north.
* **Elevation** (``elev``): angle above the local horizon. Negative
  elevations are allowed.
* **Range** (``range``): straight-line distance from the observing location
  to the object.
* **Range rate** (``rangerate``): rate of change of range, positive when the
  object is moving away (increasing range).

These are instantaneous geometric quantities: they do not include light
time, atmospheric refraction, or a visibility/occultation test. A range rate
is only the line-of-sight component of relative velocity; it is not a full
velocity vector.

An :class:`~tellurion.EarthObservationT` stores the location in
``loc`` (see :ref:`defining-observing-location`), the available
measurements as a structured quantity in ``obs``, and their epoch or
epochs in ``time``. Supply ``None`` for measurements that are not
present.  For example, a range-rate-only Doppler observation can be
recorded as::

    import astropy.units as u
    import tellurion as tell

    epoch = tell.abstime("2025-01-01T00:00:00")
    carbarn = tell.earthloc(
        lon="77°01′02.9″W", lat="38°52′19.4″N", elevation=13*u.m
    )
    doppler = tell.azelrange(
        None, None, None, carbarn, epoch,
        rangerate=-320*u.m/u.s,
    )

Position recovery requires all three of azimuth, elevation and range.
Range rate alone cannot recover a position or full velocity.

.. _defining-observing-location:

Defining an observing location
------------------------------

An observing location is a fixed point on Earth. It is not yet a
station configuration: to use it for visibility detection (see
:ref:`ground-station-visibility`), wrap it with ``observer_location``
as described below.

**Astropy site lookup.** ``EarthLocation.of_site`` finds a named location from
Astropy's site registry. The returned ``EarthLocation`` is accepted directly
by Tellurion::

    from astropy.coordinates import EarthLocation

    mcdonald = EarthLocation.of_site("McDonald Observatory")
    site_pvt = tell.site_state(mcdonald, times, name="McDonald")

Astropy's site registry may need to be downloaded or cached, depending on the
installation. ``site_state`` gives the fixed site's time-varying position and
velocity in the selected celestial frame; it is not the station object used
in a visibility event.

**Explicit location.** ``earthloc`` accepts longitude and latitude, a
geodetic LLA quantity, an Earth-fixed Cartesian vector, or an Astropy
``EarthLocation``. It returns a time-free ``PositionT`` tagged Earth/ITRF::

    kickapoo = tell.earthloc(
        lon="98°45′49.82″W", lat="33°33′08.50″N"
    )
    carbarn_lla = tell.lla(38.87206*u.deg, -77.01748*u.deg, 13*u.m)
    carbarn = tell.earthloc(carbarn_lla, ellipsoid="iers2010")

The LLA altitude is ellipsoidal height, not height above mean sea level.
The default ellipsoid is IERS 2010. Passing an Astropy ``EarthLocation``
preserves its Earth-fixed Cartesian coordinates; it does not reinterpret its
latitude and height using Tellurion's selected ellipsoid. No datum or frame
transformation is performed by ``earthloc``.

``GeodeticLocation`` is also accepted as a legacy scalar latitude, longitude
and height form. Direct LLA, Cartesian, ``PositionT`` and
``EarthLocation`` inputs are accepted by observation and site-state functions.
The location must be fixed (no epoch), and Cartesian coordinates must already
be Earth-fixed.

Direct LLA quantities are interpreted using the selected propagation
environment's ellipsoid. An ``earthloc`` result or Astropy
``EarthLocation`` instead preserves its Cartesian position. Select the
environment with ``forceenv=`` when using another ellipsoid; for example,
``tell.ForceEnvironment(earth_model="wgs84")``. No inertial-to-Earth-fixed
transformation is performed on a supplied location. Tellurion's generic
``transform_state`` currently does not resolve Earth-fixed ITRF/ITRS frames.

Station configurations and visibility events
---------------------------------------------

A **station configuration** is the named dictionary returned by
``observer_location(location, name, minimum_elevation)``. It associates a
fixed location with the name used in outputs and the minimum elevation for a
visibility pass. A raw ``EarthLocation`` or ``PositionT`` is only a location;
wrap it to create the configuration::

    mcdonald_station = tell.observer_location(mcdonald, "McDonald")
    carbarn_station = tell.observer_location(
        carbarn, "Carbarn", minimum_elevation=30*u.deg
    )
    assert tell.is_station(mcdonald_station)

The result has exactly three keys: ``location`` (the fixed Earth location),
``name`` (a nonempty string), and ``minelev`` (a finite scalar angle from
-90 to +90 degrees). ``is_station(value)`` checks this structure and the
validity of its values. It returns ``False`` for raw locations or malformed
dictionaries; visibility event processing rejects malformed entries.

Pass a **sequence of station configurations** in ``events["visibility"]``.
Each name must be unique in the sequence::

    events = {
        "altitude": 125*u.km,
        "eclipse": [],
        "visibility": [mcdonald_station, carbarn_station],
    }
    result = tell.propagate(
        initial_state, times, events=events,
        propagator="numerical", output="pvt",
    )
    print(result.events["visibility"]["McDonald"])

The returned transition records are keyed by station name. Samples also
include visibility labels. See :ref:`event` for event behavior and
:func:`tellurion.observer_location` for the configuration API.

Converting measurements and states
----------------------------------

``azelrange`` creates an observation. Any measurement may be omitted by
passing ``None``; scalar values can be broadcast over a sequence of epochs::

    epoch = tell.abstime("2025-01-01T00:00:00")
    measured = tell.azelrange(
        255*u.deg, 80*u.deg, 1455*u.km, carbarn, epoch
    )

``observation_to_position`` requires azimuth, elevation and range. It returns
a :class:`~tellurion.PositionT` tagged with the environment's celestial
frame. It ignores any supplied range rate because a scalar line-of-sight rate
does not determine the full velocity::

    position = tell.observation_to_position(measured)
    print(position.frame)

The result uses preferred position units by default;
``unitlookup=tell.siunits`` requests meters. Scalar measurements may be
broadcast across an observation time series, and otherwise their shapes must
match the time series.

``observation_to_state`` is an alias with a state-oriented name, but also
returns a position-only ``PositionT``; it does not invent velocity.

``state_to_observation`` accepts a scalar or series
:class:`~tellurion.PositionT` or :class:`~tellurion.PositionVelocityT`.
Azimuth, elevation and range are computed for either input. If velocity is
present, it also computes range rate while accounting for the observing
site's motion and the rotating local frame::

    pvt = tell.pvtcart(
        [7000, 0, 0, 0, 7.5, 0], epoch,
        frame=tell.FrameDescriptor("Earth", "EME2000"),
    )
    computed = tell.state_to_observation(pvt, carbarn)
    print(computed.obs["range"], computed.obs["rangerate"])

When the input has a frame descriptor, Tellurion resolves and uses that
frame, including supported barycentric and lunar origins. For backward
compatibility, an untagged state is assumed to be in the selected
environment's celestial frame; tag states explicitly if they use another
frame. Unsupported frame descriptors raise an error.

This is geometric range rate, not a modeled Doppler frequency. Azimuth and
elevation rates are not currently returned, so telescope slew-rate
comparisons require a separate calculation.

The former ``eciaer`` and ``aereci`` names remain as compatibility aliases
for ``observation_to_position`` and ``state_to_observation``.

Site position and velocity
--------------------------

``site_state(location, times)`` returns a :class:`~tellurion.PositionVelocityT`
series for a fixed site. Its velocity is the inertial velocity of the
Earth-fixed site, not the velocity of an orbiting object. Output frame and
units follow the selected force environment and ``unitlookup``::

    site = tell.site_state(mcdonald, times, name="McDonald",
                           unitlookup=tell.siunits)
    print(site.position_vector)  # m
    print(site.velocity_vector)  # m/s

The original ``sitevec`` name remains as a compatibility alias.

.. autofunction:: tellurion.earthloc

.. autofunction:: tellurion.observer_location

.. autofunction:: tellurion.is_station

.. autofunction:: tellurion.azelrange

.. autofunction:: tellurion.state_to_observation

.. autofunction:: tellurion.observation_to_position

.. autofunction:: tellurion.observation_to_state

.. autofunction:: tellurion.site_state
