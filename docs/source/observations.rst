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

    epoch = tell.abstime("2025-01-01T00:00:00")
    doppler = tell.azelrange(
        None, None, None, location, epoch,
        rangerate=-320*u.m/u.s,
    )

Position recovery requires all three of azimuth, elevation and range.
Range rate alone cannot recover a position or full velocity.

Station configurations and visibility events
---------------------------------------------

A **station configuration** is the named dictionary returned by
``observer_location(location, name, minimum_elevation)``. It associates a
fixed location with the name used in outputs and the minimum elevation for a
visibility pass. A location (see :ref:`geodetic-coordinates`) is not
itself a station configuration; wrap it with ``observer_location``::

    import astropy.units as u
    import tellurion as tell

    # ``location`` is an Earth-fixed location defined as in
    # :ref:`geodetic-coordinates`.
    station = tell.observer_location(location, "Site",
                                     minimum_elevation=10*u.deg)
    assert tell.is_station(station)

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
        "visibility": [station],
    }
    result = tell.propagate(
        initial_state, times, events=events,
        propagator="numerical", output="pvt",
    )
    print(result.events["visibility"]["Site"])

The returned transition records are keyed by station name. Samples also
include visibility labels. See :ref:`event` for event behavior and
:func:`tellurion.observer_location` for the configuration API.

Converting measurements and states
----------------------------------

``azelrange`` creates an observation. Any measurement may be omitted by
passing ``None``; scalar values can be broadcast over a sequence of epochs::

    epoch = tell.abstime("2025-01-01T00:00:00")
    measured = tell.azelrange(
        255*u.deg, 80*u.deg, 1455*u.km, location, epoch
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
    computed = tell.state_to_observation(pvt, location)
    print(computed.obs["range"], computed.obs["rangerate"])

When the input has a frame descriptor, Tellurion resolves and uses that
frame, including supported barycentric and lunar origins. For backward
compatibility, an untagged state is assumed to be in the selected
environment's celestial frame; tag states explicitly if they use another
frame. Unsupported frame descriptors raise an error.

This is geometric range rate, not a modeled Doppler frequency. Azimuth and
elevation rates are not currently returned, so telescope slew-rate
comparisons require a separate calculation.

For creating locations (including Astropy site lookup and explicit geodetic or
Cartesian coordinates), see :ref:`geodetic-coordinates`.

The former ``eciaer`` and ``aereci`` names remain as compatibility aliases
for ``observation_to_position`` and ``state_to_observation``.

.. autofunction:: tellurion.observer_location

.. autofunction:: tellurion.is_station

.. autofunction:: tellurion.azelrange

.. autofunction:: tellurion.state_to_observation

.. autofunction:: tellurion.observation_to_position

.. autofunction:: tellurion.observation_to_state
