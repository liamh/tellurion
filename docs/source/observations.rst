Earth Observations
==================

Tellurion converts between states and geometric azimuth, elevation, range
and range rate as seen from a fixed Earth location. Azimuth is measured clockwise from
north; elevation is measured above the local horizon. Negative elevations
are allowed. These are instantaneous geometric quantities, without light
time, atmospheric refraction or an occultation/visibility filter.

An observation is an :class:`~tellurion.EarthObservationT` with ``loc``,
``obs`` and ``time`` fields. ``obs`` is a structured Astropy quantity with
the supplied ``azim``, ``elev``, ``range`` and ``rangerate`` fields::

    import astropy.units as u
    import tellurion as tell

    site_lla = tell.lla(38.87206*u.deg, -77.01748*u.deg, 13*u.m)
    station = tell.earthloc(site_lla, ellipsoid="iers2010")
    epoch = tell.abstime("2025-01-01T00:00:00")
    observation = tell.azelrange(255*u.deg, 80*u.deg, 1455*u.km,
                                 station, epoch)
    position = tell.observation_to_position(observation)
    print(position.frame)          # Earth / EME2000
    recovered = tell.state_to_observation(position, station)
    print(recovered.obs["range"])

``observation_to_position`` requires azimuth, elevation and range; any
observable can be omitted by passing ``None``. It returns a
:class:`~tellurion.PositionT`, not a velocity estimate. A sequence of epochs
and matching observation values produces a position series; scalar values may
be broadcast over the epochs. ``unitlookup=tell.siunits`` selects meters
instead of the default kilometers.

``state_to_observation`` accepts a scalar or series :class:`~tellurion.PositionT`
or :class:`~tellurion.PositionVelocityT`. It resolves a declared frame,
including origin translations for supported barycentric or lunar frames. If
``frame`` is ``None``, it assumes the environment's celestial frame for
backward compatibility; tag the position before calling if that is not its
actual frame. Unsupported frame descriptors raise an error. For a known
untagged EME2000 state, for example::

    state = tell.pvtcart([7000, 0, 0, 0, 7.5, 0], epoch,
                         frame=tell.FrameDescriptor("Earth", "EME2000"))
    geometric = tell.state_to_observation(state, station)
    print(geometric.obs["azim"], geometric.obs["elev"])
    print(geometric.obs["rangerate"])

A PVT produces ``rangerate``, positive for increasing range, in addition to
azimuth, elevation and range. It accounts for the station's motion and the
rotating local frame; it is a geometric instantaneous rate, not a modeled
Doppler frequency. A position-only input does not produce a rate.

An observation can contain only a range-rate measurement::

    doppler = tell.azelrange(None, None, None, station, epoch,
                             rangerate=-320*u.m/u.s)

Range rate constrains only the line-of-sight component of relative velocity,
not the full velocity. ``observation_to_position`` ignores it; the synonymous
``observation_to_state`` also returns a position-only ``PositionT``. Neither
infers missing angles or range. Azimuth and elevation rates are not currently
computed; use another model for telescope slew-rate comparisons.

The original ``eciaer`` and ``aereci`` names remain available as compatibility
aliases for ``observation_to_position`` and ``state_to_observation``.

``site_state(station, times)`` returns the Earth-fixed station's position and
velocity in the environment's celestial frame, tagged Earth/EME2000 by default.
The velocity is the station's inertial velocity, not a satellite velocity.
``unitlookup=tell.siunits`` requests meters and meters per second. Both
``site_state`` and ``observation_to_position`` accept ``forceenv`` to select the Earth ellipsoid;
output frame metadata is supplied for recognized EME2000 and GCRF frames.
The original ``sitevec`` name remains available as a compatibility alias.

``earthloc`` returns a time-free :class:`~tellurion.PositionT` with Cartesian
coordinates and an Earth/ITRF body-fixed frame descriptor. Create one from
an LLA quantity or from an Earth-fixed Cartesian
length 3-vector. An Astropy ``EarthLocation`` is also accepted and its
Earth-fixed Cartesian coordinates are preserved::

    station = tell.earthloc(site_lla, ellipsoid="iers2010")
    xyz = station.position_vector
    same_station = tell.earthloc(xyz)

No datum or frame transformation is performed. Untagged Cartesian coordinates
are assumed to use the terrestrial frame used by Orekit. A supplied
``PositionT`` must have no time and, if tagged, an Earth-fixed ITRF or ITRS
frame. The generic ITRF tag does not specify a particular ITRF realization.
It is not currently supported by ``transform_pvt``; observation functions
use the location with Orekit's terrestrial frame directly.

The legacy ``earthloc(lon, lat, elevation=...)`` form still accepts angular
quantities or angle strings and now defaults to IERS 2010 instead of WGS84.
Pass ``ellipsoid="wgs84"`` to retain the previous coordinates. It now returns a
``PositionT`` rather than an Astropy ``EarthLocation``. Its elevation is zero
when omitted; ``elevation="Lookup"`` explicitly requests the online terrain
elevation service and raises an error if lookup fails. A terrain elevation is
not necessarily an ellipsoidal height; check its vertical reference before
using it as one.

For observation and site-vector calculations, a scalar LLA quantity, a
Cartesian 3-vector or a fixed ``PositionT`` can also be supplied directly.
Direct LLA values are interpreted using the selected force environment's
ellipsoid; an ``earthloc`` position instead preserves the Cartesian
coordinates fixed at construction. The environment defaults to IERS 2010;
``tell.ForceEnvironment(earth_model="wgs84")`` selects WGS84. The legacy
``GeodeticLocation`` type remains accepted.
For visibility events, wrap a location using ``observer_location`` to add
its name and elevation threshold; see :ref:`event`.

To interpret an Astropy location's latitude, longitude and height on the
environment's ellipsoid instead of preserving its Cartesian position,
construct an LLA quantity explicitly::

    geo = astropy_location.geodetic
    site_lla = tell.lla(geo.lat, geo.lon, geo.height)

.. autofunction:: tellurion.earthloc

.. autofunction:: tellurion.observer_location

.. autofunction:: tellurion.azelrange

.. autofunction:: tellurion.state_to_observation

.. autofunction:: tellurion.observation_to_position

.. autofunction:: tellurion.observation_to_state

.. autofunction:: tellurion.site_state
