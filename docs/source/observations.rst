Earth Observations
==================

Tellurion converts between positions and geometric azimuth, elevation and
range as seen from a fixed Earth location. Azimuth is measured clockwise from
north; elevation is measured above the local horizon. Negative elevations
are allowed. These are instantaneous geometric quantities, without light
time, atmospheric refraction or an occultation/visibility filter.

An observation is an :class:`~tellurion.EarthObservationT` with ``loc``,
``obs`` and ``time`` fields. ``obs`` is a structured Astropy quantity with
``azim``, ``elev`` and, when supplied, ``range`` fields::

    import astropy.units as u
    import tellurion as tell

    station = tell.GeodeticLocation(38.87206*u.deg, -77.01748*u.deg, 13*u.m)
    epoch = tell.abstime("2025-01-01T00:00:00")
    observation = tell.azelrange(255*u.deg, 80*u.deg, 1455*u.km,
                                 station, epoch)
    position = tell.eciaer(observation)
    print(position.frame)          # Earth / EME2000
    recovered = tell.aereci(position, station)
    print(recovered.obs["range"])

``eciaer`` requires range; an angle-only observation can be created with
``rnge=None`` but cannot be converted to a position. It returns a
:class:`~tellurion.PositionT`, not a velocity estimate. A sequence of epochs
and matching observation values produces a position series; scalar values may
be broadcast over the epochs. ``unitlookup=tell.siunits`` selects meters
instead of the default kilometers.

``aereci`` accepts a scalar or series :class:`~tellurion.PositionT`, such as
``result.pvt().position`` from propagation. It resolves a declared frame,
including origin translations for supported barycentric or lunar frames. If
``frame`` is ``None``, it assumes the environment's celestial frame for
backward compatibility; tag the position before calling if that is not its
actual frame. Unsupported frame descriptors raise an error. For a known
untagged EME2000 state, for example::

    state = tell.pvtcart([7000, 0, 0, 0, 7.5, 0], epoch,
                         frame=tell.FrameDescriptor("Earth", "EME2000"))
    apparent = tell.aereci(state.position, station)
    print(apparent.obs["azim"], apparent.obs["elev"])

``sitevec(station, times)`` returns the Earth-fixed station's position and
velocity in the environment's celestial frame, tagged Earth/EME2000 by default.
The velocity is the station's inertial velocity, not a satellite velocity.
``unitlookup=tell.siunits`` requests meters and meters per second. Both
``sitevec`` and ``eciaer`` accept ``forceenv`` to select the Earth ellipsoid;
output frame metadata is supplied for recognized EME2000 and GCRF frames.

Locations may be :class:`~tellurion.GeodeticLocation`,
:class:`~tellurion.EarthLocationInput` or Astropy ``EarthLocation``.
The default ellipsoid is IERS 2010; ``tell.ForceEnvironment(earth_model="wgs84")``
selects WGS84. Astropy locations preserve Earth-fixed Cartesian coordinates
by default; ``EarthLocationInput(location, conversion="geodetic")`` instead
preserves Astropy's geodetic coordinates. No datum transformation is
performed. See :ref:`event` for elevation-threshold visibility events.

.. autofunction:: tellurion.azelrange

.. autofunction:: tellurion.aereci

.. autofunction:: tellurion.eciaer

.. autofunction:: tellurion.sitevec
