.. _observations:

Ground Stations and Observations
================================

A **ground station** is a named site fixed to the Earth's surface. From it, a
satellite can be observed (azimuth, elevation, range, range rate), and its
visibility can be detected during propagation. Every station-based
calculation in Tellurion takes a :class:`~tellurion.Station`.

A station is not a satellite state. To express a *satellite's* position in
Earth-fixed coordinates or as a ground track, see :ref:`prop-earth-fixed`.

.. _ground-stations:

Defining a Station
------------------

Create a :class:`~tellurion.Station` from a location, a name, and optionally
a minimum elevation (default 10°) used for visibility:

.. jupyter-execute::

    import astropy.units as u
    import numpy as np
    import tellurion as tell

    # Latitude, longitude, and height above sea level (orthometric).
    mcdonald = tell.Station(tell.lla(30.6717*u.deg, -104.0217*u.deg, 2075*u.m),
                            "McDonald")

    # Height above the ellipsoid, for example from a GNSS receiver
    # (illustrative values).
    antenna = tell.Station(tell.lla(38.9*u.deg, -77.0*u.deg, -20*u.m),
                           "Antenna", minimum_elevation=30*u.deg,
                           height="ellipsoidal")
    print(mcdonald)

The location is one of:

* A scalar geodetic quantity from :func:`tellurion.lla`. Its ``altitude``
  field is read as the kind of height named by ``height`` (see
  :ref:`station-height`). The point is placed on the ``earth_model`` of the
  force environment passed to each calculation (IERS 2010 by default; see
  :ref:`earth-model`).
* A scalar Astropy ``EarthLocation``. Its Earth-fixed Cartesian coordinates
  are kept, so its position does not depend on ``earth_model``, and
  ``height`` must not be given. To place a station at known Earth-fixed
  Cartesian coordinates, use ``EarthLocation.from_geocentric(x, y, z)``.
  Coordinates are taken to be in Orekit's ITRF, with no frame or datum
  transformation. Be careful with ``EarthLocation.of_site``; see
  :ref:`astropy-sites`.

A station is immutable and validated when it is created: the name must be a
nonempty string, and ``minimum_elevation`` an angle from -90° to 90° (a plain
number uses the preferred angle unit). The fields are ``location``, ``name``,
``minimum_elevation`` and ``height``.

.. _station-height:

Station height: orthometric or ellipsoidal
------------------------------------------

There are two common ways to give a station's height, and they differ by
tens of meters:

* **Orthometric height** *H* is height above the geoid, the equipotential
  surface that approximates mean sea level. Survey benchmarks, maps,
  observatory listings and "elevation above sea level" are orthometric.
* **Ellipsoidal height** *h* is height above the reference ellipsoid
  (``earth_model``). GNSS receivers report ellipsoidal height, and it is the
  ``altitude`` of :func:`tellurion.lla` everywhere else in Tellurion (see
  :ref:`geodetic-coordinates`).

They are related by *h* = *H* + *N*, where *N* is the geoid height (the
undulation), between about -106 m and +85 m worldwide: for example +46 m at
Greenwich and -22 m at McDonald Observatory.

``Station`` assumes **orthometric** height for an LLA location, because that
is what most published coordinates give. Pass ``height="ellipsoidal"`` when
the height is above the ellipsoid. An orthometric height is converted when
the station is used, on the force environment's ``earth_model``, using
:func:`~tellurion.geoid_height`. You can also compute *N* directly:

.. jupyter-execute::

    point = tell.lla(51.4769*u.deg, -0.0005*u.deg, 46*u.m)
    n = tell.geoid_height(point)              # on IERS 2010
    h = point["altitude"] + n                 # ellipsoidal height
    print(n, h)

``geoid_height`` uses only latitude and longitude, accepts any array shape,
and takes the same ``earth_model`` keyword as the geodetic conversion
functions. The geoid is computed by Orekit from the highest-degree gravity
field in the Orekit data (EIGEN-6S, to degree 240, in the standard data
set), tide-free. It agrees with EGM96 to about 1 m. National vertical datums
such as NAVD88 also differ from a global geoid by up to about 1 m, so
heights are good to roughly a meter; use an ellipsoidal height from GNSS
when better accuracy is needed.

A height error moves the station vertically: for an object 1000 km away,
30 m changes range by up to 30 m and direction by up to about 6 arcseconds.
It is negligible for visibility predictions.

.. _astropy-sites:

Sites from Astropy's registry
-----------------------------

``EarthLocation.of_site(name)`` looks up an observatory in Astropy's site
registry and builds the location with ``EarthLocation.from_geodetic``, which
treats the registry's height as ellipsoidal height on WGS84. Most registry
heights come from the IRAF observatory database and other listings that give
height above sea level, so those sites are placed too low or too high by the
local geoid height, tens of meters. A few entries do give ellipsoidal height.
Each entry's source is in ``location.info.meta["source"]``, but the registry
does not record which kind of height it is, so Tellurion cannot correct it.

For accurate work, take coordinates from an authoritative source and state
the kind of height:

.. jupyter-execute::

    # The registry gives McDonald at 2075 m (IRAF, above sea level) but
    # places it 2075 m above the ellipsoid, about 22 m too high.
    mcdonald = tell.Station(tell.lla(30.6717*u.deg, -104.0217*u.deg, 2075*u.m),
                            "McDonald", height="orthometric")

``of_site`` remains acceptable where tens of meters do not matter, such as
visibility predictions.

Station position and sidereal time
----------------------------------

:func:`~tellurion.site_state` gives the station's position and velocity in
the environment's celestial (inertial) frame at the requested times. The
station is fixed on the Earth, so its inertial position changes as the Earth
rotates and its velocity is the rotation velocity:

.. jupyter-execute::

    times = tell.abstime("2025-01-01T00:00:00") + [0, 10, 20]*u.min
    site = tell.site_state(mcdonald, times, unitlookup=tell.siunits)
    print(site.name)
    print(site.position_vector)
    print(site.velocity_vector)

:func:`~tellurion.siderealtime` gives Greenwich mean sidereal time, or local
mean sidereal time when a station is given. Local sidereal time is Greenwich
sidereal time plus the station's east longitude (negative to the west), as in
Astropy's ``Time.sidereal_time("mean", longitude=...)``:

.. jupyter-execute::

    gst = tell.siderealtime(times)
    lst = tell.siderealtime(times, antenna)
    print(gst)
    print(lst)

Sidereal time depends on UT1, the Earth's rotation angle as a time, which
comes from measured Earth orientation data. Tellurion takes that data from
the files bundled for Orekit, for sidereal time and for every transformation
between Earth-fixed and inertial frames, so they agree with each other and
need no network access. :func:`~tellurion.ut1_utc` gives the UT1 − UTC they
use:

.. jupyter-execute::

    print(tell.ut1_utc(times))

Astropy has its own: ``Time.ut1`` and ``Time.sidereal_time`` download IERS
tables, whose predictions differ slightly from Orekit's for recent and future
dates (0.32″ in sidereal time on 2026-12-23, 4.8″ by 2028). To make Astropy
agree with Tellurion, :func:`~tellurion.with_ut1` returns a copy of a time
with Tellurion's UT1 − UTC set on it, and needs no download:

.. jupyter-execute::

    bridged = tell.with_ut1(times)
    print(bridged.ut1.iso)
    print(bridged.sidereal_time("mean", "greenwich"))  # equal to gst

Orekit's Earth orientation data runs from 1973 to about a year after the
Orekit data was taken. Outside it, Orekit takes UT1 − UTC as 0, which can be
off by up to 0.9 s (14″ in sidereal time), and ``ut1_utc`` and ``with_ut1``
warn. Newer data extends it: see :ref:`orekit-data`.

Observations
------------

An **observation** is what a station measures of a satellite at one time. It
may contain any subset of:

* **Azimuth** (``azim``): angle around the local horizon, measured clockwise
  from north.
* **Elevation** (``elev``): angle above the local horizon. Negative
  elevations are allowed.
* **Range** (``range``): straight-line distance from the station to the
  object.
* **Range rate** (``rangerate``): rate of change of range, positive when the
  object is moving away (increasing range).

These are instantaneous geometric quantities: they do not include light
time, atmospheric refraction, or a visibility/occultation test. A range rate
is only the line-of-sight component of relative velocity; it is not a full
velocity vector.

The class :class:`tellurion.od.Measurements` holds them, for one time or many
and from one station or several. ``obs`` is the values, as a structured
quantity, and ``time`` and ``station`` say when and where each was made. Leave
out what wasn't measured:

.. jupyter-execute::

    from tellurion import od

    epoch = tell.abstime("2025-01-01T00:00:00")
    measured = od.Measurements(epoch, antenna, azim=255*u.deg, elev=80*u.deg,
                               range=1455*u.km)

    # A range-rate-only Doppler measurement.
    doppler = od.Measurements(epoch, antenna, rangerate=-320*u.m/u.s)
    print(measured.obs)
    print(doppler.obs)

See :ref:`od-measurements` for its uncertainties, tables and passes, and
:ref:`od` for finding an orbit from measurements.

Observation to position
~~~~~~~~~~~~~~~~~~~~~~~

:func:`~tellurion.observation_to_position` requires azimuth, elevation and
range. It returns a :class:`~tellurion.PositionT` with the position at each
sighting, tagged with the environment's celestial frame, in preferred position
units by default (``unitlookup=tell.siunits`` requests meters). Any range rate
is ignored, because a line-of-sight rate does not determine the full velocity:

.. jupyter-execute::

    position = tell.observation_to_position(measured)
    print(position.frame)
    print(position.position_vector)

State to observation
~~~~~~~~~~~~~~~~~~~~

:func:`~tellurion.state_to_observation` computes what a station sees of a
scalar or series :class:`~tellurion.PositionT` or
:class:`~tellurion.PositionVelocityT`. Azimuth, elevation and range are
computed for either; if velocity is present, range rate is also computed,
accounting for the station's motion with the rotating Earth:

.. jupyter-execute::

    pvt = tell.pvtcart([7000, 0, 0, 0, 7.5, 0], epoch,
                       frame=tell.FrameDescriptor("Earth", "EME2000"))
    computed = tell.state_to_observation(pvt, antenna)
    print(computed.obs["range"], computed.obs["rangerate"])

The result is :class:`~tellurion.od.Measurements` too, with a row for each
state in time order. A single state gives one row, so each value is an array
of one; ``computed.obs["range"][0]`` is the number itself.

The state's frame descriptor is resolved and used, so an inertial,
barycentric, lunar or :ref:`Earth-fixed <earth-fixed-frame>` state all give
the same observation. An untagged state is assumed to be in the
environment's celestial frame; tag states explicitly if they use another
frame. Unsupported frame descriptors raise an error.

This is geometric range rate, not a modeled Doppler frequency.

.. _station-frame:

The station's frame
~~~~~~~~~~~~~~~~~~~

A station measures in its own frame: east and north along the horizon, and
the zenith, perpendicular to the Earth's ellipsoid. ``station.frame`` is that
frame's :class:`~tellurion.FrameDescriptor`, of kind
``FrameKind.TOPOCENTRIC``, and a state can be transformed to it like any
other frame. Its Cartesian coordinates are then east, north and up from the
station, and its spherical coordinates are ``azim``, ``elev`` and ``range``:
the azimuth is clockwise from north, so it is 90° minus the spherical
longitude, which is measured from east toward north. These are the
definitions :func:`~tellurion.state_to_observation` and
:func:`~tellurion.observation_to_position` use:

.. jupyter-execute::

    local = pvt.transform_to(antenna.frame)
    print(local.position_vector)  # east, north, up
    print(local.spherical)

With velocity, the spherical coordinates include the azimuth and elevation
rates, ``azim_r`` and ``elev_r``, as well as the range rate, ``range_r``;
the rates of a telescope's slew. A state saved to HDF5 in a station's frame
keeps the station and its Earth model, so it can be transformed again once
loaded.

A station given by latitude, longitude and altitude is placed on an Earth
model (see :ref:`earth-model`). ``station.frame`` places it on the default,
IERS 2010; ``station.frame_on(model)`` places it on another, given by name
or by a force environment, as :func:`~tellurion.state_to_observation` does
with the same force environment. The descriptor records the model:

.. jupyter-execute::

    wgs84 = tell.ForceEnvironment(earth_model="wgs84")
    on_wgs84 = pvt.transform_to(antenna.frame_on(wgs84))
    print(on_wgs84.frame.earth_model)
    observed = tell.state_to_observation(pvt, antenna, forceenv=wgs84)
    print(on_wgs84.spherical["range"] - observed.obs["range"])
    print(np.linalg.norm(on_wgs84.position_vector - local.position_vector).to(u.m))

On WGS84 the station's origin moves by a few tenths of a meter; its axes
don't, since its geodetic latitude and longitude are the same.

.. _station-visibility:

Visibility events
-----------------

Pass a sequence of stations in ``events["visibility"]`` to detect when a
propagated satellite rises above or sets below each station's
``minimum_elevation``. Station names must be unique. Here a low orbit is
propagated for a day:

.. jupyter-execute::

    initial_state = tell.sample_orbit("leo1").pvt()
    day = np.arange(0, 1440, 10) * u.min
    events = {
        "altitude": 125*u.km,
        "eclipse": [],
        "visibility": [mcdonald, antenna],
    }
    result = tell.propagate(initial_state, day, events=events,
                            propagator="numerical", output="pvt")
    print(result.events["visibility"]["McDonald"])

Transition records are keyed by station name, and samples carry a
``"<name> visibility"`` label. See :ref:`event` for event behavior, and
:ref:`pass-sampling` for more samples during passes.

API Reference
-------------

.. autoclass:: tellurion.Station

.. autofunction:: tellurion.geoid_height

.. autofunction:: tellurion.site_state

.. autofunction:: tellurion.siderealtime

.. autofunction:: tellurion.ut1_utc

.. autofunction:: tellurion.with_ut1

.. autofunction:: tellurion.state_to_observation

.. autofunction:: tellurion.observation_to_position
