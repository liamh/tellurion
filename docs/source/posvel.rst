.. _posvel:

*******************************************************
Position, Velocity, and Time
*******************************************************

Introduction
============

Tellurion (typically imported as ``import tellurion as tell``) provides classes for representing satellite
orbital states with position, velocity, and time information. It supports:

* Conversion on demand between Cartesian and spherical coordinate systems
* Efficient handling of single epochs or time series (ephemerides)
* Storage of discrete states and events

Getting Started
===============

Basic Usage
-----------

Creating a position-velocity state from Cartesian coordinates:

.. jupyter-execute::

    import astropy.units as u
    import numpy as np
    import tellurion as tell

    # Single satellite state (position and velocity in km, km/s)
    state = np.array([
        5740.1326835,  3314.06715,  0.0,       # position
        -2.7508268,    4.7645718,   5.5016537  # velocity
    ])
    time = tell.abstime('2025-01-01T00:00:00')

    # Create position-velocity-time object
    pvt = tell.pvtcart(state, time)
    print(pvt.cartesian)
    print(pvt.time)

Times can be in any Astropy time scale (UTC, TT, TDB, TAI, ...): a state
keeps the scale it was given, and Tellurion passes the instant to Orekit
to the nanosecond, whatever the scale. Strings, naive
``datetime`` and ``numpy.datetime64`` values given to
:func:`tellurion.abstime` are read as UTC; a timezone-aware ``datetime`` is
converted to UTC.

Working with Multiple Epochs
-----------------------------

Create an ephemeris from multiple states:

.. jupyter-execute::

    # Array with time as last column (7 columns total)
    states = np.array([
        [5740.1326835,  3314.06715,  0., -2.7508268, 4.7645718, 5.5016537, 60676.0],
        [4581.8158086,  4512.2631753, 1616.8266336, -4.891449, 3.1415916, 5.1664227, 60676.0035],
        [2865.4996272,  5161.0453831, 3036.8465974, -6.4323867, 1.1404153, 4.203822, 60676.0069],
    ])

    # Time is extracted as modified Julian date from the last column
    pvt = tell.pvtcart(states, None)

    # Create AstroPy TimeSeries
    ephemeris = pvt.ephemeris()
    print(ephemeris)

    # Create ephemeris in spherical coordinates
    print(pvt.ephemeris(coordinate_type='spherical'))

Position-Only Objects
---------------------

For position without velocity information:

.. jupyter-execute::

    # Just position (3 elements)
    position = np.array([5740.1326835, 3314.06715, 0.0]) * u.km
    time = tell.abstime('2025-01-01T00:00:00')

    pt = tell.pvtcart(position, time)
    print(pt.position_vector)


.. _posvel-frames:

Frame Metadata
--------------

State objects can carry a typed :class:`~tellurion.FrameDescriptor` describing
the coordinate origin and axis convention. This metadata does not resolve an
Orekit frame or perform a coordinate transformation; it makes the state
coordinates explicit for later operations. Existing states default to
``frame=None`` to preserve existing behavior:

.. jupyter-execute::

    earth_eme2000 = tell.FrameDescriptor(
        origin="Earth",
        axes="EME2000",
        kind=tell.FrameKind.INERTIAL,
    )
    barycentric_icrf = tell.FrameDescriptor(
        origin="Solar System Barycenter",
        axes="ICRF",
        kind=tell.FrameKind.INERTIAL,
    )
    pvt = tell.pvtcart(state, time, frame=earth_eme2000)
    pvt.frame

Local orbital frames can record their frame kind and, when available, a
reference identifier:

.. jupyter-execute::

    lvlh_frame = tell.FrameDescriptor(
        origin="reference spacecraft",
        axes="LVLH",
        kind=tell.FrameKind.LOCAL_ORBITAL,
        reference="chief-1",
    )

The reference identifier is descriptive metadata, not the reference
spacecraft trajectory; transformations to or from a local orbital frame
still require that reference state.

.. _oem-files:

Reading CCSDS OEM files
-----------------------

The optional ``oem`` dependency reads CCSDS Orbital Ephemeris Message files
in KVN or XML format. Install it with ``pip install "tellurion[oem]"``; the
dependency is imported only when :func:`tellurion.oempvt` is called. OEM
segment ``CENTER_NAME`` and ``REF_FRAME`` metadata become the PVT's frame
descriptor. OEM state units (km and km/s) are retained. Epochs keep the
file's ``TIME_SYSTEM`` (UTC, TT, TDB, TAI, ...); GPS epochs are converted to
TAI, and a time system Astropy doesn't have, such as MET, raises
``ValueError``. For example, ``oem_path`` here is the Artemis II Orion
trajectory used in the :doc:`tutorials/multibody` tutorial, recorded from
JPL Horizons by the query in :ref:`horizons-queries`:

.. jupyter-execute::
   :hide-code:

    from pathlib import Path

    # The docs are built from the repository root or from docs/
    oem_path = next(
        path
        for path in (
            Path(base) / "tutorials/data/artemis2_orion.oem"
            for base in (".", "source", "docs/source")
        )
        if path.exists()
    )

.. jupyter-execute::

    orion = tell.oempvt(oem_path)
    print(orion.frame)
    print(orion.time[[0, -1]].iso)

If consecutive OEM segments change frame, the reader returns a tuple of PVTs,
one per contiguous frame run. This keeps states in unlike frames separate.
Known origins and axes are classified; unknown values are retained in a
custom frame descriptor, so reading does not depend on Orekit supporting that
frame. An unknown descriptor cannot necessarily be transformed by
:meth:`~tellurion.PositionBase.transform_to`.

.. _horizons-queries:

Querying JPL Horizons
---------------------

The optional Astroquery dependency can fetch geometric state vectors directly
from JPL Horizons. Install it with ``pip install "tellurion[horizons]"``.
The returned PVT uses km and km/s, and its ``frame`` records the requested
center and reference plane. Horizons vector epochs are TDB; ``start_time`` and ``stop_time`` accept
anything :func:`tellurion.abstime` does and are sent as ISO 8601 TDB, and the
returned times display in ISO 8601. Epochs are read from Horizons' calendar
dates (printed to 0.1 ms), so regular steps come out exact. This needs
network access, so it isn't run here:

.. not run: queries JPL Horizons, which needs network access

.. code-block:: python

    pvt = tell.horizons(
        target_id="-1024",
        center="@399",
        start_time="2026-04-02T02:00:00",
        stop_time="2026-04-05",
        step="10m",
        refplane="earth",
    )
    print(pvt.frame)

``refplane`` can be ``"earth"``, ``"ecliptic"``, or ``"body"``; its default
is ``"earth"``. ``center="@399"`` identifies Earth, and ``center="@301"``
identifies the Moon. The query uses geometric (uncorrected) vectors, suitable
for representing the target's state rather than an apparent observation.
An Earth-centered vector with ``refplane="earth"`` is tagged Earth/GCRF:
its origin is Earth and its axes are ICRF-aligned.

Orekit Frame Resolution and Transformation
------------------------------------------

Tellurion resolves Earth-centered GCRF and EME2000, the Earth-fixed ITRF,
solar-system-barycentric ICRF, and the Moon-centered frames below. It also
resolves the Earth-centered TEME, true-of-date ``TOD`` and mean-of-date ``MOD``
frames (IERS 2010 conventions), which OEM files and SGP4 users may need. A PVT
with a supported descriptor can be transformed at its epoch, including the frame-origin translation, axis
rotation, and their contributions to velocity. In Orekit, GCRF and ICRF have aligned axes but
different origins; GCRF and EME2000 share Earth's center but differ by a
small frame-bias rotation. Merely changing a descriptor does not transform
coordinates:

.. jupyter-execute::

    earth_eme2000 = tell.FrameDescriptor("Earth", "EME2000")
    barycentric_icrf = tell.FrameDescriptor(
        "Solar System Barycenter",
        "ICRF",
    )
    earth_state = tell.pvtcart(state, time, frame=earth_eme2000)
    barycentric_state = earth_state.transform_to(barycentric_icrf)
    earth_state_again = barycentric_state.transform_to(earth_eme2000)
    print(barycentric_state.position_vector.to(u.au))
    print(earth_state_again.position_vector - earth_state.position_vector)

A ``PositionT`` has the same method, which returns a position without
inventing a velocity. For a ``PositionVelocityT``, the full state is
transformed.

.. _earth-fixed-frame:

The Earth-fixed (ECEF) frame rotates with the Earth:

.. jupyter-execute::

    itrf = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)
    earth_fixed_state = earth_state.transform_to(itrf)
    print(earth_fixed_state.velocity_vector)

It resolves to Orekit's ITRF under IERS 2010 conventions, the same
terrestrial frame used by the force environment's Earth model. ``"ITRS"`` is
accepted as an alias. A named realization, such as ``"ITRF2014"`` or
``"ITRF-93"`` from an OEM ``REF_FRAME``, resolves to Orekit's frame for that
realization. Realizations differ by up to a few decimeters: in 2026, ITRF-93
is about 13 cm from the default ITRF. The ``BODY_FIXED`` kind is required;
an ``ITRF`` descriptor of another kind is rejected. A velocity transformed to
ITRF is
relative to the rotating Earth, so it differs from the inertial velocity even
for the same position. See :ref:`prop-earth-fixed` for propagated
trajectories and ground tracks.

The Moon-centered frames are:

.. jupyter-execute::

    moon_icrf = tell.FrameDescriptor("Moon", "ICRF")
    moon_equator = tell.FrameDescriptor(
        "Moon", "OREKIT_MOON_EQUATOR", tell.FrameKind.CUSTOM)
    moon_fixed = tell.FrameDescriptor(
        "Moon", "IAU_MOON", tell.FrameKind.BODY_FIXED)
    lunar_state = barycentric_state.transform_to(moon_equator)
    print(np.linalg.norm(lunar_state.position_vector).to(u.km))  # Earth-Moon distance

``moon_icrf`` has fixed ICRF-aligned axes and a translating lunar origin.
``moon_equator`` is Orekit's Moon/inertial frame: its Z axis follows the
IAU lunar pole, and X follows the normalized cross product of the ICRF Z
axis and that pole. ICRF Z is close to, but differs by frame bias from, the
Earth mean pole of J2000 used in the JPL IAU-node-of-epoch definition; neither
is the instantaneous terrestrial rotation axis.
The lunar pole and node vary with time, including the approximately 18.6-year
term, so this frame is not strictly inertial even though Orekit labels it
pseudo-inertial. ``CUSTOM`` makes that distinction explicit. ``moon_fixed``
is Orekit's IAU Moon body-oriented frame. Its orientation is not necessarily
the principal-axis or mean-Earth frame of a particular gravity dataset.
Moon-centered Horizons states with ``refplane="earth"`` have the equivalent
``ICRF/Earth-equator`` descriptor and resolve to ``moon_icrf``.

``FrameDescriptor("Sun", "ICRF")`` is the Sun-centered frame with ICRF axes.
The origin of a body-centered frame is the body itself, so a zero position
in it is the body's center: seen from a ground station with
:func:`~tellurion.state_to_observation`, that gives the azimuth, elevation
and distance of the Sun or the Moon, as the sky tracks' ``sun=`` and
``moon=`` do (see :ref:`plot-sky-bodies`).

Use :func:`~tellurion.resolve_orekit_frame` to resolve a descriptor directly.
Unsupported origins, axes and frame kinds are rejected rather than inferred.
States that Tellurion computes with Orekit, such as propagated, relative,
Lambert and station states, are tagged with the frame they were computed in.
Orekit ephemerides are required for Sun- and Moon-origin transformations. Frame
support does not yet enable lunar central-body propagation or lunar orbital
element conversion; Earth-orbit helpers reject states with mismatched frames.

Coordinate Systems
==================

The module supports automatic conversion between Cartesian and spherical
coordinates. Conversions are performed lazily - only when accessed.

.. _geodetic-coordinates:

Geodetic Coordinates
--------------------

Geodetic latitude, longitude and altitude (LLA) are another way to write an
Earth-fixed (ITRF) position, relative to a reference ellipsoid. They apply
equally to a satellite (see :ref:`prop-earth-fixed`) and to a ground
station (see :ref:`ground-stations`).

:func:`tellurion.lla` creates a structured quantity containing geodetic
``latitude``, ``longitude`` and ``altitude`` (height above the ellipsoid).
It is not a spherical radius or height above mean sea level (orthometric
height). A :class:`~tellurion.Station` reads the ``altitude`` field as
orthometric height by default; see :ref:`station-height` and
:func:`tellurion.geoid_height` for converting between the two. Values must
have angular and length units and may be scalars or broadcastable arrays.
The quantity has no frame, epoch or ellipsoid of its own.

Geodetic ``latitude`` and ``longitude`` are not the same as the spherical
angles ``lat`` and ``lon`` of an Earth-fixed state's ``.spherical``
coordinates. Those are geocentric, measured from the Earth's center; geodetic
latitude is the angle of the ellipsoid normal, and differs from geocentric
latitude by up to 0.19° at mid-latitudes. The longer names are reserved for
geodetic coordinates. See :ref:`spherical-coordinates`.

:func:`tellurion.geodetic_to_earth_fixed` and
:func:`tellurion.earth_fixed_to_geodetic` convert between LLA and Earth-fixed
Cartesian coordinates:

.. jupyter-execute::

    coordinates = tell.lla(38*u.deg, -77*u.deg, 13*u.m)
    xyz = tell.geodetic_to_earth_fixed(coordinates, earth_model="wgs84")
    recovered = tell.earth_fixed_to_geodetic(xyz, earth_model="wgs84")
    print(xyz)
    print(recovered)

``earth_fixed_to_geodetic`` also accepts a ``PositionT`` or
``PositionVelocityT``, scalar or series. A state tagged with the
:ref:`Earth-fixed frame <earth-fixed-frame>` is converted directly; a state
in any other supported frame (EME2000, GCRF, barycentric or lunar) is first
transformed to ITRF at its own epochs, which uses Orekit. An untagged state
is rejected, because its frame is unknown. A raw length Quantity of shape
``(..., 3)`` is taken to be Earth-fixed already; it cannot be transformed,
having no frame or epoch. No datum transformation is performed.

The ``earth_model`` keyword names the reference ellipsoid, ``"iers2010"``
(default) or ``"wgs84"``, exactly as for ``ForceEnvironment``; see
:ref:`earth-model`. It is not taken from a force environment or inferred
from the position or its frame, so to match a propagation that used a
non-default model, pass ``earth_model=env.earth_model``. The same point has
different geodetic coordinates on different ellipsoids. ERFA performs the
ellipsoid conversion, using the same equatorial radius and flattening as
Tellurion's Orekit Earth model; the Orekit JVM is started only to transform
a state that is not already Earth-fixed.

.. autofunction:: tellurion.lla

.. autofunction:: tellurion.geodetic_to_earth_fixed

.. autofunction:: tellurion.earth_fixed_to_geodetic

Cartesian Coordinates
---------------------

Position: :math:`(x, y, z)` in meters

Velocity: :math:`(v_x, v_y, v_z)` in meters/second

.. _spherical-coordinates:

Spherical Coordinates
---------------------

``state.spherical`` gives a state's position as two angles and a distance in
its own frame, and for a ``PositionVelocityT`` also their time derivatives.
It is a coordinate representation only: no frame is changed or inferred. The
angles' names depend on the kind of frame the state is tagged with, because
right ascension and declination only make sense in an inertial frame:

.. list-table::
   :header-rows: 1
   :widths: 30 25 45

   * - Frame
     - Angle fields
     - Meaning
   * - Inertial (EME2000, GCRF, ICRF), or untagged
     - ``rtasc``, ``decl``
     - Right ascension :math:`\alpha` and declination :math:`\delta`
   * - Earth-fixed (ITRF), local orbital (LVLH, NTW), custom
     - ``lon``, ``lat``
     - Spherical longitude and latitude, measured from the frame's origin
   * - A station's topocentric frame, ``station.frame`` or ``station.frame_on(...)``
     - ``azim``, ``elev``
     - Azimuth, clockwise from north, and elevation above the horizon, as
       the station measures them (see :ref:`station-frame`)

The distance is ``distance`` (:math:`r`), except in a station's frame, where
it is the range, ``range``. With velocity, the time derivatives add the
suffix ``_r``: ``rtasc_r``, ``decl_r`` and ``distance_r`` in an inertial
frame, ``azim_r``, ``elev_r`` and ``range_r`` in a station's frame, or
``lon_r``, ``lat_r`` and ``distance_r`` otherwise.
The angular rates are rates of change of the angles, not velocity components;
``distance_r`` is the radial speed. :func:`tellurion.spherical_angle_names`
returns the angle names for a frame.

.. important::
   In the Earth-fixed frame, ``lon`` and ``lat`` are **geocentric** spherical
   angles, measured at the Earth's center. They are not the geodetic
   ``longitude`` and ``latitude`` given by :func:`tellurion.lla` and
   :func:`tellurion.earth_fixed_to_geodetic`, which are measured from the
   reference ellipsoid (geodetic latitude is the angle of the ellipsoid normal,
   and differs from geocentric latitude by up to 0.19° at mid-latitudes). The
   short names are always spherical and the long names always geodetic. See
   :ref:`geodetic-coordinates`.

Angles are returned in degrees, with ``rtasc``/``lon``/``azim`` in [0°, 360°) and
``decl``/``lat``/``elev`` in [−90°, 90°]; distance in km; angular rates in rad/s; and
radial speed in km/s (see :ref:`units`). A state can also be created from
spherical coordinates in any units, and its ``.cartesian`` is computed when
first used:

.. jupyter-execute::

    pvt = tell.pvtcart(states, None)          # untagged: rtasc, decl
    sph = pvt.spherical
    print(sph.dtype.names)
    same = tell.PositionVelocityT(time=pvt.time, spherical=sph)
    print(same.position_vector - pvt.position_vector)   # agrees with pvt

The field names given must suit the frame passed with them, or
:class:`ValueError` is raised. If a state's ``frame`` is changed afterwards,
``.spherical`` is recomputed with the new names. At zero distance the angles
are zero, and at the poles longitude and its rate are undefined; positions
there still convert correctly.

.. autofunction:: tellurion.spherical_angle_names

.. _ephemeris:

Ephemeris
=========

Creating Time Series
--------------------

Convert position-velocity states to :class:`~astropy.timeseries.TimeSeries`:

.. jupyter-execute::

    pvt = tell.pvtcart(states, None)
    ts = pvt.ephemeris()

    # Access columns
    print(ts['position'])
    print(ts['velocity'])
    print(ts['elapsed'])  # time between steps

Converting Back from TimeSeries
-------------------------------

AstroPy TimeSeries and Table Row objects have a ``.pvt()`` method added:

.. jupyter-execute::

    # From TimeSeries
    pvt = ts.pvt()

    # From a single row
    single_state = ts[0].pvt()
    print(single_state.time)

An ephemeris table records the states' frame descriptor in
``ts.meta["frame"]`` (``None`` for untagged states), and ``.pvt()`` on the
table, a row or a slice tags the states with it. The frame survives copying,
slicing, :func:`~tellurion.fromtime` and HDF5 saving. A table built by hand,
without that entry, gives untagged states.

.. note::
   The ``.pvt()`` method is automatically added to :class:`~astropy.timeseries.TimeSeries`
   and :class:`~astropy.table.Row` objects when this module is imported.

Manipulating Ephemerides
=========================

Indexing and Slicing
--------------------

Access individual epochs or ranges:

.. jupyter-execute::

    pvt = tell.pvtcart(states, None)

    # Get first epoch
    first = pvt[0]

    # Get subset
    subset = pvt[1:3]

    # Iterate over epochs
    for epoch in pvt:
        print(epoch.time, epoch.position_vector)

Concatenation and Merging
--------------------------

Combine data from multiple sources:

.. jupyter-execute::

    pvt1 = tell.pvtcart(states[:2], None)
    pvt2 = tell.pvtcart(states[2:], None)

    # Merge and sort by time (returns new object)
    pvt_combined = pvt2.merge(pvt1)
    print(pvt_combined.time.iso)

    # Concatenate (in-place: pvt1 now has all three states)
    pvt1.concatenate(pvt2)
    print(len(pvt1))

All the objects must be of the same type and frame, and either all have
times or none do.

Time Ordering
-------------

Sort ephemerides by time:

.. jupyter-execute::

    # If data is out of order
    pvt_ordered = pvt[::-1].timeorder()
    print(pvt_ordered.time.iso)

The sort is stable: states with equal times keep their order.

Times and states
----------------

A single state has a scalar time, and a series has one time per state.
Anything else, such as two times for three states, raises ``ValueError``.
A state may also have no time (``time=None``); its length and indexing then
come from the coordinates.

.. _aux-attributes:

Auxiliary attributes
--------------------

``aux`` holds discrete attributes of each state, such as the event labels
added by propagation (see :ref:`event`). It is a dict. For a series,
each value is a NumPy array with one entry per state, indexed like ``time``.
For a single state, each value is one entry. Here an orbit is sampled every
5 minutes, labeled sunlit (``'s'``) or in the Earth's umbra (``'u'``):

.. jupyter-execute::

    initial = tell.sample_orbit("leo1").pvt()
    times = np.arange(0, 100, 5) * u.min
    sampled = tell.propagate(initial, times, events={"eclipse": [True, True]},
                             output="pvt").pvt()
    print(sampled.aux["eclipse"])
    print(sampled[0].aux["eclipse"])
    print(sampled[10:14].aux["eclipse"])

Slicing, sorting and concatenation keep each label with its state. When
concatenated objects don't all have a key, the missing entries are empty
strings. Assigning a dict to ``aux`` checks that each value has one entry per
state. A string is rejected for a series: in Tellurion 0.1, labels were stored
as one space-separated string, so code that called
``aux["eclipse"].split()`` should drop the ``.split()``.

Comparing states
----------------

``==`` compares type, times, frame, coordinates (exactly, in SI units) and
``aux``, and returns a single ``True`` or ``False``, for a single state or a
series. ``pvt == pvt.copy()`` is ``True``. A cached spherical form is not
compared. State objects are mutable, so they are not hashable, and can't be
used as set members or dict keys.

Array Conversion
================

Convert to/from numpy arrays. ``to_array`` and ``pvtcart`` have matching
defaults (km, km/s, and the time as a UTC MJD), so an array reads back
unchanged:

.. jupyter-execute::

    arr = pvt.to_array()
    # Shape: (N, 7) for position+velocity+time
    # Or: (N, 4) for position+time only
    pvt_new = tell.pvtcart(arr, None)
    print(arr.shape, pvt_new == pvt)

The array records neither its units nor its time scale. To use others,
pass the same choices both ways:

.. jupyter-execute::

    arr = pvt.to_array(specunits=tell.siunits, time_scale="tt")   # m, m/s, TT
    pvt_new = tell.pvtcart(arr, None, tell.siunits, time_scale="tt")
    print(arr[0, :3])

The frame and auxiliary attributes are not stored in the array.

Example creating and plotting states
====================================

Here's a complete example. The states are written in SI units, meters,
meters per second and MJD, so ``tell.siunits`` tells
:func:`~tellurion.pvtcart` how to read them. The ``frame`` says which axes
the coordinates are in, which the plots below need to place the orbit over
the Earth:

.. jupyter-execute::

   import numpy as np
   import tellurion as tell

   # Satellite states every 5 minutes (m, m/s, MJD)
   states = np.array([
   [ 5740132.683490001, 3314067.150000001, -0.00000000000000006, -2750.8268400000006, 4764.5718400000005, 5501.65367,60676.],
   [ 4581815.808644368, 4512263.175312268, 1616826.6335879106, -4891.448994499806, 3141.5916389405356, 5166.42266339148, 60676.00347222222],
   [2865499.6272814395, 5161045.383338191, 3036846.5975316903, -6432.386721312811, 1140.4152994517522, 4203.821979628461, 60676.006944444445],
   [801265.5187653155, 5183536.728599629, 4088441.727847057, -7187.958175211956, -990.1159838616379, 2736.5134920974733, 60676.010416666664],
   [-1359960.4135635518, 4580209.016108771, 4646557.568026169, -7074.061713322592, -2989.0709516174024, 948.4194785742409, 60676.01388888889],
   [-3358332.595079403, 3427320.100387147, 4647312.570028321, -6115.173293799234, -4617.482819579691, -941.2707761186798, 60676.01736111111],
   [-4956791.987465892, 1865868.195098941, 4094285.2496156073, -4436.283288001326, -5686.778784978363, -2706.753248705289, 60676.020833333336],
   [-5968503.629846354, 83291.80410506866, 3056384.6323205107, -2243.2158883647585, -6078.38415773859, -4142.427149176573, 60676.024305555555],
   [-6277207.5983626675, -1709253.2344388508, 1658347.07617787, 204.18625334403907, -5753.6241756393, -5084.877825127871, 60676.02777777778],
   [-5848976.973401382, -3301215.6218875158, 65551.89475956949, 2621.9402363866434, -4754.696328239233, -5428.6579241542595, 60676.03125],
   [-4734934.458538764, -4506102.994398553, -1534932.4355012353, 4731.935802527101, -3198.1666168630736, -5135.66143551345, 60676.03472222222],
   [-3065182.5418139943, -5182038.022544307, -2955185.2991340104, 6290.263959665059, -1262.3432189745145, -4238.353274531796, 60676.038194444445],
   [-1034645.9485367368, -5247728.383318046, -4027343.1166760908, 7112.606686790984, 830.5532761846525, -2837.0231062026755, 60676.041666666664]])

   # Create position-velocity-time object
   pvt = tell.pvtcart(states, None, tell.siunits,
                      frame=tell.FrameDescriptor("Earth", "EME2000"))

A series of states has Tellurion's plots as methods of its ``plot``
attribute; the :ref:`plotting section <plotting>` of this guide describes
them all. They need the ``plot`` extra, installed with
``pip install "tellurion[plot]"``. Here is the orbit in 3D, which you can
turn with the mouse and zoom with the scroll wheel:

.. jupyter-execute::
   :hide-code:

   import plotly.io as pio
   pio.renderers.default = "notebook_connected"

.. jupyter-execute::

   fig = pvt.plot.orbit3d(name="satellite")
   fig

The same states give the ground track, with a circle at the first state and
a square at the last:

.. jupyter-execute::

   ax = pvt.plot.groundtrack()

The plots join the states with straight lines, so five minutes apart they
show corners. To draw a smooth curve, use states closer together, for
example by propagating the first one (see :doc:`prop`):

.. jupyter-execute::

   import astropy.units as u

   smooth = tell.propagate(pvt[0], np.arange(0, 61)*u.min,
                           propagator="keplerian", output="pvt")
   ax = smooth.plot.groundtrack()

See :ref:`plotting` for more: orbital elements over time, passes over a
ground station, and animations.

.. _posvel-relative-frames:

Relative Frames
===============

Tellurion provides relative-state transforms between two spacecraft
states using local orbital frames. There are two common ways of
defining frames; both define the third axis to be the direction of
angular momentum of the orbit. They differ in how the axis in the
orbital plane are defined. In the local-vertical, local-horizontal
(LVLH, or RSW) frame, the first axis aligns with the radial vector of
the reference satellite, and the second is in the general direction of
motion, or "along-track". In the NTW frame, the second axis is
tangential to motion of the reference satellite, in the velocity
vector direction. The terminology "RSW" and "NTW" used comes from
Vallado's "Fundamentals of Astrodynamics and Applications" (Orekit
uses different terms).

The forward functions convert two interial states, or time series of
inertial states, the secondary and primary (or reference) to a (time
series) of relative states of the secondary to the primary.

* :func:`tellurion.lvlh` — LVLH/RSW relative frame
* :func:`tellurion.ntw` — NTW relative frame

The inverse functions convert the relative state(s) and the reference
state(s) to the inertial state(s) of the secondary. The result is in the
reference's inertial frame and tagged with it; a reference without a
descriptor is in the force environment's frame, EME2000 by default. Each
inverse checks that its input is in its own local axes: passing the output of
:func:`tellurion.ntw` to :func:`tellurion.inv_lvlh`, or an inertial state to
either, raises ``ValueError``.

* :func:`tellurion.inv_lvlh` — inverse LVLH/RSW transform (relative -> inertial)
* :func:`tellurion.inv_ntw` — inverse NTW transform (relative -> inertial)

These functions work with single states or aligned ephemerides: the
secondary and reference must have one state each at the same epochs.
Different lengths or epochs raise ``ValueError``, as does a single
reference state with a series, since the frame moves with the reference.
Propagate the reference to the secondary's times first. The functions have
common arguments.

* ``relsc`` is the secondary state (or series).
* ``refsc`` is the reference or primary inertial state (or series) that
  defines frame origin and orientation.
* ``unitlookup`` controls output units for forward transforms and defaults to
  preferred units (pass ``tell.siunits`` for SI).

LVLH (RSW) frame
----------------

The LVLH frame is centered on the reference spacecraft with three axes,

* **R** — radial, from central body toward the reference spacecraft,
* **S** — along-track, completing the right-handed set,
* **W** — cross-track, along orbital angular momentum.

Use :func:`tellurion.lvlh` for inertial -> LVLH relative coordinates and
:func:`tellurion.inv_lvlh` for LVLH -> inertial reconstruction.

.. jupyter-execute::

    import tellurion as tell

    t0 = tell.abstime('2025-01-01T00:00:00')
    primary = tell.pvtcart([5740.1326835, 3314.06715, 0.0,
                          -2.7508268, 4.7645718, 5.5016537], t0)
    secondary = tell.pvtcart([5739.0, 3315.2, 0.4,
                           -2.75, 4.76, 5.50], t0)

    rel_lvlh = tell.lvlh(secondary, primary)              # preferred units
    rel_lvlh_si = tell.lvlh(secondary, primary, tell.siunits)

    secondary_reconstructed = tell.inv_lvlh(rel_lvlh, primary)
    print(rel_lvlh.position_vector)
    print(secondary_reconstructed.position_vector - secondary.position_vector)

NTW frame
---------

The NTW frame is centered on the reference spacecraft with axes:

* **N** — in the orbital plane, normal to the velocity vector
* **T** — tangential, along the velocity vector (in-track)
* **W** — cross-track, along orbital angular momentum

Use :func:`tellurion.ntw` for inertial -> NTW relative coordinates and
:func:`tellurion.inv_ntw` for NTW -> inertial reconstruction.

.. jupyter-execute::

    import tellurion as tell

    t0 = tell.abstime('2025-01-01T00:00:00')
    primary = tell.pvtcart([5740.1326835, 3314.06715, 0.0,
                          -2.7508268, 4.7645718, 5.5016537], t0)
    secondary = tell.pvtcart([5739.0, 3315.2, 0.4,
                           -2.75, 4.76, 5.50], t0)

    rel_ntw = tell.ntw(secondary, primary, tell.siunits)

    secondary_reconstructed = tell.inv_ntw(rel_ntw, primary)
    print(rel_ntw.position_vector)


API Reference
=============

Classes
-------

.. autoclass:: tellurion.FrameDescriptor
   :members:

.. autoclass:: tellurion.FrameKind
   :members:

.. autoclass:: tellurion.PositionBase
   :members:

.. autoclass:: tellurion.PositionT
   :members:

.. autoclass:: tellurion.PositionVelocityT
   :members:
   :exclude-members: kepler, equinoctial, circular

.. autoclass:: tellurion.PVT
   :members:      

Constructors
------------

.. autofunction:: tellurion.pvtcart

.. autofunction:: tellurion.oempvt

.. autofunction:: tellurion.horizons

.. autofunction:: tellurion.resolve_orekit_frame

Helpers
-------

.. autofunction:: tellurion.abstime

Conversion to elements
----------------------

These instance methods convert the orbital state to one of the element set representations :class:`ElementSetT <tellurion.ElementSetT>`.

* :meth:`tellurion.PositionVelocityT.kepler` converts an orbital state to a
  Keplerian element set.
* :meth:`tellurion.PositionVelocityT.equinoctial` converts an orbital state to
  an equinoctial element set.
* :meth:`tellurion.PositionVelocityT.circular` converts an orbital state to a
  circular element set.

Note that the functions :func:`tellurion.kepler`, :func:`tellurion.equinoctial`, and :func:`tellurion.circular` are used to construct element sets from element dictionaries.

``PositionVelocityT.kepler``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automethod:: tellurion.PositionVelocityT.kepler

``PositionVelocityT.equinoctial``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automethod:: tellurion.PositionVelocityT.equinoctial

``PositionVelocityT.circular``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automethod:: tellurion.PositionVelocityT.circular

.. seealso::
   :ref:`hdf5-serialization` — saving and loading ``PositionVelocityT`` objects.

Conversion of reference frames
------------------------------

.. autofunction:: tellurion.lvlh

.. autofunction:: tellurion.inv_lvlh

.. autofunction:: tellurion.ntw

.. autofunction:: tellurion.inv_ntw
