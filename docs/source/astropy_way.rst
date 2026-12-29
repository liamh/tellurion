.. _astropy-way:

Astropy and Orekit in Tellurion
===============================

Tellurion uses two libraries. **Orekit** computes everything that depends on
the Earth's orientation, ephemerides and frames: propagation, frame
transformations, station positions, observations, sidereal time. **Astropy**
represents times, quantities and tables. That division is deliberate, and
Orekit is the default.

But Tellurion hands you Astropy objects, and Astropy can do some of the same
calculations itself: ``Time.ut1``, ``Time.sidereal_time()``,
``EarthLocation.get_gcrs_posvel()``, ``SkyCoord(...).transform_to(AltAz(...))``.
It uses its own data and models, and gets slightly different answers, with
nothing to say which to trust. This page shows, for each overlap, the
Astropy way, why it differs, and how closely the two agree once Astropy is
given what Orekit uses. The functions are in
:mod:`tellurion.teach.astropy_way`, one of Tellurion's
:ref:`teaching tools <teach>`.

Why Orekit is the default
-------------------------

Every calculation that turns the Earth, from Earth-fixed to inertial frames,
needs measured Earth orientation data: UT1, the Earth's rotation angle as a
time, and polar motion. Each library has its own. Orekit uses the data
bundled with Tellurion, so it needs no network access and every part of
Tellurion rotates the Earth the same way. Astropy downloads IERS tables when
it runs, whose predictions for recent and future dates differ from those
bundled for Orekit: on 2026-12-23, by 0.32″ in sidereal time, and by 4.8″ in
2028, beyond Orekit's tables, where Orekit takes UT1 − UTC as 0 and Astropy
holds its last prediction. At the equator, 0.32″ is 10 m.

The examples below use 2020 and January 2026, which the tables bundled with
Astropy cover, so that Astropy's own way runs without a download.

.. jupyter-execute::

    import astropy.units as u
    import numpy as np
    from astropy.time import Time

    import tellurion as tell
    import tellurion.teach.astropy_way as astropy_way

    times = Time("2020-06-01T03:00:00", scale="utc") + np.arange(4) * 6 * u.hour
    kokee = tell.Station(tell.lla(22.13 * u.deg, -159.67 * u.deg, 1170 * u.m),
                         "Kokee Park")

The Earth orientation bridge
----------------------------

:func:`~tellurion.teach.astropy_way.orekit_earth_orientation` turns Orekit's
Earth orientation data into an Astropy IERS table: daily UT1 − UTC, polar
motion and celestial pole offsets.
:func:`~tellurion.teach.astropy_way.orekit_iers` makes it Astropy's within a
``with`` block, so Astropy rotates the Earth as Tellurion does:

.. jupyter-execute::

    with astropy_way.orekit_iers():
        inside = Time("2020-06-01T00:00:00", scale="utc")
        print(inside.delta_ut1_utc, tell.ut1_utc(inside))

A ``Time`` keeps the UT1 − UTC it first used, so make times inside the
block, or copies; the functions here do. Astropy interpolates the daily
values linearly and Orekit with a cubic, so between days the two differ
slightly, as the comparisons below show.

Each function in :mod:`~tellurion.teach.astropy_way` mirrors a Tellurion
function. By default it works Astropy's way, with Astropy's own data and
conventions; with ``bridged=True``, Astropy is given Orekit's Earth
orientation data and Tellurion's station positions.

Sidereal Time
-------------

:func:`~tellurion.teach.astropy_way.siderealtime` uses
``Time.sidereal_time("mean")``. Sidereal time depends only on UT1, so the
bridge makes the two the same, within the interpolation between days:

.. jupyter-execute::

    def arcsec(a, b):
        return np.abs((a - b).wrap_at(180 * u.deg)).to(u.arcsec).max()

    tellurion_gmst = tell.siderealtime(times)
    print("Astropy's own:", arcsec(astropy_way.siderealtime(times), tellurion_gmst))
    print("bridged:      ", arcsec(astropy_way.siderealtime(times, bridged=True),
                                   tellurion_gmst))

For 2020, Astropy's own tables hold final values, as Orekit's do, so even
the plain difference is small; it grows to tenths of an arcsecond for recent
dates, where the two have different predictions. With a station, the local
sidereal time, Astropy also includes the TIO locator s′, a slow drift of the
Earth's terrestrial origin, about :math:`10^{-5}`\ ″ today.
:func:`tellurion.with_ut1` is a lighter bridge for sidereal time and
``Time.ut1`` alone; see :doc:`observations`.

Station Positions
-----------------

:func:`~tellurion.teach.astropy_way.site_state` uses
``EarthLocation.get_gcrs_posvel``, which rotates a station's Earth-fixed
position into the GCRF. Two things differ from Tellurion's
:func:`~tellurion.site_state`:

- **Where the station is.** Astropy's
  :func:`~tellurion.teach.astropy_way.station_location` places it on the
  WGS84 ellipsoid, taking its altitude as height above the ellipsoid.
  Tellurion places an :func:`~tellurion.lla` station on its Earth model's
  ellipsoid, and by default takes the altitude as height above the geoid,
  "above sea level" (see :func:`~tellurion.geoid_height`).
- **How the Earth is turned:** Astropy's Earth orientation data, or Orekit's.

Tellurion's states are in its celestial frame, EME2000 by default, so
transform them to the GCRF to compare:

.. jupyter-execute::

    gcrf = tell.FrameDescriptor("Earth", "GCRF")
    reference = tell.site_state(kokee, times).transform_to(gcrf)

    def meters(state):
        gaps = state.position_vector - reference.position_vector
        return np.linalg.norm(gaps.to_value(u.m), axis=-1).max()

    plain = astropy_way.site_state(kokee, times)
    bridged = astropy_way.site_state(kokee, times, bridged=True)
    print(f"Astropy's own: {meters(plain):.3f} m")
    print(f"bridged:       {meters(bridged):.3f} m")

The plain difference is almost all where the station is. A station given
by latitude, longitude and altitude has a position only once it is placed
on an ellipsoid, with its altitude read as some kind of height, and here
the two libraries differ in both. Taking one difference at a time, with
:func:`~tellurion.geodetic_to_earth_fixed`:

.. jupyter-execute::

    point = kokee.location
    n = tell.geoid_height(point)
    above_ellipsoid = tell.lla(point["latitude"], point["longitude"],
                               point["altitude"] + n)

    def xyz(coordinates, earth_model):
        return tell.geodetic_to_earth_fixed(coordinates, earth_model=earth_model)

    def apart(a, b):
        return np.linalg.norm((a - b).to_value(u.m))

    tellurion_position = xyz(above_ellipsoid, "iers2010")
    astropy_position = u.Quantity(astropy_way.station_location(kokee).geocentric)
    print(f"geoid height N:            {n:.2f}")
    print(f"height read the other way: "
          f"{apart(xyz(point, 'iers2010'), tellurion_position):.2f} m")
    print(f"WGS84 for IERS 2010:       "
          f"{apart(xyz(point, 'wgs84'), xyz(point, 'iers2010')):.2f} m")
    print(f"both together:             "
          f"{apart(astropy_position, tellurion_position):.2f} m")
    print(f"same ellipsoid and height: "
          f"{apart(astropy_position, xyz(point, 'wgs84')):.1e} m")

The geoid at Kokee Park is about 14 m above the IERS 2010 ellipsoid, and
the WGS84 ellipsoid, 0.4 m larger at the equator, moves the station back
the other way, so the two together come to 13.8 m. On the same ellipsoid,
with the same height, the libraries agree to a nanometer: both use ERFA's
conversion. :func:`~tellurion.teach.astropy_way.station_location` also
takes Astropy's other ellipsoids, ``ellipsoid="GRS80"`` (within 0.1 mm of
WGS84) and ``"WGS72"`` (about 2 m from it here). See :ref:`earth-model`
and :ref:`station-height` for how Tellurion places a station.

Bridged, what's left comes from the libraries' different interpolation of
the daily polar motion: a few millimeters here, and up to several
centimeters at other times (66 mm on 1980-03-01 at 06:00, the largest
measured).

Topocentric Observations
------------------------

:func:`~tellurion.teach.astropy_way.state_to_observation` uses Astropy's
``AltAz`` frame. Tellurion's :func:`~tellurion.state_to_observation` is
geometric: where the satellite is at the time, seen from the station. There
are two ways to get azimuth and elevation in Astropy:

- **Geometric**, the default: take the satellite to the Earth-fixed ITRS,
  subtract the station's position, and turn the difference to azimuth and
  elevation. This is what Astropy's documentation recommends for nearby
  objects.
- **Apparent**, ``apparent=True``: transform the satellite's GCRS position to
  ``AltAz`` directly, as for a star. That applies annual aberration, the
  shift in direction from the Earth's motion around the Sun, up to 20.5″,
  and light deflection by the Sun.

Here is a pass of a satellite in low Earth orbit over Kokee Park, every
20 s, compared with Tellurion in meters at the satellite:

.. jupyter-execute::

    result = tell.propagate(tell.pvt(tell.sample_orbit("leo2")), 110 * u.min,
                            events={"visibility": [kokee]}, mode="ephemeris")
    rise = result.events["visibility"]["Kokee Park"].time[0]
    states = result.trajectory.at(rise + np.arange(0, 400, 20) * u.s).states
    reference = tell.state_to_observation(states, kokee).obs

    def gaps(observation):
        a, rng = observation.obs, reference["range"].to_value(u.m)
        azim = (a["azim"] - reference["azim"] + 180 * u.deg) % (360 * u.deg) - 180 * u.deg
        across = np.hypot((azim * np.cos(reference["elev"])).to_value(u.rad),
                          (a["elev"] - reference["elev"]).to_value(u.rad)) * rng
        along = np.abs(a["range"] - reference["range"]).to_value(u.m)
        return f"across {across.max():8.3f} m, range {along.max():8.3f} m"

    for bridged in (False, True):
        for apparent in (False, True):
            observation = astropy_way.state_to_observation(
                states, kokee, bridged=bridged, apparent=apparent)
            print(f"bridged={bridged!s:5} apparent={apparent!s:5}: {gaps(observation)}")

Geometric, Astropy's own way is off by the station's placement, as for
station positions, and bridged it agrees with Tellurion to about a
centimeter. Apparent, it is hundreds of meters off, bridged or not. Astropy
applies aberration for a star, whose light reaches an Earth moving around
the Sun; but a satellite moves around the Sun with the Earth, so its
direction has no annual aberration. Astropy turns the direction from the
Earth's center by up to 20.5″, and at the satellite's 7000 km from the
center that is about 600 m. What does matter for a satellite is smaller:
in the light's travel time, a few milliseconds, the satellite moves tens of
meters, and neither library includes that here.

:func:`~tellurion.teach.astropy_way.topocentric_radec` gives the
satellite's right ascension and declination seen from the station, in the
GCRS's axes, the same two ways. Tellurion's geometric equivalent is the
difference of the two states:

.. jupyter-execute::

    gcrf_states = states.transform_to(gcrf)
    relative = (gcrf_states.position_vector
                - tell.site_state(kokee, states.time).transform_to(gcrf).position_vector)

    for apparent in (False, True):
        sky = astropy_way.topocentric_radec(states, kokee, bridged=True,
                                            apparent=apparent)
        xyz = np.moveaxis(sky.cartesian.xyz, 0, -1)
        gap = np.linalg.norm((xyz - relative).to_value(u.m), axis=-1).max()
        print(f"apparent={apparent!s:5}: {gap:.3f} m")

The Sun, Moon and Planets
-------------------------

Orekit takes the positions of the Sun, the Moon and the planets from JPL's
DE440 ephemeris, bundled with Tellurion, for eclipses, third-body gravity
and multibody propagation.
:func:`~tellurion.teach.astropy_way.orekit_body_position` gives Orekit's
position of a body from the Earth's center, in the GCRF. For the Sun and the
Moon, it is also where Tellurion's Sun- and Moon-centered frames put their
origins.

:func:`~tellurion.teach.astropy_way.body_position` is Astropy's. Two things
differ:

- **Apparent or geometric.** Astropy's ``get_body``, the default here, gives
  the body as seen from the Earth's center: where it was when the light
  left it, shifted by aberration, from the Earth's motion. Orekit gives the
  geometric position, where the body is. ``apparent=False`` gives Astropy's
  geometric position. The light's travel time changes the body's distance
  as well as its direction, so the comparison below gives the two
  separately.
- **The ephemeris.** Without extra packages or downloads, Astropy uses its
  built-in ephemeris, an analytic approximation.

.. jupyter-execute::

    month = Time("2020-06-01T00:00:00", scale="utc") + np.arange(0, 30, 3) * u.day

    def apart(a, b):
        """The largest angle between two sets of positions, and the largest
        difference in their distances."""
        a, b = a.to_value(u.km), b.to_value(u.km)
        ra, rb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
        cos = np.clip(np.sum(a * b, axis=-1) / (ra * rb), -1, 1)
        return (np.arccos(cos) * u.rad).to(u.arcsec).max(), np.abs(ra - rb).max() * u.km

    columns = ("apparent vs DE440", "geometric vs DE440", "apparent vs geometric")
    print(" " * 7 + "".join(f"{column:>23}" for column in columns))
    for body in ("sun", "moon", "mars", "uranus"):
        reference = astropy_way.orekit_body_position(body, month).position_vector
        apparent = astropy_way.body_position(body, month).position_vector
        geometric = astropy_way.body_position(body, month, apparent=False).position_vector
        line = f"{body:7}"
        for a, b in ((apparent, reference), (geometric, reference), (apparent, geometric)):
            angle, distance = apart(a, b)
            line += f"{angle.value:9.2f}\" {distance.value:9.1f} km"
        print(line)

The last two columns show what apparent means for each body. The Sun is
seen about 20″ from where it is, the aberration that the Earth's motion
around the Sun causes, about 15,000 km at the Sun's distance; that is
right, not a convention, because the Sun doesn't move with the Earth. The
Moon does, and for it the two corrections nearly cancel: in the light's
1.3 s of travel, the Moon moves with the Earth about 17 km across the line
of sight, and aberration turns its direction back by about 16 km, leaving
0.7″. Its distance still changes by about 40 km, as the light's travel
time moves it along the line of sight. A satellite in Earth orbit is the same case, which is why
Astropy's apparent ``AltAz``, which applies aberration without the light
time, is hundreds of meters off (see `Topocentric Observations`_). For the
planets, light time and aberration together turn the direction by tens of
arcseconds, and change the distance by hundreds or thousands of
kilometers. Tellurion's geometric
positions are what force models and eclipse geometry need; apparent
positions are what a telescope points at.

The middle columns show the built-in ephemeris itself. Over 1995 to 2026,
it is within 9 km of DE440 for the Sun, 18 km (10″) for the Moon, and from
1.4″ for Mercury to 88″ for Saturn for the planets. With the ``jplephem`` package, Astropy can use a JPL ephemeris too,
which it downloads the first time:

.. not run: needs the jplephem package and downloads DE440
.. code-block:: python

    mars = astropy_way.body_position("mars", month, apparent=False,
                                     ephemeris="de440")

TEME
----

SGP4, the propagator for Space-Track's element sets, gives states in TEME,
"true equator, mean equinox", and Tellurion transforms them to its
celestial frame with Orekit. Astropy has a ``TEME`` frame too, and
:func:`~tellurion.teach.astropy_way.transform_teme` uses it. The two
libraries define TEME differently:

- **Astropy** follows Vallado et al. (2006): TEME is the frame that
  Greenwich mean sidereal time, by its 1982 formula, turns into the Earth's
  pseudo-fixed frame. From there it reaches the GCRS through the Earth-fixed
  ITRS, with the IAU 2006/2000A precession and nutation models.
- **Orekit** builds it from the GCRF with the IAU 1976 precession and 1980
  nutation models, uncorrected, and the equation of the equinoxes.

Here the pass from above, put in TEME by Tellurion, goes back to the GCRF
and to the ITRF both ways:

.. jupyter-execute::

    teme = states.transform_to(tell.FrameDescriptor("Earth", "TEME"))
    itrf = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)
    for target in (gcrf, itrf):
        for bridged in (False, True):
            ours = astropy_way.transform_teme(teme, target.axes, bridged=bridged)
            gap = ours.position_vector - teme.transform_to(target).position_vector
            print(f"{target.axes} bridged={bridged!s:5}: "
                  f"{np.linalg.norm(gap.to_value(u.m), axis=-1).max():.3f} m")

The difference of about a meter is the older models' error: 16 to 33
milliarcseconds at dates from 1995 to 2026, and rebuilding both definitions
from ERFA's models gives the same difference. Neither definition is wrong:
SGP4's own error is about a kilometer at the element set's epoch, and grows
from there. To the GCRF, the
Earth orientation data hardly matters, because Astropy turns the Earth
forward with it from TEME and back again; to the ITRF it does matter, but
for January 2026 Astropy's bundled values and Orekit's agree to a
millimeter here.

Leap Seconds
------------

Times cross between Astropy and Orekit as UTC calendar fields: a time
handed to Orekit is rebuilt there from its UTC year, month, day, hour,
minute and second. Each library then converts UTC to its other time
scales, TAI, TT and TDB, with its own table of TAI − UTC, the leap
seconds. If the tables disagreed, the same UTC time would be two instants
a second apart. Astropy's table comes with Astropy, which downloads a new
one when it expires; Orekit's comes with the Orekit data bundled with
Tellurion. :func:`~tellurion.teach.astropy_way.leap_seconds` puts them side
by side, one row for each date either table changes:

.. jupyter-execute::

    table = astropy_way.leap_seconds()
    print(table[~table["agree"]])
    print(table[-3:])
    print("Astropy's table expires", table.meta["expires"].iso)

They agree on every change since 1961, including the years to 1972 when
UTC also drifted continuously against TAI. They differ only in 1960, which
ERFA's table includes and Orekit's doesn't: Orekit takes TAI − UTC as 0
before 1961, about a second from ERFA's value. The last leap second was at
the end of 2016. If a new leap second is announced, Astropy will download
it once its table expires, but Orekit will have it only in newer Orekit
data, so when Orekit starts, Tellurion compares the two tables and warns if
they differ (see :ref:`orekit-data`).

Reference
---------

.. automodule:: tellurion.teach.astropy_way
   :no-members:

.. autofunction:: tellurion.teach.astropy_way.orekit_earth_orientation

.. autofunction:: tellurion.teach.astropy_way.orekit_iers

.. autofunction:: tellurion.teach.astropy_way.siderealtime

.. autofunction:: tellurion.teach.astropy_way.station_location

.. autofunction:: tellurion.teach.astropy_way.site_state

.. autofunction:: tellurion.teach.astropy_way.state_to_observation

.. autofunction:: tellurion.teach.astropy_way.topocentric_radec

.. autofunction:: tellurion.teach.astropy_way.body_position

.. autofunction:: tellurion.teach.astropy_way.orekit_body_position

.. autofunction:: tellurion.teach.astropy_way.transform_teme

.. autofunction:: tellurion.teach.astropy_way.leap_seconds
