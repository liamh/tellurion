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

The examples below use 2020, which the tables bundled with Astropy cover, so
that Astropy's own way runs without a download.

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

The plain difference is almost all the station's position, which differs
by the geoid's height at Kokee Park and the two ellipsoids' difference:

.. jupyter-execute::

    a = astropy_way.station_location(kokee)
    b = astropy_way.station_location(kokee, bridged=True)
    print(np.linalg.norm([(x - y).to_value(u.m) for x, y in zip(a.geocentric, b.geocentric)]))

Bridged, what's left comes from the libraries' different interpolation of
the daily polar motion: a few millimeters here, and up to several
centimeters at other times (66 mm on 1980-03-01 at 06:00, the largest
measured).

Still to Compare
----------------

The other overlaps, to be added here (`#224
<https://github.com/liamh/tellurion/issues/224>`__):

- topocentric observations: ``AltAz``, apparent and geometric, against
  :func:`~tellurion.state_to_observation`;
- geodetic conversions with Astropy's ellipsoids;
- Sun, Moon and planet positions: ``get_body`` against Orekit's DE440;
- the TEME frame, for SGP4 output;
- the two leap-second tables.

Reference
---------

.. automodule:: tellurion.teach.astropy_way
   :no-members:

.. autofunction:: tellurion.teach.astropy_way.orekit_earth_orientation

.. autofunction:: tellurion.teach.astropy_way.orekit_iers

.. autofunction:: tellurion.teach.astropy_way.siderealtime

.. autofunction:: tellurion.teach.astropy_way.station_location

.. autofunction:: tellurion.teach.astropy_way.site_state
