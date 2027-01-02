.. _teach:

Teaching Tools
==============

Most of Tellurion is for doing work: propagating orbits, converting
elements and frames, computing observations. A few functions exist instead
to show how something works, or how two representations relate. They are
in a separate module, :mod:`tellurion.teach`, so that they don't crowd the
main API. ``import tellurion`` doesn't import it; import it when you want
it:

.. jupyter-execute::

    import numpy as np
    import tellurion.teach as teach

A function belongs here when:

1. its purpose is to show how something works, or how two representations
   relate, rather than to produce results other code builds on;
2. it returns something to look at, such as a table;
3. nothing else in Tellurion depends on it;
4. it may trade generality or speed for clarity.

Teaching tools may change as course material does. Changes are listed in
the changelog, but without the deprecation period the main namespace gives.

Orbit Transfers and Propellant
-----------------------------

The two-body :func:`~tellurion.teach.hohmann` and
:func:`~tellurion.teach.bielliptic` formulas transfer between circular orbits.
All radii are measured from the body's center, **not** from its surface.
Earth's gravitational parameter is the default; pass ``mu=`` for another
body. These formulas do not propagate an orbit or start Java.

.. jupyter-execute::

    import astropy.units as u

    h = teach.hohmann(7000 * u.km, 42000 * u.km)
    print("Burns:", h.burns.to(u.km / u.s))
    print("Total:", h.total.to(u.km / u.s), "time:", h.time.to(u.hour))

In the next example the final radius is 20 times the initial radius. The
bi-elliptic transfer needs less delta-v than a Hohmann transfer between the
same orbits, at the cost of a much longer time:

.. jupyter-execute::

    comparison = teach.hohmann(7000 * u.km, 140000 * u.km)
    b = teach.bielliptic(7000 * u.km, 140000 * u.km, 7000000 * u.km)
    print("Hohmann total:", comparison.total.to(u.km / u.s),
          "time:", comparison.time.to(u.day))
    print("Bi-elliptic total:", b.total.to(u.km / u.s),
          "time:", b.time.to(u.day))

The burns are nonnegative magnitudes, in order. A bi-elliptic transfer
visits the specified intermediate apoapsis even when the initial and final
radii are equal; its time covers both half-orbits. If that apoapsis equals
the final radius, the total delta-v equals Hohmann's but the second
half-orbit still takes time.

:func:`~tellurion.teach.plane_change` gives the burn to turn a velocity,
with an optional second speed for a combined change. The ideal rocket
equation :func:`~tellurion.teach.propellant` uses the initial mass,
including propellant, and a specific impulse in time units:

.. jupyter-execute::

    turn = teach.plane_change(7 * u.km / u.s, 20 * u.deg)
    combined = teach.plane_change(7 * u.km / u.s, 20 * u.deg, 8 * u.km / u.s)
    print("Plane change:", turn.to(u.km / u.s))
    print("Combined:", combined.to(u.km / u.s))
    print("Propellant:", teach.propellant(h.total, 1000 * u.kg, 300 * u.s))

Gravity Coefficients
--------------------

The Earth's gravitational potential is written as a sum of spherical
harmonics, with a coefficient pair :math:`C_{nm}`, :math:`S_{nm}` for each
degree :math:`n` and order :math:`m`. Textbooks use the *unnormalized*
coefficients, with the zonal terms given as :math:`J_n = -C_{n0}`; the
largest, :math:`J_2`, is the Earth's equatorial bulge. Gravity models and
propagators, Orekit among them, use *fully normalized* coefficients,
:math:`\bar C_{nm}` and :math:`\bar S_{nm}`. The two differ by a factor that
depends only on :math:`n` and :math:`m`:

.. math::

    N_{nm} = \sqrt{\frac{(2 - \delta_{0m})(2n + 1)(n - m)!}{(n + m)!}},
    \qquad C_{nm} = N_{nm} \bar C_{nm}, \quad S_{nm} = N_{nm} \bar S_{nm},

where :math:`\delta_{0m}` is 1 for :math:`m = 0` and 0 otherwise.

:func:`~tellurion.teach.gravity_coefficients` gives both forms, and the
factor, from the gravity model Tellurion propagates with (EIGEN-6S, in the
bundled Orekit data), up to the degree and order you choose:

.. jupyter-execute::

    table = teach.gravity_coefficients(4)
    table

The first row is :math:`J_2` and :math:`\bar C_{20} = -J_2 / \sqrt{5}`:

.. jupyter-execute::

    j2 = -table["C"][0]
    print(f"J2 = {j2:.7e}, C20 normalized = {table['C_normalized'][0]:.7e}, "
          f"-J2/sqrt(5) = {-j2 / np.sqrt(5):.7e}")

The table's ``meta`` gives the model's gravitational parameter and
equatorial radius, which go with its coefficients, its tide system, and
the time it was evaluated at; the model's coefficients drift slowly, and
``time=`` evaluates them at another time:

.. jupyter-execute::

    table.meta

Why Propagators Normalize
~~~~~~~~~~~~~~~~~~~~~~~~~

The factor :math:`N_{nm}` shrinks enormously as the order rises, because of
the factorials: at degree 86 it reaches about :math:`10^{-154}`. The
normalized coefficients stay near the size of the features they describe,
but the unnormalized ones carry the factor's range, until they lose
precision in floating point. ``gravity_coefficients`` stops at degree 86,
the last at which the two forms agree to :math:`10^{-12}`:

.. jupyter-execute::

    try:
        teach.gravity_coefficients(90)
    except ValueError as error:
        print(error)

The :doc:`tutorials/gravity_coefficients` tutorial works this through,
up to the degrees where even the factor is too small for a float, and why
gravity models are published, and propagators work, in normalized form.

Sidereal Time
-------------

Sidereal time is the angle from the vernal equinox east to a meridian, so it
says how far the Earth has turned.
:func:`~tellurion.teach.siderealtime` gives it at Greenwich, or at a
longitude, positive to the east:

.. jupyter-execute::

    import astropy.units as u

    time = "2025-03-20 09:00:00"
    print(teach.siderealtime(time))                   # Greenwich
    print(teach.siderealtime(time, -76.94 * u.deg))   # College Park, Maryland

The two differ by the longitude. The main API's
:func:`tellurion.siderealtime` gives the same for a
:class:`~tellurion.Station`.

Positions of the Sun, Moon and Planets
--------------------------------------

:func:`~tellurion.teach.body_position` gives where the Sun, the Moon or a
planet is from the Earth's center, from JPL's DE440 ephemeris. Its direction
is the line of sight that eclipses and phase angles start from:

.. jupyter-execute::

    sun = teach.body_position("sun", time)
    print(sun.spherical)   # right ascension, declination, distance
    print(sun.position_vector / sun.spherical["distance"])   # unit vector

The position is in the GCRF by default. Use ``frame=`` for another frame,
such as TEME for a satellite position that comes from a TLE, or a station's
frame for azimuth and elevation:

.. jupyter-execute::

    import tellurion as tell

    station = tell.Station(tell.lla(38.99 * u.deg, -76.94 * u.deg, 50 * u.m),
                           "College Park")
    print(teach.body_position("sun", time, frame="TEME").spherical)
    print(teach.body_position("moon", time, frame=station.frame).spherical)

These are geometric positions: where the body is, not where it is seen.
:func:`tellurion.teach.astropy_way.body_position` is Astropy's version, which
gives the apparent position by default; :doc:`astropy_way` compares the two.

Solar Illumination
------------------

:func:`~tellurion.teach.solar_illumination` shows the cylindrical shadow
test. It transforms the satellite to the GCRF and takes the unit vector
:math:`\hat{s}` from the Earth's center to the Sun. If the projection
:math:`\mathbf{r}\cdot\hat{s}` is negative and the perpendicular distance
:math:`|\mathbf{r}\times\hat{s}|` is less than the Earth's equatorial
radius, the satellite is in shadow. Otherwise it is sunlit:

.. jupyter-execute::

    state = tell.sample_orbit("leo1").pvt()
    teach.solar_illumination(state, station)

With a station, the table also gives the phase angle at the satellite:
0 degrees means the observer faces its fully lit side. Without one, the
angle column is omitted. Both calculations treat the Sun as infinitely far
away, so the direction from the satellite is the same as from the Earth.
The table does not predict brightness or whether the satellite is visible.

The cylinder has no penumbra. Propagation's :ref:`eclipse events <event>`
instead use the finite Sun and Earth's ellipsoid, and distinguish full
sunlight (``s``), penumbra (``p``) and umbra (``u``). Compare two points
within the first penumbra of this orbit, a quarter and three quarters of
the way from its sunlight-to-penumbra to its penumbra-to-umbra transition:

.. jupyter-execute::

    result = tell.propagate(state, 100 * u.min, propagator="keplerian",
                            events={"eclipse": [True, True]}, mode="ephemeris",
                            output="pvt")
    transitions = result.events["sun transition"]
    i = np.where(transitions.aux["eclipse"] == "sp")[0][0]
    start, end = transitions.time[i], transitions.time[i + 1]
    times = start + (end - start) * np.array([0.25, 0.75])
    samples = result.trajectory.at(times, output="pvt").states
    comparison = teach.solar_illumination(samples)
    comparison["eclipse"] = samples.aux["eclipse"]
    comparison

Both samples are in penumbra, but the cylindrical test calls one sunlit
and the other shadowed. Near a boundary the ellipsoid and cylinder can also
differ because of the Earth's shape.

Station Geometry
----------------

A ground station measures a satellite's azimuth, elevation and range in its
local frame: east and north along the horizon, and up perpendicular to the
Earth's ellipsoid. Each measurement alone puts the satellite on a surface,
two give a line, and all three a point.

The ellipsoid comes in twice. A station given by latitude, longitude and
altitude has a position only once it is placed on an ellipsoid, the
:ref:`Earth model <earth-model>`, IERS 2010 by default, with its altitude
read as height above the geoid or above the ellipsoid
(:ref:`station-height`). And up is perpendicular to that ellipsoid, so the
station's latitude is geodetic, not the angle at the Earth's center (see
:ref:`geodetic-coordinates`). Placed on another ellipsoid, or with its
height read the other way, the same latitude, longitude and altitude give
a different point: :doc:`astropy_way` shows how much.
:func:`~tellurion.teach.station_axes` gives a station's position and axes
in the Earth-fixed frame, and :func:`~tellurion.teach.look_direction` the
unit vector toward an azimuth and elevation:

.. jupyter-execute::

    import astropy.units as u
    import tellurion as tell

    kokee = tell.Station(tell.lla(22.13 * u.deg, -159.67 * u.deg, 1170 * u.m),
                         "Kokee Park")
    axes = teach.station_axes(kokee)
    print(axes.latitude, axes.longitude, axes.position.to(u.km))
    print(teach.look_direction(90 * u.deg, 0 * u.deg, axes))  # east

:func:`~tellurion.teach.station_geometry` takes a propagation in ephemeris
mode that recorded the station's visibility, measures the satellite every
10 seconds through each pass, and finds the points the measurements give:

.. jupyter-execute::

    result = tell.propagate(tell.sample_orbit("leo2").pvt(), 290 * u.min,
                            events={"visibility": [kokee]}, mode="ephemeris")
    geometry = teach.station_geometry(result, kokee)
    print(len(geometry.passes), "passes,", len(geometry.times), "measurements")

Its ``show`` draws the three surfaces and their intersections on a CesiumJS
globe, with tickboxes to show and hide each; it needs the ``viz`` extra (see
:doc:`viz`). The :doc:`tutorials/station_geometry` tutorial works through
it.

The Astropy Way
---------------

:mod:`tellurion.teach.astropy_way` gives Astropy's own versions of
calculations Tellurion does with Orekit, such as sidereal time and station
positions, and the same calculations with Astropy given Orekit's Earth
orientation data, to show how and why the two differ: see
:doc:`astropy_way`.

Reference
---------

.. automodule:: tellurion.teach
   :no-members:

.. autofunction:: tellurion.teach.hohmann

.. autofunction:: tellurion.teach.bielliptic

.. autofunction:: tellurion.teach.plane_change

.. autofunction:: tellurion.teach.propellant

.. autofunction:: tellurion.teach.gravity_coefficients

.. autofunction:: tellurion.teach.siderealtime

.. autofunction:: tellurion.teach.body_position

.. autofunction:: tellurion.teach.solar_illumination

.. autofunction:: tellurion.teach.station_axes

.. autoclass:: tellurion.teach.StationAxes

.. autofunction:: tellurion.teach.look_direction

.. autofunction:: tellurion.teach.station_geometry

.. autoclass:: tellurion.teach.StationGeometry
   :members: packets, show

.. autoclass:: tellurion.teach.StationGlobe
