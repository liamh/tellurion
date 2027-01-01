.. _iod:

Initial Orbit Determination
===========================

Initial orbit determination finds an orbit from very few measurements, with no
earlier knowledge of it. The result is a first estimate. :func:`tellurion.od.fit`
then improves it with many measurements, as :doc:`od` explains.

What you measured decides which method to use:

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - You have
     - Use
     - It does well when
   * - Three directions, as from a telescope
     - :func:`tellurion.od.gauss`
     - the sightings are close together
   * -
     - :func:`tellurion.od.gooding`
     - the sightings are close together or far apart
   * -
     - :func:`tellurion.od.laplace`
     - the satellite is high
   * - Three positions, as from a radar
     - :func:`tellurion.od.gibbs`
     - the positions are far apart
   * -
     - :func:`tellurion.od.herrick_gibbs`
     - the positions are close together
   * - Two positions, and the time between
     - :func:`tellurion.lambert`
     - they aren't opposite each other

All of them assume two-body motion about the Earth, and give a
:class:`~tellurion.PositionVelocityT`, which can be propagated, converted to
elements or given to :func:`tellurion.od.fit`.

The examples use one pass of a low satellite over a station that measures
direction and range. The measurements are simulated, so the results can be
compared with the true orbit:

.. jupyter-execute::

    import warnings

    import astropy.units as u
    import numpy as np
    import tellurion as tell
    from tellurion import od

    truth = tell.sample_orbit("leo2")
    maui = tell.Station(tell.lla(20.7*u.deg, -156.3*u.deg, 3*u.km), "Maui")

    def observe(seed, angles=20*u.arcsec, range=10*u.m):
        return od.simulate(truth, maui, 20*u.min, step=15*u.s, seed=seed,
                           sigma={"angles": angles, "range": range})

    one_pass = observe(seed=1)
    print(len(one_pass), "sightings in", np.ptp(one_pass.time).to(u.min).round(1))

.. _iod-angles:

Three Directions
----------------

A telescope measures the direction to a satellite, but not its distance.
Three directions at known times are still enough to find an orbit, because
only certain distances let the satellite move from one to the next under
gravity. Gauss used this in 1801 to find the lost asteroid Ceres.

:func:`tellurion.od.gauss` applies his method. Give it one pass, and it uses
the first and last sightings and the one nearest the middle. The result is the
state at the middle sighting. ``spacing`` picks sightings closer together,
here two minutes each side of the middle:

.. jupyter-execute::

    def position_error(state):
        true = tell.propagate(truth, state.time, output="pvt").pvt()
        return np.linalg.norm(state.position_vector - true.position_vector).to(u.km)

    state = od.gauss(one_pass, spacing=2*u.min)
    print(state)
    print(position_error(state).round(2))

.. _iod-spacing:

Choosing the sightings
~~~~~~~~~~~~~~~~~~~~~~

Two things limit the accuracy of Gauss's method. It approximates the motion
between sightings, and the approximation gets worse as they get farther apart.
But when they are close together, the direction hardly changes, and small errors
in the angles matter more.

Gooding's method, :func:`tellurion.od.gooding`, doesn't approximate the motion.
It guesses the distances at the first and last sightings, and finds the orbit
between those two positions with :ref:`Lambert's problem <lambert>`. Then it
corrects the distances until that orbit also passes through the middle
sighting.

This compares the two at different spacings, with perfect angles and with errors
of 20 arcseconds. Each number is the median of several tries:

.. jupyter-execute::

    # Some orbits from close sightings are poor enough to give a warning
    warnings.filterwarnings("ignore", message="the orbit from")

    def typical_error(method, tracks, apart):
        errors = []
        for track in tracks:
            try:
                errors.append(position_error(method(track, spacing=apart)).value)
            except ValueError:
                errors.append(np.inf)  # no orbit found
        return np.median(errors)

    perfect = [observe(seed=0, angles=1e-6*u.arcsec)]
    real = [observe(seed) for seed in range(7)]

    print("              perfect angles        20 arcsec")
    print("spacing      Gauss   Gooding     Gauss   Gooding")
    for apart in [15, 30, 60, 120, 210]*u.s:
        row = [typical_error(method, tracks, apart)
               for tracks in (perfect, real) for method in (od.gauss, od.gooding)]
        print(f"{apart:7.0f}" + "".join(f"{x:7.2f} km" for x in row))

With perfect angles, doubling the spacing makes the error of Gauss's method
about four times larger, while Gooding's is hardly affected. With real angles
and close sightings, both are poor in the same way: the measurements themselves
don't say enough. So for Gauss's method the best spacing is in between, and for
Gooding's it is the whole pass.

.. _iod-laplace:

Laplace's method
~~~~~~~~~~~~~~~~

:func:`tellurion.od.laplace` is the oldest of the three. From the three
directions it estimates how fast the direction changes, and how that rate
changes. Those give the distance and the velocity. All three sightings must be
from the same station.

A low satellite crosses the sky too fast for this to work well:

.. jupyter-execute::

    for method in od.laplace, od.gauss, od.gooding:
        error = typical_error(method, real, 1*u.min)
        print(f"{method.__name__:8} {error:7.1f} km")

A geostationary satellite moves slowly as seen from space, and hardly at all
as seen from the ground. Here Laplace's method does better than Gauss's:

.. jupyter-execute::

    geo = tell.sample_orbit("geo1")
    diego = tell.Station(tell.lla(-7.3*u.deg, 72.4*u.deg, 0*u.km), "Diego Garcia")
    night = od.simulate(geo, diego, 8*u.hour, step=20*u.min, seed=1,
                        sigma={"angles": 1*u.arcsec})
    for method in od.laplace, od.gauss, od.gooding:
        state = method(night, spacing=2*u.hour)
        print(f"{method.__name__:8}", tell.elementval(state, "sma").round(0))
    print("true    ", tell.elementval(geo, "sma").round(0))

From a telescope
~~~~~~~~~~~~~~~~

Those examples use azimuth and elevation. Right ascension and declination work
the same way. Here a telescope follows the same geostationary satellite for a
night, with an error of 1 arcsecond, and :func:`tellurion.od.fit` improves the
first estimate:

.. jupyter-execute::

    optical = od.simulate(geo, diego, 8*u.hour, step=20*u.min, seed=1,
                          sigma={"radec": 1*u.arcsec})
    start = od.gooding(optical)
    fit = od.fit(optical, start)
    for state in start, fit.state:
        true = tell.propagate(geo, state.time, output="pvt").pvt()
        error = np.linalg.norm(state.position_vector - true.position_vector)
        print(error.to(u.km).round(2))

See :ref:`od-radec` for their frame, and for what to correct in real
measurements.

More than one answer
~~~~~~~~~~~~~~~~~~~~

Several different orbits can pass through the same three directions. This
happens most with high satellites tracked for hours.
:func:`~tellurion.od.gooding` uses the other sightings of the pass to choose
between the orbits it finds, so give it the whole pass when you can. With only
three sightings it gives a warning instead.

It may still miss the right one. Fitting the orbit to all the sightings with
:func:`tellurion.od.fit` is the real test: a wrong orbit has a large ``rms``.

.. _iod-positions:

Three Positions
---------------

A radar measures range as well as direction, so each sighting gives a
position. Three positions are enough to find the orbit, because two-body motion
stays in one plane, on an ellipse with a focus at the Earth's center.

:func:`tellurion.od.gibbs` finds that ellipse. Give it measurements with
azimuth, elevation and range:

.. jupyter-execute::

    state = od.gibbs(one_pass)
    print(position_error(state).to(u.m).round(1))
    print(tell.elementval(state, ["sma", "ecc", "inc"]))
    print(tell.elementval(truth, ["sma", "ecc", "inc"]))

It also takes positions themselves, a :class:`~tellurion.PositionT` series in
an Earth-centered inertial frame. The result is in the same frame:

.. jupyter-execute::

    positions = tell.observation_to_position(one_pass)
    print(od.gibbs(positions, spacing=2*u.min).frame)

The Gibbs method uses only the shape that the positions make. When they are
close together they are almost in a straight line, and a small error changes the
ellipse a lot. :func:`tellurion.od.herrick_gibbs` uses the times as well, with
an approximation that is good for close positions. Compare their velocities:

.. jupyter-execute::

    def velocity_error(state):
        true = tell.propagate(truth, state.time, output="pvt").pvt()
        return np.linalg.norm(state.velocity_vector - true.velocity_vector)

    print("spacing     Gibbs   Herrick-Gibbs")
    for apart in [15, 30, 60, 120, 210]*u.s:
        row = [np.median([velocity_error(method(track, spacing=apart)).to_value(u.m/u.s)
                          for track in real])
               for method in (od.gibbs, od.herrick_gibbs)]
        print(f"{apart:7.0f} {row[0]:6.2f} m/s {row[1]:9.2f} m/s")

With a satellite this low, a whole pass covers only a small part of the orbit,
so Herrick-Gibbs does better throughout. Over a larger part, its
approximation fails and the Gibbs method is still exact:

.. jupyter-execute::

    minutes = np.arange(0, 61, 5)*u.min
    states = tell.propagate(truth, minutes, output="pvt").pvt()
    for apart in [5, 10, 20]*u.min:
        row = [velocity_error(method(states, spacing=apart)).to(u.m/u.s)
               for method in (od.gibbs, od.herrick_gibbs)]
        print(f"{apart:6.0f}  Gibbs {row[0]:6.2f}   Herrick-Gibbs {row[1]:8.2f}")

.. _lambert:

Two Positions and a Time: Lambert's Problem
-------------------------------------------

Two positions, and the time it takes to go from one to the other, also give an
orbit. That is Lambert's problem. It is used to design transfers as often as to
find orbits: where you are, where you want to be, and when.

Pass :func:`tellurion.lambert` two :class:`tellurion.PositionT` objects with
their times. Here are the first and last positions from the radar:

.. jupyter-execute::

    p1, p2 = positions[0], positions[-1]
    first, last = tell.lambert(p1, p2)
    print(position_error(first).to(u.m).round(1))
    print(tell.elementval(first, ["sma", "ecc", "inc"]))

It returns a two-row :class:`~tellurion.PositionVelocityT`, which unpacks into
the state at the first position and the state at the second.

Frames
~~~~~~

Lambert's problem is solved about the Earth, in the frame of the first position.
That frame must be Earth-centered and inertial: EME2000, GCRF, TEME, ``TOD`` or
``MOD``. If the second position is in a different one of these, it is
transformed into the first's frame at its own epoch. A position without a
frame descriptor is taken to be in the force environment's celestial frame,
EME2000 by default. The result is tagged with the frame it was solved in.

Positions in the Earth-fixed ITRF, or in lunar or barycentric frames, raise
``ValueError``:

.. jupyter-execute::
   :raises: ValueError

    itrf = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)
    p2_itrf = p2.transform_to(itrf)
    tell.lambert(p1, p2_itrf)

Transform them first:

.. jupyter-execute::

    eme2000 = tell.FrameDescriptor("Earth", "EME2000")
    transfer = tell.lambert(p1, p2_itrf.transform_to(eme2000))
    print(transfer.frame)

Transfer direction and revolutions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Two orbits connect the positions, one each way around the Earth. ``shortway``,
``True`` by default, chooses the one that covers less than half a turn.
``n_rev`` is the number of complete revolutions before arriving, 0 by default.

These positions are half an hour apart, on the satellite's true orbit:

.. jupyter-execute::

    p1, p2 = states[0].position, states[6].position
    short = tell.lambert(p1, p2)
    long = tell.lambert(p1, p2, shortway=False)
    print(states[0].velocity_vector)
    print(short[0].velocity_vector)
    print(long[0].velocity_vector)

The short way is the true orbit. The long way starts in nearly the opposite
direction.

With one or more complete revolutions there are two orbits that fit, one with a
shorter period than the other. :func:`~tellurion.lambert` gives only one of
them.

The tutorial :doc:`tutorials/lambert1` works through a transfer step by step.
To see how sensitive one is to its starting velocity, see
:doc:`tutorials/state_transition_matrix`.

When No Orbit Is Found
----------------------

Each method raises ``ValueError`` if no closed orbit fits what you gave it,
and says what to try. An orbit that passes below the Earth's surface gives a
warning, because it can only be a rough estimate. The usual causes are:

* **Sightings too close together,** so that the errors hide the motion. Use a
  longer ``spacing``.
* **Sightings too far apart** for a method that approximates the motion. Use a
  shorter ``spacing``, or a method that doesn't.
* **Positions in line with the Earth's center,** which don't define a plane.
  For Lambert's problem, this includes two positions on opposite sides of the
  Earth.
* **Sightings of different satellites.** Three positions that aren't nearly in
  one plane with the Earth's center can't be from one orbit.

.. jupyter-execute::
   :raises: ValueError

    od.gauss(observe(seed=3, angles=3*u.arcmin), spacing=15*u.s)

.. _iod-api:

API Reference
-------------

.. autofunction:: tellurion.od.gauss

.. autofunction:: tellurion.od.gooding

.. autofunction:: tellurion.od.laplace

.. autofunction:: tellurion.od.gibbs

.. autofunction:: tellurion.od.herrick_gibbs

.. autofunction:: tellurion.lambert
