.. _howto:

How do I…?
==========

Short recipes from a goal to the call that does it. Each links to the page or
tutorial that explains it. The recipes run in order when this page is built,
so a later one can use what an earlier one defined. If you're working with an
AI assistant, see also :doc:`ai_assistants`.

Orbits and states
-----------------

Every recipe starts from these imports:

.. jupyter-execute::

    import astropy.units as u
    import numpy as np
    import tellurion as tell

Define an orbit from its elements
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Give :func:`~tellurion.kepler` a dictionary and an epoch. Two quantities set
the size and shape, such as ``altper`` and ``altapo`` (perigee and apogee
altitude) or ``sma`` and ``ecc``. The anomaly is ``ma`` (mean) or ``ta``
(true):

.. jupyter-execute::

    orbit = tell.kepler(
        {"altper": 410 * u.km, "altapo": 420 * u.km, "inc": 51.6 * u.deg,
         "raan": 0 * u.deg, "argper": 0 * u.deg, "ma": 0 * u.deg},
        tell.abstime("2027-01-01T00:00:00"),
    )
    print(orbit.elements["sma"], orbit.elements["period"].to(u.min))

More: :doc:`element`. For a ready-made orbit, use
``tell.sample_orbit("leo1")``; see :ref:`sample-orbits`.

Define a state from position and velocity
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~tellurion.pvtcart` reads plain numbers as km and km/s. Name the frame
the coordinates are in:

.. jupyter-execute::

    eme2000 = tell.FrameDescriptor("Earth", "EME2000")
    state = tell.pvtcart(
        [5740.1326835, 3314.06715, 0.0, -2.7508268, 4.7645718, 5.5016537],
        tell.abstime("2027-01-01T00:00:00"),
        frame=eme2000,
    )
    print(state.position_vector, state.velocity_vector)

More: :doc:`posvel`.

Convert between elements and a state
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

    print(orbit.pvt().position_vector)          # elements to a state
    print(state.kepler().elements["inc"])       # a state to elements

More: :doc:`tutorials/orbital_elements`.

Get a state in another frame
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``transform_to`` converts the coordinates. This gives the Earth-fixed state:

.. jupyter-execute::

    itrf = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)
    print(state.transform_to(itrf).position_vector)

More: :doc:`tutorials/frames_time`.

Propagation
-----------

Propagate with two-body motion
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

    minutes = np.arange(0, 181) * u.min
    two_body = tell.propagate(orbit, minutes, propagator="keplerian",
                              output="pvt")
    print(two_body.pvt().position_vector[-1])

More: :doc:`tutorials/propagation_basics`.

Propagate with J2 and drag
~~~~~~~~~~~~~~~~~~~~~~~~~~

``setgravity(degree, order)`` chooses the gravity field: ``(2, 0)`` is
:math:`J_2` alone. The spacecraft's mass goes there, and its drag coefficient
and area in :func:`~tellurion.dragforce`:

.. jupyter-execute::

    gravity = tell.setgravity(2, 0, mass=500 * u.kg)
    forces = tell.dragforce(gravity, "hp", dragcoef=2.2, dragarea=4 * u.m**2)
    result = tell.propagate(orbit, minutes, propagator="numerical",
                            forceenv=forces, output="pvt")
    states = result.pvt()
    print(states.position_vector[-1])
    print(result.final_state.time.iso, result.termination_reason)

More: :doc:`tutorials/numerical_propagation`.

Get the elements over time
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

    elements = states.kepler().elements
    print(elements["raan"][[0, -1]])

To plot them, see :func:`tellurion.plot.plot_elements`.

Get a table of the results
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

    table = result.ephemeris()
    print(table.colnames)

More: :doc:`tutorials/working_with_results`, which also saves results to
HDF5.

Get the state transition matrix
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Ask for it in ``events``. It is in SI units, from the initial epoch to each
sample:

.. jupyter-execute::

    with_stm = tell.propagate(orbit, minutes, propagator="numerical",
                              forceenv=forces, events={"stm": True},
                              output="pvt")
    print(with_stm.derivatives.stm.shape)

More: :doc:`tutorials/state_transition_matrix`.

Add the gravity of the Sun and Moon
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Name them in the force environment's ``third_bodies``. They matter most in high
orbits:

.. jupyter-execute::

    sun_moon = tell.ForceEnvironment(8, 8, third_bodies=("Sun", "Moon"))
    high = tell.propagate(tell.sample_orbit("geo1"), 10 * u.day,
                          propagator="numerical", forceenv=sun_moon)

More: :ref:`third-bodies`.

Apply a burn
~~~~~~~~~~~~

Give :func:`~tellurion.propagate` a :class:`~tellurion.Maneuver`. By default,
the second component of ``dv`` is along the velocity:

.. jupyter-execute::

    burn = tell.Maneuver(at=30 * u.min, dv=[0, 50, 0] * u.m / u.s, isp=300 * u.s)
    burned = tell.propagate(orbit, np.arange(0, 91) * u.min, maneuvers=[burn],
                            output="pvt")
    print(burned.events["maneuver"].aux["mass after"])

To burn at an apogee, perigee, node or altitude instead of a time, give the event:

.. jupyter-execute::

    at_node = tell.Maneuver(at={"node": {"direction": "up"}},
                            dv=[0, 0, 50] * u.m / u.s)
    turned = tell.propagate(orbit, 3 * u.hour, maneuvers=[at_node], output="pvt")
    print(turned.events["maneuver"].time.iso)

For a burn that takes time, give the engine's thrust and propagate numerically:

.. jupyter-execute::

    engine = tell.Maneuver(at=30 * u.min, dv=[0, 50, 0] * u.m / u.s,
                           isp=300 * u.s, thrust=10 * u.N)
    burned = tell.propagate(orbit, 2 * u.hour, maneuvers=[engine],
                            propagator="numerical", output="pvt")
    print(burned.events["maneuver"].aux["duration"])

To run an electric engine only in sunlight, add ``when="sunlight"``: see
:ref:`low-thrust`.

More: :doc:`tutorials/maneuvers`, :ref:`maneuvers` and :ref:`finite-burns`. To hold an orbit with burns worked
out from the state, see :ref:`stationkeeping`.

Propagate from a TLE
~~~~~~~~~~~~~~~~~~~~

A TLE's elements are SGP4 mean elements, so propagate them with SGP4, which
is chosen automatically. From Space-Track, by NORAD catalog number:

.. not run: needs a Space-Track account

.. code-block:: python

    iss = tell.spacetrack_latest(25544)[25544]
    result = tell.propagate(iss, np.arange(0, 91) * u.min, output="pvt")

If you have the TLE already, give its text to
:class:`~tellurion.MeanElementSetT`. The name line is optional:

.. jupyter-execute::

    satellite = tell.MeanElementSetT(tle="""
    SENTINEL 3A
    1 41335U 16011A   26075.29441245  .00000119  00000-0  67121-4 0  9998
    2 41335  98.6216 143.9843 0001241  96.1282 264.0040 14.26736471524815
    """)
    from_tle = tell.propagate(satellite, np.arange(0, 91) * u.min, output="pvt")
    print(satellite.time.iso, from_tle.pvt().position_vector[0])

More: :doc:`spacetrack` and :doc:`tutorials/sgp4`.

Turn a TLE into a state
~~~~~~~~~~~~~~~~~~~~~~~

Propagate it by zero time. The result is an osculating state, which can start
another propagator. Don't give the TLE's elements to
:func:`~tellurion.kepler`, which takes osculating ones:

.. jupyter-execute::

    start = tell.propagate(satellite, 0 * u.s, output="pvt").final_state
    print(start.position_vector, start.frame.axes)

Convert osculating elements to mean elements
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Propagate by zero time with DSST and ask for each kind of state. Mean elements
belong to the theory and gravity field that define them:

.. jupyter-execute::

    for state_type in ("osculating", "mean"):
        at_epoch = tell.propagate(orbit, 0 * u.s, propagator="dsst",
                                  forceenv=tell.setgravity(5, 0),
                                  state_type=state_type, output="pvt")
        print(state_type, at_epoch.final_state.kepler().elements["sma"])

An initial orbit is always read as osculating, except for a TLE. More:
:doc:`tutorials/mean_osculating`.

The ground
----------

Get and plot a ground track
~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~tellurion.earth_fixed_to_geodetic` takes the propagated states as they
are, with no need to transform them first:

.. jupyter-execute::

    import tellurion.plot as tplot

    track = tell.earth_fixed_to_geodetic(states)
    print(track["latitude"][-1], track["longitude"][-1], track["altitude"][-1])
    tplot.plot_groundtrack(result);

More: :doc:`tutorials/ground_tracks`.

Find when a satellite is visible from a station
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~tellurion.lla` takes latitude first. In the labels, ``"ny"`` is a rise
(not visible to visible) and ``"yn"`` a set:

.. jupyter-execute::

    station = tell.Station(tell.lla(38.9 * u.deg, -77.0 * u.deg, 50 * u.m),
                           "Washington", minimum_elevation=10 * u.deg)
    day = tell.propagate(orbit, np.arange(0, 1441, 10) * u.min,
                         propagator="numerical", forceenv=forces,
                         events={"visibility": [station]}, output="pvt")
    passes = day.events["visibility"]["Washington"]
    for time, label in zip(passes.time.iso, passes.aux["Washington visibility"]):
        print(time, label)

This is geometric visibility: it doesn't ask whether the satellite is sunlit
or the sky dark. More: :ref:`station-visibility`.

Get azimuth, elevation and range from a station
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

    look = tell.state_to_observation(passes, station)
    print(look.obs["azim"][0], look.obs["elev"][0], look.obs["range"][0])

More: :doc:`observations`.

Events and lifetime
-------------------

Find eclipses
~~~~~~~~~~~~~

``[True, True]`` asks for the umbra and the penumbra. In the labels, ``s`` is
sunlight, ``p`` penumbra and ``u`` umbra, so ``"pu"`` is entry into the umbra:

.. jupyter-execute::

    eclipsed = tell.propagate(orbit, minutes, propagator="numerical",
                              forceenv=forces, events={"eclipse": [True, True]},
                              output="pvt")
    shadow = eclipsed.events["sun transition"]
    for time, label in zip(shadow.time.iso, shadow.aux["eclipse"]):
        print(time, label)

More: :ref:`event`.

Find when an orbit decays
~~~~~~~~~~~~~~~~~~~~~~~~~

An Earth propagation stops when the altitude falls to 125 km, or to the
``"reentry"`` given in ``events``. Propagate for longer than the orbit should
last, and see when it stopped:

.. jupyter-execute::

    low = tell.sample_orbit("leo3")
    decay = tell.propagate(low, 60 * u.day, propagator="numerical",
                           forceenv=tell.dragforce(tell.setgravity(2, 0), "hp"),
                           output="pvt")
    print(decay.termination_reason)
    print((decay.final_state.time - decay.initial_state.time).to(u.day))

If ``termination_reason`` isn't ``"reentry"``, the orbit outlasted the run.
More: :doc:`tutorials/events_lifetime`.

Transfers and relative motion
-----------------------------

Find the transfer between two positions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~tellurion.lambert` takes two positions with their times, and gives the
transfer orbit's state at each:

.. jupyter-execute::

    departure = two_body.pvt()[0].position
    arrival = two_body.pvt()[40].position
    leave, arrive = tell.lambert(departure, arrival)
    print(leave.velocity_vector, arrive.velocity_vector)

With ``corrected=True``, the transfer arrives with all the forces in ``forceenv``
acting, not only two-body gravity.

More: :doc:`lambert`.

Get one spacecraft's position relative to another
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The states must be at the same times. The axes of :func:`~tellurion.lvlh` are
radial, along-track and cross-track, and the reference comes second:

.. jupyter-execute::

    relative = tell.lvlh(states, two_body.pvt())
    print(relative.position_vector[-1])

More: :doc:`tutorials/relative_motion`.

Data from elsewhere
-------------------

Read an OEM file
~~~~~~~~~~~~~~~~

:func:`~tellurion.oempvt` needs ``pip install "tellurion[oem]"``:

.. not run: needs an OEM file of the reader's

.. code-block:: python

    trajectory = tell.oempvt("trajectory.oem")

It returns one series of states, or a tuple of them if the file changes frame.
More: :ref:`oem-files`.

Get a state from JPL Horizons
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~tellurion.horizons` needs ``pip install "tellurion[horizons]"`` and
network access. This is the Moon as seen from the Earth's center:

.. not run: queries JPL Horizons, which needs network access

.. code-block:: python

    moon = tell.horizons(target_id="301", center="@399",
                         start_time="2027-01-01", stop_time="2027-01-02",
                         step="1h")

More: :ref:`horizons-queries`, and :ref:`prop-horizons-oem` for propagating
from the result.
