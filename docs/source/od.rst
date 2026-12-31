.. _od:

Orbit Determination
===================

Orbit determination finds a satellite's orbit from measurements of it. The
tools are in a separate module, :mod:`tellurion.od`. ``import tellurion``
doesn't import it; import it when you want it:

.. jupyter-execute::

    import astropy.units as u
    import numpy as np
    import tellurion as tell
    from tellurion import od

.. _od-measurements:

Measurements
------------

:class:`tellurion.od.Measurements` holds what ground stations measured of
one satellite. Give it the times, the station, and any of these quantities:

* **Azimuth and elevation** (``azim``, ``elev``), given together: the
  direction to the satellite, clockwise from north and above the horizon.
* **Range** (``range``): the one-way distance to the satellite.
* **Range rate** (``rangerate``): how fast the range grows, as a Doppler
  shift shows; negative while the satellite approaches.

.. jupyter-execute::

    maui = tell.Station(tell.lla(20.7*u.deg, -156.3*u.deg, 3*u.km), "Maui")
    times = tell.abstime("2026-01-01T09:38:30") + np.arange(4) * 30*u.s

    angles = od.Measurements(
        times, maui,
        azim=[231.4, 228.0, 221.5, 207.1]*u.deg,
        elev=[15.2, 19.8, 26.3, 34.9]*u.deg,
        sigma={"angles": 20*u.arcsec},
    )
    angles

There is one row for each *sighting*, one station at one time, and rows are
in time order. The numbers above are made up, to show the layout.

The values
~~~~~~~~~~

``obs`` is the measured values, as a :doc:`structured quantity
<structured_quantities>`. Its fields are the quantities that were measured:

.. jupyter-execute::

    print(angles.obs)
    print(angles.obs["elev"].to(u.rad))

``time`` has the times and ``station`` the name of each sighting's station.

:meth:`~tellurion.od.Measurements.ephemeris` puts them all in an Astropy
:class:`~astropy.timeseries.TimeSeries`, as a state's ``ephemeris`` method
does:

.. jupyter-execute::

    angles.ephemeris()

Uncertainty
~~~~~~~~~~~

``sigma`` gives the 1-sigma uncertainty of each kind of measurement. An
orbit fit trusts a measurement more when its uncertainty is smaller, so it
matters as much as the measurement.

For angles, it is simplest to give the pointing error on the sky, as
``"angles"``. The uncertainty of elevation is that angle. The uncertainty
of azimuth is larger, by a factor of 1/cos(elevation), because lines of
azimuth converge at the zenith as meridians do at a pole: high in the sky,
a small change of direction is a large change of azimuth. The
``azim_sigma`` column above shows it growing as the satellite climbs. To
set the two yourself, use ``"azim"`` and ``"elev"`` instead.

``angles.sigma`` is the uncertainties, as a structured quantity with the
same field names as ``angles.obs``.

Selecting and joining
~~~~~~~~~~~~~~~~~~~~~

An integer, a slice or a condition gives the sightings it selects, as
another :class:`~tellurion.od.Measurements`:

.. jupyter-execute::

    angles[angles.obs["elev"] > 25*u.deg]

Adding two sets joins them in time order. Stations need not measure the same
things: a dash marks what a sighting doesn't have. Here a second station
measures only range rate, one revolution later:

.. jupyter-execute::

    kwajalein = tell.Station(tell.lla(9.4*u.deg, 167.5*u.deg, 0*u.km), "Kwajalein")
    doppler = od.Measurements(
        times + 95*u.min, kwajalein,
        rangerate=[-6.1, -5.8, -5.2, -4.1]*u.km/u.s,
        sigma={"rangerate": 5*u.cm/u.s},
    )
    tracking = angles + doppler
    tracking

``tracking.stations`` is a dictionary of the stations by name, so two
different stations can't share a name.

Passes
~~~~~~

:meth:`~tellurion.od.Measurements.passes` splits the measurements into
passes over each station, in time order. A new pass begins after 30 minutes
without a sighting from that station, or another ``gap`` you choose:

.. jupyter-execute::

    for one_pass in tracking.passes():
        print(*one_pass.stations, len(one_pass), one_pass.time[0])

.. _od-simulate:

Simulated Tracking
------------------

:func:`tellurion.od.simulate` makes measurements of an orbit you already
know. That is how to learn orbit determination, and to test it: you can
compare the orbit you find with the true one.

Give it the orbit, the stations and how long to track. ``sigma`` says what
the stations measure and how well. Here two stations measure angles and range
rate for 12 hours:

.. jupyter-execute::

    truth = tell.sample_orbit("leo2")
    diego = tell.Station(tell.lla(-7.3*u.deg, 72.4*u.deg, 0*u.km), "Diego Garcia")

    tracking = od.simulate(
        truth, [maui, diego], 12*u.hour, step=30*u.s, seed=1,
        sigma={"angles": 20*u.arcsec, "rangerate": 5*u.cm/u.s},
    )
    tracking

Each station measures the satellite every ``step`` while it is above the
station's ``minimum_elevation``. The result is the same kind of object as
real measurements would be, so you can select from it and split it into
passes:

.. jupyter-execute::

    first = tracking.passes()[0]
    print(len(tracking.passes()), "passes; the first has", len(first), "sightings")

The errors are random, with the uncertainties you give. ``seed`` makes them
the same each time, so that everyone in a class gets the same numbers.

The satellite moves under two-body gravity unless you give a ``forceenv``,
such as ``tell.setgravity(8, 8)``, as in :func:`tellurion.propagate`.

What the measurements include
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A signal takes a few milliseconds to come down from a low satellite, which
moves tens of meters in that time. A station therefore sees the satellite
where it was when the signal left it. Simulated measurements include this
*light time*, and :func:`tellurion.state_to_observation` doesn't. Here is the
difference in elevation, using uncertainties too small to matter:

.. jupyter-execute::

    exact = od.simulate(truth, maui, 1*u.hour,
                        sigma={"angles": 1e-6*u.arcsec, "range": 1*u.um})
    states = tell.propagate(truth, exact.time, include_init=False,
                            output="pvt").pvt()
    geometric = tell.state_to_observation(states, maui).obs
    difference = exact.obs["elev"] - geometric["elev"]
    print(np.abs(difference).max().to(u.arcsec))

The atmosphere also bends and delays real signals. That isn't included, and
nor are biases, which are errors that stay the same from one measurement to
the next.

.. _od-gauss:

An Initial Orbit from Angles
----------------------------

A telescope measures the direction to a satellite, but not its distance.
Three directions at known times are still enough to find an orbit, because
only certain distances let the satellite move from one to the next under
gravity. Gauss used this in 1801 to find the lost asteroid Ceres.

:func:`tellurion.od.gauss` applies his method. Give it one pass, and it uses
the first and last sightings and the one nearest the middle:

.. jupyter-execute::

    start = od.gauss(first)
    print(start)

The result is the state at the middle sighting, an ordinary
:class:`~tellurion.PositionVelocityT`. Since the tracking was simulated, it
can be compared with the true orbit:

.. jupyter-execute::

    def position_error(state):
        true = tell.propagate(truth, state.time, output="pvt").pvt()
        return np.linalg.norm(state.position_vector - true.position_vector)

    print(position_error(start).to(u.km))
    print(tell.elementval(start, ["sma", "ecc", "inc"]))
    print(tell.elementval(truth, ["sma", "ecc", "inc"]))

The position is close, but the semimajor axis is off by more than 200 km. After
one more orbit, that puts the satellite thousands of kilometers from where it
is predicted to be. So this is only a first estimate, to be improved with more
measurements.

Choosing the sightings
~~~~~~~~~~~~~~~~~~~~~~

Two things limit the accuracy. The method approximates the motion between
sightings, and the approximation gets worse as they get farther apart. But
when they are close together, the direction hardly changes, and small errors
in the angles matter more. To see both, choose three sightings around the
middle of the pass, at different spacings, with perfect angles and with
errors of 20 arcseconds:

.. jupyter-execute::

    print("spacing   perfect   20 arcsec")
    for apart in [30, 60, 120, 210] * u.s:
        errors = []
        for sigma in [1e-6, 20] * u.arcsec:
            tries = []
            for seed in range(5):
                one_pass = od.simulate(truth, maui, 20*u.min, step=15*u.s,
                                       sigma={"angles": sigma}, seed=seed)
                middle = len(one_pass) // 2
                n = int(apart / (15*u.s))
                chosen = one_pass[[middle - n, middle, middle + n]]
                tries.append(position_error(od.gauss(chosen)).to_value(u.km))
            errors.append(np.median(tries))
        print(f"{apart:5.0f} {errors[0]:7.2f} km {errors[1]:8.2f} km")

With perfect angles, doubling the spacing makes the error about four times
larger. With real ones, the best spacing is in between.

If the sightings are badly placed, the method may find no orbit at all, which
is an error, or one that passes below the Earth's surface, which gives a
warning. Other sightings may do better.

API Reference
-------------

.. autofunction:: tellurion.od.simulate

.. autoclass:: tellurion.od.Measurements
   :members:
   :special-members: __getitem__, __add__

.. autofunction:: tellurion.od.gauss
