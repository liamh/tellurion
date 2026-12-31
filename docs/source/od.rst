.. _od:

Orbit Determination
===================

Orbit determination finds a satellite's orbit from measurements of it. The
tools are in a separate module, :mod:`tellurion.od`. ``import tellurion``
doesn't import it; import it when you want it. To work through an example
from start to finish, see the tutorial
:doc:`tutorials/orbit_determination`.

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

    import warnings

    # Some orbits from close sightings are poor enough to give a warning
    warnings.filterwarnings("ignore", message="the orbit from Gauss's method")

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

.. _od-fit:

Fitting an Orbit to the Measurements
------------------------------------

Gauss's method uses three sightings and ignores the rest. A *least-squares
fit* uses every measurement. It adjusts the starting state until the
measurements computed from the orbit are as close as possible to the real
ones. "Close" is relative to each measurement's uncertainty, so precise
measurements count for more.

Here the satellite moves in a gravity field that includes the Earth's shape,
to degree and order 8, and three stations track it for 12 hours:

.. jupyter-execute::

    gravity = tell.setgravity(8, 8)
    canaveral = tell.Station(tell.lla(28.5*u.deg, -80.6*u.deg, 0*u.km), "Canaveral")
    tracking = od.simulate(
        truth, [maui, diego, canaveral], 12*u.hour, forceenv=gravity, seed=1,
        sigma={"angles": 20*u.arcsec, "rangerate": 5*u.cm/u.s},
    )

Start with one pass. :func:`tellurion.od.fit` takes the measurements and a
first estimate of the orbit:

.. jupyter-execute::

    one_pass = tracking.passes()[0]
    start = od.gauss(one_pass)
    fit1 = od.fit(one_pass, start)
    fit1

The result is an :class:`od.Fit <tellurion.od.Fit>`. Its ``state`` is an
ordinary state, at the time of the starting one, and ``rms`` says how well the
orbit agrees with the measurements. It is the root-mean-square *residual*,
where a residual is a measured value minus the computed one, divided by the
measurement's uncertainty. Near 1, the orbit agrees as well as the errors
allow. Here it is about 2, so something is missing.

What is missing is the shape of the Earth. The fit assumes two-body motion
unless you give it a ``forceenv``. Add the gravity field, starting from the
last result, and then use all the tracking:

.. jupyter-execute::

    fit2 = od.fit(one_pass, fit1.state, forceenv=gravity)
    fit3 = od.fit(tracking, fit2.state, forceenv=gravity)

    def true_error(state):
        elapsed = (state.time - truth.time).to(u.s)
        true = tell.propagate(truth, elapsed, forceenv=gravity, output="pvt").pvt()
        return np.linalg.norm(state.position_vector - true.position_vector).to(u.m)

    print(f"Gauss                       {true_error(start):8.1f}")
    for name, fit in [("one pass, two-body", fit1), ("one pass, 8x8 gravity", fit2),
                      ("12 hours, 8x8 gravity", fit3)]:
        print(f"{name:27} {true_error(fit.state):8.1f}   rms {fit.rms:.2f}")

The last two are a best case, because the simulated satellite moves under the
same forces as the fit assumes. A real one doesn't quite.

More data can't fix the wrong forces
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Now fit the 12 hours with two-body motion:

.. jupyter-execute::

    wrong = od.fit(tracking, fit2.state)
    print(f"{true_error(wrong.state).to(u.km):.1f}, rms {wrong.rms:.0f}")

That is worse than Gauss's method did with three sightings. Over one pass the
Earth's shape hardly matters, but over 12 hours it moves the orbit a long
way, and no two-body orbit passes near all the measurements. The ``rms`` shows
it. With real tracking there is no true orbit to compare with, so the
residuals are how you tell.

``residuals`` has them as a structured quantity, with the same field names as
the measurements. :meth:`~tellurion.od.Fit.ephemeris` puts them in a table,
with the uncertainties:

.. jupyter-execute::

    fit3.ephemeris(elapsed=False)[:5]

Plot them. When the orbit and forces are right, they scatter around zero by
about their uncertainty. Any pattern means that something is missing:

.. jupyter-execute::

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, sharex=True, layout="constrained")
    for ax, fit, title in [(axes[0], wrong, "Two-body"),
                           (axes[1], fit3, "8x8 gravity")]:
        hours = (fit.measurements.time - truth.time).to_value(u.hour)
        ax.plot(hours, fit.residuals["elev"].to_value(u.arcsec), ".")
        ax.set(title=title, ylabel="Elevation residual (arcsec)")
    axes[1].set_xlabel("Time (hours)");

How good is the answer?
~~~~~~~~~~~~~~~~~~~~~~~

The uncertainty of the measurements makes the fitted state uncertain too.
``sigma`` is the 1-sigma uncertainty of each component of position and
velocity:

.. jupyter-execute::

    for fit in fit2, fit3:
        print(fit.sigma["position"].round(1), fit.sigma["velocity"].round(4))

All the tracking gives a better position than one pass, and a much better
velocity: a small error in velocity grows into a large distance in 12 hours,
so the later passes show it.

``covariance`` is the whole 6×6 matrix, which also says how the errors of the
components go together. Both assume that the forces are right. When ``rms``
is much more than 1, as for the two-body fit above, the real error is much
larger than ``sigma``:

.. jupyter-execute::

    print(np.linalg.norm(wrong.sigma["position"]).round(1),
          true_error(wrong.state).round(0))

When a fit fails
~~~~~~~~~~~~~~~~

A fit starts from the state you give and improves it step by step. If that
state is too far from the real orbit, the steps may not converge, which is an
error, or may lead to a wrong orbit, which has a large ``rms``. Fitting one
pass first, as above, is the usual remedy.

The measurements must also determine the orbit. They need at least six values,
and enough variety: the same direction measured many times is still one
direction.

API Reference
-------------

.. autofunction:: tellurion.od.simulate

.. autoclass:: tellurion.od.Measurements
   :members:
   :special-members: __getitem__, __add__

.. autofunction:: tellurion.od.gauss

.. autofunction:: tellurion.od.fit

.. autoclass:: tellurion.od.Fit
   :members:
