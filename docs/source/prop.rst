.. _propagation:

*************************************************************
Propagation
*************************************************************

Introduction
============

The :mod:`tellurion` module provides satellite orbital propagation using
multiple analytic and numerical methods. It supports:

* **Analytic propagators**: Keplerian (two-body), Brouwer-Lyddane (J2-J5 perturbations)
* **Semi-analytical propagator**: DSST (Draper Semi-analytical Satellite Theory) with full gravity model
* **Numerical integration**: Full gravity model with optional atmospheric drag
* **Event detection**: Eclipse, altitude termination, ground station visibility
* **Maneuvers**: Impulsive burns at given times or events (see :ref:`maneuvers`)
* **Flexible input**: Keplerian, circular, equinoctial, or Cartesian coordinates
* **One-step workflows**: Direct, callback and reusable ephemeris propagation
* **Two-step workflow**: Prepare a trajectory once, then sample it (see
  :ref:`prop-two-step`)

Getting Started
===============

One-Step Direct Propagation
---------------------------

Pass an initial state and requested times to :func:`tellurion.propagate`:

.. jupyter-execute::

    import astropy.units as u
    import tellurion as tell

    initial = tell.pvtcart([5740.1326835, 3314.06715, 0.,
                            -2.7508268, 4.7645718, 5.5016537],
                           tell.abstime('2025-01-01T00:00:00'))
    result = tell.propagate(initial, [5, 10, 15]*u.min,
                            propagator='numerical',
                            forceenv=tell.setgravity(2, 0),
                            mode='direct', output='pvt')
    print(result.initial_state)  # Scalar PVT at the initial epoch
    print(result.pvt())          # Initial state and reached requested samples
    table = result.ephemeris(elapsed=False)  # Create a table when needed
    print(result.final_state)  # Actual final state, even if terminated early
    print(result.termination_reason, result.unreached_times)

Direct, callback and ephemeris modes support Keplerian, numerical,
Brouwer-Lyddane, DSST, SGP4 and multibody propagators. DSST and Brouwer-Lyddane
also support mean state output; DSST defaults to mean and the others default
to osculating. ``mode='direct'`` is the default for an initial state. The
numerical propagator in direct mode advances between samples without
generating an interpolating ephemeris; ``result.trajectory`` is ``None``.
DSST in direct and callback modes integrates once and takes each requested
time from the integrator's step that contains it, so its cost hardly
depends on the number of samples.
The returned samples still consume memory, as do event logs when enabled.

**When to prefer direct mode:** Use it when the requested times are known
in advance and the resulting state and derivative series comfortably fit in
memory, for example for plotting or comparing trajectories. Numerical
propagation does not retain interpolation steps for later queries.

**When to avoid it:** For large sample or derivative series, use callback
mode to process samples without retaining them in the result. If you need
to query a trajectory repeatedly at additional times, use ephemeris mode
instead; direct mode has no reusable trajectory and another one-step call
must propagate again.

Times may be absolute or relative to the initial epoch (or to ``reftime`` if
given). Supply a scalar or a nonempty one-dimensional sequence on one side
of the initial epoch: nondecreasing and at or after it, or nonincreasing and
at or before it to propagate backward. This applies to every propagator,
including multibody. By default, scalar requests exclude the initial
state and sequence requests include it. Pass ``include_init=True`` or
``False`` to override this; ``True`` prepends the initial epoch unless it is
already the first requested time. A scalar request with ``include_init=False``
produces a scalar PVT for ``output='pvt'`` or a one-row table for
``output='et'``; sequences produce a PVT series or table. Two-step propagation (see
:ref:`prop-two-step`) includes the initial state by default, even for
scalar requests.
The Earth-orbit propagators interpret initial Cartesian coordinates in their
propagator frame; a supplied frame descriptor must match that frame. SGP4
uses a scalar SGP4 mean element set as input and transforms its TEME states
and event transition positions to the force environment's celestial frame.
The output frame is available as ``result.frame``. An ephemeris table records
it too, in ``table.meta["frame"]``, and states taken from the table with
``.pvt()`` are tagged with it.

For example, select DSST or Brouwer-Lyddane with an explicit state type:

.. jupyter-execute::

    dsst = tell.propagate(initial, [5, 10]*u.min, propagator='dsst',
                          forceenv=tell.setgravity(2, 0), state_type='osculating',
                          mode='direct', output='pvt')
    bl = tell.propagate(initial, [5, 10]*u.min, propagator='brouwer-lyddane',
                        forceenv=tell.setgravity(5, 0), state_type='mean',
                        mode='ephemeris', output='pvt')
    mean_state = bl.trajectory.at(7*u.min).states

For SGP4, supply a scalar ``MeanElementSetT``, made from a TLE (see
:ref:`from-tle`) or obtained from :func:`~tellurion.spacetrack_latest`;
``propagator='auto'`` selects SGP4:

.. not run: needs a Space-Track account

.. code-block:: python

    iss = tell.spacetrack_latest(25544, stclient=stclient)[25544]
    sgp4 = tell.propagate(iss, [5, 10]*u.min, mode='ephemeris', output='pvt')
    later = sgp4.trajectory.at(7*u.min).states

See :doc:`tutorials/sgp4` for why SGP4's mean elements aren't osculating ones
and how to start another propagator from an element set.

In direct and ephemeris modes, ``result.states`` contains reached requested
samples, or ``None`` if none were reached. If an event stops
propagation, the stop state is available as ``result.final_state``,
``termination_reason`` is ``'reentry'`` for the low-altitude stop or
``'altitude'`` for a stopping crossing, and remaining requested times are
in ``unreached_times``. Eclipse and
visibility transition outputs are in ``result.events``, under
``'sun transition'`` and ``'visibility'``. If supported STM or drag-parameter Jacobians are enabled,
``result.derivatives`` aligns with reached samples and
``result.final_derivatives`` describes the actual final state. The STM shape
is ``(6, 6)`` for a scalar request and ``(N, 6, 6)`` for a sequence; parameter
Jacobians have shapes ``(6, P)`` and ``(N, 6, P)``. Parameter names, the
reference time, and frame are included in the derivative object.

``result.initial_state`` is always a scalar PVT in the selected state type,
even when it is not included in the samples. ``result.pvt()`` returns the reached samples as a PVT, and
``result.ephemeris(...)`` creates a TimeSeries with the same options as
``PositionVelocityT.ephemeris(...)``. A scalar sample produces a one-row
table. These methods do not add the initial state: use ``include_init`` when
propagating to obtain the complete sampled sequence and aligned derivatives.
They raise ``ValueError`` if no samples were reached or retained. The
``output='et'`` option still creates ``result.states`` as a table immediately;
it also retains the PVT for ``result.pvt()`` and later table conversions.
Use ``output='pvt'`` to defer table creation until ``result.ephemeris()``.

One-Step Callback Propagation
-----------------------------

Use ``mode='callback'`` to process each reached sample without accumulating
the state and derivative series in the result:

.. jupyter-execute::

    def consume(state, derivatives):
        print(state.time, state.position_vector)
        if derivatives is not None:
            print(derivatives.stm)

    events = {'reentry': 125*u.km, 'eclipse': [], 'visibility': [], 'stm': True}
    result = tell.propagate(initial, [5, 10, 15]*u.min,
                            propagator='numerical',
                            forceenv=tell.setgravity(2, 0), events=events,
                            mode='callback', callback=consume,
                            include_init=False, output='pvt')
    print(result.final_state, result.termination_reason)

The callable is invoked synchronously as ``callback(state, derivatives)`` at
each reached requested time, in order, not at every Orekit integration step.
It receives a scalar PVT when ``output='pvt'`` or a one-row TimeSeries when
``output='et'`` (the default), with the same event labels as direct mode.
Derivatives are scalar :class:`~tellurion.PropagationDerivatives` objects, or
``None`` when not requested. Callback return values are ignored; exceptions
stop the run and propagate to the caller.

The same time ordering and ``include_init`` rules as direct mode apply. An
altitude stop between requested times is not delivered as a sample; it is
available in ``result.final_state`` and ``result.final_derivatives``. The
result's ``states``, ``derivatives``, and ``trajectory`` are ``None``, while
termination information and event transitions remain available. Callback
mode does not retain samples, so ``result.pvt()`` and ``result.ephemeris()``
raise ``ValueError``. ``result.initial_state`` and ``result.final_state``
remain available. The requested times, event
logs, and anything retained by the callback still consume memory.

**When to prefer callback mode:** Use it for large sample or derivative
series that can be processed incrementally, such as writing samples to a file
or updating summary statistics. It avoids retaining those series in the
result, provided the callback does not accumulate them itself.

**When to avoid it:** If you need the complete series in memory for analysis,
direct mode is simpler. Callback mode is also unsuitable for querying
additional times after the run without propagating again; use ephemeris mode
when reusable trajectory access is needed. A slow callback runs
synchronously and delays propagation.

.. _prop-one-step-ephemeris:

One-Step Ephemeris Propagation
------------------------------

Use ``mode='ephemeris'`` to generate a reusable bounded trajectory. The result
includes the reached requested samples, as in direct mode, and a
``result.trajectory`` that can be queried later:

.. jupyter-execute::

    events = {'reentry': 125*u.km, 'eclipse': [], 'visibility': [], 'stm': True}
    result = tell.propagate(initial, [5, 15]*u.min, mode='ephemeris',
                            propagator='numerical',
                            forceenv=tell.setgravity(2, 0), events=events,
                            include_init=False, output='pvt')
    print(result.derivatives.stm.shape)  # (2, 6, 6)

    sample = result.trajectory.at([12, 3]*u.min, output='pvt')
    print(sample.states.time)
    print(sample.derivatives.stm.shape)  # (2, 6, 6)
    one = result.trajectory.at(10*u.min)
    print(one.derivatives.stm.shape)     # (6, 6)

``at`` accepts scalar or nonempty one-dimensional absolute times or times
relative to the initial epoch. Queries may be out of order or repeated; their
order is preserved. The inclusive bounds are ``result.trajectory.start_time`` and
``result.trajectory.end_time``. An altitude termination shortens the upper bound to
the stop time, and out-of-bounds queries raise ``ValueError``. The original
run's unreached samples are listed in ``result.unreached_times``.
``at`` returns a :class:`~tellurion.PropagationSample`: ``states`` is a
scalar PVT or PVT series for ``output='pvt'`` (the default), or a TimeSeries
for ``output='et'``; ``derivatives`` contains the derivatives selected
when the ephemeris was generated. Table ``from epoch`` values are relative
to the first queried time, even for out-of-order queries. No new events are
detected by querying; event labels are evaluated
for the queried states and transition records remain in ``result.events``.
The requested sample times used in the original call must still be
monotonic, even though later queries may be in any order.

**When to prefer ephemeris mode:** Use it when you need states or derivatives
at additional times after the run, especially for repeated or out-of-order
queries over the same trajectory.

**When to avoid it:** Numerical ephemerides store integration data, so long
or high-accuracy runs can use substantial memory. Use direct mode for a known
series of manageable size, or callback mode for incremental processing.
Keplerian, Brouwer-Lyddane and SGP4 ephemerides evaluate the analytical
model rather than storing numerical interpolation steps. DSST ephemerides
store integration data. DSST mean output requires a second propagation;
ephemeris mode retains both physical and mean trajectories.

**Pickling:** an ephemeris-mode result pickles, for example to return it from
a ``multiprocessing`` worker or to cache it, with its samples, events and
derivatives. Its trajectory keeps its bounds, but evaluating it needs the
Orekit propagator, which can't be pickled, so ``at`` on an unpickled
trajectory raises ``RuntimeError``. To send or cache states at other times,
call ``at`` first and pickle the :class:`~tellurion.PropagationSample` it
returns. See :doc:`pickling`.

.. _prop-one-step-derivatives:

Requesting Derivatives
----------------------

For the Cartesian state :math:`x = [r, v]`, the state-transition matrix
is :math:`\Phi(t,t_0) = \partial x(t)/\partial x(t_0)`. It estimates the
effect of a small change in the initial state:
:math:`\delta x(t) \approx \Phi(t,t_0)\,\delta x(t_0)`. Orekit starts the
matrix at the identity and computes it along the nominal trajectory. Every
sampled matrix is relative to the initial epoch, not the previous sample.

Set ``'stm': True`` in ``events`` to request Cartesian state-transition
matrices for Keplerian, numerical, Brouwer-Lyddane, or multibody propagation.
To request a drag-parameter Jacobian in a numerical run, select the parameter
in :func:`~tellurion.dragforce`:

.. jupyter-execute::

    forceenv = tell.dragforce(tell.setgravity(2, 0), 'hp',
                             dragcoef=[1.0, True], dragarea=1.0)
    events = {'reentry': 125*u.km, 'eclipse': [], 'visibility': [], 'stm': True}
    result = tell.propagate(initial, [5, 15]*u.min, mode='ephemeris',
                            propagator='numerical', forceenv=forceenv,
                            events=events, include_init=False, output='pvt')
    print(result.derivatives.time)  # Times aligned with result.states
    print(result.derivatives.stm.shape)  # (2, 6, 6)
    print(result.derivatives.parameter_jacobian.shape)  # (2, 6, 1)
    derivatives = result.trajectory.at([7, 12]*u.min).derivatives
    print(derivatives.parameter_names)
    print(derivatives.parameter_jacobian.shape)  # (2, 6, 1)

For direct and ephemeris modes, ``result.derivatives`` aligns with reached
samples. Callback mode supplies scalar derivatives to each callback instead.
In every mode ``result.final_derivatives`` is evaluated at the actual final
state, including an altitude stop. Stop-state derivatives are evaluated at
the fixed stop epoch; they do not include event-time sensitivity. If neither
STM nor parameter derivatives are requested, these values are ``None``; if
only one is selected, the other matrix field is ``None``.

The following table applies to **one-step** propagation. Parameter-Jacobian
support, where available, applies to all three modes.

.. list-table:: One-step derivative support
   :header-rows: 1
   :widths: 23 14 14 14 35

   * - Propagator
     - Direct STM
     - Callback STM
     - Ephemeris STM
     - Parameter Jacobian
   * - Keplerian
     - Yes
     - Yes
     - Yes
     - No
   * - Numerical
     - Yes
     - Yes
     - Yes
     - Selected drag parameters
   * - Brouwer-Lyddane
     - Yes
     - Yes
     - Yes
     - No
   * - Multibody
     - Yes
     - Yes
     - Yes
     - No
   * - DSST
     - No
     - No
     - No
     - No
   * - SGP4
     - No
     - No
     - No
     - No

In direct mode, derivatives are returned for reached samples; callback mode
delivers them to the callback without retaining the series. Ephemeris mode
returns derivatives for reached samples and permits later bounded queries.
The two-step workflow instead exposes final derivatives on the prepared
generator; see :ref:`prop-two-step-stm`.

One-step DSST and SGP4 reject STM and selected drag-parameter Jacobian
requests. DSST's currently exposed matrices have not produced reliable
osculating Cartesian sensitivities in finite-difference checks, and SGP4's
native matrices require a frame and initial-state sensitivity treatment.
Keplerian and Brouwer-Lyddane reject selected drag-parameter Jacobians; they
do not use the numerical drag model. These requests raise ``ValueError``
rather than returning misleading matrices.

Matrices are NumPy arrays for Cartesian position and velocity in the
propagator frame (or the selected output frame for multibody), in SI
coordinates (meters and meters per second), with ``reference_time`` equal to
the initial epoch. STM rows and columns are
ordered ``x, y, z, vx, vy, vz``; its 3-by-3 blocks have units of 1, seconds,
inverse seconds, and 1. Parameter Jacobian rows use the same state order and
columns follow ``parameter_names`` (Orekit's selected parameter names);
their units are the state component's SI unit divided by the parameter's
unit. Only selected drag parameters are supported by this one-step interface.
These are osculating-state derivatives.

See :doc:`tutorials/state_transition_matrix` for an STM sensitivity check,
the STM in LVLH coordinates compared with the Clohessy–Wiltshire solution,
and a covariance transport example, and
:doc:`tutorials/force_model_sensitivity` for the STM with J2, a checked
drag-coefficient Jacobian, and an augmented covariance.

Choosing a Propagator
---------------------

The executed examples in the rest of this page start from this low Earth
orbit state:

.. jupyter-execute::

    import numpy as np
    import astropy.units as u
    import tellurion as tell

    initstate = tell.pvtcart([5740.1326835, 3314.06715, 0.,
                              -2.7508268, 4.7645718, 5.5016537],
                             tell.abstime('2025-01-01T00:00:00'))

:func:`tellurion.propagate` selects a propagator from the initial state type
and the force environment, or you can name one:

.. jupyter-execute::

    times = [2, 4, 6]*u.hour

    # Automatic selection
    result = tell.propagate(initstate, times)
    print(result.propagator)

    # Explicit selection
    kep = tell.propagate(initstate, times, propagator='keplerian')
    bl = tell.propagate(initstate, times, propagator='brouwer-lyddane',
                        forceenv=tell.setgravity(5, 0))
    dsst = tell.propagate(initstate, times, propagator='dsst',
                          forceenv=tell.setgravity(8, 8))
    num = tell.propagate(initstate, times, propagator='numerical',
                         forceenv=tell.setgravity(20, 20))
    for r in (kep, bl, dsst, num):
        print(f"{r.propagator:16} {r.final_state.position_vector.to(u.km)}")

Each propagator needs a suitable force environment; other combinations
raise `ValueError`:

* Keplerian uses only Earth's GM, so any Earth environment works.
* Brouwer-Lyddane uses the zonal harmonics :math:`J_2` to :math:`J_5`, so
  it needs a gravity field of degree 5 or more, e.g. ``setgravity(5, 0)``.
* Numerical and DSST need a gravity field from ``setgravity()``.
  ``setgravity(0, 0)`` gives point-mass gravity.

The initial state can be a :class:`~tellurion.PositionVelocityT` or an
element set (Keplerian, equinoctial or circular), including circular and
equatorial orbits; SGP4 needs a :class:`~tellurion.MeanElementSetT`.

.. _prop-numerical-controls:

Numerical Controls
------------------

:class:`tellurion.IntegratorOptions` sets the numerical controls used by
:func:`tellurion.propagate`, passed as ``integrator_options``. Omitting it
preserves the defaults below. Options are per run; changing one does not
change the defaults for other runs.

.. list-table:: Options and applicability
   :header-rows: 1
   :widths: 23 14 23 40

   * - Option
     - Default
     - Propagators
     - Meaning
   * - ``min_step``
     - ``None``: 0.001 s
     - Numerical, DSST
     - Minimum adaptive integration step.
   * - ``max_step``
     - ``None``: 1000 s numerical, one day DSST
     - Numerical, DSST
     - Maximum adaptive integration step.
   * - ``initial_step``
     - ``None``: 60 s numerical, one hour DSST
     - Numerical, DSST
     - Starting step size; subsequent steps are adapted by the integrator.
       ``None`` is brought within the minimum and maximum steps if they
       are set.
   * - ``position_tolerance``
     - 1e-6 m (1 µm)
     - Numerical, DSST
     - Position-error scale from which Orekit derives absolute and relative
       integration tolerances for the initial orbit.
   * - ``mean_conversion_tolerance``
     - ``None``
     - Brouwer-Lyddane
     - Dimensionless convergence threshold used in conversion from
       osculating to Brouwer-Lyddane mean elements. ``None`` tries 1e-10,
       then 1e-5 with a warning if that does not converge.
   * - ``mean_conversion_max_iterations``
     - 500
     - Brouwer-Lyddane
     - Maximum iterations allowed for each mean-element conversion.
   * - ``mean_conversion_damping``
     - ``None``
     - Brouwer-Lyddane
     - Fraction of each correction applied in the conversion, in (0, 1].
       ``None`` tries 1 (undamped), then 0.5 if that does not converge.

The four integration controls must be finite, positive scalar Astropy
quantities with time or length units as appropriate, and
``min_step <= initial_step <= max_step``; the step controls may also be
``None``, for the propagator's default. DSST integrates slowly varying mean
elements, so it takes longer steps by default: over 30 days with an 8 × 8
field, one-day steps ran two to three times faster than 1000 s steps and
changed positions by under 0.1 mm. With drag, DSST's results after a year
differed by 0.1 to 2 km between the step limits and tolerances tried, with
no setting settling towards the others; that is small next to the
uncertainty of the atmosphere's density, and one-day steps took half the
time. The conversion tolerance must be
``None`` or a finite positive number, the iteration limit a positive integer, and the
damping ``None`` or a number in (0, 1].
Quantities are stored in seconds or meters. Options are immutable; create a
new object to change them.

Setting options
~~~~~~~~~~~~~~~

Specify only the options to change; the others keep their defaults. Any
compatible units are accepted:

.. jupyter-execute::

    # Defaults
    default = tell.IntegratorOptions()

    # Change one option
    capped = tell.IntegratorOptions(max_step=5*u.min)

    # Change several integration options
    tight = tell.IntegratorOptions(
        min_step=0.01*u.s,
        max_step=300*u.s,
        initial_step=30*u.s,
        position_tolerance=0.1*u.um,
    )

    # Mean-conversion options, for Brouwer-Lyddane
    conversion = tell.IntegratorOptions(
        mean_conversion_tolerance=1e-12,
        mean_conversion_max_iterations=200,
    )

    # Derive a variant by copying an existing object
    import dataclasses
    looser = dataclasses.replace(tight, position_tolerance=1*u.mm)

    print(tight.max_step)   # stored in seconds

    result = tell.propagate(initstate, [6, 12]*u.hour, propagator='numerical',
                            forceenv=tell.setgravity(20, 20),
                            integrator_options=tight)

Numerical and DSST integration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Both use an adaptive Dormand-Prince integrator. It chooses steps between the
minimum and maximum according to its error estimates; ``initial_step`` is
only the starting choice. These are **internal integration steps**, not
the times requested from ``tell.propagate``. In particular, ``max_step``
does not set the spacing of returned samples or configure event-detector
checking intervals.

For example, to cap internal steps at five minutes while keeping the other
defaults:

.. jupyter-execute::

    options = tell.IntegratorOptions(max_step=300*u.s)
    result = tell.propagate(initstate, [10, 40]*u.min, propagator='numerical',
                            forceenv=tell.setgravity(20, 20),
                            integrator_options=options, output='pvt')
    print(result.states.time.iso)

The same integration controls apply to both the osculating and mean runs
when DSST mean output requires two propagations.

Start with the defaults and vary one control at a time:

* **Position tolerance:** A smaller value generally makes the integrator
  work harder; a larger one may be faster but less precise. Orekit derives
  tolerances for the state components from this scale and the initial orbit.
  These are local error estimates, not a guarantee of final position error.
  For numerical propagation with an 8 × 8 field over 30 days, compared with
  a tolerance of 1 nm, the default of 1 µm left 5 cm in low Earth orbit,
  0.2 m for a geostationary transfer orbit, and 1.5 m for an elliptical
  orbit of 160 km by 20,250 km; 1 mm, the default before 0.2.3, left about
  13 times as much for each factor of ten, 110 m to 1.7 km, in 60 to 80%
  of the run time. With drag, results stop converging at a few millimeters
  to centimeters, however tight the tolerance. DSST barely responds to the
  tolerance with the default steps, whose 1000 s cap limits it instead
  (`#119 <https://github.com/liamh/tellurion/issues/119>`_).
* **Maximum step:** Reduce it if a convergence comparison suggests that
  limiting step size matters for the trajectory or quantities of interest.
  A smaller cap generally costs more time and, for stored numerical/DSST
  ephemerides, can increase memory use.
* **Minimum step:** Lower it only if the integrator needs smaller steps to
  meet its tolerances; this can substantially increase runtime. An
  integration that cannot proceed within the allowed limits can fail.
* **Initial step:** Adjust it if the default is unsuitable near the start;
  the adaptive integrator subsequently chooses its own steps. Keep it
  between the minimum and maximum.

To assess a choice, repeat the same propagation with a tighter position
tolerance and, separately, a smaller maximum step. Compare position and
velocity at the same epochs and any relevant event times or derivatives.
Choose settings whose changes are acceptably small for the application.
This tests numerical sensitivity, not physical accuracy: force-model
uncertainty and initial-state error remain, and DSST's averaged model differs
from numerical integration. Compare osculating states when comparing physical
trajectories.

Brouwer-Lyddane mean conversion
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Brouwer-Lyddane is analytic, so it does not use integration step controls.
It does use an iterative conversion from osculating to mean elements when
building the propagator. If ``state_type='mean'``, Tellurion also performs
that conversion for output states. Both use the following controls:

.. jupyter-execute::

    options = tell.IntegratorOptions(
        mean_conversion_tolerance=1e-12,
        mean_conversion_max_iterations=500,
    )
    result = tell.propagate(initstate, [6, 12]*u.hour,
                            propagator='brouwer-lyddane',
                            forceenv=tell.setgravity(5, 0),
                            state_type='mean', integrator_options=options)
    print(result.state_type)

The conversion tolerance is a dimensionless scale for Orekit's convergence
tests on the element corrections; it is not an error in meters or a bound
on the propagated trajectory. A smaller threshold requires closer
convergence and can take more iterations or fail to converge. The iteration
limit is a cap, not a target: increasing it may help a slowly converging
conversion but does not guarantee success. Relaxing the threshold may allow
convergence at the expense of conversion precision.

Start with the defaults. If conversion fails, examine the orbit and model
assumptions as well as the iteration limit; do not assume that increasing
the limit fixes every failure. For near-circular orbits, see
`Near-circular orbits`_ below, which also covers the damping. If changing
any control, compare the resulting mean elements and corresponding
propagated states at relevant epochs with a tighter, converged run. Mean
elements are model-specific.

To see how closely a conversion converged, propagate to the initial epoch
and compare with the initial state; a fully converged mean orbit reproduces
it. Across 282 orbits, from low Earth orbit to geostationary, with
eccentricities 0 to 0.6 and inclinations 0.5° to 120°, a tolerance of 1e-10
left a median 0.5 mm (8.7 mm at most), 1e-12 a few micrometers, and 1e-5 a
median 36 m (637 m at most), with no noticeable change in run time.

So by default Tellurion converts at 1e-10. About 3% of those orbits,
mostly near-circular and near-equatorial, converge only at the looser
1e-5, which stops the iteration before it starts to cycle; for them it
falls back to 1e-5 and warns, giving how far the result is from the
initial state (22 to 378 m in the scan). A tolerance you set is used alone,
without the fallback. To check a conversion:

.. jupyter-execute::

    check = tell.propagate(initstate, 0*u.s, propagator='brouwer-lyddane',
                           forceenv=tell.setgravity(5, 0),
                           integrator_options=options, output='pvt')
    offset = check.final_state.position_vector - initstate.position_vector

Near-circular orbits
~~~~~~~~~~~~~~~~~~~~

Orekit converts to mean elements by fixed-point iteration: it adjusts the
mean elements by the difference between the osculating elements they give
and the target. For some near-circular orbits, with osculating eccentricity
of about 0.001 to 0.002 in low Earth orbit, J2's short-period change in
eccentricity is as large as the eccentricity itself. The undamped iteration
then cycles between two eccentricities instead of converging. Applying only
part of each correction, ``mean_conversion_damping``, often converges, to a
mean orbit that reproduces the osculating one. By default Tellurion tries
the undamped conversion and then damping 0.5. If neither converges, it
raises `ValueError`.

Many of these failures come from the Orekit bug described under
`Brouwer-Lyddane (zonal perturbations)`_: according to its report, one of
the wrong coefficients makes the iteration fail for near-circular inclined
orbits, and with it corrected such orbits converge.

If the conversion fails, try in this order:

1. Raise ``mean_conversion_max_iterations``, for example to 2000. With the
   default damping, this converged for some orbits that failed at 500.
2. Set a fixed, smaller damping, such as 0.25. Each iteration then corrects
   less, so it needs more iterations and stops further from the solution
   at a given tolerance; tighten ``mean_conversion_tolerance`` too, for
   example to 1e-10. This helps in some cases, but in tests it also failed
   for an orbit that the default damping converged.
3. Check the result as described above, by propagating to the initial
   epoch.
4. Otherwise use the numerical or DSST propagator. Some states, such as
   e = 0.0015 at 28.5° inclination in a 540 km orbit, have no
   Brouwer-Lyddane mean orbit that any damping from 1 to 0.05 finds.

For example:

.. jupyter-execute::

    options = tell.IntegratorOptions(
        mean_conversion_max_iterations=2000,
        mean_conversion_damping=0.25,
        mean_conversion_tolerance=1e-10,
    )
    result = tell.propagate(initstate, [6, 12]*u.hour,
                            propagator='brouwer-lyddane',
                            forceenv=tell.setgravity(5, 0),
                            integrator_options=options)

This advice comes from tests on about 30 low Earth orbits; it describes
what tends to help, not what is guaranteed to.

A state transition matrix needs one more conversion, inside Orekit's STM
computation. It is undamped, with Orekit's own tolerance (1e-13) and
iteration limit (200), which Tellurion cannot change. When it would not
converge, requesting ``'stm'`` raises `ValueError` before propagation, even
if the propagation itself succeeds with damping.

Unsupported options
~~~~~~~~~~~~~~~~~~~

Non-default conversion controls, including damping, are rejected for
numerical and DSST runs; non-default integration controls are rejected for
Brouwer-Lyddane. With ``propagator='auto'``, this check applies to the
selected propagator. Passing
any ``IntegratorOptions`` to Keplerian or SGP4 is rejected, even if it
contains only defaults. Multibody propagation uses separate tolerance and
step arguments; these options do not apply to it.

.. _prop-two-step:

Two-Step Propagation
--------------------

Two-step propagation separates preparing a trajectory from sampling it.
:func:`tellurion.prepare` propagates over a fixed span and returns a
*generator*, a dictionary holding the prepared trajectory and its records.
:func:`tellurion.propagate` then samples the generator at any times within
that span, as many times as needed.

It is fully supported, but one-step propagation is the better default, and
the examples on this page use it. A one-step call needs no span chosen in
advance, since the run ends at the last requested time, and its result keeps
states, events, termination and derivatives together. For repeated queries of
one trajectory, one-step ephemeris mode does what a generator does.

Two steps are still useful when:

* you want to fix the propagated span separately from the sample requests,
  and then sample it several times with different times or output formats;
* you want the generator's records, such as the effective integrator options
  in ``gen['integrator_options']``;
* you want only the final state transition matrix (see below);
* existing code uses it.

For example:

.. jupyter-execute::

    # Step 1: prepare a trajectory for one day
    gen = tell.prepare(initstate, 1.0*u.day, propagator='numerical',
                       forceenv=tell.setgravity(20, 20))
    print(gen['integrator_options'])

    # Step 2: sample it, as often as needed
    ephemeris = tell.propagate(gen, [0.5, 0.75, 1.0]*u.day, output='et')
    early = tell.propagate(gen, [10, 20, 30]*u.min, output='pvt')
    ephemeris.pprint_all(max_width=-1)

``propagate(gen, ...)`` returns the samples directly, as a PVT or a table,
rather than a :class:`~tellurion.PropagationResult`. Its defaults also
differ: it includes the initial state, even for scalar time requests. See
`One-Step Direct Propagation`_ for the one-step ``include_init`` rules.

``prepare``'s second argument sets the end of the prepared propagation. It is
read by :func:`~tellurion.abstime` relative to the initial epoch, like the
times given to :func:`~tellurion.propagate`: a duration (negative to
propagate backward), including a number of seconds or a string such as
``'1d 2hr'``, or an absolute time:

.. jupyter-execute::

    gen = tell.prepare(initstate, 6*u.hour)
    gen = tell.prepare(initstate, '2025-01-01T06:00:00')

Numerical and DSST ``prepare`` need a nonzero span; one-step
:func:`~tellurion.propagate` accepts a zero span with every propagator.

``prepare`` takes the same ``propagator``, ``forceenv``, ``events``,
``state_type`` and ``integrator_options`` arguments as one-step propagation.
The generator records the results under these keys:

* ``gen['sun transition']``, ``gen['moon eclipse']`` and
  ``gen['visibility'][name]``: eclipse and visibility transitions, when
  requested. ``gen['max elevation'][name]``
  contains requested maxima, or ``None`` if there were none, and
  ``gen['visible by eye'][name]`` and ``gen['condition'][name]`` requested
  transitions likewise. ``gen['closest approach'][name]``,
  ``gen['line of sight'][name]`` and ``gen['distance'][name]`` have the events
  with other satellites.
* ``gen['altitude']``: requested crossings, or ``None`` if there were none;
  ``gen['latitude']``, ``gen['longitude']`` and ``gen['beta angle']`` likewise.
  ``gen['reentry']`` and ``gen['collision']``: the stop at that limit, only
  when it occurred.
* ``gen['state_type']``: the selected state type.
* ``gen['integrator_options']``: the effective options for numerical, DSST
  and Brouwer-Lyddane runs.
* ``gen['final']``: the final state transition matrix and parameter
  Jacobian, when requested (see below).

If ``prepare`` stopped at a reentry limit or altitude crossing, the generator
covers only the time up to the stop: :func:`~tellurion.propagate` raises
``ValueError`` for later times (earlier times, for a backward run). Analytical propagators
(Keplerian, Brouwer-Lyddane, SGP4) still give states beyond the prepared span
when there was no stop; numerical and DSST generators cover only the
prepared span.

.. _prop-two-step-stm:

Final state transition matrix
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In two-step propagation, request the final state transition matrix by
setting ``'stm': True`` in the ``events`` dictionary:

.. jupyter-execute::

    events = {
        'reentry': 125.0*u.km,
        'eclipse': [],
        'visibility': [],
        'stm': True,
    }
    gen = tell.prepare(initstate, 6*u.hour, events=events,
                       forceenv=tell.setgravity(20, 20),
                       propagator='numerical')

``prepare`` performs propagation, and the final STM is available immediately
in ``gen['final']``. It describes the actual final state, including an
altitude stop:

.. jupyter-execute::

    phi = gen['final']['stm']
    print(phi.shape)

If drag-parameter partial derivatives are enabled in the force model, the
final parameter Jacobian is also stored, with one column per selected
parameter, named ``'drag coefficient'`` or ``'drag area'``. Area derivatives
are per m²:

.. jupyter-execute::

    drag = tell.dragforce(tell.setgravity(2, 0), 'hp',
                          dragcoef=2.2, dragarea=[1.0, True])
    gen = tell.prepare(initstate, 6*u.hour, events=events, forceenv=drag,
                       propagator='numerical')
    pjac = gen['final']['parameters jacobian']
    names = gen['final']['parameter names']
    print(names, pjac.shape)

Only the numerical propagator provides drag-parameter derivatives, and the
DSST and SGP4 propagators provide no derivatives; requesting them raises
`ValueError`.

Use the STM to estimate sensitivity of final Cartesian state to small changes
in the initial Cartesian state. Later calls to ``propagate(gen, ...)`` sample
the prepared trajectory; they do not replace this matrix with sampled STMs.
For derivatives at requested times, use one-step propagation; see
:ref:`prop-one-step-derivatives`.

.. _propagators:

Propagators
===========

Keplerian (Two-Body)
--------------------

The simplest analytic propagator using two-body dynamics (no perturbations).

**When to use:**

* Quick estimates
* No perturbations needed
* All orbit types (LEO, GEO, highly elliptical)
* Circular and equatorial orbits

**Characteristics:**

* The default force environment is sufficient, so ``forceenv`` need not be explicitly specified
* Osculating elements match the orbit at initial epoch only

**Example:**

.. jupyter-execute::

    result = tell.propagate(initstate, 0.5*u.day, propagator='keplerian')
    result.states

Brouwer-Lyddane (zonal perturbations)
-------------------------------------

Analytic propagator with mean element theory accounting for second through
fifth-order zonal harmonics (:math:`J_2` through :math:`J_5`). Specifically designed to handle circular
and equatorial orbits.

.. warning::

   Orekit's Brouwer-Lyddane, from 12.2 through at least 14.0, has five
   wrong coefficients in its short-period corrections
   (`Orekit issue 2043 <https://gitlab.orekit.org/orekit/orekit/-/issues/2043>`_,
   not yet fixed). Its osculating states are therefore kilometers from
   numerical propagation within an orbit: with the same J2-J6 field, 15 to
   29 km in low Earth orbit, where Orekit's Eckstein-Hechler theory is within
   100 m; 9 km for a GNSS orbit and 3 km for a geostationary one over a day,
   with J2 only. Its velocities are wrong too, by 12 to 20 m/s in three low
   orbits with J2 only, and don't match the rate at which its own positions
   change, by up to 29 to 36 m/s. The same error makes the osculating-to-mean conversion fail
   for some near-circular orbits. Until Orekit is fixed, use numerical or
   DSST propagation where kilometers matter
   (`#109 <https://github.com/liamh/tellurion/issues/109>`_).

**When to use:**

* Rough propagation with zonal effects, until the Orekit bug in the warning
  above is fixed
* Perturbation effects important (:math:`J_2` precession of the node, etc.)
* Circular or equatorial orbits (key advantage over Keplerian)

**Characteristics:**

* Accounts for :math:`J_2` through :math:`J_5` zonal harmonic perturbations,
  so it needs a gravity field of degree 5 or more
* Uses osculating-to-mean element conversion, which can fail for some
  near-circular orbits; see `Near-circular orbits`_
* Much more accurate than Keplerian for perturbed orbits
* Robust handling of singular coordinate cases

**Advantages over Keplerian:**

* Includes :math:`J_2` through :math:`J_5` geopotential perturbations
* Handles circular orbits (:math:`e=0`) naturally
* Handles equatorial orbits (:math:`i=0`) naturally

**Example with Elliptical Orbit:**

.. jupyter-execute::

    forceenv = tell.setgravity(5, 0)  # J2-J5 gravity model
    result = tell.propagate(initstate, 0.5*u.day,
                            forceenv=forceenv,
                            propagator='brouwer-lyddane')

The examples for circular and equatorial orbits use two of the
:ref:`sample orbits <sample-orbits>`:

.. jupyter-execute::

    leo_pvt = tell.sample_orbit("leo1").pvt()  # circular, 350 km
    geo_pvt = tell.sample_orbit("geo1").pvt()  # geostationary

**Handling Circular Orbits:**

For circular orbits, pass initial state in circular element form:

.. jupyter-execute::

    # LEO circular orbit - convert to circular elements first
    initstate_circ = leo_pvt.circular()
    result = tell.propagate(initstate_circ, 0.5*u.day,
                            forceenv=forceenv,
                            propagator='brouwer-lyddane')

**Handling Equatorial Orbits:**

For equatorial orbits, pass initial state in equinoctial element form:

.. jupyter-execute::

    # GEO equatorial orbit - convert to equinoctial elements
    initstate_eq = geo_pvt.equinoctial()
    result = tell.propagate(initstate_eq, 0.5*u.day,
                            forceenv=forceenv,
                            propagator='brouwer-lyddane')

DSST (Semi-Analytical)
----------------------

Semi-analytical propagator using Draper Semi-analytical Satellite
Theory. It integrates the slowly varying mean elements, averaging out the
short-period effects of the perturbations, and supports a full gravity
model.

**When to use:**

* Mean elements wanted over a long arc, with a full gravity model (not
  just :math:`J_2`--:math:`J_5`)
* Long arcs at medium and high altitudes, such as navigation and
  geostationary orbits
* All orbit types including circular and equatorial

Tellurion adds Orekit's second-order :math:`J_2^2` secular terms (the Zeis
model) to DSST's zonal terms. Without them, ``leo2``'s orbit plane drifted
14 km from numerical propagation's in 30 days.

In low Earth orbit, DSST's osculating states still drift along-track from
numerical propagation's: after 30 days with an 8 × 8 field, by 57 km for
``leo2``, and after a year by 690 km. DSST derives its mean elements from
the initial osculating state through its short-period model, and an error
of a meter in the mean semimajor axis gives 140 m of drift a day in low
orbit (`#253 <https://github.com/liamh/tellurion/issues/253>`__). For
``gps1`` they agree within 0.4 km after a year. See `Run Time`_ for how long
each takes.

With drag in low orbit, the decay rates also differ, and after a year the two
are on opposite sides of the orbit
(`#256 <https://github.com/liamh/tellurion/issues/256>`__). The likely cause
is in Orekit's short-period terms for drag
(`Orekit issue 2058 <https://gitlab.orekit.org/orekit/orekit/-/issues/2058>`_,
`Orekit issue 2059 <https://gitlab.orekit.org/orekit/orekit/-/issues/2059>`_),
so use numerical propagation when drag matters.

**Characteristics:**

* Full spherical harmonic gravity model support
* Accounts for zonal and tesseral harmonics
* Semi-analytical (not pure analytic)
* Handles all singular coordinate cases
* Mean output by default (see `Mean and Osculating States`_)

**Advantages over Brouwer-Lyddane:**

* Supports full tesseral harmonics
* More accurate for long-term propagation
* Better for higher-degree gravity models

**Example:**

.. jupyter-execute::

    forceenv = tell.setgravity(8, 8)  # 8x8 gravity model
    result = tell.propagate(initstate, 2.0*u.day,
                            forceenv=forceenv,
                            propagator='dsst')

**Long-Term Propagation Example:**

.. jupyter-execute::

    # Propagate for one month with DSST, with zonal terms to degree 8
    times = np.linspace(1.0*u.day, 30.0*u.day, 30)
    result = tell.propagate(initstate, times,
                            forceenv=tell.setgravity(8, 0),
                            propagator='dsst', output='et')
    result.states[-5:]

**Handling Circular Orbits:**

For circular orbits, convert to circular elements first:

.. jupyter-execute::

    initstate_circ = leo_pvt.circular()
    result = tell.propagate(initstate_circ, 0.5*u.day,
                            forceenv=forceenv,
                            propagator='dsst')

**Handling Equatorial Orbits:**

For equatorial orbits, convert to equinoctial elements:

.. jupyter-execute::

    initstate_eq = geo_pvt.equinoctial()
    result = tell.propagate(initstate_eq, 0.5*u.day,
                            forceenv=forceenv,
                            propagator='dsst')

Numerical Integration
---------------------

Full numerical integration with configurable gravity model and optional
atmospheric drag.

**When to use:**

* High accuracy required (short propagation periods)
* Atmospheric drag significant (low altitude orbits)
* Custom force models
* All orbit types including circular and equatorial

**Characteristics:**

* Highest accuracy
* Configurable gravity degree/order
* Optional drag force model
* Handles all singular coordinate cases

**Example:**

.. jupyter-execute::

    forceenv = tell.setgravity(20, 20)  # 20x20 gravity model
    result = tell.propagate(initstate, 0.5*u.day,
                            forceenv=forceenv,
                            propagator='numerical')

**With Atmospheric Drag:**

.. jupyter-execute::

    forceenv = tell.setgravity(20, 20, mass=1000.0)
    forceenv = tell.dragforce(forceenv, dragcoef=2.2, dragarea=1.0)
    result = tell.propagate(initstate, 0.5*u.day,
                            forceenv=forceenv,
                            propagator='numerical')

Force Environments
==================

``forceenv`` describes Earth gravity, spacecraft mass, and optionally drag and
the gravity of the Sun, Moon and planets (see :ref:`third-bodies`);
it does not configure integration controls, events or output frames.
:func:`tellurion.setgravity` and :func:`tellurion.dragforce` return immutable :class:`tellurion.ForceEnvironment`
objects. A configuration can also be constructed directly:

.. jupyter-execute::

    env = tell.ForceEnvironment(
        gravity_degree=20, gravity_order=20, mass=1000*u.kg,
        drag=tell.DragOptions(model='hp', coefficient=2.2, area=1*u.m**2),
    )
    result = tell.propagate(initial, [5, 10]*u.min,
                            forceenv=env, propagator='numerical', output='pvt')

Numeric mass and area are interpreted as kg and m². Supported drag models are
``'hp'``, ``'dtm'`` and ``'msis'``. ``coefficient_selected`` and
``area_selected`` request drag-parameter derivatives where supported.
To derive a new configuration without changing the original, use
``dataclasses.replace`` or ``dragforce``. For a ``ForceEnvironment``, each
propagation builds its own resolved environment of Orekit objects. Legacy
environment dictionaries are converted at the API boundary and remain
accepted, with their existing shared-object behavior.
Legacy keys can be read from a ``ForceEnvironment``, but configuration
attributes cannot be assigned. Do not mutate objects obtained through legacy
keys: propagation builds fresh objects from the typed configuration. Prefer
the typed attributes for new code.

``central_body`` defaults to ``"Earth"``. ``"Moon"`` may also be specified
in a configuration, along with an optional nonempty ``gravity_model`` name,
but Moon-centered propagation and explicit gravity model selection are not
implemented yet. Resolving or propagating with either raises ``ValueError``;
no Earth gravity model is substituted. Moon configurations cannot request
Earth atmospheric drag or the separate barycentric ``point_mass_bodies`` mode.
An unset ``gravity_model`` preserves the existing Earth model selection.
For barycentric point-mass propagation, the default ``central_body`` does not
select an attraction center; the listed bodies determine the forces.

The default environment and automatic propagator selection are unchanged.
The default environment corresponds to ``setgravity(0, 0)``. For analytic
two-body motion, give ``propagator="keplerian"``.
For multibody propagation, configure ``point_mass_bodies`` instead; see
:ref:`multibody`.

.. _third-bodies:

Gravity of the Sun and Moon
---------------------------

Numerical and DSST propagation can add the gravity of the Sun, the Moon and the
planets to the Earth's gravity field and drag. Name them in ``third_bodies``:

.. jupyter-execute::

    earth_only = tell.ForceEnvironment(8, 8)
    with_bodies = tell.ForceEnvironment(8, 8, third_bodies=("Sun", "Moon"))

    for env in (earth_only, with_bodies):
        result = tell.propagate(tell.sample_orbit("geo1"), 60*u.day,
                                forceenv=env, propagator='dsst')
        print(env.third_bodies, result.final_state.kepler().elements["inc"].to(u.deg))

They matter most in high orbits. Here they tilt a geostationary orbit by 0.17°
in 60 days, and the Earth's gravity field alone by 0.002°. This is the drift
that north-south stationkeeping corrects.

The default is none. :func:`~tellurion.dragforce` and ``dataclasses.replace``
keep them, so you can add drag afterward. The state transition matrix from
numerical propagation includes them. The Keplerian, Brouwer-Lyddane and SGP4
propagators raise ``ValueError`` if you ask for them.

``third_bodies`` and ``point_mass_bodies`` are different, and can't be combined.
``third_bodies`` perturb an orbit about the Earth, and the calculation is
centered on the Earth. ``point_mass_bodies`` selects multibody propagation about
the solar system's barycenter, for trajectories that leave the Earth; see
:ref:`multibody`.

.. _earth-model:

Earth model (reference ellipsoid)
---------------------------------

The Earth's reference ellipsoid is specified in one way throughout
Tellurion: an ``earth_model`` name, either ``"iers2010"`` (the default,
``tell.DEFAULT_EARTH_MODEL``) or ``"wgs84"``. Letter case and surrounding
spaces are ignored, and the name is stored in lowercase; any other value
raises ``ValueError``.

.. list-table::
   :header-rows: 1
   :widths: 20 30 22 28

   * - Model
     - Equatorial radius
     - Flattening
     - Source
   * - ``"iers2010"``
     - 6378136.6 m
     - 1/298.25642
     - IERS Conventions (2010)
   * - ``"wgs84"``
     - 6378137.0 m
     - 1/298.257223563
     - World Geodetic System 1984

The name is given in two places:

* **The force environment**, ``ForceEnvironment(earth_model=...)`` or
  ``setgravity(..., earth_model=...)``.
  Everything computed with that ``forceenv`` uses it: the ``altitude``,
  ``eclipse`` and ``visibility`` events, the placement of a
  :class:`~tellurion.Station` given in LLA, including the geoid used for an
  orthometric station height (see :ref:`station-height`),
  station observations, and orbital-element altitudes. It applies equally to
  Earth-orbit and multibody propagation.
* **The geodetic functions**,
  :func:`~tellurion.geodetic_to_earth_fixed`,
  :func:`~tellurion.earth_fixed_to_geodetic` and
  :func:`~tellurion.geoid_height`, take their own ``earth_model``
  keyword (see :ref:`geodetic-coordinates`). They do not use a force
  environment and do not infer the model from a state or its frame.

The two default to the same model. If you choose a non-default model for
propagation, pass the environment's value to the conversion functions too, so
that a ground track's altitude agrees with the altitude events:

.. jupyter-execute::

    env = tell.setgravity(2, 0, earth_model="wgs84")
    result = tell.propagate(initial, times, forceenv=env, output="pvt")
    itrf = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)
    track = tell.earth_fixed_to_geodetic(result.pvt().transform_to(itrf),
                                         earth_model=env.earth_model)

The Earth model selects a shape only. The Earth-fixed frame is always
Orekit's ITRF under IERS 2010 conventions, and no datum or plate-motion
transformation is applied. It does not change the gravity field or the
point-mass force model. An Astropy ``EarthLocation`` used as a station keeps
its Cartesian position whatever the Earth model, because Astropy has already
converted it with its own ellipsoid (WGS84 unless another was given); see
:ref:`astropy-sites` for a caveat about heights from ``EarthLocation.of_site``. For
example, both of these use WGS84 for all Earth geometry:

.. jupyter-execute::

    earth_env = tell.setgravity(2, 0, earth_model="wgs84")
    multibody_env = tell.ForceEnvironment(
        point_mass_bodies=("Sun", "Earth", "Moon"), earth_model="wgs84")

Force Model Recipes
===================

Use these practical force-environment recipes as starting points.
See :doc:`tutorials/numerical_propagation` for what the gravity field and
drag do to an orbit, a propagator comparison, and choosing integrator
tolerances.

Two-Body Baseline
-----------------

Use analytic Keplerian propagation with no perturbation model:

.. jupyter-execute::

    result = tell.propagate(initstate, 1.0*u.day, propagator='keplerian')

J2-J5 Analytic Screening
------------------------

Capture dominant zonal perturbations with Brouwer-Lyddane:

.. jupyter-execute::

    forceenv = tell.setgravity(5, 0)  # J2-J5 zonal terms
    result = tell.propagate(initstate, 2.0*u.day,
                            forceenv=forceenv,
                            propagator='brouwer-lyddane')

DSST Long Arcs
--------------

Use DSST to follow the mean elements over longer arcs with a gravity field
that includes tesseral terms:

.. jupyter-execute::

    forceenv = tell.setgravity(8, 8)
    result = tell.propagate(initstate, 2.0*u.day,
                            forceenv=forceenv,
                            propagator='dsst')

Numerical + Drag (LEO)
----------------------

Use numerical propagation when atmospheric drag is mission-significant:

.. jupyter-execute::

    forceenv = tell.setgravity(20, 20, mass=1000.0)
    forceenv = tell.dragforce(forceenv, atmdensname='hp',
                             dragcoef=2.2, dragarea=1.0)
    result = tell.propagate(initstate, 1.0*u.day,
                            forceenv=forceenv,
                            propagator='numerical')

``atmdensname`` can be ``'hp'`` (Harris-Priester), ``'dtm'`` (DTM2000), or
``'msis'`` (NRLMSISE00).

.. _propcomp:

Propagator Comparison
=====================

Quick reference for choosing a propagator:

.. list-table::
   :header-rows: 1
   :widths: 20, 15, 15, 25, 20

   * - Propagator
     - Accuracy
     - Max Gravity
     - Best For
     - Duration

   * - Keplerian
     - ★★☆☆☆
     - None
     - Quick estimates
     - Any

   * - Brouwer-Lyddane
     - ★★☆☆☆ (Orekit bug, see above)
     - J2-J5 only
     - Mean elements, rough zonal effects
     - Days

   * - DSST
     - ★★★★☆ medium and high orbits; ★★☆☆☆ LEO (`#253 <https://github.com/liamh/tellurion/issues/253>`__)
     - Full (20x20+)
     - Mean elements; long arcs at medium and high altitudes
     - Any

   * - Numerical
     - ★★★★★
     - Full (20x20+)
     - High accuracy, drag
     - Any

Run Time
--------

How long DSST and numerical propagation take, with the same force model
and default settings, 121 requested times, and the default altitude limit.
Each time is from a single run, single-threaded, so expect variations of
about 20%:

.. list-table::
   :header-rows: 1

   * - Orbit, force model, arc
     - DSST, mean
     - DSST, osculating
     - Numerical
   * - ``leo2``, 8 × 8, 30 days
     - 1.1 s
     - 2.1 s
     - 2.0 s
   * - ``leo2``, 8 × 0 with drag, 30 days
     - 8.1 s
     - 4.7 s
     - 3.4 s
   * - ``leo2``, 8 × 8, 365 days
     - 7.9 s
     - 6.3 s
     - 15.8 s
   * - ``leo2``, 8 × 8 with drag, 365 days
     - 102 s
     - 85 s
     - 49 s
   * - ``gps1``, 8 × 8, 365 days
     - 4.0 s
     - 3.3 s
     - 2.6 s

DSST is faster only over long arcs in low orbit without drag, where
numerical propagation takes many steps per day. Drag makes DSST slower,
since it averages the drag force by numerical quadrature over each orbit,
and at high altitudes numerical propagation's steps are already long.

Input Coordinate Systems
========================

All propagators accept initial states in multiple coordinate representations:

Cartesian (Position-Velocity)
------------------------------

Traditional Cartesian coordinates (x, y, z, vx, vy, vz):

.. jupyter-execute::

    pvt = tell.pvtcart([5740.1, 3314.1, 0., -2.75, 4.76, 5.50],
                       tell.abstime('2025-01-01T00:00:00'))
    result = tell.propagate(pvt, 1.0*u.day)

Keplerian Elements
------------------

Six classical orbital elements (sma, ecc, inc, argper, raan, ma/ta):

.. jupyter-execute::

    kep = tell.kepler({'sma': 6720*u.km, 'ecc': 0.001,
                       'inc': 51.6*u.deg, 'argper': 0*u.deg,
                       'raan': 0*u.deg, 'ma': 0*u.deg},
                      tell.abstime('2025-01-01T00:00:00'))
    result = tell.propagate(kep, 1.0*u.day)

Circular Elements
-----------------

For non-equatorial circular orbits (sma, cex, cey, inc, raan, mla/tla):

.. jupyter-execute::

    circ = leo_pvt.circular()
    result = tell.propagate(circ, 1.0*u.day)

Equinoctial Elements
--------------------

For all orbits including equatorial (sma, ex, ey, hx, hy, ml/tl):

.. jupyter-execute::

    eq = geo_pvt.equinoctial()
    result = tell.propagate(eq, 1.0*u.day)

.. _event:

Discrete state and event
========================

An *event* is a transition of some *discrete state* from one value to another. For example, a transition from full sunlight to penumbra is an eclipse event. Tellurion can record several discrete states for any ephemeris, and create an ephemeris table of the transition events for that class of state.

To detect and record states and events during propagation, pass an
``events`` dictionary to :func:`~tellurion.propagate`.

The dictionary takes the keys ``'altitude'``, ``'reentry'``, ``'collision'``, ``'apsis'``,
``'node'``, ``'latitude'``, ``'longitude'``, ``'beta angle'``, ``'eclipse'``,
``'moon eclipse'``, ``'visibility'``,
``'max elevation'``,
``'visible by eye'``, ``'condition'``, ``'closest approach'``,
``'line of sight'``, ``'distance'`` and ``'stm'``; any other key raises ``ValueError``. Missing
keys take their defaults: for Earth propagation a reentry limit of 125 km,
no altitude, latitude, longitude or beta-angle crossings, and no apsis, node, eclipse,
visibility, maximum-elevation,
visible-by-eye, condition or two-satellite events, and no STM. Multibody
propagation has that reentry limit if the Earth is one of its bodies, and
stops at the surfaces of the others; see :ref:`collision`. So ``{'eclipse': [True, True]}`` is
enough to add eclipse detection to the defaults.

See :doc:`tutorials/events_lifetime` for eclipse transitions merged with
samples and checked against the beta-angle formula, and for orbital lifetime
under drag.

Events are found by checking each condition at least every 10 s for
visibility and visibility by eye, every 60 s for eclipse,
altitude crossings, maximum elevation, closest approach and your own
conditions, and every 300 s for apsides, nodes and the beta angle. Latitude,
longitude, eclipses by the Moon, and distance and line of sight to another satellite set their own
intervals; see :ref:`latitude-longitude`, :ref:`moon-eclipse` and
:ref:`two-satellites`. A state that
lasts less than that, such as a visibility pass of a few seconds, can be
missed. The reentry limit is checked every 60 s while the osculating perigee is within 100 km
of the limit, or the orbit is open, and otherwise about once an orbit: the
altitude cannot reach the limit until the perigee does. Each check is cheap
for most propagators, but DSST computes its short-period terms for every
one, so checking every minute made up 90 to 95% of a 30-day DSST run. In
multibody propagation, the intervals for the reentry and collision limits
follow from how soon the spacecraft could fall that far.

Eclipse Detection
-----------------

Detect when the satellite enters Earth's shadow:

.. jupyter-execute::

    events = {
        'reentry': 125.0*u.km,
        'eclipse': [True, True],  # [detect umbra, detect penumbra]; or True
        'visibility': []
    }
    times = np.linspace(0, 90, 10)*u.min
    result = tell.propagate(initstate, times, events=events)
    result.states

The ephemeris includes an ``'eclipse'`` column with status at each time:

* ``'s'`` — full sunlight
* ``'p'`` — penumbra (partial eclipse)
* ``'u'`` — umbra (total eclipse)

The labels are also in the ``aux`` dict of a PVT result, as an array with one
label per state (see :ref:`aux-attributes`):

.. jupyter-execute::

    print(result.pvt().aux['eclipse'])

The result's ``'sun transition'`` event is a table of the eclipse
transitions:

.. jupyter-execute::

    sun_trans = result.events['sun transition']
    sun_trans.pprint_all(max_width=-1)

The transitions take the same form as the samples: a table with
``output='et'`` (the default), as here, or a
:class:`~tellurion.PositionVelocityT` with ``output='pvt'``, whose
``ephemeris()`` method makes a table. Visibility transitions follow the same
rule.

.. _moon-eclipse:

Eclipses by the Moon
~~~~~~~~~~~~~~~~~~~~

The Moon can cover the Sun too, near a new moon. That happens on a few days in
some years and not at all in others, depending on the orbit. Use
``'moon eclipse'``, which takes the same values. Here is a low orbit on the day
of the total solar eclipse of August 2026:

.. jupyter-execute::

    orbit = tell.kepler(
        {"sma": 6920*u.km, "ecc": 0.001, "inc": 51.6*u.deg,
         "raan": 10*u.deg, "argper": 30*u.deg, "ma": 0*u.deg},
        tell.abstime("2026-08-12"))
    result = tell.propagate(orbit, 1*u.day, propagator="keplerian",
                            events={"moon eclipse": True})
    result.events["moon eclipse"]

The labels are the same, in the column ``'moon eclipse'``: ``'p'`` while the
Moon covers part of the Sun, seen from the satellite, and ``'u'`` while it
covers all of it. In an annular eclipse the Moon is too far away to cover the
whole Sun, so the label stays ``'p'``.

The two kinds are separate. ``'eclipse'`` and ``'sun transition'`` are about the
Earth only, and ``'moon eclipse'`` ignores whether the Earth hides the Sun at
the time. Request both to tell.

In low orbit a total eclipse can last less than half a minute. So the check
interval, at most 600 s, shortens as the Moon nears the Sun, down to every
second.

.. _beta-angle:

Beta Angle
----------

The *beta angle* is the angle between the Sun's direction and the plane of the
orbit. It decides how long the satellite spends in the Earth's shadow on each
orbit. It is positive when the Sun is on the side of the orbit's angular
momentum. Find when it crosses a value:

.. jupyter-execute::

    result = tell.propagate(
        orbit, np.arange(0, 11, 2)*u.day, propagator="numerical",
        forceenv=tell.setgravity(2, 0),
        events={"beta angle": {"at": 0*u.deg, "direction": "up"}})
    print(result.events["beta angle"])
    result.states["time", "beta angle"]

``"at"`` is an angle between -90° and 90°. ``"direction"`` is ``"up"``,
``"down"`` or ``"both"``, the default, in forward time. ``"stop"`` is ``False``
by default; a stop has the termination reason ``"beta angle"``. Transitions are
labeled ``ba`` rising and ``ab`` falling, and samples ``a`` above the value or
``b`` below it.

The plane is that of the osculating orbit, which perturbations such as J2 tilt
slightly back and forth twice an orbit. So when beta is near a maximum or
minimum close to your value, it can cross the value several times in a few
hours. Those crossings are real. Multibody propagation doesn't support this
event.

Apsides and Nodes
-----------------

Request osculating perigees and apogees and Earth-fixed equator crossings:

.. jupyter-execute::

    orbit_events = tell.propagate(
        tell.sample_orbit("ell1"), [0, 24]*u.hour, propagator="keplerian",
        events={"apsis": {"which": "both"}, "node": {"direction": "up"}},
        output="pvt")
    print(orbit_events.events["apsis"].aux["apsis"])
    print(orbit_events.events["node"].aux["node"])

For ``apsis``, ``which`` is ``"perigee"``, ``"apogee"`` or ``"both"``
(the default). For ``node``, ``direction`` is ``"up"``, ``"down"`` or
``"both"`` (the default), in forward time even when propagating backward.
Each accepts ``'stop': True`` to stop at the first selected event; the default is
``False``. ``True`` alone requests both kinds without stopping, while
``None`` or ``False`` disables the event. An event result is ``None`` if
none occurred. A stop has termination reason ``"apsis"`` or ``"node"``;
reentry takes precedence at the same time.

Apsis labels are ``"perigee"`` and ``"apogee"``; node labels are ``"sn"``
going north and ``"ns"`` going south. Samples carry ``aux["node"]`` as
``"n"`` or ``"s"`` regardless of the selected direction. Apsides are of the
osculating Earth orbit: perturbations move them around on nearly circular
orbits, which may have more or fewer than two per orbit. Apsides with
osculating eccentricity below 1e-10 are ignored, including for stopping.
Multibody propagation supports nodes but not apsides.

Altitude Crossings and Reentry
------------------------------

Record crossings of a geodetic altitude, without turning off the reentry stop:

.. jupyter-execute::

    crossing = tell.propagate(
        tell.sample_orbit("ell1"), [0, 24]*u.hour, propagator="keplerian",
        events={'altitude': {'at': 5000*u.km, 'direction': 'both',
                             'stop': False}},
        output="pvt")
    print(crossing.events['altitude'].aux['altitude'])

``at`` is a required finite scalar length. ``direction`` is ``'up'``,
``'down'`` or ``'both'`` (the default), and selects which crossings are
recorded and can stop the run. Direction refers to increasing time even
when propagating backward. ``stop=True`` stops at the first selected crossing;
the default is ``False``. The crossing result is ``None`` if none were found.
Each sample's ``aux['altitude']`` is ``'a'`` above or ``'b'`` below the
height; transition labels are ``'ba'`` rising and ``'ab'`` falling.

Set the separate low-altitude stop:

.. jupyter-execute::

    events = {'reentry': 125.0*u.km, 'eclipse': [], 'visibility': []}
    result = tell.propagate(initstate, 1*u.day, events=events)
    print(result.termination_reason)

Propagation will terminate when the satellite reaches the specified geodetic
altitude above the force environment's :ref:`Earth model <earth-model>`. This replaces the earlier
spherical-Earth altitude threshold and can change event times, especially
away from the equator. Propagating backward in time stops at the same limit.
An initial state already below the limit raises
``ValueError``, since the run would never cross it. Set ``'reentry'`` to
``None`` (or ``False``) to propagate without a limit.

If propagation stops at the limit, ``result.termination_reason`` is
``'reentry'``, ``result.events['reentry']`` contains the stop with an
``'ab'`` or ``'ba'`` label, ``result.final_state`` is the state at the stop,
and the requested times after it are in ``result.unreached_times``. Here the
orbit stays well above the limit, so the run reaches its end.

For compatibility, a length, ``None`` or ``False`` under ``'altitude'``
still sets the reentry limit. Do not combine that legacy form with
``'reentry'``. A crossing dictionary can be combined with ``'reentry'``;
if both stop at the same instant, the reason is ``'reentry'``.

.. _ground-station-visibility:

.. _latitude-longitude:

Latitude and Longitude
----------------------

Record when the satellite crosses a latitude or longitude with ``"at"``, or
when it enters and leaves a range with ``"between"``:

.. jupyter-execute::

    result = tell.propagate(
        tell.sample_orbit("leo2"), np.arange(0, 181, 15)*u.min,
        propagator="keplerian",
        events={"latitude": {"at": 20*u.deg, "direction": "up"},
                "longitude": {"between": [-90, -50]*u.deg}})
    result.events["longitude"]

Each key takes one request. To combine limits, or for several values, write
:ref:`your own condition <own-condition>`.

* **Latitude** is geodetic. ``"between"`` takes the southern limit and then the
  northern one. To cover a pole, use 90° or -90° for that limit.
* **A longitude range** runs eastward from the first value to the second, so
  ``[160, -160]*u.deg`` is the 40° around the 180° meridian.
* ``"direction"`` with ``"at"`` is ``"up"`` (northward or eastward), ``"down"``
  or ``"both"``, the default. With ``"between"`` it is ``"in"``, ``"out"`` or
  ``"both"``. It is in forward time even in a backward run.
* ``"stop"`` is ``False`` by default. A stop has the key as its termination
  reason.

Events are in ``result.events["latitude"]`` and ``result.events["longitude"]``,
each ``None`` if there were none. The labels are:

* for a range, ``ny`` on entering and ``yn`` on leaving, and ``n`` or ``y`` on
  each sample;
* for one latitude, ``sn`` northward and ``ns`` southward, and ``s`` or ``n``
  on each sample, for south or north of it;
* for one longitude, ``we`` eastward and ``ew`` westward, and nothing on the
  samples, because every place is both east and west of a meridian.

.. jupyter-execute::

    result.states["time", "latitude", "longitude"]

The limits are checked at most every 60 s, and more often near one, down to
every second. So a narrow range isn't missed, unless it is crossed in less
than a second. An orbit that passes over a pole sweeps through half of all
longitudes there almost at once. Those brief crossings are real, but some can
be missed.

Ground Station Visibility
--------------------------

Detect when a satellite is above a ground station's minimum elevation. Pass
a sequence of :class:`~tellurion.Station` objects in ``events["visibility"]``;
see :ref:`ground-stations` for how to define them:

.. jupyter-execute::

    from astropy.coordinates import EarthLocation

    stations = [
        tell.Station(
            EarthLocation.from_geodetic(-104.0217*u.deg, 30.6717*u.deg, 2075*u.m),
            "McDonald",
        ),
        tell.Station(tell.lla(33.552361*u.deg, -98.763839*u.deg, 0*u.m),
                     "Kickapoo", minimum_elevation=30*u.deg),
    ]

    events = {
        'reentry': 125*u.km,
        'eclipse': [],
        'visibility': stations
    }
    result = tell.propagate(initstate, 1*u.day, events=events)
    result.events["visibility"]["McDonald"]

Station names must be unique. Transition results are indexed by station
name, for example ``result.events["visibility"]["McDonald"]``, and samples
carry a ``"McDonald visibility"`` label. See :ref:`station-visibility` for
details.

.. _pass-sampling:

Close samples during passes
~~~~~~~~~~~~~~~~~~~~~~~~~~~

A satellite in low Earth orbit is in view of a station for only a few minutes
at a time. Samples a minute apart miss the shape of a pass, and samples every
few seconds all day are mostly wasted. Give ``"visibility"`` a dictionary
with ``"sample every"`` to add samples during the passes only:

.. jupyter-execute::

    result = tell.propagate(
        tell.sample_orbit("leo2"), np.arange(0, 181)*u.min,
        propagator="keplerian", output="pvt",
        events={"visibility": {"stations": stations, "sample every": 5*u.s}})
    print(len(result.states), "states, for 181 times requested")

``result.states`` then has the states at the times you asked for and, during
every pass of each station, states at most 5 s apart. They include the
pass's rise, maximum elevation and set. The states are in time order, and the
plots in :doc:`plot` and other functions that take a result use them all.

* To get only the passes, and the final state, give one time, such as
  ``1*u.day``.
* Passes are sampled from the first time in a sequence to the end of the run.
  One that is under way at either end is sampled up to there.
* The samples at rise and set are a millisecond inside the pass, so that
  they are labeled ``y``. The exact times are in ``result.events``.
* It works with every propagator, in direct and ephemeris modes, but not in
  callback mode or with :func:`~tellurion.prepare`.

Maximum Elevation
-----------------

Request maxima above each station's minimum elevation independently of
visibility transitions:

.. jupyter-execute::

    peaks = tell.propagate(
        tell.sample_orbit("leo2"), 1*u.day, propagator="keplerian",
        events={"max elevation": [stations[0]]}, output="pvt")
    maxima = peaks.events["max elevation"]["McDonald"]
    if maxima is not None:
        observation = tell.state_to_observation(maxima.position, stations[0])
        print(observation.obs["elev"], observation.obs["azim"],
              observation.obs["range"])

Each station's result is a table of states (or a PVT with ``output="pvt"``),
or ``None`` if none occurred. Its ``"<station name> max elevation"`` label is
``"max"``, so it can be merged with samples. The observation contains the
elevation, azimuth and range. Samples have no maximum-elevation label, and
the event never stops propagation. A pass still rising at the end has no
recorded maximum. A long pass can have more than one maximum. Maximum
elevation is not necessarily culmination, which is the crossing of the local
meridian.

.. _visible-by-eye:

Visible by Eye
--------------

Most passes can't be seen without instruments. A satellite shines only by
reflected sunlight, and the sky in front of it must be dark. Request the times
when both are true with a list of stations:

.. jupyter-execute::

    kokee = tell.Station(tell.lla(22.126*u.deg, -159.665*u.deg, 1167*u.m),
                         "Kokee Park", minimum_elevation=10*u.deg)
    evening = tell.propagate(
        tell.sample_orbit("leo2"), 1*u.day, propagator="keplerian",
        events={"visibility": [kokee], "visible by eye": [kokee]}, output="pvt")
    print(len(evening.events["visibility"]["Kokee Park"]) // 2, "passes")
    seen = evening.events["visible by eye"]["Kokee Park"]
    for time, label in zip(seen.time.iso, seen.aux["Kokee Park visible by eye"]):
        print(time, label)

The label is ``ny`` when the satellite comes into view and ``yn`` when it is
lost, and each sample has ``n`` or ``y``. A station that never sees it has
``None``. The satellite is visible by eye while all of these are true:

* it is above the station's minimum elevation;
* it is outside the Earth's umbra (in penumbra it still counts as lit);
* the station is in the Earth's shadow;
* the line of sight is in the Earth's shadow from the station up to 35 km, so
  the air in front of the satellite is dark.

Only the two ends of that stretch of air need checking. The shadow is convex:
if both ends are inside it, so is everything between.

Straight overhead, air at height :math:`h` is in shadow once the Sun is at an
angle :math:`\theta` below the horizon, where
:math:`h = R\,(1/\cos\theta - 1)`. For :math:`\theta` = 6°, the end of
civil twilight, :math:`h` is 35 km, hence the default. In other directions
the Sun's angle differs. At 10° elevation, it must be 7.6° below the horizon
if you look toward it, but only 4.4° if you look away from it. To ask for more
dark air, give the height:

.. jupyter-execute::

    darker = tell.propagate(
        tell.sample_orbit("leo2"), 1*u.day, propagator="keplerian",
        events={"visible by eye": {"stations": [kokee], "dark below": 80*u.km}})

With 80 km, the Sun must be 9° below the horizon for a satellite overhead.

This is geometry, not a model of brightness: it doesn't say how bright the
satellite or the sky is, and it ignores moonlight, clouds and the refraction
of sunlight. The shadow on the station and the air is a cylinder behind the
ellipsoid, as if the Sun were a distant point.

To see these times on a sky track or an access timeline, use ``by_eye=True``;
see :ref:`plot-by-eye`.

.. _own-condition:

Your Own Condition
------------------

For an event that Tellurion doesn't have, write the condition as a Python
function. Propagation calls it with the state and finds the times when its
answer changes. Here, when is the satellite north of latitude 20°?

.. jupyter-execute::

    def north(state):
        return tell.earth_fixed_to_geodetic(state)["latitude"] > 20*u.deg

    result = tell.propagate(
        tell.sample_orbit("leo2"), 3*u.hour, propagator="keplerian",
        events={"condition": {"north": north}}, output="pvt")
    crossings = result.events["condition"]["north"]
    for time, label in zip(crossings.time.iso, crossings.aux["north condition"]):
        print(time, label)

The name, here ``"north"``, is yours to choose, and you can give several
conditions. Each has a table of transitions, or ``None`` if there were none,
labeled ``ny`` when the condition becomes true and ``yn`` when it becomes
false. Each sample has ``n`` or ``y`` in ``"<name> condition"``.

The function gets one state, a :class:`~tellurion.PositionVelocityT` with its
time and units. It is the osculating state in the frame the orbit is
propagated in, which ``state.frame`` names; for multibody propagation that is
barycentric ICRF, whatever output ``frame`` you ask for. Return ``True`` or
``False``, or a number or quantity, which counts as true while it is positive.
Let the answer depend only on the state, because propagation calls the
function many times, and not in time order.

For more control, give a dictionary with the function under ``"when"``:

.. jupyter-execute::

    result = tell.propagate(
        tell.sample_orbit("leo2"), 1*u.day, propagator="keplerian",
        events={"condition": {"north": {
            "when": north,
            "direction": "up",         # only when it becomes true
            "stop": True,              # and stop there
            "check every": 30*u.s,
        }}})
    print(result.termination_reason, result.final_state.time.iso)

``"direction"`` is ``"up"``, ``"down"`` or ``"both"``, the default, in forward
time even in a backward run. ``"stop"`` is ``False`` by default.

``"check every"`` is the longest time between checks, 60 s by default. A
condition that holds, or fails, for less than that can be missed. Every check
runs your function, so this is slower than a built-in event: with the default,
a day of this orbit takes one to several seconds, depending on the function.
Prefer a built-in event where there is one.

An error in your function stops the propagation and is shown as it is.

.. _two-satellites:

Two Satellites
--------------

Three events depend on where another satellite is:

* ``'closest approach'``: each time the distance between them is least;
* ``'line of sight'``: when the Earth starts and stops blocking the view;
* ``'distance'``: when they come within a distance, or move beyond it.

Propagate the other satellite first with ``mode="ephemeris"``, and give its
result under a name you choose:

.. jupyter-execute::

    first = tell.sample_orbit("leo2")
    second = tell.kepler({"sma": 7000*u.km, "ecc": 0.001, "inc": 50*u.deg,
                          "raan": 40*u.deg, "argper": 0*u.deg, "ma": 60*u.deg},
                         first.time)
    other = tell.propagate(second, 6*u.hour, propagator="keplerian",
                           mode="ephemeris")
    result = tell.propagate(
        first, np.arange(0, 361, 30)*u.min, propagator="keplerian",
        events={"closest approach": {"B": other},
                "line of sight": {"B": other},
                "distance": {"B": {"to": other, "at": 5000*u.km}}})
    result.events["closest approach"]["B"]

The other satellite's run must cover this whole run. It can have its own
propagator, forces and mass. Its trajectory is osculating, even if you asked
for mean states.

When both satellites should have the same forces, give the other one's orbit
instead, as in ``{"closest approach": {"B": second}}``. It is propagated with
the propagator, ``forceenv`` and ``integrator_options`` of this run, drag and
mass included. Its epoch can differ from this run's start. A
:class:`~tellurion.MeanElementSetT`, from a TLE, always uses SGP4.

Each event has a table for each name, or ``None`` if there were none:

* **Closest approach** has the distance in kilometers in
  ``"<name> closest approach (km)"``. It records every minimum, usually one or
  two per orbit, so look for the smallest. It doesn't stop the run or label samples,
  and the start and end of the run don't count as minima.
* **Line of sight** has ``ny`` when the other satellite comes into view and
  ``yn`` when the Earth blocks it, in ``"<name> line of sight"``, and each
  sample has ``n`` or ``y``. The Earth is its ellipsoid, without atmosphere
  or terrain.
* **Distance** has ``ab`` and ``ba`` in ``"<name> distance"`` for crossings
  inward and outward, and each sample has ``a`` or ``b``, above or below the
  distance, as for altitude. ``"direction"`` and ``"stop"`` also work as for altitude: to stop
  when two satellites first come within 100 km, use
  ``{"to": other, "at": 100*u.km, "direction": "down", "stop": True}``.

.. jupyter-execute::

    result.states["time", "B line of sight", "B distance"]

Two satellites in low orbits can pass each other at 15 km/s and be within
10 km for about a second. So the time between distance checks isn't fixed: it
is the soonest they could reach the distance at their present range rate, with
an allowance for acceleration, and at most 60 s. An encounter shorter than
about 0.01 s can be missed. Line of sight is checked at most every 60 s and
at least every second near a change, so a view or a gap of less than a second
can be missed.

These are distances between predicted positions, without their uncertainty.
They don't give the probability of a collision. Two-satellite events are not
supported for multibody propagation.

State Transition Matrix (STM)
-----------------------------

Setting ``'stm': True`` in the ``events`` dictionary requests state
transition matrices; see :ref:`prop-one-step-derivatives`. Two-step
propagation provides the final matrix only; see :ref:`prop-two-step-stm`.

Propagation Output
==================

:func:`~tellurion.propagate` returns a :class:`~tellurion.PropagationResult`.
Its ``states`` are a :class:`~tellurion.PositionVelocityT` or an
:ref:`ephemeris`, as selected by ``output``.

Mean and Osculating States
--------------------------

The ``state_type`` argument of :func:`~tellurion.propagate` selects the
orbit represented by the output, independently of the ``output`` format:

.. jupyter-execute::

    result = tell.propagate(initstate, [6, 12]*u.hour,
                            forceenv=tell.setgravity(5, 0),
                            propagator='dsst', state_type='osculating',
                            output='pvt')
    print(result.state_type)

``'osculating'`` is supported for all propagators. ``'mean'`` is supported
for DSST and Brouwer-Lyddane; other propagators reject it. For backward
compatibility the default is mean for DSST and osculating for the others.
The selected type is recorded in ``result.state_type``.

Mean orbits depend on the propagation theory and are not interchangeable
between DSST, Brouwer-Lyddane and SGP4. A mean orbit's Cartesian coordinates
do not represent an instantaneous spacecraft position. Choose osculating
output when comparing with a numerical trajectory. Brouwer-Lyddane mean
output is computed by converting each osculating result and may fail if the
mean-element conversion does not converge.

See :doc:`tutorials/mean_osculating` for plotted mean and osculating
elements, the difference between theories, and a failed conversion.

This option does not change the interpretation of the initial state.
Eclipse, visibility and altitude events, their transition states, and event
labels are computed from osculating states. With mean output, DSST performs
a separate mean propagation in addition to the osculating propagation used
for events. State-transition matrices and parameter Jacobians, when available,
correspond to the osculating propagation, not to the mean output.

Output Formats
--------------

Control output format with the ``output`` parameter:

.. jupyter-execute::

    times = np.linspace(0, 90, 10)*u.min

    # Ephemeris table (default)
    ephem = tell.propagate(initstate, times, output='et').states

    # Position-Velocity-Time object
    pvt = tell.propagate(initstate, times, output='pvt').states

Ephemeris Table (ET)
~~~~~~~~~~~~~~~~~~~~

A :class:`~astropy.timeseries.TimeSeries` with columns for position, velocity, time, and any
requested auxiliary data:

.. jupyter-execute::

    ephem = tell.propagate(initstate, times, events={'eclipse': [True, True]},
                           output='et').states
    print(ephem['position'][:3])  # Cartesian position
    print(ephem['velocity'][:3])  # Cartesian velocity
    print(ephem['eclipse'][:3])   # Eclipse status (if detected)

Position-Velocity (PVT)
~~~~~~~~~~~~~~~~~~~~~~~

Native :class:`~tellurion.PositionVelocityT` object with methods for coordinate conversion:

.. jupyter-execute::

    pvt = tell.propagate(initstate, times, output='pvt').states
    print(pvt.cartesian[:2])
    print(pvt.spherical[:2])
    kep = pvt.kepler()

.. _maneuvers:

Maneuvers
=========

An impulsive burn changes the velocity at once, without changing the position.
For an engine that takes time, see :ref:`finite-burns`.
The :doc:`tutorials/maneuvers` tutorial works through a transfer to geostationary
orbit and a year of holding it.
Describe each with a :class:`~tellurion.Maneuver`, and give them to
:func:`~tellurion.propagate` as ``maneuvers``. This Hohmann transfer takes a
satellite from a circular orbit of 7000 km radius to geosynchronous radius.
:func:`~tellurion.teach.hohmann` gives the size of the two burns and the time
between them:

.. jupyter-execute::

    import tellurion.teach as teach

    r1, r2 = 7000*u.km, 42164*u.km
    start = tell.kepler(
        {"sma": r1, "ecc": 0, "inc": 0*u.deg,
         "raan": 0*u.deg, "argper": 0*u.deg, "ma": 0*u.deg},
        tell.abstime('2025-01-01T00:00:00'))

    plan = teach.hohmann(r1, r2)
    burns = [
        tell.Maneuver(at=10*u.min, dv=[0, 1, 0]*plan.burns[0], isp=300*u.s),
        tell.Maneuver(at=10*u.min + plan.time, dv=[0, 1, 0]*plan.burns[1],
                      isp=300*u.s),
    ]
    result = tell.propagate(
        start, [0, 3, 6, 12]*u.hour, propagator='numerical',
        forceenv=tell.setgravity(0, 0, mass=1000*u.kg),
        maneuvers=burns, output='pvt')
    print(np.linalg.norm(result.pvt().position_vector, axis=1).to(u.km))
    result.events['maneuver'].ephemeris()['time', 'delta-v', 'mass before', 'mass after']

**When.** ``at`` is a duration from the initial epoch, or an absolute time. The
state at the time of a burn, in the samples, a trajectory or the final state, is
the one just after it. For a burn at the initial epoch, ``result.initial_state``
is the state you gave, before the burn. Burns after the last time requested, or
after an event that stops the run, aren't applied. One on the other side of the
initial epoch from the times requested raises ``ValueError``.

**At an event.** ``at`` can also be an event, written as in ``events`` (see
:ref:`event`), so you don't have to find its time first. This is the same
transfer, with the second burn at the first apogee after the first burn:

.. jupyter-execute::

    burns = [
        tell.Maneuver(at=10*u.min, dv=[0, 1, 0]*plan.burns[0], isp=300*u.s),
        tell.Maneuver(at={'apsis': {'which': 'apogee'}}, dv=[0, 1, 0]*plan.burns[1],
                      isp=300*u.s),
    ]
    result = tell.propagate(
        start, 12*u.hour, propagator='numerical',
        forceenv=tell.setgravity(0, 0, mass=1000*u.kg),
        maneuvers=burns, output='pvt')
    result.events['maneuver'].ephemeris()['time', 'delta-v']

The events are:

* ``{'apsis': {'which': 'apogee'}}``, or ``'perigee'`` or ``'both'``;
* ``{'node': {'direction': 'up'}}``, or ``'down'`` or ``'both'``;
* ``{'altitude': {'at': 500*u.km, 'direction': 'down'}}``;
* ``{'condition': function}``, your own function of the state, or a dictionary
  with the function under ``'when'`` and its options.

The burn is at the first such event, and ``count`` burns at that many
successive events, or at every one if it is ``None``. ``delay`` waits that long
after each event. If the event doesn't happen, there is no burn.

A maneuver at an event waits for the first burn of the maneuver listed before
it. Above, the forces could give the circular orbit before the first burn
apogees of its own, and they wouldn't count. On a nearly circular orbit, apsides
come from small perturbations, so a burn at one may not be where you expect. An
event exactly at the initial epoch doesn't count.

A backward run can't have maneuvers at events, and multibody runs can't have them
at an apsis.

**Direction.** ``dv`` has three components along the axes of ``frame``:

* ``'NTW'``, the default: normal to the velocity in the orbit plane, along the
  velocity, and along the angular momentum, as in :func:`~tellurion.ntw`. The
  second component is the one that raises or lowers the orbit, and the third
  turns its plane.
* ``'LVLH'``: radially outward, along-track, and along the angular momentum, as
  in :func:`~tellurion.lvlh`.
* ``'inertial'``: the axes of EME2000, or of ICRF for multibody propagation.

The first two are about the Earth, also in multibody propagation, and are those
just before the burn. Several burns at one time are applied in the order you
give them.

**Mass.** The run starts with the mass in the force environment, 100 kg unless
you set it with :func:`~tellurion.setgravity`. With a specific impulse, ``isp``,
each burn uses propellant by the ideal rocket equation, and drag then acts on
the smaller mass. Without one, the mass stays the same.

**Result.** ``result.events['maneuver']`` has the state after each burn applied,
with the size of its velocity change, ``'delta-v'``, the ``'mass before'``
and ``'mass after'`` it, and its ``'duration'``, which is zero for an impulsive
burn. It is ``None`` if no burn was applied.

**Backward.** Going backward from the initial state undoes the burns. That state
then comes after them, so the spacecraft has the force environment's mass there
and was heavier before.

**Propagators.** Keplerian, numerical, Brouwer-Lyddane and multibody propagation
take maneuvers; DSST, SGP4 and two-step propagation don't. Brouwer-Lyddane must
find new mean elements after each burn, which fails for some orbits, most often
nearly circular low ones, and raises ``ValueError``; use numerical propagation
for those. The state transition matrix and drag derivatives are available with
numerical and multibody propagation if every burn is ``'inertial'`` and at a
given time: they don't include how an NTW or LVLH burn turns, or the time of an
event moves, when the orbit changes.

.. _finite-burns:

Burns with thrust
-----------------

A real engine takes time to change the velocity. Give its ``thrust``, and the
burn starts at ``at`` and lasts as long as it must to deliver ``dv``. By the
rocket equation, with the mass :math:`m` at the start of the burn, specific
impulse :math:`I_{sp}`, thrust :math:`F` and
:math:`g_0 = 9.80665\ \mathrm{m/s^2}`, that is

.. math::

    t = \frac{m\, g_0 I_{sp}}{F}
        \left( 1 - e^{-\Delta v / (g_0 I_{sp})} \right).

So ``isp`` is needed, and the same ``dv`` uses the same propellant as an
impulsive burn. What differs is the orbit. This compares the two for 500 m/s
along the velocity, from a 1000 kg spacecraft in a circular orbit of 7000 km
radius. The impulsive burn is in the middle of each finite one:

.. jupyter-execute::

    dv = [0, 500, 0]*u.m/u.s
    env = tell.setgravity(0, 0, mass=1000*u.kg)

    def burn_once(**options):
        burn = tell.Maneuver(dv=dv, isp=300*u.s, **options)
        return tell.propagate(
            start, 3*u.hour, propagator='numerical', forceenv=env,
            maneuvers=[burn], output='pvt')

    for thrust in [4000, 1000, 400, 200]*u.N:
        finite = burn_once(at=1*u.hour, thrust=thrust)
        duration = finite.events['maneuver'].aux['duration'][0]
        impulsive = burn_once(at=1*u.hour + duration/2)
        sma = [result.final_state.kepler().elements['sma'].to_value(u.km)
               for result in (finite, impulsive)]
        print(f'{thrust:6.0f}  {duration:6.0f}  sma {sma[0]:.0f} km, '
              f'impulsive {sma[1]:.0f} km')

The shorter the burn, the closer it is to the impulsive one. A long burn raises
the orbit less for the same propellant: this is the **gravity loss**. The
spacecraft climbs during the burn, so gravity slows it, and the same thrust adds
less energy to the orbit at a lower speed.

**Direction.** The thrust keeps its direction along the axes of ``frame`` during
the burn. NTW and LVLH axes turn with the orbit, and the thrust with them;
``'inertial'`` thrust doesn't turn. ``dv`` is what the burn would add to the
velocity without gravity if it didn't turn. Thrust across the velocity turns the
NTW axes too, so a large plane change in NTW axes isn't quite the impulsive one
even with very high thrust.

**Ramps.** ``ramp`` is how long the thrust takes to rise linearly from zero, and
to fall back to zero at the end. Two values, such as ``ramp=[20, 40]*u.s``, make
those differ. The thrust stays at its full value in between for as long as
``dv`` needs:

.. jupyter-execute::

    ramped = burn_once(at=1*u.hour, thrust=400*u.N, ramp=30*u.s)
    ramped.events['maneuver'].aux['duration']

If the ramps alone deliver more than ``dv``, it raises ``ValueError``.

.. _thrust-profiles:

Thrust profiles
~~~~~~~~~~~~~~~

For a thrust that changes in any other way, divide the burn into pieces, and give
``thrust`` as a list with one pair for each, in order: how long the piece lasts,
:math:`T`, and its coefficients, :math:`[c_0, c_1, c_2, \dots]`. In a piece that
starts at time :math:`t_0`, the thrust is the polynomial

.. math::

    F(x) = c_0 + c_1 x + c_2 x^2 + \dots, \qquad x = \frac{t - t_0}{T}.

Here :math:`x` is the fraction of the piece that has passed: 0 at its start and 1
at its end. So

* :math:`c_0` is the thrust at the start of the piece;
* the sum of the coefficients, :math:`c_0 + c_1 + c_2 + \dots`, is the thrust at
  its end;
* every coefficient is a force, because :math:`x` has no units.

The simplest pieces are ``[F]``, a constant thrust, and ``[F1, F2 - F1]``, a
straight line from ``F1`` to ``F2``. This burn has three pieces:

.. list-table::
    :header-rows: 1

    * - Piece
      - Coefficients (N)
      - Thrust (N)
      - At the start, :math:`x = 0`
      - Halfway, :math:`x = 1/2`
      - At the end, :math:`x = 1`
    * - 1: curved rise, 30 s
      - ``[0, 800, -400]``
      - :math:`800x - 400x^2`
      - 0
      - 300
      - 400
    * - 2: flat, 100 s
      - ``[400]``
      - :math:`400`
      - 400
      - 400
      - 400
    * - 3: linear fall, 60 s
      - ``[400, -400]``
      - :math:`400 - 400x`
      - 400
      - 200
      - 0

To see the thrust, evaluate each polynomial for :math:`x` from 0 to 1 and plot it
against time:

.. jupyter-execute::

    import matplotlib.pyplot as plt

    pieces = [
        (30*u.s, [0, 800, -400]*u.N),
        (100*u.s, [400]*u.N),
        (60*u.s, [400, -400]*u.N),
    ]

    x = np.linspace(0, 1, 50)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    begin = 0*u.s
    for number, (duration, c) in enumerate(pieces, 1):
        force = sum(c[k]*x**k for k in range(len(c)))
        ax.plot((begin + x*duration).value, force.value, lw=2, color='C0')
        ax.axvline((begin + duration).value, color='0.8', lw=1, zorder=0)
        ax.text((begin + duration/2).value, 430, f'piece {number}', ha='center')
        begin = begin + duration
    ax.set(xlabel='Time since the burn started (s)', ylabel='Thrust (N)',
           xlim=(0, 190), ylim=(0, 480))
    ax.spines[['top', 'right']].set_visible(False)
    plt.show()

The area under the curve is the total impulse. For each piece it is

.. math::

    \int_{t_0}^{t_0 + T} F \, dt
        = T \left( c_0 + \frac{c_1}{2} + \frac{c_2}{3} + \dots \right),

which here adds up to
:math:`30\,(400 - 400/3) + 100\,(400) + 60\,(400 - 200) = 60{,}000\ \mathrm{N\,s}`.
Divided by :math:`g_0 I_{sp}`, that is the mass of propellant used, and the rocket
equation then gives the delta-v. Because the profile already fixes the delta-v,
give ``direction`` in place of ``dv``: three numbers along the axes of ``frame``,
of any length.

.. jupyter-execute::

    burn = tell.Maneuver(at=1*u.hour, direction=[0, 1, 0], isp=300*u.s,
                         thrust=pieces)
    result = tell.propagate(
        start, 2*u.hour, propagator='numerical', forceenv=env,
        maneuvers=[burn], output='pvt')
    done = result.events['maneuver'].aux
    print('propellant', (done['mass before'] - done['mass after']).round(2))
    print('delta-v   ', done['delta-v'].round(1))
    print('duration  ', done['duration'].round(1))

Thrust below zero anywhere raises ``ValueError``, and so does a profile that needs
more propellant than the spacecraft's whole mass.

.. _low-thrust:

Low thrust, off and on
~~~~~~~~~~~~~~~~~~~~~~

An electric engine pushes very gently, for weeks. It often has to stop on the way:
in the Earth's shadow its solar panels give no power, and on parts of the orbit the
thrust does little good. ``when`` says when the engine may run. The clock of the
burn stops while the engine is off, so the burn goes on until it has delivered
``dv``, or has been through the whole profile.

**In sunlight.** With ``when='sunlight'`` the engine is off in the Earth's shadow,
the penumbra included. Here it pushes a 100 kg satellite along its velocity with
0.05 N, for half a day of thrust:

.. jupyter-execute::

    electric = tell.setgravity(0, 0, mass=100*u.kg)
    low = tell.kepler(
        {'sma': 7000*u.km, 'ecc': 1e-5, 'inc': 30*u.deg,
         'raan': 0*u.deg, 'argper': 0*u.deg, 'ma': 0*u.deg},
        tell.abstime('2025-01-01T00:00:00'))

    spiral = tell.Maneuver(
        at=0*u.s, direction=[0, 1, 0], isp=1600*u.s,
        thrust=[(0.5*u.day, [0.05]*u.N)], when='sunlight')
    result = tell.propagate(
        low, np.arange(0, 1201, 5)*u.min, propagator='numerical',
        forceenv=electric, maneuvers=[spiral],
        events={'eclipse': [True, True]}, output='pvt')

    hours = (result.pvt().time - result.start_time).to_value(u.hour)
    sma = result.pvt().kepler().elements['sma'].to_value(u.km)
    eclipses = result.events['sun transition']
    edges = (eclipses.time - result.start_time).to_value(u.hour)
    label = eclipses.aux['eclipse']

    fig, ax = plt.subplots(figsize=(7, 3.2))
    for enter, leave in zip(edges[label == 'sp'], edges[label == 'ps']):
        ax.axvspan(enter, leave, color='0.88', lw=0)
    ax.plot(hours, sma, lw=2)
    ax.set(xlabel='Time (hours); shadow in gray', ylabel='Semimajor axis (km)',
           xlim=(0, 20))
    ax.spines[['top', 'right']].set_visible(False)
    plt.show()

    done = result.events['maneuver']
    print('engine on', done.aux['duration'][0].to(u.hour).round(2))
    print('over after', (done.time[0] - result.start_time).to(u.hour).round(2))

The semimajor axis rises in sunlight and stays the same in the shadow. Each orbit of
such a slow spiral is nearly circular, with speed :math:`\sqrt{\mu/a}`, and that
speed *falls* by the delta-v as the orbit grows:

.. math::

    \Delta v = \sqrt{\frac{\mu}{a_0}} - \sqrt{\frac{\mu}{a}}.

.. jupyter-execute::

    mu = teach.gravity_coefficients(2).meta['mu']
    speed = np.sqrt(mu/(7000*u.km)) - done.aux['delta-v'][0]
    print('from the formula ', (mu/speed**2).to(u.km).round(1))
    print('from the spiral  ', sma[-1].round(1), 'km')

**On part of the orbit.** Give a function of the state, and the engine runs while it
is true, or positive. To go from a transfer orbit toward a geostationary one,
the perigee must rise, and thrust along the velocity does that best near apogee.
Here is the same burn without a break, and only beyond 35,000 km:

.. jupyter-execute::

    transfer = tell.kepler(
        {'sma': 24500*u.km, 'ecc': 0.72, 'inc': 7*u.deg,
         'raan': 0*u.deg, 'argper': 0*u.deg, 'ma': 0*u.deg},
        tell.abstime('2025-01-01T00:00:00'))

    def near_apogee(state):
        return np.linalg.norm(state.position_vector) > 35000*u.km

    for when in (None, near_apogee):
        raise_orbit = tell.Maneuver(
            at=0*u.s, direction=[0, 1, 0], isp=1600*u.s,
            thrust=[(2*u.day, [0.2]*u.N)], when=when)
        result = tell.propagate(
            transfer, 6*u.day, propagator='numerical', forceenv=electric,
            maneuvers=[raise_orbit], output='pvt')
        elements = result.final_state.kepler().elements
        sma, ecc = elements['sma'].to(u.km), elements['ecc']
        done = result.events['maneuver']
        print('without a break' if when is None else 'near apogee    ',
              f"{done.aux['delta-v'][0]:.0f}",
              f'perigee {sma*(1 - ecc):.0f}', f'apogee {sma*(1 + ecc):.0f}',
              f'after {(done.time[0] - result.start_time).to(u.day):.1f}')

The delta-v, and so the propellant, is the same. Near apogee it raises the perigee
more and the apogee less, but takes longer.

The function is checked every minute. If the engine should be on or off for less
time than that, give a dictionary with a shorter interval:
``when={'when': near_apogee, 'check every': 10*u.s}``.

**Turning the orbit.** Thrust across the orbit, ``direction=[0, 0, 1]``, turns its
plane one way in one half of the orbit and back in the other, so without ``when`` it
does nothing over a whole orbit. Within an angle :math:`w` of the ascending node, on
a circular orbit, it changes the inclination by

.. math::

    \Delta i = \frac{\Delta v}{v}\, \frac{\sin w}{w}.

The last factor is the average of the cosine of the angle from the node: 1 for a very
short arc, and 0.83 for :math:`w = 60°`.

**Limits.** Only numerical propagation takes burns with thrust, and only at a
given time, not at an event. No other burn can start until one with thrust is
over. If the run ends during the burn, ``result.events['maneuver']`` has the part
done by then, unless ``when`` hasn't let the engine run yet. A backward run must
start after the end of the burn. With ``when`` there are no backward runs and no
derivatives, and no other burn can start while the engine is waiting either.

.. _stationkeeping:

Stationkeeping
--------------

To hold an orbit against drag or the pull of the Sun and the Moon, each burn must
fit the orbit at that moment. Give a function as ``dv``. It gets the state just
before the burn, and returns the change of velocity along the axes of ``frame``,
or ``None`` for no burn. So ``at`` says when to check the orbit, and the function
says whether to burn, and how much.

**Altitude.** This satellite in a 400 km orbit loses about 300 m of semimajor axis
a day to drag. At each ascending node, the function checks how far it is below the
target, and makes up the difference once that is more than 500 m. For a small
burn along the velocity of a nearly circular orbit,
:math:`\Delta v \approx v\, \Delta a / 2a`:

.. jupyter-execute::

    target = 6778*u.km
    low_orbit = tell.kepler(
        {"sma": target, "ecc": 1e-4, "inc": 51.6*u.deg,
         "raan": 0*u.deg, "argper": 0*u.deg, "ma": 0*u.deg},
        tell.abstime('2025-01-01T00:00:00'))
    drag = tell.dragforce(tell.setgravity(8, 8, mass=500*u.kg),
                          dragcoef=2.2, dragarea=4*u.m**2)

    def raise_orbit(state):
        sma = state.kepler().elements['sma']
        if sma > target - 500*u.m:
            return None
        speed = np.linalg.norm(state.velocity_vector)
        return [0, 1, 0]*speed*(target - sma)/(2*sma)

    node = {'node': {'direction': 'up'}}
    keep = tell.Maneuver(at=node, dv=raise_orbit, count=None, isp=220*u.s)

    def semimajor_axis(maneuvers):
        """The semimajor axis at each ascending node, and the burns."""
        result = tell.propagate(
            low_orbit, 10*u.day, propagator='numerical', forceenv=drag,
            maneuvers=maneuvers, events=node, output='pvt')
        nodes = result.events['node']
        return nodes.time, nodes.kepler().elements['sma'], result.events.get('maneuver')

    fig, ax = plt.subplots(figsize=(7, 3.2))
    for label, maneuvers in [('with burns', [keep]), ('without', None)]:
        time, sma, burns = semimajor_axis(maneuvers)
        ax.plot((time - time[0]).to_value(u.day), (sma - target).to_value(u.km),
                label=label)
        if burns is not None:
            print(len(burns), 'burns,', burns.aux['delta-v'].sum().round(2))
    ax.set(xlabel='Time (days)', ylabel='Semimajor axis\nfrom the target (km)')
    ax.legend(frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    plt.show()

``count=None`` keeps checking to the end of the run. A check that returns ``None``
isn't a burn: it doesn't count toward ``count``, and isn't in
``result.events['maneuver']``.

Check at the same point of every orbit. Within an orbit, the Earth's flattening
moves the semimajor axis up and down by kilometers, which would hide the decay.
At successive ascending nodes that variation is nearly the same.

**Inclination.** The Sun and the Moon tilt a geostationary orbit by about 0.9° a
year. Where the satellite crosses the equator, its velocity across it is
:math:`v \sin i`, so that is the burn that takes the inclination back to zero:

.. jupyter-execute::

    true_equator = tell.FrameDescriptor('Earth', 'TOD')
    eme2000 = tell.FrameDescriptor('Earth', 'EME2000')
    geostationary = tell.pvtcart(
        ([42164.17, 0, 0]*u.km, [0, 3.07466, 0]*u.km/u.s),
        tell.abstime('2025-01-01T00:00:00'), frame=true_equator,
    ).transform_to(eme2000)

    def flatten(state):
        velocity = state.transform_to(true_equator).velocity_vector
        across = velocity[2]
        if across < np.linalg.norm(velocity)*np.sin(0.05*u.deg):
            return None
        return [0, 0, -1]*across

    keep = tell.Maneuver(at=node, dv=flatten, count=None)
    result = tell.propagate(
        geostationary, 90*u.day, propagator='numerical',
        forceenv=tell.ForceEnvironment(4, 4, third_bodies=('Sun', 'Moon')),
        maneuvers=[keep], output='pvt')
    result.events['maneuver'].ephemeris()['time', 'delta-v']

Over a year, this takes about 50 m/s. The function uses ``TOD``, the axes of the
Earth's true equator, and not ``state.kepler()``, whose inclination is to the
equator of the year 2000. The axis of the Earth has moved since then, by 0.14° in
2025, which is more than the limit here.

**Limits.** The burns are impulsive: a function can't be combined with ``thrust``.
There are no derivatives, and no backward runs, where the state before a burn isn't
known yet. In multibody propagation, the state the function gets is relative to the
Solar System's barycenter.

.. _prop-earth-fixed:

Earth-Fixed (ECEF) States and Ground Track
------------------------------------------

Propagators produce states in an inertial frame (``result.frame``, for
example Earth/EME2000). To express a satellite in Earth-centered,
Earth-fixed coordinates, transform the states to the
:ref:`Earth-fixed ITRF frame <earth-fixed-frame>`. Each state is rotated at
its own epoch:

.. jupyter-execute::

    itrf = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)
    result = tell.propagate(initial, np.linspace(0, 90, 31)*u.min,
                            propagator='numerical',
                            forceenv=tell.setgravity(2, 0),
                            mode='direct', output='pvt')
    earth_fixed = result.pvt().transform_to(itrf)
    print(earth_fixed.position_vector)  # ECEF position
    print(earth_fixed.velocity_vector)  # velocity relative to the rotating Earth

The ITRF velocity excludes the Earth's rotation, so its magnitude is not the
inertial speed. Transform back with ``earth_fixed.transform_to(result.frame)``.

Geodetic latitude, longitude and altitude of the sub-satellite point
(the ground track) come from :func:`~tellurion.earth_fixed_to_geodetic`;
see :ref:`geodetic-coordinates`. It accepts the propagated states directly,
transforming them to ITRF at each epoch, so the explicit transform above is
only needed when you want the Earth-fixed Cartesian state itself:

.. jupyter-execute::

    track = tell.earth_fixed_to_geodetic(result.pvt())
    print(track["latitude"], track["longitude"], track["altitude"])

These are geodetic angles. ``earth_fixed.spherical`` gives different ones:
geocentric spherical ``lon`` and ``lat``, measured from the Earth's center
(see :ref:`spherical-coordinates`). Longitudes agree, apart from the range
(spherical ``lon`` is in [0°, 360°)), but latitudes differ by up to 0.19°.

The states must carry a frame descriptor, as propagation results do; an
untagged state is rejected rather than guessed, because treating inertial
coordinates as Earth-fixed would give a wrong longitude. Altitude is above
the IERS 2010 ellipsoid unless ``earth_model`` is given. If the propagation
used a non-default :ref:`Earth model <earth-model>`, pass
``earth_model=env.earth_model`` so the ground track matches the altitude
events. To keep the ground track with an ephemeris
table:

.. jupyter-execute::

    table = result.ephemeris()
    table["lla"] = track

The ``altitude`` event (see :ref:`event`) uses the same geodetic altitude.
To compute what a ground station observes of the satellite, see
:ref:`observations`; that does not require transforming to ITRF first.

See :doc:`tutorials/ground_tracks` for plotted ground tracks, checked against
the Earth's rotation, the node regression and the Earth's flattening.

Relative Frames
---------------

After generating states with :func:`tellurion.propagate`, you can express one
spacecraft relative to another in local orbital frames:

* :func:`tellurion.lvlh` (LVLH/RSW)
* :func:`tellurion.ntw` (NTW)

and map relative states back to inertial with:

* :func:`tellurion.inv_lvlh`
* :func:`tellurion.inv_ntw`

For frame definitions, conventions, inverse transforms, and complete examples,
see :ref:`posvel-relative-frames`.


Propagation examples
=======================================

Inertial motion of a single satellite
-------------------------------------

Here's a complete example comparing propagators on a LEO orbit with
eclipse detection:

.. jupyter-execute::

    import numpy as np
    import astropy.units as u
    import tellurion as tell

    # Define initial state
    initstate = tell.pvtcart([5740.1326835, 3314.06715, 0.,
                              -2.7508268, 4.7645718, 5.5016537],
                             tell.abstime('2025-01-01T00:00:00'))

    # Ephemeris steps every half hour for 6 hours
    times = np.linspace(0.5*u.hour, 6.0*u.hour, 12)

    # Propagation events
    events = {
        'reentry': 125.0*u.km,
        'eclipse': [True, True],  # [detect umbra, detect penumbra]
        'visibility': []
    }


Method 1: Keplerian (no perturbations)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

    result_kep = tell.propagate(initstate, times, events=events,
                                propagator='keplerian', output='et')
    result_kep.states.pprint_all(max_width=-1)


Method 2: Brouwer-Lyddane (J2-J5)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

    forceenv_bl = tell.setgravity(5, 0)
    result_bl = tell.propagate(initstate, times, events=events,
                               forceenv=forceenv_bl,
                               propagator='brouwer-lyddane', output='et')


Method 3: DSST (full gravity, long-term)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

    forceenv_dsst = tell.setgravity(20, 20)
    result_dsst = tell.propagate(initstate, times, events=events,
                                 forceenv=forceenv_dsst,
                                 propagator='dsst', output='et')


Method 4: Numerical (high accuracy)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

    forceenv_num = tell.setgravity(20, 20)
    result_num = tell.propagate(initstate, times, events=events,
                                forceenv=forceenv_num,
                                propagator='numerical', output='et')


Compare results
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

    print("Keplerian position at t=4 hours:")
    print(result_kep.states[8]['position'])
    print("\nBrouwer-Lyddane position at t=4 hours:")
    print(result_bl.states[8]['position'])
    print("\nDSST position at t=4 hours:")
    print(result_dsst.states[8]['position'])
    print("\nNumerical position at t=4 hours:")
    print(result_num.states[8]['position'])

    # Check eclipse status
    print("\nEclipse transitions (Keplerian):")
    transitions = result_kep.events['sun transition']
    transitions.pprint_exclude_names = ['position', 'velocity']
    transitions.pprint_all(max_width=-1)

Motion of a secondary satellite relative to a primary
-----------------------------------------------------

First, initialize the primary and secondary states and propagate them.

.. jupyter-execute::

    import numpy as np
    import astropy.units as u
    import tellurion as tell

    icref = np.asarray([5740.1326835, 3314.06715, 0.0, -2.7508268, 4.7645718, 5.5016537])
    icsec = icref + np.asarray([1.0, 0.0, 0.0, 0.0, -0.001, 0.0])

    init_p = tell.pvtcart(icref, tell.abstime('2025-01-01T00:00:00'))
    init_s = tell.pvtcart(icsec, tell.abstime('2025-01-01T00:00:00'))

    steps = np.linspace(5.0 * u.minute, 60.0 * u.minute, 12)
    primary_series = tell.propagate(init_p, steps, output='pvt').pvt()
    secondary_series = tell.propagate(init_s, steps, output='pvt').pvt()

Secondary ephemeris
~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

   secondary_series.ephemeris().pprint_all(max_width=-1)

Relative frame ephemeris
~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

    rel_rsw = tell.lvlh(secondary_series, primary_series, tell.siunits)
    rel_rsw.ephemeris().pprint_all(max_width=-1)

    rel_ntw = tell.ntw(secondary_series, primary_series, tell.siunits)
    rel_ntw.ephemeris().pprint_all(max_width=-1)

.. _multibody:

Multibody (cislunar and interplanetary) propagation
===================================================

:func:`tellurion.propagate` also propagates a spacecraft under the
point-mass gravity of several named bodies at once.
Set ``point_mass_bodies`` on the force environment to select multibody
propagation automatically, or specify ``propagator="multibody"``.

How it works
------------

* The state is integrated in the inertial, solar-system-barycentric ICRF frame.
  This single frame is valid near Earth, near the Moon and in deep space, so
  the propagation never switches origin.
* Each body in ``point_mass_bodies`` contributes one Orekit
  ``SingleBodyAbsoluteAttraction``, with positions from the Orekit ephemerides
  (``CelestialBodyFactory`` names such as ``"Sun"``, ``"Earth"``, ``"Moon"``,
  ``"Jupiter"``). The list is required and must be nonempty and unique.
  Point-mass environments cannot be converted to legacy dictionaries.
* The initial state must carry a ``frame`` descriptor
  (see :ref:`posvel-frames`). It is converted to barycentric ICRF internally,
  and results are tagged with their frame and may be requested in any
  supported frame with ``frame=``.  Supported frames are Earth-centered
  ``FrameDescriptor("Earth", "EME2000")``, ``FrameDescriptor("Earth", "GCRF")``,
  barycentric ``FrameDescriptor("Solar System Barycenter", "ICRF")`` and
  Sun- and Moon-centered ICRF, lunar equator/node and body-oriented frames; see
  :ref:`posvel-frames`.
* Only point-mass gravity from the listed bodies is modeled: no Earth
  gravity field, drag, or radiation pressure. Earth harmonics and drag cannot
  be combined with point masses. STMs are supported; point-mass parameter
  derivatives and mean-state output are not supported.
* Reentry, altitude crossings, Earth-fixed nodes, eclipses by the Earth and Moon, Earth-station visibility and maximum-elevation events are
  supported. By default the run stops at the surface of any of the bodies, or
  125 km above the Earth; see :ref:`collision`.

Cislunar example
----------------

A highly elliptical orbit reaching lunar distance, started in Earth-centered
EME2000 and propagated for six days under Sun, Earth and Moon gravity:

.. jupyter-execute::

    import numpy as np
    import astropy.units as u
    import tellurion as tell

    eci = tell.FrameDescriptor("Earth", "EME2000")
    t0 = tell.abstime("2026-04-02T02:00:00")

    kep = tell.kepler(
        {"altper": 200*u.km, "altapo": 400000*u.km,
         "inc": 28.5*u.deg, "argper": 0*u.deg,
         "raan": 0*u.deg, "ma": 0*u.deg},
        t0)
    init = kep.pvt()
    init.frame = eci                      # tag the initial state

    env = tell.ForceEnvironment(point_mass_bodies=("Sun", "Earth", "Moon"))
    out = tell.propagate(init, np.linspace(1*u.day, 6*u.day, 6),
                         forceenv=env, frame=eci, output="pvt")
    out.ephemeris().pprint_all(max_width=-1)

The same environment supports the other one-step modes:

.. jupyter-execute::

    result = tell.propagate(init, [1, 6]*u.day, forceenv=env,
                            mode="ephemeris", frame=eci, output="pvt")
    intermediate = result.trajectory.at(3*u.day).states

Omitting ``frame=`` returns the states in barycentric ICRF, which is the
natural frame for plotting transfers that leave the Earth-Moon system:

.. jupyter-execute::

    bary = tell.propagate(init, 6*u.day, forceenv=env, output="pvt")
    print(bary.frame)                     # Solar System Barycenter / ICRF

Listing the planets near the Earth
----------------------------------

List all the planets for an accurate orbit near the Earth or the Moon, even
though they are far away. The positions of the Earth and Moon come from an
ephemeris that includes the planets' pull on them. The spacecraft feels that
pull only from the bodies you list, so if you leave the planets out, the Earth
accelerates slightly and the spacecraft doesn't follow it. The error grows with
time. This compares a geostationary orbit after 5 days with and without them:

.. jupyter-execute::

    sun_earth_moon = ("Sun", "Earth", "Moon")
    planets = ("Mercury", "Venus", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune")
    ends = [
        tell.propagate(
            tell.sample_orbit("geo1").pvt(), 5*u.day, frame=eci, output="pvt",
            forceenv=tell.ForceEnvironment(point_mass_bodies=bodies),
        ).final_state.position_vector
        for bodies in (sun_earth_moon, sun_earth_moon + planets)
    ]
    print(np.linalg.norm(ends[1] - ends[0]).to(u.km))

Most of the difference of 9.7 km is from Jupiter. The cislunar example above
leaves the planets out to keep it short.

Interplanetary example
----------------------

For a departure or heliocentric cruise, list the planets that matter and use a
longer span and looser step limit.  Here a state at Earth, on a hyperbolic
escape trajectory, is propagated for 200
days under the Sun, Earth, Mars and Jupiter:

.. jupyter-execute::

    pv_eci = np.array([7000.0, 0.0, 0.0, 0.0, 10.9, 0.0])   # km, km/s
    init = tell.pvtcart(pv_eci, tell.abstime("2026-10-01T00:00:00"),
                        frame=tell.FrameDescriptor("Earth", "EME2000"))
    env = tell.ForceEnvironment(
        point_mass_bodies=("Sun", "Earth", "Moon", "Mars", "Jupiter"))
    options = tell.MultibodyIntegratorOptions(max_step=1*u.day)
    cruise = tell.propagate(init, np.linspace(10*u.day, 200*u.day, 20),
                            forceenv=env, integrator_options=options,
                            output="pvt").pvt()
    cruise.ephemeris().pprint_all(max_width=-1)

Position is in kilometers from the solar system barycenter.

Multibody events
----------------

Events are independent of the selected point-mass bodies: for example, an
Earth eclipse detector can be requested even if Earth is not a force source.
Use the existing Earth-event options, supplying only those needed:

.. jupyter-execute::

    from astropy.coordinates import EarthLocation

    station = tell.Station(
        EarthLocation.from_geodetic(-104*u.deg, 30*u.deg), "Station")
    events = {
        "reentry": 125*u.km,
        "eclipse": [True, True],  # Earth umbra and penumbra
        "visibility": [station],
    }
    result = tell.propagate(init, [1, 3, 6]*u.day, forceenv=env,
                            events=events, mode="ephemeris",
                            frame=eci, output="pvt")
    print(result.events["sun transition"])
    print(result.events["visibility"]["Station"])
    print(result.termination_reason, result.unreached_times)

Altitude is measured relative to the same :ref:`Earth model <earth-model>` used by
the Earth-orbit propagators. The run stops on entering the region below the
threshold, whether propagating forward or backward. A state initially below
the threshold raises ``ValueError``. An altitude stop shortens the trajectory
bounds; its state is ``result.final_state``, and later requested samples are
listed in ``result.unreached_times``. The stop state is not a requested sample
unless its epoch was requested. In callback mode, only reached requested
samples are delivered.

Samples and bounded ephemeris queries carry requested node, altitude crossing,
eclipse, Moon eclipse and visibility labels.
Transition positions use the selected output frame (SSB/ICRF by
default). In two-step propagation, transitions are in the prepared
generator's SSB/ICRF frame, while ``propagate(gen, frame=...)`` selects the
frame of the returned samples. Transition records are sorted by increasing
time and their labels describe the change in increasing-time order, even for
backward propagation. Querying an ephemeris evaluates labels but does not
detect additional events. Visibility uses Earth ground stations; choosing
other observer bodies is not yet supported. ``'moon eclipse'`` works here too,
including in orbit around the Moon.

.. _collision:

Collisions with bodies
~~~~~~~~~~~~~~~~~~~~~~

A point mass has no surface, so a path through a body would go on as if nothing
had happened. A multibody run therefore stops where the spacecraft reaches the
surface of any body in ``point_mass_bodies``. Here it falls to the Moon:

.. jupyter-execute::

    lunar = tell.FrameDescriptor("Moon", "ICRF")
    falling = tell.pvtcart(([5000, 0, 0]*u.km, [0, 0.5, 0]*u.km/u.s), t0,
                           frame=lunar)
    result = tell.propagate(falling, 1*u.day, forceenv=env, frame=lunar)
    print(result.termination_reason)
    result.events["collision"]

The event's ``collision`` column has the body's name. To change the limits, give
``"collision"`` a dictionary from bodies to altitudes. Bodies that aren't in it
keep the limit at their surface, and ``None`` removes a body's limit:

.. jupyter-execute::

    result = tell.propagate(falling, 1*u.day, forceenv=env, frame=lunar,
                            events={"collision": {"Moon": 50*u.km, "Sun": None}})
    print(result.final_state.position_vector)

``"collision": False`` removes them all. The bodies are spheres with the
equatorial radii recommended by the International Astronomical Union (`Archinal
et al. 2018 <https://doi.org/10.1007/s10569-017-9805-5>`_), so mountains and
atmospheres are ignored.

The Earth is not included. Its limit is ``"reentry"``, 125 km above the
ellipsoid by default if the Earth is one of the bodies, as for Earth orbits.

A run that starts below a limit raises ``ValueError``. The distance to each body
is checked as often as the spacecraft could fall that far, from once a second to
once a day. Only a brief dip below a limit, of a few seconds at most, can be
missed.

Multibody state-transition matrices
-----------------------------------

Request an STM with ``events={"stm": True}``:

.. jupyter-execute::

    result = tell.propagate(init, [1, 3, 6]*u.day, forceenv=env,
                            events={"stm": True}, mode="ephemeris",
                            frame=eci, output="pvt", include_init=False)
    stm = result.derivatives.stm             # (3, 6, 6)
    later_stm = result.trajectory.at(2*u.day).derivatives.stm
    final_stm = result.final_derivatives.stm

STM rows describe the output state and columns the initial state,
both in the selected output frame at their respective epochs, regardless of
the initial state's input frame. The default is SSB/ICRF. In two-step
propagation, ``gen["final"]["stm"]`` is always in SSB/ICRF; requesting a
different frame from ``propagate(gen, frame=...)`` changes the returned
states, not the stored matrix. Matrices use SI Cartesian coordinates. At an altitude stop,
the final STM is evaluated at the fixed stop time and does not include
event-time sensitivity.

Point-mass parameter Jacobians are not exposed. In Orekit 13.1.9, selecting
an attraction coefficient for an absolute-PV state fails during propagation;
this limitation is distinct from STM support.

Converting between frames
-------------------------

Any supported state can be moved between Earth-centered and barycentric frames
with :meth:`~tellurion.PositionBase.transform_to` (including the origin's velocity):

.. jupyter-execute::

    bary = tell.FrameDescriptor("Solar System Barycenter", "ICRF")
    earth_view = cruise.transform_to(tell.FrameDescriptor("Earth", "EME2000"))
    back = earth_view.transform_to(bary)

.. _prop-horizons-oem:

Using Horizons or OEM states
----------------------------

States from :func:`tellurion.horizons` and :func:`tellurion.oempvt` arrive
with frame descriptors, and can be used as initial states or as reference
trajectories to compare against. A Horizons query with ``center="@399"`` and
``refplane="earth"`` returns an Earth-centered state with ICRF-aligned axes,
tagged Earth/GCRF. This can be propagated directly; the multibody propagator
transforms it to barycentric ICRF, including the Earth's position and velocity:

.. not run: queries JPL Horizons, which needs network access

.. code-block:: python

    ref = tell.horizons("-1024", "@399",
                        "2026-04-02T02:00:00", "2026-04-05T02:00:00", "1h")
    init = ref[0]
    env = tell.ForceEnvironment(point_mass_bodies=("Sun", "Earth", "Moon"))
    mine = tell.propagate(init, np.linspace(1*u.hour, 3*u.day, 72),
                          forceenv=env, output="pvt").pvt()
    mine = mine.transform_to(tell.FrameDescriptor("Earth", "GCRF"))

Comparing ``mine`` with the later Horizons or OEM rows then shows the effect of
unmodeled forces (thrust, solar radiation pressure, Earth's non-spherical
field), which is typically what limits cislunar accuracy.

See :doc:`tutorials/multibody` for Orion's Artemis II flyby propagated and
compared with its published trajectory, the bodies a barycentric propagation
needs, and the multibody state transition matrix.

Tuning and limitations
----------------------

* :class:`tellurion.MultibodyIntegratorOptions` configures scalar relative and
  absolute tolerances (defaults ``1e-12`` and ``1e-3``) and step limits
  (defaults 0.001 s and 1 day) for the Dormand-Prince 8(5,3) integrator.
  Absolute tolerance is applied to SI position and velocity components.
* Direct, callback and ephemeris modes are supported, as is two-step
  propagation. A one-step multibody sequence must be monotonic and entirely on one side of the initial
  epoch, allowing backwards propagation with decreasing times. Ephemeris
  queries may be in any order within the resulting bounds.
* Descriptors that Tellurion cannot resolve raise ``ValueError`` rather than
  being guessed; see :ref:`posvel-frames` for the supported frames.
* Earth-orbit force environments do not make the ordinary propagators
  barycentric multibody propagators.
* Orekit data (ephemerides, in particular DE) must be installed; see
  :doc:`installation`.

API Reference
=============

.. autofunction:: tellurion.prepare

.. autofunction:: tellurion.propagate

.. autoclass:: tellurion.PropagationResult

.. autoclass:: tellurion.PropagationDerivatives

.. autoclass:: tellurion.PropagationEphemeris
   :members: at

.. autoclass:: tellurion.PropagationSample

.. autoclass:: tellurion.IntegratorOptions

.. autoclass:: tellurion.MultibodyIntegratorOptions

.. autoclass:: tellurion.Maneuver

.. autoclass:: tellurion.ForceEnvironment

.. autoclass:: tellurion.DragOptions

.. autofunction:: tellurion.setgravity

.. autofunction:: tellurion.dragforce

.. seealso::

   | :ref:`element` — orbital element representations
   | :ref:`posvel` — position-velocity-time objects
   | :ref:`lambert` — Lambert transfer workflows
   | :doc:`tutorials/lambert1` — Lambert transfer tutorial notebook
   | :doc:`tutorials/state_transition_matrix` — state transition matrix tutorial notebook
