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
* **Flexible input**: Keplerian, circular, equinoctial, or Cartesian coordinates
* **One-step workflows**: Direct, callback and reusable ephemeris propagation
* **Two-step workflow**: Prepare propagation, then propagate to arbitrary times

Getting Started
===============

One-Step Direct Propagation
---------------------------

Pass an initial state and requested times to :func:`tellurion.propagate`::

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
``output='et'``; sequences produce a PVT series or table. The legacy two-step
API still includes the initial state by default, even for scalar requests.
The Earth-orbit propagators interpret initial Cartesian coordinates in their
propagator frame; a supplied frame descriptor must match that frame. SGP4
uses a scalar SGP4 mean element set as input and transforms its TEME states
and event transition positions to the force environment's celestial frame.
The output frame is available as ``result.frame``. An ephemeris table records
it too, in ``table.meta["frame"]``, and states taken from the table with
``.pvt()`` are tagged with it.

For example, select DSST or Brouwer-Lyddane with an explicit state type::

    dsst = tell.propagate(initial, [5, 10]*u.min, propagator='dsst',
                          forceenv=tell.setgravity(2, 0), state_type='osculating',
                          mode='direct', output='pvt')
    bl = tell.propagate(initial, [5, 10]*u.min, propagator='brouwer-lyddane',
                        forceenv=tell.setgravity(5, 0), state_type='mean',
                        mode='ephemeris', output='pvt')
    mean_state = bl.trajectory.at(7*u.min).states

For SGP4, supply a scalar ``MeanElementSetT`` obtained from
:func:`~tellurion.spacetrack_latest`; ``propagator='auto'`` selects SGP4::

    iss = tell.spacetrack_latest(25544, stclient=stclient)[25544]
    sgp4 = tell.propagate(iss, [5, 10]*u.min, mode='ephemeris', output='pvt')
    later = sgp4.trajectory.at(7*u.min).states

See :doc:`tutorials/sgp4` for why SGP4's mean elements aren't osculating ones
and how to start another propagator from an element set.

In direct and ephemeris modes, ``result.states`` contains reached requested
samples, or ``None`` if none were reached. If the altitude detector stops
propagation, the stop state is available as ``result.final_state``,
``termination_reason`` is ``'altitude'``, and remaining requested times are
in ``unreached_times``. Eclipse and
visibility transition outputs are in ``result.events`` under the same keys
as in the two-step generator. If supported STM or drag-parameter Jacobians are enabled,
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
the state and derivative series in the result::

    def consume(state, derivatives):
        print(state.time, state.position_vector)
        if derivatives is not None:
            print(derivatives.stm)

    events = {'altitude': 125*u.km, 'eclipse': [], 'visibility': [], 'stm': True}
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

One-Step Ephemeris Propagation
------------------------------

Use ``mode='ephemeris'`` to generate a reusable bounded trajectory. The result
includes the reached requested samples, as in direct mode, and a
``result.trajectory`` that can be queried later::

    events = {'altitude': 125*u.km, 'eclipse': [], 'visibility': [], 'stm': True}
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
in :func:`~tellurion.dragforce`::

    forceenv = tell.dragforce(tell.setgravity(2, 0), 'hp',
                             dragcoef=[1.0, True], dragarea=1.0)
    events = {'altitude': 125*u.km, 'eclipse': [], 'visibility': [], 'stm': True}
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

Two-Step Propagation
--------------------

Why use two steps?
~~~~~~~~~~~~~~~~~~

The two-step API separates preparing a trajectory from sampling it. Call
:func:`tellurion.prepare` once to configure and propagate over a fixed time
span, then call :func:`tellurion.propagate` on the returned generator to
sample that prepared trajectory at one or more sets of times. This is useful
when the propagation setup is reused for different sample requests, and
preserves Tellurion's original prepare-then-propagate workflow.

For new code, the one-step API is often simpler: pass an initial state and
requested times to :func:`tellurion.propagate`. Choose ``mode='direct'`` when
the requested samples are known and no later trajectory queries are needed,
``mode='callback'`` to process samples without retaining the series, or
``mode='ephemeris'`` when you need to query the trajectory later. One-step
ephemeris mode offers reusable bounded queries without a separate preparation
call. The two-step API remains useful when you want to prepare once and sample
the resulting trajectory repeatedly.

The two-step API also has different defaults: it includes the initial state
when propagating, even for scalar time requests. See
:ref:`propagation` for the one-step ``include_init`` rules.

Basic Usage
-----------

Propagate a satellite orbit using the two-step process::

    import astropy.units as u
    import tellurion as tell

    # Initial state as position-velocity-time
    initstate = tell.pvtcart([5740.1326835, 3314.06715, 0.,
                              -2.7508268, 4.7645718, 5.5016537],
                             tell.abstime('2025-01-01T00:00:00'))

    # Step 1: Prepare propagation
    proptime = 1.0 * u.day
    gen = tell.prepare(initstate, proptime, propagator='keplerian')

    # Step 2: Propagate to specific times
    times = [0.5*u.day, 0.75*u.day, 1.0*u.day]
    ephemeris = tell.propagate(gen, times, output='et')

    ephemeris.pprint_all(max_width=-1)

Choosing a Propagator
---------------------

The :func:`tellurion.prepare` function automatically selects a propagator based on the
initial state type and force environment::

    # Auto-selection (recommended)
    gen = tell.prepare(initstate, proptime)

    # Explicit selection
    gen = tell.prepare(initstate, proptime, propagator='keplerian')
    gen = tell.prepare(initstate, proptime, propagator='brouwer-lyddane',
                      forceenv=tell.setgravity(5, 0))
    gen = tell.prepare(initstate, proptime, propagator='dsst',
                      forceenv=tell.setgravity(20, 20))
    gen = tell.prepare(initstate, proptime, propagator='numerical',
                      forceenv=tell.setgravity(20, 20))

Each propagator needs a suitable force environment; other combinations
raise `ValueError`:

* Keplerian uses only Earth's GM, so any Earth environment works,
  including ``kepleranalytic()``.
* Brouwer-Lyddane uses the zonal harmonics :math:`J_2` to :math:`J_5`, so
  it needs a gravity field of degree 5 or more, e.g. ``setgravity(5, 0)``.
* Numerical and DSST need a gravity field from ``setgravity()``;
  ``kepleranalytic()`` has none. ``setgravity(0, 0)`` gives point-mass
  gravity.

The initial state can be a :class:`~tellurion.PositionVelocityT` or an
element set (Keplerian, equinoctial or circular), including circular and
equatorial orbits; SGP4 needs a :class:`~tellurion.MeanElementSetT`.

``proptime`` sets the end of the prepared propagation. It is read by
:func:`~tellurion.abstime` relative to the initial epoch, like the times
given to :func:`~tellurion.propagate`: a duration (negative to propagate
backward), including a number of seconds or a string such as
``'1d 2hr'``, or an absolute time::

    gen = tell.prepare(initstate, 6*u.hour)
    gen = tell.prepare(initstate, '2025-01-01T06:00:00')

Numerical and DSST ``prepare`` need a nonzero span; one-step
:func:`~tellurion.propagate` accepts a zero span with every propagator.

.. _prop-numerical-controls:

Numerical Controls
------------------

:class:`tellurion.IntegratorOptions` sets the numerical controls used by
:func:`tellurion.prepare`. Omitting it preserves the defaults below.
Options are per run; changing one does not change the defaults for other
runs. ``gen['integrator_options']`` records the effective options for
numerical, DSST and Brouwer-Lyddane runs.

.. list-table:: Options and applicability
   :header-rows: 1
   :widths: 23 14 23 40

   * - Option
     - Default
     - Propagators
     - Meaning
   * - ``min_step``
     - 0.001 s
     - Numerical, DSST
     - Minimum adaptive integration step.
   * - ``max_step``
     - 1000 s
     - Numerical, DSST
     - Maximum adaptive integration step.
   * - ``initial_step``
     - 60 s
     - Numerical, DSST
     - Starting step size; subsequent steps are adapted by the integrator.
   * - ``position_tolerance``
     - 0.001 m
     - Numerical, DSST
     - Position-error scale from which Orekit derives absolute and relative
       integration tolerances for the initial orbit.
   * - ``mean_conversion_tolerance``
     - ``1e-5``
     - Brouwer-Lyddane
     - Dimensionless convergence threshold used in conversion from
       osculating to Brouwer-Lyddane mean elements.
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
``min_step <= initial_step <= max_step``. The conversion tolerance must be
a finite positive number, the iteration limit a positive integer, and the
damping ``None`` or a number in (0, 1].
Quantities are stored in seconds or meters. Options are immutable; create a
new object to change them.

Setting options
~~~~~~~~~~~~~~~

Specify only the options to change; the others keep their defaults. Any
compatible units are accepted::

    import astropy.units as u
    import tellurion as tell

    # Defaults
    default = tell.IntegratorOptions()

    # Change one option
    capped = tell.IntegratorOptions(max_step=5*u.min)

    # Change several integration options
    tight = tell.IntegratorOptions(
        min_step=0.01*u.s,
        max_step=300*u.s,
        initial_step=30*u.s,
        position_tolerance=1*u.mm,
    )

    # Mean-conversion options, for Brouwer-Lyddane
    conversion = tell.IntegratorOptions(
        mean_conversion_tolerance=1e-6,
        mean_conversion_max_iterations=200,
    )

    # Derive a variant by copying an existing object
    import dataclasses
    looser = dataclasses.replace(tight, position_tolerance=1*u.cm)

    gen = tell.prepare(initstate, 1*u.day, propagator='numerical',
                       forceenv=tell.setgravity(20, 20),
                       integrator_options=tight)
    print(gen['integrator_options'].max_step)   # 300.0 s

Numerical and DSST integration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Both use an adaptive Dormand-Prince integrator. It chooses steps between the
minimum and maximum according to its error estimates; ``initial_step`` is
only the starting choice. These are **internal integration steps**, not
the times requested from ``tell.propagate``. In particular, ``max_step``
does not set the spacing of returned samples or configure event-detector
checking intervals.

For example, to cap internal steps at five minutes while keeping the other
defaults::

    options = tell.IntegratorOptions(max_step=300*u.s)
    gen = tell.prepare(initstate, 1*u.day, propagator='numerical',
                       forceenv=tell.setgravity(20, 20),
                       integrator_options=options)
    samples = tell.propagate(gen, [10*u.min, 40*u.min], output='pvt')

The same integration controls apply to both the osculating and mean runs
when DSST mean output requires two propagations.

Start with the defaults and vary one control at a time:

* **Position tolerance:** A smaller value generally makes the integrator
  work harder; a larger one may be faster but less precise. Orekit derives
  tolerances for the state components from this scale and the initial orbit.
  These are local error estimates, not a guarantee of final position error.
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
that conversion for output states. Both use the following controls::

    options = tell.IntegratorOptions(
        mean_conversion_tolerance=1e-6,
        mean_conversion_max_iterations=500,
    )
    gen = tell.prepare(initstate, 1*u.day, propagator='brouwer-lyddane',
                       forceenv=tell.setgravity(5, 0),
                       state_type='mean', integrator_options=options)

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
it. In tests on low Earth orbits, the default tolerance of 1e-5 left
position differences of 15 to 50 m (up to 100 m with damping 0.25), 1e-8
a few centimeters, and 1e-10 under a millimeter, with no noticeable change
in run time::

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

For example::

    options = tell.IntegratorOptions(
        mean_conversion_max_iterations=2000,
        mean_conversion_damping=0.25,
        mean_conversion_tolerance=1e-10,
    )
    gen = tell.prepare(initstate, 1*u.day, propagator='brouwer-lyddane',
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

* Fastest computation
* The default force environment is sufficient, so ``forceenv`` need not be explicitly specified
* Osculating elements match the orbit at initial epoch only

**Example:**

.. code-block:: python

    gen = tell.prepare(initstate, proptime, propagator='keplerian')
    result = tell.propagate(gen, [0.5*u.day])

Brouwer-Lyddane (zonal perturbations)
-------------------------------------

Analytic propagator with mean element theory accounting for second through
fifth-order zonal harmonics (:math:`J_2` through :math:`J_5`). Specifically designed to handle circular
and equatorial orbits.

**When to use:**

* Medium-accuracy propagation needed
* Perturbation effects important (:math:`J_2` precession of the node, etc.)
* Fast computation essential
* Circular or equatorial orbits (key advantage over Keplerian)

**Characteristics:**

* Faster than numerical integration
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

.. code-block:: python

    forceenv = tell.setgravity(5, 0)  # J2-J5 gravity model
    gen = tell.prepare(initstate, proptime, 
                      forceenv=forceenv, 
                      propagator='brouwer-lyddane')
    result = tell.propagate(gen, [0.5*u.day])

**Handling Circular Orbits:**

For circular orbits, pass initial state in circular element form::

    # LEO circular orbit - convert to circular elements first
    initstate_circ = leo_pvt.circular()
    gen = tell.prepare(initstate_circ, proptime, 
                      forceenv=forceenv,
                      propagator='brouwer-lyddane')

**Handling Equatorial Orbits:**

For equatorial orbits, pass initial state in equinoctial element form::

    # GEO equatorial orbit - convert to equinoctial elements
    initstate_eq = geo_pvt.equinoctial()
    gen = tell.prepare(initstate_eq, proptime,
                      forceenv=forceenv,
                      propagator='brouwer-lyddane')

DSST (Semi-Analytical)
----------------------

Semi-analytical propagator using Draper Semi-analytical Satellite
Theory.  Combines numerical integration with perturbation averaging
for efficient long-term propagation with full gravity model.

**When to use:**

* Long-duration propagation (days to weeks)
* Full gravity model needed (not just :math:`J_2`--:math:`J_5`)
* Better speed/accuracy tradeoff than pure numerical integration
* All orbit types including circular and equatorial

**Characteristics:**

* Faster than numerical integration (2-10x speedup)
* Full spherical harmonic gravity model support
* Accounts for zonal and tesseral harmonics
* Semi-analytical (not pure analytic)
* Handles all singular coordinate cases
* Excellent for long-term propagation

**Advantages over Numerical Integration:**

* Significantly faster (2-10x depending on gravity degree/order)
* Can handle extended propagation periods
* Still uses full gravity model
* Smaller numerical errors due to averaging over orbital period

**Advantages over Brouwer-Lyddane:**

* Supports full tesseral harmonics
* More accurate for long-term propagation
* Better for higher-degree gravity models

**Example:**

.. code-block:: python

    forceenv = tell.setgravity(20, 20)  # Full 20x20 gravity model
    gen = tell.prepare(initstate, proptime,
                      forceenv=forceenv,
                      propagator='dsst')
    result = tell.propagate(gen, [2.0*u.day])

**Long-Term Propagation Example:**

.. code-block:: python

    # Propagate for one month with DSST
    proptime = 30.0 * u.day
    forceenv = tell.setgravity(20, 20)
    
    gen = tell.prepare(initstate, proptime,
                      forceenv=forceenv,
                      propagator='dsst')
    
    # Request positions at multiple times
    times = np.linspace(1.0*u.day, 30.0*u.day, 30)
    result = tell.propagate(gen, times, output='et')

**Comparison: DSST vs Numerical for LEO (50 day propagation):**

.. code-block:: python

    import time
    
    proptime = 50.0 * u.day
    forceenv = tell.setgravity(20, 20)
    times = np.linspace(1.0*u.day, 50.0*u.day, 50)
    
    # Numerical propagation
    t0 = time.time()
    gen_num = tell.prepare(initstate, proptime, forceenv=forceenv,
                          propagator='numerical')
    result_num = tell.propagate(gen_num, times, output='et')
    t_num = time.time() - t0
    
    # DSST propagation
    t0 = time.time()
    gen_dsst = tell.prepare(initstate, proptime, forceenv=forceenv,
                           propagator='dsst')
    result_dsst = tell.propagate(gen_dsst, times, output='et')
    t_dsst = time.time() - t0
    
    print(f"Numerical: {t_num:.2f}s")
    print(f"DSST: {t_dsst:.2f}s")
    print(f"Speedup: {t_num/t_dsst:.1f}x")

**Handling Circular Orbits:**

For circular orbits, convert to circular elements first::

    initstate_circ = leo_pvt.circular()
    gen = tell.prepare(initstate_circ, proptime,
                      forceenv=forceenv,
                      propagator='dsst')

**Handling Equatorial Orbits:**

For equatorial orbits, convert to equinoctial elements::

    initstate_eq = geo_pvt.equinoctial()
    gen = tell.prepare(initstate_eq, proptime,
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
* Slowest computation
* Configurable gravity degree/order
* Optional drag force model
* Handles all singular coordinate cases

**Example:**

.. code-block:: python

    forceenv = tell.setgravity(20, 20)  # 20x20 gravity model
    gen = tell.prepare(initstate, proptime,
                      forceenv=forceenv,
                      propagator='numerical')
    result = tell.propagate(gen, [0.5*u.day])

**With Atmospheric Drag:**

.. code-block:: python

    forceenv = tell.setgravity(20, 20, mass=1000.0)
    forceenv = tell.dragforce(forceenv, dragcoef=2.2, dragarea=1.0)
    gen = tell.prepare(initstate, proptime,
                      forceenv=forceenv,
                      propagator='numerical')
    result = tell.propagate(gen, [0.5*u.day])

Force Environments
==================

``forceenv`` describes Earth gravity, spacecraft mass and optional drag;
it does not configure integration controls, events or output frames.
:func:`tellurion.setgravity`, :func:`tellurion.kepleranalytic` and
:func:`tellurion.dragforce` return immutable :class:`tellurion.ForceEnvironment`
objects. A configuration can also be constructed directly::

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
``kepleranalytic()`` has no configured gravity field and selects the analytic
two-body path; the default environment corresponds to ``setgravity(0, 0)``.
For multibody propagation, configure ``point_mass_bodies`` instead; see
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

* **The force environment**, ``ForceEnvironment(earth_model=...)``, or
  ``setgravity(..., earth_model=...)`` and ``kepleranalytic(earth_model=...)``.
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
that a ground track's altitude agrees with the altitude events::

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
example, both of these use WGS84 for all Earth geometry::

    earth_env = tell.setgravity(2, 0, earth_model="wgs84")
    multibody_env = tell.ForceEnvironment(
        point_mass_bodies=("Sun", "Earth", "Moon"), earth_model="wgs84")

Force Model Recipes
===================

Use these practical force-environment recipes as starting points.
See :doc:`tutorials/numerical_propagation` for what the gravity field and
drag do to an orbit, a propagator comparison, and choosing integrator
tolerances.

Two-Body Baseline (fastest)
---------------------------

Use analytic Keplerian propagation with no perturbation model::

    gen = tell.prepare(initstate, 1.0*u.day, propagator='keplerian')

J2-J5 Analytic Screening
------------------------

Capture dominant zonal perturbations with Brouwer-Lyddane::

    forceenv = tell.setgravity(5, 0)  # J2-J5 zonal terms
    gen = tell.prepare(initstate, 2.0*u.day,
                      forceenv=forceenv,
                      propagator='brouwer-lyddane')

DSST Long-Arc Tradeoff
----------------------

Use DSST for longer arcs with full gravity and better speed than full
numerical integration::

    forceenv = tell.setgravity(20, 20)
    gen = tell.prepare(initstate, 15.0*u.day,
                      forceenv=forceenv,
                      propagator='dsst')

Numerical + Drag (LEO)
----------------------

Use numerical propagation when atmospheric drag is mission-significant::

    forceenv = tell.setgravity(20, 20, mass=1000.0)
    forceenv = tell.dragforce(forceenv, atmdensname='hp',
                             dragcoef=2.2, dragarea=1.0)
    gen = tell.prepare(initstate, 1.0*u.day,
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
   :widths: 20, 15, 15, 15, 15, 20

   * - Propagator
     - Speed
     - Accuracy
     - Max Gravity
     - Best For
     - Duration

   * - Keplerian
     - ★★★★★
     - ★★☆☆☆
     - None
     - Quick estimates
     - Any

   * - Brouwer-Lyddane
     - ★★★★☆
     - ★★★☆☆
     - J2-J5 only
     - Medium accuracy, mean elements
     - Days

   * - DSST
     - ★★★☆☆
     - ★★★★☆
     - Full (20x20+)
     - Long-term, full gravity
     - Weeks-months

   * - Numerical
     - ★★☆☆☆
     - ★★★★★
     - Full (20x20+)
     - High accuracy, drag
     - Hours-days

Input Coordinate Systems
========================

All propagators accept initial states in multiple coordinate representations:

Cartesian (Position-Velocity)
------------------------------

Traditional Cartesian coordinates (x, y, z, vx, vy, vz)::

    pvt = tell.pvtcart([5740.1, 3314.1, 0., -2.75, 4.76, 5.50],
                       tell.abstime('2025-01-01T00:00:00'))
    gen = tell.prepare(pvt, 1.0*u.day)

Keplerian Elements
------------------

Six classical orbital elements (sma, ecc, inc, argper, raan, ma/ta)::

    kep = tell.kepler({'sma': 6720*u.km, 'ecc': 0.001,
                       'inc': 51.6*u.deg, 'argper': 0*u.deg,
                       'raan': 0*u.deg, 'ma': 0*u.deg},
                      tell.abstime('2025-01-01T00:00:00'))
    gen = tell.prepare(kep, 1.0*u.day)

Circular Elements
-----------------

For non-equatorial circular orbits (sma, cex, cey, inc, raan, mla/tla)::

    circ = leo_pvt.circular()
    gen = tell.prepare(circ, 1.0*u.day)

Equinoctial Elements
--------------------

For all orbits including equatorial (sma, ex, ey, hx, hy, ml/tl)::

    eq = geo_pvt.equinoctial()
    gen = tell.prepare(eq, 1.0*u.day)

.. _event:

Discrete state and event
========================

An *event* is a transition of some *discrete state* from one value to another. For example, a transition from full sunlight to penumbra is an eclipse event. Tellurion can record several discrete states for any ephemeris, and create an ephemeris table of the transition events for that class of state.

To detect and record states and events during propagation, using the ``events`` dictionary when calling
:func:`~tellurion.prepare`.

The dictionary takes the keys ``'altitude'``, ``'eclipse'``, ``'visibility'``
and ``'stm'``; any other key raises ``ValueError``. Missing keys take their
defaults: for Earth propagation an altitude limit of 125 km, no eclipse or
visibility events, and no STM. So ``{'eclipse': [True, True]}`` is enough to
add eclipse detection to the defaults, and ``{}`` is the same as no
dictionary.

See :doc:`tutorials/events_lifetime` for eclipse transitions merged with
samples and checked against the beta-angle formula, and for orbital lifetime
under drag.

Events are found by checking each condition at least every 10 s for
visibility and every 60 s for eclipse and altitude. A state that lasts less
than that, such as a visibility pass of a few seconds, can be missed.

Eclipse Detection
-----------------

Detect when the satellite enters Earth's shadow::

    events = {
        'altitude': 125.0*u.km,
        'eclipse': [True, True],  # [detect umbra, detect penumbra]
        'visibility': []
    }
    gen = tell.prepare(initstate, proptime, events=events)

The ephemeris will include an ``'eclipse'`` column with status at each time:

* ``'s'`` — full sunlight
* ``'p'`` — penumbra (partial eclipse)
* ``'u'`` — umbra (total eclipse)

The labels are also in the ``aux`` dict of a PVT result, as an array with one
label per state (see :ref:`aux-attributes`)::

    result = tell.propagate(gen, times, output='pvt')
    print(result.aux['eclipse'])  # ['s' 'p' 'p' 'u' 'u' 'p' 'p' 's' 's']

The generator's ``'sun transition'`` entry contains the times of eclipse
transitions::

    sun_trans = gen['sun transition']
    sun_trans.ephemeris().pprint_all(max_width=-1)

Altitude Termination
--------------------

Stop propagation if altitude drops below a threshold::

    events = {'altitude': 125.0*u.km, 'eclipse': [], 'visibility': []}
    gen = tell.prepare(initstate, proptime, events=events)

Propagation will terminate when the satellite reaches the specified geodetic
altitude above the force environment's :ref:`Earth model <earth-model>`. This replaces the earlier
spherical-Earth altitude threshold and can change event times, especially
away from the equator. For a negative ``proptime``, propagation backward in
time stops at the same limit. An initial state already below the limit raises
``ValueError``, since the run would never cross it. Set ``'altitude'`` to
``None`` (or ``False``) to propagate without a limit.

If ``prepare`` stopped at the limit, the generator covers only the time up to
the stop: :func:`~tellurion.propagate` raises ``ValueError`` for later times
(earlier times, for a backward run). Analytical propagators (Keplerian,
Brouwer-Lyddane, SGP4) still give states beyond ``proptime`` when there was
no stop; numerical and DSST generators cover only the prepared span.

.. _ground-station-visibility:

Ground Station Visibility
--------------------------

Detect when a satellite is above a ground station's minimum elevation. Pass
a sequence of :class:`~tellurion.Station` objects in ``events["visibility"]``;
see :ref:`ground-stations` for how to define them::

    from astropy.coordinates import EarthLocation
    import astropy.units as u

    stations = [
        tell.Station(EarthLocation.of_site("McDonald Observatory"), "McDonald"),
        tell.Station(tell.lla(33.552361*u.deg, -98.763839*u.deg, 0*u.m),
                     "Kickapoo", minimum_elevation=30*u.deg),
    ]

    events = {
        'altitude': 125*u.km,
        'eclipse': [],
        'visibility': stations
    }
    gen = tell.prepare(initstate, proptime, events=events)

Station names must be unique. Transition results are indexed by station
name, for example ``gen["visibility"]["McDonald"]``, and samples carry a
``"McDonald visibility"`` label. See :ref:`station-visibility` for details.

.. _prop-two-step-stm:

State Transition Matrix (STM)
-----------------------------

In the two-step workflow, request the final state transition matrix by
setting ``'stm': True`` in the ``events`` dictionary::

    events = {
        'altitude': 125.0*u.km,
        'eclipse': [],
        'visibility': [],
        'stm': True,
    }
    gen = tell.prepare(initstate, proptime, events=events,
                       forceenv=tell.setgravity(20, 20),
                       propagator='numerical')

``prepare`` performs propagation, and the final STM is available immediately
in ``gen['final']``. It describes the actual final state, including an
altitude stop:

.. code-block:: python

    phi = gen['final']['stm']
    print(phi.shape)  # (6, 6)

If drag-parameter partial derivatives are enabled in the force model, the
final parameter Jacobian is also stored, with one column per selected
parameter, named ``'drag coefficient'`` or ``'drag area'``. Area derivatives
are per m².

.. code-block:: python

    pjac = gen['final']['parameters jacobian']
    names = gen['final']['parameter names']  # e.g. ('drag area',)

Only the numerical propagator provides drag-parameter derivatives, and the
DSST and SGP4 propagators provide no derivatives; requesting them raises
`ValueError`.

Use the STM to estimate sensitivity of final Cartesian state to small changes
in the initial Cartesian state. Later calls to ``propagate(gen, ...)`` sample
the prepared trajectory; they do not replace this matrix with sampled STMs.
The two-step output shown here provides final derivatives only; for derivatives
at requested times in the one-step workflows, see
:ref:`prop-one-step-derivatives`.

See :doc:`tutorials/state_transition_matrix` for a step-by-step STM workflow.

Propagation Output
==================

The :func:`~tellurion.prepare` returns a generator dictionary with propagation
setup. The :func:`~tellurion.propagate` function then computes the position and velocity over the requested time steps as a :class:`~tellurion.PositionVelocityT` or an :ref:`ephemeris`.

Mean and Osculating States
--------------------------

The ``state_type`` argument of :func:`~tellurion.prepare` or one-step
:func:`~tellurion.propagate` selects the orbit represented by the output,
independently of the ``output`` format::

    gen = tell.prepare(initstate, 1*u.day, forceenv=tell.setgravity(5, 0),
                       propagator='dsst', state_type='osculating')
    pvt = tell.propagate(gen, times, output='pvt')

    result = tell.propagate(initstate, times, forceenv=tell.setgravity(5, 0),
                            propagator='dsst', state_type='osculating',
                            mode='direct', output='pvt')

``'osculating'`` is supported for all propagators. ``'mean'`` is supported
for DSST and Brouwer-Lyddane; other propagators reject it. For backward
compatibility the default is mean for DSST and osculating for the others.
The selected type is recorded in ``gen['state_type']`` or
``result.state_type``.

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

Control output format with the ``output`` parameter::

    # Ephemeris table (default)
    ephem = tell.propagate(gen, times, output='et')

    # Position-Velocity-Time object
    pvt = tell.propagate(gen, times, output='pvt')

Ephemeris Table (ET)
~~~~~~~~~~~~~~~~~~~~

A :class:`~astropy.timeseries.TimeSeries` with columns for position, velocity, time, and any
requested auxiliary data::

    ephem = tell.propagate(gen, times, output='et')
    print(ephem)
    print(ephem['position'])  # Cartesian position
    print(ephem['velocity'])  # Cartesian velocity
    print(ephem['sunlight']) # Eclipse status (if detected)

Position-Velocity (PVT)
~~~~~~~~~~~~~~~~~~~~~~~

Native :class:`~tellurion.PositionVelocityT` object with methods for coordinate conversion::

    pvt = tell.propagate(gen, times, output='pvt')
    print(pvt.cartesian)
    print(pvt.spherical)
    kep = pvt.kepler()

.. _prop-earth-fixed:

Earth-Fixed (ECEF) States and Ground Track
------------------------------------------

Propagators produce states in an inertial frame (``result.frame``, for
example Earth/EME2000). To express a satellite in Earth-centered,
Earth-fixed coordinates, transform the states to the
:ref:`Earth-fixed ITRF frame <earth-fixed-frame>`. Each state is rotated at
its own epoch::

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
only needed when you want the Earth-fixed Cartesian state itself::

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
table::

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

    proptime = 8.0 * u.hour
    # Ephemeris steps every half hour for 6 hours
    times = np.linspace(0.5*u.hour, 6.0*u.hour, 12)

    # Propagation events
    events = {
        'altitude': 125.0*u.km,
        'eclipse': [True, True],  # [detect umbra, detect penumbra]
        'visibility': []
    }


Method 1: Keplerian (fast, no perturbations)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

    gen_kep = tell.prepare(initstate, proptime, events=events,
                          propagator='keplerian')
    result_kep = tell.propagate(gen_kep, times, output='et')
    result_kep.pprint_all(max_width=-1)


Method 2: Brouwer-Lyddane (medium speed, J2-J5)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

    forceenv_bl = tell.setgravity(5, 0)
    gen_bl = tell.prepare(initstate, proptime, events=events,
                          forceenv=forceenv_bl,
                          propagator='brouwer-lyddane')
    result_bl = tell.propagate(gen_bl, times, output='et')


Method 3: DSST (medium speed, full gravity, long-term)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

    forceenv_dsst = tell.setgravity(20, 20)
    gen_dsst = tell.prepare(initstate, proptime, events=events,
                            forceenv=forceenv_dsst,
                            propagator='dsst')
    result_dsst = tell.propagate(gen_dsst, times, output='et')


Method 4: Numerical (slow, high accuracy)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

    forceenv_num = tell.setgravity(20, 20)
    gen_num = tell.prepare(initstate, proptime, events=events,
                           forceenv=forceenv_num,
                           propagator='numerical')
    result_num = tell.propagate(gen_num, times, output='et')


Compare results
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

    print("Keplerian position at t=4 hours:")
    print(result_kep[8]['position'])
    print("\nBrouwer-Lyddane position at t=4 hours:")
    print(result_bl[8]['position'])
    print("\nDSST position at t=4 hours:")
    print(result_dsst[8]['position'])
    print("\nNumerical position at t=4 hours:")
    print(result_num[8]['position'])

    # Check eclipse status
    print("\nEclipse transitions (Keplerian):")
    gen_kep['sun transition'].pprint_exclude_names =['position', 'velocity']
    gen_kep['sun transition'].pprint_all(max_width=-1)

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
    primary_series = tell.propagate(tell.prepare(init_p, 1.0 * u.hour), steps, include_init=True, output='pvt')
    secondary_series = tell.propagate(tell.prepare(init_s, 1.0 * u.hour), steps, include_init=True, output='pvt')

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

:func:`tellurion.prepare` and :func:`tellurion.propagate` also propagate a
spacecraft under the point-mass gravity of several named bodies at once.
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
  Moon-centered ICRF, lunar equator/node and body-oriented frames; see
  :ref:`posvel-frames`.
* Only point-mass gravity from the listed bodies is modeled: no Earth
  gravity field, drag, or radiation pressure. Earth harmonics and drag cannot
  be combined with point masses. STMs are supported; point-mass parameter
  derivatives and mean-state output are not supported.
* Altitude termination, Earth eclipse and Earth-station visibility events are
  supported. Omitting events requests none for multibody propagation; the
  Earth-orbit default still enables the altitude detector.

Cislunar example
----------------

A highly elliptical orbit reaching lunar distance, started in Earth-centered
EME2000 and propagated for six days under Sun, Earth and Moon gravity::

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
    init = tell.pvt(kep)
    init.frame = eci                      # tag the initial state

    env = tell.ForceEnvironment(point_mass_bodies=("Sun", "Earth", "Moon"))
    gen = tell.prepare(init, 6*u.day, forceenv=env)
    out = tell.propagate(gen, np.linspace(1*u.day, 6*u.day, 6),
                         include_init=True, frame=eci, output="pvt")
    out.ephemeris().pprint_all(max_width=-1)

The same environment supports the one-step modes::

    result = tell.propagate(init, [1, 6]*u.day, forceenv=env,
                            mode="ephemeris", frame=eci, output="pvt")
    intermediate = result.trajectory.at(3*u.day).states

Omitting ``frame=`` returns the states in barycentric ICRF, which is the
natural frame for plotting transfers that leave the Earth-Moon system::

    bary = tell.propagate(gen, [6*u.day], include_init=False, output="pvt")
    print(bary.frame)                     # Solar System Barycenter / ICRF

Interplanetary example
----------------------

For a departure or heliocentric cruise, list the planets that matter and use a
longer span and looser step limit.  Here a state at Earth, on a hyperbolic
escape trajectory, is propagated for 200
days under the Sun, Earth, Mars and Jupiter::

    pv_eci = np.array([7000.0, 0.0, 0.0, 0.0, 10.9, 0.0])   # km, km/s
    init = tell.pvtcart(pv_eci, tell.abstime("2026-10-01T00:00:00"),
                        frame=tell.FrameDescriptor("Earth", "EME2000"))
    env = tell.ForceEnvironment(
        point_mass_bodies=("Sun", "Earth", "Moon", "Mars", "Jupiter"))
    options = tell.MultibodyIntegratorOptions(max_step=1*u.day)
    gen = tell.prepare(init, 200*u.day, forceenv=env, integrator_options=options)
    cruise = tell.propagate(gen, np.linspace(10*u.day, 200*u.day, 20), output="pvt")
    cruise.ephemeris().pprint_all(max_width=-1)

Position is in kilometers from the solar system barycenter.

Multibody events
----------------

Events are independent of the selected point-mass bodies: for example, an
Earth eclipse detector can be requested even if Earth is not a force source.
Use the existing Earth-event options, supplying only those needed::

    from astropy.coordinates import EarthLocation

    station = tell.Station(
        EarthLocation.from_geodetic(-104*u.deg, 30*u.deg), "Station")
    events = {
        "altitude": 125*u.km,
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

Samples and bounded ephemeris queries carry eclipse and visibility labels.
One-step transition positions use the selected output frame (SSB/ICRF by
default). With the two-step interface, transitions are in the prepared
generator's SSB/ICRF frame, while ``propagate(..., frame=...)`` selects the
frame of the returned samples. Transition records are sorted by increasing
time and their labels describe the change in increasing-time order, even for
backward propagation. Querying an ephemeris evaluates labels but does not
detect additional events. Visibility uses Earth ground stations; choosing
other eclipse or observer bodies is not yet supported.

Multibody state-transition matrices
-----------------------------------

Request an STM with ``events={"stm": True}`` in either workflow::

    result = tell.propagate(init, [1, 3, 6]*u.day, forceenv=env,
                            events={"stm": True}, mode="ephemeris",
                            frame=eci, output="pvt", include_init=False)
    stm = result.derivatives.stm             # (3, 6, 6)
    later_stm = result.trajectory.at(2*u.day).derivatives.stm
    final_stm = result.final_derivatives.stm

    gen = tell.prepare(init, 6*u.day, forceenv=env, events={"stm": True})
    barycentric_final_stm = gen["final"]["stm"]

One-step STM rows describe the output state and columns the initial state,
both in the selected output frame at their respective epochs, regardless of
the initial state's input frame. The default is SSB/ICRF. The two-step
generator stores its final STM in SSB/ICRF; requesting a different frame
from ``propagate(gen, frame=...)`` changes the returned states, not the
stored matrix. Matrices use SI Cartesian coordinates. At an altitude stop,
the final STM is evaluated at the fixed stop time and does not include
event-time sensitivity.

Point-mass parameter Jacobians are not exposed. In Orekit 13.1.9, selecting
an attraction coefficient for an absolute-PV state fails during propagation;
this limitation is distinct from STM support.

Converting between frames
-------------------------

Any supported state can be moved between Earth-centered and barycentric frames
with :func:`tellurion.transform_pvt` (including the origin's velocity)::

    bary = tell.FrameDescriptor("Solar System Barycenter", "ICRF")
    earth_view = tell.transform_pvt(cruise, tell.FrameDescriptor("Earth", "EME2000"))
    back = tell.transform_pvt(earth_view, bary)

.. _prop-horizons-oem:

Using Horizons or OEM states
----------------------------

States from :func:`tellurion.horizons` and :func:`tellurion.oempvt` arrive
with frame descriptors, and can be used as initial states or as reference
trajectories to compare against. A Horizons query with ``center="@399"`` and
``refplane="earth"`` returns an Earth-centered state with ICRF-aligned axes,
tagged Earth/GCRF. This can be propagated directly; the multibody propagator
transforms it to barycentric ICRF, including the Earth's position and velocity::

    ref = tell.horizons("-1024", "@399",
                        "2026-04-02T02:00:00", "2026-04-05T02:00:00", "1h")
    init = ref[0]
    env = tell.ForceEnvironment(point_mass_bodies=("Sun", "Earth", "Moon"))
    gen = tell.prepare(init, 3*u.day, forceenv=env)
    mine = tell.propagate(gen, np.linspace(1*u.hour, 3*u.day, 72), output="pvt")
    mine = tell.transform_pvt(mine, tell.FrameDescriptor("Earth", "GCRF"))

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
* One-step direct, callback and ephemeris modes are supported. A one-step
  multibody sequence must be monotonic and entirely on one side of the initial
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
