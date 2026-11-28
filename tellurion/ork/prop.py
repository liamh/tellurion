"""
Propagate orbit states in two steps: `prepare()` and `propagate()`.

Overview of Propagators
-----------------------
1. **Kepler Analytic**: Specified with ``kepleranalytic()`` when initial
   state is a ``PositionVelocityT``.
2. **Brouwer-Lyddane (J2 perturbations)**: Specified with ``setgravity()``
   when initial state is a ``PositionVelocityT``.
3. **DSST (semi-analytical)**: Specified with ``setgravity()`` and optional
   ``dragforce()`` / ``srpmodel()`` when initial state is a
   ``PositionVelocityT``. Ideal for long-term propagation.
4. **Numerical Integration**: Specified by ``setgravity()`` with optional
   atmospheric drag using ``dragforce()`` when initial state is a
   ``PositionVelocityT``.
5. **SGP4 Mean Element Propagation**: Automatically used if the initial
   state is a ``MeanElementSetT``.

Examples
--------
.. code-block:: python

    import astropy.units as u
    import numpy as np

    isssent = tell.spacetrack_latest(stclient, [25544, 41335])
    sentprep = tork.SGP4prep(
        isssent["SENTINEL 3A"],
        1 * u.day,
        {
            "altitude": 125.0 * u.km,
            "eclipse": [True, True],
            "visibility": [],
        },
    )
    tork.propagate(sentprep, np.linspace(5.0 * u.minute, 60.0 * u.minute, 12), True)

Notes
-----
**Supported Events**

Events are configured in the ``events`` dictionary using the following keys:

- ``'altitude'``: Terminate propagation when altitude drops below threshold.
- ``'eclipse'``: Track eclipsing events.
- ``'visibility'``: Calculate visibility from earth locations.

Setting ``'stm'`` to ``True`` in ``events`` requests the final state
transition matrix, which will be stored under ``gen['final']['stm']``.

**Custom Orekit Events**

Adding new event detectors requires defining three support functions:
``_mkdetlog()``, ``_gentrans()``, and ``_statechar()``.
"""

import astropy.units as u

from tellurion.ork import ensure_orekit_initialized

ensure_orekit_initialized()

import org.orekit.forces.gravity as okgrav
from org.hipparchus.ode.nonstiff import DormandPrince853Integrator
from org.orekit.orbits import CartesianOrbit, OrbitType
from org.orekit.propagation import PropagationType, SpacecraftState
from org.orekit.propagation.analytical import (
    BrouwerLyddanePropagator,
    KeplerianPropagator,
)
from org.orekit.propagation.analytical.tle import TLE, TLEPropagator
from org.orekit.propagation.numerical import NumericalPropagator
from org.orekit.utils import (
    AbsolutePVCoordinates,
    TimeStampedPVCoordinates,
)

import tellurion.astro.time as atime
from tellurion.core import IntegratorOptions, MeanElementSetT, PositionVelocityT, element
from tellurion.ork.element import (
    _circularorbit,
    _equinoctialorbit,
    _keporb_from_components,
)

from . import convert, force, jacobian
from .event import prop as event

defev = {"altitude": 125.0 * u.km, "eclipse": [], "visibility": [], "stm": False}


def prepare(
    initstate,
    proptime,
    events=defev,
    forceenv=force.deffe,
    reftime="epoch",
    output="et",
    propagator="auto",
    state_type=None,
    integrator_options=None,
):
    """Prepare a propagation.

    Parameters
    ----------
    initstate : object
        Initial state, must be in a form acceptable to the propagator chosen.
    proptime : Time or Quantity
        Time of propagation.
    events : dict or list, optional
        Definitions for discrete state transitions. See :ref:`event` for details.
    forceenv : dict, optional
        Force environment configuration.
    reftime : str, optional
        Reference time used to fill the relevant column of the ephemeris table.
    output : {``"et"``, ``"pvt"``}, default: ``"et"``
        Type of output structure generated:

        * ``"et"`` : Ephemeris table (:class:`~astropy.timeseries.TimeSeries`).
        * ``"pvt"`` : :class:`~tellurion.PositionVelocityT`

    propagator : {'auto', 'keplerian', 'brouwer-lyddane', 'dsst', 'numerical', 'sgp4'}, default: 'auto'
        See :ref:`propagators` for details and :ref:`propcomp` for a summary table.

        =====================  ==================================================
        Propagator             Description
        =====================  ==================================================
        ``'auto'``             Automatically select based on ``initstate`` and ``forceenv``
        ``'keplerian'``        Two-body analytic
        ``'brouwer-lyddane'``  J2 perturbations analytic
        ``'dsst'``             Semi-analytical with multiple perturbations
        ``'numerical'``        Numerical integration
        ``'sgp4'``             SGP4 mean elements (requires ``MeanElementSetT``)
        =====================  ==================================================
    state_type : {None, 'mean', 'osculating'}, optional
        Orbit type of returned states, independent of ``output``. The default
        preserves the existing behavior: mean for DSST, osculating otherwise.
        Mean output is supported for DSST and Brouwer-Lyddane only. Mean
        states are model-specific and their Cartesian coordinates do not
        represent instantaneous spacecraft positions. Event detection uses
        osculating states. Initial-state interpretation is unchanged.
    integrator_options : `~tellurion.IntegratorOptions`, optional
        Numerical and DSST integration controls or Brouwer-Lyddane
        mean-conversion controls. The defaults preserve the existing behavior.
        Unsupported non-default controls are rejected; Keplerian and SGP4
        reject this argument. See :ref:`prop-numerical-controls` for option
        definitions and tuning guidance.
    """
    if propagator == "auto":
        propagator = _select_propagator(initstate, forceenv)

    propagator_funcs = {
        "sgp4": SGP4prep,
        "keplerian": kaprep,
        "brouwer-lyddane": blprep,
        "numerical": niprep,
    }

    # Lazy import for dsst to avoid circular dependency
    if propagator == "dsst":
        from .dsst import dsstprep

        propagator_funcs["dsst"] = dsstprep

    propagator_func = propagator_funcs.get(propagator)

    if not propagator_func:
        raise ValueError(f"Unknown propagator: {propagator}")

    if state_type not in (None, "mean", "osculating"):
        raise ValueError("state_type must be 'mean', 'osculating', or None")
    if state_type == "mean" and propagator not in ("dsst", "brouwer-lyddane"):
        raise ValueError(f"mean state output is not supported for {propagator}")
    if integrator_options is not None:
        if not isinstance(integrator_options, IntegratorOptions):
            raise TypeError("integrator_options must be an IntegratorOptions instance")
        integrator_options._validate_for(propagator)
    if propagator in ("numerical", "dsst", "brouwer-lyddane"):
        integrator_options = integrator_options or IntegratorOptions()
    selected_type = state_type or ("mean" if propagator == "dsst" else "osculating")
    if propagator in ("dsst", "brouwer-lyddane"):
        generator = propagator_func(
            initstate, proptime, events, forceenv, reftime, output, selected_type,
            integrator_options,
        )
    elif propagator == "numerical":
        generator = propagator_func(
            initstate, proptime, events, forceenv, reftime, output, integrator_options
        )
    else:
        generator = propagator_func(initstate, proptime, events, forceenv, reftime, output)
    generator["state_type"] = selected_type
    if integrator_options is not None:
        generator["integrator_options"] = integrator_options
    return generator


def _select_propagator(initstate, forceenv):
    """Auto-select propagator based on state type and force environment"""
    if isinstance(initstate, MeanElementSetT):
        return "sgp4"
    elif forceenv.get("gravity-degree-order"):
        return "numerical"
    else:
        return "keplerian"


def _build_sgp4(meanels):
    """Construct an SGP4 propagator without propagating it."""
    if hasattr(meanels, "model") and meanels.model == "SGP4":
        tle = TLE(*meanels.tle)
        return tle, TLEPropagator.selectExtrapolator(tle)
    raise ValueError("Can only propagate SGP4 mean elements with SGP4")


def SGP4prep(meanels, proptime, events, forceenv, reftime, output):
    """Propagate mean elements using SGP4"""
    tle, propagator = _build_sgp4(meanels)
    generator = _make_generator(
        tle,
        lambda propto: propagator.getPVCoordinates(
            propto, forceenv["celestialframe"]
        ),
    )
    generator["pvt0"] = convert._pvt(generator["propfn"](generator["epoch"]))
    _additional(events, propagator, generator, proptime, forceenv, reftime, output)
    return generator


# -----------------------------------------------------------------------
# Individual propagators
# -----------------------------------------------------------------------


# All propagators except SGP4 can take ElementSetT or
# PositionVelocityT initial state
def _convert_to_orbit(state, forceenv):
    """Convert the ElementSetT or PositionVelocityT state to an Orekit Orbit"""
    if element.iskepels(state):
        conv = _keporb_from_components(state.elements, state.time)
    elif element.isequels(state):
        conv = _equinoctialorbit(state, forceenv=forceenv)
    elif element.iscircels(state):
        conv = _circularorbit(state, forceenv=forceenv)
    elif isinstance(state, PositionVelocityT):
        conv = _cartorb(state, forceenv)
    else:
        raise TypeError(
            "Can only convert Keplerian, Equinoctial, or Circular "
            "ElementSetT, or PositionVelocityT objects"
        )
    return conv

def _cartorb(pvt, forceenv):
    """Convert the PositionVelocityT state to an Orekit CartesianOrbit"""
    return CartesianOrbit(
        convert._tspvc(pvt),
        forceenv["celestialframe"],
        forceenv["earthmu"].si.value,
    )

def _build_keplerian(initstate, forceenv):
    """Construct a Keplerian propagator without propagating it."""
    ork0 = _convert_to_orbit(initstate, forceenv)
    propagator = KeplerianPropagator(ork0, forceenv["earthmu"].si.value)
    return ork0, propagator


def kaprep(initstate, proptime, events, forceenv, reftime, output):
    """Prepare the Keplerian (two-body) analytic propagator"""
    ork0, propagator = _build_keplerian(initstate, forceenv)
    generator = _make_generator(ork0, lambda propto: propagator.propagate(propto))
    generator["pvt0"] = convert._pvt(generator["propfn"](generator["epoch"]))
    _additional(events, propagator, generator, proptime, forceenv, reftime, output)
    return generator


# Prepare Brouwer-Lyddane with defaults
def blprep_def(initstate, proptime, events, forceenv, reftime, output):
    """Prepare the Brouwer-Lyddane analytic propagator (J2 perturbations)"""
    ork0 = _convert_to_orbit(initstate, forceenv)
    # M2 is along-track acceleration primarily caused by atmospheric
    # drag, like the B* term in SGP4. Here we set it to zero.
    m2 = 0.0
    propagator = BrouwerLyddanePropagator(
        ork0, float(forceenv["earthmu"].si.value), forceenv["gravity-unnorm"], m2
    )
    generator = _make_generator(ork0, lambda propto: propagator.propagate(propto))
    generator["pvt0"] = convert._pvt(generator["propfn"](generator["epoch"]))
    _additional(events, propagator, generator, proptime, forceenv, reftime, output)
    return generator


def _build_brouwer_lyddane(initstate, forceenv, options):
    """Construct the Brouwer-Lyddane propagator without propagating it."""
    ork0 = _convert_to_orbit(initstate, forceenv)
    m2 = 0.0
    provider = forceenv["gravity-unnorm"]
    harmonics = provider.onDate(ork0.getDate())
    mean_orbit = BrouwerLyddanePropagator.computeMeanOrbit(
        ork0, provider, harmonics, m2, options.mean_conversion_tolerance,
        options.mean_conversion_max_iterations,
    )
    propagator = BrouwerLyddanePropagator(
        mean_orbit, provider, PropagationType.MEAN, m2,
    )
    return ork0, propagator


def blprep(initstate, proptime, events, forceenv, reftime, output,
           state_type="osculating", integrator_options=None):
    """Prepare the Brouwer-Lyddane analytic propagator (J2 perturbations)."""
    options = integrator_options or IntegratorOptions()
    ork0, propagator = _build_brouwer_lyddane(initstate, forceenv, options)
    provider = forceenv["gravity-unnorm"]
    m2 = 0.0
    generator = _make_generator(ork0, lambda propto: propagator.propagate(propto))
    generator["pvt0"] = convert._pvt(generator["propfn"](generator["epoch"]))
    _additional(events, propagator, generator, proptime, forceenv, reftime, output)
    if state_type == "mean":
        def to_mean(state):
            orbit = state.getOrbit()
            mean = BrouwerLyddanePropagator.computeMeanOrbit(
                orbit, provider, provider.onDate(orbit.getDate()),
                m2, options.mean_conversion_tolerance,
                options.mean_conversion_max_iterations,
            )
            return SpacecraftState(mean, state.getAttitude(), state.getMass())

        physical_propfn = generator["propfn"]
        generator["osculating propfn"] = physical_propfn
        generator["propfn"] = lambda date: to_mean(physical_propfn(date))
        generator["pvt0"] = convert._pvt(generator["propfn"](generator["epoch"]))
        generator["final"]["state"] = to_mean(generator["final"]["state"])
        generator["final"]["pvt"] = convert._pvt(generator["final"]["state"])
    return generator


def _build_numerical(initstate, forceenv, options):
    """Construct a numerical propagator without running it."""
    ork0 = _convert_to_orbit(initstate, forceenv)
    integrator = _build_integrator(ork0, options)
    initialState = SpacecraftState(ork0, forceenv["mass"])
    propagator = NumericalPropagator(integrator)
    propagator.setResetAtEnd(False)
    propagator.setOrbitType(OrbitType.CARTESIAN)
    propagator.setInitialState(initialState)
    propagator.addForceModel(
        okgrav.HolmesFeatherstoneAttractionModel(
            forceenv["earthframe"], forceenv["gravity"]
        )
    )
    if "dragforce" in forceenv:
        propagator.addForceModel(forceenv["dragforce"])
    return ork0, propagator


def _build_integrator(orbit, options):
    """Construct the numerical integrator used by numerical and DSST runs."""
    tolerances = NumericalPropagator.tolerances(
        options.position_tolerance.to_value(u.m), orbit, orbit.getType()
    )
    integrator = DormandPrince853Integrator(
        options.min_step.to_value(u.s), options.max_step.to_value(u.s),
        tolerances[0], tolerances[1],
    )
    integrator.setInitialStepSize(options.initial_step.to_value(u.s))
    return integrator


def niprep(initstate, proptime, events, forceenv, reftime, output,
           integrator_options=None):
    """Prepare a numerical ephemeris for the existing two-step API."""
    ork0, propagator = _build_numerical(
        initstate, forceenv, integrator_options or IntegratorOptions()
    )
    ephgen = propagator.getEphemerisGenerator()

    # Make generator, additional calculations, and initial propagation
    generator = _make_generator(
        ork0, lambda propto: propagator.propagate(generator["epoch"], propto)
    )
    _additional(events, propagator, generator, proptime, forceenv, reftime, output)
    gge = ephgen.getGeneratedEphemeris()
    generator["propfn"] = lambda propto: gge.propagate(
        propto
    )  # interpolate in the previous integration result
    generator["mindate"] = gge.getMinDate()
    generator["maxdate"] = gge.getMaxDate()

    return generator


def _make_generator(getdatefrom, propfn):
    generator = {}
    generator["event detectors"] = {}
    generator["epoch"] = getdatefrom.getDate()
    generator["propfn"] = propfn
    return generator


def _configure_propagation(events, propagator, forceenv):
    """Attach event detectors and matrix harvesting without propagating."""
    detlogs = event._add_pre(events, propagator, forceenv)
    compute_pjac = force.compute_drag_pjac(forceenv)
    harvester = None
    if events.get("stm") or compute_pjac:
        harvester = jacobian._add_stm(propagator)
    return detlogs, harvester, compute_pjac


def _execute_propagation(generator, proptime, events, configuration, reftime, output):
    """Run a configured propagator and collect its existing final metadata."""
    detlogs, harvester, compute_pjac = configuration
    ss = generator["propfn"](generator["epoch"].shiftedBy(atime.timesec(proptime)))
    generator["final"] = {"state": ss, "pvt": convert._pvt(ss)}

    event._add_post(detlogs, events, generator, reftime, output)
    if events.get("stm"):
        generator["final"]["stm"] = jacobian.stm(harvester, generator["final"]["state"])
    if compute_pjac:
        generator["final"]["parameters jacobian"] = jacobian.pjac(
            harvester, generator["final"]["state"]
        )


def _additional(events, propagator, generator, proptime, forceenv, reftime, output):
    """Configure and execute the existing prepare workflow."""
    configuration = _configure_propagation(events, propagator, forceenv)
    _execute_propagation(generator, proptime, events, configuration, reftime, output)


def propagate(generator, reltimes, include_init=True, reftime="epoch", output="et"):
    """From an existing ephemeris generator, propagate to the time(s)
    relative to epoch of the initial state. The relative times must
    be quantities with physical type `'time'` , and if the size
    prop5m1h.shape[0] > 0, an ephemeris table is returned. If reltimes
    is a single time, then a PVT is returned. If `include`_init is
    true, then include the initial PVT in the ephemeris table.

    Output is specified as one of
      ``"et"``: Ephemeris table (an AstroPy time series; default)
      ``"pvt"``: a PVT

    If an eclipse detector has been added, the ``"sunlight"`` value
    will be one of ``"u"`` (umbra, or total eclipse), ``"p"``
    (penumbra, or partial eclipse, or ``"s"`` (full sun).

    """

    # Compute the reference time `reft`, an astropy.time.Time, then
    # create all the absolute times
    if reftime == "epoch" and generator.get("epoch"):
        reft = convert._abstime_from_okad(generator.get("epoch"))
    elif reftime == "epoch" and generator.get("mindate"):
        reft = convert._abstime_from_okad(generator.get("mindate"))
    else:
        reft = atime.abstime(reftime)
    atimes = atime.abstime(reltimes, reft)
    if include_init:
        atimes = atime.time_concat(reft, atimes)

    # Generate a spacecraft state at each absolute time, then
    # optionally create a PositionVelocityT and add event states, and
    # convert to ephemeris table
    if atimes.isscalar:
        ss = _to_spacecraft_state(generator["propfn"](convert._abstime_to_okad(atimes)))
    else:
        ss = [
            _to_spacecraft_state(generator["propfn"](convert._abstime_to_okad(at)))
            for at in atimes
        ]
    pvt = convert._pvt(ss)
    if "osculating propfn" in generator:
        physical = generator["osculating propfn"]
        if atimes.isscalar:
            event_states = _to_spacecraft_state(physical(convert._abstime_to_okad(atimes)))
        else:
            event_states = [
                _to_spacecraft_state(physical(convert._abstime_to_okad(at)))
                for at in atimes
            ]
    else:
        event_states = ss
    pvt.aux = event._evstates(generator, event_states)
    if output == "pvt":
        return pvt.timeorder()
    else:
        return pvt.timeorder().ephemeris()


def timerange(object):
    """The time difference between the earliest (usually the initial
    time) and the latest; not always what is requested as atmospheric
    drag can shorten the timespan
    """
    if object.get("maxdate") and object.get("mindate"):
        return (
            convert._abstime_from_okad(object.get("maxdate"))
            - convert._abstime_from_okad(object.get("mindate"))
        ).to(u.s)
    else:
        raise ValueError("Cannot get timerange for this object")


def _to_spacecraft_state(posvel, forceenv=force.deffe):
    """From the TimeStampedPVCoordinates, CartesianOrbit, or
    PositionVelocityT, create a SpacecraftState.
    """
    if isinstance(posvel, TimeStampedPVCoordinates):
        apvc = AbsolutePVCoordinates(forceenv["celestialframe"], posvel)
        return SpacecraftState(apvc)
    elif isinstance(posvel, PositionVelocityT):
        if posvel.isscalar:
            # Orbit-backed state, so getOrbit() works (needed by relative._relframe)
            return SpacecraftState(_cartorb(posvel, forceenv))
        else:
            return [_to_spacecraft_state(posvel[i], forceenv)
                    for i in range(len(posvel))]
    elif isinstance(posvel, CartesianOrbit):
        return SpacecraftState(posvel)
    else:
        return posvel
