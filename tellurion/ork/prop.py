"""
Propagate orbit states in one step or using `prepare()` and `propagate()`.

Overview of Propagators
-----------------------
1. **Keplerian (two-body, analytic)**: ``propagator='keplerian'``; any force
   environment, of which only Earth's GM is used.
2. **Brouwer-Lyddane (zonal harmonics J2-J5, analytic)**:
   ``propagator='brouwer-lyddane'`` with a gravity field of degree 5 or
   more, e.g. ``setgravity(5, 0)``.
3. **DSST (semi-analytical)**: ``propagator='dsst'`` with ``setgravity()``
   and optional ``dragforce()``. Suited to long-term propagation.
4. **Numerical integration**: ``propagator='numerical'``, selected
   automatically when the environment has a gravity field, with
   ``setgravity()`` and optional ``dragforce()``.
5. **SGP4**: selected automatically when the initial state is a
   ``MeanElementSetT``.

The initial state may be a `~tellurion.PositionVelocityT` or an element set
(Keplerian, equinoctial or circular), except for SGP4.

Examples
--------
.. code-block:: python

    import astropy.units as u
    import numpy as np

    import tellurion as tell

    isssent = tell.spacetrack_latest(stclient, [25544, 41335])
    generator = tell.prepare(isssent["SENTINEL 3A"], 1 * u.day)
    ephemeris = tell.propagate(
        generator, np.linspace(5.0 * u.minute, 60.0 * u.minute, 12)
    )

Notes
-----
**Supported Events**

Events are configured in the ``events`` dictionary using the following keys:

- ``'reentry'``: Stop at a low-altitude limit, 125 km by default for Earth.
- ``'collision'``: Stop a multibody run at a body's surface, the default, or at
  an altitude above it.
- ``'altitude'``: Record crossings of a height, optionally stopping there.
  A length or None is the legacy way to set or disable the reentry limit.
- ``'apsis'``: Record or stop at osculating perigees and apogees.
- ``'node'``: Record or stop at Earth-fixed equator crossings.
- ``'latitude'``, ``'longitude'``: Record or stop at crossings of a value, or
  at the limits of a range.
- ``'beta angle'``: Record or stop at an angle between the Sun and the orbit's
  plane.
- ``'eclipse'``: Find when the satellite is in the Earth's shadow.
- ``'moon eclipse'``: Find when the Moon covers the Sun.
- ``'visibility'``: Calculate visibility from a sequence of `~tellurion.Station`.
- ``'max elevation'``: Record elevation maxima above station limits.
- ``'visible by eye'``: Find when stations can see the satellite by eye.
- ``'condition'``: Record or stop at transitions of your own conditions.
- ``'closest approach'``: Record the closest approaches to another satellite.
- ``'line of sight'``: Find when the Earth blocks the view of another satellite.
- ``'distance'``: Record or stop at a distance from another satellite.

Setting ``'stm'`` to ``True`` in ``events`` requests the final state
transition matrix, which will be stored under ``gen['final']['stm']``.

**Custom Orekit Events**

Define an event type in its own module using ``event.util._EventType``, then
add it to ``event.prop._EVENT_TYPES``. Its callbacks validate options, add and
register detectors, collect transitions, and label samples. Stopping types
also report their logged stop and termination reason.
"""

from __future__ import annotations

import functools
import numbers
import warnings
from collections.abc import Callable, Iterable
from datetime import datetime
from typing import Any, ParamSpec, TypeVar, overload

import astropy.units as u
import numpy as np
from astropy.time import Time
from astropy.timeseries import TimeSeries
from jpype import JImplements, JOverride

import tellurion.astro.time as atime
from tellurion.core import (
    ElementSetT,
    ForceEnvironment,
    FrameDescriptor,
    IntegratorOptions,
    Maneuver,
    MeanElementSetT,
    MultibodyIntegratorOptions,
    PositionVelocityT,
    PropagationDerivatives,
    PropagationEphemeris,
    PropagationResult,
    PropagationSample,
    element,
)
from tellurion.core.propagation import _as_series
from tellurion.ork import ensure_orekit_initialized
from tellurion.ork.element import (
    _circularorbit,
    _equinoctialorbit,
    _keporb_from_components,
)

from . import convert, force, jacobian, maneuver, multibody
from .event import prop as event
from .frame import _validate_pvt_frame, describe_orekit_frame, resolve_orekit_frame

_TimeInput = Time | u.Quantity | str | float | datetime | np.datetime64 | Iterable[Any]
_InitialState = PositionVelocityT | ElementSetT | MeanElementSetT
_Environment = ForceEnvironment | dict[str, Any]

ensure_orekit_initialized()

import org.orekit.forces.gravity as okgrav
from org.hipparchus.ode.nonstiff import DormandPrince853Integrator
from org.orekit.attitudes import FrameAlignedProvider
from org.orekit.bodies import CelestialBodyFactory
from org.orekit.errors import OrekitException, OrekitMessages
from org.orekit.orbits import CartesianOrbit, OrbitType
from org.orekit.propagation import PropagationType, Propagator, SpacecraftState
from org.orekit.propagation.analytical import (
    AbstractAnalyticalPropagator,
    BrouwerLyddanePropagator,
    KeplerianPropagator,
)
from org.orekit.propagation.analytical.tle import TLE, TLEPropagator
from org.orekit.propagation.conversion.osc2mean import FixedPointConverter
from org.orekit.propagation.numerical import NumericalPropagator
from org.orekit.propagation.semianalytical.dsst import DSSTPropagator
from org.orekit.utils import (
    AbsolutePVCoordinates,
    TimeStampedPVCoordinates,
)

defev = {"altitude": 125.0 * u.km, "eclipse": [], "visibility": [], "stm": False}
_P = ParamSpec("_P")
_R = TypeVar("_R")


def _dsst_unconverged(exc):
    """The iteration count, or 0 if not given, if ``exc`` or an exception it
    wraps is Orekit's failure to convert to DSST mean elements; otherwise
    None.
    """
    while exc is not None:
        if isinstance(exc, OrekitException) and exc.getSpecifier().equals(
            OrekitMessages.UNABLE_TO_COMPUTE_DSST_MEAN_PARAMETERS
        ):
            parts = exc.getParts()
            return int(parts[0]) if len(parts) else 0
        exc = exc.getCause() if hasattr(exc, "getCause") else None
    return None


def _explain_dsst_conversion(func: Callable[_P, _R]) -> Callable[_P, _R]:
    """Raise Orekit's DSST mean-conversion failure from ``func`` as a
    `ValueError` that says what to try, as for Brouwer-Lyddane.
    """

    @functools.wraps(func)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        try:
            return func(*args, **kwargs)
        except OrekitException as exc:
            iterations = _dsst_unconverged(exc)
            if iterations is None:
                raise
            after = f" after {iterations} iterations" if iterations else ""
            raise ValueError(
                "DSST's osculating-to-mean conversion did not converge"
                f"{after}. It depends on the orbit, the force model and the "
                "integration settings. Try a different "
                "IntegratorOptions.position_tolerance or max_step, or "
                "mode='ephemeris'; otherwise use the numerical propagator. If "
                "the same call succeeds in a new Python process, an earlier "
                "Orekit computation in this one affected it"
            ) from exc

    return wrapper


@_explain_dsst_conversion
def prepare(
    initstate: _InitialState,
    proptime: _TimeInput,
    events: dict[str, Any] | None = None,
    forceenv: _Environment = force.deffe,
    reftime: str | Time = "epoch",
    output: str = "et",
    propagator: str = "auto",
    state_type: str | None = None,
    integrator_options: IntegratorOptions | MultibodyIntegratorOptions | None = None,
) -> dict[str, Any]:
    """Prepare a trajectory, to sample later with `propagate`.

    This is the first step of two-step propagation. Most uses don't need it:
    `propagate` takes an initial state directly, and its ``mode="ephemeris"``
    keeps the trajectory for later queries.

    Parameters
    ----------
    initstate : `~tellurion.PositionVelocityT` or element set
        The initial state, as for `propagate`.
    proptime : `~astropy.units.Quantity`, `~astropy.time.Time`, str or float
        End of the propagation, read by `~tellurion.abstime` relative to the
        initial epoch: a duration (negative to propagate backward), such as
        ``6*u.hour``, ``"1d 2hr"`` or a number of seconds, or an absolute
        time, such as a `~astropy.time.Time` or ISO string. Numerical and
        DSST propagation need a nonzero span.
    events : dict, optional
        Definitions for discrete state transitions. See :ref:`event` for
        details. ``"reentry"`` is a low-altitude stop, 125 km by default for
        Earth, including multibody propagation with the Earth as a body.
        ``"collision"`` stops a multibody run at the other bodies, as in
        `propagate`. ``"altitude"`` accepts a dictionary with
        a required length ``"at"``, optional ``"direction"`` (``"up"``,
        ``"down"`` or ``"both"``), and ``"stop"`` (default False).
        ``"apsis"`` selects ``"which"`` (``"perigee"``, ``"apogee"`` or
        ``"both"``), and ``"node"`` selects ``"direction"`` (``"up"``,
        ``"down"`` or ``"both"``); each accepts ``"stop"`` (default False)
        or True for both kinds without stopping. Both are off by default.
        Apsides are osculating and unsupported for multibody propagation;
        perturbations can make a nearly circular orbit have more or fewer than
        two apsides per orbit. ``"latitude"`` and ``"longitude"`` take a
        dictionary with ``"at"`` or ``"between"``, as in `propagate`, and are
        off by default. ``"beta angle"`` takes a dictionary with ``"at"``,
        ``"direction"`` and ``"stop"``, and is unsupported for multibody
        propagation. ``"eclipse"`` and ``"moon eclipse"`` take ``[umbra,
        penumbra]`` or True for both. ``"max elevation"`` takes a list of stations
        and records maxima above each minimum elevation without stopping or
        labeling samples. A long pass can have several maxima; they are not
        necessarily culminations (local meridian crossings).
        ``"visible by eye"`` takes a list of stations, or a dictionary with
        ``"stations"`` and ``"dark below"`` (a length, default 35 km), and
        finds when the satellite is sunlit and above the minimum elevation
        while the station and the line of sight up to that height are in the
        Earth's shadow. ``"condition"`` takes a dictionary from names to
        functions of the state, as in `propagate`. ``"closest approach"``,
        ``"line of sight"`` and ``"distance"`` take dictionaries from names
        to other satellites, also as in `propagate`. Other defaults are no
        beta-angle, eclipse, visibility, maximum-elevation, visible-by-eye,
        condition or two-satellite events, and no STM.
    forceenv : `~tellurion.ForceEnvironment` or dict, optional
        Force environment configuration. Legacy dictionaries are also accepted.
    reftime : str, optional
        Reference time used to fill the relevant column of the ephemeris table.
    output : {``"et"``, ``"pvt"``}, default: ``"et"``
        Type of output structure generated:

        * ``"et"`` : Ephemeris table (:class:`~astropy.timeseries.TimeSeries`).
        * ``"pvt"`` : :class:`~tellurion.PositionVelocityT`

    propagator : str, default: 'auto'
        One of the propagators below. See :ref:`propagators` for details and
        :ref:`propcomp` for a summary table.

        =====================  ==================================================
        Propagator             Description
        =====================  ==================================================
        ``'auto'``             Chosen from ``initstate`` and ``forceenv``
        ``'keplerian'``        Two-body analytic
        ``'brouwer-lyddane'``  Analytic, with J2 to J5
        ``'dsst'``             Semi-analytical with multiple perturbations
        ``'numerical'``        Numerical integration
        ``'sgp4'``             SGP4 mean elements (requires ``MeanElementSetT``)
        ``'multibody'``        Point masses about a barycenter or other origin
        =====================  ==================================================
    state_type : {None, 'mean', 'osculating'}, optional
        Orbit type of returned states, independent of ``output``. The default
        preserves the existing behavior: mean for DSST, osculating otherwise.
        Mean output is supported for DSST and Brouwer-Lyddane only. Mean
        states are model-specific and their Cartesian coordinates do not
        represent instantaneous spacecraft positions. Event detection uses
        osculating states. Initial-state interpretation is unchanged.
    integrator_options : `IntegratorOptions` or `MultibodyIntegratorOptions`, optional
        Numerical and DSST integration controls or Brouwer-Lyddane
        mean-conversion controls. The defaults preserve the existing behavior.
        Unsupported non-default controls are rejected; Keplerian and SGP4
        reject this argument. Multibody uses `~tellurion.MultibodyIntegratorOptions`.
        See :ref:`prop-numerical-controls` for option definitions and tuning guidance.

    Returns
    -------
    dict
        The generator: the trajectory, to pass to `propagate` with the times
        wanted, and its records. ``"altitude"``, ``"reentry"``, ``"apsis"``,
        ``"node"``, ``"latitude"``, ``"longitude"``, ``"beta angle"``,
        ``"sun transition"``, ``"moon eclipse"`` and ``"visibility"`` have
        event transitions when applicable;
        ``"max elevation"`` has maxima by station name, or None per station
        if none were found, as do ``"visible by eye"``, and
        ``"condition"``, ``"closest approach"``, ``"line of sight"`` and
        ``"distance"`` by the names you gave. ``"final"``
        has the final state transition matrix and Jacobian, if requested.
        Queries past a stop raise ValueError.

    Raises
    ------
    ValueError
        If the forces don't suit the propagator, or it doesn't support an
        option.

    See Also
    --------
    propagate : Sample the generator, or propagate in one step.

    Examples
    --------
    >>> import astropy.units as u
    >>> import tellurion as tell
    >>> orbit = tell.sample_orbit("leo1")
    >>> generator = tell.prepare(
    ...     orbit, 6 * u.hour, propagator="numerical", forceenv=tell.setgravity(8, 8)
    ... )
    >>> states = tell.propagate(generator, [1, 2, 3] * u.hour, output="pvt")
    >>> print(len(states))
    4
    """
    if getattr(forceenv, "point_mass_bodies", None) is not None:
        if propagator not in ("auto", "multibody"):
            raise ValueError("point-mass bodies require the multibody propagator")
        propagator = "multibody"
    if propagator == "multibody":
        return multibody._prepare(
            initstate,
            proptime,
            forceenv,
            events,
            state_type,
            integrator_options,
            output,
            reftime,
        )
    events = event._event_options(events, defev["altitude"])
    event._samples_passes(events, "prepare")
    forceenv = force._resolve_environment(forceenv)
    _check_proptime(proptime)
    if propagator == "auto":
        propagator = _select_propagator(initstate, forceenv)
    _check_request(propagator, state_type, integrator_options, events, forceenv)
    events = _with_other_satellites(
        events,
        initstate.time,
        _proptime_end(proptime, initstate.time),
        propagator,
        forceenv,
        integrator_options or IntegratorOptions(),
    )

    propagator_funcs = {
        "sgp4": SGP4prep,
        "keplerian": kaprep,
        "brouwer-lyddane": blprep,
        "numerical": niprep,
    }

    # Lazy import for dsst to avoid circular dependency
    if propagator == "dsst":
        # Imported here: ork.dsst imports prop
        from .dsst import dsstprep  # noqa: PLC0415

        propagator_funcs["dsst"] = dsstprep

    propagator_func = propagator_funcs[propagator]
    if propagator in ("numerical", "dsst", "brouwer-lyddane"):
        integrator_options = integrator_options or IntegratorOptions()
    selected_type = state_type or ("mean" if propagator == "dsst" else "osculating")
    if propagator in ("dsst", "brouwer-lyddane"):
        generator = propagator_func(
            initstate,
            proptime,
            events,
            forceenv,
            reftime,
            output,
            selected_type,
            integrator_options,
        )
    elif propagator == "numerical":
        generator = propagator_func(
            initstate, proptime, events, forceenv, reftime, output, integrator_options
        )
    else:
        generator = propagator_func(
            initstate, proptime, events, forceenv, reftime, output
        )
    generator["state_type"] = selected_type
    generator["propfn"] = _stop_bounded(
        generator["propfn"],
        generator,
        _proptime_seconds(proptime, generator["epoch"]),
        generator.get("termination_reason"),
    )
    if integrator_options is not None:
        generator["integrator_options"] = integrator_options
    return generator


_EARTH_PROPAGATORS = ("keplerian", "numerical", "brouwer-lyddane", "dsst", "sgp4")


def _check_request(propagator, state_type, integrator_options, events, forceenv):
    """Validate a propagation request, for `prepare` and one-step `propagate`.

    ``propagator`` is the resolved name (not ``'auto'``) and ``forceenv``
    a resolved environment.
    """
    if propagator not in _EARTH_PROPAGATORS:
        raise ValueError(
            f"Unknown propagator: {propagator}; use 'auto', 'keplerian', "
            "'numerical', 'dsst', 'brouwer-lyddane', or 'sgp4'"
        )
    if state_type not in (None, "mean", "osculating"):
        raise ValueError(
            f"state_type must be 'mean', 'osculating', or None, not {state_type!r}"
        )
    if state_type == "mean" and propagator not in ("dsst", "brouwer-lyddane"):
        raise ValueError(
            f"mean state output is not supported for {propagator}; "
            "use state_type='osculating' or a DSST or Brouwer-Lyddane propagator"
        )
    if integrator_options is not None:
        if not isinstance(integrator_options, IntegratorOptions):
            raise TypeError(
                "integrator_options must be an IntegratorOptions instance; "
                "use tell.IntegratorOptions()"
            )
        integrator_options._validate_for(propagator)
    _check_environment(propagator, forceenv)
    _check_derivatives(propagator, events, forceenv)


def _check_environment(propagator, forceenv):
    """Reject force environments a propagator cannot use."""
    environment = force._view_environment(forceenv)
    degree_order = environment.gravity_degree_order
    if environment.third_bodies and propagator not in ("numerical", "dsst"):
        raise ValueError(
            f"third_bodies are not supported for the {propagator} propagator; "
            "use propagator='numerical' or 'dsst', or a force environment "
            "without them"
        )
    if propagator in ("numerical", "dsst") and degree_order is None:
        raise ValueError(
            f"the {propagator} propagator needs a gravity field: use "
            "tell.setgravity(2, 0), or propagator='keplerian' for "
            "two-body motion"
        )
    if propagator == "brouwer-lyddane" and (
        degree_order is None or degree_order[0] < 5
    ):
        degree = "none" if degree_order is None else f"degree {degree_order[0]}"
        raise ValueError(
            "the Brouwer-Lyddane propagator uses zonal harmonics J2 to J5 and "
            f"needs a gravity field of degree 5 or more, e.g. tell.setgravity(5, 0); "
            f"this environment has {degree}"
        )


def _propagation_times(values, reference):
    try:
        return atime.abstime(values, reference)
    except TypeError as exc:
        candidates = values if isinstance(values, (list, tuple)) else (values,)
        if str(exc).startswith("Unsupported operand type(s) for ufunc add:") and any(
            isinstance(value, u.Quantity) and not value.unit.is_equivalent(u.s)
            for value in candidates
        ):
            raise TypeError(
                "times must have time units, not length or other units; "
                "for example, use [1, 2] * u.min"
            ) from exc
        raise


def _proptime_end(proptime, reference):
    """The absolute end time ``proptime`` gives, relative to ``reference``.

    ``proptime`` is read by `~tellurion.abstime`, like ``propagate``'s
    times: a duration (a time Quantity, a number of seconds or a duration
    string), or an absolute time (`~astropy.time.Time`, ISO string or
    datetime).
    """
    if proptime is None:
        raise TypeError("proptime is required; give a duration such as 10 * u.min")
    if isinstance(proptime, u.Quantity) and not proptime.unit.is_equivalent(u.s):
        raise ValueError(
            f"proptime must have time units, not {proptime.unit}; "
            "use a duration such as 10 * u.min"
        )
    if isinstance(proptime, (u.Quantity, numbers.Real)) and not isinstance(
        proptime, bool
    ):
        value = np.asarray(getattr(proptime, "value", proptime))
        if not np.all(np.isfinite(value)):
            raise ValueError(
                "proptime must be finite; use a duration such as 10 * u.min"
            )
    end = atime.abstime(proptime, reference)
    if not end.isscalar:
        raise ValueError(
            "proptime must be a single time or duration; "
            "use a scalar such as 10 * u.min"
        )
    return end


def _check_proptime(proptime):
    """Check ``proptime`` before the initial epoch is known."""
    _proptime_end(proptime, Time("J2000", scale="tt"))


def _proptime_seconds(proptime, epoch):
    """``proptime`` as seconds from ``epoch``, an Orekit `AbsoluteDate`."""
    reference = convert._abstime_from_okad(epoch)
    return float((_proptime_end(proptime, reference) - reference).to_value(u.s))


def _check_derivatives(propagator, events, forceenv):
    """Reject derivatives a propagator cannot provide.

    With Tellurion's DSST setup Orekit returns a near-identity STM and no
    drag Jacobian, and SGP4's harvester fails on Tellurion's states (#58).
    The Keplerian and Brouwer-Lyddane models have no drag.
    """
    if propagator in ("dsst", "sgp4") and (
        events.get("stm") or force.compute_drag_pjac(forceenv)
    ):
        raise ValueError(
            f"derivatives are not supported for the {propagator} propagator; "
            "STM is supported for keplerian, numerical, brouwer-lyddane, "
            "and multibody propagation; drag parameter derivatives need numerical"
        )
    if propagator in ("keplerian", "brouwer-lyddane") and force.compute_drag_pjac(
        forceenv
    ):
        raise ValueError(
            f"drag parameter derivatives are not supported for {propagator}; "
            "disable them or use propagator='numerical'"
        )


def _select_propagator(initstate, forceenv):
    """Auto-select propagator based on state type and force environment"""
    forceenv = force._view_environment(forceenv)
    if isinstance(initstate, MeanElementSetT):
        return "sgp4"
    elif forceenv.gravity_degree_order:
        return "numerical"
    else:
        return "keplerian"


def _build_sgp4(meanels):
    """Construct an SGP4 propagator without propagating it."""
    if hasattr(meanels, "model") and meanels.model == "SGP4":
        tle = TLE(*meanels.tle)
        return tle, TLEPropagator.selectExtrapolator(tle)
    raise ValueError(
        "Can only propagate SGP4 mean elements with SGP4; "
        "supply SGP4 mean elements or choose a different propagator"
    )


def SGP4prep(meanels, proptime, events, forceenv, reftime, output):
    """Propagate mean elements using SGP4"""
    forceenv = force._view_environment(forceenv)
    tle, propagator = _build_sgp4(meanels)
    generator = _make_generator(
        tle,
        lambda propto: propagator.getPVCoordinates(propto, forceenv.celestial_frame),
    )
    generator["pvt0"] = convert._pvt(generator["propfn"](generator["epoch"]))

    def query(source):
        return lambda propto: source.getPVCoordinates(propto, forceenv.celestial_frame)

    _additional(
        events, propagator, generator, proptime, forceenv, reftime, output, query
    )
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
            "ElementSetT, or PositionVelocityT objects; "
            "construct one with tell.kepler or tell.pvtcart"
        )
    return conv


def _cartorb(pvt, forceenv):
    """Convert the PositionVelocityT state to an Orekit CartesianOrbit"""
    forceenv = force._view_environment(forceenv)
    _validate_pvt_frame(pvt, forceenv.celestial_frame)
    return CartesianOrbit(
        convert._tspvc(pvt),
        forceenv.celestial_frame,
        forceenv.earth_mu.si.value,
    )


def _mass(forceenv):
    """The spacecraft's mass, kg; a legacy dictionary may have none."""
    return Propagator.DEFAULT_MASS if forceenv.mass is None else forceenv.mass


def _build_keplerian(initstate, forceenv):
    """Construct a Keplerian propagator without propagating it."""
    forceenv = force._view_environment(forceenv)
    ork0 = _convert_to_orbit(initstate, forceenv)
    propagator = KeplerianPropagator(
        ork0,
        FrameAlignedProvider.of(ork0.getFrame()),
        forceenv.earth_mu.si.value,
        _mass(forceenv),
    )
    return ork0, propagator


def kaprep(initstate, proptime, events, forceenv, reftime, output):
    """Prepare the Keplerian (two-body) analytic propagator"""
    ork0, propagator = _build_keplerian(initstate, forceenv)
    generator = _make_generator(ork0, propagator.propagate)
    generator["pvt0"] = convert._pvt(generator["propfn"](generator["epoch"]))
    _additional(events, propagator, generator, proptime, forceenv, reftime, output)
    return generator


def _build_brouwer_lyddane(initstate, forceenv, options):
    """Construct the Brouwer-Lyddane propagator without propagating it.

    The propagator is given the osculating orbit and converts it to mean
    elements itself. Building it from a precomputed mean orbit with
    ``PropagationType.MEAN`` gives the same trajectory, but Orekit's state
    transition matrix is then wrong: its gradient converter applies the
    osculating-to-mean conversion a second time (Orekit 13.1.8, #58).
    """
    forceenv = force._view_environment(forceenv)
    ork0 = _convert_to_orbit(initstate, forceenv)
    m2 = 0.0
    provider = forceenv.gravity_unnormalized
    harmonics = provider.onDate(ork0.getDate())
    zonal = [harmonics.getUnnormalizedCnm(degree, 0) for degree in range(2, 6)]

    def build(converter):
        return BrouwerLyddanePropagator(
            ork0,
            FrameAlignedProvider.of(ork0.getFrame()),
            _mass(forceenv),
            provider.getAe(),
            provider.getMu(),
            *zonal,
            PropagationType.OSCULATING,
            m2,
            converter,
        )

    def offset(propagator):
        at_epoch = propagator.propagate(ork0.getDate()).getPosition()
        return at_epoch.subtract(ork0.getPosition()).getNorm()

    propagator = _with_mean_conversion(options, build, offset)
    return ork0, propagator


# Orekit's fixed-point osculating-to-mean conversion can cycle instead of
# converging for near-circular orbits (osculating e of about 0.001-0.002 in
# LEO), where J2's short-period change in eccentricity is as large as the
# eccentricity itself: one eigenvalue of the undamped iteration exceeds 1 in
# magnitude. Damping by 0.5 converges in many of these cases, to a mean orbit
# that converts back to the osculating one.
_FALLBACK_DAMPING = 0.5

# The default mean-conversion tolerance, and the looser one tried when it
# fails. Across 282 orbits (#72), 1e-10 reproduced the initial state to a
# median 0.5 mm (8.7 mm at most), and 1e-5 to a median 36 m (637 m at
# most), at the same run time; but about 3% of them converge only at 1e-5,
# where the iteration stops before it starts to cycle.
_DEFAULT_MEAN_TOLERANCE = 1e-10
_FALLBACK_MEAN_TOLERANCE = 1e-5


def _with_mean_conversion(options, build, offset=None):
    """Call ``build(converter)`` with the Brouwer-Lyddane mean converter(s)
    the options select.

    When the damping was not chosen, an undamped conversion that fails is
    retried with damping; when the tolerance was not chosen, one that fails
    at the default is retried at the fallback tolerance, with a warning.
    ``offset(result)``, if given, measures how far the result is from the
    initial state, in meters, for that warning.
    """
    dampings = (
        (1.0, _FALLBACK_DAMPING)
        if options.mean_conversion_damping is None
        else (options.mean_conversion_damping,)
    )
    tolerances = (
        (_DEFAULT_MEAN_TOLERANCE, _FALLBACK_MEAN_TOLERANCE)
        if options.mean_conversion_tolerance is None
        else (options.mean_conversion_tolerance,)
    )
    for tolerance in tolerances:
        for damping in dampings:
            converter = FixedPointConverter(
                tolerance, options.mean_conversion_max_iterations, damping
            )
            try:
                result = build(converter)
            except OrekitException as exc:
                if not exc.getSpecifier().equals(
                    OrekitMessages.UNABLE_TO_COMPUTE_MEAN_PARAMETERS
                ):
                    raise
                failure = exc
                continue
            if tolerance != tolerances[0]:
                _warn_loose_mean_conversion(result, offset)
            return result
    tried = " and ".join(f"{value:g}" for value in dampings)
    at = " and ".join(f"{value:g}" for value in tolerances)
    raise ValueError(
        "the Brouwer-Lyddane osculating-to-mean conversion did not converge "
        f"with damping {tried} at tolerance {at} in "
        f"{options.mean_conversion_max_iterations} iterations. This happens "
        "for some near-circular orbits. Try raising "
        "IntegratorOptions.mean_conversion_max_iterations (e.g. to 2000), then "
        "a smaller mean_conversion_damping such as 0.25; otherwise use the "
        "numerical or DSST propagator"
    ) from failure


def _explain_burn_conversion(func):
    """Raise Orekit's failure to convert to Brouwer-Lyddane mean elements
    after a burn as a `ValueError` that says what to try.

    Orekit does this conversion undamped, whatever `IntegratorOptions` says,
    so it fails for some orbits, most often nearly circular low ones
    (Orekit 13.1.9).
    """

    @functools.wraps(func)
    def wrapper(*args):
        try:
            return func(*args)
        except OrekitException as exc:
            if not exc.getSpecifier().equals(
                OrekitMessages.UNABLE_TO_COMPUTE_MEAN_PARAMETERS
            ):
                raise
            raise ValueError(
                "the conversion to Brouwer-Lyddane mean elements after a maneuver "
                "did not converge; it fails most often for nearly circular low orbits; "
                "use propagator='numerical'"
            ) from exc

    return wrapper


def _warn_loose_mean_conversion(result, offset):
    """Warn that the mean conversion converged only at the fallback
    tolerance.
    """
    from tellurion.ork.geog import _outside_stacklevel  # noqa: PLC0415

    measured = ""
    if offset is not None:
        measured = (
            f", and the result is {offset(result):.3g} m from the initial "
            "state at its epoch"
        )
    warnings.warn(
        "the Brouwer-Lyddane osculating-to-mean conversion did not converge at "
        f"the default tolerance, {_DEFAULT_MEAN_TOLERANCE:g}; it converged at "
        f"{_FALLBACK_MEAN_TOLERANCE:g}{measured}. This happens for some "
        "near-circular orbits. For a closer result, try raising "
        "IntegratorOptions.mean_conversion_max_iterations (e.g. to 2000) or a "
        "smaller mean_conversion_damping such as 0.25, or use the numerical or "
        "DSST propagator. Setting mean_conversion_tolerance uses that value "
        "alone, without this warning.",
        stacklevel=_outside_stacklevel(),
    )


def _check_bl_stm_conversion(propagator, forceenv):
    """Fail early if Orekit cannot compute this Brouwer-Lyddane STM.

    Orekit's STM computation converts the osculating initial orbit to mean
    elements again, with its own undamped converter and default limits that
    Tellurion cannot change. Run the same conversion first, so the failure is
    a clear error before propagation rather than an Orekit one during it.
    """
    orbit = propagator.getInitialState().getOrbit()
    converter = FixedPointConverter(
        BrouwerLyddanePropagator.EPSILON_DEFAULT,
        BrouwerLyddanePropagator.MAX_ITERATIONS_DEFAULT,
        1.0,
    )
    try:
        BrouwerLyddanePropagator.computeMeanOrbit(
            orbit,
            force._view_environment(forceenv).gravity_unnormalized,
            0.0,
            converter,
        )
    except OrekitException as exc:
        unconverged = OrekitMessages.UNABLE_TO_COMPUTE_MEAN_PARAMETERS
        if not exc.getSpecifier().equals(unconverged):
            raise
        raise ValueError(
            "the Brouwer-Lyddane STM is not available for this orbit: Orekit's "
            "STM computation converts it to mean elements without damping, and "
            "that conversion does not converge (typical of near-circular orbits "
            "with eccentricity about 0.001-0.002)"
        ) from None


def _bl_mean_state(state, provider, options):
    orbit = state.getOrbit()
    mean = _with_mean_conversion(
        options,
        lambda converter: BrouwerLyddanePropagator.computeMeanOrbit(
            orbit, provider, 0.0, converter
        ),
    )
    return SpacecraftState(mean, state.getAttitude(), state.getMass())


def blprep(
    initstate,
    proptime,
    events,
    forceenv,
    reftime,
    output,
    state_type="osculating",
    integrator_options=None,
):
    """Prepare the Brouwer-Lyddane analytic propagator (J2 perturbations)."""
    forceenv = force._view_environment(forceenv)
    options = integrator_options or IntegratorOptions()
    ork0, propagator = _build_brouwer_lyddane(initstate, forceenv, options)
    provider = forceenv.gravity_unnormalized
    generator = _make_generator(ork0, propagator.propagate)
    generator["pvt0"] = convert._pvt(generator["propfn"](generator["epoch"]))
    _additional(events, propagator, generator, proptime, forceenv, reftime, output)
    if state_type == "mean":

        def to_mean(state):
            return _bl_mean_state(state, provider, options)

        physical_propfn = generator["propfn"]
        generator["osculating propfn"] = physical_propfn
        generator["propfn"] = lambda date: to_mean(physical_propfn(date))
        generator["pvt0"] = convert._pvt(generator["propfn"](generator["epoch"]))
        generator["final"]["state"] = to_mean(generator["final"]["state"])
        generator["final"]["pvt"] = convert._pvt(generator["final"]["state"])
    return generator


def _build_numerical(initstate, forceenv, options):
    """Construct a numerical propagator without running it."""
    forceenv = force._view_environment(forceenv)
    ork0 = _convert_to_orbit(initstate, forceenv)
    integrator = _build_integrator(ork0, options)
    initialState = SpacecraftState(ork0, forceenv.mass)
    propagator = NumericalPropagator(integrator)
    propagator.setResetAtEnd(False)
    propagator.setOrbitType(OrbitType.CARTESIAN)
    propagator.setInitialState(initialState)
    propagator.addForceModel(
        okgrav.HolmesFeatherstoneAttractionModel(forceenv.earth_frame, forceenv.gravity)
    )
    if forceenv.drag_force is not None:
        propagator.addForceModel(forceenv.drag_force)
    for name in forceenv.third_bodies or ():
        propagator.addForceModel(
            okgrav.ThirdBodyAttraction(CelestialBodyFactory.getBody(name))
        )
    return ork0, propagator


def _build_integrator(orbit, options, propagator="numerical"):
    """Construct the numerical integrator used by numerical and DSST runs.

    Tolerances are for the elements the propagator integrates, not the
    type of the initial orbit: Cartesian for numerical propagation (see
    `_build_numerical`), equinoctial mean elements for DSST. Keplerian
    tolerances are singular for circular orbits.
    """
    position_tolerance = options.position_tolerance.to_value(u.m)
    if propagator == "dsst":
        tolerances = DSSTPropagator.tolerances(position_tolerance, orbit)
    else:
        tolerances = NumericalPropagator.tolerances(
            position_tolerance, orbit, OrbitType.CARTESIAN
        )
    min_step, max_step, initial_step = options._steps_for(propagator)
    integrator = DormandPrince853Integrator(
        min_step, max_step, tolerances[0], tolerances[1]
    )
    integrator.setInitialStepSize(initial_step)
    return integrator


def niprep(
    initstate, proptime, events, forceenv, reftime, output, integrator_options=None
):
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
    # Interpolate in the previous integration result
    generator["propfn"] = gge.propagate
    generator["mindate"] = gge.getMinDate()
    generator["maxdate"] = gge.getMaxDate()

    return generator


def _with_other_satellites(events, start, end, propagator, forceenv, options):
    """Replace the other satellites in ``events`` with Orekit trajectories
    from ``start`` to ``end``.
    """
    return event.pair._resolve(
        events,
        start,
        end,
        lambda orbit, label: _propagate_other(
            orbit, label, events, start, end, propagator, forceenv, options
        ),
    )


def _propagate_other(orbit, label, events, start, end, propagator, forceenv, options):
    """The trajectory of another satellite given as an orbit, propagated like
    the first one, or with SGP4 if it is an SGP4 element set.

    Its epoch can be at any time: the orbit is taken to ``start`` first.
    """
    if isinstance(orbit, MeanElementSetT):
        _, engine = _build_sgp4(orbit)
    elif propagator == "sgp4":
        raise ValueError(
            f"{label}: SGP4 can't propagate this orbit. Propagate it with another "
            "propagator and mode='ephemeris', and give that result instead"
        )
    elif propagator == "keplerian":
        _, engine = _build_keplerian(orbit, forceenv)
    elif propagator == "brouwer-lyddane":
        _, engine = _build_brouwer_lyddane(orbit, forceenv, options)
    elif propagator == "numerical":
        _, engine = _build_numerical(orbit, forceenv, options)
    else:
        # Imported here: ork.dsst imports prop
        from .dsst import _build_dsst  # noqa: PLC0415

        _, engine = _build_dsst(orbit, forceenv, options, PropagationType.OSCULATING)
    first, last = convert._abstime_to_okad(start), convert._abstime_to_okad(end)
    span = last.durationFrom(first)
    if span == 0:
        # A numerical run of no length has no trajectory
        span = 1.0
        last = first.shiftedBy(span)
    ephgen = engine.getEphemerisGenerator()
    event._add_reentry(
        events, engine, force._view_environment(forceenv), False, span < 0
    )
    reached = engine.propagate(first, last).getDate()
    if abs(reached.durationFrom(last)) > 1e-6:
        raise ValueError(
            f"{label}: the other satellite reaches the reentry limit of "
            f"{events['reentry']} at {convert._abstime_from_okad(reached).utc.iso} "
            "UTC, before the end of the run; propagate for less time"
        )
    return ephgen.getGeneratedEphemeris()


def _make_generator(getdatefrom, propfn):
    generator = {}
    generator["event detectors"] = {}
    generator["epoch"] = getdatefrom.getDate()
    generator["propfn"] = propfn
    return generator


def _configure_propagation(
    events, propagator, forceenv, log_altitude=False, backward=False
):
    """Attach event detectors and matrix harvesting without propagating."""
    if "reentry" not in events:
        events = event._event_options(events, defev["altitude"])
    forceenv = force._view_environment(forceenv)
    detlogs = event._add_pre(
        events, propagator, forceenv, log_altitude=log_altitude, backward=backward
    )
    compute_pjac = force.compute_drag_pjac(forceenv)
    harvester = None
    if events.get("stm") or compute_pjac:
        if isinstance(propagator, BrouwerLyddanePropagator):
            _check_bl_stm_conversion(propagator, forceenv)
        harvester = jacobian._add_stm(propagator)
    return detlogs, harvester, compute_pjac


def _execute_propagation(
    generator, span, events, configuration, reftime, output, forceenv
):
    """Run a configured propagator for ``span`` seconds and collect its
    final metadata.
    """
    detlogs, harvester, compute_pjac = configuration
    event._register_detectors(detlogs, events, generator)
    ss = generator["propfn"](generator["epoch"].shiftedBy(span))
    if abs(
        ss.getDate().durationFrom(generator["epoch"].shiftedBy(span))
    ) > 1e-6 and not event._termination_reason(detlogs):
        raise RuntimeError(
            "propagator stopped before the requested time without an altitude event"
        )
    generator["final"] = {"state": ss, "pvt": convert._pvt(ss)}
    generator["termination_reason"] = event._termination_reason(detlogs)

    event._add_post(detlogs, events, generator, reftime, output)
    if events.get("stm"):
        generator["final"]["stm"] = jacobian.stm(harvester, generator["final"]["state"])
    if compute_pjac:
        matrix, names = jacobian.pjac(harvester, generator["final"]["state"], forceenv)
        generator["final"]["parameters jacobian"] = matrix
        generator["final"]["parameter names"] = names


def _additional(
    events, propagator, generator, proptime, forceenv, reftime, output, query=None
):
    """Configure and execute the prepare workflow.

    An analytical propagator is run once with the event detectors. Later
    queries use Orekit's detector-free view of the same model, so they
    neither log events again nor stop at the altitude limit, which made
    them return the stop state for any later time. If the run stopped at
    the altitude limit, queries past the stop raise `ValueError`.
    ``query(source)`` returns the query function for a propagator; the
    default calls ``source.propagate``.
    """
    span = _proptime_seconds(proptime, generator["epoch"])
    if span == 0 and not isinstance(propagator, AbstractAnalyticalPropagator):
        raise ValueError(
            "proptime must be nonzero for numerical and DSST propagation; "
            "the end of the propagation is the initial epoch"
        )
    # Brouwer-Lyddane stores its initial state as mean elements
    initial = (
        propagator.propagate(generator["epoch"])
        if isinstance(propagator, BrouwerLyddanePropagator)
        else propagator.getInitialState()
    )
    event._check_initial_altitude(
        events, initial, force._view_environment(forceenv).earth
    )
    ephgen = (
        propagator.getEphemerisGenerator()
        if isinstance(propagator, AbstractAnalyticalPropagator)
        else None
    )
    configuration = _configure_propagation(
        events, propagator, forceenv, log_altitude=True, backward=span < 0
    )
    _execute_propagation(
        generator, span, events, configuration, reftime, output, forceenv
    )
    if ephgen is not None:
        view = ephgen.getGeneratedEphemeris()
        if query is None:

            def query(source):
                return source.propagate

        generator["propfn"] = query(view)


def _stop_bounded(propfn, generator, span, reason=None):
    """Wrap ``propfn`` to refuse dates past an event stop."""
    stop = generator["final"]["state"].getDate()
    if reason is None:
        return propfn
    direction = 1.0 if span >= 0 else -1.0
    stop_time = convert._abstime_from_okad(stop).isot
    side = "after" if direction > 0 else "before"

    def bounded(date):
        if direction * date.durationFrom(stop) > 1e-6:
            raise ValueError(
                f"the prepared propagation stopped at event {reason!r} at "
                f"{stop_time}; no states are available {side} it"
            )
        return propfn(date)

    return bounded


@overload
def propagate(
    generator: _InitialState,
    reltimes: _TimeInput | None = None,
    include_init: bool | None = None,
    reftime: str | Time = "epoch",
    output: str = "et",
    *,
    mode: str | None = None,
    propagator: str = "auto",
    events: dict[str, Any] | None = None,
    forceenv: _Environment | None = None,
    state_type: str | None = None,
    integrator_options: IntegratorOptions | MultibodyIntegratorOptions | None = None,
    initial: None = None,
    times: _TimeInput | None = None,
    callback: Callable[
        [PositionVelocityT | TimeSeries, PropagationDerivatives | None], Any
    ]
    | None = None,
    frame: FrameDescriptor | None = None,
    maneuvers: Iterable[Maneuver] | None = None,
) -> PropagationResult: ...


@overload
def propagate(
    generator: dict[str, Any],
    reltimes: _TimeInput | None = None,
    include_init: bool | None = None,
    reftime: str | Time = "epoch",
    output: str = "et",
    *,
    mode: str | None = None,
    propagator: str = "auto",
    events: dict[str, Any] | None = None,
    forceenv: _Environment | None = None,
    state_type: str | None = None,
    integrator_options: IntegratorOptions | MultibodyIntegratorOptions | None = None,
    initial: None = None,
    times: _TimeInput | None = None,
    callback: Callable[
        [PositionVelocityT | TimeSeries, PropagationDerivatives | None], Any
    ]
    | None = None,
    frame: FrameDescriptor | None = None,
    maneuvers: Iterable[Maneuver] | None = None,
) -> PositionVelocityT | TimeSeries: ...


@overload
def propagate(
    generator: None = None,
    reltimes: _TimeInput | None = None,
    include_init: bool | None = None,
    reftime: str | Time = "epoch",
    output: str = "et",
    *,
    mode: str | None = None,
    propagator: str = "auto",
    events: dict[str, Any] | None = None,
    forceenv: _Environment | None = None,
    state_type: str | None = None,
    integrator_options: IntegratorOptions | MultibodyIntegratorOptions | None = None,
    initial: _InitialState,
    times: _TimeInput | None = None,
    callback: Callable[
        [PositionVelocityT | TimeSeries, PropagationDerivatives | None], Any
    ]
    | None = None,
    frame: FrameDescriptor | None = None,
    maneuvers: Iterable[Maneuver] | None = None,
) -> PropagationResult: ...


@overload
def propagate(
    generator: None = None,
    reltimes: _TimeInput | None = None,
    include_init: bool | None = None,
    reftime: str | Time = "epoch",
    output: str = "et",
    *,
    mode: str | None = None,
    propagator: str = "auto",
    events: dict[str, Any] | None = None,
    forceenv: _Environment | None = None,
    state_type: str | None = None,
    integrator_options: IntegratorOptions | MultibodyIntegratorOptions | None = None,
    initial: dict[str, Any],
    times: _TimeInput | None = None,
    callback: Callable[
        [PositionVelocityT | TimeSeries, PropagationDerivatives | None], Any
    ]
    | None = None,
    frame: FrameDescriptor | None = None,
    maneuvers: Iterable[Maneuver] | None = None,
) -> PositionVelocityT | TimeSeries: ...


@_explain_dsst_conversion
def propagate(
    generator: _InitialState | dict[str, Any] | None = None,
    reltimes: _TimeInput | None = None,
    include_init: bool | None = None,
    reftime: str | Time = "epoch",
    output: str = "et",
    *,
    mode: str | None = None,
    propagator: str = "auto",
    events: dict[str, Any] | None = None,
    forceenv: _Environment | None = None,
    state_type: str | None = None,
    integrator_options: IntegratorOptions | MultibodyIntegratorOptions | None = None,
    initial: _InitialState | dict[str, Any] | None = None,
    times: _TimeInput | None = None,
    callback: Callable[
        [PositionVelocityT | TimeSeries, PropagationDerivatives | None], Any
    ]
    | None = None,
    frame: FrameDescriptor | None = None,
    maneuvers: Iterable[Maneuver] | None = None,
) -> PropagationResult | PositionVelocityT | TimeSeries:
    """Propagate an orbit to the times requested.

    Give an initial state or element set and the times, and name the propagator
    and the forces::

        result = tell.propagate(
            orbit,
            times,
            propagator="numerical",
            forceenv=tell.setgravity(20, 20),
            output="pvt",
        )
        states = result.pvt()

    Parameters
    ----------
    generator : `~tellurion.PositionVelocityT` or element set
        The initial state, at one epoch. An `~tellurion.ElementSetT` is read as
        osculating elements. A `~tellurion.MeanElementSetT`, from a TLE, is
        propagated with SGP4. Multibody propagation needs a state tagged with
        its frame. ``initial`` is another name for this argument.

        It can also be a generator returned by `prepare`, for two-step
        propagation; see the Notes.
    reltimes : `~astropy.units.Quantity`, `~astropy.time.Time`, str or sequence
        The times wanted, one or a one-dimensional sequence. Durations, such as
        ``np.arange(0, 91) * u.min``, are from ``reftime``; a plain number is in
        seconds. Dates are absolute. The times must be in order and on one side
        of the initial epoch: from it forward, or from it backward. ``times`` is
        another name for this argument.
    include_init : bool, optional
        Whether to add the initial state to the results, if the times don't
        already start with it. By default, it is added for a sequence of times,
        and not for a single time.
    reftime : str or `~astropy.time.Time`, optional
        What durations in ``reltimes`` are measured from. The default,
        ``"epoch"``, is the initial epoch.
    output : {"et", "pvt"}, optional
        Form of the sampled states, and of those passed to ``callback``:
        ``"et"``, the default, is an ephemeris table
        (`~astropy.timeseries.TimeSeries`), and ``"pvt"`` a
        `~tellurion.PositionVelocityT`. The result's ``pvt()`` and
        ``ephemeris()`` methods give either.
    mode : {"direct", "callback", "ephemeris"}, optional
        ``"direct"``, the default, returns the states at the times requested.
        ``"callback"`` passes each to ``callback`` instead of keeping it.
        ``"ephemeris"`` also keeps the trajectory, for
        ``result.trajectory.at(times)`` at any time in the span.
    propagator : str, optional
        One of:

        * ``"keplerian"``: two-body motion;
        * ``"numerical"``: numerical integration, with gravity and drag;
        * ``"dsst"``: semianalytic, for long spans and mean elements;
        * ``"brouwer-lyddane"``: analytic, with J2 to J5;
        * ``"sgp4"``: for a TLE;
        * ``"multibody"``: with the gravity of several bodies;
        * ``"auto"``, the default: SGP4 for a `~tellurion.MeanElementSetT`,
          multibody if ``forceenv`` has ``point_mass_bodies``, Keplerian if it
          has no gravity field, and otherwise numerical.
    events : dict, optional
        Events to find and derivatives to compute:

        * ``"reentry"``: a nonnegative finite scalar length for the low-altitude
          stop. The default is 125 km for Earth propagation, and for multibody
          if the Earth is one of the bodies; None or False disables it.
        * ``"collision"``: for multibody propagation, where to stop at the
          bodies other than the Earth. True, the default, is at their surfaces.
          A dictionary from body names to altitudes, such as
          ``{"Moon": 50 * u.km}``, changes those limits, and None under a name
          removes one. False removes all. The bodies are spheres.
        * ``"altitude"``: a dictionary with required finite scalar length
          ``"at"``, ``"direction"`` (``"up"``, ``"down"`` or ``"both"``,
          default ``"both"``), and ``"stop"`` (bool, default False). Direction
          is in forward time, even in a backward run. A length, None or False
          is the legacy form for ``"reentry"`` and cannot be supplied with it.
        * ``"apsis"``: True or a dictionary with ``"which"`` (``"perigee"``,
          ``"apogee"`` or ``"both"``, the default) and ``"stop"`` (bool,
          default False). Apsides are osculating; perturbations can move them
          around on nearly circular orbits, with more or fewer than two per
          orbit. Unsupported for multibody propagation.
        * ``"node"``: True or a dictionary with ``"direction"`` (``"up"``,
          ``"down"`` or ``"both"``, the default) and ``"stop"`` (bool,
          default False). Nodes cross the Earth-fixed equator. Both options
          are off by default; None or False disables them. Direction is in
          forward time, even in a backward run.
        * ``"latitude"``, ``"longitude"``: a dictionary with one angle under
          ``"at"``, for crossings of it, or two under ``"between"``, for
          entering and leaving a range, and optionally ``"stop"`` (bool,
          default False). ``"direction"`` is ``"up"`` (northward or
          eastward), ``"down"`` or ``"both"``, the default, with ``"at"``,
          and ``"in"``, ``"out"`` or ``"both"`` with ``"between"``, in
          forward time. Latitude is geodetic. A longitude range runs
          eastward from the first value to the second.
        * ``"beta angle"``: a dictionary with one angle between -90 and 90
          degrees under ``"at"`` and, optionally, ``"direction"`` (``"up"``,
          ``"down"`` or ``"both"``, the default, in forward time) and
          ``"stop"`` (bool, default False). The beta angle is between the
          Sun's direction and the plane of the osculating orbit, positive when
          the Sun is on the side of the orbit's angular momentum. Unsupported
          for multibody propagation.
        * ``"eclipse"``: ``[umbra, penumbra]``, a pair of bools for which of
          the Earth's shadows to find, or True for both.
        * ``"moon eclipse"``: the same for the Moon: umbra when it covers the
          whole Sun, seen from the satellite, and penumbra when it covers
          part. It ignores whether the Earth hides the Sun too.
        * ``"visibility"``: a list of `~tellurion.Station` objects, or a
          dictionary with them under ``"stations"`` and, optionally,
          ``"sample every"``, a time such as ``5*u.s``. That adds states to
          the result during each pass, at most that far apart, with its rise,
          maximum elevation and set; not in callback mode.
        * ``"max elevation"``: a list of stations whose elevation maxima
          above their minimum elevation are recorded. It does not stop or
          label samples. A long pass can have multiple maxima; these are not
          necessarily culminations (local meridian crossings).
        * ``"visible by eye"``: a list of stations, or a dictionary with
          ``"stations"`` and ``"dark below"`` (a length, default 35 km). It
          finds when the satellite is above the minimum elevation and outside
          the Earth's umbra, while the station and the line of sight up to
          the ``"dark below"`` height are in the Earth's shadow.
        * ``"condition"``: a dictionary from names to functions, or to
          dictionaries with the function under ``"when"`` and, optionally,
          ``"direction"`` (``"up"``, when it becomes true, ``"down"`` or
          ``"both"``, the default), ``"stop"`` (bool, default False) and
          ``"check every"`` (the longest time between checks, default 60 s).
          Each function gets the osculating state, a
          `~tellurion.PositionVelocityT`, and returns True or False, or a
          number or quantity that is positive while the condition is true.
        * ``"closest approach"``: a dictionary from names to other satellites.
          Each is the result of propagating it with ``mode="ephemeris"``,
          which must cover this whole run, or its orbit, which is then
          propagated with the same propagator, forces and options as this
          one (with SGP4 if it is a `~tellurion.MeanElementSetT`). Records
          each time the distance is least. It does not stop or label samples.
        * ``"line of sight"``: a dictionary like that. Finds when the Earth
          blocks the line between the satellites, ignoring the atmosphere.
        * ``"distance"``: a dictionary from names to dictionaries with the
          other satellite under ``"to"``, a length ``"at"`` and, optionally,
          ``"direction"`` (``"up"``, moving apart, ``"down"`` or ``"both"``,
          the default, in forward time) and ``"stop"`` (bool, default False).
          These three are unsupported for multibody propagation.
        * ``"stm"``: True for the state transition matrix.
    forceenv : `~tellurion.ForceEnvironment`, optional
        The forces, from `setgravity` and `dragforce`. The default has the
        Earth's point mass only: no J2 and no drag. Its ``third_bodies`` add the
        gravity of the Sun and Moon, in numerical and DSST propagation.
    state_type : {"osculating", "mean"}, optional
        The kind of state returned. The default is ``"mean"`` for DSST and
        ``"osculating"`` for the others. Only DSST and Brouwer-Lyddane support
        ``"mean"``. It doesn't change how the initial state is read.
    integrator_options : `~tellurion.IntegratorOptions`, optional
        Step sizes and tolerances, or `~tellurion.MultibodyIntegratorOptions`
        for multibody propagation.
    initial, times : optional
        Other names for ``generator`` and ``reltimes``.
    callback : callable, optional
        For ``mode="callback"``: called as ``callback(state, derivatives)`` at
        each time requested, in order. ``derivatives`` is a
        `~tellurion.PropagationDerivatives`, or None if none were requested. An
        exception it raises stops the run.
    frame : `~tellurion.FrameDescriptor`, optional
        Output frame, for multibody propagation only. The default is
        barycentric ICRF.
    maneuvers : sequence of `~tellurion.Maneuver`, optional
        Burns to apply, impulsive or with thrust. Those at a given time can be
        in any order; one at an event waits for the first burn of the maneuver
        listed before it.
        The state at the time of a burn is the one just after it. Those after
        the last time requested aren't applied. Not for DSST or SGP4, and those
        with thrust only for numerical propagation.

    Returns
    -------
    `~tellurion.PropagationResult`
        Its main contents are:

        * ``pvt()`` and ``ephemeris()``: the states, as a series or a table;
        * ``final_state``: the state where propagation ended;
        * ``termination_reason``: ``"completed"``, ``"reentry"`` for the
          low-altitude stop, ``"collision"``, or ``"altitude"``,
          ``"apsis"``, ``"node"``, ``"latitude"``, ``"longitude"``, ``"beta angle"``,
          ``"condition"`` or ``"distance"`` for a stopping event;
          ``unreached_times`` has the times after the stop;
        * ``events``: the transitions, under ``"sun transition"`` for eclipses
          by the Earth, ``"moon eclipse"``, ``"visibility"``, by station
          name, ``"altitude"`` for requested crossings, ``"max elevation"``
          and ``"visible by eye"`` by station name, ``"condition"``,
          ``"closest approach"``, ``"line of sight"`` and ``"distance"`` by
          the names you gave, ``"apsis"``, ``"node"``, ``"latitude"``,
          ``"longitude"`` and ``"beta angle"`` when requested (None if no
          events), and ``"reentry"`` or ``"collision"``, with the body's
          name, when it stopped. With ``maneuvers``, ``"maneuver"`` has the
          state after each burn applied (None if there were none), its
          ``"delta-v"`` and ``"duration"``, and the ``"mass before"`` and
          ``"mass after"`` it;
        * ``derivatives``: the state transition matrices and any Jacobians;
        * ``trajectory``: the trajectory, in ephemeris mode.

        Earth orbits are in EME2000 by default; ``frame`` says which frame it is.

    Raises
    ------
    ValueError
        If the times aren't in order on one side of the epoch, the forces don't
        suit the propagator, the orbit starts below the altitude limit, or an
        option isn't supported by the propagator, such as derivatives with DSST
        or SGP4.
    TypeError
        If the initial state or times are missing, or an argument has the wrong
        type.

    See Also
    --------
    setgravity, dragforce : The forces.
    Maneuver : A burn.
    kepler, pvtcart : The initial orbit.
    earth_fixed_to_geodetic : Ground track of the states.
    prepare : The first step of two-step propagation.

    Notes
    -----
    The state transition matrix is available for Keplerian, numerical,
    Brouwer-Lyddane and multibody propagation, and the Jacobians of the drag
    parameters selected in `dragforce` for numerical propagation. They are
    derivatives of osculating states, even with mean output.

    Given a generator from `prepare`, this returns the states directly, as a
    table or `~tellurion.PositionVelocityT`, not a result. It then includes the
    initial state unless ``include_init=False``, and takes none of the options
    from ``mode`` on, except ``frame`` for multibody propagation.

    A multibody run stops at the surfaces of its bodies, and 125 km above the
    Earth, unless ``events`` says otherwise. Its other events use the
    Earth. See :ref:`propagation` for more on all of these.

    Examples
    --------
    >>> import astropy.units as u
    >>> import numpy as np
    >>> import tellurion as tell
    >>> orbit = tell.sample_orbit("leo1")
    >>> forces = tell.dragforce(tell.setgravity(8, 8), "hp", dragcoef=2.2)
    >>> result = tell.propagate(
    ...     orbit,
    ...     np.arange(0, 91) * u.min,
    ...     propagator="numerical",
    ...     forceenv=forces,
    ...     output="pvt",
    ... )
    >>> states = result.pvt()
    >>> print(states.position_vector.shape, result.termination_reason)
    (91, 3) completed

    The state transition matrix, in SI units:

    >>> result = tell.propagate(
    ...     orbit, 90 * u.min, propagator="keplerian", events={"stm": True}
    ... )
    >>> print(result.derivatives.stm.shape)
    (6, 6)
    """
    if initial is not None:
        if generator is not None:
            raise TypeError("specify either initial or generator, not both")
        generator = initial
    if times is not None:
        if reltimes is not None:
            raise TypeError("specify either times or reltimes, not both")
        reltimes = times
    if generator is None or reltimes is None:
        raise TypeError(
            "an initial state or generator and times are required; "
            "pass an initial state and times such as 10 * u.min"
        )
    if isinstance(generator, dict):
        if (
            mode is not None
            or propagator != "auto"
            or events is not None
            or forceenv is not None
            or state_type is not None
            or integrator_options is not None
            or callback is not None
            or maneuvers is not None
        ):
            raise ValueError(
                "construction options cannot be used with a prepared generator; "
                "pass them to tell.prepare instead"
            )
        if generator.get("kind") == "multibody":
            return multibody._prepared(
                generator,
                reltimes,
                True if include_init is None else include_init,
                reftime,
                output,
                frame,
            )
        if frame is not None:
            raise ValueError(
                "frame is only supported for multibody propagation; omit frame "
                "or use a multibody force environment"
            )
        return _propagate_prepared(
            generator,
            reltimes,
            True if include_init is None else include_init,
            reftime,
            output,
        )
    if mode not in (None, "direct", "callback", "ephemeris"):
        raise ValueError(
            "only mode='direct', 'callback' or 'ephemeris' is currently supported; "
            f"got {mode!r}"
        )
    mode = mode or "direct"
    if mode == "callback":
        if not callable(callback):
            raise TypeError(
                "mode='callback' requires a callable callback; pass a callback function"
            )
    elif callback is not None:
        raise ValueError(
            "callback is only supported with mode='callback'; "
            "set mode='callback' or omit callback"
        )
    if getattr(forceenv, "point_mass_bodies", None) is not None:
        if propagator not in ("auto", "multibody"):
            raise ValueError("point-mass bodies require the multibody propagator")
        propagator = "multibody"
    if propagator == "multibody":
        return multibody._one_step(
            generator,
            reltimes,
            include_init,
            reftime,
            output,
            forceenv,
            events,
            state_type,
            integrator_options,
            mode,
            callback,
            frame,
            maneuvers,
        )
    if frame is not None:
        raise ValueError(
            "frame is only supported for multibody propagation; omit frame "
            "or use a multibody force environment"
        )
    return _propagate_one_step(
        generator,
        reltimes,
        include_init,
        reftime,
        output,
        propagator,
        events,
        forceenv,
        state_type,
        integrator_options,
        mode,
        callback,
        maneuvers,
    )


@JImplements("org.orekit.propagation.sampling.OrekitStepHandler")
class _SampleCollector:
    """An Orekit step handler that passes ``sink`` the state at each of
    ``dates``, in order, interpolated within the step that contains it.

    A DSST propagation restarted at each requested time converts its
    osculating state to mean elements again each time, which is slow and
    can fail to converge (#119); one run with this handler converts once.
    An exception raised by ``sink`` is kept in ``error`` and stops further
    calls; the caller re-raises it when the run ends.

    With ``burns``, a `maneuver._Burns`, the state at the time of a burn is
    the one after it.
    """

    def __init__(self, dates, sink, burns=None):
        self.dates = dates
        self.sink = sink
        self.burns = burns
        self.count = 0
        self.error = None

    def _pass(self, state):
        if self.error is None:
            try:
                self.sink(state)
            except BaseException as exc:  # noqa: BLE001 - re-raised by the caller
                self.error = exc
        self.count += 1

    @JOverride
    def init(self, initial_state, target):
        pass

    @JOverride
    def handleStep(self, interpolator):
        end = interpolator.getCurrentState().getDate()
        sign = 1.0 if interpolator.isForward() else -1.0
        while (
            self.count < len(self.dates)
            and sign * self.dates[self.count].durationFrom(end) <= 0
        ):
            date = self.dates[self.count]
            if self.burns is not None and (
                self.burns.pending(date)
                or (self.burns.triggers and abs(date.durationFrom(end)) <= 1e-6)
            ):
                break  # this step ends, or may end, at a burn: wait for the next
            after = self.burns.after(date) if self.burns is not None else None
            self._pass(after or interpolator.getInterpolatedState(date))

    @JOverride
    def finish(self, final_state):
        pass

    def at_end(self, final_state):
        """Pass the final state for dates left at the end of the run: a run
        of zero length has no steps, so the handler is not called.
        """
        end = final_state.getDate()
        while (
            self.count < len(self.dates)
            and abs(self.dates[self.count].durationFrom(end)) <= 1e-6
        ):
            self._pass(final_state)


def _propagate_one_step(
    initstate,
    reltimes,
    include_init,
    reftime,
    output,
    propagator,
    events,
    forceenv,
    state_type,
    integrator_options,
    mode,
    callback,
    maneuvers=None,
):
    if output not in ("pvt", "et"):
        raise ValueError(f"output must be 'pvt' or 'et', not {output!r}")
    forceenv = force._resolve_environment(force.deffe if forceenv is None else forceenv)
    events = event._event_options(events, defev["altitude"])
    if propagator == "auto":
        propagator = _select_propagator(initstate, forceenv)
    _check_request(propagator, state_type, integrator_options, events, forceenv)
    maneuvers = maneuver._validate(maneuvers)
    if maneuvers and propagator in ("dsst", "sgp4"):
        raise ValueError(
            f"maneuvers aren't supported for the {propagator} propagator; use "
            "'numerical', 'keplerian', 'brouwer-lyddane' or 'multibody'"
        )
    maneuver._check_thrust(maneuvers, propagator)
    maneuver._check_derivatives(
        maneuvers, propagator, events["stm"] or force.compute_drag_pjac(forceenv)
    )
    sample_passes = event._samples_passes(events, mode)

    selected_type = state_type or ("mean" if propagator == "dsst" else "osculating")
    options = integrator_options or IntegratorOptions()
    mean_engine = None
    if propagator == "numerical":
        orbit, engine = _build_numerical(initstate, forceenv, options)
        engine.setResetAtEnd(True)
    elif propagator == "keplerian":
        orbit, engine = _build_keplerian(initstate, forceenv)
    elif propagator == "brouwer-lyddane":
        orbit, engine = _build_brouwer_lyddane(initstate, forceenv, options)
    elif propagator == "dsst":
        # Imported here: ork.dsst imports prop
        from .dsst import _build_dsst  # noqa: PLC0415

        orbit, engine = _build_dsst(
            initstate, forceenv, options, PropagationType.OSCULATING
        )
        engine.setResetAtEnd(True)
        if selected_type == "mean":
            _, mean_engine = _build_dsst(
                initstate, forceenv, options, PropagationType.MEAN
            )
            mean_engine.setResetAtEnd(True)
    else:
        if isinstance(initstate, MeanElementSetT) and not initstate.time.isscalar:
            raise ValueError(
                "SGP4 one-step propagation requires a scalar mean element set"
            )
        _, engine = _build_sgp4(initstate)
        orbit = engine.getInitialState().getOrbit()

    output_frame = (
        forceenv.celestial_frame if propagator == "sgp4" else orbit.getFrame()
    )
    frame = describe_orekit_frame(output_frame)
    input_frame = getattr(initstate, "frame", None)
    if input_frame is not None and not orbit.getFrame().equals(
        resolve_orekit_frame(input_frame)
    ):
        raise ValueError(
            "initial state frame does not match the propagator frame; "
            "transform the state to the propagator frame with transform_to"
        )
    epoch = convert._abstime_from_okad(orbit.getDate())
    reference = epoch if reftime == "epoch" else atime.abstime(reftime)
    if not reference.isscalar:
        raise ValueError("reftime must be scalar; give a single reference time")
    if (isinstance(reltimes, (list, tuple)) and not reltimes) or getattr(
        reltimes, "size", 1
    ) == 0:
        raise ValueError("reltimes must not be empty; give at least one requested time")
    requested = _propagation_times(reltimes, reference)
    if requested.ndim > 1:
        raise ValueError(
            "reltimes must be scalar or one-dimensional; give a single time "
            "or a one-dimensional sequence"
        )
    if requested.isscalar and isinstance(reltimes, (list, tuple)):
        requested = Time([requested])
    if include_init is None:
        include_init = not requested.isscalar
    scalar = requested.isscalar and not include_init
    if requested.isscalar:
        requested = Time([requested])
    offsets = (requested - epoch).to_value(u.s)
    if not np.all(np.isfinite(offsets)):
        raise ValueError("reltimes must be finite; remove nonfinite times")
    # Forward or backward from the epoch, like multibody propagation
    forward = bool(np.all(offsets >= -1e-6) and np.all(np.diff(offsets) >= 0))
    backward = bool(np.all(offsets <= 1e-6) and np.all(np.diff(offsets) <= 0))
    if not (forward or backward):
        raise ValueError(
            f"{mode} mode requires times that are monotonic and on one side of "
            "the initial epoch; order each sequence and propagate forward and "
            "backward in separate calls"
        )
    if include_init and abs(offsets[0]) > 1e-6:
        requested = atime.time_concat(epoch, requested)
    events = _with_other_satellites(
        events, epoch, requested[-1], propagator, forceenv, options
    )

    generator = _make_generator(orbit, None)
    if propagator == "sgp4":
        generator["event output frame"] = output_frame
        generator["event frame descriptor"] = frame
    initial = (
        engine.propagate(orbit.getDate())
        if propagator == "brouwer-lyddane"
        else engine.getInitialState()
    )
    burns = None
    if maneuvers:
        burns = maneuver._Burns(
            maneuvers,
            orbit.getDate(),
            convert._abstime_to_okad(requested[-1]),
            not forward,
            forceenv,
        )
        started = burns.start(initial)
        if burns.at_start:
            _explain_burn_conversion(engine.resetInitialState)(started)
        burns.add_to(engine)
    detlogs, harvester, compute_pjac = _configure_propagation(
        events, engine, forceenv, log_altitude=True, backward=not forward
    )
    event._register_detectors(detlogs, events, generator)
    event._check_initial_altitude(events, initial, forceenv.earth)
    mean_initial = None
    if mean_engine is not None:
        mean_initial = DSSTPropagator.computeMeanState(
            initial, mean_engine.getAttitudeProvider(), mean_engine.getAllForceModels()
        )

    def output_state(physical):
        if mean_engine is not None:
            if abs(physical.getDate().durationFrom(orbit.getDate())) <= 1e-6:
                return mean_initial
            return mean_engine.propagate(physical.getDate())
        if propagator == "brouwer-lyddane" and selected_type == "mean":
            return _bl_mean_state(physical, forceenv.gravity_unnormalized, options)
        return physical

    def make_pvt(physical, is_scalar):
        values = [output_state(state) for state in physical]
        if propagator == "sgp4":
            values = [state.getPVCoordinates(output_frame) for state in values]
        pvt = convert._pvt(values[0] if is_scalar else values)
        pvt.frame = frame
        pvt.aux = event._evstates(generator, physical[0] if is_scalar else physical)
        return pvt

    initial_pvt = make_pvt([initial], True)
    initial_pvt.frame = frame

    def event_results():
        results = event._event_results(generator)
        if burns is not None:

            def burn_pvt(after):
                pvt = convert._pvt(after)
                pvt.frame = frame
                return pvt

            results["maneuver"] = burns.table(burn_pvt, output)
        return results

    def derivatives(samples, sample_times, is_scalar):
        if harvester is None:
            return None
        stms = (
            [jacobian.stm(harvester, state) for state in samples]
            if events.get("stm")
            else None
        )
        names, pjacs = (), None
        if compute_pjac:
            pjacs = []
            for state in samples:
                matrix, names = jacobian.pjac(harvester, state, forceenv)
                pjacs.append(matrix)
        if pjacs is not None and any(value is None for value in pjacs):
            raise RuntimeError(
                "Orekit did not provide the requested parameter Jacobian"
            )
        return PropagationDerivatives(
            time=sample_times,
            reference_time=epoch,
            stm=(stms[0] if is_scalar else np.stack(stms))
            if stms is not None
            else None,
            parameter_jacobian=(pjacs[0] if is_scalar else np.stack(pjacs))
            if pjacs is not None
            else None,
            parameter_names=names,
            frame=frame,
        )

    if mode == "ephemeris" or sample_passes:
        # The times of the passes are known only after the run, so sampling
        # them needs its trajectory in direct mode too
        return _generate_ephemeris(
            engine,
            orbit,
            requested,
            scalar,
            epoch,
            generator,
            detlogs,
            events,
            reftime,
            output,
            frame,
            derivatives,
            propagator,
            initial_pvt,
            selected_type,
            mean_engine,
            make_pvt,
            burns,
            event_results,
            mode,
            sample_passes,
        )

    reached = []
    final = None
    stop_index = len(requested)
    terminated = False

    def deliver(state):
        if mode == "direct":
            reached.append(state)
            return
        sample = make_pvt([state], output == "pvt")
        sample_time = sample.time if output == "pvt" else sample.time[0]
        sample_derivatives = derivatives([state], sample_time, True)
        callback(
            sample if output == "pvt" else sample.ephemeris(),
            sample_derivatives,
        )

    one_run = propagator == "dsst" or burns is not None
    if one_run:
        # One run, sampled by a step handler, rather than one run per
        # requested time. Each of those would convert to mean elements
        # again for DSST (#119), and could end at a burn.
        dates = [convert._abstime_to_okad(when) for when in requested]
        collector = _SampleCollector(dates, deliver, burns)
        engine.getMultiplexer().add(collector)
        try:
            final = _explain_burn_conversion(engine.propagate)(dates[-1])
        finally:
            engine.getMultiplexer().remove(collector)
        terminated = event._termination_reason(detlogs)
        if burns is not None:
            final = burns.finish(final, bool(terminated))
        collector.at_end(final)
        if collector.error is not None:
            raise collector.error
        stop_index = collector.count
        if not terminated and stop_index < len(requested):
            raise RuntimeError(
                "propagator stopped before the requested time without an altitude event"
            )
    for index, when in enumerate(() if one_run else requested):
        target = convert._abstime_to_okad(when)
        final = engine.propagate(target)
        reached_target = abs(final.getDate().durationFrom(target)) <= 1e-6
        if reached_target:
            deliver(final)
        terminated = event._termination_reason(detlogs)
        if terminated:
            stop_index = index + int(reached_target)
            break
        if not reached_target:
            raise RuntimeError(
                "propagator stopped before the requested time without an altitude event"
            )

    event._add_post(detlogs, events, generator, reftime, output)
    states = None
    if reached:
        pvt = make_pvt(reached, scalar and output == "pvt")
        states = pvt if output == "pvt" else pvt.ephemeris()

    sample_times = (
        (pvt.time[0] if scalar and not pvt.time.isscalar else pvt.time)
        if reached
        else None
    )
    final_time = convert._abstime_from_okad(final.getDate())
    final_pvt = make_pvt([final], True)
    return PropagationResult(
        states=states,
        initial_state=initial_pvt,
        final_state=final_pvt,
        start_time=epoch,
        requested_end_time=requested[-1],
        termination_reason=terminated or "completed",
        unreached_times=requested[stop_index:],
        propagator=propagator,
        mode=mode,
        state_type=selected_type,
        frame=frame,
        events=event_results(),
        derivatives=derivatives(reached, sample_times, scalar) if reached else None,
        final_derivatives=derivatives([final], final_time, True),
        _sample_pvt=(pvt[0] if scalar and not pvt.isscalar else pvt)
        if reached
        else None,
    )


def _generate_ephemeris(
    engine,
    orbit,
    requested,
    scalar,
    epoch,
    generator,
    detlogs,
    events,
    reftime,
    output,
    frame,
    derivatives,
    propagator,
    initial_pvt,
    state_type,
    mean_engine,
    make_pvt,
    burns,
    event_results,
    mode,
    sample_passes,
):
    start_date = orbit.getDate()
    target = convert._abstime_to_okad(requested[-1])
    ephgen = engine.getEphemerisGenerator()
    final = _explain_burn_conversion(engine.propagate)(target)
    terminated = event._termination_reason(detlogs)
    if not terminated and abs(final.getDate().durationFrom(target)) > 1e-6:
        raise RuntimeError(
            "propagator stopped before the requested time without an altitude event"
        )
    if burns is not None:
        final = burns.finish(final, bool(terminated))
    end_date = final.getDate()
    span = end_date.durationFrom(start_date)
    # Earliest and latest dates of the run, which may go backward
    low, high = (start_date, end_date) if span >= 0 else (end_date, start_date)
    # Numerical Orekit ephemerides have no interpolator for a zero-length run.
    bounded = ephgen.getGeneratedEphemeris() if span != 0 else None
    if mean_engine is not None and span != 0:
        mean_ephgen = mean_engine.getEphemerisGenerator()
        mean_engine.propagate(end_date)
        mean_bounded = mean_ephgen.getGeneratedEphemeris()

        # Queries may be out of order; evaluate mean samples from the bounded run.
        def make_pvt(physical, is_scalar):
            mean_states = [
                mean_bounded.propagate(state.getDate()) for state in physical
            ]
            pvt = convert._pvt(mean_states[0] if is_scalar else mean_states)
            pvt.frame = frame
            pvt.aux = event._evstates(generator, physical[0] if is_scalar else physical)
            return pvt

    end_time = convert._abstime_from_okad(end_date)
    event._add_post(detlogs, events, generator, reftime, output)

    def evaluate(times, output="pvt"):
        if output not in ("pvt", "et"):
            raise ValueError("output must be 'pvt' or 'et'")
        if (isinstance(times, (list, tuple)) and not times) or getattr(
            times, "size", 1
        ) == 0:
            raise ValueError("times must not be empty")
        query = _propagation_times(times, epoch)
        if query.ndim > 1:
            raise ValueError("times must be scalar or one-dimensional")
        is_scalar = query.isscalar
        if is_scalar:
            query = Time([query])
        if not np.all(np.isfinite((query - epoch).to_value(u.s))):
            raise ValueError("times must be finite")
        samples = []
        for when in query:
            date = convert._abstime_to_okad(when)
            if date.durationFrom(low) < -1e-6 or date.durationFrom(high) > 1e-6:
                raise ValueError("requested time is outside the ephemeris bounds")
            after = burns.after(date) if burns is not None else None
            if abs(date.durationFrom(end_date)) <= 1e-6:
                sample = final
            elif after is not None:
                sample = after
            elif abs(date.durationFrom(start_date)) <= 1e-6:
                sample = bounded.propagate(start_date)
            else:
                sample = bounded.propagate(date)
            samples.append(sample)
        pvt = make_pvt(samples, is_scalar and output == "pvt")
        sample_times = pvt.time[0] if is_scalar and not pvt.time.isscalar else pvt.time
        states = pvt
        if output == "et":
            states = pvt.ephemeris(reftime=None)
            states.add_column(
                (pvt.time - pvt.time[0]).quantity_str, index=1, name="from epoch"
            )
        return PropagationSample(
            states=states,
            derivatives=derivatives(samples, sample_times, is_scalar),
        )

    ephemeris = PropagationEphemeris(
        convert._abstime_from_okad(low),
        convert._abstime_from_okad(high),
        epoch,
        evaluate,
        bounded,
    )
    direction = 1.0 if span >= 0 else -1.0
    reached_count = sum(
        direction * convert._abstime_to_okad(when).durationFrom(end_date) <= 1e-6
        for when in requested
    )
    reached = requested[:reached_count]
    if sample_passes:
        reached = event._with_pass_times(
            requested, reached_count, detlogs, events, start_date, final
        )
        scalar = False
    samples = None
    if len(reached):
        samples = ephemeris.at(reached[0] if scalar else reached, output="pvt")
    final_pvt = make_pvt([final], True)
    return PropagationResult(
        states=(
            samples.states
            if output == "pvt"
            else _as_series(samples.states).ephemeris()
        )
        if samples
        else None,
        initial_state=initial_pvt,
        final_state=final_pvt,
        start_time=epoch,
        requested_end_time=requested[-1],
        termination_reason=terminated or "completed",
        unreached_times=requested[reached_count:],
        propagator=propagator,
        mode=mode,
        state_type=state_type,
        frame=frame,
        events=event_results(),
        derivatives=samples.derivatives if samples else None,
        final_derivatives=derivatives([final], end_time, True),
        trajectory=ephemeris if mode == "ephemeris" else None,
        _sample_pvt=samples.states if samples else None,
    )


def _propagate_prepared(
    generator, reltimes, include_init=True, reftime="epoch", output="et"
):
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
    atimes = _propagation_times(reltimes, reft)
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
            event_states = _to_spacecraft_state(
                physical(convert._abstime_to_okad(atimes))
            )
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
    forceenv = force._view_environment(forceenv)
    if isinstance(posvel, TimeStampedPVCoordinates):
        apvc = AbsolutePVCoordinates(forceenv.celestial_frame, posvel)
        return SpacecraftState(apvc)
    elif isinstance(posvel, PositionVelocityT):
        if posvel.isscalar:
            # Orbit-backed state, so getOrbit() works (needed by relative._relframe)
            return SpacecraftState(_cartorb(posvel, forceenv))
        else:
            return [
                _to_spacecraft_state(posvel[i], forceenv) for i in range(len(posvel))
            ]
    elif isinstance(posvel, CartesianOrbit):
        return SpacecraftState(posvel)
    else:
        return posvel
