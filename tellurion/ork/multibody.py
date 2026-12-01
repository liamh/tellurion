"""Absolute-PV point-mass propagation in barycentric ICRF."""

import astropy.units as u
from astropy.time import Time
import numpy as np

from tellurion.ork import ensure_orekit_initialized

ensure_orekit_initialized()

from org.hipparchus.ode.nonstiff import DormandPrince853Integrator
from java.lang import NullPointerException
from org.orekit.bodies import CelestialBodyFactory
from org.orekit.forces.gravity import SingleBodyAbsoluteAttraction
from org.orekit.propagation import SpacecraftState
from org.orekit.propagation.numerical import NumericalPropagator
from org.orekit.utils import AbsolutePVCoordinates, CartesianDerivativesFilter, TimeStampedPVCoordinates
from jpype import JArray, JDouble

import tellurion.astro.time as atime
from tellurion.core import (
    FrameDescriptor,
    MultibodyIntegratorOptions,
    PositionVelocityT,
    PropagationDerivatives,
    PropagationEphemeris,
    PropagationResult,
    PropagationSample,
)
from tellurion.core.propagation import _as_series
from tellurion.ork import convert, force, jacobian
from tellurion.ork.event import prop as event
from tellurion.ork.frame import resolve_orekit_frame, transform_pvt

SSB_ICRF = FrameDescriptor("Solar System Barycenter", "ICRF")


def _body(name):
    for candidate in (name, name.title(), name.capitalize()):
        try:
            return CelestialBodyFactory.getBody(candidate)
        except NullPointerException as exc:
            last_error = exc
    raise ValueError(f"Unknown celestial body {name!r}") from last_error


def _validate(env, events, state_type, options):
    from tellurion.core.force import ForceEnvironment

    if not isinstance(env, ForceEnvironment) or env.point_mass_bodies is None:
        raise ValueError(
            "multibody propagation requires point_mass_bodies in ForceEnvironment"
        )
    if state_type not in (None, "osculating"):
        raise ValueError("multibody supports only osculating states")
    if events is not None and not isinstance(events, dict):
        raise TypeError("events must be a dictionary")
    supplied = events or {}
    for key in supplied:
        if key not in ("altitude", "eclipse", "visibility", "stm"):
            raise ValueError(f"unsupported multibody event option {key!r}")
    if options is None:
        return MultibodyIntegratorOptions()
    if not isinstance(options, MultibodyIntegratorOptions):
        raise TypeError("multibody requires MultibodyIntegratorOptions")
    return options


def _event_options(events):
    supplied = events or {}
    altitude = supplied.get("altitude")
    if altitude is False:
        altitude = None
    if altitude is not None:
        if not isinstance(altitude, u.Quantity) or not altitude.isscalar:
            raise ValueError("altitude must be a scalar length quantity")
        try:
            value = altitude.to_value(u.m)
        except u.UnitConversionError as exc:
            raise ValueError("altitude must be a scalar length quantity") from exc
        if not np.isfinite(value) or value < 0:
            raise ValueError("altitude must be finite and nonnegative")
    eclipse = supplied.get("eclipse", [])
    if eclipse is None or eclipse is False:
        eclipse = []
    if not isinstance(eclipse, (list, tuple)) or (
        len(eclipse) not in (0, 2)
        or any(not isinstance(value, (bool, np.bool_)) for value in eclipse)
    ):
        raise ValueError("eclipse must be empty or a pair of booleans")
    visibility = supplied.get("visibility", [])
    if visibility is None or visibility is False:
        visibility = []
    if not isinstance(visibility, (list, tuple)):
        raise ValueError("visibility must be a sequence of observer locations")
    if any(not isinstance(location, dict) or not {"name", "location", "minelev"} <= location.keys()
           for location in visibility):
        raise ValueError("visibility entries must be observer locations")
    names = [location["name"] for location in visibility]
    if len(set(names)) != len(names):
        raise ValueError("visibility observer names must be unique")
    return {"altitude": altitude, "eclipse": eclipse, "visibility": visibility,
            "stm": bool(supplied.get("stm"))}


def _frame_jacobian(source, target, date):
    matrix = JArray(JDouble, 2)([[0.0] * 6 for _ in range(6)])
    source.getTransformTo(target, date).getJacobian(
        CartesianDerivativesFilter.USE_PV, matrix
    )
    return np.array(matrix)


def _derivatives(harvester, states, scalar, epoch, frame):
    if harvester is None:
        return None
    integration_frame = resolve_orekit_frame(SSB_ICRF)
    output_frame = resolve_orekit_frame(frame)
    reference = _frame_jacobian(output_frame, integration_frame, epoch)
    matrices = []
    for state in states:
        date = state.getDate()
        native = (np.eye(6) if date.durationFrom(epoch) == 0
                  else jacobian.stm(harvester, state))
        matrices.append(
            _frame_jacobian(integration_frame, output_frame, date) @ native @ reference
        )
    times = [convert._abstime_from_okad(state.getDate()) for state in states]
    return PropagationDerivatives(
        time=times[0] if scalar else Time(times),
        reference_time=convert._abstime_from_okad(epoch),
        stm=matrices[0] if scalar else np.stack(matrices),
        parameter_jacobian=None,
        parameter_names=(),
        frame=frame,
    )


def _configure_events(engine, start, events, backward, frame, env):
    context = {
        "event detectors": {},
        "event output frame": resolve_orekit_frame(frame),
        "event frame descriptor": frame,
    }
    if not (events["altitude"] is not None or any(events["eclipse"])
            or events["visibility"]):
        return context, None
    environment = force._resolve_environment(env)
    if events["altitude"] is not None:
        from org.orekit.propagation.events import AltitudeDetector

        altitude = AltitudeDetector(
            events["altitude"].to_value(u.m), environment.earth
        )
        if altitude.g(start) < 0:
            raise ValueError("initial state is below the altitude threshold")
    logs = event._add_pre(events, engine, environment, log_altitude=True,
                          backward=backward)
    event._register_detectors(logs, events, context)
    return context, logs


def _stopped(logs):
    return bool(logs and logs["altitude"] and logs["altitude"].getLoggedEvents())


def _collect_events(context, logs, events, reftime, output):
    if logs is not None:
        event._add_post(logs, events, context, reftime, output)
    return {key: context[key] for key in ("sun transition", "visibility")
            if key in context}


def _build(initial, env, options):
    if not isinstance(initial, PositionVelocityT) or not initial.isscalar:
        raise ValueError("multibody initial state must be a scalar PVT")
    if initial.frame is None:
        raise ValueError("multibody initial state must have a frame descriptor")
    bary = transform_pvt(initial, SSB_ICRF)
    icrf = resolve_orekit_frame(SSB_ICRF)
    state = SpacecraftState(AbsolutePVCoordinates(icrf, convert._tspvc(bary)))
    integrator = DormandPrince853Integrator(
        options.min_step.to_value(u.s),
        options.max_step.to_value(u.s),
        options.absolute_tolerance,
        options.relative_tolerance,
    )
    engine = NumericalPropagator(integrator)
    engine.setOrbitType(None)
    engine.setIgnoreCentralAttraction(True)
    for name in env.point_mass_bodies:
        engine.addForceModel(SingleBodyAbsoluteAttraction(_body(name)))
    engine.setInitialState(state)
    engine.setResetAtEnd(True)
    return engine, state


def _times(values, reference):
    if (isinstance(values, (list, tuple)) and not values) or getattr(
        values, "size", 1
    ) == 0:
        raise ValueError("times must not be empty")
    times = atime.abstime(values, reference)
    if times.ndim > 1:
        raise ValueError("times must be scalar or one-dimensional")
    scalar = times.isscalar and not isinstance(values, (list, tuple))
    if times.isscalar:
        times = Time([times])
    if not np.all(np.isfinite((times - reference).to_value(u.s))):
        raise ValueError("times must be finite")
    return times, scalar


def _pvt(states, scalar, target, context=None):
    icrf = resolve_orekit_frame(SSB_ICRF)
    values = []
    for state in states:
        date = state.getDate()
        pv = state.getAbsPVA()
        values.append(
            TimeStampedPVCoordinates(
                date, pv.getPosition(date, icrf), pv.getVelocity(date, icrf)
            )
        )
    result = convert._pvt(values[0] if scalar else values)
    result.frame = SSB_ICRF
    if context is not None:
        result.aux = event._evstates(context, states[0] if scalar else states)
    return transform_pvt(result, target) if target != SSB_ICRF else result


def _output(pvt, output):
    if output == "pvt":
        return pvt
    if output == "et":
        series = _as_series(pvt)
        table = series.ephemeris(reftime=None)
        table.add_column(
            (series.time - series.time[0]).quantity_str, index=1, name="from epoch"
        )
        return table
    raise ValueError("output must be 'pvt' or 'et'")


def _prepare(initial, duration, env, events, state_type, options, output, reftime):
    options = _validate(env, events, state_type, options)
    events = _event_options(events)
    if output not in ("pvt", "et"):
        raise ValueError("output must be 'pvt' or 'et'")
    engine, start = _build(initial, env, options)
    span = atime.timesec(duration)
    if np.ndim(span) != 0 or not np.isfinite(span):
        raise ValueError("proptime must be a finite scalar duration")
    epoch = start.getDate()
    end = epoch.shiftedBy(float(span))
    context, logs = _configure_events(engine, start, events, span < 0, SSB_ICRF, env)
    harvester = jacobian._add_stm(engine) if events["stm"] else None
    if span:
        generator = engine.getEphemerisGenerator()
        final = engine.propagate(end)
        if abs(final.getDate().durationFrom(end)) > 1e-6 and not _stopped(logs):
            raise RuntimeError(
                "multibody propagation stopped before the requested time"
            )
        bounded = (generator.getGeneratedEphemeris()
                   if abs(final.getDate().durationFrom(epoch)) > 1e-6 else None)
    else:
        final, bounded = start, None
    actual_end = final.getDate()
    result = {
        "kind": "multibody",
        "epoch": epoch,
        "mindate": epoch if span >= 0 else actual_end,
        "maxdate": actual_end if span >= 0 else epoch,
        "frame": SSB_ICRF,
        "bodies": env.point_mass_bodies,
        "state_type": "osculating",
        "integrator_options": options,
        "initial_state": start,
        "pvt0": _pvt([start], True, SSB_ICRF, context),
        "event detectors": context["event detectors"],
        "final": {"state": final, "pvt": _pvt([final], True, SSB_ICRF, context)},
        "ephemeris": bounded,
    }
    if harvester is not None:
        result["final"]["stm"] = _derivatives(
            harvester, [final], True, epoch, SSB_ICRF
        ).stm
    result.update(_collect_events(context, logs, events, reftime, output))
    return result


def _evaluate(bounded, initial, times, epoch, low, high, output, frame, context,
              harvester=None):
    requested, scalar = _times(times, epoch)
    states = []
    for when in requested:
        date = convert._abstime_to_okad(when)
        if date.durationFrom(low) < -1e-6 or date.durationFrom(high) > 1e-6:
            raise ValueError("requested time is outside the ephemeris bounds")
        if abs(date.durationFrom(initial.getDate())) <= 1e-6:
            states.append(initial)
        else:
            states.append(bounded.propagate(date))
    pvt = _pvt(states, scalar, frame, context)
    derivatives = _derivatives(harvester, states, scalar, initial.getDate(), frame)
    return PropagationSample(_output(pvt, output), derivatives), pvt


def _prepared(generator, times, include_init, reftime, output, frame):
    epoch = convert._abstime_from_okad(generator["epoch"])
    reference = epoch if reftime == "epoch" else atime.abstime(reftime)
    if not reference.isscalar:
        raise ValueError("reftime must be scalar")
    requested, scalar = _times(times, reference)
    if include_init:
        requested = atime.time_concat(epoch, requested)
        scalar = False
    sample, _ = _evaluate(
        generator["ephemeris"],
        generator["initial_state"],
        requested[0] if scalar else requested,
        epoch,
        generator["mindate"],
        generator["maxdate"],
        output,
        SSB_ICRF if frame is None else frame,
        generator,
    )
    return sample.states


def _one_step(
    initial,
    times,
    include_init,
    reftime,
    output,
    env,
    events,
    state_type,
    options,
    mode,
    callback,
    frame,
):
    options = _validate(env, events, state_type, options)
    events = _event_options(events)
    if output not in ("pvt", "et"):
        raise ValueError("output must be 'pvt' or 'et'")
    target_frame = SSB_ICRF if frame is None else frame
    resolve_orekit_frame(target_frame)
    engine, start = _build(initial, env, options)
    epoch = convert._abstime_from_okad(start.getDate())
    reference = epoch if reftime == "epoch" else atime.abstime(reftime)
    if not reference.isscalar:
        raise ValueError("reftime must be scalar")
    requested, scalar = _times(times, reference)
    offsets = (requested - epoch).to_value(u.s)
    forward = np.all(offsets >= -1e-6) and np.all(np.diff(offsets) >= 0)
    backward = np.all(offsets <= 1e-6) and np.all(np.diff(offsets) <= 0)
    if not (forward or backward):
        raise ValueError(
            "multibody times must be monotonic and on one side of the epoch"
        )
    if include_init is None:
        include_init = not scalar
    if include_init and abs(offsets[0]) > 1e-6:
        requested = atime.time_concat(epoch, requested)
    scalar = scalar and not include_init
    context, logs = _configure_events(engine, start, events, not forward, target_frame, env)
    harvester = jacobian._add_stm(engine) if events["stm"] else None
    initial_pvt = _pvt([start], True, target_frame, context)
    final = start
    trajectory = None
    retained = []
    if mode == "ephemeris":
        end = convert._abstime_to_okad(requested[-1])
        if abs(end.durationFrom(start.getDate())) > 1e-6:
            generator = engine.getEphemerisGenerator()
            final = engine.propagate(end)
            if abs(final.getDate().durationFrom(end)) > 1e-6 and not _stopped(logs):
                raise RuntimeError(
                    "multibody propagation stopped before the requested time"
                )
            bounded = (generator.getGeneratedEphemeris()
                       if abs(final.getDate().durationFrom(start.getDate())) > 1e-6
                       else None)
        else:
            bounded = None
        actual_end = final.getDate()
        low = start.getDate() if forward else actual_end
        high = actual_end if forward else start.getDate()

        def evaluate(query, output="pvt"):
            return _evaluate(
                bounded, start, query, epoch, low, high, output, target_frame, context,
                harvester,
            )[0]

        trajectory = PropagationEphemeris(
            convert._abstime_from_okad(low),
            convert._abstime_from_okad(high),
            epoch,
            evaluate,
        )
        reached = [when for when in requested
                   if (convert._abstime_to_okad(when).durationFrom(actual_end) <= 1e-6
                       if forward else
                       convert._abstime_to_okad(when).durationFrom(actual_end) >= -1e-6)]
        if reached:
            sample, pvt = _evaluate(
                bounded, start, reached[0] if scalar else Time(reached), epoch,
                low, high, "pvt", target_frame, context, harvester,
            )
            sample_derivatives = sample.derivatives
        else:
            pvt = None
            sample_derivatives = None
    else:
        reached = []
        for when in requested:
            date = convert._abstime_to_okad(when)
            final = (
                start
                if abs(date.durationFrom(start.getDate())) <= 1e-6
                else engine.propagate(date)
            )
            reached_target = abs(final.getDate().durationFrom(date)) <= 1e-6
            if not reached_target and not _stopped(logs):
                raise RuntimeError(
                    "multibody propagation stopped before the requested time"
                )
            if reached_target:
                reached.append(when)
                if mode == "callback":
                    callback(
                        _output(_pvt([final], True, target_frame, context), output),
                        _derivatives(harvester, [final], True, start.getDate(), target_frame),
                    )
                else:
                    retained.append(final)
            if _stopped(logs):
                break
        pvt = _pvt(retained, scalar, target_frame, context) if retained else None
        sample_derivatives = (_derivatives(harvester, retained, scalar, start.getDate(), target_frame)
                              if retained else None)
    event_results = _collect_events(context, logs, events, reftime, output)
    return PropagationResult(
        states=_output(pvt, output) if pvt is not None else None,
        initial_state=initial_pvt,
        final_state=_pvt([final], True, target_frame, context),
        start_time=epoch,
        requested_end_time=requested[-1],
        termination_reason="altitude" if _stopped(logs) else "completed",
        unreached_times=requested[len(reached):],
        propagator="multibody",
        mode=mode,
        state_type="osculating",
        frame=target_frame,
        events=event_results,
        derivatives=sample_derivatives,
        final_derivatives=_derivatives(harvester, [final], True, start.getDate(), target_frame),
        trajectory=trajectory,
        _sample_pvt=pvt,
    )
