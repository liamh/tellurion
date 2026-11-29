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
from org.orekit.utils import AbsolutePVCoordinates, TimeStampedPVCoordinates

import tellurion.astro.time as atime
from tellurion.core import (
    FrameDescriptor,
    MultibodyIntegratorOptions,
    PositionVelocityT,
    PropagationEphemeris,
    PropagationResult,
    PropagationSample,
)
from tellurion.core.propagation import _as_series
from tellurion.ork import convert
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
    if events is not None:
        if not isinstance(events, dict):
            raise TypeError("events must be a dictionary")
        for key, value in events.items():
            if key not in ("altitude", "eclipse", "visibility", "stm"):
                raise ValueError(f"unsupported multibody event option {key!r}")
            if (
                value is not None
                and value is not False
                and not (isinstance(value, (list, tuple)) and not any(value))
            ):
                raise ValueError("multibody events and derivatives are not supported")
    if options is None:
        return MultibodyIntegratorOptions()
    if not isinstance(options, MultibodyIntegratorOptions):
        raise TypeError("multibody requires MultibodyIntegratorOptions")
    return options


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


def _pvt(states, scalar, target):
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


def _prepare(initial, duration, env, events, state_type, options, output):
    options = _validate(env, events, state_type, options)
    if output not in ("pvt", "et"):
        raise ValueError("output must be 'pvt' or 'et'")
    engine, start = _build(initial, env, options)
    span = atime.timesec(duration)
    if np.ndim(span) != 0 or not np.isfinite(span):
        raise ValueError("proptime must be a finite scalar duration")
    epoch = start.getDate()
    end = epoch.shiftedBy(float(span))
    if span:
        generator = engine.getEphemerisGenerator()
        final = engine.propagate(end)
        if abs(final.getDate().durationFrom(end)) > 1e-6:
            raise RuntimeError(
                "multibody propagation stopped before the requested time"
            )
        bounded = generator.getGeneratedEphemeris()
    else:
        final, bounded = start, None
    return {
        "kind": "multibody",
        "epoch": epoch,
        "mindate": epoch if span >= 0 else end,
        "maxdate": end if span >= 0 else epoch,
        "frame": SSB_ICRF,
        "bodies": env.point_mass_bodies,
        "state_type": "osculating",
        "integrator_options": options,
        "initial_state": start,
        "pvt0": _pvt([start], True, SSB_ICRF),
        "event detectors": {},
        "final": {"state": final, "pvt": _pvt([final], True, SSB_ICRF)},
        "ephemeris": bounded,
    }


def _evaluate(bounded, initial, times, epoch, low, high, output, frame):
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
    pvt = _pvt(states, scalar, frame)
    return PropagationSample(_output(pvt, output), None), pvt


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
    initial_pvt = _pvt([start], True, target_frame)
    final = start
    trajectory = None
    retained = []
    if mode == "ephemeris":
        end = convert._abstime_to_okad(requested[-1])
        if abs(end.durationFrom(start.getDate())) > 1e-6:
            generator = engine.getEphemerisGenerator()
            final = engine.propagate(end)
            if abs(final.getDate().durationFrom(end)) > 1e-6:
                raise RuntimeError(
                    "multibody propagation stopped before the requested time"
                )
            bounded = generator.getGeneratedEphemeris()
        else:
            bounded = None
        low = start.getDate() if forward else end
        high = end if forward else start.getDate()

        def evaluate(query, output="pvt"):
            return _evaluate(
                bounded, start, query, epoch, low, high, output, target_frame
            )[0]

        trajectory = PropagationEphemeris(
            convert._abstime_from_okad(low),
            convert._abstime_from_okad(high),
            epoch,
            evaluate,
        )
        _, pvt = _evaluate(
            bounded,
            start,
            requested[0] if scalar else requested,
            epoch,
            low,
            high,
            "pvt",
            target_frame,
        )
    else:
        for when in requested:
            date = convert._abstime_to_okad(when)
            final = (
                start
                if abs(date.durationFrom(start.getDate())) <= 1e-6
                else engine.propagate(date)
            )
            if abs(final.getDate().durationFrom(date)) > 1e-6:
                raise RuntimeError(
                    "multibody propagation stopped before the requested time"
                )
            if mode == "callback":
                callback(_output(_pvt([final], True, target_frame), output), None)
            else:
                retained.append(final)
        pvt = _pvt(retained, scalar, target_frame) if retained else None
    return PropagationResult(
        states=_output(pvt, output) if pvt is not None else None,
        initial_state=initial_pvt,
        final_state=_pvt([final], True, target_frame),
        start_time=epoch,
        requested_end_time=requested[-1],
        termination_reason="completed",
        unreached_times=requested[0:0],
        propagator="multibody",
        mode=mode,
        state_type="osculating",
        frame=target_frame,
        events={},
        derivatives=None,
        final_derivatives=None,
        trajectory=trajectory,
        _sample_pvt=pvt,
    )
