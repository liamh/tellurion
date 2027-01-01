"""The events between two satellites in the ``events`` argument to `propagate`:
``"closest approach"``, ``"line of sight"`` and ``"distance"``.

Each is a dictionary from names to the other satellite: the result of
propagating it with ``mode="ephemeris"``, or its orbit, which is then
propagated like the first one. ``_resolve`` replaces either with an Orekit
``PVCoordinatesProvider`` before the detectors are added.
"""

import math

import astropy.units as u
import numpy as np
from jpype import JImplements, JOverride

from tellurion.core import (
    ElementSetT,
    MeanElementSetT,
    PositionVelocityT,
    PropagationEphemeris,
    PropagationResult,
)
from tellurion.ork import ensure_orekit_initialized

from . import util

ensure_orekit_initialized()

from org.orekit.propagation.events import (
    FunctionalDetector,
    InterSatDirectViewDetector,
    RelativeDistanceDetector,
)

_approach_key = "closest approach"
_sight_key = "line of sight"
_distance_key = "distance"
_keys = (_approach_key, _sight_key, _distance_key)
_sight_states = "ny"  # no/yes
_distance_states = "ba"  # below/above, as for altitude

# Tolerance (s) in comparing the span of the other satellite's run with the
# first one's; Orekit interpolates a little past the end of a run
_SPAN_TOLERANCE = 1e-3
# Range rates (m/s) and distances (m) too small to tell from rounding.
# Without them, satellites that keep a constant distance, or the same orbit
# given twice, would have a false approach at every check.
_RATE_NOISE = 1e-8
_DISTANCE_NOISE = 1e-3
# Shortest intervals (s) between checks. Outside the distance limit, the
# intervals shrink to this only at the crossing itself.
_OUTSIDE_MIN_CHECK = 0.01
_MIN_CHECK = 1.0
# Allowance (m/s^2) for the difference between the satellites' accelerations
# other than from the Earth's point mass
_OTHER_ACCELERATION = 0.05


def _both(state, provider):
    """Position and velocity at ``state`` of both satellites, in its frame."""
    frame = state.getFrame()
    ours = state.getPVCoordinates()
    theirs = provider.getPVCoordinates(state.getDate(), frame)
    return ours, theirs


def _range_and_rate(ours, theirs):
    """Distance (m), its rate (m/s)."""
    position = theirs.getPosition().subtract(ours.getPosition())
    velocity = theirs.getVelocity().subtract(ours.getVelocity())
    distance = float(position.getNorm())
    rate = float(position.dotProduct(velocity)) / distance if distance else 0.0
    return distance, rate


@JImplements("java.util.function.ToDoubleFunction")
class _RangeRate:
    """The switching function of closest approach: rising through zero at a
    minimum of the distance.
    """

    def __init__(self, provider):
        self.provider = provider

    @JOverride
    def applyAsDouble(self, state):
        distance, rate = _range_and_rate(*_both(state, self.provider))
        if distance < _DISTANCE_NOISE or abs(rate) < _RATE_NOISE:
            return -1.0
        return rate


@JImplements("org.orekit.propagation.events.intervals.AdaptableInterval")
class _DistanceInterval:
    """How long until the distance could next cross ``limit`` (m).

    A fast encounter can last a second or less, so no fixed interval is both
    safe and affordable. In straight-line relative motion the distance never
    falls below its tangent line, so from outside the limit it can't be
    reached sooner than at the present range rate, less an allowance for the
    satellites' relative acceleration. From inside, the relative speed bounds
    how soon the distance can grow to the limit.
    """

    def __init__(self, provider, limit, mu):
        self.provider = provider
        self.limit = limit
        self.mu = mu

    @JOverride
    def currentInterval(self, state, is_forward):
        ours, theirs = _both(state, self.provider)
        distance, rate = _range_and_rate(ours, theirs)
        gap = distance - self.limit
        if gap > 0:
            closing = max(-rate if is_forward else rate, 0.0)
            least = _OUTSIDE_MIN_CHECK
        else:
            closing = float(theirs.getVelocity().subtract(ours.getVelocity()).getNorm())
            least = _MIN_CHECK
        acceleration = self._acceleration(ours, theirs)
        # Solves gap = closing*t + acceleration*t^2/2
        root = math.sqrt(closing**2 + 2.0 * acceleration * abs(gap))
        interval = 2.0 * abs(gap) / (closing + root) if gap else 0.0
        return min(max(interval, least), util._PAIR_MAX_CHECK)

    def _acceleration(self, ours, theirs):
        pulls = []
        for pv in (ours, theirs):
            position = pv.getPosition()
            pulls.append(position.scalarMultiply(self.mu / position.getNorm() ** 3))
        # Doubled, because it changes during the interval
        return 2.0 * float(pulls[0].subtract(pulls[1]).getNorm()) + _OTHER_ACCELERATION


@JImplements("org.orekit.propagation.events.intervals.AdaptableInterval")
class _SightInterval:
    """How long until the Earth could next start or stop blocking the view.

    The lowest point of the line between the satellites can't change height
    faster than the faster satellite moves; 10% is added for its speeding up.
    """

    def __init__(self, provider, earth):
        self.provider = provider
        self.detector = InterSatDirectViewDetector(earth, provider)

    @JOverride
    def currentInterval(self, state, is_forward):
        speed = max(
            float(pv.getVelocity().getNorm()) for pv in _both(state, self.provider)
        )
        interval = abs(float(self.detector.g(state))) / (1.1 * speed)
        return min(max(interval, _MIN_CHECK), util._PAIR_MAX_CHECK)


def _validate_other(other, label):
    """Check the other satellite's type; its span is checked in `_resolve`."""
    if isinstance(other, PropagationResult):
        if other.trajectory is None:
            raise ValueError(
                f"{label} needs the other satellite's whole trajectory; "
                "propagate it with mode='ephemeris'"
            )
        other = other.trajectory
    if isinstance(other, PropagationEphemeris):
        if other._provider is None:
            raise ValueError(
                f"{label} can't use this trajectory: it is from multibody "
                "propagation, was unpickled, or covers no time. Propagate the other "
                "satellite again with an Earth propagator and mode='ephemeris'"
            )
        return other
    if isinstance(other, (PositionVelocityT, ElementSetT, MeanElementSetT)):
        if not other.time.isscalar:
            raise ValueError(f"{label} needs one orbit, not a series; select one state")
        return other
    raise TypeError(
        f"{label} must be the other satellite's orbit, or its result from "
        f"tell.propagate with mode='ephemeris', not {type(other).__name__}"
    )


def _validate_named(value, key, validate_one):
    if value is None or value is False:
        return None
    if not isinstance(value, dict) or any(
        not isinstance(name, str) or not name for name in value
    ):
        example = "{'to': other, 'at': 100 * u.km}" if key == _distance_key else "other"
        raise ValueError(
            f"{key} must be a dictionary from names to satellites; "
            f"use events={{'{key}': {{'name': {example}}}}}"
        )
    return {name: validate_one(one, f"{key} {name!r}") for name, one in value.items()}


def _validate_plain(value, label):
    return {"to": _validate_other(value, label)}


def _validate_distance(value, label):
    valid = ("to", "at", "direction", "stop")
    if (
        not isinstance(value, dict)
        or not {"to", "at"} <= value.keys()
        or value.keys() - set(valid)
    ):
        raise ValueError(
            f"{label} requires 'to' and 'at'; valid options: "
            + ", ".join(repr(option) for option in valid)
        )
    at = value["at"]
    message = f"{label} 'at' must be a positive scalar length, such as 100 * u.km"
    if not isinstance(at, u.Quantity) or not at.isscalar:
        raise ValueError(message)
    try:
        meters = at.to_value(u.m)
    except (u.UnitConversionError, TypeError) as exc:
        raise ValueError(message) from exc
    if not np.isrealobj(meters) or not np.isfinite(meters) or meters <= 0:
        raise ValueError(message)
    direction, stop = util._crossing_options(value, label)
    return {
        "to": _validate_other(value["to"], label),
        "at": at,
        "direction": direction,
        "stop": stop,
    }


def _resolve(events, start, end, propagate):
    """Replace the other satellites in ``events`` with Orekit providers.

    ``start`` and ``end`` are the times of the run, in either order, which
    each satellite's trajectory must cover. ``propagate(orbit)`` returns the
    provider for one given as an orbit.
    """
    first, last = (start, end) if start <= end else (end, start)
    providers = {}
    resolved = {}
    for key in _keys:
        if not events[key]:
            continue
        resolved[key] = {}
        for name, options in events[key].items():
            other = options["to"]
            if id(other) not in providers:
                label = f"{key} {name!r}"
                if isinstance(other, PropagationEphemeris):
                    _check_span(other, first, last, label)
                    providers[id(other)] = other._provider
                else:
                    providers[id(other)] = propagate(other, label)
            resolved[key][name] = options | {"to": providers[id(other)]}
    return events | resolved


def _check_span(other, first, last, label):
    tolerance = _SPAN_TOLERANCE * u.s
    if other.start_time - first > tolerance or last - other.end_time > tolerance:
        raise ValueError(
            f"{label}: the other satellite's trajectory must cover the whole run, "
            f"{first.utc.iso} to {last.utc.iso} UTC; it covers "
            f"{other.start_time.utc.iso} to {other.end_time.utc.iso}"
        )


def _add_all(key, events, propagator, make):
    """Add the detector ``make(options)`` for each name."""
    if events[key] is None:
        return None
    detlogs = {}
    for name, options in events[key].items():
        detector = (
            make(options)
            .withThreshold(util._ORBIT_EVENT_THRESHOLD)
            .withHandler(
                util._crossing_handler(
                    options.get("direction", "both"), options.get("stop", False)
                )
            )
        )
        logger = util.EventsLogger()
        propagator.addEventDetector(logger.monitorDetector(detector))
        detlogs[name] = (detector, logger, options)
    return detlogs


def _add_approach(events, propagator, forceenv, log_altitude, backward):
    return _add_all(
        _approach_key,
        events,
        propagator,
        lambda options: (
            FunctionalDetector()
            .withFunction(_RangeRate(options["to"]))
            .withMaxCheck(util._PAIR_MAX_CHECK)
        ),
    )


def _add_sight(events, propagator, forceenv, log_altitude, backward):
    def make(options):
        earth = forceenv.body("earth")
        return InterSatDirectViewDetector(earth, options["to"]).withMaxCheck(
            _SightInterval(options["to"], earth)
        )

    return _add_all(_sight_key, events, propagator, make)


def _add_distance(events, propagator, forceenv, log_altitude, backward):
    def make(options):
        limit = float(options["at"].to_value(u.m))
        mu = float(forceenv.earth_mu.to_value(u.m**3 / u.s**2))
        return RelativeDistanceDetector(options["to"], limit).withMaxCheck(
            _DistanceInterval(options["to"], limit, mu)
        )

    return _add_all(_distance_key, events, propagator, make)


def _register(key, detlogs, generator):
    if detlogs:
        generator["event detectors"][key] = {
            name: detector for name, (detector, _, _) in detlogs.items()
        }


def _selected(event, options):
    return util._matches_direction(event.isIncreasing(), options["direction"])


def _post_all(key, detlogs, generator, reftime, output, table):
    if detlogs is None:
        return
    results = {}
    for name, (_, logger, options) in detlogs.items():
        pvt = table(name, logger, options, generator, reftime)
        results[name] = pvt if output == "pvt" or pvt is None else pvt.ephemeris()
    generator[key] = results


def _approach_table(name, logger, options, generator, reftime):
    def is_minimum(event):
        return event.isIncreasing()

    label = f"{name} {_approach_key} (km)"
    table = util._event_transition_table(
        [logger],
        label,
        None,
        reftime,
        generator.get("event output frame"),
        generator.get("event frame descriptor"),
        fixed_label="min",
        event_filter=is_minimum,
    )
    if table is not None:
        table.aux[label] = [
            _range_and_rate(*_both(event.getState(), options["to"]))[0] / 1e3
            for event in logger.getLoggedEvents()
            if is_minimum(event)
        ]
    return table


def _transition_table(key, states):
    def table(name, logger, options, generator, reftime):
        return util._event_transition_table(
            [logger],
            f"{name} {key}",
            states,
            reftime,
            generator.get("event output frame"),
            generator.get("event frame descriptor"),
            event_filter=lambda event: (
                "direction" not in options or _selected(event, options)
            ),
        )

    return table


def _labels(key, states, detectors, state):
    return [
        (f"{name} {key}", util._label_positive_count([detector.g(state)], states))
        for name, detector in (detectors or {}).items()
    ]


def _distance_stopped(detlogs):
    return any(
        options["stop"]
        and any(_selected(event, options) for event in logger.getLoggedEvents())
        for _, logger, options in (detlogs or {}).values()
    )


_approach_type = util._EventType(
    _approach_key,
    None,
    lambda value: _validate_named(value, _approach_key, _validate_plain),
    bool,
    _add_approach,
    lambda *args: None,
    lambda logs, events, generator, reftime, output: _post_all(
        _approach_key, logs, generator, reftime, output, _approach_table
    ),
    lambda *args: None,
    result_key=_approach_key,
)

_sight_type = util._EventType(
    _sight_key,
    None,
    lambda value: _validate_named(value, _sight_key, _validate_plain),
    bool,
    _add_sight,
    lambda logs, events, generator: _register(_sight_key, logs, generator),
    lambda logs, events, generator, reftime, output: _post_all(
        _sight_key,
        logs,
        generator,
        reftime,
        output,
        _transition_table(_sight_key, _sight_states),
    ),
    lambda detectors, state: _labels(_sight_key, _sight_states, detectors, state),
    result_key=_sight_key,
)

_distance_type = util._EventType(
    _distance_key,
    None,
    lambda value: _validate_named(value, _distance_key, _validate_distance),
    bool,
    _add_distance,
    lambda logs, events, generator: _register(_distance_key, logs, generator),
    lambda logs, events, generator, reftime, output: _post_all(
        _distance_key,
        logs,
        generator,
        reftime,
        output,
        _transition_table(_distance_key, _distance_states),
    ),
    lambda detectors, state: _labels(_distance_key, _distance_states, detectors, state),
    result_key=_distance_key,
    stopped=_distance_stopped,
    termination_reason=_distance_key,
)
