"""The ``"latitude"`` and ``"longitude"`` entries in the ``events`` argument to
`propagate`.

Each is a dictionary with an angle under ``"at"``, for crossings of it, or two
under ``"between"``, for entering and leaving a range, and the options
``"direction"`` and ``"stop"``.

The switching functions are Tellurion's own. Orekit's longitude detectors use
the longitude itself, which jumps near the poles, and its crossing detector
doesn't report whether a crossing is eastward.
"""

import math

import astropy.units as u
import numpy as np
from jpype import JImplements, JOverride

from tellurion.ork import ensure_orekit_initialized

from . import util

ensure_orekit_initialized()

from org.hipparchus.ode.events import Action
from org.orekit.propagation.events import FunctionalDetector

_keys = ("latitude", "longitude")
# Direction names for entering and leaving a range, as for a crossing
_RANGE_DIRECTIONS = {"in": "up", "out": "down", "both": "both"}
# Labels below and above one value, or outside and inside a range
_AT_STATES = {"latitude": "sn", "longitude": "we"}
_RANGE_STATES = "ny"  # no/yes
_MIN_CHECK = 1.0  # shortest interval (s) between checks


def _body_position(state, earth):
    """Position (m) in the Earth-fixed frame."""
    position = state.getPosition(earth.getBodyFrame())
    return float(position.getX()), float(position.getY()), float(position.getZ())


class _Latitude:
    """Geodetic latitude above ``low`` and below ``high`` (rad).

    The value is the margin in radians. A limit at a pole is never crossed,
    so it is left out.
    """

    def __init__(self, earth, low, high=None):
        self.earth = earth
        self.low = None if low <= -math.pi / 2 else low
        self.high = None if high is None or high >= math.pi / 2 else high

    def margin(self, state):
        point = self.earth.transform(
            state.getPosition(), state.getFrame(), state.getDate()
        )
        latitude = float(point.getLatitude())
        margins = []
        if self.low is not None:
            margins.append(latitude - self.low)
        if self.high is not None:
            margins.append(self.high - latitude)
        return min(margins)

    def distance(self, margin, radius):
        return margin * radius

    def counts(self, state):
        return True


class _Longitude:
    """Longitude east of ``low`` and west of ``high`` (rad).

    The value is the distance in meters from the plane of the meridian, which
    is smooth even over a pole. That plane also holds the opposite meridian,
    180 degrees away: `counts` rejects its crossings.
    """

    def __init__(self, earth, low, high=None):
        self.earth = earth
        self.low = low
        self.high = high

    @staticmethod
    def _east(x, y, longitude):
        return y * math.cos(longitude) - x * math.sin(longitude)

    def margin(self, state):
        x, y, _ = _body_position(state, self.earth)
        east = self._east(x, y, self.low)
        if self.high is None:
            return east
        west = -self._east(x, y, self.high)
        width = (self.high - self.low) % (2 * math.pi)
        return min(east, west) if width <= math.pi else max(east, west)

    def distance(self, margin, radius):
        return margin

    def counts(self, state):
        if self.high is not None:
            return True
        x, y, _ = _body_position(state, self.earth)
        return x * math.cos(self.low) + y * math.sin(self.low) > 0


@JImplements("java.util.function.ToDoubleFunction")
class _Margin:
    def __init__(self, region):
        self.region = region

    @JOverride
    def applyAsDouble(self, state):
        return self.region.margin(state)


@JImplements("org.orekit.propagation.events.intervals.AdaptableInterval")
class _Interval:
    """How long until a limit could next be crossed.

    A low orbit crosses a range of a few degrees in less than a minute, so a
    fixed interval could miss it. The distance to the limit, over the speed
    relative to the Earth with an allowance for its change, is the soonest.
    """

    def __init__(self, region, earth, mu):
        self.region = region
        self.earth = earth
        self.mu = mu

    @JOverride
    def currentInterval(self, state, is_forward):
        fixed = state.getPVCoordinates(self.earth.getBodyFrame())
        radius = float(fixed.getPosition().getNorm())
        speed = float(fixed.getVelocity().getNorm())
        longest = util._LATLON_MAX_CHECK
        speed = 1.1 * speed + 0.5 * longest * self.mu / radius**2
        gap = abs(self.region.distance(self.region.margin(state), radius))
        return min(max(gap / speed, _MIN_CHECK), longest)


@JImplements("org.orekit.propagation.events.handlers.EventHandler")
class _Handler:
    """Stop at a selected event, if asked to."""

    def __init__(self, selected, stop):
        self.selected = selected
        self.stop = stop

    @JOverride
    def init(self, state, target, detector):
        pass

    @JOverride
    def finish(self, state, detector):
        pass

    @JOverride
    def resetState(self, detector, state):
        return state

    @JOverride
    def eventOccurred(self, state, detector, increasing):
        if self.stop and self.selected(state, increasing):
            return Action.STOP
        return Action.CONTINUE


def _angles(value, count, message):
    """``value`` in radians, as a list of ``count`` finite real numbers."""
    try:
        radians = np.asarray(u.Quantity(value).to_value(u.rad))
    except (u.UnitConversionError, TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    shape = () if count == 1 else (count,)
    if (
        radians.shape != shape
        or not np.isrealobj(radians)
        or not np.all(np.isfinite(radians))
    ):
        raise ValueError(message)
    return [float(angle) for angle in np.atleast_1d(radians)]


def _validate(value, key):
    if value is None or value is False:
        return None
    valid = ("at", "between", "direction", "stop")
    if (
        not isinstance(value, dict)
        or value.keys() - set(valid)
        or ("at" in value) == ("between" in value)
    ):
        raise ValueError(
            f"{key} requires either 'at' or 'between'; valid options: "
            + ", ".join(repr(option) for option in valid)
        )
    options = dict(value)
    if "at" in value:
        limits = _angles(
            value["at"], 1, f"{key} 'at' must be one angle, such as 20 * u.deg"
        )
    else:
        limits = _angles(
            value["between"],
            2,
            f"{key} 'between' must be two angles, such as [-10, 30] * u.deg",
        )
        direction = value.get("direction", "both")
        if not isinstance(direction, str) or direction not in _RANGE_DIRECTIONS:
            raise ValueError(
                f"{key} direction with 'between' must be 'in', 'out', or 'both'"
            )
        options["direction"] = _RANGE_DIRECTIONS[direction]
    direction, stop = util._crossing_options(options, key)
    _check_limits(key, limits)
    return {"limits": limits, "direction": direction, "stop": stop}


def _check_limits(key, limits):
    pole = math.pi / 2
    if key == "longitude":
        if max(abs(limit) for limit in limits) > 2 * math.pi:
            raise ValueError("longitude must be from -360 to 360 degrees")
        if len(limits) == 2 and math.isclose(
            math.remainder(limits[1] - limits[0], 2 * math.pi), 0, abs_tol=1e-12
        ):
            raise ValueError(
                "longitude 'between' must be two different meridians; the range "
                "runs eastward from the first to the second"
            )
    elif len(limits) == 1:
        if abs(limits[0]) >= pole:
            raise ValueError("latitude 'at' must be between -90 and 90 degrees")
    elif not -pole <= limits[0] < limits[1] <= pole or limits == [-pole, pole]:
        raise ValueError(
            "latitude 'between' must be a southern and then a northern limit, "
            "from -90 to 90 degrees and not both poles"
        )


def _add(key, events, propagator, forceenv):
    options = events[key]
    if options is None:
        return None
    earth = forceenv.body("earth")
    region = (_Latitude if key == "latitude" else _Longitude)(earth, *options["limits"])

    def selected(state, increasing):
        return util._matches_direction(
            increasing, options["direction"]
        ) and region.counts(state)

    mu = float(forceenv.earth_mu.to_value(u.m**3 / u.s**2))
    detector = (
        FunctionalDetector()
        .withFunction(_Margin(region))
        .withMaxCheck(_Interval(region, earth, mu))
        .withThreshold(util._ORBIT_EVENT_THRESHOLD)
        .withHandler(_Handler(selected, options["stop"]))
    )
    logger = util.EventsLogger()
    propagator.addEventDetector(logger.monitorDetector(detector))
    return (
        detector,
        logger,
        options,
        lambda event: selected(event.getState(), event.isIncreasing()),
    )


def _states(key, options):
    return _AT_STATES[key] if len(options["limits"]) == 1 else _RANGE_STATES


def _register(key, detlogs, generator):
    # East or west of one meridian means nothing between crossings
    if detlogs and not (key == "longitude" and len(detlogs[2]["limits"]) == 1):
        detector, _, options, _ = detlogs
        generator["event detectors"][key] = detector, _states(key, options)


def _post(key, detlogs, generator, reftime, output):
    if detlogs is None:
        return
    _, logger, options, selected = detlogs
    table = util._event_transition_table(
        [logger],
        key,
        _states(key, options),
        reftime,
        generator.get("event output frame"),
        generator.get("event frame descriptor"),
        event_filter=selected,
    )
    generator[key] = table if output == "pvt" or table is None else table.ephemeris()


def _label(key, registered, state):
    if registered is None:
        return ()
    detector, states = registered
    return key, util._label_positive_count([detector.g(state)], states)


def _stopped(detlogs):
    return bool(
        detlogs
        and detlogs[2]["stop"]
        and any(detlogs[3](event) for event in detlogs[1].getLoggedEvents())
    )


def _event_type(key):
    return util._EventType(
        key,
        None,
        lambda value: _validate(value, key),
        bool,
        lambda events, prop, env, log, backward: _add(key, events, prop, env),
        lambda logs, events, generator: _register(key, logs, generator),
        lambda logs, events, generator, reftime, output: _post(
            key, logs, generator, reftime, output
        ),
        lambda registered, state: _label(key, registered, state),
        result_key=key,
        stopped=_stopped,
        termination_reason=key,
    )


_event_types = tuple(_event_type(key) for key in _keys)
