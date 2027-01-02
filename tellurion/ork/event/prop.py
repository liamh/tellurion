"""Add events to propagator and generate ephemeris"""

import astropy.units as u
import numpy as np
from jpype import JImplements, JOverride

from tellurion.ork import ensure_orekit_initialized

from . import (
    beta,
    by_eye,
    collision,
    condition,
    eclipse,
    latlon,
    pair,
    util,
    visibility,
)

ensure_orekit_initialized()

from org.hipparchus.ode.events import Action
from org.orekit.bodies import CelestialBodyFactory
from org.orekit.propagation import SpacecraftState
from org.orekit.propagation.events import (
    AltitudeDetector,
    ApsideDetector,
    EventDetectionSettings,
    EventsLogger,
    NodeDetector,
)
from org.orekit.propagation.events.handlers import StopOnIncreasing


def _event_options(events, default_altitude=None, bodies=None):
    """Validate an ``events`` dict and fill in missing entries.

    Legacy scalar ``"altitude"`` values configure the reentry limit. ``bodies``
    are the names of a multibody run's bodies, or None for an Earth orbit.
    """
    if events is None:
        events = {}
    if not isinstance(events, dict):
        raise TypeError(
            "events must be a dictionary; "
            "for example, use events={'eclipse': [True, True]}"
        )
    names = (*[kind.key for kind in _EVENT_TYPES], "stm")
    for key in events:
        if key not in names:
            raise ValueError(
                f"unsupported event option {key!r}; use "
                + ", ".join(repr(name) for name in names[:-1])
                + f", or {names[-1]!r}"
            )
    events = events.copy()
    if "altitude" in events and not isinstance(events["altitude"], dict):
        if "reentry" in events:
            raise ValueError("use only 'reentry' for the low-altitude stop")
        events["reentry"] = events.pop("altitude")
    options = {
        kind.key: kind.validate(
            events.get(
                kind.key,
                default_altitude if kind.use_default_altitude else kind.default,
            )
        )
        for kind in _EVENT_TYPES
    }
    if bodies is not None:
        limits = collision._validate(events.get(collision._key, True))
        options[collision._key] = collision._for_bodies(limits, bodies)
    elif options[collision._key] is not None:
        raise ValueError(
            "collision is only for multibody propagation; set the Earth's altitude "
            "limit with events={'reentry': 125 * u.km}"
        )
    options["stm"] = bool(events.get("stm"))
    return options


def _validate_reentry(altitude):
    if altitude is False:
        altitude = None
    if altitude is not None:
        if not isinstance(altitude, u.Quantity) or not altitude.isscalar:
            raise ValueError(
                "reentry must be a scalar length quantity; "
                "use events={'reentry': 125 * u.km} or set reentry to None "
                "to turn off the limit"
            )
        try:
            value = altitude.to_value(u.m)
        except u.UnitConversionError as exc:
            raise ValueError(
                "reentry must be a scalar length quantity; "
                "use events={'reentry': 125 * u.km} or set reentry to None "
                "to turn off the limit"
            ) from exc
        if not np.isrealobj(value) or not np.isfinite(value) or value < 0:
            raise ValueError(
                "reentry must be finite and nonnegative; "
                "use events={'reentry': 125 * u.km} or set reentry to None "
                "to turn off the limit"
            )
    return altitude


def _validate_crossing(options):
    if options is None:
        return None
    valid = {"at", "direction", "stop"}
    if not isinstance(options, dict) or "at" not in options or options.keys() - valid:
        raise ValueError(
            "altitude crossing requires 'at'; valid options: 'at', 'direction', 'stop'"
        )
    at = options["at"]
    message = "altitude 'at' must be a finite scalar length"
    if not isinstance(at, u.Quantity) or not at.isscalar:
        raise ValueError(message)
    try:
        value = at.to_value(u.m)
    except (ValueError, u.UnitConversionError, TypeError) as exc:
        raise ValueError(message) from exc
    if not np.isrealobj(value) or not np.isfinite(value):
        raise ValueError(message)
    direction, stop = util._crossing_options(options, "altitude")
    return {"at": at, "direction": direction, "stop": stop}


def _validate_orbit_event(value, key):
    if value is None or value is False:
        return None
    if value is True:
        value = {}
    option = "which" if key == "apsis" else "direction"
    if not isinstance(value, dict) or value.keys() - {option, "stop"}:
        raise ValueError(f"{key} valid options: '{option}', 'stop'")
    if key == "apsis":
        which = value.get("which", "both")
        if not isinstance(which, str) or which not in ("perigee", "apogee", "both"):
            raise ValueError("apsis which must be 'perigee', 'apogee', or 'both'")
        direction = {"perigee": "up", "apogee": "down", "both": "both"}[which]
        options = {"direction": direction, "stop": value.get("stop", False)}
    else:
        options = value
    direction, stop = util._crossing_options(options, key)
    return {"direction": direction, "stop": stop}


@JImplements("org.orekit.propagation.events.handlers.EventHandler")
class _ApsisHandler:
    def __init__(self, direction, stop):
        self.direction = direction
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
        selected = util._matches_direction(increasing, self.direction)
        if self.stop and selected and util._has_nonsingular_apsis(state):
            return Action.STOP
        return Action.CONTINUE


def _orbit_event_detector(key, forceenv, handler):
    if key == "apsis":
        settings = EventDetectionSettings(
            util._ORBIT_EVENT_MAX_CHECK,
            util._ORBIT_EVENT_THRESHOLD,
            100,
        )
        detector = ApsideDetector(settings, handler)
    else:
        detector = NodeDetector(forceenv.earth.getBodyFrame())
    return (
        detector.withMaxCheck(util._ORBIT_EVENT_MAX_CHECK)
        .withThreshold(util._ORBIT_EVENT_THRESHOLD)
        .withHandler(handler)
    )


def _add_orbit_event(key, events, propagator, forceenv):
    options = events[key]
    if options is None:
        return None
    make_handler = _ApsisHandler if key == "apsis" else util._crossing_handler
    handler = make_handler(options["direction"], options["stop"])
    detector = _orbit_event_detector(key, forceenv, handler)
    logger = EventsLogger()
    propagator.addEventDetector(logger.monitorDetector(detector))
    return detector, logger, options


def _selected(key, options, state, increasing):
    """Whether an event at ``state`` is one of those ``options`` ask for."""
    return util._matches_direction(increasing, options["direction"]) and (
        key != "apsis" or util._has_nonsingular_apsis(state)
    )


def _orbit_event_matches(event, key, options):
    return _selected(key, options, event.getState(), event.isIncreasing())


def _post_orbit_event(key, detlogs, generator, reftime, output):
    if detlogs:
        table = util._event_transition_table(
            [detlogs[1]],
            key,
            "sn" if key == "node" else "ba",
            reftime,
            generator.get("event output frame"),
            generator.get("event frame descriptor"),
            event_filter=lambda ev: _orbit_event_matches(ev, key, detlogs[2]),
        )
        if table is not None and key == "apsis":
            table.aux[key] = np.where(table.aux[key] == "ba", "perigee", "apogee")
        generator[key] = (
            table if output == "pvt" or table is None else table.ephemeris()
        )


def _orbit_event_type(key):
    return util._EventType(
        key,
        None,
        lambda value: _validate_orbit_event(value, key),
        lambda value: value is not None,
        lambda events, prop, env, log, backward: _add_orbit_event(
            key, events, prop, env
        ),
        lambda logs, events, generator: (
            generator["event detectors"].update({key: logs[0]})
            if logs and key == "node"
            else None
        ),
        lambda logs, events, generator, reftime, output: _post_orbit_event(
            key, logs, generator, reftime, output
        ),
        lambda detector, state: (
            ("node", "n" if detector.g(state) > 0 else "s")
            if key == "node" and detector is not None
            else ()
        ),
        result_key=key,
        stopped=lambda logs: bool(
            logs
            and logs[2]["stop"]
            and any(
                _orbit_event_matches(ev, key, logs[2])
                for ev in logs[1].getLoggedEvents()
            )
        ),
        termination_reason=key,
    )


def _check_initial_altitude(events, state, earth):
    """Raise if ``state`` (osculating) is already below the altitude limit.

    The limit stops propagation on crossing it; a run that starts below it
    would not stop, so it is refused instead.
    """
    if events["reentry"] is None:
        return
    detector = AltitudeDetector(float(events["reentry"].to_value(u.m)), earth)
    if detector.g(state) < 0:
        raise ValueError(
            f"initial state is below the reentry threshold of {events['reentry']}; "
            "choose a lower limit or use events={'reentry': None}"
        )


@JImplements("org.orekit.propagation.events.intervals.AdaptableInterval")
class _AltitudeInterval:
    """How long to wait before checking the altitude limit again.

    The altitude can only reach the limit near the perigee, and the
    altitude above the ellipsoid is never less than the perigee radius less
    the equatorial radius. While that perigee altitude, from the osculating
    orbit, is more than ``_ALTITUDE_NEAR_MARGIN`` above the limit, the limit
    is checked about once an orbit; within the margin, or on an open orbit,
    every ``_ALTITUDE_MAX_CHECK``. Perturbations move the perigee far less
    than the margin in an orbit while it is that high.

    A check is cheap for most propagators but not for DSST, which computes
    its short-period terms for each one: checking every minute made up 90 to
    95% of a 30-day DSST run (#119).

    Multibody states have no orbit about the Earth, so the time the spacecraft
    would need to fall to the limit sets the interval. The limit is nowhere
    farther from the center than at the equator.
    """

    def __init__(self, limit, equatorial_radius):
        self.limit = limit
        self.equatorial_radius = equatorial_radius
        earth = CelestialBodyFactory.getEarth()
        self.multibody = util._ApproachInterval(
            earth, equatorial_radius + limit, float(earth.getGM())
        )

    @JOverride
    def currentInterval(self, state, is_forward):
        if not state.isOrbitDefined():
            return self.multibody.currentInterval(state, is_forward)
        orbit = state.getOrbit()
        eccentricity = orbit.getE()
        if eccentricity >= 1.0:
            return util._ALTITUDE_MAX_CHECK
        perigee = orbit.getA() * (1.0 - eccentricity) - self.equatorial_radius
        if perigee - self.limit < util._ALTITUDE_NEAR_MARGIN:
            return util._ALTITUDE_MAX_CHECK
        return max(util._ALTITUDE_MAX_CHECK, orbit.getKeplerianPeriod())


def _add_reentry(events, propagator, forceenv, log_altitude, backward):
    altitude_logger = None
    if events["reentry"] is not None:
        limit = float(events["reentry"].si.value)
        altitude = AltitudeDetector(limit, forceenv.earth)
        altitude = altitude.withMaxCheck(
            _AltitudeInterval(limit, forceenv.earth.getEquatorialRadius())
        )
        if backward:
            altitude = altitude.withHandler(StopOnIncreasing())
        altitude_logger = EventsLogger() if log_altitude else None
        propagator.addEventDetector(
            altitude_logger.monitorDetector(altitude) if altitude_logger else altitude
        )
    return altitude_logger


def _crossing_detector(options, forceenv, handler):
    detector = AltitudeDetector(float(options["at"].to_value(u.m)), forceenv.earth)
    return detector.withMaxCheck(util._ALTITUDE_MAX_CHECK).withHandler(handler)


def _add_crossing(events, propagator, forceenv, log_altitude, backward):
    options = events["altitude"]
    if options is None:
        return None
    detector = _crossing_detector(
        options,
        forceenv,
        util._crossing_handler(options["direction"], options["stop"]),
    )
    logger = EventsLogger()
    propagator.addEventDetector(logger.monitorDetector(detector))
    return detector, logger, options


def _register_crossing(detlogs, events, generator):
    if detlogs:
        generator["event detectors"]["altitude"] = detlogs[0]


def _crossing_label(detector, state):
    if detector is not None:
        return "altitude", "a" if detector.g(state) > 0 else "b"
    return ()


def _crossing_stopped(detlogs):
    if not detlogs or not detlogs[2]["stop"]:
        return False
    return any(
        util._matches_direction(event.isIncreasing(), detlogs[2]["direction"])
        for event in detlogs[1].getLoggedEvents()
    )


def _post_table(loggers, key, generator, reftime, output, event_filter=None):
    pvt = util._event_transition_table(
        loggers,
        key,
        "ba",
        reftime,
        generator.get("event output frame"),
        generator.get("event frame descriptor"),
        event_filter=event_filter,
    )
    return pvt if output == "pvt" or pvt is None else pvt.ephemeris()


def _post_crossing(detlogs, events, generator, reftime, output):
    if detlogs:
        direction = detlogs[2]["direction"]
        generator["altitude"] = _post_table(
            [detlogs[1]],
            "altitude",
            generator,
            reftime,
            output,
            lambda ev: util._matches_direction(ev.isIncreasing(), direction),
        )


def _post_reentry(logger, events, generator, reftime, output):
    if logger and logger.getLoggedEvents():
        generator["reentry"] = _post_table(
            [logger], "reentry", generator, reftime, output
        )


def _nothing(*args):
    return None


_EVENT_TYPES = (
    util._EventType(
        "reentry",
        None,
        _validate_reentry,
        lambda value: value is not None,
        _add_reentry,
        _nothing,
        _post_reentry,
        _nothing,
        result_key="reentry",
        stopped=lambda logger: bool(logger and logger.getLoggedEvents()),
        termination_reason="reentry",
        use_default_altitude=True,
    ),
    collision._event_type,
    util._EventType(
        "altitude",
        None,
        _validate_crossing,
        lambda value: value is not None,
        _add_crossing,
        _register_crossing,
        _post_crossing,
        _crossing_label,
        result_key="altitude",
        stopped=_crossing_stopped,
        termination_reason="altitude",
    ),
    _orbit_event_type("apsis"),
    _orbit_event_type("node"),
    *latlon._event_types,
    beta._event_type,
    eclipse._event_type,
    eclipse._moon_event_type,
    visibility._event_type,
    visibility._max_event_type,
    by_eye._event_type,
    condition._event_type,
    pair._approach_type,
    pair._sight_type,
    pair._distance_type,
)


def _add_pre(events, propagator, forceenv, log_altitude=False, backward=False):
    """Add detectors and loggers for all events."""
    return {
        kind.key: kind.add(events, propagator, forceenv, log_altitude, backward)
        for kind in _EVENT_TYPES
    }


def _add_post(detlogs, events, generator, reftime, output):
    """Generate the event transition tables and add them to `generator`."""
    for kind in _EVENT_TYPES:
        kind.post(detlogs[kind.key], events, generator, reftime, output)
    return generator


def _register_detectors(detlogs, events, generator):
    """Make detectors available for labeling states before propagation ends."""
    for kind in _EVENT_TYPES:
        kind.register(detlogs[kind.key], events, generator)


def _samples_passes(events, mode):
    """Whether to add samples in passes; raise if ``mode`` doesn't support it."""
    if events["visibility"]["sample every"] is None:
        return False
    if mode not in ("direct", "ephemeris"):
        raise ValueError(
            f"visibility 'sample every' is not supported by {mode!r}; use "
            "tell.propagate with mode='direct' or 'ephemeris'"
        )
    return bool(events["visibility"]["stations"])


def _with_pass_times(requested, count, detlogs, events, epoch, final):
    return visibility._with_pass_times(
        requested, count, detlogs["visibility"], events, epoch, final
    )


_MANEUVER_CONDITION = "maneuver"


def _trigger_options(at):
    """Check the event in a maneuver's ``at``; return its key and options."""
    ((key, options),) = at.items()
    if key == "altitude" and not isinstance(options, dict):
        raise ValueError(
            "a maneuver at an altitude needs a dictionary with 'at', such as "
            "at={'altitude': {'at': 500 * u.km}}"
        )
    if key == "condition":
        checked = _event_options({key: {_MANEUVER_CONDITION: options}})[key]
        return key, checked[_MANEUVER_CONDITION]
    return key, _event_options({key: options})[key]


def _trigger_detector(key, options, forceenv, handler):
    """The detector of the event that starts a maneuver."""
    if key == "altitude":
        return _crossing_detector(options, forceenv, handler)
    if key == "condition":
        return condition._detector(_MANEUVER_CONDITION, options, handler)
    return _orbit_event_detector(key, forceenv, handler)


def _event_results(generator):
    return {
        kind.result_key: generator[kind.result_key]
        for kind in _EVENT_TYPES
        if kind.result_key is not None and kind.result_key in generator
    }


def _termination_reason(detlogs):
    if detlogs is not None:
        for kind in _EVENT_TYPES:
            if kind.stopped is not None and kind.stopped(detlogs[kind.key]):
                return kind.termination_reason
    return None


# Replaces _ephemeris: generates the event states without converting the pvt
def _evstates(generator, spacecraft_states):
    """Create the aux dictionary with event states: for each event, a list
    with one label per state, which `PositionBase.aux` stores as an array
    (or as one label for a single state). A state without a label for an
    event gets an empty string.
    """
    if type(spacecraft_states) is SpacecraftState:
        spacecraft_states = [spacecraft_states]

    def labels(event):
        if not event:
            return {}
        return dict(event) if type(event) is list else {event[0]: event[1]}

    ed = generator["event detectors"]
    per_state = []
    for ss in spacecraft_states:
        state = {}
        for kind in _EVENT_TYPES:
            state.update(labels(kind.label(ed.get(kind.key), ss)))
        per_state.append(state)
    keys = dict.fromkeys(key for state in per_state for key in state)
    return {key: [state.get(key, "") for state in per_state] for key in keys}
