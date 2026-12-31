"""Add events to propagator and generate ephemeris"""

import astropy.units as u
import numpy as np
from jpype import JImplements, JOverride

from tellurion.core.propagation import _as_series
from tellurion.ork import ensure_orekit_initialized

from . import eclipse, util, visibility

ensure_orekit_initialized()

from org.orekit.propagation import SpacecraftState
from org.orekit.propagation.events import AltitudeDetector, EventsLogger
from org.orekit.propagation.events.handlers import (
    ContinueOnEvent,
    StopOnDecreasing,
    StopOnEvent,
    StopOnIncreasing,
)


def _event_options(events, default_altitude=None):
    """Validate an ``events`` dict and fill in missing entries.

    Legacy scalar ``"altitude"`` values configure the reentry limit.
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
        if not np.isfinite(value) or value < 0:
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
    if not np.isfinite(value):
        raise ValueError(message)
    direction, stop = util._crossing_options(options, "altitude")
    return {"at": at, "direction": direction, "stop": stop}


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
            "use events={'reentry': 125 * u.km} or set reentry to None"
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
    """

    def __init__(self, limit, equatorial_radius):
        self.limit = limit
        self.equatorial_radius = equatorial_radius

    @JOverride
    def currentInterval(self, state, is_forward):
        # Multibody states have no orbit about the Earth
        if not state.isOrbitDefined():
            return util._ALTITUDE_MAX_CHECK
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


def _add_crossing(events, propagator, forceenv, log_altitude, backward):
    options = events["altitude"]
    if options is None:
        return None
    detector = AltitudeDetector(float(options["at"].to_value(u.m)), forceenv.earth)
    detector = detector.withMaxCheck(util._ALTITUDE_MAX_CHECK)
    direction, stop = options["direction"], options["stop"]
    handler = (
        ContinueOnEvent()
        if not stop
        else StopOnIncreasing()
        if direction == "up"
        else StopOnDecreasing()
        if direction == "down"
        else StopOnEvent()
    )
    detector = detector.withHandler(handler)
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


def _matches_direction(event, direction):
    return direction == "both" or event.isIncreasing() == (direction == "up")


def _crossing_stopped(detlogs):
    if not detlogs or not detlogs[2]["stop"]:
        return False
    return any(
        _matches_direction(event, detlogs[2]["direction"])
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


def _post_crossing(detlogs, events, generator, reftime, output, reentry_logger=None):
    if detlogs:
        direction = detlogs[2]["direction"]
        event_filter = lambda ev: _matches_direction(ev, direction)
        pvt = _post_table(
            [detlogs[1]], "altitude", generator, reftime, "pvt", event_filter
        )
        if (
            reentry_logger
            and reentry_logger.getLoggedEvents()
            and events["reentry"] == detlogs[2]["at"]
        ):
            stop = reentry_logger.getLoggedEvents()[-1]
            if not any(
                abs(ev.getState().getDate().durationFrom(stop.getState().getDate()))
                < 1e-6
                for ev in detlogs[1].getLoggedEvents()
            ):
                simultaneous = _post_table(
                    [reentry_logger],
                    "altitude",
                    generator,
                    reftime,
                    "pvt",
                    event_filter,
                )
                if simultaneous is not None:
                    pvt = (
                        simultaneous
                        if pvt is None
                        else _as_series(pvt.merge([simultaneous]))
                    )
        generator["altitude"] = (
            pvt if output == "pvt" or pvt is None else pvt.ephemeris()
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
    eclipse._event_type,
    visibility._event_type,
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
        if kind.key == "altitude":
            kind.post(
                detlogs[kind.key],
                events,
                generator,
                reftime,
                output,
                detlogs["reentry"],
            )
        else:
            kind.post(detlogs[kind.key], events, generator, reftime, output)
    return generator


def _register_detectors(detlogs, events, generator):
    """Make detectors available for labeling states before propagation ends."""
    for kind in _EVENT_TYPES:
        kind.register(detlogs[kind.key], events, generator)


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
