"""Add events to propagator and generate ephemeris"""

import astropy.units as u
import numpy as np
from jpype import JImplements, JOverride

from tellurion.core.geog import Station
from tellurion.ork import ensure_orekit_initialized

from . import eclipse, util, visibility

ensure_orekit_initialized()

from org.orekit.propagation import SpacecraftState
from org.orekit.propagation.events import AltitudeDetector, EventsLogger
from org.orekit.propagation.events.handlers import StopOnIncreasing


def _event_options(events, default_altitude=None):
    """Validate an ``events`` dict and fill in missing entries.

    A missing ``"altitude"`` takes ``default_altitude``; ``None`` or
    ``False`` turns the altitude limit off. Missing ``"eclipse"`` and
    ``"visibility"`` mean none, and a missing ``"stm"`` means False.
    """
    if events is None:
        events = {}
    if not isinstance(events, dict):
        raise TypeError(
            "events must be a dictionary; "
            "for example, use events={'eclipse': [True, True]}"
        )
    for key in events:
        if key not in ("altitude", "eclipse", "visibility", "stm"):
            raise ValueError(
                f"unsupported event option {key!r}; use 'altitude', 'eclipse', "
                "'visibility', or 'stm'"
            )
    altitude = events.get("altitude", default_altitude)
    if altitude is False:
        altitude = None
    if altitude is not None:
        if not isinstance(altitude, u.Quantity) or not altitude.isscalar:
            raise ValueError(
                "altitude must be a scalar length quantity; "
                "use events={'altitude': 125 * u.km} or set altitude to None "
                "to turn off the limit"
            )
        try:
            value = altitude.to_value(u.m)
        except u.UnitConversionError as exc:
            raise ValueError(
                "altitude must be a scalar length quantity; "
                "use events={'altitude': 125 * u.km} or set altitude to None "
                "to turn off the limit"
            ) from exc
        if not np.isfinite(value) or value < 0:
            raise ValueError(
                "altitude must be finite and nonnegative; "
                "use events={'altitude': 125 * u.km} or set altitude to None "
                "to turn off the limit"
            )
    eclipse_flags = events.get("eclipse", [])
    if eclipse_flags is None or eclipse_flags is False:
        eclipse_flags = []
    if not isinstance(eclipse_flags, (list, tuple)) or (
        len(eclipse_flags) not in (0, 2)
        or any(not isinstance(value, (bool, np.bool_)) for value in eclipse_flags)
    ):
        raise ValueError(
            "eclipse must be empty or a pair of booleans; "
            "for example, use events={'eclipse': [True, True]}"
        )
    stations = events.get("visibility", [])
    if stations is None or stations is False:
        stations = []
    if not isinstance(stations, (list, tuple)):
        raise ValueError(
            "visibility must be a sequence of tell.Station objects; "
            "use events={'visibility': [station]}"
        )
    if any(not isinstance(station, Station) for station in stations):
        raise ValueError(
            "visibility entries must be tell.Station objects; "
            "use events={'visibility': [station]}"
        )
    names = [station.name for station in stations]
    if len(set(names)) != len(names):
        raise ValueError(
            "visibility observer names must be unique; "
            "give each station a different name"
        )
    return {
        "altitude": altitude,
        "eclipse": list(eclipse_flags),
        "visibility": list(stations),
        "stm": bool(events.get("stm")),
    }


def _check_initial_altitude(events, state, earth):
    """Raise if ``state`` (osculating) is already below the altitude limit.

    The limit stops propagation on crossing it; a run that starts below it
    would not stop, so it is refused instead.
    """
    if events["altitude"] is None:
        return
    detector = AltitudeDetector(float(events["altitude"].to_value(u.m)), earth)
    if detector.g(state) < 0:
        raise ValueError(
            f"initial state is below the altitude threshold of {events['altitude']}; "
            "set events['altitude'] to None to propagate without a limit"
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


def _add_pre(events, propagator, forceenv, log_altitude=False, backward=False):
    """Add detectors and loggers for all events."""
    altitude_logger = None
    if events["altitude"] is not None:
        limit = float(events["altitude"].si.value)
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
    # Make the detectors and loggers
    return {
        "eclipse": eclipse._mkdetlog(events, propagator, forceenv),
        "visibility": visibility._mkdetlog(events, propagator, forceenv),
        "altitude": altitude_logger,
    }


def _add_post(detlogs, events, generator, reftime, output):
    """Generate the event transition tables and add them to `generator`."""
    eclipse._gentrans(detlogs["eclipse"], generator, reftime, output)
    visibility._gentrans(detlogs["visibility"], events, generator, reftime, output)
    return generator


def _register_detectors(detlogs, events, generator):
    """Make detectors available for labeling states before propagation ends."""
    if detlogs["eclipse"]:
        generator["event detectors"]["eclipse"] = detlogs["eclipse"][0]
    generator["event detectors"]["visibility"] = {
        station.name: detector
        for station, (detector, _) in zip(
            events["visibility"], detlogs["visibility"], strict=True
        )
    }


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
    per_state = [
        labels(eclipse._statechar(ed.get(eclipse._column_label), ss))
        | labels(visibility._statechar(ed.get(visibility._column_label), ss))
        for ss in spacecraft_states
    ]
    keys = dict.fromkeys(key for state in per_state for key in state)
    return {key: [state.get(key, "") for state in per_state] for key in keys}
