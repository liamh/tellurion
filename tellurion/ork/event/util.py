"""Common utility functions to be called by various specific events"""

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass

import astropy.units as u
import numpy as np
from jpype import JImplements, JOverride

from tellurion.core.propagation import _as_series
from tellurion.ork import convert, ensure_orekit_initialized

ensure_orekit_initialized()

from org.orekit.frames import FramesFactory
from org.orekit.propagation.events import EventsLogger
from org.orekit.propagation.events.handlers import (
    ContinueOnEvent,
    StopOnDecreasing,
    StopOnEvent,
    StopOnIncreasing,
)
from org.orekit.utils import Constants, TimeStampedPVCoordinates

# Largest intervals (s) between checks of an event's switching function.
# Orekit's default, 600 s, lets a state shorter than that (a LEO pass at a
# high minimum elevation lasts a minute or two) fall between two checks and
# go undetected. A state shorter than the interval may still be missed.
# Visibility needs a short interval; eclipses and dips below the altitude
# limit last minutes, and a short interval is costly for DSST, whose
# switching-function evaluations are expensive.
_VISIBILITY_MAX_CHECK = 10.0
_ECLIPSE_MAX_CHECK = 60.0
_ALTITUDE_MAX_CHECK = 60.0
_MAX_ELEVATION_MAX_CHECK = 60.0
_ORBIT_EVENT_MAX_CHECK = 300.0
_CONDITION_MAX_CHECK = 60.0
# Latitude and longitude; shortened near a limit (see event.latlon)
_LATLON_MAX_CHECK = 60.0
# Events between satellites; some shorten it (see event.pair)
_PAIR_MAX_CHECK = 60.0
# The Moon covering the Sun; shortened when it is near it (see event.eclipse)
_MOON_ECLIPSE_MAX_CHECK = 600.0
# Orekit's event threshold is a time in seconds.  1e-6 s keeps Earth node
# crossings near the equator and ApsideDetector roots accurate without
# making the 300 s maximum check interval materially looser.
_ORBIT_EVENT_THRESHOLD = 1e-6
# Keplerian roundoff can report hundreds of apsides for circular orbits,
# while J2 can produce real osculating eccentricities up to about 1e-3.
# Below 1e-10 the detector's eccentricity is treated as numerical circularity.
_CIRCULAR_ECCENTRICITY_LIMIT = 1e-10
# The altitude limit is checked every _ALTITUDE_MAX_CHECK only while the
# osculating perigee is within this margin of the limit, and otherwise about
# once an orbit (see event.prop._AltitudeInterval).
_ALTITUDE_NEAR_MARGIN = 100e3

# Shortest and longest intervals (s) between checks of the distance to a body
_APPROACH_MIN_CHECK = 1.0
_APPROACH_MAX_CHECK = 86400.0

_GCRF = FramesFactory.getGCRF()
# For bounds on speed, not for forces (m^3/s^2)
_EARTH_MU = Constants.WGS84_EARTH_MU


@JImplements("org.orekit.propagation.events.intervals.AdaptableInterval")
class _ApproachInterval:
    """How long until a multibody state could reach ``radius`` (m) from a body.

    Falling to that distance, the spacecraft is fastest on reaching it, with
    the speed that conserves its two-body energy about the body. The distance
    left over that speed is the soonest time; half of it allows for the pull
    of the other bodies.
    """

    def __init__(self, body, radius, mu):
        self.body = body
        self.radius = radius
        self.mu = mu

    @JOverride
    def currentInterval(self, state, is_forward):
        date = state.getDate()
        frame = state.getFrame()
        ours = state.getAbsPVA()
        body = self.body.getPVCoordinates(date, frame)
        distance = float(state.getPosition().distance(body.getPosition()))
        speed = float(ours.getVelocity(date, frame).distance(body.getVelocity()))
        fastest = math.sqrt(
            speed**2 + 2 * self.mu * abs(1 / self.radius - 1 / max(distance, 1.0))
        )
        interval = 0.5 * abs(distance - self.radius) / max(fastest, 1.0)
        return min(max(interval, _APPROACH_MIN_CHECK), _APPROACH_MAX_CHECK)


@dataclass(frozen=True)
class _EventType:
    """Callbacks for one event option.

    ``add`` returns the detectors/loggers; ``register`` exposes detectors for
    ``label``; and ``post`` adds any transition result to the generator.
    ``stopped`` recognizes a logged stop, not merely a logged crossing.
    """

    key: str
    default: object
    validate: Callable
    enabled: Callable
    add: Callable
    register: Callable
    post: Callable
    label: Callable
    result_key: str | None = None
    stopped: Callable | None = None
    termination_reason: str | None = None
    use_default_altitude: bool = False


def _make_evdet(propagator, detector, continue_prop=True, wrap=None):
    """Set the handler, optionally wrap the detector, and add a logged detector."""
    logger = EventsLogger()
    handler = ContinueOnEvent() if continue_prop else StopOnEvent()
    handled = detector.withHandler(handler)
    if wrap is not None:
        handled = wrap(handled)
    loggeddet = logger.monitorDetector(handled)
    propagator.addEventDetector(loggeddet)
    return logger


def _validate_interval(value, name):
    """Check that ``value`` is a positive scalar time, and return it."""
    message = f"{name} must be a positive scalar time, such as 60 * u.s"
    if not isinstance(value, u.Quantity) or not value.isscalar:
        raise ValueError(message)
    try:
        seconds = value.to_value(u.s)
    except (u.UnitConversionError, TypeError) as exc:
        raise ValueError(message) from exc
    if not np.isrealobj(seconds) or not np.isfinite(seconds) or seconds <= 0:
        raise ValueError(message)
    return value


def _crossing_options(options, name):
    """Validate the common direction and stopping options for a crossing."""
    direction = options.get("direction", "both")
    stop = options.get("stop", False)
    if not isinstance(direction, str) or direction not in ("up", "down", "both"):
        raise ValueError(f"{name} direction must be 'up', 'down', or 'both'")
    if not isinstance(stop, (bool, np.bool_)):
        raise ValueError(f"{name} stop must be True or False")
    return direction, bool(stop)


def _matches_direction(increasing, direction):
    return direction == "both" or increasing == (direction == "up")


def _has_nonsingular_apsis(state):
    """Whether an osculating orbit is eccentric enough for a real apsis."""
    if not state.isOrbitDefined():
        return False
    return state.getOrbit().getE() >= _CIRCULAR_ECCENTRICITY_LIMIT


def _crossing_handler(direction, stop):
    if not stop:
        return ContinueOnEvent()
    if direction == "up":
        return StopOnIncreasing()
    if direction == "down":
        return StopOnDecreasing()
    return StopOnEvent()


def _event_transition_table(
    loggers,
    column_label,
    state_labels,
    reftime="epoch",
    output_frame=None,
    frame_descriptor=None,
    fixed_label=None,
    event_filter=None,
):
    """Create an event PVT; ``fixed_label`` overrides increasing/decreasing labels."""

    def transition_pairs(string):
        """Create a list of successive state transitions of a list of
        pairs [up, down] of two-character state transitions from the
        single-character state designation,

         transition_pairs('ups')
         [['up', 'pu'], ['ps', 'sp']]
        """
        sp = [a + b for a, b in itertools.pairwise(string)]
        return [[pr, pr[::-1]] for pr in sp]

    def _pvt_from_logger(logger, column_label, inc_dec_labels):
        """Create a PVT including columns having two-character
        transition label made from two one-character state labels
        """
        loggedevents = logger.getLoggedEvents()
        if event_filter is not None:
            loggedevents = [ev for ev in loggedevents if event_filter(ev)]
        if loggedevents:
            states = [ev.getState() for ev in loggedevents]
            if output_frame is not None:
                states = [
                    state.getPVCoordinates(output_frame)
                    if state.isOrbitDefined()
                    else TimeStampedPVCoordinates(
                        state.getDate(),
                        state.getAbsPVA().getPosition(state.getDate(), output_frame),
                        state.getAbsPVA().getVelocity(state.getDate(), output_frame),
                    )
                    for state in states
                ]
            pvt = convert._pvt(states)
            if frame_descriptor is not None:
                pvt.frame = frame_descriptor
            pvt.aux = {
                column_label: [
                    fixed_label
                    if fixed_label is not None
                    else inc_dec_labels[0]
                    if ev.isIncreasing()
                    else inc_dec_labels[1]
                    for ev in loggedevents
                ]
            }
            return pvt

    # Absent loggers (e.g. umbra when only penumbra is detected) have no
    # transition pair in `state_labels`; drop them before pairing.
    loggers = [lg for lg in (loggers or []) if lg is not None]
    if loggers:
        pvtlist = []
        trprs = (
            [None] * len(loggers)
            if fixed_label is not None
            else transition_pairs(state_labels)
        )
        for lg, idl in zip(loggers, trprs, strict=True):
            pvtl = _pvt_from_logger(lg, column_label, idl)
            if pvtl is not None:
                pvtlist.append(pvtl)
        if pvtlist:
            return _as_series(pvtlist[0].merge(pvtlist[1:]))


def _label_positive_count(detectors, labels):
    """The event label for the number of detectors with a positive value."""
    return labels[sum(1 for x in detectors if x is not None and x > 0.0)]


def _station_callbacks(key, labels):
    """The ``register``, ``post`` and ``label`` callbacks for a state that each
    station has, from a dictionary of (detector, logger) by station name.
    """

    def register(detlogs, events, generator):
        if detlogs:
            generator["event detectors"][key] = {
                name: detector for name, (detector, _) in detlogs.items()
            }

    def post(detlogs, events, generator, reftime, output):
        if detlogs is None:
            return
        results = {}
        for name, (_, logger) in detlogs.items():
            table = _event_transition_table(
                [logger],
                f"{name} {key}",
                labels,
                reftime,
                generator.get("event output frame"),
                generator.get("event frame descriptor"),
            )
            results[name] = (
                table if output == "pvt" or table is None else table.ephemeris()
            )
        generator[key] = results

    def label(detectors, state):
        return [
            (f"{name} {key}", _label_positive_count([detector.g(state)], labels))
            for name, detector in (detectors or {}).items()
        ]

    return register, post, label
