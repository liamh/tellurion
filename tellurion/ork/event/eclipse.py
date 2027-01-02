"""The ``"eclipse"`` and ``"moon eclipse"`` entries in the ``events`` argument
to `propagate`.

Each is a list of two booleans, for whether to detect umbra and penumbra, or
True for both. ``"eclipse"`` is the Earth's shadow, with its transitions under
``"sun transition"``, and ``"moon eclipse"`` is the Moon covering the Sun.
Samples get a column with the key as its name that shows the sunlight state
(``u``: umbra, ``p``: penumbra, ``s``: full sun).
"""

import math

import numpy as np
from jpype import JImplements, JOverride

from tellurion.ork import ensure_orekit_initialized

from . import util

ensure_orekit_initialized()

from org.orekit.bodies import CelestialBodyFactory
from org.orekit.propagation.events import EclipseDetector
from org.orekit.utils import Constants

_SUN_STATES = "ups"  # Umbra, penumbra, sun
_MIN_CHECK = 1.0  # shortest interval (s) between checks of the Moon


@JImplements("org.orekit.propagation.events.intervals.AdaptableInterval")
class _MoonInterval:
    """How long until the Moon could next start or stop covering the Sun.

    Seen from a low orbit, the Moon's shadow passes in seconds to minutes, so
    a fixed interval could miss it. The switching function is the angle left
    between the edges of the discs. The Moon's edge can't move faster across
    the sky than the relative speed over the distance to the edge, so the
    angle gives the soonest time. The speed has an allowance for its change.
    """

    def __init__(self, detector, radius):
        self.detector = detector
        self.radius = radius
        self.moon = CelestialBodyFactory.getMoon()

    @JOverride
    def currentInterval(self, state, is_forward):
        longest = util._MOON_ECLIPSE_MAX_CHECK
        ours = state.getPVCoordinates(util._GCRF)
        moon = self.moon.getPVCoordinates(state.getDate(), util._GCRF)
        earth_distance = float(ours.getPosition().getNorm())
        moon_distance = float(moon.getPosition().subtract(ours.getPosition()).getNorm())
        speed = float(moon.getVelocity().subtract(ours.getVelocity()).getNorm())
        speed += longest * (
            Constants.EIGEN5C_EARTH_MU / earth_distance**2
            + Constants.JPL_SSD_MOON_GM / moon_distance**2
        )
        edge = math.sqrt(max(moon_distance**2 - self.radius**2, 0.0))
        angle = abs(float(self.detector.g(state)))
        # Solves angle = speed * t / (edge - speed * t), as the edge may near
        interval = angle / (1.0 + angle) * edge / speed
        return min(max(interval, _MIN_CHECK), longest)


def _validate(value, key):
    if value is None or value is False:
        value = []
    elif value is True:
        value = [True, True]
    if not isinstance(value, (list, tuple)) or (
        len(value) not in (0, 2)
        or any(not isinstance(flag, (bool, np.bool_)) for flag in value)
    ):
        raise ValueError(
            f"{key} must be empty, True or a pair of booleans; "
            f"for example, use events={{'{key}': [True, True]}}"
        )
    return list(value)


def _add(key, occluder, events, propagator, forceenv):
    """Detectors and loggers for umbra and penumbra, None if not requested."""
    if not any(events[key]):
        return None
    detectors = []
    loggers = []
    for wanted, umbra in zip(events[key], (True, False), strict=True):
        detector = logger = None
        if wanted:
            body = forceenv.body(occluder)
            detector = EclipseDetector(forceenv.sun, forceenv.sun_radius.si.value, body)
            detector = detector.withUmbra() if umbra else detector.withPenumbra()
            detector = detector.withMaxCheck(
                _MoonInterval(detector, float(body.getEquatorialRadius()))
                if occluder == "moon"
                else util._ECLIPSE_MAX_CHECK
            )
            logger = util._make_evdet(propagator, detector)
        detectors.append(detector)
        loggers.append(logger)
    return detectors, loggers


def _sun_states(umbra_penumbra):
    """The labels that can occur, given which of the two are detected."""
    umbra, penumbra = umbra_penumbra
    if umbra and penumbra:
        return _SUN_STATES
    return "us" if umbra else "ps"


def _register(key, detlogs, generator):
    if detlogs:
        generator["event detectors"][key] = detlogs[0]


def _post(key, result_key, detlogs, generator, reftime, output):
    if detlogs is None:
        return
    table = util._event_transition_table(
        detlogs[1],
        key,
        _sun_states(detlogs[1]),
        reftime,
        generator.get("event output frame"),
        generator.get("event frame descriptor"),
    )
    generator[result_key] = (
        table if output == "pvt" or table is None else table.ephemeris()
    )


def _label(key, detectors, state):
    # The switching functions are negative in shadow:
    # https://www.orekit.org/static/apidocs/org/orekit/propagation/events/EclipseDetector.html
    if not detectors:
        return ()
    values = [None if one is None else one.g(state) for one in detectors]
    return key, util._label_positive_count(values, _sun_states(detectors))


def _make_type(key, occluder, result_key):
    return util._EventType(
        key,
        [],
        lambda value: _validate(value, key),
        any,
        lambda events, prop, env, log, backward: _add(key, occluder, events, prop, env),
        lambda logs, events, generator: _register(key, logs, generator),
        lambda logs, events, generator, reftime, output: _post(
            key, result_key, logs, generator, reftime, output
        ),
        lambda detectors, state: _label(key, detectors, state),
        result_key=result_key,
    )


_event_type = _make_type("eclipse", "earth", "sun transition")
_moon_event_type = _make_type("moon eclipse", "moon", "moon eclipse")
