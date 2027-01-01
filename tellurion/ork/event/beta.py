"""The ``"beta angle"`` entry in the ``events`` argument to `propagate`.

It is a dictionary with the angle under ``"at"`` and the options
``"direction"`` and ``"stop"``. The beta angle is between the Sun's direction
and the plane of the osculating orbit, positive when the Sun is on the side of
the orbit's angular momentum.

The switching function rises with the beta angle; that of Orekit's
``BetaAngleDetector`` falls.
"""

import math

import astropy.units as u
import numpy as np
from jpype import JImplements, JOverride

from tellurion.ork import ensure_orekit_initialized

from . import util

ensure_orekit_initialized()

from org.orekit.propagation.events import BetaAngleDetector, FunctionalDetector

_key = "beta angle"
_states = "ba"  # below/above, as for altitude


@JImplements("java.util.function.ToDoubleFunction")
class _Margin:
    """Beta angle less ``limit`` (rad)."""

    def __init__(self, sun, limit):
        self.sun = sun
        self.limit = limit

    @JOverride
    def applyAsDouble(self, state):
        beta = BetaAngleDetector.calculateBetaAngle(state, self.sun, util._GCRF)
        return float(beta) - self.limit


def _validate(value):
    if value is None or value is False:
        return None
    valid = ("at", "direction", "stop")
    if not isinstance(value, dict) or "at" not in value or value.keys() - set(valid):
        raise ValueError(
            f"{_key} requires 'at'; valid options: "
            + ", ".join(repr(option) for option in valid)
        )
    message = (
        f"{_key} 'at' must be one angle between -90 and 90 degrees, such as 60 * u.deg"
    )
    try:
        angle = np.asarray(u.Quantity(value["at"]).to_value(u.rad))
    except (u.UnitConversionError, TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    if angle.shape or not np.isrealobj(angle) or not abs(angle) < math.pi / 2:
        raise ValueError(message)
    direction, stop = util._crossing_options(value, _key)
    return {"at": float(angle), "direction": direction, "stop": stop}


def _add(events, propagator, forceenv, log_altitude, backward):
    options = events[_key]
    if options is None:
        return None
    detector = (
        FunctionalDetector()
        .withFunction(_Margin(forceenv.sun, options["at"]))
        .withMaxCheck(util._ORBIT_EVENT_MAX_CHECK)
        .withThreshold(util._ORBIT_EVENT_THRESHOLD)
        .withHandler(util._crossing_handler(options["direction"], options["stop"]))
    )
    logger = util.EventsLogger()
    propagator.addEventDetector(logger.monitorDetector(detector))
    return detector, logger, options


def _register(detlogs, events, generator):
    if detlogs:
        generator["event detectors"][_key] = detlogs[0]


def _selected(event, options):
    return util._matches_direction(event.isIncreasing(), options["direction"])


def _post(detlogs, events, generator, reftime, output):
    if detlogs is None:
        return
    _, logger, options = detlogs
    table = util._event_transition_table(
        [logger],
        _key,
        _states,
        reftime,
        generator.get("event output frame"),
        generator.get("event frame descriptor"),
        event_filter=lambda event: _selected(event, options),
    )
    generator[_key] = table if output == "pvt" or table is None else table.ephemeris()


def _label(detector, state):
    if detector is None:
        return ()
    return _key, util._label_positive_count([detector.g(state)], _states)


def _stopped(detlogs):
    return bool(
        detlogs
        and detlogs[2]["stop"]
        and any(_selected(event, detlogs[2]) for event in detlogs[1].getLoggedEvents())
    )


_event_type = util._EventType(
    _key,
    None,
    _validate,
    bool,
    _add,
    _register,
    _post,
    _label,
    result_key=_key,
    stopped=_stopped,
    termination_reason=_key,
)
