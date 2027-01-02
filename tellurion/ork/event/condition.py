"""The ``"condition"`` entry in the ``events`` argument to `propagate`.

A dictionary from names to conditions written in Python. Each condition is a
function, or a dictionary with the function under ``"when"`` and the options
``"direction"``, ``"stop"`` and ``"check every"``.

The function is called with the osculating state, a `PositionVelocityT` in the
propagation frame. It returns True or False, or a number or quantity that
counts as true while it is positive.
"""

import astropy.units as u
import numpy as np
from jpype import JImplements, JOverride

from tellurion.core.frame import FrameDescriptor
from tellurion.ork import convert, ensure_orekit_initialized

from . import util

ensure_orekit_initialized()

from org.orekit.propagation.events import FunctionalDetector

_key = "condition"
_states = "ny"  # no/yes
# The same as ork.multibody.SSB_ICRF, which can't be imported here: that module
# imports the events
_MULTIBODY_FRAME = FrameDescriptor("Solar System Barycenter", "ICRF")

# How far ahead (s) to look to tell whether a value of zero stays zero
_ZERO_SHIFT = util._ORBIT_EVENT_THRESHOLD


def _user_state(state):
    """The state to give a function that the user wrote."""
    frame = None if state.isOrbitDefined() else _MULTIBODY_FRAME
    return convert._pvt(state, frame=frame)


@JImplements("java.util.function.ToDoubleFunction")
class _Condition:
    """The switching function: the user's function, as a signed number."""

    def __init__(self, name, function):
        self.name = name
        self.function = function

    @JOverride
    def applyAsDouble(self, state):
        value = self._evaluate(state)
        # Zero isn't positive, so it counts as false. But Orekit looks past a
        # zero in steps of half the threshold until the value changes, which
        # takes practically forever if it stays zero, as z does on an
        # equatorial orbit. Give a value that stays zero the sign of false,
        # and leave a zero on the way through to Orekit.
        if value == 0.0 and self._evaluate(state.shiftedBy(_ZERO_SHIFT)) == 0.0:
            return -1.0
        return value

    def _evaluate(self, state):
        """The user's answer at ``state``, as a number; 1 and -1 for booleans."""
        value = self.function(_user_state(state))
        number = value.value if isinstance(value, u.Quantity) else value
        if np.ndim(number) == 0:
            if isinstance(number, (bool, np.bool_)) or (
                isinstance(number, np.ndarray) and number.dtype == bool
            ):
                return 1.0 if number else -1.0
            if np.issubdtype(np.asarray(number).dtype, np.number) and np.isrealobj(
                number
            ):
                number = float(number)
                if np.isnan(number):
                    raise ValueError(f"condition {self.name!r} returned NaN")
                return number
        raise TypeError(
            f"condition {self.name!r} must return True or False, or one real "
            f"number or quantity; it returned {value!r}"
        )


def _validate_one(name, value):
    label = f"{_key} {name!r}"
    options = value if isinstance(value, dict) else {"when": value}
    valid = ("when", "direction", "stop", "check every")
    if "when" not in options or options.keys() - set(valid):
        raise ValueError(
            f"{label} requires 'when'; valid options: "
            + ", ".join(repr(option) for option in valid)
        )
    if not callable(options["when"]):
        raise ValueError(
            f"{label} must be a function that takes a state, "
            "such as lambda state: state.position_vector[2] > 0 * u.km"
        )
    interval = util._validate_interval(
        options.get("check every", util._CONDITION_MAX_CHECK * u.s),
        f"{label} 'check every'",
    )
    direction, stop = util._crossing_options(options, label)
    return {
        "when": options["when"],
        "direction": direction,
        "stop": stop,
        "check every": interval,
    }


def _validate(value):
    if value is None or value is False:
        return None
    if not isinstance(value, dict) or any(
        not isinstance(name, str) or not name for name in value
    ):
        raise ValueError(
            f"{_key} must be a dictionary from names to functions; "
            f"use events={{'{_key}': {{'name': function}}}}"
        )
    return {name: _validate_one(name, one) for name, one in value.items()}


def _detector(name, options, handler):
    return (
        FunctionalDetector()
        .withFunction(_Condition(name, options["when"]))
        .withMaxCheck(float(options["check every"].to_value(u.s)))
        .withThreshold(util._ORBIT_EVENT_THRESHOLD)
        .withHandler(handler)
    )


def _add(events, propagator, forceenv, log_altitude, backward):
    if events[_key] is None:
        return None
    detlogs = {}
    for name, options in events[_key].items():
        detector = _detector(
            name,
            options,
            util._crossing_handler(options["direction"], options["stop"]),
        )
        logger = util.EventsLogger()
        propagator.addEventDetector(logger.monitorDetector(detector))
        detlogs[name] = (detector, logger, options)
    return detlogs


def _register(detlogs, events, generator):
    if detlogs:
        generator["event detectors"][_key] = {
            name: detector for name, (detector, _, _) in detlogs.items()
        }


def _selected(event, options):
    return util._matches_direction(event.isIncreasing(), options["direction"])


def _post(detlogs, events, generator, reftime, output):
    if detlogs is None:
        return
    results = {}
    for name, (_, logger, options) in detlogs.items():
        table = util._event_transition_table(
            [logger],
            f"{name} {_key}",
            _states,
            reftime,
            generator.get("event output frame"),
            generator.get("event frame descriptor"),
            event_filter=lambda event, options=options: _selected(event, options),
        )
        results[name] = table if output == "pvt" or table is None else table.ephemeris()
    generator[_key] = results


def _label(detectors, state):
    return [
        (f"{name} {_key}", util._label_positive_count([detector.g(state)], _states))
        for name, detector in (detectors or {}).items()
    ]


def _stopped(detlogs):
    return any(
        options["stop"]
        and any(_selected(event, options) for event in logger.getLoggedEvents())
        for _, logger, options in (detlogs or {}).values()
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
