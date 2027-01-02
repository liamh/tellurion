"""The ``"collision"`` entry in the ``events`` argument to `propagate`.

It stops a multibody run where the spacecraft reaches a body's surface, or an
altitude above it: True for every body's surface, or a dictionary from body
names to altitudes. The Earth is left out: its limit is ``"reentry"``.
"""

import astropy.units as u
import numpy as np
from jpype import JImplements, JOverride

from tellurion.ork import ensure_orekit_initialized

from . import util

ensure_orekit_initialized()

from org.orekit.bodies import CelestialBodyFactory
from org.orekit.propagation.events import FunctionalDetector
from org.orekit.propagation.events.handlers import StopOnDecreasing, StopOnIncreasing

_key = "collision"

# Equatorial radii (km) recommended by the International Astronomical Union's
# Working Group on Cartographic Coordinates and Rotational Elements: Archinal
# et al. (2018), Celest. Mech. Dyn. Astron. 130:22,
# https://doi.org/10.1007/s10569-017-9805-5
_RADII = {
    "Sun": 695700.0,
    "Mercury": 2440.53,
    "Venus": 6051.8,
    "Moon": 1737.4,
    "Mars": 3396.19,
    "Jupiter": 71492.0,
    "Saturn": 60268.0,
    "Uranus": 25559.0,
    "Neptune": 24764.0,
    "Pluto": 1188.3,
}
# A start this far (m) below a limit is taken to be on it, because positions
# relative to the solar system's barycenter are rounded
_ROUNDING = 1e-2


@JImplements("java.util.function.ToDoubleFunction")
class _Height:
    """Distance (m) above the limit, a sphere of ``radius`` (m)."""

    def __init__(self, body, radius):
        self.body = body
        self.radius = radius

    @JOverride
    def applyAsDouble(self, state):
        frame = state.getFrame()
        center = self.body.getPosition(state.getDate(), frame)
        return float(state.getPosition().distance(center)) - self.radius


def _validate(value):
    """Altitudes (m) by body name; `_for_bodies` fills in the other bodies."""
    if value is None or value is False:
        return None
    if value is True:
        return {}
    if not isinstance(value, dict) or any(not isinstance(name, str) for name in value):
        raise ValueError(
            f"{_key} must be True, False or a dictionary from bodies to altitudes, "
            f"such as events={{'{_key}': {{'Moon': 50 * u.km}}}}"
        )
    return {name: _validate_altitude(name, one) for name, one in value.items()}


def _validate_altitude(name, altitude):
    if altitude is None or altitude is False:
        return None
    message = (
        f"{_key} {name!r} must be a finite nonnegative altitude, such as 50 * u.km, "
        "or None for no limit"
    )
    if not isinstance(altitude, u.Quantity) or not altitude.isscalar:
        raise ValueError(message)
    try:
        meters = altitude.to_value(u.m)
    except (u.UnitConversionError, TypeError) as exc:
        raise ValueError(message) from exc
    if not np.isrealobj(meters) or not np.isfinite(meters) or meters < 0:
        raise ValueError(message)
    return float(meters)


def _for_bodies(altitudes, bodies):
    """The limits by body, as radii (m), for the ``bodies`` of a run."""
    if altitudes is None:
        return None
    present = {name.casefold() for name in bodies}
    limits = {
        name: radius * 1e3
        for name, radius in _RADII.items()
        if name.casefold() in present
    }
    names = {name.casefold(): name for name in limits}
    for name, altitude in altitudes.items():
        if name.strip().casefold() == "earth":
            raise ValueError(
                f"{_key} doesn't include the Earth; set its altitude limit with "
                "events={'reentry': 125 * u.km}"
            )
        body = names.get(name.strip().casefold())
        if body is None:
            raise ValueError(
                f"{_key} {name!r} is not among the run's bodies with a known radius: "
                + (", ".join(limits) or "none")
            )
        if altitude is None:
            limits.pop(body, None)
        else:
            limits[body] = _RADII[body] * 1e3 + altitude
    return limits


def _add(events, propagator, forceenv, log_altitude, backward):
    if not events[_key]:
        return None
    detlogs = {}
    for name, radius in events[_key].items():
        body = CelestialBodyFactory.getBody(name)
        detector = (
            FunctionalDetector()
            .withFunction(_Height(body, radius))
            .withMaxCheck(util._ApproachInterval(body, radius, float(body.getGM())))
            .withThreshold(util._ORBIT_EVENT_THRESHOLD)
            .withHandler(StopOnIncreasing() if backward else StopOnDecreasing())
        )
        logger = util.EventsLogger()
        propagator.addEventDetector(logger.monitorDetector(detector))
        detlogs[name] = logger, backward
    return detlogs


def _check_start(limits, state):
    """Raise if ``state`` is already below a limit, which it would never cross."""
    for name, radius in (limits or {}).items():
        height = _Height(CelestialBodyFactory.getBody(name), radius)
        if height.applyAsDouble(state) < -_ROUNDING:
            altitude = (radius / 1e3 - _RADII[name]) * u.km
            raise ValueError(
                f"initial state is below the collision limit of {name}, "
                f"{altitude:.6g} above its surface; choose a lower limit or use "
                f"events={{'{_key}': {{'{name}': None}}}}"
            )


def _entries(logger, backward):
    """Logged crossings into the body, in the direction of the run."""
    return [ev for ev in logger.getLoggedEvents() if ev.isIncreasing() == backward]


def _post(detlogs, events, generator, reftime, output):
    for name, (logger, backward) in (detlogs or {}).items():
        if _entries(logger, backward):
            table = util._event_transition_table(
                [logger],
                _key,
                None,
                reftime,
                generator.get("event output frame"),
                generator.get("event frame descriptor"),
                fixed_label=name,
                event_filter=lambda ev, backward=backward: (
                    ev.isIncreasing() == backward
                ),
            )
            generator[_key] = table if output == "pvt" else table.ephemeris()


def _stopped(detlogs):
    return any(_entries(*detlog) for detlog in (detlogs or {}).values())


def _nothing(*args):
    return None


_event_type = util._EventType(
    _key,
    None,
    _validate,
    bool,
    _add,
    _nothing,
    _post,
    _nothing,
    result_key=_key,
    stopped=_stopped,
    termination_reason=_key,
)
