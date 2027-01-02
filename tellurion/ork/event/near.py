"""The ``"sun near"`` and ``"moon near"`` entries in the ``events`` argument to
`propagate`.

The Sun or the Moon is near a satellite, seen from a station, while all of
these are true:

* the angle between them is less than a given one;
* the satellite is above the station's minimum elevation;
* the center of the Sun or Moon is above the station's horizon.

The directions are geometric: without refraction, aberration or light time.
"""

import math

import astropy.units as u
import numpy as np
from jpype import JImplements, JOverride

from tellurion.ork import ensure_orekit_initialized, geog

from . import util
from .visibility import _validate as _validate_stations

ensure_orekit_initialized()

from org.orekit.bodies import CelestialBodyFactory
from org.orekit.propagation.events import FunctionalDetector

_states = "ny"  # no/yes
_MAX_CHECK = 300.0  # longest interval (s) between checks
# The checks are close enough together to find any state in which the angles
# go this far (rad) past their limits, about 0.01 degrees
_RESOLUTION = 2e-4
# Faster than the Sun or Moon moves across a station's sky (rad/s): the
# Earth's rotation, 7.292e-5 rad/s, and the Moon's parallax, which adds at most
# the rotation speed at the equator over its distance, 1.3e-6 rad/s
_SKY_RATE = 7.5e-5


def _xyz(vector):
    return float(vector.getX()), float(vector.getY()), float(vector.getZ())


class _Near:
    """The angles that decide whether a body is near the satellite."""

    def __init__(self, station, body, within, forceenv):
        # x east, y north, z up
        self.frame = geog._topoframe(station, forceenv)
        self.body = body
        self.within = float(within.to_value(u.rad))
        self.minimum = float(station.minimum_elevation.to_value(u.rad))

    def margin(self, state):
        """The least of the angles left before a condition fails (rad).

        It is positive exactly while every condition holds.
        """
        x, y, z = _xyz(state.getPosition(self.frame))
        bx, by, bz = _xyz(self.body.getPosition(state.getDate(), self.frame))
        cross = math.hypot(y * bz - z * by, z * bx - x * bz, x * by - y * bx)
        angle = math.atan2(cross, x * bx + y * by + z * bz)
        elevation = math.atan2(z, math.hypot(x, y))
        body_elevation = math.atan2(bz, math.hypot(bx, by))
        return min(self.within - angle, elevation - self.minimum, body_elevation)


@JImplements("java.util.function.ToDoubleFunction")
class _Function:
    """The switching function: positive while the body is near."""

    def __init__(self, near):
        self.near = near

    @JOverride
    def applyAsDouble(self, state):
        return self.near.margin(state)


@JImplements("org.orekit.propagation.events.intervals.AdaptableInterval")
class _Interval:
    """How long until the margin could next reach zero.

    A low satellite crosses the Sun in about a second. Moving at speed v, a
    satellite at range r needs at least r sin(a) / v to move by an angle a, and
    a / (1 + a) is less than sin(a), or than 1 past a right angle. The Sun's
    or Moon's own motion adds to the rate.
    """

    def __init__(self, near):
        self.near = near

    @JOverride
    def currentInterval(self, state, is_forward):
        ours = state.getPVCoordinates(self.near.frame)
        distance = float(ours.getPosition().getNorm())
        # The satellite can speed up as it falls toward the Earth
        gravity = util._EARTH_MU / float(state.getPosition(util._GCRF).getNormSq())
        speed = float(ours.getVelocity().getNorm()) + gravity * _MAX_CHECK
        angle = max(abs(self.near.margin(state)), _RESOLUTION)
        rate = speed / max(distance, 1.0) + _SKY_RATE
        return min(angle / (1.0 + angle) / rate, _MAX_CHECK)


def _validate(value, key):
    if value is None or value is False:
        return None
    if not isinstance(value, dict) or value.keys() != {"stations", "within"}:
        raise ValueError(
            f"{key} takes a dictionary with 'stations' and 'within', such as "
            "{'stations': [station], 'within': 5 * u.deg}"
        )
    within = value["within"]
    message = (
        f"{key} 'within' must be a scalar angle, more than 0 and at most 180 deg, "
        "such as 5 * u.deg"
    )
    if not isinstance(within, u.Quantity) or not within.isscalar:
        raise ValueError(message)
    try:
        degrees = within.to_value(u.deg)
    except (u.UnitConversionError, TypeError) as exc:
        raise ValueError(message) from exc
    if not np.isrealobj(degrees) or not 0 < degrees <= 180:
        raise ValueError(message)
    return {"stations": _validate_stations(value["stations"], key), "within": within}


def _make_type(key, body):
    def add(events, propagator, forceenv, log_altitude, backward):
        options = events[key]
        if options is None:
            return None
        detlogs = {}
        for station in options["stations"]:
            near = _Near(station, body(forceenv), options["within"], forceenv)
            detector = (
                FunctionalDetector()
                .withFunction(_Function(near))
                .withMaxCheck(_Interval(near))
                .withThreshold(util._ORBIT_EVENT_THRESHOLD)
            )
            detlogs[station.name] = (detector, util._make_evdet(propagator, detector))
        return detlogs

    return util._EventType(
        key,
        None,
        lambda value: _validate(value, key),
        lambda value: value is not None and bool(value["stations"]),
        add,
        *util._station_callbacks(key, _states),
        result_key=key,
    )


_event_types = (
    _make_type("sun near", lambda forceenv: forceenv.sun),
    _make_type("moon near", lambda forceenv: CelestialBodyFactory.getMoon()),
)
