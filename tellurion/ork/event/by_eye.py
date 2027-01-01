"""The ``"visible by eye"`` entry in the ``events`` argument to `propagate`.

A satellite can be seen from a station without instruments while all of these
are true:

* it is above the station's minimum elevation;
* it is outside the Earth's umbra, so sunlight reaches it;
* the station is in the Earth's shadow;
* the line of sight is in the Earth's shadow from the station up to a given
  height, 35 km by default, so the air in front of the satellite is dark.

For the last two, the shadow is the cylinder behind the ellipsoid, as if the
Sun were a point at infinity, without refraction. That region is convex, so
when the station and the point where the line of sight reaches the height are
both inside it, so is everything between them.
"""

import math

import astropy.units as u
import numpy as np
from jpype import JImplements, JOverride

from tellurion.ork import ensure_orekit_initialized, geog

from . import util
from .visibility import _validate as _validate_stations

ensure_orekit_initialized()

from org.orekit.frames import TopocentricFrame
from org.orekit.propagation.events import (
    EclipseDetector,
    ElevationDetector,
    FunctionalDetector,
)

_key = "visible by eye"
_states = "ny"  # no/yes
# Straight overhead, air at 35 km is in shadow when the Sun is 6 degrees below
# the horizon, the limit of civil twilight: R (1/cos(6 deg) - 1) = 35 km.
_DARK_BELOW = 35 * u.km


class _Shadow:
    """The cylindrical shadow of an ellipsoid, in its body frame (m)."""

    def __init__(self, equatorial_radius, flattening):
        self.radius = equatorial_radius
        # Stretching the polar axis makes the ellipsoid a sphere, and its
        # shadow a circular half-cylinder, which is still convex
        self.stretch = 1.0 / (1.0 - flattening)

    def depth(self, point, sun):
        """How far (m) a point is inside the shadow; negative outside.

        It is positive exactly when the point is in the shadow, and continuous,
        but it is not the distance to the shadow's surface on the ellipsoid.
        """
        x, y, z = point[0], point[1], point[2] * self.stretch
        sx, sy, sz = sun[0], sun[1], sun[2] * self.stretch
        along = (x * sx + y * sy + z * sz) / math.sqrt(sx * sx + sy * sy + sz * sz)
        across = math.sqrt(max(x * x + y * y + z * z - along * along, 0.0))
        return min(-along, self.radius - across)


def _point_at_height(station, target, equatorial, polar, height):
    """Where the line from ``station`` to ``target`` reaches ``height``.

    The height is that of the ellipsoid with both semi-axes longer by
    ``height``. Return the station if it is already that high, and the target
    if the line ends below.
    """
    a2, b2 = (equatorial + height) ** 2, (polar + height) ** 2
    dx, dy, dz = (t - s for t, s in zip(target, station, strict=True))
    x, y, z = station
    c = (x * x + y * y) / a2 + z * z / b2 - 1.0
    if c >= 0.0:
        return station
    a = (dx * dx + dy * dy) / a2 + dz * dz / b2
    b = (x * dx + y * dy) / a2 + z * dz / b2
    fraction = min((-b + math.sqrt(b * b - a * c)) / a, 1.0)
    return x + fraction * dx, y + fraction * dy, z + fraction * dz


@JImplements("java.util.function.ToDoubleFunction")
class _ByEye:
    """The switching function: positive while every condition holds."""

    def __init__(self, station, dark_below, forceenv):
        earth = forceenv.body("earth")
        point = geog._geodetic_point(station, earth)
        self.frame = earth.getBodyFrame()
        self.sun = forceenv.sun
        self.elevation = ElevationDetector(
            TopocentricFrame(earth, point, station.name)
        ).withConstantElevation(station.minimum_elevation.radian)
        self.umbra = EclipseDetector(
            forceenv.sun, forceenv.sun_radius.si.value, earth
        ).withUmbra()
        self.station = self._xyz(earth.transform(point))
        self.equatorial = float(earth.getEquatorialRadius())
        flattening = float(earth.getFlattening())
        self.polar = self.equatorial * (1.0 - flattening)
        self.shadow = _Shadow(self.equatorial, flattening)
        self.height = float(dark_below.to_value(u.m))

    @staticmethod
    def _xyz(vector):
        return float(vector.getX()), float(vector.getY()), float(vector.getZ())

    @JOverride
    def applyAsDouble(self, state):
        # The satellite is below the minimum elevation most of the time:
        # leave the rest out then, since each call into Java takes time
        elevation = float(self.elevation.g(state))
        if elevation <= 0.0:
            return elevation
        sun = self._xyz(self.sun.getPosition(state.getDate(), self.frame))
        depth = self.shadow.depth(self.station, sun)
        if depth > 0.0:
            satellite = self._xyz(state.getPosition(self.frame))
            air = _point_at_height(
                self.station, satellite, self.equatorial, self.polar, self.height
            )
            depth = min(depth, self.shadow.depth(air, sun))
        depth /= self.equatorial
        if depth <= 0.0:
            return depth
        return min(elevation, depth, float(self.umbra.g(state)))


def _validate(value):
    if value is None or value is False:
        return None
    options = value if isinstance(value, dict) else {"stations": value}
    if "stations" not in options or options.keys() - {"stations", "dark below"}:
        raise ValueError(
            f"{_key} takes a list of stations, or a dictionary with 'stations' "
            "and, optionally, 'dark below'"
        )
    height = options.get("dark below", _DARK_BELOW)
    message = (
        f"{_key} 'dark below' must be a finite, nonnegative scalar length, "
        "such as 35 * u.km"
    )
    if not isinstance(height, u.Quantity) or not height.isscalar:
        raise ValueError(message)
    try:
        metres = height.to_value(u.m)
    except (u.UnitConversionError, TypeError) as exc:
        raise ValueError(message) from exc
    if not np.isrealobj(metres) or not np.isfinite(metres) or metres < 0:
        raise ValueError(message)
    return {
        "stations": _validate_stations(options["stations"], _key),
        "dark below": height,
    }


def _add(events, propagator, forceenv, log_altitude, backward):
    options = events[_key]
    if options is None:
        return None
    detlogs = {}
    for station in options["stations"]:
        detector = (
            FunctionalDetector()
            .withFunction(_ByEye(station, options["dark below"], forceenv))
            .withMaxCheck(util._VISIBILITY_MAX_CHECK)
            .withThreshold(util._ORBIT_EVENT_THRESHOLD)
        )
        detlogs[station.name] = (detector, util._make_evdet(propagator, detector))
    return detlogs


def _register(detlogs, events, generator):
    if detlogs:
        generator["event detectors"][_key] = {
            name: detector for name, (detector, _) in detlogs.items()
        }


def _post(detlogs, events, generator, reftime, output):
    if detlogs is None:
        return
    results = {}
    for name, (_, logger) in detlogs.items():
        table = util._event_transition_table(
            [logger],
            f"{name} {_key}",
            _states,
            reftime,
            generator.get("event output frame"),
            generator.get("event frame descriptor"),
        )
        results[name] = table if output == "pvt" or table is None else table.ephemeris()
    generator[_key] = results


def _label(detectors, state):
    return [
        (f"{name} {_key}", util._label_positive_count([detector.g(state)], _states))
        for name, detector in (detectors or {}).items()
    ]


_event_type = util._EventType(
    _key,
    None,
    _validate,
    lambda value: value is not None and bool(value["stations"]),
    _add,
    _register,
    _post,
    _label,
    result_key=_key,
)
