"""The ``"zone"`` entry in the ``events`` argument to `propagate`.

A dictionary from names to zones on the Earth's surface. Each is a polygon,
with ``"corners"`` and optionally ``"edges"``, or a circle, with ``"center"``
and ``"within"``, and the options ``"direction"`` and ``"stop"``. The satellite
is in a zone while the point below it, at its geodetic latitude and longitude,
is.

Each kind of zone has a margin in radians, positive inside, which is the
switching function. Orekit's `GeographicZoneDetector` has polygons with
great-circle edges only.
"""

import math

import astropy.units as u
import numpy as np
from jpype import JImplements, JOverride

from tellurion.core.geog import Station
from tellurion.ork import ensure_orekit_initialized, geog

from . import util
from .latlon import _RANGE_DIRECTIONS

ensure_orekit_initialized()

from org.hipparchus.geometry.spherical.twod import S2Point, SphericalPolygonsSet
from org.orekit.propagation.events import FunctionalDetector

_key = "zone"
_states = "ny"  # no/yes
_EDGES = ("map", "great circle")
# The Earth's mean radius (km), (2a + b)/3 for its ellipsoid: a circle's radius
# is measured on this sphere
_MEAN_RADIUS = 6371.0088
_TOLERANCE = 1e-10  # thickness (rad) of the edges of a great-circle polygon
_MIN_CHECK = 1.0  # shortest interval (s) between checks


class _MapPolygon:
    """A polygon whose edges are straight on an equirectangular map.

    ``corners`` are latitudes and longitudes (rad), the longitudes continuous
    along the edges. The margin is the distance to the nearest edge on the map.
    """

    def __init__(self, corners):
        self.latitude, self.longitude = corners.T
        self.middle = (self.longitude.min() + self.longitude.max()) / 2
        self.north = np.roll(self.latitude, -1) - self.latitude
        self.east = np.roll(self.longitude, -1) - self.longitude
        self.length2 = self.north**2 + self.east**2

    def margin(self, latitude, longitude):
        y = latitude - self.latitude
        x = self.middle - self.longitude
        x = x + math.remainder(longitude - self.middle, 2 * math.pi)
        along = np.clip((x * self.east + y * self.north) / self.length2, 0, 1)
        distance = np.hypot(x - along * self.east, y - along * self.north).min()
        # A line eastward from the point crosses the edges an odd number of
        # times if the point is inside
        spans = (y < 0) != (y < self.north)
        crossed = spans & ((x * self.north < y * self.east) == (self.north > 0))
        inside = np.count_nonzero(crossed) % 2
        return float(distance if inside else -distance)

    def angle(self, margin, latitude):
        """The least angle on the globe that is ``margin`` on the map."""
        return margin * math.cos(latitude)


class _GreatCirclePolygon:
    """A polygon whose edges are great circles: the smaller of the two sides."""

    def __init__(self, corners):
        self.zone = self._make(corners)
        if float(self.zone.getSize()) > 2 * math.pi:
            self.zone = self._make(corners[::-1])

    @staticmethod
    def _make(corners):
        return SphericalPolygonsSet(
            _TOLERANCE,
            [S2Point(float(lon), math.pi / 2 - float(lat)) for lat, lon in corners],
        )

    def margin(self, latitude, longitude):
        point = S2Point(longitude, math.pi / 2 - latitude)
        return -float(self.zone.projectToBoundary(point).getOffset())

    def angle(self, margin, latitude):
        return margin


class _Circle:
    """A circle of ``radius`` (rad) around a point."""

    def __init__(self, latitude, longitude, radius):
        self.latitude = latitude
        self.longitude = longitude
        self.radius = radius

    def margin(self, latitude, longitude):
        haversine = (
            math.sin((latitude - self.latitude) / 2) ** 2
            + math.cos(latitude)
            * math.cos(self.latitude)
            * math.sin((longitude - self.longitude) / 2) ** 2
        )
        return self.radius - 2 * math.asin(min(math.sqrt(haversine), 1.0))

    def angle(self, margin, latitude):
        return margin


def _below(state, earth):
    """Geodetic latitude and longitude (rad) of the point below ``state``."""
    point = earth.transform(state.getPosition(), state.getFrame(), state.getDate())
    return float(point.getLatitude()), float(point.getLongitude())


@JImplements("java.util.function.ToDoubleFunction")
class _Margin:
    def __init__(self, region, earth):
        self.region = region
        self.earth = earth

    @JOverride
    def applyAsDouble(self, state):
        # Orekit steps forever past a value that stays exactly zero, as it
        # could along an edge on the equator, so zero counts as outside
        return self.region.margin(*_below(state, self.earth)) or -1e-16


@JImplements("org.orekit.propagation.events.intervals.AdaptableInterval")
class _Interval:
    """How long until an edge could next be crossed.

    The point below the satellite moves at most at its speed relative to the
    Earth over its distance from the center. Half the time to the edge at that
    rate allows for the change of both, and of the map's scale.
    """

    def __init__(self, region, earth):
        self.region = region
        self.earth = earth

    @JOverride
    def currentInterval(self, state, is_forward):
        fixed = state.getPVCoordinates(self.earth.getBodyFrame())
        rate = float(fixed.getVelocity().getNorm() / fixed.getPosition().getNorm())
        latitude, longitude = _below(state, self.earth)
        margin = abs(self.region.margin(latitude, longitude))
        interval = 0.5 * self.region.angle(margin, latitude) / max(rate, 1e-12)
        return min(max(interval, _MIN_CHECK), util._LATLON_MAX_CHECK)


def _angles(value, shape, message):
    """``value`` in radians, an array of finite real numbers with ``shape``."""
    try:
        radians = np.asarray(u.Quantity(value).to_value(u.rad))
    except (u.UnitConversionError, TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    if (
        radians.ndim != len(shape)
        or any(
            want is not None and have != want
            for have, want in zip(radians.shape, shape, strict=True)
        )
        or not np.isrealobj(radians)
        or not np.all(np.isfinite(radians))
    ):
        raise ValueError(message)
    return radians.astype(float)


def _check_ranges(latitude, longitude, label):
    if np.any(np.abs(latitude) > math.pi / 2 + 1e-12):
        raise ValueError(
            f"{label}: latitude must be from -90 to 90 degrees; give latitude first, "
            "then longitude"
        )
    if np.any(np.abs(longitude) > 2 * math.pi + 1e-12):
        raise ValueError(f"{label}: longitude must be from -360 to 360 degrees")


def _validate_corners(value, label):
    corners = _angles(
        value,
        (None, 2),
        f"{label} 'corners' must be pairs of latitude and longitude, such as "
        "[(0, -90), (-50, -90), (-50, 40)] * u.deg",
    )
    _check_ranges(*corners.T, label)
    if len(corners) and np.allclose(corners[0], corners[-1], rtol=0, atol=1e-12):
        corners = corners[:-1]  # closed, as in GeoJSON
    if len(corners) < 3:
        raise ValueError(f"{label} needs at least three corners")
    return corners


def _vectors(corners):
    latitude, longitude = corners.T
    return np.stack(
        [
            np.cos(latitude) * np.cos(longitude),
            np.cos(latitude) * np.sin(longitude),
            np.sin(latitude),
        ],
        axis=-1,
    )


def _sides(start, end, points, on_map):
    """Which side of the line through ``start`` and ``end`` ``points`` are on."""
    if on_map:
        (dy, dx), (y, x) = end - start, (points - start).T
        return dx * y - dy * x
    return points @ np.cross(start, end)


def _check_simple(points, on_map, label):
    """Raise if two edges cross."""
    count = len(points)
    ends = np.roll(points, -1, axis=0)
    for i in range(count):
        others = [j for j in range(i + 2, count) if (j + 1) % count != i]
        if not others:
            continue
        here = _sides(points[i], ends[i], points[others], on_map)
        there = _sides(points[i], ends[i], ends[others], on_map)
        for j, a, b in zip(others, here, there, strict=True):
            c, d = _sides(points[j], ends[j], points[[i, (i + 1) % count]], on_map)
            crossing = a * b < 0 and c * d < 0
            if crossing and not on_map:
                # Great circles cross twice; the edges must do so on one side
                meet = np.cross(
                    np.cross(points[i], ends[i]), np.cross(points[j], ends[j])
                )
                crossing = (meet @ (points[i] + ends[i])) * (
                    meet @ (points[j] + ends[j])
                ) > 0
            if crossing:
                raise ValueError(
                    f"{label}: the edges cross; give the corners in order around "
                    "the zone"
                )


def _map_polygon(corners, label):
    latitude, longitude = corners.T
    steps = np.diff(longitude, append=longitude[0])
    steps = (steps + math.pi) % (2 * math.pi) - math.pi  # the short way around
    if np.any(np.isclose(np.abs(steps), math.pi, rtol=0, atol=1e-9)):
        raise ValueError(
            f"{label} has an edge that spans 180 degrees of longitude, so its "
            "direction is ambiguous; add a corner along it"
        )
    if abs(steps.sum()) > 1:
        raise ValueError(
            f"{label} goes around a pole, which a polygon can't do with edges that "
            "are straight on a map; use 'edges': 'great circle', a circle, or the "
            "'latitude' event"
        )
    longitude = longitude[0] + np.concatenate([[0], np.cumsum(steps)[:-1]])
    if np.ptp(longitude) >= 2 * math.pi:
        raise ValueError(f"{label} must span less than 360 degrees of longitude")
    corners = np.stack([latitude, longitude], axis=-1)
    _check_edges(corners, label)
    _check_simple(corners, True, label)
    y, x = (corners - corners[0]).T
    if abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)) < 1e-12:
        raise ValueError(f"{label} has no area")
    return _MapPolygon(corners)


def _great_circle_polygon(corners, label):
    points = _vectors(corners)
    _check_edges(points, label)
    following = np.roll(points, -1, axis=0)
    if np.any(np.linalg.norm(points + following, axis=1) < 1e-9):
        raise ValueError(
            f"{label} has an edge between opposite points of the globe, so its "
            "direction is ambiguous; add a corner along it"
        )
    _check_simple(points, False, label)
    polygon = _GreatCirclePolygon(corners)
    if float(polygon.zone.getSize()) < 1e-12:
        raise ValueError(f"{label} has no area")
    return polygon


def _check_edges(points, label):
    if np.any(np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1) < 1e-9):
        raise ValueError(f"{label} has the same corner twice in a row")


def _validate_circle(value, label):
    center = value["center"]
    if not isinstance(center, Station):
        center = _angles(
            center,
            (2,),
            f"{label} 'center' must be a latitude and longitude, such as "
            "(39, -77) * u.deg, or a Station",
        )
        _check_ranges(*center, label)
    within = value["within"]
    message = (
        f"{label} 'within' must be a positive distance, less than half way around "
        "the Earth, such as 500 * u.km"
    )
    if not isinstance(within, u.Quantity) or not within.isscalar:
        raise ValueError(message)
    try:
        radius = within.to_value(u.km) / _MEAN_RADIUS
    except (u.UnitConversionError, TypeError) as exc:
        raise ValueError(message) from exc
    if not np.isrealobj(radius) or not 0 < radius < math.pi:
        raise ValueError(message)
    return center, float(radius)


def _validate_one(name, value):
    label = f"{_key} {name!r}"
    polygon = ("corners", "edges")
    circle = ("center", "within")
    common = ("direction", "stop")
    keys = value.keys() if isinstance(value, dict) else set()
    if not (
        ("corners" in keys and keys <= {*polygon, *common})
        or (set(circle) <= keys <= {*circle, *common})
    ):
        raise ValueError(
            f"{label} must be a dictionary with 'corners' and optionally 'edges', or "
            "with 'center' and 'within'; other valid options: 'direction', 'stop'"
        )
    direction = value.get("direction", "both")
    if not isinstance(direction, str) or direction not in _RANGE_DIRECTIONS:
        raise ValueError(f"{label} direction must be 'in', 'out', or 'both'")
    direction, stop = util._crossing_options(
        {"direction": _RANGE_DIRECTIONS[direction], "stop": value.get("stop", False)},
        label,
    )
    if "corners" in keys:
        edges = value.get("edges", "map")
        if not isinstance(edges, str) or edges not in _EDGES:
            raise ValueError(f"{label} edges must be 'map' or 'great circle'")
        corners = _validate_corners(value["corners"], label)
        make = _map_polygon if edges == "map" else _great_circle_polygon
        region = make(corners, label)
    else:
        region = _validate_circle(value, label)
    return {"region": region, "direction": direction, "stop": stop}


def _validate(value):
    if value is None or value is False:
        return None
    if not isinstance(value, dict) or any(
        not isinstance(name, str) or not name for name in value
    ):
        raise ValueError(
            f"{_key} must be a dictionary from names to zones; use "
            f"events={{'{_key}': {{'name': {{'center': (39, -77) * u.deg, "
            "'within': 500 * u.km}}}"
        )
    return {name: _validate_one(name, one) for name, one in value.items()}


def _region(region, earth):
    """The zone; a circle's center may be a station, which needs the Earth."""
    if not isinstance(region, tuple):
        return region
    center, radius = region
    if isinstance(center, Station):
        point = geog._geodetic_point(center, earth)
        center = float(point.getLatitude()), float(point.getLongitude())
    return _Circle(float(center[0]), float(center[1]), radius)


def _add(events, propagator, forceenv, log_altitude, backward):
    if events[_key] is None:
        return None
    earth = forceenv.body("earth")
    detlogs = {}
    for name, options in events[_key].items():
        region = _region(options["region"], earth)
        detector = (
            FunctionalDetector()
            .withFunction(_Margin(region, earth))
            .withMaxCheck(_Interval(region, earth))
            .withThreshold(util._ORBIT_EVENT_THRESHOLD)
            .withHandler(util._crossing_handler(options["direction"], options["stop"]))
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
