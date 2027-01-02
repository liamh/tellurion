"""Zones on the Earth's surface: polygons and circles."""

import functools

import astropy.units as u
import numpy as np
import pytest
from matplotlib.path import Path

import tellurion as tell

ZONE = "zone"
STEP = 20
BOX = [(-50, -90), (-50, 40), (0, 40), (0, -90)]
POLYGONS = {
    "box": BOX,
    "across 180": [(50, 170), (65, 160), (70, -170), (52, -160)],
    "concave": [(0, 0), (40, 10), (5, 20), (40, 40), (-10, 30)],
    "high": [(60, -45), (70, -22), (82, -15), (83.5, -35), (81, -62), (68, -53)],
}
POLE = [(60, 0), (65, 90), (60, 180), (70, -90)]


def _orbit(inc):
    return tell.kepler(
        {
            "sma": 7000 * u.km,
            "ecc": 0.001,
            "inc": inc * u.deg,
            "argper": 30 * u.deg,
            "raan": 10 * u.deg,
            "ma": 5 * u.deg,
        },
        tell.abstime("2026-01-01"),
    )


ORBITS = {inc: _orbit(inc) for inc in (51.6, 98)}


def _run(zones, time=1 * u.day, inc=98, **kwargs):
    options = {"propagator": "keplerian", "output": "pvt"} | kwargs
    events = None if zones is None else {ZONE: zones}
    return tell.propagate(ORBITS[inc], time, events=events, **options)


def _degrees(states):
    point = tell.earth_fixed_to_geodetic(states)
    return [point[name].to_value(u.deg) for name in ("latitude", "longitude")]


@functools.cache
def _sampled(inc):
    return _degrees(_run(None, np.arange(0, 86401, STEP) * u.s, inc).states)


def _units(latitude, longitude):
    lat, lon = np.radians(latitude), np.radians(longitude)
    return np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1
    )


def _in_map_polygon(corners, latitude, longitude):
    """Matplotlib's test, with longitudes from the first corner."""
    corners = np.array(corners, float)
    first = corners[0, 1]
    corners[:, 1] = (corners[:, 1] - first + 180) % 360 - 180
    points = np.stack([latitude, (longitude - first + 180) % 360 - 180], axis=-1)
    return Path(corners).contains_points(points)


def _in_great_circle_polygon(corners, latitude, longitude):
    """Whether the corners' bearings from the point go all the way around it."""
    corners = _units(*np.array(corners, float).T)
    points = _units(latitude, longitude)
    total = 0
    for a, b in zip(corners, np.roll(corners, -1, axis=0), strict=True):
        a = a - (points @ a)[:, None] * points
        b = b - (points @ b)[:, None] * points
        sine = np.sum(np.cross(a, b) * points, axis=1)
        total = total + np.arctan2(sine, np.sum(a * b, axis=1))
    # The point opposite the zone has the same bearings, reversed
    return (abs(total) > np.pi) & (points @ corners.sum(axis=0) > 0)


def _check(table, inside, inc):
    """Compare a day's events with the samples' changes."""
    change = np.flatnonzero(np.diff(inside.astype(int)))
    if not len(change):
        assert table is None
        return
    column = next(iter(table.aux))
    found = (table.time - ORBITS[inc].time).to_value(u.s)
    # Visits shorter than the samples' step
    while len(found) > len(change):
        shortest = np.diff(found).argmin()
        assert found[shortest + 1] - found[shortest] < STEP
        found = np.delete(found, [shortest, shortest + 1])
    assert len(found) == len(change)
    assert np.all((found >= STEP * change - 0.1) & (found <= STEP * (change + 1) + 0.1))
    assert set(table.aux[column]) <= {"ny", "yn"}


@pytest.mark.parametrize("inc", ORBITS)
@pytest.mark.parametrize("name", POLYGONS)
@pytest.mark.parametrize("edges", ["map", "great circle"])
def test_polygons(inc, name, edges):
    corners = POLYGONS[name]
    test = _in_map_polygon if edges == "map" else _in_great_circle_polygon
    zones = {
        "one": {"corners": corners * u.deg, "edges": edges},
        "reversed": {"corners": corners[::-1] * u.deg, "edges": edges},
    }
    events = _run(zones, inc=inc).events[ZONE]
    inside = test(corners, *_sampled(inc))
    _check(events["one"], inside, inc)
    _check(events["reversed"], inside, inc)


def test_edges_differ():
    """The great circle between corners at 50 S dips to 70 S between them."""
    zones = {
        "map": {"corners": BOX * u.deg},
        "globe": {"corners": BOX * u.deg, "edges": "great circle"},
    }
    times = np.arange(0, 86401, 60) * u.s
    states = _run(zones, times).states
    latitude, longitude = _degrees(states)
    between = (latitude < -52) & (latitude > -65) & (abs(longitude + 25) < 15)
    assert np.any(between)
    assert set(states.aux["map zone"][between]) == {"n"}
    assert set(states.aux["globe zone"][between]) == {"y"}


def test_pole():
    zone = {"corners": POLE * u.deg, "edges": "great circle"}
    events = _run({"Arctic": zone}).events[ZONE]
    assert len(events["Arctic"]) >= 28
    _check(events["Arctic"], _in_great_circle_polygon(POLE, *_sampled(98)), 98)
    with pytest.raises(ValueError, match="goes around a pole.*'great circle'"):
        _run({"Arctic": {"corners": POLE * u.deg}}, 1 * u.hour)


@pytest.mark.parametrize("inc", ORBITS)
@pytest.mark.parametrize(
    "center,radius", [((39, -77), 500), ((90, 0), 1500), ((-20, 179), 2000)]
)
def test_circles(inc, center, radius):
    zone = {"center": center * u.deg, "within": radius * u.km}
    table = _run({"near": zone}, inc=inc).events[ZONE]["near"]
    cosine = _units(*_sampled(inc)) @ _units(*center)
    _check(table, 6371.0088 * np.arccos(cosine) < radius, inc)


def test_station_center():
    point = tell.lla(39 * u.deg, -77 * u.deg, 0 * u.m)
    station = tell.Station(point, "College Park")
    zones = {
        "station": {"center": station, "within": 500 * u.km},
        "point": {"center": (39, -77) * u.deg, "within": 500 * u.km},
    }
    events = _run(zones).events[ZONE]
    difference = events["station"].time - events["point"].time
    assert len(events["station"]) >= 2
    assert np.all(abs(difference.to_value(u.s)) < 1e-3)


def test_small_zone_is_found():
    """A visit of a few seconds, from several starting times."""
    latitude, longitude = _degrees(_run(None, [0, 3000] * u.s).states)
    corner = np.array([latitude[-1], longitude[-1]])
    corners = corner + 0.1 * np.array([(-1, -1), (-1, 1), (1, 1), (1, -1)])
    for start in (0, 13, 29, 47):
        begin = _run(None, start * u.s).final_state
        result = tell.propagate(
            begin,
            1 * u.hour,
            propagator="keplerian",
            output="pvt",
            events={ZONE: {"small": {"corners": corners * u.deg}}},
        )
        table = result.events[ZONE]["small"]
        assert list(table.aux["small zone"]) == ["ny", "yn"]
        assert 1 < (table.time[1] - table.time[0]).to_value(u.s) < 10


@pytest.mark.parametrize("direction,labels", [("in", {"ny"}), ("out", {"yn"})])
def test_direction_and_stop(direction, labels):
    zone = {"corners": BOX * u.deg, "direction": direction}
    table = _run({"SA": zone}).events[ZONE]["SA"]
    assert set(table.aux["SA zone"]) == labels
    stopped = _run({"SA": zone | {"stop": True}})
    assert stopped.termination_reason == ZONE
    assert abs((stopped.final_state.time - table.time[0]).to_value(u.s)) < 1e-3


def test_labels_backward_and_two_step():
    zones = {"SA": {"corners": BOX * u.deg}}
    times = np.arange(0, 21601, 60) * u.s
    forward = _run(zones, times)
    inside = _in_map_polygon(BOX, *_degrees(forward.states))
    assert np.all((forward.states.aux["SA zone"] == "y") == inside)
    backward = tell.propagate(
        forward.final_state,
        -6 * u.hour,
        propagator="keplerian",
        output="pvt",
        events={ZONE: zones},
    )
    prepared = tell.prepare(
        ORBITS[98], 6 * u.hour, {ZONE: zones}, propagator="keplerian", output="pvt"
    )
    expected = forward.events[ZONE]["SA"]
    for table in (backward.events[ZONE]["SA"], prepared[ZONE]["SA"]):
        assert list(table.aux["SA zone"]) == list(expected.aux["SA zone"])
        assert np.all(abs((table.time - expected.time).to_value(u.s)) < 1e-3)


def test_multibody_and_dsst():
    zones = {"SA": {"corners": BOX * u.deg}}
    start = ORBITS[98].pvt()
    start.frame = tell.FrameDescriptor("Earth", "EME2000")
    bodies = tell.ForceEnvironment(point_mass_bodies=("Sun", "Earth", "Moon"))
    expected = _run(zones, 6 * u.hour).events[ZONE]["SA"]
    for forces, options in (
        (bodies, {}),
        (tell.setgravity(2, 0), {"propagator": "dsst"}),
    ):
        table = tell.propagate(
            start,
            6 * u.hour,
            forceenv=forces,
            events={ZONE: zones},
            output="pvt",
            **options,
        ).events[ZONE]["SA"]
        assert list(table.aux["SA zone"]) == list(expected.aux["SA zone"])
        # J2 moves a low orbit by a few minutes of travel at most in 6 hours
        assert np.all(abs((table.time - expected.time).to_value(u.s)) < 200)


def test_no_visit():
    zone = {"center": (85, 0) * u.deg, "within": 100 * u.km}
    result = _run({"north": zone}, 1 * u.hour, inc=51.6)
    assert result.events[ZONE] == {"north": None}
    assert result.final_state.aux["north zone"] == "n"


SQUARE = [(0, 0), (0, 10), (10, 10), (10, 0)] * u.deg


def test_closed_polygon():
    closed = np.concatenate([SQUARE, SQUARE[:1]])
    events = _run({"a": {"corners": SQUARE}, "b": {"corners": closed}}).events[ZONE]
    assert len(events["a"]) == len(events["b"])


@pytest.mark.parametrize(
    "zones,match",
    [
        ([SQUARE], "dictionary from names"),
        ({"": {"corners": SQUARE}}, "dictionary from names"),
        ({"a": SQUARE}, "'corners' and optionally 'edges'"),
        ({"a": {"center": (0, 0) * u.deg}}, "'center' and 'within'"),
        ({"a": {"corners": SQUARE, "within": 1 * u.km}}, "'center' and 'within'"),
        ({"a": {"corners": SQUARE.value}}, "pairs of latitude and longitude"),
        ({"a": {"corners": SQUARE.T}}, "pairs of latitude and longitude"),
        ({"a": {"corners": SQUARE[:2]}}, "at least three corners"),
        ({"a": {"corners": SQUARE[[0, 0, 1, 2]]}}, "same corner twice"),
        ({"a": {"corners": [(0, 0), (100, 0), (0, 9)] * u.deg}}, "latitude first"),
        ({"a": {"corners": [(0, 0), (1, 1), (2, 2)] * u.deg}}, "no area"),
        ({"a": {"corners": [(0, 0), (9, 180), (5, 20)] * u.deg}}, "ambiguous"),
        ({"a": {"corners": SQUARE, "edges": "rhumb"}}, "'map' or 'great circle'"),
        ({"a": {"corners": SQUARE, "direction": "up"}}, "'in', 'out', or 'both'"),
        ({"a": {"corners": SQUARE, "stop": 1}}, "True or False"),
        ({"a": {"center": (0, 0) * u.deg, "within": 0 * u.km}}, "positive distance"),
        ({"a": {"center": (0, 0) * u.deg, "within": 5 * u.deg}}, "positive distance"),
        ({"a": {"center": "here", "within": 5 * u.km}}, "or a Station"),
    ],
)
def test_bad_requests(zones, match):
    with pytest.raises(ValueError, match=match):
        _run(zones, 1 * u.hour)


@pytest.mark.parametrize("edges", ["map", "great circle"])
def test_crossed_edges(edges):
    for order in ([0, 2, 1, 3], [0, 1, 3, 2]):
        zone = {"corners": SQUARE[order], "edges": edges}
        with pytest.raises(ValueError, match="edges cross"):
            _run({"a": zone}, 1 * u.hour)
