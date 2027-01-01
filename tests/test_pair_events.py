"""Events between two satellites."""

import pickle

import astropy.units as u
import numpy as np
import pytest
from astropy.time import Time

import tellurion as tell

APPROACH = "closest approach"
SIGHT = "line of sight"
DISTANCE = "distance"
EPOCH = Time("2024-03-20T12:00:00", scale="utc")
ITRF = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)
PROPAGATORS = {
    "keplerian": {},
    "numerical": {"forceenv": tell.setgravity(4, 4)},
    "dsst": {"forceenv": tell.setgravity(4, 0), "state_type": "osculating"},
    "brouwer-lyddane": {"forceenv": tell.setgravity(5, 0)},
}


def _orbit(sma, ecc=0.001, inc=50, ma=0, raan=0, epoch=EPOCH):
    return tell.kepler(
        {
            "sma": sma * u.km,
            "ecc": ecc,
            "inc": inc * u.deg,
            "argper": 0 * u.deg,
            "raan": raan * u.deg,
            "ma": ma * u.deg,
        },
        epoch,
    )


FIRST = _orbit(7000)
OTHER = _orbit(7200, inc=80, ma=60, raan=40)


def _run(events, time=1 * u.day, orbit=FIRST, propagator="keplerian", **kwargs):
    options = {"propagator": propagator, "output": "pvt"}
    options |= PROPAGATORS.get(propagator, {}) | kwargs
    return tell.propagate(orbit, time, events=events, **options)


def _ephemeris(orbit=OTHER, time=1 * u.day, **kwargs):
    return _run(None, time, orbit, mode="ephemeris", **kwargs)


def _seconds(times):
    return (times - EPOCH).to_value(u.s)


def _separation(first, other):
    return np.linalg.norm(
        (first.position_vector - other.position_vector).to_value(u.km), axis=-1
    )


def _sampled(times, **kwargs):
    """Both satellites' states at ``times``, propagated separately."""
    return [_run(None, times, orbit, **kwargs).states for orbit in (FIRST, OTHER)]


@pytest.mark.parametrize("propagator", PROPAGATORS)
@pytest.mark.parametrize("given", ["orbit", "result"])
def test_closest_approach_matches_samples(propagator, given):
    span = 6 * u.hour
    other = OTHER if given == "orbit" else _ephemeris(time=span, propagator=propagator)
    result = _run({APPROACH: {"B": other}}, span, propagator=propagator)
    table = result.events[APPROACH]["B"]
    times = np.arange(0, span.to_value(u.s) + 1, 20)
    distance = _separation(*_sampled(times * u.s, propagator=propagator))
    lowest = (distance[1:-1] < distance[:-2]) & (distance[1:-1] < distance[2:])
    index = np.flatnonzero(lowest) + 1
    assert len(table) == len(index) >= 5
    np.testing.assert_allclose(_seconds(table.time), times[index], atol=20)
    found = table.aux["B closest approach (km)"].astype(float)
    # Orekit's Brouwer-Lyddane velocities differ from the rate of change of its
    # positions by some 20 m/s, which puts the approach a few seconds off
    tolerance = 0.5 if propagator == "brouwer-lyddane" else 1e-3
    assert np.all(found <= distance[index] + tolerance)
    np.testing.assert_allclose(found, distance[index], atol=2)
    assert result.termination_reason == "completed"
    assert not any("B" in key for key in result.states.aux)


def _visible(first, other):
    """Whether the segment between the satellites misses the ellipsoid, found
    by scaling the Earth to a unit sphere.
    """
    a, b = 6378.137, 6378.137 * (1 - 1 / 298.257223563)
    start, end = (
        state.transform_to(ITRF).position_vector.to_value(u.km) / [a, a, b]
        for state in (first, other)
    )
    along = end - start
    nearest = np.clip(-np.sum(start * along, -1) / np.sum(along**2, -1), 0, 1)
    return np.linalg.norm(start + nearest[:, None] * along, axis=-1) > 1


def test_line_of_sight_matches_geometry():
    times = np.arange(0, 86401, 20)
    result = _run({SIGHT: {"B": OTHER}}, times * u.s)
    visible = _visible(*_sampled(times * u.s))
    labels = np.asarray(result.states.aux["B line of sight"])
    np.testing.assert_array_equal(labels == "y", visible)
    change = np.flatnonzero(np.diff(visible.astype(int)))
    table = result.events[SIGHT]["B"]
    assert len(table) == len(change) >= 10
    np.testing.assert_allclose(_seconds(table.time), times[change] + 10, atol=10.001)
    assert list(table.aux["B line of sight"]) == [
        "ny" if visible[i + 1] else "yn" for i in change
    ]


def test_distance_matches_samples():
    times = np.arange(0, 86401, 20)
    result = _run({DISTANCE: {"B": {"to": OTHER, "at": 5000 * u.km}}}, times * u.s)
    outside = _separation(*_sampled(times * u.s)) > 5000
    np.testing.assert_array_equal(
        np.asarray(result.states.aux["B distance"]) == "a", outside
    )
    change = np.flatnonzero(np.diff(outside.astype(int)))
    table = result.events[DISTANCE]["B"]
    assert len(table) == len(change) >= 10
    assert list(table.aux["B distance"]) == [
        "ba" if outside[i + 1] else "ab" for i in change
    ]
    other = _run(None, table.time, OTHER, include_init=False).states
    np.testing.assert_allclose(_separation(table, other), 5000, atol=1e-3)


@pytest.mark.parametrize("backward", [False, True])
def test_encounter_of_a_second_is_found(backward):
    # These meet nearly head on near the node, about 490 s from the start
    ma = 30 if backward else 330
    first, other = _orbit(7000, 0, 50, ma), _orbit(7010, 0, 130, ma)
    span = (-1 if backward else 1) * 20 * u.min
    events = {
        DISTANCE: {"B": {"to": other, "at": 12 * u.km}},
        APPROACH: {"B": other},
    }
    result = _run(events, span, first)
    table = result.events[DISTANCE]["B"]
    assert len(table) == 2
    inside = np.ptp(_seconds(table.time))
    assert 0.5 < inside < 1.5
    order = np.argsort(_seconds(table.time))
    assert list(table.aux["B distance"][order]) == ["ab", "ba"]
    closest = result.events[APPROACH]["B"]
    assert len(closest) == 1
    assert abs(_seconds(closest.time)[0] - _seconds(table.time).mean()) < 0.01
    near = np.sort(_seconds(closest.time)[0] + np.arange(-100, 101) * 0.01)
    near = near[::-1] if backward else near
    states = [
        _run(None, near * u.s, orbit, include_init=False).states
        for orbit in (first, other)
    ]
    assert closest.aux["B closest approach (km)"][0] == pytest.approx(
        _separation(*states).min(), abs=1e-3
    )


@pytest.mark.parametrize("direction,label", [("up", "ba"), ("down", "ab")])
@pytest.mark.parametrize("backward", [False, True])
def test_direction_and_stop(direction, label, backward):
    span = (-1 if backward else 1) * 6 * u.hour
    options = {"to": OTHER, "at": 9000 * u.km, "direction": direction}
    table = _run({DISTANCE: {"B": options}}, span).events[DISTANCE]["B"]
    assert table is not None
    assert set(table.aux["B distance"]) == {label}
    stopped = _run({DISTANCE: {"B": options | {"stop": True}}}, span)
    assert stopped.termination_reason == "distance"
    nearest = min(table.time, key=lambda time: abs(_seconds(time)))
    assert abs((stopped.final_state.time - nearest).to_value(u.s)) < 1e-3


def test_constant_distance_has_no_approaches():
    """Rounding must not turn a constant distance into approaches."""
    circle = _orbit(7000, 0)
    result = _run(
        {APPROACH: {"ahead": _orbit(7000, 0, ma=5), "same": circle}}, orbit=circle
    )
    assert result.events[APPROACH] == {"ahead": None, "same": None}


@pytest.mark.parametrize("propagator", ["keplerian", "numerical"])
@pytest.mark.parametrize("hours", [-5, 2, 30])
def test_orbit_with_another_epoch(propagator, hours):
    """An orbit's epoch can be before, during or after the run."""
    later = _run(None, hours * u.hour, OTHER, propagator=propagator).final_state
    events = [
        _run({APPROACH: {"B": orbit}}, 4 * u.hour, propagator=propagator).events
        for orbit in (OTHER, later)
    ]
    same, moved = (event[APPROACH]["B"] for event in events)
    assert len(same) == len(moved) >= 3
    np.testing.assert_allclose(_seconds(same.time), _seconds(moved.time), atol=0.01)


def _tle(day, anomaly):
    """An element set like Sentinel-3A's, with a valid checksum."""
    lines = [
        f"1 41335U 16011A   {day:.8f}  .00000119  00000-0  67121-4 0  999",
        f"2 41335  98.6216 143.9843 0001241  96.1282 {anomaly:8.4f} 14.2673647152481",
    ]
    digits = [sum(int(c) if c.isdigit() else c == "-" for c in s) % 10 for s in lines]
    return tell.MeanElementSetT(
        tle=[f"{line}{digit}" for line, digit in zip(lines, digits, strict=True)]
    )


def test_tle_satellites():
    """SGP4 states are in TEME, and two element sets have different epochs."""
    first, other = _tle(26075.29441245, 264.004), _tle(26074.5, 100.0)
    times = np.arange(0, 21601, 20)
    events = {APPROACH: {"B": other}, SIGHT: {"B": other}}
    result = tell.propagate(first, times * u.s, events=events, output="pvt")
    theirs = tell.propagate(
        other, result.states.time, output="pvt", include_init=False
    ).states
    distance = _separation(result.states, theirs)
    lowest = (distance[1:-1] < distance[:-2]) & (distance[1:-1] < distance[2:])
    table = result.events[APPROACH]["B"]
    assert len(table) == lowest.sum() >= 1
    np.testing.assert_allclose(
        np.asarray(table.aux["B closest approach (km)"], float),
        distance[1:-1][lowest],
        atol=0.5,
    )
    np.testing.assert_array_equal(
        np.asarray(result.states.aux["B line of sight"]) == "y",
        _visible(result.states, theirs),
    )
    # With another propagator for the first satellite, this one still uses SGP4
    mixed = _run({APPROACH: {"B": other}}, 1 * u.hour, _orbit(7200, epoch=first.time))
    assert mixed.termination_reason == "completed"
    with pytest.raises(ValueError, match="SGP4 can't propagate this orbit"):
        tell.propagate(first, 1 * u.hour, events={SIGHT: {"B": OTHER}})


def test_prepare_matches_propagate():
    events = {
        APPROACH: {"B": OTHER},
        SIGHT: {"B": OTHER},
        DISTANCE: {"B": {"to": OTHER, "at": 9000 * u.km}},
    }
    times = [1, 2, 3] * u.hour
    result = _run(events, times)
    generator = tell.prepare(
        FIRST, 3 * u.hour, events, propagator="keplerian", output="pvt"
    )
    states = tell.propagate(generator, times, output="pvt")
    for key in events:
        ours, theirs = generator[key]["B"], result.events[key]["B"]
        for name, values in theirs.aux.items():
            if values.dtype.kind == "f":
                np.testing.assert_allclose(ours.aux[name], values)
            else:
                assert list(ours.aux[name]) == list(values)
        np.testing.assert_allclose(_seconds(ours.time), _seconds(theirs.time))
    for key in ("B line of sight", "B distance"):
        assert list(states.aux[key]) == list(result.states.aux[key])


def test_other_propagator_and_table_output():
    """The other satellite can have its own forces; tables have the distance."""
    other = _ephemeris(propagator="numerical")
    result = _run({APPROACH: {"B": other.trajectory}}, 3 * u.hour, output="et")
    table = result.events[APPROACH]["B"]
    states = other.trajectory.at(table["time"]).states
    first = _run(None, table["time"], include_init=False).states
    np.testing.assert_allclose(
        np.asarray(table["B closest approach (km)"], float),
        _separation(first, states),
        atol=1e-6,
    )


def test_trajectory_must_cover_the_run():
    short = _ephemeris(time=1 * u.hour)
    with pytest.raises(ValueError, match="must cover the whole run"):
        _run({APPROACH: {"B": short}}, 2 * u.hour)
    with pytest.raises(ValueError, match="must cover the whole run"):
        _run({APPROACH: {"B": short}}, -1 * u.hour)
    assert _run({SIGHT: {"B": short}}, 1 * u.hour).termination_reason == "completed"


def test_reentry_of_the_other_satellite():
    falling = _orbit(6900, 0.07, ma=180)
    with pytest.raises(ValueError, match="'B': the other satellite reaches"):
        _run({APPROACH: {"B": falling}}, 2 * u.hour)


@pytest.mark.parametrize(
    "events,error,match",
    [
        ({APPROACH: OTHER}, ValueError, "dictionary from names"),
        ({APPROACH: {"": OTHER}}, ValueError, "dictionary from names"),
        ({SIGHT: {"B": "ISS"}}, TypeError, "orbit, or its result"),
        ({DISTANCE: {"B": OTHER}}, ValueError, "requires 'to' and 'at'"),
        ({DISTANCE: {"B": {"to": OTHER}}}, ValueError, "requires 'to' and 'at'"),
        (
            {DISTANCE: {"B": {"to": OTHER, "at": 1 * u.km, "every": 1}}},
            ValueError,
            "valid options",
        ),
        ({DISTANCE: {"B": {"to": OTHER, "at": 1 * u.s}}}, ValueError, "length"),
        ({DISTANCE: {"B": {"to": OTHER, "at": 0 * u.km}}}, ValueError, "positive"),
        (
            {DISTANCE: {"B": {"to": OTHER, "at": 1 * u.km, "direction": "in"}}},
            ValueError,
            "'up', 'down'",
        ),
    ],
)
def test_bad_requests(events, error, match):
    with pytest.raises(error, match=match):
        _run(events, 1 * u.hour)


def test_unusable_trajectories():
    with pytest.raises(ValueError, match="mode='ephemeris'"):
        _run({APPROACH: {"B": _run(None, 1 * u.hour, OTHER)}}, 1 * u.hour)
    copy = pickle.loads(pickle.dumps(_ephemeris(time=1 * u.hour)))
    with pytest.raises(ValueError, match="unpickled"):
        _run({APPROACH: {"B": copy}}, 1 * u.hour)


def test_multibody_is_refused():
    bodies = tell.ForceEnvironment(point_mass_bodies=("Sun", "Earth", "Moon"))
    with pytest.raises(ValueError, match="not supported for multibody"):
        tell.propagate(
            FIRST.pvt(), 1 * u.hour, forceenv=bodies, events={SIGHT: {"B": OTHER}}
        )
