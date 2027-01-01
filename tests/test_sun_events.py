"""The Moon covering the Sun, and the beta angle."""

import functools

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell
from tellurion.teach import body_position

MOON = "moon eclipse"
BETA = "beta angle"
SUN_RADIUS = 695700.0  # km
MOON_RADIUS = 1737.4
GCRF = tell.FrameDescriptor("Earth", "GCRF", tell.FrameKind.INERTIAL)
BODIES = tell.ForceEnvironment(point_mass_bodies=("Sun", "Earth", "Moon"))


def _orbit(time, sma=6920, ecc=0.001, inc=51.6, raan=10, ma=0):
    return tell.kepler(
        {
            "sma": sma * u.km,
            "ecc": ecc,
            "inc": inc * u.deg,
            "argper": 30 * u.deg,
            "raan": raan * u.deg,
            "ma": ma * u.deg,
        },
        tell.abstime(time),
    )


def _run(orbit, time, events=None, **kwargs):
    options = {"propagator": "keplerian", "output": "pvt"} | kwargs
    return tell.propagate(orbit, time, events=events, **options)


def _vectors(states):
    """Position, momentum, and the Sun and Moon from the Earth (km, s), GCRF."""
    states = states.transform_to(GCRF)
    position = states.position_vector.to_value(u.km)
    momentum = np.cross(position, states.velocity_vector.to_value(u.km / u.s))
    bodies = [
        body_position(name, states.time, frame="GCRF").position_vector.to_value(u.km)
        for name in ("Sun", "Moon")
    ]
    return position, momentum, *bodies


def _sunlight(states):
    """Labels from the angles between and across the discs."""
    position, _, *bodies = _vectors(states)
    sun, moon = (body - position for body in bodies)
    sun_distance, moon_distance = (np.linalg.norm(x, axis=-1) for x in (sun, moon))
    between = np.arccos(np.sum(sun * moon, axis=-1) / sun_distance / moon_distance)
    sun_size = np.arcsin(SUN_RADIUS / sun_distance)
    moon_size = np.arcsin(MOON_RADIUS / moon_distance)
    labels = np.where(between < sun_size + moon_size, "p", "s")
    return np.where(between < moon_size - sun_size, "u", labels)


def _beta(states):
    _, momentum, sun, _ = _vectors(states)
    sine = np.sum(momentum * sun, axis=-1)
    sine /= np.linalg.norm(momentum, axis=-1) * np.linalg.norm(sun, axis=-1)
    return np.degrees(np.arcsin(sine))


def _check(table, key, epoch, times, labels):
    """Compare events with the changes between samples at ``times`` (s)."""
    change = np.flatnonzero(labels[1:] != labels[:-1])
    found = (table.time - epoch).to_value(u.s)
    assert list(table.aux[key]) == [labels[i] + labels[i + 1] for i in change]
    step = times[1] - times[0]
    assert np.all(found >= times[change] - 0.1 * step)
    assert np.all(found <= times[change + 1] + 0.1 * step)


# Solar eclipses: total on 2026-08-12, annular on 2027-02-06
@pytest.mark.parametrize(
    "orbit,transitions",
    [
        (_orbit("2026-08-12"), 4),
        (_orbit("2027-02-06"), 8),
        (_orbit("2026-08-12", 42164, 0.0005, 0.1, ma=100), 2),
    ],
)
def test_moon_eclipse_matches_angles(orbit, transitions):
    times = np.arange(0, 86401, 40.0)
    result = _run(orbit, times * u.s, {MOON: True})
    labels = _sunlight(result.states)
    assert len(result.events[MOON]) == transitions
    _check(result.events[MOON], MOON, orbit.time, times, labels)
    assert np.all(result.states.aux[MOON] == labels)


@functools.cache
def _short_total():
    """A low orbit that crosses the Moon's umbra 20 minutes after it starts."""
    middle = tell.abstime("2026-08-12T17:46:00")
    sun, moon = (
        body_position(name, middle, frame="EME2000").position_vector.to_value(u.km)
        for name in ("Sun", "Moon")
    )
    axis = (moon - sun) / np.linalg.norm(moon - sun)
    along = sun @ axis
    radius = 6920.0
    position = sun - (along + np.sqrt(along**2 - sun @ sun + radius**2)) * axis
    east = np.cross([0, 0, 1], position)
    velocity = east / np.linalg.norm(east) * np.sqrt(398600.4418 / radius)
    state = tell.pvtcart((position * u.km, velocity * u.km / u.s), middle)
    return _run(state, -20 * u.min).final_state


def test_short_total_eclipse():
    """Umbra for less than the 60 s between checks for the Earth's shadow."""
    start = _short_total()
    times = np.arange(0, 2700.5, 5.0)
    result = _run(start, times * u.s, {MOON: [True, True]})
    table = result.events[MOON]
    _check(table, MOON, start.time, times, _sunlight(result.states))
    assert list(table.aux[MOON]) == ["sp", "pu", "up", "ps"]
    umbra = (table.time[2] - table.time[1]).to_value(u.s)
    assert 20 < umbra < 40


@pytest.mark.parametrize("offset", [0, 15, 30, 45])
def test_short_total_eclipse_found_from_any_start(offset):
    """Checks at a fixed 60 s would miss the umbra from some of these."""
    start = _run(_short_total(), offset * u.s).final_state if offset else _short_total()
    table = _run(start, 40 * u.min, {MOON: [True, False]}).events[MOON]
    assert list(table.aux[MOON]) == ["su", "us"]


@pytest.mark.parametrize(
    "request_,labels",
    [([True, False], ["su", "us"]), ([False, True], ["sp", "ps"]), ([], None)],
)
def test_umbra_or_penumbra_only(request_, labels):
    result = _run(_short_total(), 45 * u.min, {MOON: request_})
    if labels is None:
        assert MOON not in result.events
    else:
        assert list(result.events[MOON].aux[MOON]) == labels


def test_backward_and_two_step():
    start = _short_total()
    forward = _run(start, 45 * u.min, {MOON: True})
    backward = _run(forward.final_state, -45 * u.min, {MOON: True})
    prepared = tell.prepare(
        start, 45 * u.min, {MOON: True}, propagator="keplerian", output="pvt"
    )
    expected = forward.events[MOON]
    for table in (backward.events[MOON], prepared[MOON]):
        assert list(table.aux[MOON]) == list(expected.aux[MOON])
        assert np.all(abs((table.time - expected.time).to_value(u.s)) < 1e-3)


def test_earth_and_moon_are_separate():
    orbit = _orbit("2026-08-12")
    both = _run(orbit, 1 * u.day, {"eclipse": True, MOON: True})
    earth = _run(orbit, 1 * u.day, {"eclipse": [True, True]})
    moon = _run(orbit, 1 * u.day, {MOON: [True, True]})
    assert "sun transition" not in moon.events
    assert MOON not in earth.events
    for name, one in (("sun transition", earth), (MOON, moon)):
        together, alone = both.events[name], one.events[name]
        assert len(together) == len(alone)
        assert np.all(abs((together.time - alone.time).to_value(u.s)) < 1e-3)


def test_no_moon_eclipse():
    result = _run(_orbit("2026-08-20"), 1 * u.day, {MOON: True})
    assert result.events[MOON] is None
    assert result.final_state.aux[MOON] == "s"


def test_moon_eclipse_in_lunar_orbit():
    """Once an orbit, in the shadow behind the Moon."""
    frame = tell.FrameDescriptor("Moon", "ICRF", tell.FrameKind.INERTIAL)
    speed = np.sqrt(4902.8 / 1937.4)
    start = tell.pvtcart(
        ([1937.4, 0, 0] * u.km, [0, speed, 0] * u.km / u.s),
        tell.abstime("2026-03-01"),
        frame=frame,
    )
    times = np.arange(0, 3.5 * 3600 + 1, 5.0)
    result = tell.propagate(
        start, times * u.s, forceenv=BODIES, events={MOON: True}, output="pvt"
    )
    labels = _sunlight(result.states)
    assert len(result.events[MOON]) >= 4
    _check(result.events[MOON], MOON, start.time, times, labels)


@pytest.mark.parametrize("key", ["eclipse", MOON])
@pytest.mark.parametrize("value", [[True], [1, 0], "umbra", {"umbra": True}])
def test_bad_eclipse_requests(key, value):
    with pytest.raises(ValueError, match=f"{key} must be empty, True or a pair"):
        _run(_orbit("2026-08-12"), 1 * u.hour, {key: value})


def test_beta_matches_geometry():
    orbit = _orbit("2026-01-01", 7100, inc=98, raan=50)
    times = np.arange(0, 365.01, 1) * 86400
    result = _run(orbit, times * u.s, {BETA: {"at": 40 * u.deg}})
    labels = np.where(_beta(result.states) > 40, "a", "b")
    _check(result.events[BETA], BETA, orbit.time, times, labels)
    assert list(result.events[BETA].aux[BETA]) == ["ab", "ba"]
    assert np.all(result.states.aux[BETA] == labels)
    np.testing.assert_allclose(_beta(result.events[BETA]), 40, atol=1e-6)


@pytest.mark.parametrize("direction,labels", [("up", ["ba"]), ("down", ["ab"])])
def test_beta_direction_and_stop(direction, labels):
    orbit = _orbit("2026-01-01", 7100, inc=98, raan=50)
    request = {"at": 40 * u.deg, "direction": direction}
    table = _run(orbit, 365 * u.day, {BETA: request}).events[BETA]
    assert list(table.aux[BETA]) == labels
    stopped = _run(orbit, 365 * u.day, {BETA: request | {"stop": True}})
    assert stopped.termination_reason == BETA
    assert abs((stopped.final_state.time - table.time[0]).to_value(u.s)) < 1e-3


@pytest.mark.parametrize("propagator", ["numerical", "dsst", "brouwer-lyddane"])
def test_beta_with_precession(propagator):
    """J2 turns the orbit's plane, which changes beta by degrees a day."""
    orbit = _orbit("2026-01-01")
    options = {"propagator": propagator, "forceenv": tell.setgravity(5, 0)}
    if propagator != "numerical":
        options["state_type"] = "osculating"
    times = np.arange(0, 8 * 86400 + 1, 3600.0)
    result = _run(
        orbit, times * u.s, {BETA: {"at": 20 * u.deg, "stop": False}}, **options
    )
    labels = np.where(_beta(result.states) > 20, "a", "b")
    _check(result.events[BETA], BETA, orbit.time, times, labels)
    backward = _run(
        result.final_state, -8 * u.day, {BETA: {"at": 20 * u.deg}}, **options
    )
    assert list(backward.events[BETA].aux[BETA]) == list(result.events[BETA].aux[BETA])


@pytest.mark.parametrize(
    "value,match",
    [
        ({}, "requires 'at'"),
        (40 * u.deg, "requires 'at'"),
        ({"at": 40 * u.deg, "between": 1}, "valid options"),
        ({"at": 40}, "one angle"),
        ({"at": 40 * u.km}, "one angle"),
        ({"at": [10, 40] * u.deg}, "one angle"),
        ({"at": 90 * u.deg}, "between -90 and 90"),
        ({"at": np.nan * u.deg}, "one angle"),
        ({"at": 40 * u.deg, "direction": "in"}, "'up', 'down'"),
        ({"at": 40 * u.deg, "stop": "yes"}, "True or False"),
    ],
)
def test_bad_beta_requests(value, match):
    with pytest.raises(ValueError, match=match):
        _run(_orbit("2026-01-01"), 1 * u.hour, {BETA: value})


def test_beta_refused_for_multibody():
    with pytest.raises(ValueError, match="beta angle.*not supported for multibody"):
        tell.propagate(
            _orbit("2026-01-01").pvt(),
            1 * u.hour,
            forceenv=BODIES,
            events={BETA: {"at": 40 * u.deg}},
        )
