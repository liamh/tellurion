"""Stops at the surfaces of bodies in multibody propagation."""

import functools

import astropy.units as u
import numpy as np
import pytest
from astropy.time import Time

import tellurion as tell
from tellurion.teach import body_position

COLLISION = "collision"
T0 = tell.abstime("2026-03-01")
MOON = tell.FrameDescriptor("Moon", "ICRF", tell.FrameKind.INERTIAL)
SUN = tell.FrameDescriptor("Sun", "ICRF", tell.FrameKind.INERTIAL)
EARTH = tell.FrameDescriptor("Earth", "GCRF", tell.FrameKind.INERTIAL)
BODIES = ("Sun", "Earth", "Moon")
MOON_RADIUS = 1737.4  # km
MOON_MU = 4902.8  # km^3/s^2


def _flyby(periapsis, v_infinity, distance, mu, frame):
    """Inbound on a hyperbola about the origin of ``frame`` (km, s)."""
    ecc = 1 + periapsis * v_infinity**2 / mu
    momentum = np.sqrt(mu * periapsis * (1 + ecc))
    anomaly = -np.arccos((momentum**2 / mu / distance - 1) / ecc)
    cos, sin = np.cos(anomaly), np.sin(anomaly)
    position = np.array([cos, sin, 0]) * distance
    velocity = np.array([-sin, ecc + cos, 0]) * mu / momentum
    return tell.pvtcart((position * u.km, velocity * u.km / u.s), T0, frame=frame)


IMPACT = _flyby(300, 2.5, 60000, MOON_MU, MOON)
MISS = _flyby(2500, 2.5, 60000, MOON_MU, MOON)


def _run(start, time, events=None, bodies=BODIES, **kwargs):
    options = {"output": "pvt", "frame": start.frame} | kwargs
    env = tell.ForceEnvironment(point_mass_bodies=bodies)
    return tell.propagate(start, time, forceenv=env, events=events, **options)


def _distance(states):
    return np.linalg.norm(states.position_vector.to_value(u.km), axis=-1)


def test_stops_at_the_moon_by_default():
    result = _run(IMPACT, np.arange(1, 25) * u.hour)
    assert result.termination_reason == COLLISION
    assert list(result.events) == [COLLISION]
    event = result.events[COLLISION]
    assert list(event.aux[COLLISION]) == ["Moon"]
    assert abs((event.time[0] - result.final_state.time).to_value(u.s)) < 1e-6
    assert _distance(result.final_state) == pytest.approx(MOON_RADIUS, abs=1e-5)
    assert len(result.states) + len(result.unreached_times) == 25
    assert np.all(_distance(result.states) > MOON_RADIUS)


@pytest.mark.parametrize("mode", ["callback", "ephemeris"])
def test_modes(mode):
    times = []
    options = {"callback": lambda state, _: times.append(state.time)}
    result = _run(
        IMPACT,
        np.arange(1, 13) * u.hour,
        mode=mode,
        **(options if mode == "callback" else {}),
    )
    assert result.termination_reason == COLLISION
    if mode == "callback":
        assert max(times) < result.final_state.time
    else:
        assert result.trajectory.end_time == result.final_state.time


def test_two_step():
    env = tell.ForceEnvironment(point_mass_bodies=BODIES)
    generator = tell.prepare(IMPACT, 1 * u.day, forceenv=env, output="pvt")
    assert generator["termination_reason"] == COLLISION
    assert list(generator[COLLISION].aux[COLLISION]) == ["Moon"]
    with pytest.raises(ValueError, match="stopped at event 'collision'"):
        tell.propagate(generator, 20 * u.hour)


def test_altitude_limits():
    high = _run(MISS, 1 * u.day, {COLLISION: {"moon": 1000 * u.km}})
    assert high.termination_reason == COLLISION
    assert _distance(high.final_state) == pytest.approx(MOON_RADIUS + 1000, abs=1e-5)
    for events in (None, {COLLISION: True}, {COLLISION: {"Sun": 1 * u.km}}):
        result = _run(MISS, 1 * u.day, events)
        assert result.termination_reason == "completed"
        assert COLLISION not in result.events
        # The others keep their limits
        assert _run(IMPACT, 1 * u.day, events).termination_reason == COLLISION


@pytest.mark.parametrize("value", [False, None, {"Moon": None}])
def test_limits_off(value):
    result = _run(IMPACT, 1 * u.day, {COLLISION: value})
    assert result.termination_reason == "completed"
    assert result.events == {}


def test_backward():
    past = _run(MISS, 1 * u.day).final_state
    backward = _run(past, -1 * u.day, {COLLISION: {"Moon": 1000 * u.km}})
    assert backward.termination_reason == COLLISION
    assert list(backward.events[COLLISION].aux[COLLISION]) == ["Moon"]
    assert _distance(backward.final_state) == pytest.approx(
        MOON_RADIUS + 1000, abs=1e-5
    )


@functools.cache
def _closest(name):
    """A flyby and its least distance, by sampling around it."""
    start, span, bodies = {
        "Moon": (_flyby(1837, 20, 60000, MOON_MU, MOON), 7000, BODIES),
        "Sun": (_flyby(8e5, 5, 6e7, 1.3271244e11, SUN), 1.5e6, ("Sun",)),
    }[name]
    low, high = 0, span
    for _ in range(4):
        times = np.linspace(low, high, 201)
        distance = _distance(
            _run(start, times * u.s, {COLLISION: False}, bodies).states
        )
        least = np.clip(distance.argmin(), 1, len(times) - 2)
        low, high = times[least - 1], times[least + 1]
    return start, span, bodies, distance.min()


@pytest.mark.parametrize("name,radius", [("Moon", MOON_RADIUS), ("Sun", 695700.0)])
@pytest.mark.parametrize("depth", [100, 1, -1])
def test_fast_flybys(name, radius, depth):
    """At 20 km/s, 1 km below the Moon's limit lasts only about 6 s."""
    start, span, bodies, least = _closest(name)
    limit = (least + depth - radius) * u.km
    result = _run(start, span * u.s, {COLLISION: {name: limit}}, bodies)
    expected = COLLISION if depth > 0 else "completed"
    assert result.termination_reason == expected


def test_earth_has_the_reentry_limit():
    falling = tell.pvtcart(
        ([20000, 0, 0] * u.km, [0, 1, 0] * u.km / u.s), T0, frame=EARTH
    )
    result = _run(falling, 1 * u.day)
    assert result.termination_reason == "reentry"
    altitude = tell.earth_fixed_to_geodetic(result.final_state)["altitude"]
    assert altitude.to_value(u.km) == pytest.approx(125, abs=1e-3)
    lower = _run(falling, 1 * u.day, {"reentry": 50 * u.km})
    assert lower.final_state.time > result.final_state.time
    without = _run(falling, 1 * u.hour, {"reentry": None})
    assert without.termination_reason == "completed"
    # No limit for a body that doesn't attract
    alone = _run(falling, 1 * u.hour, None, ("Sun", "Moon"))
    assert alone.termination_reason == "completed"


def test_reentry_intervals_miss_nothing():
    """A perigee from a high ellipse, just below or above the limit."""
    start = tell.kepler(
        {
            "altper": 300 * u.km,
            "altapo": 100000 * u.km,
            "inc": 20 * u.deg,
            "raan": 0 * u.deg,
            "argper": 0 * u.deg,
            "ma": 180 * u.deg,
        },
        T0,
    ).pvt()
    start.frame = tell.FrameDescriptor("Earth", "EME2000")
    low, high = 0, 2 * 86400
    for _ in range(3):
        times = np.linspace(low, high, 201)
        states = _run(start, times * u.s, {"reentry": None}).states
        altitude = tell.earth_fixed_to_geodetic(states)["altitude"].to_value(u.km)
        least = np.clip(altitude.argmin(), 1, len(times) - 2)
        low, high = times[least - 1], times[least + 1]
    for depth, expected in ((1, "reentry"), (-1, "completed")):
        limit = (altitude.min() + depth) * u.km
        result = _run(start, 2 * u.day, {"reentry": limit})
        assert result.termination_reason == expected


def test_start_at_and_below_the_surface():
    def start(height):
        position = [MOON_RADIUS + height, 0, 0] * u.km
        return tell.pvtcart((position, [2, 1, 0] * u.km / u.s), T0, frame=MOON)

    assert _run(start(0), 1 * u.hour).termination_reason == "completed"
    with pytest.raises(ValueError, match="below the collision limit of Moon"):
        _run(start(-1), 1 * u.hour)
    below = _run(start(-1), 1 * u.hour, {COLLISION: {"Moon": None}})
    assert below.termination_reason == "completed"


def test_jupiter():
    """A body other than the Sun and Moon, started at rest relative to it."""
    times = Time([T0 - 30 * u.s, T0, T0 + 30 * u.s])
    position = body_position("Jupiter", times, frame="GCRF").position_vector
    velocity = (position[2] - position[0]) / (60 * u.s)
    start = tell.pvtcart(
        (position[1] + [200000, 0, 0] * u.km, velocity), T0, frame=EARTH
    )
    result = _run(start, 1 * u.day, None, ("Sun", "Jupiter"))
    assert result.termination_reason == COLLISION
    assert list(result.events[COLLISION].aux[COLLISION]) == ["Jupiter"]
    end = result.final_state
    center = body_position("Jupiter", end.time, frame="GCRF").position_vector
    distance = np.linalg.norm((end.position_vector - center).to_value(u.km))
    assert distance == pytest.approx(71492, abs=0.1)


@pytest.mark.parametrize(
    "value,match",
    [
        ("Moon", "True, False or a dictionary"),
        (50 * u.km, "True, False or a dictionary"),
        ({"Moon": 50}, "nonnegative altitude"),
        ({"Moon": -1 * u.km}, "nonnegative altitude"),
        ({"Moon": 50 * u.s}, "nonnegative altitude"),
        ({"Moon": np.nan * u.km}, "nonnegative altitude"),
        ({"Earth": 50 * u.km}, "'reentry'"),
        ({"Mars": 50 * u.km}, "not among the run's bodies.*Sun, Moon"),
    ],
)
def test_bad_requests(value, match):
    with pytest.raises(ValueError, match=match):
        _run(MISS, 1 * u.hour, {COLLISION: value})


def test_only_for_multibody():
    with pytest.raises(ValueError, match="only for multibody"):
        tell.propagate(tell.sample_orbit("leo2"), 1 * u.hour, events={COLLISION: True})


def _toward_moon(state, speed):
    """A burn that leaves only ``speed`` (km/s), straight at the Moon."""
    r = state.position_vector.to_value(u.km)
    v = state.velocity_vector.to_value(u.km / u.s)
    return (-speed * r / np.linalg.norm(r) - v) * u.km / u.s


@pytest.mark.parametrize("speed", [2.5, 50])
def test_burn_into_the_moon(speed):
    """The fast one arrives much sooner than the orbit before it could have."""
    at = 1 * u.hour
    before = _run(MISS, at).final_state
    burn = tell.Maneuver(at=at, dv=_toward_moon(before, speed), frame="inertial")
    result = _run(MISS, np.arange(1, 25) * u.hour, maneuvers=[burn])
    assert result.termination_reason == COLLISION
    assert _distance(result.final_state) == pytest.approx(MOON_RADIUS, abs=1e-5)
    assert len(result.events["maneuver"]) == 1


def test_burn_away_from_the_moon():
    at = 1 * u.hour
    before = _run(IMPACT, at).final_state
    burn = tell.Maneuver(at=at, dv=_toward_moon(before, -2.5), frame="inertial")
    late = tell.Maneuver(at=12 * u.hour, dv=[0, 1, 0] * u.m / u.s)
    result = _run(IMPACT, 1 * u.day, maneuvers=[burn])
    assert result.termination_reason == "completed"
    # One after the collision isn't applied
    result = _run(IMPACT, 1 * u.day, maneuvers=[late])
    assert result.termination_reason == COLLISION
    assert result.events["maneuver"] is None
