"""The circular restricted three-body problem, and JPL's periodic orbits (#130)."""

import io
import json
import pickle
import urllib.error

import astropy.units as u
import numpy as np
import pytest

from tellurion import cr3bp
from tellurion.core import periodic_orbits as jpl

MOON = cr3bp.SYSTEMS["earth-moon"]
# JPL's southern L2 halo orbit with a period of 6.56 days
HALO = [1.0196625817475922, 0, -0.18041918731575562, 0, -0.098059824670690757, 0]
PERIOD, JACOBI, STABILITY = 1.4799795545729917, 3.04890858931598, 1.25535328218046


def halo():
    return cr3bp.StateT("earth-moon", HALO[:3], HALO[3:])


def test_periodic_orbit_closes():
    start = halo()
    path = cr3bp.propagate(start, np.array([0, 0.5, 1]) * PERIOD * MOON.time)
    assert np.linalg.norm(path.pos[-1] - start.pos) < 1 * u.m
    assert np.linalg.norm(path.pos[1] - start.pos) > 10000 * u.km
    assert u.allclose(path.time, np.array([0, 0.5, 1]) * PERIOD * MOON.time)
    assert np.allclose(path.jacobi, JACOBI, rtol=0, atol=1e-11)


def test_orbit_near_the_smaller_body():
    # Close to the Moon, its gravity alone gives nearly a circle. Its GM is the
    # mass ratio, in normalized units. In the turning frame, subtract the turn
    radius = 0.005
    speed = np.sqrt(MOON.mass_ratio / radius)
    start = cr3bp.StateT(
        MOON, [1 - MOON.mass_ratio + radius, 0, 0], [0, speed - radius, 0]
    )
    period = 2 * np.pi * np.sqrt(radius**3 / MOON.mass_ratio)
    path = cr3bp.propagate(start, np.linspace(0, period, 9))
    distance = np.linalg.norm(path.pos - MOON.secondary, axis=-1)
    assert u.allclose(distance, radius * MOON.length, rtol=1e-3)
    # A quarter of the way, it is ahead of the Moon in its orbit
    assert path.pos[2, 1] > 0.99 * radius * MOON.length


def test_backward_and_in_any_order():
    start = halo()
    later = cr3bp.propagate(start, 2 * u.day)
    assert later.isscalar and later.time == 2 * u.day
    back = cr3bp.propagate(later, [1, -2, 0] * u.day)
    assert np.linalg.norm(back.pos[1] - start.pos) < 1 * u.m
    assert u.allclose(back.time, [3, 0, 2] * u.day, atol=1 * u.us)
    assert u.allclose(back.pos[2], later.pos)
    assert np.linalg.norm(back.pos[0] - cr3bp.propagate(start, 3 * u.day).pos) < 1 * u.m


@pytest.mark.parametrize(
    ("name", "x"),
    # From JPL's answers for these systems, normalized
    [
        ("earth-moon", (0.836915125772357, 1.15568216544488, -1.00506264581028)),
        ("sun-earth", (0.989970922056916, 1.01009043578556, -1.00000127258333)),
        ("sun-mars", (0.995251326846093, 1.00476310673934, -1.00000013446479)),
        ("mars-phobos", (0.998249821501471, 1.00175219070903, -1.00000000671284)),
    ],
)
def test_libration_points(name, x):
    system = cr3bp.SYSTEMS[name]
    points = system.libration_points
    assert list(points) == ["L1", "L2", "L3", "L4", "L5"]
    for point, value in zip(("L1", "L2", "L3"), x, strict=True):
        assert u.allclose(points[point], [value, 0, 0] * system.length, rtol=1e-11)
    for point, side in (("L4", 1), ("L5", -1)):
        corner = [0.5 - system.mass_ratio, side * np.sqrt(0.75), 0] * system.length
        assert u.allclose(points[point], corner)
    still = cr3bp.propagate(cr3bp.StateT(system, points["L4"], [0, 0, 0]), 1.0)
    assert u.allclose(still.pos, points["L4"], atol=1 * u.km)


def test_system():
    assert u.isclose(MOON.period, 27.8512 * u.day, rtol=1e-5)
    assert u.isclose(np.linalg.norm(MOON.secondary - MOON.primary), MOON.length)
    for ratio in (0, 0.6):
        with pytest.raises(ValueError, match="mass_ratio"):
            cr3bp.System("A-B", ratio, 1 * u.km, 1 * u.s)
    with pytest.raises(TypeError, match="length must be a quantity"):
        cr3bp.System("A-B", 0.1, 1, 1 * u.s)
    with pytest.raises(ValueError, match="time must be one positive"):
        cr3bp.System("A-B", 0.1, 1 * u.km, 0 * u.s)


def test_state():
    states = cr3bp.StateT(
        "Earth-Moon", [[0.8, 0, 0], [0.9, 0, 0]], np.ones((2, 3)) * u.m / u.s, [0, 1]
    )
    assert len(states) == 2
    assert u.allclose(states.pos[0, 0], 0.8 * MOON.length)
    assert u.allclose(states.vel, 1 * u.m / u.s)
    assert states[1].isscalar and states[1].time == MOON.time
    assert np.allclose(states[1].normalized[:3], [0.9, 0, 0])
    table = states.ephemeris()
    assert table.colnames == ["time", "x", "y", "z", "vx", "vy", "vz"]
    assert len(table) == 2 and len(states[0].ephemeris()) == 1
    assert u.allclose(pickle.loads(pickle.dumps(states)).pos, states.pos)


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (("mars-moon", [1, 0, 0], [0, 0, 0]), "unknown system"),
        (("earth-moon", [1, 0], [0, 0]), "x, y and z"),
        (("earth-moon", [1, 0, 0], [[0, 0, 0]]), "same shape"),
        (("earth-moon", [1, 0, 0], [0, 0, 0], [1, 2]), "one value per state"),
        (("earth-moon", [np.nan, 0, 0], [0, 0, 0]), "finite"),
        (("earth-moon", [1, 0, 0] * u.s, [0, 0, 0]), "pos must be in a unit"),
    ],
)
def test_invalid_state(args, message):
    with pytest.raises(ValueError, match=message):
        cr3bp.StateT(*args)


def test_invalid_propagation():
    with pytest.raises(TypeError, match="initial must be one"):
        cr3bp.propagate(HALO, 1)
    for times in ([], np.inf, [[1]]):
        with pytest.raises(ValueError, match="times must be"):
            cr3bp.propagate(halo(), times)


def test_through_a_body():
    # Falls straight into the Moon
    start = cr3bp.StateT(MOON, MOON.secondary + [1, 0, 0] * u.km, [0, 0, 0])
    with pytest.raises(RuntimeError, match="close to the center of a body"):
        cr3bp.propagate(start, 1)


FIELDS = ["x", "y", "z", "vx", "vy", "vz", "jacobi", "period", "stability"]
ROW = [str(value) for value in [*HALO, JACOBI, PERIOD, STABILITY]]
SYSTEM = {
    "name": "Earth-Moon",
    "mass_ratio": "1.215058560962404e-02",
    "lunit": "389703.264829278",
    "tunit": "382981.289129055",
}


@pytest.fixture
def service(monkeypatch):
    """JPL's service, with an answer to set and the requests it got."""

    class Service:
        answers = [
            {"count": "2", "fields": FIELDS, "data": [ROW, ROW], "system": SYSTEM}
        ]
        asked = []

    def urlopen(url, timeout):
        service.asked.append(url.partition("?")[2])
        answer = service.answers[min(len(service.asked), len(service.answers)) - 1]
        if isinstance(answer, Exception):
            raise answer
        return io.BytesIO(json.dumps(answer).encode())

    service = Service()
    service.asked = []
    monkeypatch.setattr(jpl.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(jpl.time, "sleep", lambda seconds: None)
    return service


def error(code, body="{}"):
    return urllib.error.HTTPError("", code, "", {}, io.BytesIO(body.encode()))


def test_periodic_orbits(service):
    orbits = cr3bp.periodic_orbits("earth-moon", "halo", point="L2", branch="S")
    assert service.asked == ["sys=earth-moon&family=halo&libr=2&branch=S"]
    assert len(orbits) == 2 and orbits.system == MOON
    orbit = orbits[0]
    assert np.allclose(orbit.normalized, HALO)
    assert u.isclose(orbit.period, 6.56 * u.day, rtol=1e-4)
    assert orbit.stability == STABILITY
    assert np.isclose(orbit.jacobi, JACOBI, rtol=1e-12)
    assert orbit.family == "halo"
    assert "1 halo orbit>" in repr(orbit) and "2 halo orbits>" in repr(orbits)
    assert orbits.ephemeris().colnames[:4] == ["period", "jacobi", "stability", "x"]
    assert len(orbits[orbits.stability > 2]) == 0
    end = cr3bp.propagate(orbit, orbit.period)
    assert np.linalg.norm(end.pos - orbit.pos) < 1 * u.m


@pytest.mark.parametrize(
    ("family", "options", "query"),
    [
        ("DRO", {}, "family=dro"),
        ("distant retrograde", {"period": [0, 1]}, "family=dro&periodmax=1.0"),
        ("lpo", {"branch": "e"}, "family=lpo&branch=E"),
        ("resonant", {"branch": "1:2"}, "family=resonant&branch=12"),
        ("long period", {"point": "L4"}, "family=longp&libr=4"),
        ("dpo", {"jacobi": [2, np.inf]}, "family=dpo&jacobimin=2"),
        ("dpo", {"stability": [0, 1.5]}, "family=dpo&stabmax=1.5"),
    ],
)
def test_what_is_asked(service, family, options, query):
    cr3bp.periodic_orbits("earth-moon", family, **options)
    assert service.asked == [f"sys=earth-moon&{query}"]


def test_period_with_a_unit(service):
    limits = [1, 2] * MOON.time.to(u.day)
    cr3bp.periodic_orbits("earth-moon", "dro", period=limits)
    values = [float(x.partition("=")[2]) for x in service.asked[0].split("&")[2:]]
    assert np.allclose(values, [1, 2])


@pytest.mark.parametrize(
    ("family", "options", "message"),
    [
        ("square", {}, "unknown family"),
        ("halo", {"branch": "N"}, "halo orbits need point: L1, L2, L3"),
        ("halo", {"point": "L4", "branch": "N"}, "need point"),
        ("halo", {"point": "L1"}, "halo orbits need branch: N, S"),
        ("dro", {"point": "L1"}, "have no point"),
        ("resonant", {}, "such as '1:2'"),
        ("dro", {"period": [2, 1]}, "period must be a lowest"),
        ("dro", {"jacobi": 3}, "jacobi must be a lowest"),
    ],
)
def test_invalid_request(service, family, options, message):
    with pytest.raises(ValueError, match=message):
        cr3bp.periodic_orbits("earth-moon", family, **options)
    assert not service.asked


def test_another_system(service):
    other = cr3bp.System("Earth-Moon", 0.0123, 384400 * u.km, 4.35 * u.day)
    with pytest.raises(ValueError, match="JPL has no periodic orbits for this"):
        cr3bp.periodic_orbits(other, "dro")


def test_nothing_found(service):
    limits = {"period": [1, 2], "jacobi": [3.0, 3.1], "stability": ["1", "600"]}
    service.answers = [{"count": "0", "limits": limits, "system": SYSTEM}]
    with pytest.raises(ValueError, match="periods from 4.433 to 8.865 days, Jacobi"):
        cr3bp.periodic_orbits("earth-moon", "dro", period=[3, 4])


def test_service_is_asked_again(service):
    service.answers = [error(502), error(503), *service.answers]
    assert len(cr3bp.periodic_orbits("earth-moon", "dro")) == 2
    assert len(service.asked) == 3


def test_service_fails(service):
    service.answers = [error(502)]
    with pytest.raises(ConnectionError, match="error 502"):
        cr3bp.periodic_orbits("earth-moon", "dro")
    service.answers = [error(400, '{"message": "no good"}')]
    with pytest.raises(ValueError, match="no good"):
        cr3bp.periodic_orbits("earth-moon", "dro")
    service.answers = [urllib.error.URLError("no network")]
    with pytest.raises(ConnectionError, match="can't reach"):
        cr3bp.periodic_orbits("earth-moon", "dro")
