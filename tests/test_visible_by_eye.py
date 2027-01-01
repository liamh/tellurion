"""Passes visible by eye: dark station, dark air on the path, sunlit satellite."""

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import EarthLocation

import tellurion as tell
from tellurion.ork import ensure_orekit_initialized
from tellurion.teach import body_position

ensure_orekit_initialized()

from tellurion.ork.event import by_eye  # noqa: E402

KEY = "visible by eye"
LABEL = f"Kokee {KEY}"
EQUATORIAL, FLATTENING = 6378.137, 1 / 298.257223563


@pytest.fixture
def station():
    return tell.Station(
        tell.lla(22.126 * u.deg, -159.665 * u.deg, 1167 * u.m),
        "Kokee",
        10 * u.deg,
    )


def _run(station, time=1 * u.day, value=None, **kwargs):
    options = {"propagator": "keplerian", "output": "pvt"} | kwargs
    events = {KEY: [station] if value is None else value}
    return tell.propagate(
        tell.sample_orbit("leo2"),
        time,
        events=events | options.pop("more", {}),
        **options,
    )


def _fixed(position):
    itrf = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)
    return position.transform_to(itrf).position_vector.to_value(u.km)


def _in_shadow(points, sun):
    """Whether the ray from each point to the Sun meets the ellipsoid."""
    scale = np.array([1, 1, 1 / (1 - FLATTENING)]) / EQUATORIAL
    p, d = points * scale, sun * scale
    a = np.sum(d * d, axis=-1)
    b = np.sum(p * d, axis=-1)
    c = np.sum(p * p, axis=-1) - 1
    return (b < 0) & (b * b - a * c > 0)


def _expected(states, station, height):
    """The definition, tested all along the line of sight up to ``height`` km."""
    satellite = _fixed(states)
    sun = body_position("sun", states.time, frame="ITRF").position_vector.to_value(u.km)
    sun = sun / np.linalg.norm(sun, axis=-1, keepdims=True)
    site = EarthLocation.from_geodetic(-159.665 * u.deg, 22.126 * u.deg, 1167 * u.m)
    site = np.array([c.to_value(u.km) for c in site.geocentric])
    line = satellite - site
    distance = np.linalg.norm(line, axis=-1)
    elevation = tell.state_to_observation(states.position, station).obs["elev"]
    dark = _in_shadow(np.broadcast_to(site, line.shape), sun)
    axes = np.array([EQUATORIAL, EQUATORIAL, EQUATORIAL * (1 - FLATTENING)]) + height
    for fraction in np.linspace(0, 1, 400) ** 2:
        point = site + line * np.minimum(1, 1500 / distance)[:, None] * fraction
        in_air = np.sum((point / axes) ** 2, axis=-1) < 1
        dark &= _in_shadow(point, sun) | ~in_air
    return (
        (elevation > station.minimum_elevation)
        & dark
        & (np.asarray(states.aux["eclipse"]) != "u")
    )


@pytest.mark.parametrize("height", [0, 35, 80])
def test_labels_match_the_definition(station, height):
    # One pass that ends in the Earth's shadow, and two at dusk, which the
    # height of the dark air shortens or removes
    times = np.concatenate(
        [
            np.arange(a, b, 1 / 360)
            for a, b in ((6.8, 7.1), (199.4, 199.6), (223.2, 223.5))
        ]
    )
    result = _run(
        station,
        times * u.hour,
        {"stations": [station], "dark below": height * u.km},
        more={"eclipse": [True, True]},
    )
    expected = _expected(result.states, station, height)
    actual = np.asarray(result.states.aux[LABEL]) == "y"
    assert actual.any() and not actual.all()
    # A sample within seconds of a transition can fall on either side
    edges = result.events[KEY]["Kokee"].time
    near = np.min(
        [np.abs((result.states.time - t).to_value(u.s)) for t in edges], axis=0
    )
    np.testing.assert_array_equal(actual[near > 2], expected[near > 2])


def test_transitions_bound_the_labels(station):
    day = _run(station, np.arange(0, 86400, 20) * u.s, more={"visibility": [station]})
    table = day.events[KEY]["Kokee"]
    assert list(table.aux[LABEL]) == ["ny", "yn"] * (len(table) // 2)
    inside = np.zeros(len(day.states), bool)
    for start, end in zip(table.time[::2], table.time[1::2], strict=True):
        inside |= (day.states.time > start) & (day.states.time < end)
    np.testing.assert_array_equal(inside, np.asarray(day.states.aux[LABEL]) == "y")
    assert set(np.asarray(day.states.aux["Kokee visibility"])[inside]) == {"y"}
    assert day.termination_reason == "completed"


@pytest.mark.parametrize(
    "elevation,toward,depression",
    [(90, True, 6.0), (10, True, 7.6), (10, False, 4.4)],
)
def test_sun_depression_when_the_air_gets_dark(elevation, toward, depression):
    """The default height against the twilight angles given in the docs."""
    radius = 6378137.0
    shadow = by_eye._Shadow(radius, 0.0)
    el = np.radians(elevation)
    site = (radius, 0.0, 0.0)
    target = (radius + 2e6 * np.sin(el), 2e6 * np.cos(el), 0.0)
    air = by_eye._point_at_height(site, target, radius, radius, 35e3)
    assert np.linalg.norm(air) == pytest.approx(radius + 35e3)

    def depth(degrees):
        angle = np.radians(degrees)
        side = 1 if toward else -1
        return shadow.depth(air, (-np.sin(angle), side * np.cos(angle), 0.0))

    assert depth(depression - 0.1) < 0 < depth(depression + 0.1)


def test_more_dark_air_shortens_the_time(station):
    def minutes(height):
        table = _run(
            station, 10 * u.day, {"stations": [station], "dark below": height}
        ).events[KEY]["Kokee"]
        return np.sum((table.time[1::2] - table.time[::2]).to_value(u.min))

    low, default, high = (minutes(h) for h in (0 * u.km, 35000 * u.m, 80 * u.km))
    assert low > default > high > 0


def test_line_of_sight_ends():
    a, b = 6378e3, 6357e3
    site = (a, 0.0, 0.0)
    assert by_eye._point_at_height(site, (a + 1e3, 0, 0), a, b, 2e3) == (a + 1e3, 0, 0)
    assert by_eye._point_at_height(site, (a + 9e5, 0, 0), a, b, 0.0) == site


def test_backward_matches_forward(station):
    forward = _run(station)
    backward = tell.propagate(
        forward.final_state,
        -1 * u.day,
        propagator="keplerian",
        events={KEY: [station]},
        output="pvt",
    )
    a, b = (run.events[KEY]["Kokee"] for run in (forward, backward))
    assert len(a) == len(b) > 0
    np.testing.assert_allclose((a.time - b.time).to_value(u.s), 0, atol=1e-3)


@pytest.mark.parametrize("mode", ["direct", "ephemeris", "callback"])
def test_modes_and_prepare(station, mode):
    times = [5.2, 5.31, 6.95, 7.1] * u.hour
    samples = []
    callback = (lambda state, _: samples.append(state)) if mode == "callback" else None
    result = _run(station, times, mode=mode, callback=callback, include_init=False)
    prepared = tell.prepare(
        tell.sample_orbit("leo2"),
        7.1 * u.hour,
        events={KEY: [station]},
        propagator="keplerian",
        output="pvt",
    )
    a, b = result.events[KEY]["Kokee"], prepared[KEY]["Kokee"]
    assert len(a) == len(b) == 4
    np.testing.assert_allclose((a.time - b.time).to_value(u.s), 0, atol=1e-3)
    if mode == "callback":
        labels = [str(np.ravel(sample.aux[LABEL])[0]) for sample in samples]
    else:
        labels = list(result.states.aux[LABEL])
    assert labels == ["n", "y", "y", "n"]


@pytest.mark.parametrize("propagator", ["numerical", "dsst", "multibody"])
def test_propagators(station, propagator):
    kwargs = (
        {
            "propagator": "auto",
            "forceenv": tell.ForceEnvironment(
                point_mass_bodies=("Sun", "Earth", "Moon")
            ),
        }
        if propagator == "multibody"
        else {"propagator": propagator, "forceenv": tell.setgravity(4, 4)}
    )
    result = tell.propagate(
        tell.sample_orbit("leo2").pvt(),
        7.5 * u.hour,
        events={KEY: [station]},
        output="pvt",
        **kwargs,
    )
    table = result.events[KEY]["Kokee"]
    assert list(table.aux[LABEL]) == ["ny", "yn", "ny", "yn"]


def test_stations_and_empty_results(station):
    never = tell.Station(station.location, "Never", 90 * u.deg)
    both = _run(station, 6 * u.hour, (station, never))
    assert both.events[KEY]["Never"] is None
    assert len(both.events[KEY]["Kokee"]) == 2
    assert set(both.states.aux) >= {LABEL, f"Never {KEY}"}
    table = _run(station, 6 * u.hour, output="et").events[KEY]["Kokee"]
    assert list(table[LABEL]) == ["ny", "yn"]
    assert KEY not in tell.propagate(tell.sample_orbit("leo2"), 1 * u.min).events
    for off in (None, False):
        assert KEY not in tell.prepare(tell.sample_orbit("leo2"), 1 * u.min, {KEY: off})


@pytest.mark.parametrize(
    "value",
    [
        True,
        "Kokee",
        [None],
        {},
        {"dark below": 35 * u.km},
        {"stations": [], "height": 35 * u.km},
        {"stations": [], "dark below": 35},
        {"stations": [], "dark below": 6 * u.deg},
        {"stations": [], "dark below": -1 * u.km},
        {"stations": [], "dark below": np.inf * u.km},
        {"stations": [], "dark below": [35, 80] * u.km},
    ],
)
def test_invalid_options(value):
    with pytest.raises(ValueError, match=KEY):
        tell.prepare(tell.sample_orbit("leo2"), 1 * u.min, {KEY: value})


def test_duplicate_station_names(station):
    with pytest.raises(ValueError, match=f"{KEY}.*unique"):
        _run(station, 1 * u.min, [station, station])
