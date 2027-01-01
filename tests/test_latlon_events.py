"""Crossings of a latitude or longitude, and ranges."""

import functools

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell

STEP = 20


def _orbit(sma=6920, ecc=0.001, inc=51.6):
    return tell.kepler(
        {
            "sma": sma * u.km,
            "ecc": ecc,
            "inc": inc * u.deg,
            "argper": 30 * u.deg,
            "raan": 10 * u.deg,
            "ma": 5 * u.deg,
        },
        tell.sample_orbit("leo2").time,
    )


ORBITS = {
    "low": _orbit(),
    "sun-synchronous": _orbit(7100, inc=98),
    "polar": _orbit(7100, inc=90),
    "Molniya": _orbit(26560, 0.72, 63.4),
    "geosynchronous": _orbit(42164, 0.01, 5),
}


def _run(events, time=1 * u.day, orbit="low", **kwargs):
    options = {"propagator": "keplerian", "output": "pvt"} | kwargs
    return tell.propagate(ORBITS[orbit], time, events=events, **options)


def _degrees(states):
    """Geodetic latitude and longitude, without the events code."""
    point = tell.earth_fixed_to_geodetic(states)
    return [point[name].to_value(u.deg) for name in ("latitude", "longitude")]


def _east_of(longitude, limit):
    """Degrees east of ``limit``, from -180 to 180."""
    return (longitude - limit + 180) % 360 - 180


@functools.cache
def _sampled(orbit):
    """Latitude and longitude every ``STEP`` for a day, without events."""
    return _degrees(_run(None, np.arange(0, 86401, STEP) * u.s, orbit).states)


def _check(orbit, key, request_, state, labels, ignore=None):
    """Compare a day's events with changes of ``state`` between samples."""
    change = np.flatnonzero(np.diff(state.astype(int)))
    if ignore is not None:
        change = change[~ignore[change]]
    table = _run({key: request_}, orbit=orbit).events[key]
    if not len(change):
        assert table is None
        return
    found = (table.time - ORBITS[orbit].time).to_value(u.s)
    if orbit == "polar" and "between" in request_:
        # Over a pole the longitude sweeps half a circle in about a second,
        # and can go through a range between two samples. So only check that
        # the events before each sample lead to its state.
        before = np.searchsorted(found, np.arange(len(state)) * STEP)
        np.testing.assert_array_equal(state, state[0] ^ (before % 2 == 1))
        return
    assert len(table) == len(change)
    np.testing.assert_allclose(found, (change + 0.5) * STEP, atol=STEP / 2 + 0.01)
    assert list(table.aux[key]) == [
        labels if state[i + 1] else labels[::-1] for i in change
    ]


def _inside(longitude, low, high):
    return (longitude - low) % 360 < (high - low) % 360


@pytest.mark.parametrize("orbit", ORBITS)
def test_latitude_matches_samples(orbit):
    latitude = _sampled(orbit)[0]
    for limit in (-3, 20):
        _check(orbit, "latitude", {"at": limit * u.deg}, latitude > limit, "sn")
    for low, high in ((-10, 30), (20, 90), (-90, 2)):
        inside = (latitude > low) & (latitude < high)
        _check(orbit, "latitude", {"between": [low, high] * u.deg}, inside, "ny")


@pytest.mark.parametrize("orbit", ORBITS)
def test_longitude_matches_samples(orbit):
    longitude = _sampled(orbit)[1]
    for limit in (-77, 0, 179):
        east = _east_of(longitude, limit)
        opposite = np.abs(np.diff(east)) > 180
        _check(orbit, "longitude", {"at": limit * u.deg}, east > 0, "we", opposite)
    for low, high in ((-90, -50), (-20, 20), (160, -160), (100, 20), (200, 340)):
        inside = _inside(longitude, low, high)
        _check(orbit, "longitude", {"between": [low, high] * u.deg}, inside, "ny")


def test_sample_labels():
    times = np.arange(0, 86401, 300) * u.s
    events = {
        "latitude": {"at": 20 * u.deg},
        "longitude": {"between": [160, -160] * u.deg},
    }
    states = _run(events, times).states
    latitude, longitude = _degrees(states)
    np.testing.assert_array_equal(states.aux["latitude"] == "n", latitude > 20)
    np.testing.assert_array_equal(
        states.aux["longitude"] == "y", _inside(longitude, 160, -160)
    )
    events = {
        "latitude": {"between": [-10, 30] * u.deg},
        "longitude": {"at": 160 * u.deg},
    }
    states = _run(events, times).states
    np.testing.assert_array_equal(
        states.aux["latitude"] == "y", (latitude > -10) & (latitude < 30)
    )
    assert "longitude" not in states.aux


def test_location_at_events():
    table = _run({"latitude": {"at": 20 * u.deg}}).events["latitude"]
    np.testing.assert_allclose(_degrees(table)[0], 20, atol=1e-6)
    table = _run({"longitude": {"between": [160, -160] * u.deg}}).events["longitude"]
    edge = np.where(table.aux["longitude"] == "ny", 160, -160)
    np.testing.assert_allclose(_east_of(_degrees(table)[1], edge), 0, atol=1e-6)


@pytest.mark.parametrize("key", ["latitude", "longitude"])
def test_narrow_range(key):
    """A low orbit crosses a fifth of a degree in about 3 s."""
    middle = {"latitude": 20, "longitude": -77}[key]
    narrow = _run({key: {"between": [middle - 0.1, middle + 0.1] * u.deg}}).events[key]
    crossing = _run({key: {"at": middle * u.deg}}).events[key]
    assert len(narrow) == 2 * len(crossing) >= 20
    assert list(narrow.aux[key]) == ["ny", "yn"] * len(crossing)
    gaps = (narrow.time[1::2] - narrow.time[::2]).to_value(u.s)
    assert gaps.max() < 15


@pytest.mark.parametrize(
    "key,request_,direction,label",
    [
        ("latitude", {"at": 20 * u.deg}, "up", "sn"),
        ("latitude", {"at": 20 * u.deg}, "down", "ns"),
        ("latitude", {"between": [0, 20] * u.deg}, "in", "ny"),
        ("latitude", {"between": [0, 20] * u.deg}, "out", "yn"),
        ("longitude", {"at": -77 * u.deg}, "up", "we"),
        ("longitude", {"between": [-90, -50] * u.deg}, "in", "ny"),
        ("longitude", {"between": [-90, -50] * u.deg}, "out", "yn"),
    ],
)
@pytest.mark.parametrize("backward", [False, True])
def test_direction_and_stop(key, request_, direction, label, backward):
    span = (-1 if backward else 1) * 6 * u.hour
    options = request_ | {"direction": direction}
    table = _run({key: options}, span).events[key]
    assert len(table) >= 2
    assert set(table.aux[key]) == {label}
    stopped = _run({key: options | {"stop": True}}, span)
    assert stopped.termination_reason == key
    start = ORBITS["low"].time
    nearest = min(table.time, key=lambda time: abs((time - start).to_value(u.s)))
    assert abs((stopped.final_state.time - nearest).to_value(u.s)) < 1e-3


def test_opposite_meridian_does_not_stop():
    """A prograde low orbit never crosses a meridian westward."""
    options = {"at": -77 * u.deg, "direction": "down", "stop": True}
    result = _run({"longitude": options})
    assert result.termination_reason == "completed"
    assert result.events["longitude"] is None


@pytest.mark.parametrize("propagator", ["numerical", "dsst", "multibody", "prepare"])
def test_propagators(propagator):
    events = {
        "latitude": {"at": 20 * u.deg},
        "longitude": {"between": [-20, 20] * u.deg},
    }
    orbit, span = ORBITS["low"], 4 * u.hour
    if propagator == "prepare":
        found = tell.prepare(orbit, span, events, propagator="keplerian", output="pvt")
    else:
        environment = tell.setgravity(2, 0)
        if propagator == "multibody":
            orbit = orbit.pvt()
            environment = tell.ForceEnvironment(
                point_mass_bodies=("Sun", "Earth", "Moon")
            )
        found = tell.propagate(
            orbit,
            span,
            events=events,
            propagator=propagator,
            forceenv=environment,
            output="pvt",
        ).events
    reference = _run(events, span).events
    for key in events:
        assert list(found[key].aux[key]) == list(reference[key].aux[key])
        shift = (found[key].time - reference[key].time).to_value(u.s)
        assert np.abs(shift).max() < 60


@pytest.mark.parametrize(
    "key,value,match",
    [
        ("latitude", 20 * u.deg, "either 'at' or 'between'"),
        ("latitude", {"at": 1 * u.deg, "between": [1, 2] * u.deg}, "either"),
        ("longitude", {"stop": True}, "either"),
        ("longitude", {"at": 20}, "one angle"),
        ("longitude", {"at": 20 * u.km}, "one angle"),
        ("latitude", {"at": [1, 2] * u.deg}, "one angle"),
        ("latitude", {"at": 90 * u.deg}, "between -90 and 90"),
        ("latitude", {"between": 20 * u.deg}, "two angles"),
        ("latitude", {"between": [30, -10] * u.deg}, "southern and then"),
        ("latitude", {"between": [-90, 90] * u.deg}, "not both poles"),
        ("longitude", {"between": [-180, 180] * u.deg}, "different meridians"),
        ("longitude", {"at": 400 * u.deg}, "-360 to 360"),
        ("latitude", {"at": 1 * u.deg, "direction": "in"}, "'up', 'down'"),
        ("latitude", {"between": [1, 2] * u.deg, "direction": "up"}, "'in', 'out'"),
        ("latitude", {"at": 1 * u.deg, "stop": 1}, "True or False"),
    ],
)
def test_bad_requests(key, value, match):
    with pytest.raises(ValueError, match=match):
        _run({key: value}, 1 * u.hour)
