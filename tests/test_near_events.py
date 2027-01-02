"""The Sun or Moon near the satellite, seen from a station."""

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import EarthLocation

import tellurion as tell
from tellurion.teach import body_position

EME2000 = tell.FrameDescriptor("Earth", "EME2000")
ITRF = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)
COLLEGE_PARK = tell.Station(
    tell.lla(38.99 * u.deg, -76.94 * u.deg, 50 * u.m), "CP", 10 * u.deg
)


def _run(orbit, time, body="sun", stations=(COLLEGE_PARK,), within=1 * u.deg, **kwargs):
    options = {"propagator": "keplerian", "output": "pvt"} | kwargs
    events = {f"{body} near": {"stations": list(stations), "within": within}}
    return tell.propagate(orbit, time, events=events, **options)


def _geostationary(start):
    """A circular equatorial orbit over 75 deg W."""
    start = tell.abstime(start)
    below = tell.Station(tell.lla(0 * u.deg, -75 * u.deg, 0 * u.m), "below")
    up = tell.site_state(below, start).position_vector.to_value(u.km)
    up = np.array([up[0], up[1], 0.0])
    up /= np.linalg.norm(up)
    radius = 42164.17
    velocity = np.sqrt(398600.4418 / radius) * np.cross([0, 0, 1], up)
    return tell.pvtcart(
        (radius * up * u.km, velocity * u.km / u.s), start, frame=EME2000
    )


def _leo(raan, start="2026-06-20"):
    elements = {
        "sma": 6790 * u.km,
        "ecc": 0.001,
        "inc": 51.6 * u.deg,
        "argper": 30 * u.deg,
        "raan": raan * u.deg,
        "ma": 5 * u.deg,
    }
    return tell.kepler(elements, tell.abstime(start))


def _angles(states, station, body):
    """Separation and both elevations (deg), from positions alone."""
    site = tell.site_state(station, states.time).position_vector.to_value(u.km)
    satellite = states.position_vector.to_value(u.km) - site
    other = body_position(body, states.time, frame="EME2000")
    other = other.position_vector.to_value(u.km) - site
    lat = station.location["latitude"].to_value(u.rad)
    lon = station.location["longitude"].to_value(u.rad)
    up = [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
    up = tell.pvtcart(
        (np.tile(up, (len(states), 1)) * u.km, np.zeros((len(states), 3)) * u.km / u.s),
        states.time,
        frame=ITRF,
    )
    up = up.transform_to(EME2000).position_vector.to_value(u.km)

    def angle(a, b):
        a = a / np.linalg.norm(a, axis=-1, keepdims=True)
        b = b / np.linalg.norm(b, axis=-1, keepdims=True)
        chord = np.linalg.norm(a - b, axis=-1)
        return np.degrees(2 * np.arcsin(np.minimum(chord / 2, 1)))

    return angle(satellite, other), 90 - angle(satellite, up), 90 - angle(other, up)


def test_geostationary_sun_outages():
    orbit = _geostationary("2027-02-27T00:00:00")
    table = _run(orbit, 12 * u.day).events["sun near"]["CP"]
    assert list(table.aux["CP sun near"]) == ["ny", "yn"] * 5
    separation, elevation, sun = _angles(table, COLLEGE_PARK, "sun")
    np.testing.assert_allclose(separation, 1, atol=1e-4)
    assert (elevation > 10).all() and (sun > 0).all()
    days = [time[8:10] for time in table.time.utc.iso[::2]]
    assert days == ["03", "04", "05", "06", "07"]


@pytest.mark.parametrize(
    "body,within,start",
    [("sun", 15, "2026-06-20"), ("moon", 20, "2026-06-20"), ("sun", 100, "2026-06-20")],
)
def test_labels_match_the_definition(body, within, start):
    times = np.arange(0, 2 * 86400, 40) * u.s
    result = _run(_leo(100, start), times, body, within=within * u.deg)
    separation, elevation, other = _angles(result.states, COLLEGE_PARK, body)
    expected = (separation < within) & (elevation > 10) & (other > 0)
    label = f"CP {body} near"
    actual = np.asarray(result.states.aux[label]) == "y"
    assert expected.any() and not expected.all()
    np.testing.assert_array_equal(actual, expected)
    # The transitions bound the samples
    table = result.events[f"{body} near"]["CP"]
    assert list(table.aux[label]) == ["ny", "yn"] * (len(table) // 2)
    inside = np.zeros(len(times), bool)
    for begin, end in zip(table.time[::2], table.time[1::2], strict=True):
        inside |= (result.states.time > begin) & (result.states.time < end)
    np.testing.assert_array_equal(inside, expected)


def _station_under(orbit, seconds, body):
    """A station from which the satellite is in front of the body's center."""
    state = tell.propagate(
        orbit, [0, seconds] * u.s, propagator="keplerian", output="pvt"
    ).states[-1]
    satellite = state.position_vector.to_value(u.km)
    other = body_position(body, state.time, frame="EME2000").position_vector
    away = satellite - other.to_value(u.km)
    away /= np.linalg.norm(away)
    along = satellite @ away
    reach = along**2 - satellite @ satellite + 6371**2
    if along > 0 or reach < 0:
        return None
    ground = satellite - (along + np.sqrt(reach)) * away
    ground = tell.pvtcart((ground * u.km, [0, 0, 0] * u.km / u.s), state.time)
    ground.frame = EME2000
    place = EarthLocation.from_geocentric(*ground.transform_to(ITRF).position_vector)
    return tell.Station(
        tell.lla(place.lat, place.lon, place.height), "strip", 5 * u.deg
    )


@pytest.mark.parametrize("body", ["sun", "moon"])
def test_transits_are_found(body):
    """Transits of a second or so, from stations placed to see them."""
    found = 0
    for raan in (0, 60, 120, 200, 280):
        orbit = _leo(raan)
        for middle in range(400, 5600, 1200):
            station = _station_under(orbit, middle, body)
            if station is None:
                continue
            offsets = np.arange(-3, 3, 0.02)
            states = tell.propagate(
                orbit,
                (middle + offsets) * u.s,
                propagator="keplerian",
                output="pvt",
                include_init=False,
            ).states
            separation, elevation, other = _angles(states, station, body)
            if min(elevation.min(), other.min()) < 6:
                continue
            near = offsets[separation < 0.27]
            table = _run(
                orbit, (middle + 60) * u.s, body, [station], 0.27 * u.deg
            ).events[f"{body} near"]["strip"]
            seconds = (table.time - orbit.time).to_value(u.s) - middle
            seconds = seconds[np.abs(seconds) < 30]
            np.testing.assert_allclose(seconds, [near[0], near[-1]], atol=0.03)
            found += 1
    assert found >= 4


def test_other_propagators_and_modes():
    start = "2027-03-04T12:00:00"
    orbit = _geostationary(start)
    expected = _run(orbit, 10 * u.hour).events["sun near"]["CP"]
    assert len(expected) == 2
    bodies = tell.ForceEnvironment(point_mass_bodies=("Sun", "Earth", "Moon"))
    environments = {
        "numerical": {},
        "dsst": {"forceenv": tell.setgravity(2, 0)},
        "multibody": {"forceenv": bodies},
    }
    for propagator, options in environments.items():
        table = _run(orbit, 10 * u.hour, propagator=propagator, **options)
        table = table.events["sun near"]["CP"]
        difference = (table.time - expected.time).to_value(u.s)
        assert np.abs(difference).max() < 5, propagator
    # Backward, and from a prepared trajectory
    end = _run(orbit, 10 * u.hour).final_state
    back = _run(end, -10 * u.hour).events["sun near"]["CP"]
    difference = (back.time.sort() - expected.time).to_value(u.s)
    np.testing.assert_allclose(difference, 0, atol=1e-3)
    generator = tell.prepare(
        orbit,
        10 * u.hour,
        propagator="keplerian",
        events={"sun near": {"stations": [COLLEGE_PARK], "within": 1 * u.deg}},
    )
    assert len(generator["sun near"]["CP"]) == 2


def test_never_near():
    hour = _run(_geostationary("2027-06-20T00:00:00"), [0.5, 1] * u.hour)
    assert hour.events["sun near"] == {"CP": None}
    assert set(np.asarray(hour.states.aux["CP sun near"])) == {"n"}
    assert hour.termination_reason == "completed"


@pytest.mark.parametrize("key", ["sun near", "moon near"])
@pytest.mark.parametrize(
    "value,match",
    [
        ([COLLEGE_PARK], "takes a dictionary"),
        ({"stations": [COLLEGE_PARK]}, "takes a dictionary"),
        ({"within": 1 * u.deg}, "takes a dictionary"),
        ({"stations": [COLLEGE_PARK], "within": 1}, "'within' must be"),
        ({"stations": [COLLEGE_PARK], "within": 1 * u.km}, "'within' must be"),
        ({"stations": [COLLEGE_PARK], "within": 0 * u.deg}, "'within' must be"),
        ({"stations": [COLLEGE_PARK], "within": np.nan * u.deg}, "'within' must be"),
        ({"stations": [COLLEGE_PARK], "within": 181 * u.deg}, "'within' must be"),
        ({"stations": [COLLEGE_PARK], "within": [1, 2] * u.deg}, "'within' must be"),
        ({"stations": COLLEGE_PARK.name, "within": 1 * u.deg}, "station"),
    ],
)
def test_bad_requests(key, value, match):
    with pytest.raises((TypeError, ValueError), match=match):
        tell.propagate(_leo(0), 1 * u.min, propagator="keplerian", events={key: value})
