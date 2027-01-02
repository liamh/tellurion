"""Maximum-elevation events for ground stations."""

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell


@pytest.fixture
def station():
    return tell.Station(
        tell.lla(22.126 * u.deg, -159.665 * u.deg, 1167 * u.m),
        "Kokee",
        10 * u.deg,
    )


def _run(orbit, station, days=3):
    return tell.propagate(
        tell.sample_orbit(orbit),
        [0, days] * u.day,
        propagator="keplerian",
        events={"visibility": [station], "max elevation": [station]},
        output="pvt",
    )


def test_maxima_match_independent_samples(station):
    initial = tell.sample_orbit("leo2")
    result = _run("leo2", station, 1)
    maxima = result.events["max elevation"]["Kokee"]
    elevations = tell.state_to_observation(maxima.position, station).obs["elev"]
    assert (maxima.time[0] - initial.time).to_value(u.s) == pytest.approx(636, abs=1)
    assert elevations[0].to_value(u.deg) == pytest.approx(82.5, abs=0.1)
    assert set(maxima.aux["Kokee max elevation"]) == {"max"}
    assert "Kokee max elevation" not in result.states.aux
    assert result.termination_reason == "completed"

    generator = tell.prepare(initial, 1 * u.day, propagator="keplerian", output="pvt")
    offsets = np.arange(-3, 4) * u.s
    for time, elevation in zip(maxima.time, elevations, strict=True):
        samples = tell.propagate(
            generator, time + offsets, include_init=False, output="pvt"
        )
        sampled = tell.state_to_observation(samples.position, station).obs["elev"]
        assert elevation.to_value(u.deg) == pytest.approx(
            np.max(sampled.to_value(u.deg)), abs=0.01
        )
        assert np.argmax(sampled) == 3


@pytest.mark.parametrize("orbit,count,passes", [("leo2", 19, 19), ("ell1", 6, 3)])
def test_maxima_in_visibility_passes(station, orbit, count, passes):
    result = _run(orbit, station)
    maxima = result.events["max elevation"]["Kokee"]
    transitions = result.events["visibility"]["Kokee"]
    assert len(maxima) == count
    assert len(transitions) == 2 * passes
    assert list(transitions.aux["Kokee visibility"]) == ["ny", "yn"] * passes
    per_pass = [
        np.count_nonzero((maxima.time > rise) & (maxima.time < setting))
        for rise, setting in zip(
            transitions.time[::2], transitions.time[1::2], strict=True
        )
    ]
    assert sum(per_pass) == count
    assert per_pass == [1] * passes if orbit == "leo2" else max(per_pass) > 1


def test_backward_matches_forward(station):
    forward = _run("leo2", station, 1)
    backward = tell.propagate(
        forward.final_state,
        [0, -1] * u.day,
        propagator="keplerian",
        events={"max elevation": [station]},
        output="pvt",
    )
    a = forward.events["max elevation"]["Kokee"]
    b = backward.events["max elevation"]["Kokee"]
    assert len(a) == len(b)
    np.testing.assert_allclose((a.time - b.time).to_value(u.s), 0, atol=1e-4)


@pytest.mark.parametrize("mode", ["direct", "ephemeris", "callback"])
def test_modes_and_prepare(station, mode):
    initial = tell.sample_orbit("leo2")
    events = {"max elevation": [station]}
    samples = []
    result = tell.propagate(
        initial,
        [5, 15, 30] * u.min,
        events=events,
        propagator="keplerian",
        mode=mode,
        callback=(lambda state, _: samples.append(state))
        if mode == "callback"
        else None,
        output="pvt",
        include_init=False,
    )
    prepared = tell.prepare(
        initial, 30 * u.min, events=events, propagator="keplerian", output="pvt"
    )
    actual = result.events["max elevation"]["Kokee"]
    expected = prepared["max elevation"]["Kokee"]
    assert len(actual) == len(expected) == 1
    assert (actual.time - expected.time).to_value(u.s)[0] == pytest.approx(0, abs=1e-5)
    assert result.termination_reason == "completed"
    for sample in samples if mode == "callback" else [result.states]:
        assert "Kokee max elevation" not in sample.aux


@pytest.mark.parametrize("propagator", ["keplerian", "numerical", "dsst", "multibody"])
def test_propagators(station, propagator):
    kwargs = (
        {"forceenv": tell.ForceEnvironment(point_mass_bodies=("Sun", "Earth", "Moon"))}
        if propagator == "multibody"
        else {"propagator": propagator}
    )
    if propagator in ("numerical", "dsst"):
        kwargs["forceenv"] = tell.setgravity(4, 4)
    result = tell.propagate(
        tell.sample_orbit("leo2").pvt(),
        [0, 30] * u.min,
        events={"max elevation": [station]},
        output="pvt",
        **kwargs,
    )
    assert len(result.events["max elevation"]["Kokee"]) == 1
    assert result.termination_reason == "completed"


def test_stations_and_partial_pass(station):
    other = tell.Station(
        tell.lla(22 * u.deg, -160 * u.deg, 0 * u.m), "Other", 10 * u.deg
    )
    impossible = tell.Station(station.location, "None", 90 * u.deg)
    events = {"max elevation": [station, other, impossible], "visibility": [other]}
    initial = tell.sample_orbit("leo2")
    result = tell.propagate(
        initial, [0, 1] * u.day, events=events, propagator="keplerian", output="pvt"
    )
    maxima = result.events["max elevation"]
    assert len(maxima["Kokee"]) > 0 and len(maxima["Other"]) > 0
    assert maxima["None"] is None
    assert set(result.events["visibility"]) == {"Other"}
    assert "Other max elevation" in maxima["Other"].aux
    short = tell.propagate(
        initial, [0, 500] * u.s, events=events, propagator="keplerian", output="pvt"
    )
    assert short.events["max elevation"]["Kokee"] is None
    assert short.termination_reason == "completed"
    absent = tell.propagate(initial, [0, 1] * u.min, propagator="keplerian")
    assert "max elevation" not in absent.events
    empty = tell.prepare(initial, 1 * u.min, {"max elevation": []})
    assert empty["max elevation"] == {}


def test_horizon_filter_and_table_output(station):
    high = tell.Station(station.location, "High", 60 * u.deg)
    result = tell.propagate(
        tell.sample_orbit("leo2"),
        [0, 1] * u.day,
        events={"max elevation": [station, high]},
        propagator="keplerian",
    )
    all_maxima = result.events["max elevation"]["Kokee"]
    high_maxima = result.events["max elevation"]["High"]
    assert "Kokee max elevation" in all_maxima.colnames
    assert set(all_maxima["Kokee max elevation"]) == {"max"}
    assert 0 < len(high_maxima) < len(all_maxima)
    assert all(time in all_maxima.time for time in high_maxima.time)


def test_multibody_prepare(station):
    initial = tell.sample_orbit("leo2").pvt()
    options = {
        "forceenv": tell.ForceEnvironment(point_mass_bodies=("Sun", "Earth", "Moon")),
        "events": {"max elevation": [station]},
        "output": "pvt",
    }
    prepared = tell.prepare(initial, 30 * u.min, **options)
    result = tell.propagate(
        initial,
        [0, 30] * u.min,
        mode="callback",
        callback=lambda state, _: None,
        **options,
    )
    a = prepared["max elevation"]["Kokee"]
    b = result.events["max elevation"]["Kokee"]
    assert len(a) == len(b) == 1
    np.testing.assert_allclose((a.time - b.time).to_value(u.s), 0, atol=1e-4)


@pytest.mark.parametrize("value", [True, "Kokee", [None], [1]])
def test_invalid_stations(value):
    with pytest.raises(ValueError, match="max elevation"):
        tell.prepare(tell.sample_orbit("leo2"), 1 * u.min, {"max elevation": value})


def test_duplicate_station_names(station):
    with pytest.raises(ValueError, match="max elevation.*unique"):
        tell.prepare(
            tell.sample_orbit("leo2"), 1 * u.min, {"max elevation": [station, station]}
        )
