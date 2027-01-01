"""Close samples during the passes of ground stations."""

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell

STEP = 5 * u.s


@pytest.fixture
def kokee():
    return tell.Station(
        tell.lla(22.13 * u.deg, -159.67 * u.deg, 1170 * u.m), "Kokee", 10 * u.deg
    )


@pytest.fixture
def college_park():
    return tell.Station(
        tell.lla(38.99 * u.deg, -76.94 * u.deg, 50 * u.m), "College Park", 10 * u.deg
    )


def _run(stations, times, step=STEP, orbit="leo2", more=None, **kwargs):
    options = {"propagator": "keplerian", "output": "pvt"} | kwargs
    request = {"stations": stations, "sample every": step}
    return tell.propagate(
        tell.sample_orbit(orbit),
        times,
        events={"visibility": request} | (more or {}),
        **options,
    )


def _seconds(result):
    return (result.states.time - result.start_time).to_value(u.s)


def _passes(result, name):
    """(rise, set) in seconds from a result whose passes are all complete."""
    table = result.events["visibility"][name]
    times = (table.time - result.start_time).to_value(u.s)
    assert list(table.aux[f"{name} visibility"]) == ["ny", "yn"] * (len(times) // 2)
    return list(zip(times[::2], times[1::2], strict=True))


def test_samples_passes_closely(kokee, college_park):
    minutes = np.arange(0, 1381) * 60.0
    stations = [kokee, college_park]
    result = _run(stations, minutes * u.s, more={"max elevation": stations})
    seconds = _seconds(result)
    assert np.all(np.diff(seconds) > 0)
    # Every time asked for is there
    assert np.abs(seconds[:, None] - minutes).min(axis=0).max() < 1e-6

    inside = np.zeros(len(seconds), bool)
    for station in stations:
        peaks = result.events["max elevation"][station.name].time
        for rise, setting in _passes(result, station.name):
            during = (seconds > rise) & (seconds < setting)
            inside |= during
            times = seconds[during]
            assert times[0] - rise < 0.002
            assert setting - times[-1] < 0.002
            assert np.diff(times).max() < 5.002
            labels = result.states.aux[f"{station.name} visibility"]
            assert set(np.asarray(labels)[during]) == {"y"}
        peaks = (peaks - result.start_time).to_value(u.s)
        assert np.abs(seconds[:, None] - peaks).min(axis=0).max() < 1e-3
    # Only the times asked for, between passes
    assert np.abs(seconds[~inside][:, None] - minutes).min(axis=1).max() < 1e-6


def test_states_match_ordinary_samples(kokee):
    result = _run([kokee], np.arange(0, 21) * u.min)
    plain = tell.propagate(
        tell.sample_orbit("leo2"),
        result.states.time,
        propagator="keplerian",
        output="pvt",
    )
    np.testing.assert_allclose(
        result.states.position_vector.to_value(u.m),
        plain.states.position_vector.to_value(u.m),
        atol=1e-3,
    )


def test_peak_elevation(kokee):
    times = np.arange(0, 21) * u.min
    request = {"visibility": [kokee]}
    coarse = tell.propagate(
        tell.sample_orbit("leo2"),
        times,
        propagator="keplerian",
        events=request,
        output="pvt",
    )
    fine = _run([kokee], times)

    def peak(result):
        elevation = tell.state_to_observation(result.states, kokee).obs["elev"]
        return elevation.to_value(u.deg).max()

    assert peak(coarse) < 75
    assert peak(fine) == pytest.approx(82.5, abs=0.1)


def test_one_time_gives_the_passes_only(kokee):
    result = _run([kokee], 6 * u.hour)
    seconds = _seconds(result)
    passes = _passes(result, "Kokee")
    assert passes
    for time in seconds[:-1]:
        assert any(rise < time < setting for rise, setting in passes)
    assert seconds[-1] == pytest.approx(6 * 3600, abs=1e-6)
    # A run without a pass still gives a series
    short = _run([kokee], 1 * u.min)
    assert len(short.states) == 1


def test_pass_cut_by_the_run(kokee):
    """A pass under way at the start or end is sampled to there."""
    rise, setting = _passes(_run([kokee], 20 * u.min), "Kokee")[0]
    middle = (rise + setting) / 2
    first = _run([kokee], [0, middle] * u.s)
    assert np.sum(_seconds(first) > rise) >= (middle - rise) / 5
    rest = tell.propagate(
        first.final_state,
        [0, 60] * u.s,
        propagator="keplerian",
        events={"visibility": {"stations": [kokee], "sample every": STEP}},
        output="pvt",
    )
    # In view from start to end: no transitions, but samples all the same
    assert rest.events["visibility"]["Kokee"] is None
    np.testing.assert_allclose(_seconds(rest), np.arange(0, 61, 5), atol=1e-3)


def test_starts_at_the_first_time_asked_for(kokee):
    first, second = _passes(_run([kokee], 3 * u.hour), "Kokee")[:2]
    start = (first[1] + second[0]) / 2
    result = _run([kokee], [start, 3 * 3600] * u.s, include_init=False)
    seconds = _seconds(result)
    assert seconds[0] == pytest.approx(start, abs=1e-6)
    assert np.sum(seconds < second[0]) == 1


def test_backward(kokee):
    forward = _run([kokee], [0, 3] * u.hour)
    backward = tell.propagate(
        forward.final_state,
        [0, -3] * u.hour,
        propagator="keplerian",
        events={"visibility": {"stations": [kokee], "sample every": STEP}},
        output="pvt",
    )
    assert len(backward.states) == len(forward.states)
    np.testing.assert_allclose(
        (backward.states.time[::-1] - forward.states.time).to_value(u.s), 0, atol=0.01
    )


def test_modes(kokee):
    direct = _run([kokee], [0, 20] * u.min)
    kept = _run([kokee], [0, 20] * u.min, mode="ephemeris")
    assert (direct.mode, kept.mode) == ("direct", "ephemeris")
    assert direct.trajectory is None
    assert kept.trajectory is not None
    np.testing.assert_allclose(_seconds(direct), _seconds(kept), atol=1e-6)
    table = _run([kokee], [0, 20] * u.min, output="et").states
    assert len(table) == len(direct.states)
    assert "Kokee visibility" in table.colnames


@pytest.mark.parametrize(
    "propagator", ["brouwer-lyddane", "numerical", "dsst", "multibody"]
)
def test_propagators(kokee, propagator):
    if propagator == "multibody":
        bodies = ("Sun", "Earth", "Moon")
        kwargs = {
            "propagator": "auto",
            "forceenv": tell.ForceEnvironment(point_mass_bodies=bodies),
        }
    else:
        kwargs = {"propagator": propagator, "forceenv": tell.setgravity(5, 5)}
    result = tell.propagate(
        tell.sample_orbit("leo2").pvt(),
        [0, 20] * u.min,
        events={"visibility": {"stations": [kokee], "sample every": STEP}},
        output="pvt",
        **kwargs,
    )
    seconds = _seconds(result)
    ((rise, setting),) = _passes(result, "Kokee")
    during = (seconds > rise) & (seconds < setting)
    assert np.diff(seconds[during]).max() < 5.002
    assert set(np.asarray(result.states.aux["Kokee visibility"])[during]) == {"y"}
    assert result.termination_reason == "completed"
    assert len(result.unreached_times) == 0


def test_derivatives_match_the_samples(kokee):
    result = _run([kokee], [0, 20] * u.min, more={"stm": True})
    assert result.derivatives.stm.shape == (len(result.states), 6, 6)


def test_early_stop(kokee):
    """Samples end where the run does, and unreached times are still listed."""
    rise, _ = _passes(_run([kokee], 20 * u.min), "Kokee")[0]
    start = tell.sample_orbit("leo2").time

    def late(state):
        return (state.time - start).to_value(u.s) > rise + 62

    result = _run(
        [kokee],
        [0, 20, 30] * u.min,
        more={"condition": {"late": {"when": late, "stop": True}}},
    )
    assert result.termination_reason == "condition"
    assert len(result.unreached_times) == 2
    seconds = _seconds(result)
    assert seconds[-1] == pytest.approx(rise + 62, abs=1e-3)
    assert len(seconds) >= 14
    nothing = _run(
        [kokee],
        [20, 30] * u.min,
        include_init=False,
        more={"condition": {"late": {"when": late, "stop": True}}},
    )
    assert nothing.states is None


def test_dictionary_without_sampling_is_the_list(kokee):
    times = np.arange(0, 21) * u.min
    options = {"propagator": "keplerian", "output": "pvt"}
    initial = tell.sample_orbit("leo2")
    for request in ({"stations": [kokee]}, {"stations": [kokee], "sample every": None}):
        result = tell.propagate(
            initial, times, events={"visibility": request}, **options
        )
        assert len(result.states) == 21
        assert len(result.events["visibility"]["Kokee"]) == 2
        assert "max elevation" not in result.events
    empty = {"stations": [], "sample every": STEP}
    assert tell.propagate(
        initial, 1 * u.min, events={"visibility": empty}, **options
    ).states.isscalar


def test_not_supported(kokee):
    request = {"visibility": {"stations": [kokee], "sample every": STEP}}
    initial = tell.sample_orbit("leo2")
    multibody = tell.ForceEnvironment(point_mass_bodies=("Sun", "Earth", "Moon"))
    for kwargs in ({}, {"forceenv": multibody}):
        with pytest.raises(ValueError, match="sample every.*prepare"):
            tell.prepare(initial.pvt(), 1 * u.hour, events=request, **kwargs)
        with pytest.raises(ValueError, match="sample every.*callback"):
            tell.propagate(
                initial.pvt(),
                1 * u.hour,
                events=request,
                mode="callback",
                callback=lambda *args: None,
                **kwargs,
            )


@pytest.mark.parametrize(
    "value",
    [
        {},
        {"sample every": STEP},
        {"stations": [], "every": STEP},
        {"stations": [], "sample every": 5},
        {"stations": [], "sample every": 0 * u.s},
        {"stations": [], "sample every": 5 * u.km},
        {"stations": ["Kokee"]},
    ],
)
def test_invalid_options(value):
    with pytest.raises(ValueError, match="visibility"):
        tell.propagate(
            tell.sample_orbit("leo2"), 1 * u.min, events={"visibility": value}
        )
