"""Pickling Tellurion objects (#31)."""

import pickle

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import EarthLocation

import tellurion as tell

pytestmark = pytest.mark.requires_orekit_data

EARTH_EME2000 = tell.FrameDescriptor("Earth", "EME2000")
MULTIBODY = tell.ForceEnvironment(point_mass_bodies=("Sun", "Earth", "Moon"))
LEO = [5740.13268349, 3314.06715, 0.0, -2.75082684, 4.76457184, 5.50165367]
STATION = tell.Station(EarthLocation.from_geodetic(-60 * u.deg, 30 * u.deg), "Station")
TIMES = np.array([0, 10, 25, 40, 120]) * u.min  # a visibility pass ends by 120


def _round_trip(obj):
    return pickle.loads(pickle.dumps(obj))


def _assert_same_pvt(actual, expected):
    assert np.all(actual.time == expected.time)
    np.testing.assert_array_equal(
        actual.position_vector.to_value(u.m), expected.position_vector.to_value(u.m)
    )
    np.testing.assert_array_equal(
        actual.velocity_vector.to_value(u.m / u.s),
        expected.velocity_vector.to_value(u.m / u.s),
    )


def _ephemeris_results():
    leo = tell.pvtcart(LEO, tell.abstime("2025-01-01T00:00:00"), frame=EARTH_EME2000)
    events = {"eclipse": [True, True], "visibility": [STATION]}
    yield (
        "earth",
        tell.propagate(leo, TIMES, mode="ephemeris", events=events, output="et"),
    )
    yield (
        "multibody",
        tell.propagate(
            leo,
            TIMES,
            mode="ephemeris",
            forceenv=MULTIBODY,
            events={"stm": True},
            frame=EARTH_EME2000,
            output="pvt",
            integrator_options=tell.MultibodyIntegratorOptions(max_step=60 * u.s),
        ),
    )


@pytest.fixture(scope="module")
def ephemeris_results():
    return dict(_ephemeris_results())


@pytest.mark.parametrize("kind", ["earth", "multibody"])
def test_ephemeris_result_pickles(ephemeris_results, kind):
    """An ephemeris-mode result pickles, with its samples, events and
    derivatives; its trajectory keeps its bounds but can't be evaluated
    (#29)."""
    result = ephemeris_results[kind]
    copy = _round_trip(result)
    _assert_same_pvt(copy.pvt(), result.pvt())
    _assert_same_pvt(copy.final_state, result.final_state)
    assert copy.mode == "ephemeris"
    assert copy.events.keys() == result.events.keys()
    if kind == "earth":
        assert copy.ephemeris().colnames == result.ephemeris().colnames
        for actual, expected in [
            (copy.events["sun transition"], result.events["sun transition"]),
            (
                copy.events["visibility"]["Station"],
                result.events["visibility"]["Station"],
            ),
        ]:
            assert len(expected) > 0
            assert actual.colnames == expected.colnames
            for name in expected.colnames:
                assert np.all(actual[name] == expected[name])
    else:
        np.testing.assert_array_equal(copy.derivatives.stm, result.derivatives.stm)
    trajectory = copy.trajectory
    assert trajectory.start_time == result.trajectory.start_time
    assert trajectory.end_time == result.trajectory.end_time
    assert trajectory.epoch == result.trajectory.epoch
    with pytest.raises(RuntimeError, match="unpickled"):
        trajectory.at(TIMES[1])
    # Pickling leaves the original working
    result.trajectory.at(TIMES[1])


@pytest.mark.parametrize("kind", ["earth", "multibody"])
@pytest.mark.parametrize("output", ["pvt", "et"])
def test_evaluated_ephemeris_states_pickle(ephemeris_results, kind, output):
    """The way to send or cache an ephemeris: evaluate it, and pickle the
    states (#29)."""
    sample = ephemeris_results[kind].trajectory.at(TIMES[[3, 1, 2]], output=output)
    copy = _round_trip(sample)
    if output == "pvt":
        _assert_same_pvt(copy.states, sample.states)
    else:
        assert copy.states.colnames == sample.states.colnames
        assert np.all(copy.states.time == sample.states.time)
    if kind == "multibody":
        np.testing.assert_array_equal(copy.derivatives.stm, sample.derivatives.stm)
