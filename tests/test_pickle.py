"""Pickling Tellurion objects (#31)."""

import multiprocessing
import pickle
import subprocess
import sys

import astropy.time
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


# --- Round trips for every public class (#30) ---

_EPOCH = tell.abstime("2025-01-01T00:00:00")
_KICKAPOO = tell.Station(tell.lla(33.5 * u.deg, -97 * u.deg, 0 * u.m), "Kickapoo")


def _leo():
    return tell.pvtcart(LEO, _EPOCH, frame=EARTH_EME2000)


def _sentinel():
    """A mean element set made in memory, as in test_spacetrack_hdf5."""
    els = {
        "sma": 7167.744 * u.km,
        "ecc": 0.0001234 * u.one,
        "inc": 98.5693 * u.deg,
        "raan": 312.3456 * u.deg,
        "argper": 90.1234 * u.deg,
        "ma": 270.0123 * u.deg,
        "memo": 14.26734567 * tell.rev / u.day,
        "B": 0.000456 * u.m**2 / u.kg,
    }
    return tell.MeanElementSetT(
        els=els,
        time=astropy.time.Time("2024-11-01T12:00:00", scale="utc"),
        tle=(
            "1 41335U 16011A   24306.50000000  .00000072  00000-0  45678-4 0  9993",
            "2 41335  98.5693 312.3456 0001234  90.1234 270.0123 14.26734567456789",
        ),
        model="SGP4",
        scdata={"name": "SENTINEL 3A", "catid": 41335},
    )


_OBJECTS = {
    "PositionVelocityT": _leo,
    "PositionVelocityT series": lambda: tell.propagate(
        _leo(), TIMES[:3], output="pvt"
    ).pvt(),
    "PositionT": lambda: _leo().position,
    "FrameDescriptor": lambda: EARTH_EME2000,
    "FrameKind": lambda: next(iter(tell.FrameKind)),
    "Keplerian ElementSetT": lambda: _leo().kepler(),
    "equinoctial ElementSetT": lambda: _leo().equinoctial(),
    "circular ElementSetT": lambda: _leo().circular(),
    "MeanElementSetT": _sentinel,
    "Station": lambda: _KICKAPOO,
    "LLA position": lambda: tell.lla(33.5 * u.deg, -97 * u.deg, 0 * u.m),
    "EarthObservationT": lambda: tell.azelrange(
        10 * u.deg, 20 * u.deg, 1000 * u.km, _KICKAPOO, _EPOCH
    ),
    "IntegratorOptions": tell.IntegratorOptions,
    "MultibodyIntegratorOptions": tell.MultibodyIntegratorOptions,
    "DragOptions": lambda: tell.DragOptions("hp", 2.2, 3),
    "SRPOptions": lambda: tell.SRPOptions(1.3, 20, area_selected=True),
    "ForceEnvironment with SRP": lambda: tell.srpforce(tell.setgravity(4, 4), 1.3, 20),
    "ForceEnvironment": lambda: tell.dragforce(tell.setgravity(4, 4), "hp", 2.2, 3),
}


@pytest.mark.parametrize("name", list(_OBJECTS))
def test_public_classes_pickle(name):
    obj = _OBJECTS[name]()
    copy = _round_trip(obj)
    assert type(copy) is type(obj)
    assert np.all(copy == obj)
    if isinstance(obj, tell.PositionVelocityT):
        _assert_same_pvt(copy, obj)
        assert copy.frame == obj.frame


def _assert_same_table(actual, expected):
    assert actual.colnames == expected.colnames
    for name in expected.colnames:
        assert np.all(actual[name] == expected[name])


@pytest.mark.parametrize("propagator", ["keplerian", "numerical", "sgp4"])
def test_direct_result_pickles(propagator):
    """A direct-mode result pickles with its samples, final state and
    derivatives, and so do the tables made from it."""
    initial = _sentinel() if propagator == "sgp4" else _leo()
    kwargs = {} if propagator == "sgp4" else {"events": {"stm": True}}
    result = tell.propagate(
        initial, TIMES[:3], mode="direct", propagator=propagator, **kwargs
    )
    copy = _round_trip(result)
    _assert_same_pvt(copy.pvt(), result.pvt())
    _assert_same_pvt(copy.final_state, result.final_state)
    _assert_same_table(copy.states, result.states)
    _assert_same_table(copy.ephemeris(), result.ephemeris())
    _assert_same_table(_round_trip(result.ephemeris()), result.ephemeris())
    assert copy.propagator == result.propagator
    if result.derivatives is not None:
        np.testing.assert_array_equal(copy.derivatives.stm, result.derivatives.stm)


def test_prepared_generator_does_not_pickle():
    """prepare()'s dictionary holds Orekit objects: pickle a result instead."""
    with pytest.raises((pickle.PicklingError, TypeError)):
        pickle.dumps(tell.prepare(_leo(), 3 * u.min))


# --- Another interpreter and other processes (#30) ---

_UNPICKLE = """
import pickle, sys
import jpype
objects = pickle.load(open(sys.argv[1], "rb"))
assert not jpype.isJVMStarted(), "unpickling started the JVM"
pickle.dump(objects, open(sys.argv[2], "wb"))
"""


def test_unpickle_in_a_fresh_interpreter(tmp_path):
    """Objects pickled here load in a new, isolated interpreter without
    starting Java, and come back unchanged."""
    names = [name for name in _OBJECTS if name != "PositionVelocityT series"]
    objects = {name: _OBJECTS[name]() for name in names}
    objects["direct result"] = tell.propagate(_leo(), TIMES[:3], output="pvt").pvt()
    sent, back = tmp_path / "sent.pickle", tmp_path / "back.pickle"
    sent.write_bytes(pickle.dumps(objects))
    subprocess.run(
        [sys.executable, "-I", "-c", _UNPICKLE, str(sent), str(back)],
        check=True,
        timeout=120,
    )
    returned = pickle.loads(back.read_bytes())
    assert returned.keys() == objects.keys()
    for name, obj in objects.items():
        assert np.all(returned[name] == obj), name


def _propagate_in_worker(task):
    """Run in a spawned worker process: propagate, and return the result."""
    initial, forceenv = task
    return tell.propagate(initial, TIMES[:3], forceenv=forceenv, output="pvt")


@pytest.mark.slow
def test_spawned_workers_propagate():
    """A pool of two spawned processes, each with its own JVM, propagates
    states it was sent, and the results agree with local propagation."""
    tasks = [
        (_leo(), tell.setgravity(4, 4)),
        (_leo(), tell.dragforce(tell.setgravity(2, 0), "hp", 2.2, 3)),
    ]
    with multiprocessing.get_context("spawn").Pool(2) as pool:
        results = pool.map(_propagate_in_worker, tasks)
    for (initial, forceenv), result in zip(tasks, results, strict=True):
        here = tell.propagate(initial, TIMES[:3], forceenv=forceenv, output="pvt")
        actual, expected = result.pvt(), here.pvt()
        assert np.all(actual.time == expected.time)
        # Orekit's Earth-orientation interpolation depends on dates previously
        # used in each process, causing tiny cross-process numerical differences.
        np.testing.assert_allclose(
            actual.position_vector.to_value(u.m),
            expected.position_vector.to_value(u.m),
            rtol=0,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            actual.velocity_vector.to_value(u.m / u.s),
            expected.velocity_vector.to_value(u.m / u.s),
            rtol=0,
            atol=1e-9,
        )
