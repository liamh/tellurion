"""State objects: aux arrays, equality, untimed states, validation (#60)."""

import os
import pickle
import tempfile

import astropy.units as u
import h5py
import numpy as np
import pytest

import tellurion as tell
from tellurion.core import posvel
from tellurion.core.element import ElementSetT

TIMES = tell.abstime(
    ["2026-01-01T00:00:00", "2026-01-01T00:01:00", "2026-01-01T00:02:00"]
)


def _series(aux=None, time=TIMES):
    states = np.arange(18.0).reshape(3, 6) + 7000
    pvt = tell.pvtcart(states, time)
    if aux is not None:
        pvt.aux = aux
    return pvt


# --- aux ----------------------------------------------------------------------


def test_aux_is_per_row_arrays():
    pvt = _series({"eclipse": ["s", "p", "u"]})
    assert isinstance(pvt.aux["eclipse"], np.ndarray)
    assert pvt.aux["eclipse"].tolist() == ["s", "p", "u"]
    assert pvt[1].aux == {"eclipse": "p"}
    assert isinstance(pvt[1].aux["eclipse"], str)


def test_sliced_aux_works_in_ephemeris_and_concatenate():
    # The reviewer's case: after p[0:2], ephemeris() and concatenate failed
    pvt = _series({"eclipse": ["s", "p", "u"]})
    sliced = pvt[0:2]
    assert sliced.aux == {"eclipse": ["s", "p"]}
    assert list(sliced.ephemeris(elapsed=False)["eclipse"]) == ["s", "p"]
    combined = sliced.copy().concatenate(pvt[2])
    assert combined.aux == {"eclipse": ["s", "p", "u"]}
    assert combined == pvt


def test_aux_labels_may_contain_spaces_or_be_empty():
    pvt = _series({"note": ["in sunlight", "", "umbra now"]})
    assert pvt[0:2].aux["note"].tolist() == ["in sunlight", ""]
    assert pvt.timeorder().aux["note"].tolist() == ["in sunlight", "", "umbra now"]


def test_concatenate_fills_missing_aux_keys():
    # Concatenating objects with and without aux misaligned rows silently
    pvt = _series({"eclipse": ["s", "p", "u"]})
    plain = _series()
    combined = plain[0:2].copy().concatenate([pvt[1:3], plain[2]])
    assert combined.aux["eclipse"].tolist() == ["", "", "p", "u", ""]


@pytest.mark.parametrize(
    "aux, error, match",
    [
        ({"eclipse": "s p u"}, TypeError, "not a string"),
        ({"eclipse": ["s", "p"]}, ValueError, "2 value\\(s\\) for 3 states"),
        ({"eclipse": [["s", "p", "u"]]}, ValueError, "one value per state"),
    ],
)
def test_aux_of_wrong_shape_is_rejected(aux, error, match):
    with pytest.raises(error, match=match):
        _series(aux)
    pvt = _series()
    with pytest.raises(error, match=match):
        pvt.aux["eclipse"] = aux["eclipse"]


def test_aux_of_a_single_state():
    state = _series()[0]
    state.aux = {"eclipse": ["s"]}
    assert state.aux == {"eclipse": "s"}
    with pytest.raises(ValueError, match="single state must be one value"):
        state.aux["eclipse"] = ["s", "p"]


def test_aux_copies_are_independent():
    pvt = _series({"eclipse": ["s", "p", "u"]})
    copy = pvt.copy()
    copy.aux["eclipse"][0] = "x"
    assert pvt.aux["eclipse"][0] == "s"


def test_aux_survives_pickling_and_hdf5():
    from fsc.hdf5_io import load, save

    pvt = _series({"note": ["in sunlight", "", "u"]})
    assert pickle.loads(pickle.dumps(pvt)) == pvt
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "state.h5")
        for obj in (pvt, pvt[0], pvt.position):
            save(obj, path)
            assert load(path) == obj
        # Files from before per-row arrays stored a space-joined string
        save(pvt, path)
        with h5py.File(path, "a") as handle:
            handle["aux"].attrs["note"] = "s p u"
        assert load(path).aux["note"].tolist() == ["s", "p", "u"]


def test_propagation_labels_are_arrays(leo1):
    events = {"altitude": 125 * u.km, "eclipse": [True, True], "visibility": []}
    gen = tell.prepare(
        leo1["pvt"], 100 * u.min, events=events, propagator="keplerian", output="pvt"
    )
    result = tell.propagate(gen, [20, 40, 60] * u.min, include_init=False, output="pvt")
    assert result.aux["eclipse"].shape == (3,)
    one = tell.propagate(gen, 20 * u.min, include_init=False, output="pvt")
    assert one.aux["eclipse"] == result.aux["eclipse"][0]
    assert result.ephemeris()["eclipse"].tolist() == result.aux["eclipse"].tolist()
    transitions = gen["sun transition"]
    assert transitions.aux["eclipse"].tolist() == ["sp", "pu", "up", "ps"]


# --- Equality, hash and repr ------------------------------------------------------


def test_equality_returns_a_bool_for_series_and_scalars():
    pvt = _series({"eclipse": ["s", "p", "u"]})
    assert (pvt == pvt.copy()) is True
    assert (pvt[0] == pvt[0].copy()) is True


def test_equality_ignores_the_cached_spherical_form():
    # It flipped from True to False once .spherical was evaluated
    state = _series()[0]
    other = state.copy()
    state.spherical
    assert state == other


@pytest.mark.parametrize("change", ["time", "position", "aux", "frame", "type"])
def test_inequality(change):
    pvt = _series({"eclipse": ["s", "p", "u"]})
    other = pvt.copy()
    if change == "time":
        other.time = other.time + 1 * u.s
    elif change == "position":
        other = tell.pvtcart(np.arange(18.0).reshape(3, 6) + 7001, TIMES)
        other.aux = {"eclipse": ["s", "p", "u"]}
    elif change == "aux":
        other.aux = {"eclipse": ["s", "p", "p"]}
    elif change == "frame":
        other.frame = tell.FrameDescriptor("Earth", "GCRF")
    else:
        other = pvt.position
        assert (pvt == other) is False
        return
    assert pvt != other


def test_state_objects_are_unhashable():
    for obj in (_series(), _series()[0], _series().position):
        with pytest.raises(TypeError, match="unhashable"):
            hash(obj)


def test_repr_shows_coordinates():
    text = repr(_series({"eclipse": ["s", "p", "u"]}))
    assert text.startswith(
        "PositionVelocityT(3 states, time=2026-01-01T00:00:00.000 to"
    )
    assert "position=[[7000., 7001., 7002.]" in text and "km / s" in text
    assert "aux keys=['eclipse']" in text and "\n" not in text
    assert "position=[7000., 7001., 7002.] km" in repr(_series()[0])


def test_element_set_equality_is_a_bool():
    times = TIMES[:2]
    kepler = tell.kepler(
        {
            "sma": [7000, 7100] * u.km,
            "ecc": [0.01, 0.02],
            "inc": [10, 20] * u.deg,
            "raan": [0, 0] * u.deg,
            "argper": [0, 0] * u.deg,
            "ma": [0, 1] * u.deg,
        },
        times,
    )
    assert (kepler == kepler) is True
    other = ElementSetT(kepler.elements.copy(), times + 1 * u.s)
    assert (kepler == other) is False
    with pytest.raises(ValueError, match="a scalar time for a series of 2"):
        ElementSetT(kepler.elements, times[0])
    with pytest.raises(ValueError, match="3 time\\(s\\) for a series of 2"):
        ElementSetT(kepler.elements, TIMES)


# --- Untimed states, lengths, ordering ------------------------------------------


def test_untimed_states():
    pvt = _series(time=None)
    assert len(pvt) == 3
    assert pvt[1].isscalar and pvt[1].time is None
    assert pvt.copy() == pvt  # PositionVelocityT.copy() crashed
    assert pvt[0:2].copy().concatenate(pvt[2]) == pvt


def test_concatenating_untimed_scalars_gives_a_series():
    pvt = _series(time=None)
    combined = pvt[0].copy().concatenate(pvt[1])
    assert not combined.isscalar and len(combined) == 2


def test_concatenating_timed_and_untimed_states_is_rejected():
    with pytest.raises(ValueError, match="with and without times"):
        _series()[0].copy().concatenate(_series(time=None)[1])


def test_concatenating_single_positions_gives_rows():
    first = posvel.PositionT(time=TIMES[0], cartesian=[7000.0, 0, 0] * u.km)
    second = posvel.PositionT(time=TIMES[1], cartesian=[7001.0, 0, 0] * u.km)
    combined = first.concatenate(second)
    assert combined.cartesian.shape == (2, 3)  # was a flat (6,) vector


def test_concatenating_different_types_is_rejected():
    with pytest.raises(TypeError, match="Can only concatenate PositionVelocityT"):
        _series().copy().concatenate(_series().position)


@pytest.mark.parametrize(
    "rows, times, match",
    [
        (1, TIMES[:2], "2 time\\(s\\) for a single state"),
        (3, TIMES[:2], "2 time\\(s\\) for a series of 3"),
        (2, TIMES[0], "a scalar time for a series of 2"),
    ],
)
def test_time_and_state_counts_must_match(rows, times, match):
    states = np.arange(6.0 * rows).reshape(rows, 6) + 7000
    with pytest.raises(ValueError, match=match):
        tell.pvtcart(states[0] if rows == 1 else states, times)


def test_ephemeris_coordinate_type_is_validated():
    with pytest.raises(ValueError, match="'cartesian' or 'spherical', not 'cartesain'"):
        _series().ephemeris(coordinate_type="cartesain")


def test_timeorder_sorts_states_and_labels():
    pvt = _series({"eclipse": ["s", "p", "u"]})
    shuffled = pvt[[2, 0, 1]]
    assert shuffled.timeorder() == pvt
    tied = _series(
        {"eclipse": ["a", "b", "c"]},
        time=tell.abstime(["2026-01-01T00:01:00"] * 2 + ["2026-01-01T00:00:00"]),
    )
    # Stable: equal times keep their order
    assert tied.timeorder().aux["eclipse"].tolist() == ["c", "a", "b"]


def test_timeorder_is_vectorized():
    count = 20000
    times = TIMES[0] + np.random.default_rng(1).permutation(count) * u.s
    pvt = tell.pvtcart(np.ones((count, 6)) * 7000, times)
    ordered = pvt.timeorder()
    assert np.all(np.diff(ordered.time.mjd) > 0)


def test_aux_quantities_keep_their_units():
    """In copies, slices, tables and concatenation (#317)."""
    times = [0, 1, 2] * u.min
    series = tell.propagate(tell.sample_orbit("leo1"), times, output="pvt").pvt()
    series.aux["mass"] = [3, 2, 1] * u.kg
    assert series.copy().aux["mass"].unit == u.kg
    assert series[1].aux["mass"] == 2 * u.kg
    assert series.ephemeris()["mass"].unit == u.kg
    other = series.copy()
    other.aux["mass"] = [3000, 2000, 1000] * u.g
    assert other.aux == series.aux
    other.aux["mass"] = [3, 2, 1] * u.s
    assert other.aux != series.aux
    bare = series.copy()
    bare.aux = {}
    joined = series.copy().concatenate(bare).aux["mass"]
    assert joined.unit == u.kg
    np.testing.assert_array_equal(joined.value, [3, 2, 1, np.nan, np.nan, np.nan])
