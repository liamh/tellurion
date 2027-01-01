"""Element sets: validation, HDF5, angle ranges, frames (#61)."""

import os
import tempfile

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import Distance
from fsc.hdf5_io import load, save

import tellurion as tell
from tellurion.core import element, spacetrack

T0 = tell.abstime("2026-01-01T00:00:00")
T2 = tell.abstime(["2026-01-01T00:00:00", "2026-01-01T01:00:00"])
KEPLER = {
    "sma": 7000 * u.km,
    "ecc": 0.01,
    "inc": 51.6 * u.deg,
    "raan": 270 * u.deg,
    "argper": 300 * u.deg,
    "ma": 350 * u.deg,
}
EQUINOCTIAL = {
    "sma": 7000 * u.km,
    "ex": 0.01,
    "ey": 0.0,
    "hx": 0.1,
    "hy": 0.0,
    "ml": 10 * u.deg,
}
CIRCULAR = {
    "sma": 7000 * u.km,
    "cex": 0.01,
    "cey": 0.0,
    "inc": 98 * u.deg,
    "raan": 10 * u.deg,
    "tla": 40 * u.deg,
}
GCRF = tell.FrameDescriptor("Earth", "GCRF")
EME2000 = tell.FrameDescriptor("Earth", "EME2000")


def _without(elements, name):
    return {key: value for key, value in elements.items() if key != name}


# --- Validation -------------------------------------------------------------


@pytest.mark.parametrize(
    "build, elements, match",
    [
        (tell.kepler, _without(KEPLER, "ma"), "exactly one of ta or ma; got neither"),
        (
            tell.kepler,
            KEPLER | {"ta": 1 * u.deg},
            "exactly one of ta or ma; got ta and ma",
        ),
        (
            tell.kepler,
            _without(KEPLER, "inc"),
            "missing Keplerian element\\(s\\) \\['inc'\\]",
        ),
        (tell.kepler, KEPLER | {"inc": 5 * u.m}, "'inc' must be of type angle"),
        (
            tell.kepler,
            KEPLER | {"ecc": 5 * u.deg},
            "'ecc' must be of type dimensionless",
        ),
        (
            tell.kepler,
            KEPLER | {"foo": 1},
            "unknown Keplerian element\\(s\\) \\['foo'\\]",
        ),
        (tell.kepler, KEPLER | {"inc": 200 * u.deg}, "inclination must be in"),
        (tell.circular, CIRCULAR | {"inc": -1 * u.deg}, "inclination must be in"),
        (tell.equinoctial, _without(EQUINOCTIAL, "hy"), "missing equinoctial element"),
        (tell.equinoctial, EQUINOCTIAL | {"tl": 1 * u.deg}, "exactly one of ml or tl"),
        (
            tell.equinoctial,
            EQUINOCTIAL | {"sma": 1 * u.s},
            "'sma' must be of type length",
        ),
        (tell.circular, _without(CIRCULAR, "inc"), "missing circular element"),
        (tell.circular, _without(CIRCULAR, "tla"), "exactly one of mla or tla"),
    ],
)
def test_invalid_element_sets_are_rejected(build, elements, match):
    with pytest.raises(ValueError, match=match):
        build(elements, T0)


def test_array_layout_is_the_same_with_and_without_a_time():
    elements = KEPLER | {"ma": [350, 10] * u.deg}
    without = tell.kepler(elements)
    with_time = tell.kepler(elements, T2)
    assert without.shape == with_time.elements.shape == (2,)
    # Scalars broadcast against arrays
    np.testing.assert_allclose(with_time.elements["sma"].to_value(u.km), [7000, 7000])


@pytest.mark.parametrize(
    "elements, time, match",
    [
        (
            KEPLER | {"ma": [0, 10, 20] * u.deg},
            T2,
            "3 Keplerian element set\\(s\\) for 2 times",
        ),
        (KEPLER | {"ma": [0, 10] * u.deg}, T0, "a scalar time for 2 Keplerian"),
        (
            KEPLER | {"ma": [0, 10] * u.deg, "inc": [1, 2, 3] * u.deg},
            None,
            "different lengths",
        ),
    ],
)
def test_element_counts_must_agree(elements, time, match):
    with pytest.raises(ValueError, match=match):
        tell.kepler(elements, time)


def test_statefnval_counts_parameters_not_local_variables():
    def getter(state):
        local = 2.0
        return state * local

    table = element.sfdict([["x", "test", "length", u.m, getter]])
    assert element.statefnval(3.0, "x", table, constants=99) == 6 * u.m


def test_sma_accepts_quantity_subclasses():
    assert tell.sma(Distance(400 * u.km)) == tell.sma(400 * u.km)


# --- Angle ranges -----------------------------------------------------------


def test_kepler_angles_are_in_0_to_360():
    kepler = tell.kepler(KEPLER | {"argper": -60 * u.deg}, T0)
    assert kepler.elements["raan"] == 270 * u.deg  # was -90°
    assert kepler.elements["argper"] == 300 * u.deg
    assert kepler.elements["ma"] == 350 * u.deg
    assert kepler.elements["inc"] == 51.6 * u.deg


def test_equinoctial_and_circular_angles_are_in_0_to_360():
    assert (
        tell.equinoctial(EQUINOCTIAL | {"ml": -10 * u.deg}, T0).elements["ml"]
        == 350 * u.deg
    )
    circular = tell.circular(CIRCULAR | {"raan": -10 * u.deg, "tla": 400 * u.deg}, T0)
    assert circular.elements["raan"] == 350 * u.deg
    assert u.isclose(circular.elements["tla"], 40 * u.deg)
    assert circular.elements["inc"] == 98 * u.deg


@pytest.mark.parametrize(
    "convert, names",
    [
        ("kepler", ["raan", "argper", "ma"]),
        ("equinoctial", ["ml"]),
        ("circular", ["raan", "mla"]),
    ],
)
def test_elements_from_states_are_in_0_to_360(convert, names):
    # Orekit gives raan -90° and ma -10° here, and a mean latitude argument
    # of 1010° for the circular set
    state = tell.kepler(KEPLER, T0).pvt()
    elements = getattr(state, convert)().elements
    for name in names:
        value = elements[name].to_value(u.deg)
        assert 0 <= value < 360, (name, value)


def test_tselements_angles_are_in_0_to_360():
    state = tell.kepler(KEPLER | {"ma": [350, 10] * u.deg}, T2).pvt()
    table = tell.elementval(state.ephemeris(), ["raan", "ma", "inc"])
    raan = table["raan"].to_value(u.deg)
    assert np.all((raan >= 0) & (raan < 360))
    np.testing.assert_allclose(table["ma"].to_value(u.deg), [350, 10], atol=1e-9)


EQUINOCTIAL_NAMES = ["sma", "ex", "ey", "hx", "hy", "ml"]
CIRCULAR_NAMES = ["sma", "cex", "cey", "inc", "raan", "mla"]


def _assert_quantities_close(actual, expected):
    for a, e in zip(actual, expected, strict=True):
        np.testing.assert_allclose(a.si.value, e.si.value, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "convert, names",
    [("equinoctial", EQUINOCTIAL_NAMES), ("circular", CIRCULAR_NAMES)],
)
def test_elementval_chooses_the_element_type_for_a_state(convert, names):
    # A state gives equinoctial or circular elements when the names need them,
    # the same as converting it first (#147)
    state = tell.kepler(KEPLER, T0).pvt()
    expected = tell.elementval(getattr(state, convert)(), names)
    _assert_quantities_close(tell.elementval(state, names), expected)
    _assert_quantities_close([tell.elementval(state, names[1])], [expected[1]])


@pytest.mark.parametrize(
    "convert, names",
    [("equinoctial", EQUINOCTIAL_NAMES), ("circular", CIRCULAR_NAMES)],
)
def test_tselements_gives_equinoctial_and_circular_elements(convert, names):
    state = tell.kepler(KEPLER | {"ma": [350, 10] * u.deg}, T2).pvt()
    table = tell.elementval(state.ephemeris(), names)
    for row, one in zip(table, state, strict=True):
        expected = tell.elementval(getattr(one, convert)(), names)
        _assert_quantities_close([row[name] for name in names], expected)


def test_elementval_shared_names_stay_keplerian():
    state = tell.kepler(KEPLER, T0).pvt()
    names = ["sma", "inc", "raan"]
    _assert_quantities_close(
        tell.elementval(state, names), tell.elementval(state.kepler(), names)
    )


@pytest.mark.parametrize("names", [["ecc", "ex"], ["cex", "ex"], ["argper", "mla"]])
def test_elementval_rejects_names_of_different_types(names):
    state = tell.kepler(KEPLER, T0).pvt()
    with pytest.raises(ValueError, match="not all of one type"):
        tell.elementval(state, names)


def test_elementval_unknown_name_raises_key_error():
    state = tell.kepler(KEPLER, T0).pvt()
    with pytest.raises(KeyError):
        tell.elementval(state, ["sma", "nope"])


# --- Conversions: series, frames ----------------------------------------------


@pytest.mark.parametrize(
    "build, elements",
    [
        (tell.kepler, KEPLER | {"ma": [350, 10] * u.deg}),
        (tell.equinoctial, EQUINOCTIAL | {"ml": [10, 20] * u.deg}),
        (tell.circular, CIRCULAR | {"tla": [40, 50] * u.deg}),
    ],
)
def test_series_convert_both_ways(build, elements):
    elset = build(elements, T2)
    state = elset.pvt()
    assert len(state) == 2 and state.frame == EME2000
    for index in range(2):
        single = build(
            {
                name: (value[index] if np.ndim(value) else value)
                for name, value in elements.items()
            },
            T2[index],
        ).pvt()
        np.testing.assert_allclose(
            state[index].position_vector.to_value(u.m),
            single.position_vector.to_value(u.m),
            atol=1e-6,
        )
    back = getattr(state, build.__name__)()
    assert back.elements.shape == (2,)


def test_element_set_pvt_is_tagged_and_takes_forceenv():
    elset = tell.kepler(KEPLER, T0)
    assert elset.pvt().frame == EME2000
    assert elset.pvt(tell.ForceEnvironment()).frame == EME2000
    assert elset.pvt(forceenv=tell.ForceEnvironment()) == elset.pvt()


@pytest.mark.parametrize(
    "frame", [GCRF, tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)]
)
def test_states_in_other_frames_are_transformed_first(frame):
    state = tell.kepler(KEPLER, T0).pvt()
    other = state.transform_to(frame)
    elements = other.kepler().elements
    expected = state.kepler().elements
    for name in ("sma", "ecc", "inc", "raan", "argper", "ma"):
        np.testing.assert_allclose(
            elements[name].si.value, expected[name].si.value, rtol=1e-9, atol=1e-11
        )


@pytest.mark.parametrize(
    "frame",
    [
        tell.FrameDescriptor("Moon", "ICRF"),
        tell.FrameDescriptor("Solar System Barycenter", "ICRF"),
    ],
)
def test_states_not_centered_on_the_earth_are_rejected(frame):
    state = tell.kepler(KEPLER, T0).pvt().transform_to(frame)
    with pytest.raises(ValueError, match="not centered on the Earth"):
        state.kepler()


def test_states_without_an_epoch_are_rejected():
    with pytest.raises(ValueError, match="needs its epoch"):
        tell.pvtcart([7000, 0, 0, 0, 7.5, 0], None).kepler()


# --- HDF5 -------------------------------------------------------------------


@pytest.mark.parametrize(
    "elset",
    [
        tell.kepler(KEPLER | {"ma": [350, 10] * u.deg}, T2),
        tell.kepler(_without(KEPLER, "ma") | {"ta": 3 * u.rad}, T0),
        tell.equinoctial(EQUINOCTIAL, T0),
        tell.equinoctial(EQUINOCTIAL | {"ml": [10, 20] * u.deg}, T2),
        tell.circular(CIRCULAR | {"sma": [7000, 7100] * u.km}, T2),
    ],
    ids=[
        "kepler-series",
        "kepler-ta-rad",
        "equinoctial",
        "equinoctial-series",
        "circular-series",
    ],
)
def test_element_sets_round_trip_through_hdf5(elset):
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "elements.h5")
        save(elset, path)
        loaded = load(path)
    assert loaded == elset
    assert loaded.elements.unit == elset.elements.unit


def test_mean_element_set_is_equal_after_reload():
    record = {
        "OBJECT_NAME": "ISS",
        "OBJECT_TYPE": "PAYLOAD",
        "NORAD_CAT_ID": "25544",
        "OBJECT_ID": "1998-067A",
        "EPOCH": "2026-01-01T00:00:00.000000",
        "SEMIMAJOR_AXIS": "6780.0",
        "ECCENTRICITY": "0.0005",
        "INCLINATION": "51.6",
        "RA_OF_ASC_NODE": "10.0",
        "ARG_OF_PERICENTER": "20.0",
        "MEAN_ANOMALY": "30.0",
        "MEAN_MOTION": "15.5",
        "MEAN_MOTION_DOT": "0.0001",
        "MEAN_MOTION_DDOT": "0",
        "PERIOD": "92.9",
        "PERIAPSIS": "400",
        "APOAPSIS": "410",
        "BSTAR": "0.0001",
        "MEAN_ELEMENT_THEORY": "SGP4",
        "TLE_LINE1": "1 line",
        "TLE_LINE2": "2 line",
    }
    second = record | {"EPOCH": "2026-01-02T00:00:00.000000"}
    for records, scalar in (([record], True), ([record, second], False)):
        elset = spacetrack._meanelset(records, scalar=scalar)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "mean.h5")
            save(elset, path)
            assert load(path) == elset


# The same orbit as a state and as elements, in the standard order (#97)
_STATE = tell.sample_orbit("leo2").pvt()


def _shuffled(values, seed):
    """Elements, a dict or a structured Quantity, as a dict in a shuffled
    order."""
    names = list(values) if isinstance(values, dict) else list(values.dtype.names)
    np.random.default_rng(seed).shuffle(names)
    return {name: values[name] for name in names}


@pytest.mark.parametrize(
    ("build", "convert", "given"),
    [
        (tell.kepler, "kepler", ["sma", "ecc", "inc", "argper", "raan", "ma"]),
        (tell.kepler, "kepler", ["ma", "raan", "argper", "inc", "ecc", "sma"]),
        (tell.kepler, "kepler", ["period", "altper", "raan", "ma", "inc", "argper"]),
        (tell.equinoctial, "equinoctial", None),
        (tell.circular, "circular", None),
    ],
)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fields_are_in_the_standard_order(build, convert, given, seed):
    """Whatever order the elements are given in, the fields are in the order
    the conversion from a state gives, so the same orbit compares equal."""
    standard = getattr(_STATE, convert)().elements
    values = {name: standard[name] for name in given} if given else standard
    built = build(_shuffled(values, seed))
    assert built.dtype.names == standard.dtype.names
    again = build(_shuffled(values, seed + 10))
    assert built == again
    assert np.array_equal(tell.quantity_to_array(built), tell.quantity_to_array(again))
    assert np.allclose(
        tell.quantity_to_array(built), tell.quantity_to_array(standard), rtol=1e-9
    )


def test_series_fields_are_in_the_standard_order():
    times = _STATE.time + np.arange(3) * u.min
    standard = _STATE.kepler().elements
    values = {
        name: np.repeat(standard[name].value, 3) * standard[name].unit
        for name in ["ma", "raan", "argper", "inc", "ecc", "sma"]
    }
    built = tell.kepler(values, times)
    assert built.elements.dtype.names == standard.dtype.names
    stacked = np.concatenate([built.elements, built.elements])
    assert stacked.dtype.names == standard.dtype.names
