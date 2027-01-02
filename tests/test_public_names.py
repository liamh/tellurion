"""The public names merged or made internal in 0.2.3 (#140)."""

import subprocess
import sys

import astropy.units as u
import numpy as np
import pytest
from astropy.timeseries import TimeSeries

import tellurion as tell

GCRF = tell.FrameDescriptor("Earth", "GCRF")


@pytest.fixture(scope="module")
def orbit():
    return tell.sample_orbit("ell2")


@pytest.fixture(scope="module")
def result(orbit):
    return tell.propagate(
        orbit, np.arange(4) * 10 * u.min, propagator="keplerian", output="pvt"
    )


def _old(name):
    with pytest.warns(DeprecationWarning, match=rf"tellurion\.{name} is deprecated"):
        return getattr(tell, name)


@pytest.mark.parametrize("name", sorted(tell._DEPRECATED))
def test_deprecated_names_still_work_with_a_warning(name):
    assert name not in tell.__all__
    assert name not in dir(tell)
    _old(name)
    _old(name)  # every use warns, not only the first


def test_importing_everything_does_not_warn():
    code = "from tellurion import *"
    subprocess.run([sys.executable, "-W", "error", "-c", code], check=True)


def test_element_type(orbit, result):
    sets = {
        "keplerian": orbit,
        "equinoctial": orbit.pvt().equinoctial(),
        "circular": orbit.pvt().circular(),
    }
    for kind, elements in sets.items():
        assert tell.element_type(elements) == kind
        assert tell.element_type(elements.elements) == kind
    assert tell.element_type(result.pvt().kepler()) == "keplerian"
    for other in (orbit.pvt(), 7000 * u.km, "keplerian", None):
        assert tell.element_type(other) is None


def test_deprecated_names_agree_with_their_replacements(orbit, result):
    state, states = orbit.pvt(), result.pvt()
    assert _old("pvt")(orbit) == state
    assert _old("transform_state")(states, GCRF) == states.transform_to(GCRF)
    assert _old("transform_pvt")(states, GCRF) == states.transform_to(GCRF)
    a, b = states.position_vector, states.transform_to(GCRF).position_vector
    expected = _old("magdiff")(a, b)
    assert np.all(np.linalg.norm(a - b, axis=-1) == expected)
    old = tell.propagate(
        orbit,
        1 * u.hour,
        forceenv=_old("kepleranalytic")(earth_model="wgs84"),
        output="pvt",
    )
    new = tell.propagate(
        orbit,
        1 * u.hour,
        propagator="keplerian",
        forceenv=tell.setgravity(0, 0, earth_model="wgs84"),
        output="pvt",
    )
    assert old.pvt() == new.pvt()


def test_elementval_of_a_series_matches_each_state(result):
    states = result.pvt()
    names = ["sma", "altper", "ta"]
    each = [tell.elementval(state, names) for state in states]
    for series in (states, result, result.ephemeris(), states.kepler()):
        table = tell.elementval(series, names)
        assert isinstance(table, TimeSeries)
        assert table.colnames == ["time", *names]
        for column, name in enumerate(names):
            unit = each[0][column].unit
            expected = [row[column].to_value(unit) for row in each]
            np.testing.assert_allclose(
                table[name].to_value(unit), expected, rtol=1e-9, atol=1e-9
            )
            values = tell.elementval(series, name)
            assert isinstance(values, u.Quantity)
            np.testing.assert_array_equal(values, table[name])
    old = _old("tselements")(result.ephemeris(), names)
    np.testing.assert_array_equal(
        old["ta"], tell.elementval(result.ephemeris(), names)["ta"]
    )


def test_elementval_of_one_state_is_unchanged(orbit):
    value = tell.elementval(orbit, "sma")
    assert value.isscalar
    values = tell.elementval(orbit.pvt(), ["sma", "ecc"])
    assert isinstance(values, list)
    assert u.isclose(values[0], value)


def test_elementval_series_of_equinoctial_sets_gives_their_own_type(result):
    sets = result.pvt().equinoctial()
    table = tell.elementval(sets, ["ex", "ey"])
    np.testing.assert_allclose(table["ex"], sets.elements["ex"], atol=1e-12)


def test_elementval_of_a_single_sample(orbit):
    result = tell.propagate(orbit, 10 * u.min, include_init=False, output="pvt")
    assert tell.elementval(result, "sma").isscalar
    assert len(tell.elementval(result.ephemeris(), ["sma"])) == 1
