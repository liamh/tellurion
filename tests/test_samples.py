"""Tests for the sample orbits shared by the tests and tutorials (#94)."""

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell

NAMES = ["leo1", "leo2", "leo3", "geo1", "ell1", "ell2", "vang1", "gps1"]


def test_names():
    assert list(tell.SAMPLE_ORBITS) == NAMES


def test_descriptions_are_text():
    for description in tell.SAMPLE_ORBITS.values():
        assert isinstance(description, str)
        assert description


def test_read_only():
    with pytest.raises(TypeError):
        tell.SAMPLE_ORBITS["new"] = "a new orbit"


@pytest.mark.parametrize("name", NAMES)
def test_sample_is_keplerian_element_set(name):
    orbit = tell.sample_orbit(name)
    assert isinstance(orbit, tell.ElementSetT)
    assert tell.element_type(orbit) == "keplerian"
    assert orbit.time.scale == "utc"
    assert orbit.time.isscalar


def test_new_object_each_time():
    assert tell.sample_orbit("leo1") is not tell.sample_orbit("leo1")


@pytest.mark.parametrize(
    ("name", "field", "value"),
    [
        ("leo1", "altper", 350 * u.km),
        ("leo1", "altapo", 350 * u.km),
        ("leo1", "inc", 55 * u.deg),
        ("leo2", "altper", 525 * u.km),
        ("leo2", "altapo", 555 * u.km),
        ("leo2", "inc", 28.5 * u.deg),
        ("leo3", "sma", 6600 * u.km),
        ("leo3", "ecc", 0 * u.one),
        ("geo1", "ecc", 0 * u.one),
        ("geo1", "inc", 0 * u.deg),
        ("geo1", "period", 1 * u.sday),
        ("ell1", "altper", 350 * u.km),
        ("ell2", "altper", 160 * u.km),
        ("ell2", "altapo", 20250 * u.km),
        ("ell2", "ma", 0 * u.deg),
        ("vang1", "altper", 600 * u.km),
        ("vang1", "altapo", 12000 * u.km),
        ("gps1", "period", 0.5 * u.sday),
        ("gps1", "inc", 55 * u.deg),
    ],
)
def test_defining_values(name, field, value):
    """Each sample has the values its description gives."""
    actual = tell.sample_orbit(name).elements[field]
    np.testing.assert_allclose(actual.to_value(value.unit), value.value, atol=1e-6)


def test_transfer_orbit_apogee_is_geostationary():
    apogee = tell.sample_orbit("ell1").elements["altapo"]
    geo = tell.sample_orbit("geo1").elements["altper"]
    np.testing.assert_allclose(apogee.to_value(u.km), geo.to_value(u.km), rtol=1e-9)


def test_decaying_orbit_is_low():
    """leo3 is below 250 km, low enough to decay within days under drag."""
    assert tell.sample_orbit("leo3").elements["altper"] < 250 * u.km


@pytest.mark.parametrize("name", ["leo9", "LEO1", "", 3, None])
def test_unknown_name(name):
    with pytest.raises(ValueError, match="the samples are: leo1, leo2"):
        tell.sample_orbit(name)


def test_fixtures_use_the_samples(leo2, ell2):
    """The orbit fixtures in conftest.py are built from the samples."""
    for fixture, name in ((leo2, "leo2"), (ell2, "ell2")):
        np.testing.assert_array_equal(
            tell.quantity_to_array(fixture["kep"].elements),
            tell.quantity_to_array(tell.sample_orbit(name).elements),
        )
        assert fixture["kep"].time == tell.sample_orbit(name).time
