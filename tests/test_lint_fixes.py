"""Behavior changed by the ruff clean-up (#53)."""

import pickle
from unittest import mock

import astropy.units as u
import pytest

import tellurion as tell
from tellurion.core import pvhelper, spacetrack, util


def test_magdiff_rejects_series_of_different_lengths():
    a = tell.pvtcart([[7000, 0, 0, 0, 7.5, 0]] * 3, None).position_vector
    b = tell.pvtcart([[7000, 0, 0, 0, 7.5, 0]] * 2, None).position_vector
    with pytest.raises(ValueError, match="shorter|longer"):
        util.magdiff(a, b)


def test_spherical_coordinates_need_three_components():
    with pytest.raises(ValueError, match="shorter|longer"):
        pvhelper._sphericalpv([1 * u.deg, 2 * u.deg])


def test_spherical_default_labels_are_not_shared():
    first = pvhelper._sphericalpv([1 * u.deg, 2 * u.deg, 3 * u.km])
    second = pvhelper._sphericalpv(
        [4 * u.deg, 5 * u.deg, 6 * u.km],
        [1 * u.deg / u.s, 2 * u.deg / u.s, 3 * u.km / u.s],
    )
    assert first.dtype.names == ("rtasc", "decl", "distance")
    assert second.dtype.names == (
        "rtasc",
        "decl",
        "distance",
        "rtasc_r",
        "decl_r",
        "distance_r",
    )


def test_orekit_available_does_not_hide_unexpected_errors():
    with (
        mock.patch.object(tell, "_import_module", side_effect=KeyError("bug")),
        pytest.raises(KeyError),
    ):
        tell.orekit_available()
    with mock.patch.object(tell, "_import_module", side_effect=ImportError):
        assert tell.orekit_available() in (True, False)


def test_mean_element_sets_are_unhashable():
    elset = spacetrack.MeanElementSetT({}, None, ["1", "2"], "SGP4", {})
    with pytest.raises(TypeError, match="unhashable"):
        hash(elset)


def test_earth_observation_is_a_named_tuple():
    observation = tell.EarthObservationT("station", 1 * u.deg, None)
    assert observation._fields == ("station", "obs", "time")
    assert pickle.loads(pickle.dumps(observation)) == observation
    assert "Station" in tell.EarthObservationT.__doc__
