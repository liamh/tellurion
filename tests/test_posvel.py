"""
Comprehensive test suite for posvel module.

Tests position and velocity handling with AstroPy-style conventions.
"""

import importlib
from types import SimpleNamespace

import astropy.time
import astropy.units as u
import numpy as np
import pytest
from astropy.timeseries import TimeSeries
from numpy.testing import assert_allclose

from tellurion.astro import time as atime, units as tell_units

# Import the module to test
from tellurion.core import FrameDescriptor, FrameKind, posvel
from tellurion.core.posvel import PositionT, PositionVelocityT, spherical_angle_names

# Test data: satellite states (km, km/s, MJD)
# Dump data in SI at full precision
#  np.set_printoptions(precision=16)
#  demoa.propn.ephem.pvt().to_array()
SATELLITE_STATES_m = np.array(
    [
        [
            5740132.68349,
            3314067.15,
            0.0,
            -2750.82684,
            4764.5718400000005,
            5501.65367,
            60676.0,
        ],
        [
            4581815.8086414365,
            4512263.175300685,
            1616826.633579345,
            -4891.448994373261,
            3141.5916390539796,
            5166.422663426453,
            60676.00347222222,
        ],
        [
            2865499.627198302,
            5161045.3831239175,
            3036846.5973876943,
            -6432.386721110699,
            1140.4152997483332,
            4203.821979784255,
            60676.006944444445,
        ],
        [
            801265.5186635376,
            5183536.72810986,
            4088441.727473798,
            -7187.958175073694,
            -990.1159832057442,
            2736.513492596365,
            60676.010416666664,
        ],
        [
            1359960.4135013185,
            4580209.018283869,
            4646557.569878746,
            -7074.061712797389,
            -2989.0709511248806,
            948.4194787381766,
            60676.01388888889,
        ],
        [
            3358332.5947880326,
            3427320.1009210977,
            4647312.570345052,
            -6115.173294019763,
            -4617.482818602055,
            -941.2707751617605,
            60676.01736111111,
        ],
        [
            4956791.986645598,
            1865868.1956239555,
            4094285.249660138,
            -4436.283289105959,
            -5686.778784033234,
            -2706.75324733447,
            60676.020833333336,
        ],
        [
            5968503.631257458,
            83291.80532639672,
            3056384.6340837656,
            -2243.2158897858735,
            -6078.384156990985,
            -4142.427147818573,
            60676.024305555555,
        ],
        [
            6277207.599631215,
            -1709253.233206629,
            1658347.0778792806,
            204.18625084661036,
            -5753.624175544211,
            -5084.877823796807,
            60676.02777777778,
        ],
        [
            5848976.975063754,
            -3301215.6206595753,
            65551.89665418287,
            2621.940233178246,
            -4754.696329165089,
            -5428.657923351877,
            60676.03125,
        ],
        [
            4734934.460366363,
            -4506102.992803526,
            -1534932.4332061035,
            4731.935799049163,
            -3198.1666192098874,
            -5135.661435806881,
            60676.03472222222,
        ],
        [
            3065182.546311113,
            -5182038.024056856,
            -2955185.2981953565,
            6290.263956710347,
            -1262.3432221895998,
            -4238.353275838781,
            60676.038194444445,
        ],
        [
            1034645.953016234,
            -5247728.3845713185,
            -4027343.115521708,
            7112.606684996648,
            830.5532720344688,
            -2837.023108899671,
            60676.041666666664,
        ],
    ]
)

SATELLITE_STATES = np.hstack(
    (SATELLITE_STATES_m[:, 0:6] / 1000, SATELLITE_STATES_m[:, 6].reshape(13, 1))
)


class TestPositionT:
    """Tests for PositionT class (position without velocity)."""

    def test_create_from_cartesian(self):
        """Test creating PositionT from Cartesian coordinates."""
        pos = SATELLITE_STATES[0, 0:3] * u.km
        time = astropy.time.Time(60676.0, format="mjd")

        pt = posvel.PositionT(time=time, cartesian=pos)

        assert pt.time == time
        assert pt.isscalar is True
        assert_allclose(pt.cartesian.to(u.km).value, pos.value, rtol=1e-10)

    def test_create_without_time(self):
        """Test creating PositionT without time information."""
        pos = SATELLITE_STATES[0, 0:3] * u.km

        pt = posvel.PositionT(time=None, cartesian=pos)

        assert pt.time is None
        assert_allclose(pt.cartesian.to(u.km).value, pos.value, rtol=1e-10)

    def test_position_vector_property(self):
        """Test position_vector property extraction."""
        pos = SATELLITE_STATES[0, 0:3] * u.km
        time = astropy.time.Time(60676.0, format="mjd")

        pt = posvel.PositionT(time=time, cartesian=pos)

        assert_allclose(pt.position_vector.to(u.km).value, pos.value, rtol=1e-10)

    def test_has_velocity_false(self):
        """Test that PositionT reports no velocity."""
        pos = SATELLITE_STATES[0, 0:3] * u.km
        time = astropy.time.Time(60676.0, format="mjd")

        pt = posvel.PositionT(time=time, cartesian=pos)

        assert pt.has_velocity is False

    def test_copy(self):
        """Test copying PositionT."""
        pos = SATELLITE_STATES[0, 0:3] * u.km
        time = astropy.time.Time(60676.0, format="mjd")
        aux = {"label": "test"}

        pt1 = posvel.PositionT(time=time, cartesian=pos, aux=aux)
        pt2 = pt1.copy()

        # Modify original
        pt1.aux["label"] = "modified"

        # Copy should be independent
        assert pt2.aux["label"] == "test"
        assert_allclose(pt2.cartesian.to(u.km).value, pos.value, rtol=1e-10)

    def test_multiple_positions(self):
        """Test creating PositionT with multiple positions."""
        positions = SATELLITE_STATES[:, :3] * u.km
        times = astropy.time.Time(SATELLITE_STATES[:, 6], format="mjd")

        pt = posvel.PositionT(time=times, cartesian=positions)

        assert pt.isscalar is False
        assert len(pt) == len(SATELLITE_STATES)
        assert_allclose(pt.cartesian.to(u.km).value, positions.value, rtol=1e-10)

    def test_indexing(self):
        """Test indexing into multiple positions."""
        positions = SATELLITE_STATES[:5, :3] * u.km
        times = astropy.time.Time(SATELLITE_STATES[:5, 6], format="mjd")

        pt = posvel.PositionT(time=times, cartesian=positions)

        # Test single index
        pt_single = pt[0]
        assert pt_single.isscalar is True
        assert_allclose(
            pt_single.cartesian.to(u.km).value, positions[0].value, rtol=1e-10
        )

        # Test slice
        pt_slice = pt[1:3]
        assert len(pt_slice) == 2
        assert_allclose(
            pt_slice.cartesian.to(u.km).value, positions[1:3].value, rtol=1e-10
        )

    def test_concatenate(self):
        """Test concatenating PositionT objects."""
        pos1 = SATELLITE_STATES[0, :3] * u.km
        pos2 = SATELLITE_STATES[1, :3] * u.km
        time1 = astropy.time.Time(SATELLITE_STATES[0, 6], format="mjd")
        time2 = astropy.time.Time(SATELLITE_STATES[1, 6], format="mjd")

        pt1 = posvel.PositionT(time=time1, cartesian=pos1)
        pt2 = posvel.PositionT(time=time2, cartesian=pos2)

        pt_combined = pt1.concatenate(pt2)

        assert len(pt_combined) == 2
        assert pt_combined.isscalar is False

    def test_to_array_with_time(self):
        """Test converting to array with time."""
        pos = np.array([5740132.6835, 3314067.15, 0.0]) * u.km
        time = astropy.time.Time(60676.0, format="mjd")

        pt = posvel.PositionT(time=time, cartesian=pos)
        arr = pt.to_array()

        assert arr.shape == (1, 4)  # [x, y, z, time]
        assert_allclose(arr[0, :3], pos.to(u.km).value, rtol=1e-10)
        assert_allclose(arr[0, 3], 60676.0, rtol=1e-10)

    def test_to_array_without_time(self):
        """Test converting to array without time."""
        pos = np.array([5740132.6835, 3314067.15, 0.0]) * u.km

        pt = posvel.PositionT(time=None, cartesian=pos)
        arr = pt.to_array()

        assert arr.shape == (3,)  # [x, y, z]
        assert_allclose(arr, pos.to(u.km).value, rtol=1e-10)
        assert_allclose(
            pt.to_array(specunits=tell_units.siunits), pos.to(u.m).value, rtol=1e-10
        )

    def test_ephemeris(self):
        """Test creating ephemeris TimeSeries."""
        positions = SATELLITE_STATES[:3, :3] * u.km
        times = astropy.time.Time(SATELLITE_STATES[:3, 6], format="mjd")

        pt = posvel.PositionT(time=times, cartesian=positions)
        ts = pt.ephemeris()

        assert isinstance(ts, TimeSeries)
        assert len(ts) == 3


class TestPositionVelocityT:
    """Tests for PositionVelocityT class (position and velocity)."""

    def test_create_from_cartesian(self):
        """Test creating PositionVelocityT from Cartesian coordinates."""
        state = SATELLITE_STATES[0, :6]
        time = astropy.time.Time(SATELLITE_STATES[0, 6], format="mjd")

        pvt = posvel.pvtcart(state, time)

        assert isinstance(pvt, posvel.PositionVelocityT)
        assert pvt.time == time
        assert pvt.isscalar is True
        assert pvt.has_velocity is True

    def test_frame_descriptor_is_preserved(self):
        frame = FrameDescriptor("Earth", "EME2000")
        pvt = posvel.pvtcart(SATELLITE_STATES[:3], None, frame=frame)

        assert pvt.frame == frame
        assert pvt[0].frame == frame
        assert pvt.copy().frame == frame
        assert pvt.position.frame == frame
        assert (
            FrameDescriptor(
                "reference spacecraft",
                "LVLH",
                FrameKind.LOCAL_ORBITAL,
                "chief-1",
            ).reference
            == "chief-1"
        )

    def test_concatenate_rejects_mismatched_frames(self):
        earth_frame = FrameDescriptor("Earth", "EME2000")
        barycentric_frame = FrameDescriptor("Solar System Barycenter", "ICRF")
        first = posvel.pvtcart(SATELLITE_STATES[0], None, frame=earth_frame)
        second = posvel.pvtcart(SATELLITE_STATES[1], None, frame=barycentric_frame)

        with pytest.raises(ValueError, match="different frames"):
            first.concatenate(second)

    def test_frame_descriptor_requires_typed_value(self):
        with pytest.raises(TypeError, match="FrameDescriptor"):
            posvel.PositionVelocityT(
                time=None,
                cartesian=posvel.pvtcart(SATELLITE_STATES[0, :6], None).cartesian,
                frame="EME2000",
            )

    def test_position_extraction(self):
        """Test extracting position-only as PositionT."""
        state = SATELLITE_STATES[0, :6]
        time = astropy.time.Time(SATELLITE_STATES[0, 6], format="mjd")

        pvt = posvel.pvtcart(state, time)
        pt = pvt.position

        assert isinstance(pt, posvel.PositionT)
        assert pt.has_velocity is False

    def test_pv_legacy_property(self):
        """Test legacy 'pv' property alias."""
        state = SATELLITE_STATES[0, :6]
        time = astropy.time.Time(SATELLITE_STATES[0, 6], format="mjd")

        pvt = posvel.pvtcart(state, time)

        # pv should be alias for cartesian
        assert np.all(pvt.pv == pvt.cartesian)

    def test_copy(self):
        """Test copying PositionVelocityT."""
        state = SATELLITE_STATES[0, :6]
        time = astropy.time.Time(SATELLITE_STATES[0, 6], format="mjd")

        pvt1 = posvel.pvtcart(state, time)
        pvt2 = pvt1.copy()

        # Verify independence
        assert pvt2.time == pvt1.time
        assert np.all(pvt2.cartesian == pvt1.cartesian)

    def test_multiple_states(self):
        """Test creating PositionVelocityT with multiple states."""
        pvt = posvel.pvtcart(SATELLITE_STATES, None)  # time in last column

        assert pvt.isscalar is False
        assert len(pvt) == len(SATELLITE_STATES)

    def test_indexing(self):
        """Test indexing into multiple states."""
        pvt = posvel.pvtcart(SATELLITE_STATES[:5], None)

        # Test single index
        pvt_single = pvt[0]
        assert pvt_single.isscalar is True

        # Test slice
        pvt_slice = pvt[1:3]
        assert len(pvt_slice) == 2

    def test_concatenate(self):
        """Test concatenating PositionVelocityT objects."""
        state1 = SATELLITE_STATES[0]
        state2 = SATELLITE_STATES[1]

        pvt1 = posvel.pvtcart(state1, None)
        pvt2 = posvel.pvtcart(state2, None)

        pvt_combined = pvt1.concatenate(pvt2)

        assert len(pvt_combined) == 2
        assert pvt_combined.isscalar is False

    def test_merge_and_timeorder(self):
        """Test merging and time ordering."""
        # Create states out of time order
        state1 = SATELLITE_STATES[2]
        state2 = SATELLITE_STATES[0]
        state3 = SATELLITE_STATES[1]

        pvt1 = posvel.pvtcart(state1, None)
        pvt2 = posvel.pvtcart(state2, None)
        pvt3 = posvel.pvtcart(state3, None)

        # Merge and order
        pvt_merged = pvt1.merge(pvt2).merge(pvt3)

        assert len(pvt_merged) == 3
        # Verify time ordering
        times = pvt_merged.time.mjd
        assert np.all(times[:-1] <= times[1:])

    def test_to_array(self):
        """Test converting to array."""
        state = SATELLITE_STATES[0]
        pvt = posvel.pvtcart(state, None)

        arr = pvt.to_array()

        assert arr.shape == (1, 7)  # [x, y, z, vx, vy, vz, time]
        # Position and velocity in km and km/s, as pvtcart assumes
        assert_allclose(arr[0, :6], state[:6], rtol=1e-10)
        si = pvt.to_array(specunits=tell_units.siunits)
        assert_allclose(si[0, :6], state[:6] * 1000, rtol=1e-10)
        # Time
        assert_allclose(arr[0, 6], state[6], rtol=1e-10)

    def test_to_array_multiple(self):
        """Test converting multiple states to array."""
        pvt = posvel.pvtcart(SATELLITE_STATES, None)
        arr = pvt.to_array()

        assert arr.shape == (len(SATELLITE_STATES), 7)
        # Verify first state
        assert_allclose(arr[:, :6], SATELLITE_STATES[:, :6], rtol=1e-10)

    def test_ephemeris(self):
        """Test creating ephemeris TimeSeries."""
        pvt = posvel.pvtcart(SATELLITE_STATES[:5], None)
        ts = pvt.ephemeris()

        assert isinstance(ts, TimeSeries)
        assert len(ts) == 5
        # Check that position and velocity columns exist
        assert "position" in ts.colnames or any(
            "position" in col for col in ts.colnames
        )

    def test_ephemeris_with_elapsed(self):
        """Test ephemeris with elapsed time column."""
        pvt = posvel.pvtcart(SATELLITE_STATES[:5], None)
        ts = pvt.ephemeris(elapsed=True)

        assert "elapsed" in ts.colnames

    def test_pvt_method(self):
        """Test pvt() method returns self."""
        state = SATELLITE_STATES[0]
        pvt = posvel.pvtcart(state, None)

        assert pvt.pvt() is pvt

    def test_kepler_method_delegates_to_ork_converter(self, monkeypatch):
        """Test kepler() stays as the core wrapper and delegates lazily."""
        pvt = posvel.pvtcart(SATELLITE_STATES[0], None)
        sentinel = object()
        calls = []

        def fake_import(name):
            calls.append(("import", name))
            return SimpleNamespace(
                _kepler=lambda arg, **kwargs: (
                    calls.append(("kepler", arg, kwargs)) or sentinel
                )
            )

        monkeypatch.setattr(importlib, "import_module", fake_import)

        assert pvt.kepler(mean_time_element=False) is sentinel
        assert calls == [
            ("import", "tellurion.ork.element"),
            ("kepler", pvt, {"mean_time_element": False}),
        ]

    def test_equinoctial_method_delegates_to_ork_converter(self, monkeypatch):
        """Test equinoctial() stays as the core wrapper and delegates lazily."""
        pvt = posvel.pvtcart(SATELLITE_STATES[0], None)
        sentinel = object()
        calls = []

        def fake_import(name):
            calls.append(("import", name))
            return SimpleNamespace(
                _equinoctial=lambda arg, **kwargs: (
                    calls.append(("equinoctial", arg, kwargs)) or sentinel
                )
            )

        monkeypatch.setattr(importlib, "import_module", fake_import)

        assert pvt.equinoctial(mean_time_element=False) is sentinel
        assert calls == [
            ("import", "tellurion.ork.element"),
            ("equinoctial", pvt, {"mean_time_element": False}),
        ]

    def test_circular_method_delegates_to_ork_converter(self, monkeypatch):
        """Test circular() stays as the core wrapper and delegates lazily."""
        pvt = posvel.pvtcart(SATELLITE_STATES[0], None)
        sentinel = object()
        calls = []

        def fake_import(name):
            calls.append(("import", name))
            return SimpleNamespace(
                _circular=lambda arg, **kwargs: (
                    calls.append(("circular", arg, kwargs)) or sentinel
                )
            )

        monkeypatch.setattr(importlib, "import_module", fake_import)

        assert pvt.circular(mean_time_element=False) is sentinel
        assert calls == [
            ("import", "tellurion.ork.element"),
            ("circular", pvt, {"mean_time_element": False}),
        ]


class TestPvtcartFunction:
    """Tests for the pvtcart() helper function."""

    def test_single_state_with_time(self):
        """Test creating from single state with explicit time."""
        state = SATELLITE_STATES[0, :6]
        time = astropy.time.Time(SATELLITE_STATES[0, 6], format="mjd")

        pvt = posvel.pvtcart(state, time)

        assert isinstance(pvt, posvel.PositionVelocityT)
        assert pvt.isscalar is True

    def test_single_state_time_in_array(self):
        """Test creating from single state with time in array."""
        state = SATELLITE_STATES[0]  # includes time as last element

        pvt = posvel.pvtcart(state, None)

        assert isinstance(pvt, posvel.PositionVelocityT)
        assert_allclose(pvt.time.mjd, SATELLITE_STATES[0, 6], rtol=1e-10)

    def test_multiple_states(self):
        """Test creating from multiple states."""
        pvt = posvel.pvtcart(SATELLITE_STATES, None)

        assert isinstance(pvt, posvel.PositionVelocityT)
        assert len(pvt) == len(SATELLITE_STATES)

    def test_position_only_3_elements(self):
        """Test creating PositionT from 3-element array."""
        pos = SATELLITE_STATES[0, :3]
        time = astropy.time.Time(SATELLITE_STATES[0, 6], format="mjd")

        pt = posvel.pvtcart(pos, time)

        assert isinstance(pt, posvel.PositionT)
        assert pt.has_velocity is False

    def test_position_only_with_time_column(self):
        """Test creating PositionT from 4-column array."""
        pos_time = np.column_stack([SATELLITE_STATES[:3, :3], SATELLITE_STATES[:3, 6]])

        pt = posvel.pvtcart(pos_time, None)

        assert isinstance(pt, posvel.PositionT)
        assert len(pt) == 3

    def test_list_input(self):
        """Test creating from list of arrays."""
        states_list = [SATELLITE_STATES[i, :6] for i in range(3)]
        times = astropy.time.Time(SATELLITE_STATES[:3, 6], format="mjd")

        pvt = posvel.pvtcart(states_list, times)

        assert len(pvt) == 3


class TestCoordinateConversion:
    """Tests for coordinate system conversion."""

    def test_cartesian_to_spherical_position_only(self):
        """Test conversion from Cartesian to spherical coordinates for PositionT."""
        pos = SATELLITE_STATES[0, :3] * u.km
        time = astropy.time.Time(SATELLITE_STATES[0, 6], format="mjd")

        pt = posvel.PositionT(time=time, cartesian=pos)
        sph = pt.spherical

        # Check structure
        assert "rtasc" in sph.dtype.names
        assert "decl" in sph.dtype.names
        assert "distance" in sph.dtype.names

    def test_cartesian_to_spherical_with_velocity(self):
        """Test Cartesian-to-spherical conversion for PositionVelocityT."""
        state = SATELLITE_STATES[0]
        pvt = posvel.pvtcart(state, None)

        sph = pvt.spherical

        # Check structure - should have position and velocity components
        assert "rtasc" in sph.dtype.names
        assert "decl" in sph.dtype.names
        assert "distance" in sph.dtype.names
        assert "rtasc_r" in sph.dtype.names
        assert "decl_r" in sph.dtype.names
        assert "distance_r" in sph.dtype.names


class TestAuxAttributes:
    """Tests for auxiliary attributes."""

    def test_create_with_aux(self):
        """Test creating with auxiliary attributes."""
        state = SATELLITE_STATES[0]
        aux = {"label": "test_satellite", "flag": "active"}
        time = astropy.time.Time(SATELLITE_STATES[0, 6], format="mjd")

        pvt = posvel.pvtcart(state[:6], time)
        pvt.aux = aux

        assert pvt.aux["label"] == "test_satellite"
        assert pvt.aux["flag"] == "active"

    def test_aux_in_ephemeris(self):
        """Test that aux attributes appear in ephemeris."""
        states = SATELLITE_STATES[:3]
        pvt = posvel.pvtcart(states, None)
        pvt.aux = {"label": ["sat1", "sat2", "sat3"]}

        ts = pvt.ephemeris()

        assert "label" in ts.colnames

    def test_aux_concatenation(self):
        """Test auxiliary attribute handling during concatenation."""
        state1 = SATELLITE_STATES[0]
        state2 = SATELLITE_STATES[1]

        pvt1 = posvel.pvtcart(state1, None)
        pvt1.aux = {"label": "sat1"}

        pvt2 = posvel.pvtcart(state2, None)
        pvt2.aux = {"label": "sat2"}

        pvt_combined = pvt1.concatenate(pvt2)

        assert "label" in pvt_combined.aux
        assert "sat1" in pvt_combined.aux["label"]
        assert "sat2" in pvt_combined.aux["label"]


class TestEdgeCases:
    """Tests for edge cases and error conditions."""

    def test_scalar_no_len(self):
        """Test that scalar objects raise TypeError for len()."""
        state = SATELLITE_STATES[0]
        pvt = posvel.pvtcart(state, None)

        with pytest.raises(TypeError, match="has no len"):
            len(pvt)

    def test_scalar_not_subscriptable(self):
        """Test that scalar objects are not subscriptable."""
        state = SATELLITE_STATES[0]
        pvt = posvel.pvtcart(state, None)

        with pytest.raises(TypeError, match="not subscriptable"):
            _ = pvt[0]

    def test_cannot_specify_both_coordinates(self):
        """Test that specifying both cartesian and spherical raises error."""
        pos = np.array([1.0, 2.0, 3.0]) * u.km
        time = astropy.time.Time(60676.0, format="mjd")

        # Create a dummy spherical coordinate
        sph = pos  # This would be real spherical coords in practice

        with pytest.raises(ValueError, match="Cannot specify both"):
            posvel.PositionT(time=time, cartesian=pos, spherical=sph)

    def test_must_specify_coordinates(self):
        """Test that omitting both coordinates raises error."""
        time = astropy.time.Time(60676.0, format="mjd")

        with pytest.raises(ValueError, match="Must specify either"):
            posvel.PositionT(time=time)


class TestLegacyCompatibility:
    """Tests for legacy compatibility features."""

    def test_pvt_alias(self):
        """Test that PVT is an alias for PositionVelocityT."""
        assert posvel.PVT is posvel.PositionVelocityT

    def test_pv_parameter_legacy(self):
        """Test legacy pv parameter in initialization."""
        pos = np.array([5740132.6835, 3314067.15, 0.0]) * u.km
        time = astropy.time.Time(60676.0, format="mjd")

        # Using legacy pv parameter
        pt = posvel.PositionT(time=time, pv=pos)

        assert_allclose(pt.cartesian.to(u.km).value, pos.value, rtol=1e-10)


class TestIntegration:
    """Integration tests with complete workflows."""

    def test_full_satellite_ephemeris_workflow(self):
        """Test complete workflow from data to ephemeris."""
        # Create from test data
        pvt = posvel.pvtcart(SATELLITE_STATES, None)

        # Verify creation
        assert len(pvt) == len(SATELLITE_STATES)

        # Extract subset
        pvt_subset = pvt[2:8]
        assert len(pvt_subset) == 6

        # Create ephemeris
        eph = pvt_subset.ephemeris()
        assert isinstance(eph, TimeSeries)
        assert len(eph) == 6

        # Convert back to array
        arr = pvt_subset.to_array()
        assert arr.shape == (6, 7)

    def test_merge_different_orbits(self):
        """Test merging data from different time periods."""
        # Split data into two parts
        pvt1 = posvel.pvtcart(SATELLITE_STATES[:5], None)
        pvt2 = posvel.pvtcart(SATELLITE_STATES[5:], None)

        # Merge
        pvt_merged = pvt1.merge(pvt2)

        # Should have all data in time order
        assert len(pvt_merged) == len(SATELLITE_STATES)

        # Verify time ordering
        times = pvt_merged.time.mjd
        assert np.all(times[:-1] <= times[1:])

    def test_roundtrip_to_array_and_back(self):
        """Test converting to array and back."""
        pvt1 = posvel.pvtcart(SATELLITE_STATES[:3], None)

        # Convert to array in SI units, and read back in SI units
        arr = pvt1.to_array(specunits=tell_units.siunits)
        pvt2 = posvel.pvtcart(arr, None, specunits=tell_units.siunits)

        # Should match
        assert len(pvt2) == len(pvt1)
        assert_allclose(
            pvt2.position_vector.to(u.m).value,
            pvt1.position_vector.to(u.m).value,
            rtol=1e-10,
        )


class TestMonkeyPatchedMethods:
    """Tests for monkey-patched methods on AstroPy classes."""

    def test_timeseries_pvt_method(self):
        """Test .pvt() method added to TimeSeries."""
        pvt = posvel.pvtcart(SATELLITE_STATES[:3], None)
        ts = pvt.ephemeris()

        # Convert back using monkey-patched method
        pvt_back = ts.pvt()

        assert isinstance(pvt_back, (posvel.PositionT, posvel.PositionVelocityT))
        assert len(pvt_back) == 3

    def test_table_row_pvt_method(self):
        """Test .pvt() method added to Table Row."""
        pvt = posvel.pvtcart(SATELLITE_STATES[:3], None)
        ts = pvt.ephemeris()

        # Get single row and convert
        row = ts[0]
        pvt_single = row.pvt()

        assert isinstance(pvt_single, (posvel.PositionT, posvel.PositionVelocityT))
        assert pvt_single.isscalar is True


class TestQuantityExtension:
    """Tests for Quantity.tovector() extension."""

    def test_scalar_to_vector(self):
        """Test tovector() on scalar Quantity."""
        scalar_q = 5.0 * u.km

        with pytest.warns(DeprecationWarning, match="np.atleast_1d"):
            vector_q = scalar_q.tovector()

        assert vector_q.shape == (1,)
        assert vector_q[0] == scalar_q

    def test_vector_unchanged(self):
        """Test tovector() on already-vector Quantity."""
        vector_q = np.array([1.0, 2.0, 3.0]) * u.km

        with pytest.warns(DeprecationWarning, match="np.atleast_1d"):
            result = vector_q.tovector()

        assert np.all(result == vector_q)
        assert result.shape == vector_q.shape


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])


# -----------------------------------------------------------------------
# Long concatenation (issue #21)
# -----------------------------------------------------------------------


def _scalar_states(n):
    """``n`` single-epoch states, one minute apart, cycling the test data."""
    rows = np.resize(SATELLITE_STATES, (n, 7)).copy()
    rows[:, 6] = 60676.0 + np.arange(n) / 1440.0
    series = posvel.pvtcart(rows, None)
    return [series[i] for i in range(n)]


def test_concatenate_long_list_is_not_recursive():
    """A list far beyond the recursion limit concatenates in linear time."""
    import sys
    import time

    n = 10_000
    assert n > sys.getrecursionlimit()
    states = _scalar_states(n)
    start = time.perf_counter()
    combined = states[0].copy().concatenate(states[1:])
    elapsed = time.perf_counter() - start
    assert len(combined) == n
    assert combined.isscalar is False
    assert_allclose(
        combined.time.mjd, 60676.0 + np.arange(n) / 1440.0, rtol=0, atol=1e-9
    )
    assert_allclose(
        combined.cartesian["position"].to_value(u.km),
        np.resize(SATELLITE_STATES, (n, 7))[:, :3],
        rtol=1e-12,
    )
    assert elapsed < 5.0  # the recursive version failed; a quadratic one takes minutes


def test_merge_long_list_sorts():
    states = _scalar_states(3000)
    merged = states[-1].merge(states[-2::-1])
    assert len(merged) == 3000
    assert np.all(np.diff(merged.time.mjd) > 0)


def test_concatenate_does_not_modify_the_list_or_its_items():
    states = _scalar_states(4)
    others = states[1:]
    states[0].copy().concatenate(others)
    assert len(others) == 3 and all(item.isscalar for item in others)


def test_concatenate_keeps_time_precision_and_scale():
    first = posvel.pvtcart(SATELLITE_STATES[0], None)
    second = posvel.pvtcart(SATELLITE_STATES[1], None)
    second.time = astropy.time.Time(
        second.time.jd1, second.time.jd2 + 1e-12, format="jd", scale="tt"
    )
    combined = first.copy().concatenate(second)
    assert combined.time.scale == first.time.scale
    assert abs((combined.time[1] - second.time).to_value(u.ns)) < 1e-3


def test_concatenate_merges_aux_without_times():
    first = posvel.pvtcart(SATELLITE_STATES[0], None)
    second = posvel.pvtcart(SATELLITE_STATES[1], None)
    first.time = second.time = None
    first.aux, second.aux = {"name": "a"}, {"name": "b"}
    combined = first.concatenate(second)
    assert combined.aux == {"name": ["a", "b"]}
    assert len(combined.cartesian) == 2


# -----------------------------------------------------------------------
# Spherical <-> Cartesian conversions (issue #35)
# -----------------------------------------------------------------------


TIMES2 = astropy.time.Time([60676.0, 60676.01], format="mjd")
EME2000 = FrameDescriptor("Earth", "EME2000", FrameKind.INERTIAL)
ITRF = FrameDescriptor("Earth", "ITRF", FrameKind.BODY_FIXED)
LVLH = FrameDescriptor("Earth", "LVLH", FrameKind.LOCAL_ORBITAL)
STATES2 = np.array(
    [[7000.0, 100.0, 200.0, 0.1, 7.5, 1.0], [-3000.0, -5000.0, 4000.0, -6.0, 2.0, 3.5]]
)


def _pvt(frame=None, series=True, aux=None):
    rows = STATES2 if series else STATES2[0]
    time = TIMES2 if series else TIMES2[0]
    pvt = posvel.pvtcart(rows, time, frame=frame)
    pvt.aux = aux or {}
    return pvt


def _close_cartesian(a, b, atol_km=1e-9, atol_kms=1e-12):
    assert_allclose(
        a.position_vector.to_value(u.km),
        b.position_vector.to_value(u.km),
        rtol=0,
        atol=atol_km,
    )
    if b.has_velocity:
        assert_allclose(
            a.velocity_vector.to_value(u.km / u.s),
            b.velocity_vector.to_value(u.km / u.s),
            rtol=0,
            atol=atol_kms,
        )


@pytest.mark.parametrize(
    "frame, angles",
    [
        (None, ("rtasc", "decl")),
        (EME2000, ("rtasc", "decl")),
        (ITRF, ("lon", "lat")),
        (LVLH, ("lon", "lat")),
    ],
)
def test_spherical_angle_names_follow_frame(frame, angles):
    assert spherical_angle_names(frame) == angles
    pvt = _pvt(frame)
    assert pvt.spherical.dtype.names == (
        *angles,
        "distance",
        *(a + "_r" for a in angles),
        "distance_r",
    )
    assert pvt.position.spherical.dtype.names == (*angles, "distance")


@pytest.mark.parametrize("frame", [None, EME2000, ITRF, LVLH])
@pytest.mark.parametrize("series", [True, False])
def test_pvt_cartesian_spherical_cartesian(frame, series):
    pvt = _pvt(frame, series, aux={"label": ["a", "b"] if series else "a"})
    back = PositionVelocityT(
        time=pvt.time, spherical=pvt.spherical, frame=pvt.frame, aux=pvt.aux
    )
    _close_cartesian(back, pvt)
    assert type(back) is PositionVelocityT
    assert back.isscalar is pvt.isscalar
    assert back.frame == pvt.frame and back.aux == pvt.aux
    assert back.cartesian.dtype.names == pvt.cartesian.dtype.names
    assert back.cartesian.unit == pvt.cartesian.unit


@pytest.mark.parametrize("frame", [None, ITRF])
@pytest.mark.parametrize("series", [True, False])
def test_position_cartesian_spherical_cartesian(frame, series):
    pos = _pvt(frame, series).position
    back = PositionT(time=pos.time, spherical=pos.spherical, frame=pos.frame)
    _close_cartesian(back, pos)
    assert type(back) is PositionT
    assert back.cartesian.shape == ((2, 3) if series else (3,))
    assert back.cartesian.unit == u.km
    assert back.isscalar is pos.isscalar


def test_spherical_cartesian_spherical_in_si_units():
    angles = spherical_angle_names(None)
    sph = posvel.pvhelper._sphericalpv(
        [[0.3, 4.0] * u.rad, [-0.2, 1.1] * u.rad, [7.0e6, 4.2e7] * u.m],
        [
            [1e-3, -2e-5] * u.rad / u.s,
            [5e-4, 0.0] * u.rad / u.s,
            [12.0, -3.0] * u.m / u.s,
        ],
        labels=[*angles, "distance"],
        unitlookup=posvel.units.siunits,
    )
    pvt = PositionVelocityT(time=TIMES2, spherical=sph)
    again = PositionVelocityT(time=TIMES2, cartesian=pvt.cartesian).spherical
    for name in sph.dtype.names:
        assert_allclose(
            again[name].si.value, sph[name].si.value, rtol=1e-12, atol=1e-15
        )
    assert again["rtasc"].unit == u.deg and again["distance"].unit == u.km


def test_spherical_indexing_copy_and_slicing():
    pvt = PositionVelocityT(
        time=TIMES2, spherical=_pvt().spherical, aux={"k": ["x", "y"]}
    )
    assert pvt[1].isscalar and pvt[1].aux == {"k": "y"}
    _close_cartesian(pvt[1], _pvt()[1])
    _close_cartesian(pvt[0:1], _pvt()[0:1])
    copied = pvt.copy()
    _close_cartesian(copied, pvt)
    pos = PositionT(time=TIMES2, spherical=_pvt().position.spherical)
    _close_cartesian(pos.copy(), _pvt().position)


@pytest.mark.parametrize(
    "xyz, expected",
    [
        ([0.0, 0.0, 0.0], (0.0, 0.0, 0.0)),  # zero distance
        ([0.0, 0.0, 7000.0], (0.0, 90.0, 7000.0)),  # north pole
        ([0.0, 0.0, -7000.0], (0.0, -90.0, 7000.0)),  # south pole
        ([-7000.0, -1e-9, 0.0], (180.0, 0.0, 7000.0)),  # just past the anti-meridian
        ([0.0, -7000.0, 0.0], (270.0, 0.0, 7000.0)),  # negative y axis
    ],
)
def test_spherical_position_edge_cases(xyz, expected):
    pos = PositionT(time=TIMES2[0], cartesian=np.array(xyz) * u.km)
    sph = pos.spherical
    # Right ascension is returned in [0, 360) degrees.
    assert_allclose(
        [
            sph["rtasc"].to_value(u.deg),
            sph["decl"].to_value(u.deg),
            sph["distance"].to_value(u.km),
        ],
        expected,
        atol=1e-9,
    )
    _close_cartesian(PositionT(time=pos.time, spherical=sph), pos)


def test_signed_longitude_input_is_accepted():
    angles = spherical_angle_names(None)
    sph = posvel.pvhelper._sphericalpv(
        [-170 * u.deg, 10 * u.deg, 7000 * u.km], None, labels=[*angles, "distance"]
    )
    pos = PositionT(time=TIMES2[0], spherical=sph)
    again = PositionT(time=pos.time, cartesian=pos.cartesian).spherical
    assert again["rtasc"].to_value(u.deg) == pytest.approx(190.0)


def test_spherical_names_must_suit_frame():
    inertial = _pvt().spherical
    with pytest.raises(ValueError, match="apply only to inertial and untagged"):
        PositionVelocityT(time=TIMES2, spherical=inertial, frame=ITRF)
    body = _pvt(ITRF).spherical
    with pytest.raises(ValueError, match="must have the fields"):
        PositionVelocityT(time=TIMES2, spherical=body)
    pvt = _pvt(ITRF)
    with pytest.raises(ValueError, match="must have the fields"):
        pvt.spherical = inertial
    with pytest.raises(ValueError, match="must have the fields"):
        PositionT(time=TIMES2, spherical=inertial)  # has velocity fields


def test_retagging_frame_renames_spherical():
    pvt = _pvt()
    assert pvt.spherical.dtype.names[:2] == ("rtasc", "decl")
    pvt.frame = ITRF
    assert pvt.spherical.dtype.names[:2] == ("lon", "lat")
    only_spherical = PositionVelocityT(time=TIMES2, spherical=_pvt().spherical)
    only_spherical.frame = LVLH
    assert only_spherical.spherical.dtype.names[:2] == ("lon", "lat")
    _close_cartesian(only_spherical, _pvt())


@pytest.mark.parametrize("data", [STATES2[:, :3] * u.km, STATES2[0, :3] * u.km])
def test_untimed_series_and_scalar(data):
    pos = PositionT(time=None, cartesian=data)
    assert pos.isscalar is (data.ndim == 1)
    _close_cartesian(PositionT(time=None, spherical=pos.spherical), pos)


class TestArrayInputAndRoundTrip:
    """Issue #56: to_array and pvtcart agree on units and time; input parsing."""

    STATE = [7000.0, 0.0, 0.0, 0.0, 7.5, 0.0]  # km, km/s

    def test_default_round_trip_keeps_units(self):
        pvt = posvel.pvtcart(self.STATE, astropy.time.Time("2025-01-01T00:00:00"))
        back = posvel.pvtcart(pvt.to_array(), None)
        assert_allclose(back.position_vector.to_value(u.km), [[7000.0, 0.0, 0.0]])
        assert_allclose(back.velocity_vector.to_value(u.km / u.s), [[0.0, 7.5, 0.0]])

    def test_si_round_trip(self):
        pvt = posvel.pvtcart(self.STATE, astropy.time.Time("2025-01-01T00:00:00"))
        arr = pvt.to_array(specunits=tell_units.siunits)
        assert_allclose(arr[0, :6], np.array(self.STATE) * 1000)
        back = posvel.pvtcart(arr, None, tell_units.siunits)
        assert_allclose(back.position_vector.to_value(u.km), [[7000.0, 0.0, 0.0]])

    def test_position_only_round_trip(self):
        pt = posvel.pvtcart(self.STATE[:3], astropy.time.Time("2025-01-01T00:00:00"))
        back = posvel.pvtcart(pt.to_array(), None)
        assert not back.has_velocity
        assert_allclose(back.position_vector.to_value(u.km), [[7000.0, 0.0, 0.0]])

    @pytest.mark.parametrize("scale", ["utc", "tt", "tdb", "tai", "tcg"])
    def test_round_trip_keeps_the_instant(self, scale):
        """Times in any scale come back as the same instant (float64 MJD precision)."""
        utc = astropy.time.Time(60310.123456789, format="mjd", scale="utc")
        time = getattr(utc, scale)
        back = posvel.pvtcart(posvel.pvtcart(self.STATE, time).to_array(), None)
        assert abs((back.time[0] - time).to_value(u.us)) < 2.0

    def test_round_trip_in_a_chosen_scale(self):
        time = astropy.time.Time(60310.123456789, format="mjd", scale="tt")
        arr = posvel.pvtcart(self.STATE, time).to_array(time_scale="tt")
        assert arr[0, 6] == time.mjd
        back = posvel.pvtcart(arr, None, time_scale="tt")
        assert back.time.scale == "tt"
        assert abs((back.time[0] - time).to_value(u.us)) < 2.0

    def test_round_trip_through_a_leap_second(self):
        time = astropy.time.Time("2016-12-31T23:59:60.5", scale="utc")
        back = posvel.pvtcart(posvel.pvtcart(self.STATE, time).to_array(), None)
        assert abs((back.time[0] - time).to_value(u.us)) < 2.0

    def test_quantity_position_keeps_units(self):
        pt = posvel.pvtcart(np.array([7000e3, 0, 0]) * u.m, None)
        assert_allclose(pt.position_vector.to_value(u.km), [7000.0, 0.0, 0.0])
        pts = posvel.pvtcart(np.array([[7000e3, 0, 0], [0, 7000e3, 0]]) * u.m, None)
        assert_allclose(
            pts.position_vector.to_value(u.km), [[7000, 0, 0], [0, 7000, 0]]
        )

    def test_quantity_mixing_position_and_velocity_raises(self):
        with pytest.raises(ValueError, match="tuple"):
            posvel.pvtcart(np.array([7000e3, 0, 0, 0, 7500, 0]) * u.m, None)

    def test_list_of_quantity_scalars(self):
        pt = posvel.pvtcart([7000e3 * u.m, 0 * u.m, 0 * u.km], None)
        assert_allclose(pt.position_vector.to_value(u.km), [7000.0, 0.0, 0.0])
        pvt = posvel.pvtcart(
            [
                7000 * u.km,
                0 * u.km,
                0 * u.km,
                0 * u.m / u.s,
                7500 * u.m / u.s,
                0 * u.m / u.s,
            ],
            None,
        )
        assert_allclose(pvt.velocity_vector.to_value(u.km / u.s), [0.0, 7.5, 0.0])

    def test_position_and_time_columns(self):
        rows = np.array([[7000, 0, 0, 60676.0], [7001, 0, 0, 60676.5]])
        pt = posvel.pvtcart(rows, None)
        assert not pt.has_velocity
        assert pt.position_vector.shape == (2, 3)
        assert_allclose(pt.time.mjd, [60676.0, 60676.5])

    def test_list_of_rows_with_time_keeps_the_time(self):
        pvt = posvel.pvtcart(
            [[7000, 0, 0, 0, 7.5, 0, 60676.0], [7001, 0, 0, 0, 7.5, 0, 60676.5]], None
        )
        assert_allclose(pvt.time.mjd, [60676.0, 60676.5])
        assert_allclose(pvt.position_vector.to_value(u.km)[:, 0], [7000.0, 7001.0])

    @pytest.mark.parametrize(
        "bad",
        [np.ones(5), np.array(3.0), np.ones((2, 8)), np.ones((2, 2, 3)), [1.0, 2.0]],
    )
    def test_unsupported_shapes_raise(self, bad):
        with pytest.raises(ValueError, match="columns"):
            posvel.pvtcart(bad, None)

    def test_list_of_position_velocity_tuples(self):
        """The form Orekit conversions use: one (position, velocity) tuple per state."""
        states = [
            (np.array([7000e3, 0, 0]) * u.m, np.array([0, 7500, 0]) * u.m / u.s),
            (np.array([0, 7000e3, 0]) * u.m, np.array([-7500, 0, 0]) * u.m / u.s),
        ]
        times = astropy.time.Time(["2025-01-01T00:00:00", "2025-01-01T00:01:00"])
        pvt = posvel.pvtcart(states, times)
        assert isinstance(pvt, posvel.PositionVelocityT)
        assert_allclose(
            pvt.position_vector.to_value(u.km), [[7000, 0, 0], [0, 7000, 0]]
        )
        assert_allclose(
            pvt.velocity_vector.to_value(u.km / u.s), [[0, 7.5, 0], [-7.5, 0, 0]]
        )

    @pytest.mark.parametrize(
        ("data", "field", "unit"),
        [
            (np.array([7000, 0, 0]) * u.s, "position", "s"),
            (np.array([7000, 0, 0]) * u.one, "position", "dimensionless"),
            ((np.array([7000, 0, 0]) * u.s,), "position", "s"),
            ((np.array([7000, 0, 0]) * u.km, np.ones(3) * u.km), "velocity", "km"),
            ((np.ones(3), np.ones(3) * u.one), "velocity", "dimensionless"),
            ((np.ones(3) * u.s, np.ones(3)), "position", "s"),
            ((np.ones(3) * u.km / u.s, np.ones(3) * u.km), "position", "km / s"),
            (np.ones((2, 3)) * u.s, "position", "s"),
            ([1 * u.s, 2 * u.s, 3 * u.s], "position", "s"),
            ([1 * u.km] * 6, "velocity", "km"),
            ([np.ones(3) * u.km, np.ones(3) * u.s], "position", "s"),
            ([(np.ones(3) * u.km,), (np.ones(3) * u.s,)], "position", "s"),
            (
                [
                    (np.ones(3) * u.km, np.ones(3) * u.km / u.s),
                    (np.ones(3) * u.km, np.ones(3) * u.km),
                ],
                "velocity",
                "km",
            ),
        ],
    )
    def test_wrong_quantity_units_raise(self, data, field, unit):
        with pytest.raises(ValueError) as exc:
            posvel.pvtcart(data, None)
        message = str(exc.value)
        assert field in message
        assert unit in message
        example = (
            "[7000, 0, 0] * u.km" if field == "position" else "[0, 7.5, 0] * u.km / u.s"
        )
        assert example in message

    @pytest.mark.parametrize("unit", [u.m, u.au, u.imperial.mile])
    def test_position_units_of_length(self, unit):
        pt = posvel.pvtcart(np.array([1, 0, 0]) * unit, None)
        assert_allclose(pt.position_vector.to_value(unit), [1, 0, 0])

    @pytest.mark.parametrize(
        "data",
        [
            (np.array([7000, 0, 0]) * u.km, np.array([0, 7500, 0])),
            (np.array([7000000, 0, 0]), np.array([0, 7500, 0]) * u.m / u.s),
            (np.array([7000000, 0, 0]), np.array([0, 7500, 0])),
            np.array([7000000, 0, 0, 0, 7500, 0]),
        ],
    )
    def test_plain_and_mixed_inputs_use_specunits(self, data):
        pvt = posvel.pvtcart(data, None, specunits=tell_units.siunits)
        assert_allclose(pvt.position_vector.to_value(u.km), [7000, 0, 0])
        assert_allclose(pvt.velocity_vector.to_value(u.km / u.s), [0, 7.5, 0])

    def test_message_examples_work(self):
        assert_allclose(
            posvel.pvtcart([7000, 0, 0] * u.km, None).position_vector.to_value(u.km),
            [7000, 0, 0],
        )
        pvt = posvel.pvtcart(([7000, 0, 0] * u.km, [0, 7.5, 0] * u.km / u.s), None)
        assert_allclose(pvt.velocity_vector.to_value(u.km / u.s), [0, 7.5, 0])

    @pytest.mark.parametrize(
        "data",
        [
            ([7000, 0, 0], [0, 7.5, 0]),
            ((7000, 0, 0), (0, 7.5, 0)),
            ([7000, 0, 0], [0, 7500, 0] * u.m / u.s),
            (
                [7000 * u.km, 0 * u.m, 0 * u.km],
                [0 * u.m / u.s, 7500 * u.m / u.s, 0 * u.m / u.s],
            ),
            (np.array([7000, 0, 0]), np.array([0, 7.5, 0])),
            (np.array([7000, 0, 0]) * u.km, np.array([0, 7500, 0]) * u.m / u.s),
        ],
    )
    def test_tuple_parts_match_flat_state(self, data):
        time = astropy.time.Time("2027-01-01")
        actual = posvel.pvtcart(data, time)
        expected = posvel.pvtcart(self.STATE, time)
        assert actual.isscalar
        assert actual.time == expected.time
        assert_allclose(
            actual.position_vector.to_value(u.km),
            expected.position_vector.to_value(u.km),
        )
        assert_allclose(
            actual.velocity_vector.to_value(u.km / u.s),
            expected.velocity_vector.to_value(u.km / u.s),
        )

    @pytest.mark.parametrize(
        "data", [([7000, 0, 0],), ((7000, 0, 0),), (np.array([7000, 0, 0]),)]
    )
    def test_tuple_position_only(self, data):
        actual = posvel.pvtcart(data, None)
        assert not actual.has_velocity
        assert actual.isscalar
        assert_allclose(actual.position_vector.to_value(u.km), [7000, 0, 0])

    @pytest.mark.parametrize("quantities", [False, True])
    def test_tuple_nested_rows_and_list_of_tuples(self, quantities):
        positions = [[7000, 0, 0], [0, 7000, 0]]
        velocities = [[0, 7.5, 0], [-7.5, 0, 0]]
        times = astropy.time.Time(["2027-01-01", "2027-01-02"])
        if quantities:
            positions = [[x * u.km for x in row] for row in positions]
            velocities = [[x * u.km / u.s for x in row] for row in velocities]
        expected = posvel.pvtcart(
            (
                np.array([[7000, 0, 0], [0, 7000, 0]]),
                np.array([[0, 7.5, 0], [-7.5, 0, 0]]),
            ),
            times,
        )
        for data in (
            (positions, velocities),
            list(zip(positions, velocities, strict=True)),
        ):
            actual = posvel.pvtcart(data, times)
            assert not actual.isscalar
            assert np.all(actual.time == times)
            assert_allclose(
                actual.position_vector.to_value(u.km),
                expected.position_vector.to_value(u.km),
            )
            assert_allclose(
                actual.velocity_vector.to_value(u.km / u.s),
                expected.velocity_vector.to_value(u.km / u.s),
            )

    def test_tuple_plain_parts_use_specunits(self):
        actual = posvel.pvtcart(
            ([7000000, 0, 0], [0, 7500, 0]), None, tell_units.siunits
        )
        assert_allclose(actual.position_vector.to_value(u.km), [7000, 0, 0])
        assert_allclose(actual.velocity_vector.to_value(u.km / u.s), [0, 7.5, 0])

    @pytest.mark.parametrize(
        ("data", "field"),
        [
            (([1 * u.s, 2 * u.s, 3 * u.s], [0, 7.5, 0]), "position"),
            (([7000, 0, 0], [1 * u.km, 2 * u.km, 3 * u.km]), "velocity"),
        ],
    )
    def test_tuple_quantity_scalars_keep_unit_errors(self, data, field):
        with pytest.raises(ValueError, match=f"Invalid {field} unit"):
            posvel.pvtcart(data, None)

    @pytest.mark.parametrize(
        "data",
        [
            (),
            ([1, 2, 3], [4, 5, 6], [7, 8, 9]),
            (np.ones(2), np.ones(2)),
            ([1, 2, 3], [1, 2]),
            ([[1, 2, 3], [4, 5, 6]], [[1, 2, 3]]),
            ([1, 2, 3], [[1, 2, 3]]),
            (np.ones((1, 1, 3)),),
            ([[1, 2, 3], [4, 5]],),
        ],
    )
    def test_invalid_tuple_shape_suggests_working_example(self, data):
        with pytest.raises(ValueError, match=r"\(\[7000, 0, 0\], \[0, 7.5, 0\]\)"):
            posvel.pvtcart(data, None)

    def test_flat_tuple_suggests_list(self):
        with pytest.raises(ValueError, match=r"\[7000, 0, 0, 0, 7.5, 0\]"):
            posvel.pvtcart((7000, 0, 0, 0, 7.5, 0), None)

    def test_tuple_error_examples_work(self):
        for data in (([7000, 0, 0], [0, 7.5, 0]), [7000, 0, 0, 0, 7.5, 0]):
            actual = posvel.pvtcart(data, None)
            assert_allclose(actual.position_vector.to_value(u.km), [7000, 0, 0])
            assert_allclose(actual.velocity_vector.to_value(u.km / u.s), [0, 7.5, 0])


# --- Frame descriptors in ephemeris tables (#102) ---

_ITRF = FrameDescriptor("Earth", "ITRF", FrameKind.BODY_FIXED)


def _tagged_series(frame=_ITRF):
    times = astropy.time.Time("2026-01-01T00:00:00") + np.arange(4) * u.min
    position = np.array([[7000.0, 0, 0], [0, 7000, 0], [-7000, 0, 0], [0, -7000, 0]])
    velocity = np.array([[0.0, 7.5, 0], [-7.5, 0, 0], [0, -7.5, 0], [7.5, 0, 0]])
    return posvel.pvtcart((position * u.km, velocity * u.km / u.s), times, frame=frame)


def test_ephemeris_records_frame_in_meta():
    table = _tagged_series().ephemeris()
    assert table.meta["frame"] == _ITRF


@pytest.mark.parametrize("coordinate_type", ["cartesian", "spherical"])
def test_ephemeris_meta_frame_for_coordinate_types(coordinate_type):
    table = _tagged_series().ephemeris(coordinate_type=coordinate_type)
    assert table.meta["frame"] == _ITRF


def test_table_and_row_pvt_restore_frame():
    table = _tagged_series().ephemeris()
    assert table.pvt().frame == _ITRF
    assert table[1].pvt().frame == _ITRF
    assert table[-1].pvt().frame == _ITRF
    assert table[1:3].pvt().frame == _ITRF
    assert table.loc[table["time"][2]].pvt().frame == _ITRF


def test_position_only_table_restores_frame():
    series = _tagged_series()
    positions = posvel.pvtcart(series.position_vector, series.time, frame=_ITRF)
    table = positions.ephemeris(components=False)
    assert table.meta["frame"] == _ITRF
    assert table[0].pvt().frame == _ITRF
    assert isinstance(table[0].pvt(), PositionT)


def test_untagged_series_table_has_no_frame():
    table = _tagged_series(frame=None).ephemeris()
    assert table.meta["frame"] is None
    assert table[0].pvt().frame is None


def test_table_without_meta_gives_no_frame():
    series = _tagged_series()
    table = TimeSeries(time=series.time)
    table["position"] = series.position_vector
    table["velocity"] = series.velocity_vector
    assert table.pvt().frame is None
    assert table[0].pvt().frame is None


def test_table_frame_survives_copy_and_fromtime():
    table = _tagged_series().ephemeris()
    assert table.copy()[2].pvt().frame == _ITRF
    later = atime.fromtime(table, reftime=table["time"][1])
    assert later[0].pvt().frame == _ITRF
