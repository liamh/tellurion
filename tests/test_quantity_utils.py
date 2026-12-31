"""
Tests for quantity_utils module.

These tests cover:
- Creating regular and structured quantities
- Unit conversion with physical type lookup
- Stacking operations (hstack and vstack)
- Conversion utilities (to_dict, to_array)
- Edge cases and error conditions
"""

import doctest

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import Angle, Distance, Latitude, Longitude
from numpy.testing import assert_array_equal

import tellurion as tell
from tellurion.astro import quantity_utils

# Import the functions to test
from tellurion.astro.quantity_utils import (
    change_units,
    hstack,
    make_quantity,
    quantity_to_array,
    quantity_to_dict,
    vstack,
)


class TestMakeQuantity:
    """Tests for make_quantity function."""

    def test_simple_scalar(self):
        """Test creating a simple scalar quantity."""
        q = make_quantity(5.0, "meter")
        assert isinstance(q, u.Quantity)
        assert q.value == 5.0
        assert q.unit == u.meter
        assert q.isscalar

    def test_simple_array(self):
        """Test creating a simple array quantity."""
        q = make_quantity([1, 2, 3], "m")
        assert isinstance(q, u.Quantity)
        assert_array_equal(q.value, [1, 2, 3])
        assert q.unit == u.m
        assert not q.isscalar

    def test_from_existing_quantity(self):
        """Test creating quantity from existing Quantity."""
        q_input = 10 * u.km
        q = make_quantity(q_input, "m")
        # Should preserve the input quantity
        assert q.unit == u.km  # Unit from input takes precedence

    @pytest.mark.parametrize(
        "value",
        [
            5 * u.km,
            Angle(5, u.deg),
            Longitude(5, u.deg),
            Latitude(5, u.deg),
            Distance(5, u.km),
        ],
    )
    def test_existing_quantity_incompatible_unit(self, value):
        with pytest.raises(u.UnitConversionError) as exc:
            make_quantity(value, "s")
        assert f"Unit {value.unit}" in str(exc.value)
        assert "requested unit s" in str(exc.value)

    @pytest.mark.parametrize("unit", ["m", u.m, "length"])
    def test_existing_quantity_compatible_unit_is_not_converted(self, unit):
        result = make_quantity(5 * u.km, unit, unit_lookup={"length": "m"})
        assert result.value == 5
        assert result.unit == u.km

    def test_existing_quantity_lookup_incompatible_unit(self):
        with pytest.raises(u.UnitConversionError, match=r"s.*km"):
            make_quantity(5 * u.s, "length", unit_lookup=tell.prefunits)

    @pytest.mark.parametrize("unit", [None, "not_a_unit"])
    def test_existing_quantity_without_recognized_unit(self, unit):
        result = make_quantity(5 * u.km, unit)
        assert result.value == 5
        assert result.unit == u.km

    @pytest.mark.parametrize("unit", ["s", {"distance": "s"}])
    def test_dict_existing_quantity_incompatible_unit(self, unit):
        with pytest.raises(u.UnitConversionError) as exc:
            make_quantity({"distance": 5 * u.km}, unit)
        assert "field 'distance'" in str(exc.value)
        assert "Unit km" in str(exc.value)
        assert "requested unit s" in str(exc.value)

    def test_dict_existing_quantity_compatible_unit_is_not_converted(self):
        result = make_quantity({"distance": 5 * u.km}, {"distance": "m"})
        assert result["distance"].value == 5
        assert result["distance"].unit == u.km

    def test_dict_lookup_incompatible_unit(self):
        with pytest.raises(u.UnitConversionError) as exc:
            make_quantity(
                {"distance": 5 * u.s},
                {"distance": "length"},
                unit_lookup=tell.prefunits,
            )
        assert "field 'distance'" in str(exc.value)
        assert "Unit s" in str(exc.value)
        assert "unit km" in str(exc.value)

    @pytest.mark.parametrize("unit", [None, "not_a_unit"])
    def test_dict_existing_quantity_without_recognized_unit(self, unit):
        result = make_quantity({"distance": 5 * u.km}, unit)
        assert result["distance"].value == 5
        assert result["distance"].unit == u.km

    def test_equivalencies_are_not_used(self):
        with u.set_enabled_equivalencies(u.dimensionless_angles()):
            with pytest.raises(u.UnitConversionError):
                make_quantity(5 * u.rad, u.one)
            with pytest.raises(u.UnitConversionError, match="angle"):
                make_quantity({"angle": 5 * u.rad}, u.one)

    def test_existing_structured_quantity(self):
        value = make_quantity({"distance": 5 * u.km}, None)
        assert make_quantity(value, None).unit == value.unit
        with pytest.raises(u.UnitConversionError):
            make_quantity(value, u.s)

    def test_from_angle(self):
        """Test creating quantity from Angle."""
        angle = Angle(90, unit="deg")
        q = make_quantity(angle, "deg")
        assert isinstance(q, u.Quantity)
        assert q.unit == u.deg

    def test_from_distance(self):
        """Test creating quantity from Distance."""
        dist = Distance(10, unit="pc")
        q = make_quantity(dist, "pc")
        assert isinstance(q, u.Quantity)
        assert q.unit == u.pc

    def test_with_unit_lookup(self):
        """Test using unit_lookup for physical type resolution."""
        unit_lookup = {"length": "meter", "time": "second"}
        q = make_quantity(5.0, "length", unit_lookup=unit_lookup)
        assert q.unit == u.meter
        assert q.value == 5.0

    def test_dimensionless(self):
        """Test creating dimensionless quantity."""
        q = make_quantity(5.0, None)
        assert q.unit == u.dimensionless_unscaled

    def test_dict_value_single_unit(self):
        """Test creating structured quantity from dict with single unit."""
        values = {"x": 1.0, "y": 2.0}
        q = make_quantity(values, "m")
        assert isinstance(q.unit, u.StructuredUnit)
        assert q["x"].value == 1.0
        assert q["y"].value == 2.0
        assert q["x"].unit == u.m
        assert q["y"].unit == u.m

    def test_dict_value_dict_unit(self):
        """Test creating structured quantity from dicts."""
        values = {"position": 10.0, "velocity": 5.0}
        units = {"position": "m", "velocity": "m/s"}
        q = make_quantity(values, units)
        assert isinstance(q.unit, u.StructuredUnit)
        assert q["position"].value == 10.0
        assert q["velocity"].value == 5.0
        assert q["position"].unit == u.m
        assert q["velocity"].unit == u.m / u.s

    def test_unit_lookup_with_dict(self):
        """Test unit_lookup with dict values."""
        values = {"pos": 100.0, "vel": 10.0}
        units = {"pos": "length", "vel": "velocity"}
        unit_lookup = {"length": "cm", "velocity": "km/s"}
        q = make_quantity(values, units, unit_lookup=unit_lookup)
        assert q["pos"].unit == u.cm
        assert q["vel"].unit == u.km / u.s

    def test_is_scalar_flag(self):
        """Test is_scalar flag for structured quantities."""
        values = {"vec": [1, 2, 3]}
        q = make_quantity(values, "m", is_scalar=True)
        assert q.isscalar
        assert_array_equal(q["vec"].value, [1, 2, 3])

    @pytest.mark.parametrize("value", [[1, 2, 3], 5.0])
    def test_is_scalar_requires_dict(self, value):
        with pytest.raises(
            ValueError, match="is_scalar.*only valid when value is a dict"
        ):
            make_quantity(value, "m", is_scalar=True)

    @pytest.mark.parametrize("unit", ["m", {}])
    def test_empty_dict(self, unit):
        with pytest.raises(ValueError, match="non-empty.*dict"):
            make_quantity({}, unit)

    def test_wrap_existing_quantity(self):
        """Test wrapping an existing Quantity into structured format."""
        existing_q = 5.0 * u.m
        q = make_quantity({"distance": existing_q.value}, existing_q.unit)
        assert isinstance(q.unit, u.StructuredUnit)
        assert q["distance"].value == 5.0
        assert q["distance"].unit == u.m

    def test_dict_mismatched_keys(self):
        """Test error when value keys are missing from unit dict."""
        values = {"x": 1.0, "y": 2.0}
        units = {"x": "m", "z": "s"}  # Missing 'y'
        with pytest.raises(ValueError, match="Missing units for keys"):
            make_quantity(values, units)

    def test_dict_exact_match(self):
        """Test when value and unit dicts have exact same keys."""
        values = {"x": 1.0, "y": 2.0}
        units = {"x": "m", "y": "s"}
        q = make_quantity(values, units)
        assert set(q.dtype.names) == {"x", "y"}
        assert q["x"].unit == u.m
        assert q["y"].unit == u.s

    def test_dict_unit_superset(self):
        """Test when unit dict has more keys than value dict."""
        values = {"x": 1.0, "y": 2.0}
        units = {"x": "m", "y": "s", "z": "kg", "vx": "m/s"}  # Extra keys
        q = make_quantity(values, units)
        # Should only create fields for x and y
        assert set(q.dtype.names) == {"x", "y"}
        assert q["x"].value == 1.0
        assert q["y"].value == 2.0
        assert q["x"].unit == u.m
        assert q["y"].unit == u.s

    def test_dict_value_superset_fails(self):
        """Test that having more value keys than unit keys fails."""
        values = {"x": 1.0, "y": 2.0, "z": 3.0}
        units = {"x": "m", "y": "s"}  # Missing 'z'
        with pytest.raises(ValueError, match="Missing units for keys.*z"):
            make_quantity(values, units)

    def test_dict_no_overlap_fails(self):
        """Test that non-overlapping keys fail."""
        values = {"x": 1.0, "y": 2.0}
        units = {"a": "m", "b": "s"}  # Completely different keys
        with pytest.raises(ValueError, match="Missing units for keys"):
            make_quantity(values, units)

    def test_dict_partial_overlap_fails(self):
        """Test that partial overlap with missing keys fails."""
        values = {"x": 1.0, "y": 2.0}
        units = {"y": "s", "z": "kg"}  # Missing 'x', has extra 'z'
        with pytest.raises(ValueError, match="Missing units for keys.*x"):
            make_quantity(values, units)


class TestChangeUnits:
    """Tests for change_units function."""

    def test_simple_conversion(self):
        """Test simple unit conversion."""
        q = 1000.0 * u.m
        unit_lookup = {"length": "km"}
        result = change_units(q, unit_lookup)
        assert result.value == 1.0
        assert result.unit == u.km

    def test_no_conversion_needed(self):
        """Test when already in correct units."""
        q = 5.0 * u.km
        unit_lookup = {"length": "km"}
        result = change_units(q, unit_lookup)
        assert result.value == 5.0
        assert result.unit == u.km

    def test_structured_quantity(self):
        """Test converting structured quantity."""
        q = make_quantity(
            {"height": 100, "duration": 2}, {"height": "cm", "duration": "hour"}
        )

        unit_lookup = {"length": "m", "time": "s"}
        result = change_units(q, unit_lookup)

        assert result["height"].value == 1.0
        assert result["height"].unit == u.m
        assert result["duration"].value == 7200.0
        assert result["duration"].unit == u.s

    def test_missing_physical_type(self):
        """Test error when physical type not in lookup."""
        q = 5.0 * u.m
        unit_lookup = {"time": "s"}  # Missing 'length'
        with pytest.raises(ValueError, match="Physical types.*not found"):
            change_units(q, unit_lookup)

    def test_array_quantity(self):
        """Test converting array quantity."""
        q = [1, 2, 3] * u.m
        unit_lookup = {"length": "cm"}
        result = change_units(q, unit_lookup)
        assert_array_equal(result.value, [100, 200, 300])
        assert result.unit == u.cm

    def test_nested_structured_quantity(self):
        q = u.Quantity(
            np.array(
                [((1.0, 2.0), 3.0), ((4.0, 5.0), 6.0)],
                dtype=[
                    ("state", [("position", "f8"), ("velocity", "f8")]),
                    ("time", "f8"),
                ],
            ),
            unit=u.StructuredUnit(
                (
                    u.StructuredUnit(
                        (u.km, u.km / u.s), names=("position", "velocity")
                    ),
                    u.s,
                ),
                names=("state", "time"),
            ),
        )
        result = change_units(q, tell.siunits)
        assert result.dtype.names == ("state", "time")
        assert result["state"].dtype.names == ("position", "velocity")
        assert tuple(result.unit.keys()) == ("state", "time")
        assert tuple(result.unit["state"].keys()) == ("position", "velocity")
        assert_array_equal(result["state"]["position"].to_value(u.m), [1000, 4000])
        assert_array_equal(
            result["state"]["velocity"].to_value(u.m / u.s), [2000, 5000]
        )
        assert_array_equal(result["time"].to_value(u.s), [3, 6])
        with pytest.raises(ValueError, match="speed"):
            change_units(q, {"length": u.m, "time": u.s})

    def test_physical_type_order(self):
        lookup = {"work": u.erg, "torque": u.J, "energy": u.kJ}
        assert change_units(1 * u.J, lookup).unit == u.kJ
        q = make_quantity({"energy": 1 * u.J}, None)
        assert change_units(q, lookup)["energy"].unit == u.kJ
        assert change_units(1 * u.J, {"work": u.erg}).unit == u.erg


class TestNormalizeAngle:
    @pytest.mark.parametrize("scalar", [True, False])
    def test_nested_and_excluded_fields(self, scalar):
        values = np.array(
            [((190.0, 270.0), 200.0, 5.0)],
            dtype=[
                ("nested", [("a", "f8"), ("b", "f8")]),
                ("c", "f8"),
                ("distance", "f8"),
            ],
        )
        q = u.Quantity(
            values[0] if scalar else values,
            u.StructuredUnit(
                (u.StructuredUnit((u.deg, u.deg), names=("a", "b")), u.deg, u.km),
                names=("nested", "c", "distance"),
            ),
        )
        result = tell.normalizeangle(q, exclude=("b",))
        assert result.isscalar == scalar
        assert result.dtype.names == q.dtype.names
        assert result["nested"].dtype.names == q["nested"].dtype.names
        assert_array_equal(result["nested"]["a"].value, q["nested"]["a"].value - 360)
        assert_array_equal(result["nested"]["b"].value, q["nested"]["b"].value)
        assert_array_equal(result["c"].value, q["c"].value - 360)
        assert_array_equal(result["distance"].value, q["distance"].value)
        excluded = tell.normalizeangle(q, exclude=("nested",))
        assert_array_equal(excluded["nested"].value, q["nested"].value)
        assert_array_equal(excluded["c"].value, q["c"].value - 360)
        assert tell.normalizeangle(q, exclude=True) is q


class TestHstack:
    """Tests for hstack function."""

    def test_empty_input(self):
        with pytest.raises(ValueError, match="non-empty.*quantities"):
            hstack([])

    def test_scalar_quantities(self):
        """Test stacking scalar structured quantities."""
        q1 = make_quantity({"x": 5}, "m")
        q2 = make_quantity({"y": 10}, "m")
        result = hstack([q1, q2])

        assert result.isscalar
        assert result["x"].value == 5
        assert result["y"].value == 10
        assert "x" in result.dtype.names
        assert "y" in result.dtype.names

    def test_array_quantities(self):
        """Test stacking array structured quantities."""
        q1 = make_quantity({"x": [1, 2, 3]}, "m")
        q2 = make_quantity({"y": [4, 5, 6]}, "m")
        result = hstack([q1, q2])

        assert not result.isscalar
        assert len(result) == 3
        assert_array_equal(result["x"].value, [1, 2, 3])
        assert_array_equal(result["y"].value, [4, 5, 6])

    def test_different_units(self):
        """Test stacking quantities with different units."""
        q1 = make_quantity({"position": [1, 2]}, "m")
        q2 = make_quantity({"velocity": [3, 4]}, "m/s")
        result = hstack([q1, q2])

        assert result["position"].unit == u.m
        assert result["velocity"].unit == u.m / u.s

    def test_mismatched_lengths(self):
        """Test error when lengths don't match."""
        q1 = make_quantity({"x": [1, 2]}, "m")
        q2 = make_quantity({"y": [3, 4, 5]}, "m")
        with pytest.raises(ValueError, match="same length"):
            hstack([q1, q2])

    def test_mixed_scalar_array(self):
        """Test error when mixing scalar and array."""
        q1 = make_quantity({"x": 5}, "m")
        q2 = make_quantity({"y": [1, 2]}, "m")
        with pytest.raises(ValueError, match="same length"):
            hstack([q1, q2])

    def test_multiple_quantities(self):
        """Test stacking more than two quantities."""
        q1 = make_quantity({"x": [1, 2]}, "m")
        q2 = make_quantity({"y": [3, 4]}, "m")
        q3 = make_quantity({"z": [5, 6]}, "m")
        result = hstack([q1, q2, q3])

        assert len(result) == 2
        assert set(result.dtype.names) == {"x", "y", "z"}


class TestVstack:
    """Tests for vstack function."""

    def test_empty_input(self):
        with pytest.raises(ValueError, match="non-empty.*quantities"):
            vstack([])

    def test_array_quantities(self):
        """Test stacking array quantities."""
        q1 = make_quantity({"x": [1, 2]}, "m")
        q2 = make_quantity({"x": [3, 4]}, "m")
        result = vstack([q1, q2])

        assert len(result) == 4
        assert_array_equal(result["x"].value, [1, 2, 3, 4])
        assert result["x"].unit == u.m

    def test_scalar_quantities(self):
        """Test stacking scalar quantities."""
        q1 = make_quantity({"x": 5}, "m")
        q2 = make_quantity({"x": 10}, "m")
        result = vstack([q1, q2])

        assert len(result) == 2
        assert_array_equal(result["x"].value, [5, 10])

    def test_multi_field(self):
        """Test stacking multi-field structured quantities."""
        # Create first structured quantity
        q1 = make_quantity({"x": [1, 2], "y": [3, 4]}, "m")

        # Create second structured quantity
        q2 = make_quantity({"x": [5, 6], "y": [7, 8]}, "m")

        # Stack them
        result = vstack([q1, q2])

        assert len(result) == 4
        assert_array_equal(result["x"].value, [1, 2, 5, 6])
        assert_array_equal(result["y"].value, [3, 4, 7, 8])

    def test_mismatched_units(self):
        """Test error when units don't match."""
        q1 = make_quantity({"x": [1, 2]}, "m")
        q2 = make_quantity({"x": [3, 4]}, "km")
        with pytest.raises(ValueError, match="same unit structure"):
            vstack([q1, q2])

    def test_mismatched_structure(self):
        """Test error when structures don't match."""
        q1 = make_quantity({"x": [1, 2]}, "m")
        q2 = make_quantity({"x": [3, 4], "y": [5, 6]}, "m")

        with pytest.raises(ValueError, match="same field names"):
            vstack([q1, q2])

    def test_mismatched_field_names_with_the_same_units(self):
        """Different fields but equal units are caught by Tellurion, not
        left to fail inside Astropy (#163)."""
        q1 = make_quantity({"x": 1, "y": 2}, "m")
        q2 = make_quantity({"x": 3, "z": 4}, "m")
        with pytest.raises(ValueError, match=r"same field names.*\(x, y\), \(x, z\)"):
            vstack([q1, q2])

    def test_fields_in_another_order(self):
        """Fields are matched by name, so their order may differ, even when
        their units do; the result has the first quantity's order."""
        q1 = make_quantity({"d": [1.0], "t": [2.0]}, {"d": "km", "t": "s"})
        q2 = make_quantity({"t": [4.0], "d": [3.0]}, {"t": "s", "d": "km"})
        result = vstack([q1, q2])
        assert result.dtype.names == ("d", "t")
        assert_array_equal(result["d"].to_value(u.km), [1, 3])
        assert_array_equal(result["t"].to_value(u.s), [2, 4])

    def test_mismatched_unit_for_a_field_in_another_order(self):
        q1 = make_quantity({"d": [1.0], "t": [2.0]}, {"d": "km", "t": "s"})
        q2 = make_quantity({"t": [4.0], "d": [3.0]}, {"t": "s", "d": "m"})
        with pytest.raises(ValueError, match="same unit structure"):
            vstack([q1, q2])


class TestQuantityToDict:
    """Tests for quantity_to_dict function."""

    def test_structured_quantity(self):
        """Test converting structured quantity to dict."""
        q = make_quantity({"x": 5, "y": 10}, "m")

        result = quantity_to_dict(q)

        assert isinstance(result, dict)
        assert set(result.keys()) == {"x", "y"}
        assert result["x"].value == 5
        assert result["y"].value == 10

    def test_regular_quantity(self):
        """Test converting regular quantity to dict."""
        q = 5 * u.m
        result = quantity_to_dict(q)

        assert isinstance(result, dict)
        assert "" in result
        assert result[""] == 5.0

    def test_array_structured_quantity(self):
        """Test with array structured quantity."""
        q = make_quantity({"x": [1, 2, 3], "y": [4, 5, 6]}, "m")

        result = quantity_to_dict(q)

        assert set(result.keys()) == {"x", "y"}
        assert_array_equal(result["x"].value, [1, 2, 3])
        assert_array_equal(result["y"].value, [4, 5, 6])


class TestQuantityToArray:
    """Tests for quantity_to_array function."""

    def test_regular_scalar(self):
        """Test converting regular scalar quantity."""
        q = 5 * u.m
        result = quantity_to_array(q)
        assert result == 5.0

    def test_regular_array(self):
        """Test converting regular array quantity."""
        q = [1, 2, 3] * u.m
        result = quantity_to_array(q)
        assert_array_equal(result, [1, 2, 3])

    def test_structured_quantity(self):
        """Test converting structured quantity."""
        q = make_quantity({"x": [1, 2], "y": [3, 4]}, "m")

        result = quantity_to_array(q)

        expected = np.array([[1, 3], [2, 4]])
        assert_array_equal(result, expected)

    def test_does_not_convert_units(self):
        q = make_quantity(
            {"meters": 1, "kilometers": 1}, {"meters": "m", "kilometers": "km"}
        )
        assert_array_equal(quantity_to_array(q), [1, 1])

    def test_2d_structured(self):
        """Test with 2D data in structured quantity."""
        q = make_quantity({"coords": np.array([[1, 2], [3, 4], [5, 6]])}, "m")

        result = quantity_to_array(q)

        # Should flatten the structure
        assert result.shape == (3, 2)


class TestEdgeCases:
    """Tests for edge cases and special scenarios."""

    def test_empty_array(self):
        """Test with empty array."""
        q = make_quantity({"empty": []}, "m")
        assert len(q) == 0

    def test_zero_values(self):
        """Test with zero values."""
        q = make_quantity(0.0, "m")
        assert q.value == 0.0
        assert q.unit == u.m

    def test_negative_values(self):
        """Test with negative values."""
        q = make_quantity(-5.0, "m")
        assert q.value == -5.0

    def test_complex_units(self):
        """Test with complex compound units."""
        q = make_quantity(5.0, "m/(s**2)")
        assert q.unit == u.m / u.s**2

    def test_very_large_numbers(self):
        """Test with very large numbers."""
        q = make_quantity(1e100, "m")
        assert q.value == 1e100

    def test_very_small_numbers(self):
        """Test with very small numbers."""
        q = make_quantity(1e-100, "m")
        assert q.value == 1e-100


class TestIntegration:
    """Integration tests combining multiple operations."""

    def test_full_workflow(self):
        """Test a complete workflow."""
        # Create structured quantity from dict
        values = {"x": 100.0, "y": 200.0, "z": 300.0}
        units = {"x": "cm", "y": "cm", "z": "cm"}
        q = make_quantity(values, units)

        # Convert units
        unit_lookup = {"length": "m"}
        q_converted = change_units(q, unit_lookup)

        # Check conversion
        assert q_converted["x"].value == 1.0
        assert q_converted["y"].value == 2.0
        assert q_converted["z"].value == 3.0

        # Convert to dict
        q_dict = quantity_to_dict(q_converted)
        assert set(q_dict.keys()) == {"x", "y", "z"}

        # Convert to array
        q_array = quantity_to_array(q_converted)
        assert_array_equal(q_array, [1.0, 2.0, 3.0])

    def test_stacking_workflow(self):
        """Test combining hstack and vstack operations."""
        # Create first row
        row1 = make_quantity({"x": 1, "y": 2}, "m")

        # Create second row
        row2 = make_quantity({"x": 3, "y": 4}, "m")

        # Stack rows
        table = vstack([row1, row2])

        assert len(table) == 2
        assert_array_equal(table["x"].value, [1, 3])
        assert_array_equal(table["y"].value, [2, 4])

    def test_multidimensional_data(self):
        """Test with multidimensional data (e.g., position vectors)."""
        # Create position data: 10 positions, each 3D
        positions = np.random.rand(10, 3)
        velocities = np.random.rand(10, 3)

        q_pos = make_quantity({"position": positions}, "m")
        q_vel = make_quantity({"velocity": velocities}, "m/s")

        # Combine into phase space
        phase_space = hstack([q_pos, q_vel])

        assert len(phase_space) == 10
        assert phase_space["position"].shape == (10, 3)
        assert phase_space["velocity"].shape == (10, 3)


def test_docstring_examples():
    result = doctest.testmod(quantity_utils)
    assert result.attempted > 0
    assert result.failed == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
