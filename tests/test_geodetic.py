import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import EarthLocation
from astropy.timeseries import TimeSeries

import tellurion as tell


def test_lla_scalar_and_known_wgs84_points():
    equator = tell.lla(0 * u.deg, 90 * u.deg, 1 * u.km)
    assert equator.isscalar
    assert equator.dtype.names == ("latitude", "longitude", "altitude")
    xyz = tell.lla_to_cartesian(equator, ellipsoid="WGS84")
    np.testing.assert_allclose(xyz.to_value(u.m), [0, 6379137, 0], atol=1e-8)
    north = tell.lla(90 * u.deg, 0 * u.deg, 0 * u.m)
    np.testing.assert_allclose(tell.lla_to_cartesian(north, ellipsoid="WGS84").value,
                               [0, 0, 6356752.314245179], atol=1e-8)


def test_lla_series_roundtrip_and_broadcast():
    coordinates = tell.lla([0, 35, -70] * u.deg, [10, -70, 179] * u.deg, 400 * u.km)
    assert coordinates.shape == (3,)
    xyz = tell.lla_to_cartesian(coordinates, ellipsoid="WGS84")
    recovered = tell.cartesian_to_lla(xyz.to(u.km), ellipsoid="WGS84")
    for field in ("latitude", "longitude", "altitude"):
        np.testing.assert_allclose(recovered[field].value, coordinates[field].value,
                                   rtol=0, atol=1e-7)
    times = tell.abstime("2025-01-01") + [0, 1, 2] * u.s
    position = tell.PositionT(time=times, cartesian=xyz)
    ephemeris = TimeSeries(time=position.time)
    ephemeris["lla"] = tell.cartesian_to_lla(position.position_vector, ellipsoid="WGS84")
    assert ephemeris["lla"].shape == (3,)
    np.testing.assert_allclose(ephemeris["lla"]["altitude"].to_value(u.km), 400,
                               atol=1e-7)


def test_lla_multidimensional_broadcast():
    coordinates = tell.lla([[10], [20]] * u.deg, [30, 40, 50] * u.deg, 1 * u.km)
    assert coordinates.shape == (2, 3)
    xyz = tell.lla_to_cartesian(coordinates, ellipsoid="WGS84")
    assert xyz.shape == (2, 3, 3)
    result = tell.cartesian_to_lla(xyz, ellipsoid="WGS84")
    assert result.shape == coordinates.shape
    np.testing.assert_allclose(result["latitude"].value, coordinates["latitude"].value,
                               rtol=0, atol=1e-8)


def test_explicit_ellipsoid_changes_interpretation():
    coordinates = tell.lla(45 * u.deg, 30 * u.deg, 100 * u.m)
    xyz = tell.lla_to_cartesian(coordinates, ellipsoid="WGS84")
    expected = EarthLocation.from_geodetic(30*u.deg, 45*u.deg, 100*u.m,
                                           ellipsoid="WGS84")
    np.testing.assert_allclose(xyz.value, [v.to_value(u.m) for v in expected.to_geocentric()])
    other = tell.cartesian_to_lla(xyz, ellipsoid="WGS72")
    assert abs((other["altitude"] - coordinates["altitude"]).to_value(u.m)) > 1
    with pytest.raises(TypeError):
        tell.lla_to_cartesian(coordinates)
    with pytest.raises(ValueError):
        tell.cartesian_to_lla(xyz, ellipsoid="unknown")


def test_lla_invalid_coordinates():
    with pytest.raises(u.UnitConversionError):
        tell.lla(10, 20 * u.deg, 0 * u.m)
    with pytest.raises(ValueError, match="latitude"):
        tell.lla(91 * u.deg, 0 * u.deg, 0 * u.m)
    with pytest.raises(ValueError, match="finite"):
        tell.lla(0 * u.deg, np.nan * u.deg, 0 * u.m)
    with pytest.raises(ValueError):
        tell.lla([0, 1] * u.deg, [0, 1, 2] * u.deg, 0 * u.m)
    with pytest.raises(ValueError, match="structured"):
        tell.lla_to_cartesian([1, 2, 3] * u.m, ellipsoid="WGS84")
    with pytest.raises(u.UnitConversionError):
        tell.cartesian_to_lla([1, 2, 3] * u.s, ellipsoid="WGS84")
    with pytest.raises(ValueError, match="shape"):
        tell.cartesian_to_lla([1, 2] * u.m, ellipsoid="WGS84")
    with pytest.raises(ValueError, match="nonzero"):
        tell.cartesian_to_lla([0, 0, 0] * u.m, ellipsoid="WGS84")
