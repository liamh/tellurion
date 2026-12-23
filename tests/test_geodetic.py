import astropy.units as u
import erfa
import numpy as np
import pytest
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


def test_named_geodetic_conversions_preserve_legacy_behavior():
    coordinates = tell.lla([10, -20]*u.deg, [30, 40]*u.deg, 100*u.m)
    xyz = tell.geodetic_to_earth_fixed(coordinates)
    np.testing.assert_array_equal(xyz, tell.lla_to_cartesian(coordinates))
    result = tell.earth_fixed_to_geodetic(xyz)
    legacy = tell.cartesian_to_lla(xyz)
    for field in ("latitude", "longitude", "altitude"):
        np.testing.assert_array_equal(result[field], legacy[field])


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


@pytest.mark.parametrize("series", [False, True])
def test_cartesian_to_lla_accepts_structured_position_velocity(series):
    states = np.array([[7000, 1000, 500, 1, 7, 0],
                       [6500, -2000, 900, -2, 6, 1]])
    times = tell.abstime("2025-01-01") + [0, 60]*u.s
    state = tell.pvtcart(states if series else states[0],
                         times if series else times[0])
    actual = tell.cartesian_to_lla(state.cartesian)
    expected = tell.cartesian_to_lla(state.position_vector)
    assert actual.shape == ((2,) if series else ())
    for field in ("latitude", "longitude", "altitude"):
        np.testing.assert_allclose(actual[field], expected[field], rtol=0,
                                   atol=1e-9 * expected[field].unit)


def test_explicit_ellipsoid_changes_interpretation():
    coordinates = tell.lla(45 * u.deg, 30 * u.deg, 100 * u.m)
    xyz = tell.lla_to_cartesian(coordinates, ellipsoid="WGS84")
    expected = erfa.gd2gce(6378137.0, 0.0033528106647474805,
                           np.deg2rad(30), np.deg2rad(45), 100)
    np.testing.assert_allclose(xyz.value, expected)
    other = tell.cartesian_to_lla(xyz, ellipsoid="iers2010")
    assert abs((other["altitude"] - coordinates["altitude"]).to_value(u.m)) > 0.1
    with pytest.raises(ValueError, match="ellipsoid"):
        tell.cartesian_to_lla(xyz, ellipsoid="unknown")
    with pytest.raises(ValueError, match="ellipsoid"):
        tell.lla_to_cartesian(coordinates, ellipsoid="GRS80")


def test_default_ellipsoid_is_consistent_across_apis():
    coordinates = tell.lla(45*u.deg, 30*u.deg, 100*u.m)
    xyz = tell.lla_to_cartesian(coordinates)
    expected = tell.lla_to_cartesian(coordinates, ellipsoid="iers2010")
    np.testing.assert_allclose(xyz.to_value(u.m), expected.to_value(u.m), rtol=0, atol=1e-9)
    result = tell.cartesian_to_lla(xyz)
    np.testing.assert_allclose(result["altitude"].to_value(u.m), 100, rtol=0, atol=1e-8)
    np.testing.assert_allclose(tell.earthloc(coordinates).position_vector.to_value(u.m),
                               expected.to_value(u.m), rtol=0, atol=1e-9)
    np.testing.assert_allclose(tell.earthloc(coordinates)
                               .position_vector.to_value(u.m),
                               tell.geodetic_to_earth_fixed(coordinates).to_value(u.m),
                               rtol=0, atol=1e-9)
    assert tell.ForceEnvironment().earth_model == tell.DEFAULT_EARTH_ELLIPSOID
    assert tell.setgravity(0, 0).earth_model == tell.DEFAULT_EARTH_ELLIPSOID
    assert tell.kepleranalytic().earth_model == tell.DEFAULT_EARTH_ELLIPSOID


@pytest.mark.parametrize("model", ["iers2010", "wgs84"])
def test_geodetic_conversions_match_orekit(model):
    from org.hipparchus.geometry.euclidean.threed import Vector3D
    from org.orekit.bodies import GeodeticPoint
    from org.orekit.time import AbsoluteDate
    from tellurion.ork import force

    earth = force._view_environment(tell.ForceEnvironment(earth_model=model)).earth
    coordinates = tell.lla(
        [0, 38.87206, -65, 45] * u.deg,
        [0, -77.01748, 27, 120] * u.deg,
        [0, 13, 200, 400000] * u.m,
    )
    xyz = tell.lla_to_cartesian(coordinates, ellipsoid=model)
    for index in range(len(coordinates)):
        latitude = coordinates["latitude"][index].to_value(u.rad)
        longitude = coordinates["longitude"][index].to_value(u.rad)
        altitude = coordinates["altitude"][index].to_value(u.m)
        orekit = earth.transform(
            GeodeticPoint(latitude, longitude, altitude)
        ).toArray()
        np.testing.assert_allclose(xyz[index].to_value(u.m), orekit, rtol=0, atol=1e-8)

        recovered_orekit = earth.transform(
            Vector3D(*xyz[index].to_value(u.m)),
            earth.getBodyFrame(),
            AbsoluteDate.ARBITRARY_EPOCH,
        )
        recovered = tell.cartesian_to_lla(
            xyz[index], ellipsoid=model
        )
        np.testing.assert_allclose(
            [recovered["latitude"].to_value(u.rad),
             recovered["longitude"].to_value(u.rad),
             recovered["altitude"].to_value(u.m)],
            [recovered_orekit.getLatitude(),
             recovered_orekit.getLongitude(),
             recovered_orekit.getAltitude()],
            rtol=0, atol=1e-8,
        )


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
    with pytest.raises(ValueError, match="position field"):
        tell.cartesian_to_lla(tell.lla(0*u.deg, 0*u.deg, 0*u.m))
