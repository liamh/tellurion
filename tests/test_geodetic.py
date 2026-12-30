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
    xyz = tell.geodetic_to_earth_fixed(equator, earth_model="WGS84")
    np.testing.assert_allclose(xyz.to_value(u.m), [0, 6379137, 0], atol=1e-8)
    north = tell.lla(90 * u.deg, 0 * u.deg, 0 * u.m)
    np.testing.assert_allclose(
        tell.geodetic_to_earth_fixed(north, earth_model="WGS84").value,
        [0, 0, 6356752.314245179],
        atol=1e-8,
    )


def test_lla_series_roundtrip_and_broadcast():
    coordinates = tell.lla([0, 35, -70] * u.deg, [10, -70, 179] * u.deg, 400 * u.km)
    assert coordinates.shape == (3,)
    xyz = tell.geodetic_to_earth_fixed(coordinates, earth_model="WGS84")
    recovered = tell.earth_fixed_to_geodetic(xyz.to(u.km), earth_model="WGS84")
    for field in ("latitude", "longitude", "altitude"):
        np.testing.assert_allclose(
            recovered[field].value, coordinates[field].value, rtol=0, atol=1e-7
        )
    times = tell.abstime("2025-01-01") + [0, 1, 2] * u.s
    position = tell.PositionT(time=times, cartesian=xyz)
    ephemeris = TimeSeries(time=position.time)
    ephemeris["lla"] = tell.earth_fixed_to_geodetic(
        position.position_vector, earth_model="WGS84"
    )
    assert ephemeris["lla"].shape == (3,)
    np.testing.assert_allclose(
        ephemeris["lla"]["altitude"].to_value(u.km), 400, atol=1e-7
    )


def test_lla_multidimensional_broadcast():
    coordinates = tell.lla([[10], [20]] * u.deg, [30, 40, 50] * u.deg, 1 * u.km)
    assert coordinates.shape == (2, 3)
    xyz = tell.geodetic_to_earth_fixed(coordinates, earth_model="WGS84")
    assert xyz.shape == (2, 3, 3)
    result = tell.earth_fixed_to_geodetic(xyz, earth_model="WGS84")
    assert result.shape == coordinates.shape
    np.testing.assert_allclose(
        result["latitude"].value, coordinates["latitude"].value, rtol=0, atol=1e-8
    )


ITRF = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)
EME2000 = tell.FrameDescriptor("Earth", "EME2000")


@pytest.mark.parametrize("series", [False, True])
def test_earth_fixed_to_geodetic_accepts_tagged_states(series):
    states = np.array([[7000, 1000, 500, 1, 7, 0], [6500, -2000, 900, -2, 6, 1]])
    times = tell.abstime("2025-01-01") + [0, 60] * u.s
    state = tell.pvtcart(
        states if series else states[0], times if series else times[0], frame=ITRF
    )
    expected = tell.earth_fixed_to_geodetic(state.position_vector)
    for tagged in (state, state.position):
        actual = tell.earth_fixed_to_geodetic(tagged)
        assert actual.shape == ((2,) if series else ())
        for field in ("latitude", "longitude", "altitude"):
            np.testing.assert_allclose(
                actual[field], expected[field], rtol=0, atol=1e-9 * expected[field].unit
            )


@pytest.mark.parametrize("series", [False, True])
@pytest.mark.parametrize(
    "frame",
    [
        EME2000,
        tell.FrameDescriptor("Earth", "GCRF"),
        tell.FrameDescriptor("Solar System Barycenter", "ICRF"),
    ],
)
def test_earth_fixed_to_geodetic_transforms_other_frames(series, frame):
    states = np.array([[7000, 1000, 500, 1, 7, 0], [6500, -2000, 900, -2, 6, 1]])
    times = tell.abstime("2025-01-01") + [0, 600] * u.s
    eci = tell.pvtcart(
        states if series else states[0], times if series else times[0], frame=EME2000
    )
    state = eci.transform_to(frame)
    expected = tell.earth_fixed_to_geodetic(eci.transform_to(ITRF), earth_model="wgs84")
    for tagged in (state, state.position):
        actual = tell.earth_fixed_to_geodetic(tagged, earth_model="wgs84")
        assert actual.shape == ((2,) if series else ())
        for field, tolerance in (
            ("latitude", 1e-9 * u.deg),
            ("longitude", 1e-9 * u.deg),
            ("altitude", 1e-4 * u.m),
        ):
            np.testing.assert_allclose(
                actual[field], expected[field], rtol=0, atol=tolerance
            )
    # The rotation is applied at each epoch, not once.
    if series:
        raw = tell.earth_fixed_to_geodetic(eci.position_vector)
        assert not np.allclose(
            raw["longitude"].to_value(u.deg), expected["longitude"].to_value(u.deg)
        )


def test_earth_fixed_to_geodetic_rejects_unknown_frames():
    state = tell.pvtcart([7000, 1000, 500, 1, 7, 0], tell.abstime("2025-01-01"))
    state.frame = None
    with pytest.raises(ValueError, match="no frame descriptor"):
        tell.earth_fixed_to_geodetic(state)
    state.frame = tell.FrameDescriptor(
        "reference", "LVLH", kind=tell.FrameKind.LOCAL_ORBITAL
    )
    with pytest.raises(ValueError, match="not supported"):
        tell.earth_fixed_to_geodetic(state)
    no_epoch = tell.PositionT(time=None, cartesian=[7000, 0, 0] * u.km, frame=EME2000)
    with pytest.raises(ValueError, match="epoch"):
        tell.earth_fixed_to_geodetic(no_epoch)


def test_propagated_state_in_earth_fixed_frame():
    """A propagated inertial state transformed to ITRF gives a ground track."""
    epoch = tell.abstime("2025-01-01T00:00:00")
    initial = tell.pvtcart(
        [5740.1326835, 3314.06715, 0.0, -2.7508268, 4.7645718, 5.5016537],
        epoch,
        frame=EME2000,
    )
    result = tell.propagate(
        initial,
        [0, 10, 20] * u.min,
        propagator="keplerian",
        mode="direct",
        output="pvt",
    )
    inertial = result.pvt()
    fixed = inertial.transform_to(ITRF)
    assert fixed.frame == ITRF
    np.testing.assert_allclose(
        np.linalg.norm(fixed.position_vector.to_value(u.km), axis=-1),
        np.linalg.norm(inertial.position_vector.to_value(u.km), axis=-1),
        rtol=1e-12,
    )
    # Earth-relative speed differs from inertial speed by Earth rotation.
    assert not np.allclose(
        np.linalg.norm(fixed.velocity_vector.to_value(u.km / u.s), axis=-1),
        np.linalg.norm(inertial.velocity_vector.to_value(u.km / u.s), axis=-1),
    )
    track = tell.earth_fixed_to_geodetic(fixed)
    assert track.shape == (3,)
    direct = tell.earth_fixed_to_geodetic(inertial)
    np.testing.assert_allclose(
        direct["longitude"], track["longitude"], rtol=0, atol=1e-9 * u.deg
    )
    # z = 0 in EME2000 is near, but not on, the ITRF equator (precession).
    assert abs(track["latitude"][0].to_value(u.deg)) < 0.5
    np.testing.assert_allclose(
        tell.geodetic_to_earth_fixed(track).to_value(u.m),
        fixed.position_vector.to_value(u.m),
        rtol=0,
        atol=1e-6,
    )
    back = fixed.transform_to(EME2000)
    np.testing.assert_allclose(
        back.position_vector.to_value(u.m),
        inertial.position_vector.to_value(u.m),
        rtol=0,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        back.velocity_vector.to_value(u.m / u.s),
        inertial.velocity_vector.to_value(u.m / u.s),
        rtol=0,
        atol=1e-9,
    )


def test_explicit_ellipsoid_changes_interpretation():
    coordinates = tell.lla(45 * u.deg, 30 * u.deg, 100 * u.m)
    xyz = tell.geodetic_to_earth_fixed(coordinates, earth_model="WGS84")
    expected = erfa.gd2gce(
        6378137.0, 0.0033528106647474805, np.deg2rad(30), np.deg2rad(45), 100
    )
    np.testing.assert_allclose(xyz.value, expected)
    other = tell.earth_fixed_to_geodetic(xyz, earth_model="iers2010")
    assert abs((other["altitude"] - coordinates["altitude"]).to_value(u.m)) > 0.1
    with pytest.raises(ValueError, match="earth_model must be"):
        tell.earth_fixed_to_geodetic(xyz, earth_model="unknown")
    with pytest.raises(ValueError, match="earth_model must be"):
        tell.geodetic_to_earth_fixed(coordinates, earth_model="GRS80")


def test_default_ellipsoid_is_consistent_across_apis():
    coordinates = tell.lla(45 * u.deg, 30 * u.deg, 100 * u.m)
    xyz = tell.geodetic_to_earth_fixed(coordinates)
    expected = tell.geodetic_to_earth_fixed(coordinates, earth_model="iers2010")
    np.testing.assert_allclose(
        xyz.to_value(u.m), expected.to_value(u.m), rtol=0, atol=1e-9
    )
    result = tell.earth_fixed_to_geodetic(xyz)
    np.testing.assert_allclose(result["altitude"].to_value(u.m), 100, rtol=0, atol=1e-8)
    assert tell.ForceEnvironment().earth_model == tell.DEFAULT_EARTH_MODEL
    assert tell.setgravity(0, 0).earth_model == tell.DEFAULT_EARTH_MODEL
    assert tell.ForceEnvironment(None, None).earth_model == tell.DEFAULT_EARTH_MODEL


def test_earth_model_is_specified_the_same_way_everywhere():
    coordinates = tell.lla(45 * u.deg, 30 * u.deg, 100 * u.m)
    for spelling in ("wgs84", "WGS84", " Wgs84 "):
        assert tell.ForceEnvironment(earth_model=spelling).earth_model == "wgs84"
        assert tell.setgravity(2, 0, earth_model=spelling).earth_model == "wgs84"
        assert (
            tell.ForceEnvironment(None, None, earth_model=spelling).earth_model
            == "wgs84"
        )
        np.testing.assert_array_equal(
            tell.geodetic_to_earth_fixed(coordinates, earth_model=spelling),
            tell.geodetic_to_earth_fixed(coordinates, earth_model="wgs84"),
        )
    for bad in ("GRS80", "", None, 84):
        with pytest.raises(
            ValueError, match="earth_model must be 'iers2010' or 'wgs84'"
        ):
            tell.ForceEnvironment(earth_model=bad)
        with pytest.raises(
            ValueError, match="earth_model must be 'iers2010' or 'wgs84'"
        ):
            tell.geodetic_to_earth_fixed(coordinates, earth_model=bad)
        with pytest.raises(
            ValueError, match="earth_model must be 'iers2010' or 'wgs84'"
        ):
            tell.earth_fixed_to_geodetic([7000, 0, 0] * u.km, earth_model=bad)
    with pytest.raises(TypeError):
        tell.geodetic_to_earth_fixed(coordinates, ellipsoid="wgs84")


@pytest.mark.parametrize("model", ["iers2010", "wgs84"])
def test_ground_track_matches_environment_when_earth_model_is_passed(model):
    """Passing forceenv.earth_model gives the altitude Orekit's Earth uses."""
    from org.hipparchus.geometry.euclidean.threed import Vector3D

    from tellurion.ork import convert, force

    env = tell.setgravity(2, 0, earth_model=model)
    earth = force._view_environment(env).earth
    epoch = tell.abstime("2025-01-01T00:00:00")
    initial = tell.pvtcart(
        [5740.1326835, 3314.06715, 0.0, -2.7508268, 4.7645718, 5.5016537],
        epoch,
        frame=EME2000,
    )
    result = tell.propagate(
        initial,
        [0, 30] * u.min,
        propagator="numerical",
        forceenv=env,
        mode="direct",
        output="pvt",
    )
    fixed = result.pvt().transform_to(ITRF)
    track = tell.earth_fixed_to_geodetic(fixed, earth_model=env.earth_model)
    for index in range(len(fixed)):
        point = earth.transform(
            Vector3D(*fixed[index].position_vector.to_value(u.m)),
            earth.getBodyFrame(),
            convert._abstime_to_okad(fixed.time[index]),
        )
        assert track["altitude"][index].to_value(u.m) == pytest.approx(
            point.getAltitude(), abs=1e-6
        )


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
    xyz = tell.geodetic_to_earth_fixed(coordinates, earth_model=model)
    for index in range(len(coordinates)):
        latitude = coordinates["latitude"][index].to_value(u.rad)
        longitude = coordinates["longitude"][index].to_value(u.rad)
        altitude = coordinates["altitude"][index].to_value(u.m)
        orekit = earth.transform(GeodeticPoint(latitude, longitude, altitude)).toArray()
        np.testing.assert_allclose(xyz[index].to_value(u.m), orekit, rtol=0, atol=1e-8)

        recovered_orekit = earth.transform(
            Vector3D(*xyz[index].to_value(u.m)),
            earth.getBodyFrame(),
            AbsoluteDate.ARBITRARY_EPOCH,
        )
        recovered = tell.earth_fixed_to_geodetic(xyz[index], earth_model=model)
        np.testing.assert_allclose(
            [
                recovered["latitude"].to_value(u.rad),
                recovered["longitude"].to_value(u.rad),
                recovered["altitude"].to_value(u.m),
            ],
            [
                recovered_orekit.getLatitude(),
                recovered_orekit.getLongitude(),
                recovered_orekit.getAltitude(),
            ],
            rtol=0,
            atol=1e-8,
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
        tell.geodetic_to_earth_fixed([1, 2, 3] * u.m, earth_model="WGS84")
    with pytest.raises(u.UnitConversionError):
        tell.earth_fixed_to_geodetic([1, 2, 3] * u.s, earth_model="WGS84")
    with pytest.raises(ValueError, match="shape"):
        tell.earth_fixed_to_geodetic([1, 2] * u.m, earth_model="WGS84")
    with pytest.raises(ValueError, match="nonzero"):
        tell.earth_fixed_to_geodetic([0, 0, 0] * u.m, earth_model="WGS84")
    with pytest.raises(ValueError, match="Cartesian"):
        tell.earth_fixed_to_geodetic(tell.lla(0 * u.deg, 0 * u.deg, 0 * u.m))


def test_spherical_lon_lat_are_geocentric_not_geodetic():
    """Issue #35: an Earth-fixed state's spherical lon/lat differ from LLA."""
    itrf = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)
    coordinates = tell.lla(45 * u.deg, -100 * u.deg, 400 * u.km)
    xyz = tell.geodetic_to_earth_fixed(coordinates)
    pos = tell.PositionT(time=tell.abstime("2026-01-01"), cartesian=xyz, frame=itrf)
    sph = pos.spherical
    geo = tell.earth_fixed_to_geodetic(pos)
    assert sph.dtype.names == ("lon", "lat", "distance")
    assert geo.dtype.names == ("latitude", "longitude", "altitude")
    assert sph["lon"].to_value(u.deg) == pytest.approx(
        geo["longitude"].to_value(u.deg) % 360
    )
    difference = (geo["latitude"] - sph["lat"]).to_value(u.deg)
    assert 0.15 < difference < 0.2
