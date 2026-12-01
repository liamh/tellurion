import numpy as np
import astropy.units as u
import astropy.coordinates as coord
import tellurion as tell
import pytest

newyear = tell.abstime('2025-01-01T00:00:00')
prop5m1h = np.linspace(5.0*u.minute, 60.0*u.minute, 12) # Step every 5 minutes for an hour
kickapoo = tell.earthloc(lon='98°45′49.82″W', lat='33°33′08.50″N')

def test_siderealtime():
    np.testing.assert_allclose(tell.siderealtime(newyear), coord.Longitude(100.89974637, u.deg))
    np.testing.assert_allclose(tell.siderealtime(newyear + prop5m1h), \
                               coord.Longitude([102.15316876, 103.40659114, 104.66001353, 105.91343592, \
                                                107.16685831, 108.4202807 , 109.67370309, 110.92712548, \
                                                112.18054787, 113.43397026, 114.68739264, 115.94081503], u.deg))
    np.testing.assert_allclose(tell.siderealtime(newyear + prop5m1h, kickapoo), \
                               coord.Longitude([200.91700764, 202.17043003, 203.42385242, 204.67727481, \
                                                205.9306972 , 207.18411959, 208.43754198, 209.69096437, \
                                                210.94438676, 212.19780914, 213.45123153, 214.70465392], u.deg))


@pytest.mark.parametrize("model", ["iers2010", "wgs84"])
def test_earth_location_conversion_modes_and_geodetic_input(model):
    from tellurion.ork import force, geog

    earth = force._resolve_environment(tell.ForceEnvironment(earth_model=model)).earth
    location = coord.EarthLocation.from_geodetic(27 * u.deg, 52 * u.deg, 200 * u.m)
    cartesian = geog.geodpt(location, earth)
    expected_xyz = np.array([q.to_value(u.m) for q in location.to_geocentric()])
    actual_xyz = earth.transform(cartesian).toArray()
    np.testing.assert_allclose(actual_xyz, expected_xyz, rtol=0, atol=1e-8)

    legacy = geog.geodpt(tell.EarthLocationInput(location, conversion="geodetic"), earth)
    astropy_geo = location.geodetic
    assert legacy.getLatitude() == pytest.approx(astropy_geo.lat.radian)
    assert legacy.getAltitude() == pytest.approx(astropy_geo.height.to_value(u.m))
    direct = tell.GeodeticLocation(astropy_geo.lat, astropy_geo.lon, astropy_geo.height)
    direct_point = geog.geodpt(direct, earth)
    np.testing.assert_allclose(earth.transform(direct_point).toArray(),
                               earth.transform(legacy).toArray(), atol=1e-8, rtol=0)
    if model == "iers2010":
        assert np.linalg.norm(np.array(earth.transform(legacy).toArray()) - expected_xyz) > 0.1
    assert tell.siderealtime(newyear, direct).degree == pytest.approx(
        tell.siderealtime(newyear, location).degree
    )
    alternate = coord.EarthLocation.from_geodetic(
        27 * u.deg, 52 * u.deg, 200 * u.m, ellipsoid="WGS72"
    )
    converted = geog.geodpt(alternate, earth)
    np.testing.assert_allclose(
        earth.transform(converted).toArray(),
        [q.to_value(u.m) for q in alternate.to_geocentric()], rtol=0, atol=1e-8,
    )


def test_location_validation():
    with pytest.raises(ValueError):
        tell.GeodeticLocation(91 * u.deg, 0 * u.deg)
    with pytest.raises(ValueError):
        tell.GeodeticLocation(0 * u.deg, 0 * u.deg, np.nan * u.m)
    with pytest.raises(ValueError):
        tell.GeodeticLocation([0, 1] * u.deg, 0 * u.deg)
    with pytest.raises(ValueError):
        tell.EarthLocationInput(kickapoo, conversion="unknown")
    with pytest.raises(ValueError):
        tell.EarthLocationInput(coord.EarthLocation.from_geocentric(0, 0, 0, unit=u.m))
    with pytest.raises(ValueError):
        tell.EarthLocationInput(coord.EarthLocation.from_geocentric(np.nan, 0, 0, unit=u.m))


@pytest.mark.parametrize("model", ["iers2010", "wgs84"])
def test_location_geometry_shared_with_multibody_environment(model):
    from tellurion.ork import force, geog

    earth_env = tell.ForceEnvironment(earth_model=model)
    mb_env = tell.ForceEnvironment(point_mass_bodies=("Sun", "Earth", "Moon"),
                                   earth_model=model)
    location = tell.GeodeticLocation(65 * u.deg, -30 * u.deg, 120 * u.m)
    earth_frame = geog._topoframe(location, forceenv=earth_env)
    mb_frame = geog._topoframe(location, forceenv=mb_env)
    earth_body = force._view_environment(earth_env).earth
    mb_body = force._view_environment(mb_env).earth
    assert earth_body.getEquatorialRadius() == mb_body.getEquatorialRadius()
    assert earth_body.getFlattening() == mb_body.getFlattening()
    date = earth_frame.getTransformTo(earth_body.getBodyFrame(),
                                      tellurion_date()).getTranslation()
    other = mb_frame.getTransformTo(mb_body.getBodyFrame(),
                                    tellurion_date()).getTranslation()
    np.testing.assert_allclose(date.toArray(), other.toArray(), rtol=0, atol=1e-8)
    earth_site = geog.sitevec(location, tell.abstime([newyear]), forceenv=earth_env)
    mb_site = geog.sitevec(location, tell.abstime([newyear]), forceenv=mb_env)
    np.testing.assert_allclose(earth_site.position_vector.to_value(u.m),
                               mb_site.position_vector.to_value(u.m), rtol=0, atol=1e-8)


def test_earth_model_selection_does_not_change_gravity_field():
    from org.orekit.utils import Constants
    from tellurion.ork import force

    iers = force._resolve_environment(tell.ForceEnvironment(2, 0, earth_model="iers2010"))
    wgs = force._resolve_environment(tell.ForceEnvironment(2, 0, earth_model="wgs84"))
    assert iers.earth.getEquatorialRadius() == Constants.IERS2010_EARTH_EQUATORIAL_RADIUS
    assert wgs.earth.getEquatorialRadius() == Constants.WGS84_EARTH_EQUATORIAL_RADIUS
    assert iers.gravity.getAe() == wgs.gravity.getAe()
    assert iers.gravity.getMu() == wgs.gravity.getMu()


def tellurion_date():
    from tellurion.ork import convert
    return convert._abstime_to_okad(newyear)
