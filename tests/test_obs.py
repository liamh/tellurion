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
def test_earth_location_cartesian_and_geodetic_input(model):
    from tellurion.ork import force, geog

    earth = force._resolve_environment(tell.ForceEnvironment(earth_model=model)).earth
    location = coord.EarthLocation.from_geodetic(27 * u.deg, 52 * u.deg, 200 * u.m)
    cartesian = geog.geodpt(location, earth)
    expected_xyz = np.array([q.to_value(u.m) for q in location.to_geocentric()])
    actual_xyz = earth.transform(cartesian).toArray()
    np.testing.assert_allclose(actual_xyz, expected_xyz, rtol=0, atol=1e-8)

    astropy_geo = location.geodetic
    coordinates = tell.lla(astropy_geo.lat, astropy_geo.lon, astropy_geo.height)
    geodetic = geog.geodpt(coordinates, earth)
    assert geodetic.getLatitude() == pytest.approx(astropy_geo.lat.radian)
    assert geodetic.getAltitude() == pytest.approx(astropy_geo.height.to_value(u.m))
    direct = tell.GeodeticLocation(astropy_geo.lat, astropy_geo.lon, astropy_geo.height)
    direct_point = geog.geodpt(direct, earth)
    np.testing.assert_allclose(earth.transform(direct_point).toArray(),
                               earth.transform(geodetic).toArray(), atol=1e-8, rtol=0)
    if model == "iers2010":
        assert np.linalg.norm(np.array(earth.transform(geodetic).toArray()) - expected_xyz) > 0.1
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
        tell.earthloc(coord.EarthLocation.from_geocentric(0, 0, 0, unit=u.m))
    with pytest.raises(ValueError):
        tell.earthloc(coord.EarthLocation.from_geocentric(np.nan, 0, 0, unit=u.m))
    with pytest.raises(ValueError):
        tell.earthloc(coord.EarthLocation.from_geocentric([1, 2], [1, 2], [1, 2], unit=u.m))


def test_observer_location_station_contract():
    location = coord.EarthLocation.from_geodetic(-104*u.deg, 30*u.deg)
    station = tell.observer_location(location, "McDonald", 12*u.deg)
    assert tell.is_station(station)
    assert station["location"] is location
    assert station["name"] == "McDonald"
    assert station["minelev"] == 12*u.deg
    assert not tell.is_station(location)
    for malformed in (
        {"location": location, "name": " ", "minelev": 10*u.deg},
        {"location": location, "name": "Site", "minelev": 91*u.deg},
        {"location": object(), "name": "Site", "minelev": 10*u.deg},
        {"location": location, "name": "Site", "minelev": 10*u.m},
        {"location": location, "minelev": 10*u.deg},
        {"location": location, "name": "Site", "minelev": 10*u.deg,
         "other": "unexpected"},
    ):
        assert not tell.is_station(malformed)
    with pytest.raises(ValueError, match="station requires"):
        tell.observer_location(location, "", 10*u.deg)
    with pytest.raises(ValueError, match="station requires"):
        tell.observer_location(location, "Site", 91*u.deg)


def test_visibility_rejects_location_without_station_configuration(leo1):
    location = coord.EarthLocation.from_geodetic(-104*u.deg, 30*u.deg)
    with pytest.raises(ValueError, match="valid observer_location stations"):
        tell.prepare(leo1["pvt"], 1*u.s, propagator="keplerian",
                     events={"altitude": 125*u.km, "eclipse": [],
                             "visibility": [location]})


@pytest.mark.parametrize("model", ["iers2010", "wgs84"])
def test_earthloc_lla_and_cartesian(model):
    coordinates = tell.lla(38 * u.deg, -77 * u.deg, 13 * u.m)
    xyz = tell.lla_to_cartesian(coordinates, ellipsoid=model)
    expected_frame = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)
    for location in (tell.earthloc(coordinates, ellipsoid=model),
                     tell.earthloc(location=xyz),
                     tell.earthloc(-77*u.deg, 38*u.deg, 13*u.m, ellipsoid=model)):
        assert location.time is None
        assert location.frame == expected_frame
        np.testing.assert_allclose(location.position_vector.to_value(u.m),
                                   xyz.to_value(u.m), rtol=0, atol=1e-8)
    with pytest.raises(ValueError, match="ellipsoid"):
        tell.earthloc(xyz, ellipsoid=model)


def test_earthloc_legacy_and_astropy_preserve_wgs84_xyz():
    location = coord.EarthLocation.from_geodetic(-77*u.deg, 38*u.deg, 13*u.m)
    xyz = np.array([q.to_value(u.m) for q in location.to_geocentric()])
    for fixed in (tell.earthloc(-77*u.deg, 38*u.deg, 13*u.m, ellipsoid="wgs84"),
                  tell.earthloc(location)):
        np.testing.assert_allclose(fixed.position_vector.to_value(u.m), xyz,
                                   rtol=0, atol=1e-8)
    tagged = tell.PositionT(time=None, cartesian=xyz*u.m,
                            frame=tell.FrameDescriptor("Earth", "ITRS", tell.FrameKind.BODY_FIXED))
    assert tell.earthloc(tagged).frame == tagged.frame


def test_earthloc_elevation_lookup_is_explicit(monkeypatch):
    from tellurion.core import geonames

    calls = []
    def lookup(latitude, longitude):
        calls.append((latitude, longitude))
        return 42
    monkeypatch.setattr(geonames, "elev", lookup)
    default = tell.earthloc(-77*u.deg, 38*u.deg)
    assert not calls
    assert tell.cartesian_to_lla(default.position_vector)[
        "altitude"].to_value(u.m) == pytest.approx(0, abs=1e-8)
    looked_up = tell.earthloc(-77*u.deg, 38*u.deg, elevation="Lookup")
    assert calls == [(38, -77)]
    assert tell.cartesian_to_lla(looked_up.position_vector)[
        "altitude"].to_value(u.m) == pytest.approx(42, abs=1e-8)
    monkeypatch.setattr(geonames, "elev", lambda *_: None)
    with pytest.raises(RuntimeError, match="lookup failed"):
        tell.earthloc(-77*u.deg, 38*u.deg, elevation="Lookup")


def test_earthloc_rejects_invalid_fixed_coordinates():
    with pytest.raises(ValueError, match="nonzero"):
        tell.earthloc([0, 0, 0] * u.m)
    with pytest.raises(ValueError, match="scalar"):
        tell.earthloc(tell.lla([0, 1]*u.deg, 0*u.deg, 0*u.m), ellipsoid="wgs84")
    with pytest.raises(ValueError, match="time"):
        tell.earthloc(tell.PositionT(time=newyear, cartesian=[1, 2, 3]*u.m))
    with pytest.raises(ValueError, match="frame"):
        tell.earthloc(tell.PositionT(time=None, cartesian=[1, 2, 3]*u.m,
                                     frame=tell.FrameDescriptor("Earth", "EME2000")))
    with pytest.raises(ValueError, match="elevation"):
        tell.earthloc([1, 2, 3]*u.m, elevation=10*u.m)


@pytest.mark.parametrize("model", ["iers2010", "wgs84"])
def test_new_location_forms_work_in_observations_and_visibility(model, leo1):
    coordinates = tell.lla(38*u.deg, -77*u.deg, 13*u.m)
    position = tell.earthloc(coordinates, ellipsoid=model)
    xyz = position.position_vector
    env = tell.ForceEnvironment(earth_model=model)
    locations = [coordinates, xyz, position]
    reference = tell.sitevec(position, newyear, forceenv=env)
    target = leo1["pvt"]
    expected_obs = tell.aereci(target.position, position, forceenv=env)
    inverse = tell.eciaer(expected_obs, forceenv=env)
    for location in locations:
        actual = tell.sitevec(location, newyear, forceenv=env)
        np.testing.assert_allclose(actual.position_vector.to_value(u.m),
                                   reference.position_vector.to_value(u.m), rtol=0, atol=1e-7)
        observation = tell.aereci(target.position, location, forceenv=env)
        recovered = tell.eciaer(observation, forceenv=env)
        np.testing.assert_allclose(recovered.position_vector.to_value(u.m),
                                   inverse.position_vector.to_value(u.m), rtol=0, atol=1e-7)
        for field in ("azim", "elev", "range"):
            np.testing.assert_allclose(observation.obs[field], expected_obs.obs[field],
                                       rtol=0, atol=1e-8 * expected_obs.obs[field].unit)
    stations = [tell.observer_location(location, f"station{i}")
                for i, location in enumerate(locations)]
    result = tell.propagate(target, [5, 10] * u.min, output="pvt", forceenv=env,
                            propagator="keplerian",
                            events={"altitude": 125*u.km, "eclipse": [], "visibility": stations})
    assert result.states.aux["station0 visibility"] == result.states.aux["station1 visibility"]
    assert result.states.aux["station1 visibility"] == result.states.aux["station2 visibility"]


def test_lla_is_resolved_by_environment_but_fixed_position_is_preserved():
    coordinates = tell.lla(45*u.deg, 30*u.deg, 100*u.m)
    fixed = tell.earthloc(coordinates, ellipsoid="wgs84")
    iers = tell.ForceEnvironment(earth_model="iers2010")
    direct = tell.sitevec(coordinates, newyear, forceenv=iers)
    preserved = tell.sitevec(fixed, newyear, forceenv=iers)
    assert np.linalg.norm((direct.position_vector - preserved.position_vector).to_value(u.m)) > 0.1


def test_observation_roundtrip_and_units():
    location = tell.GeodeticLocation(38 * u.deg, -77 * u.deg, 13 * u.m)
    observation = tell.azelrange(255 * u.deg, 80 * u.deg, 1455 * u.km,
                                location, newyear)
    position = tell.eciaer(observation, unitlookup=tell.siunits)
    assert position.frame == tell.FrameDescriptor("Earth", "EME2000")
    assert position.cartesian.unit == u.m
    recovered = tell.aereci(position, location)
    for field in ("azim", "elev", "range"):
        np.testing.assert_allclose(recovered.obs[field], observation.obs[field],
                                   rtol=0, atol=1e-8 * observation.obs[field].unit)

    km_position = tell.PositionT(time=position.time, cartesian=position.cartesian.to(u.km))
    km_observation = tell.aereci(km_position, location)
    np.testing.assert_allclose(km_observation.obs["range"], observation.obs["range"],
                               rtol=0, atol=1e-8 * u.km)


def test_observation_uses_declared_frame():
    location = tell.GeodeticLocation(38 * u.deg, -77 * u.deg)
    eci = tell.FrameDescriptor("Earth", "EME2000")
    initial = tell.pvtcart([7000, 2000, 1000, 0, 7, 1], newyear, frame=eci)
    expected = tell.aereci(initial.position, location)
    for target in (tell.FrameDescriptor("Earth", "GCRF"),
                   tell.FrameDescriptor("Solar System Barycenter", "ICRF")):
        converted = tell.transform_pvt(initial, target)
        actual = tell.aereci(converted.position, location)
        for field in ("azim", "elev", "range"):
            np.testing.assert_allclose(actual.obs[field], expected.obs[field],
                                       rtol=0, atol=1e-6 * expected.obs[field].unit)
    initial.frame = tell.FrameDescriptor("reference", "LVLH",
                                         kind=tell.FrameKind.LOCAL_ORBITAL)
    with pytest.raises(ValueError, match="resolution"):
        tell.aereci(initial.position, location)


def test_observation_geometry_east_and_zenith():
    from org.hipparchus.geometry.euclidean.threed import Vector3D
    from tellurion.ork import force

    env = force._view_environment(force.deffe)
    earth = env.earth
    location = tell.GeodeticLocation(0 * u.deg, 0 * u.deg)
    site_x = earth.getEquatorialRadius()
    transform = earth.getBodyFrame().getTransformTo(env.celestial_frame, tellurion_date())
    frame = tell.FrameDescriptor("Earth", "EME2000")
    for xyz, az, el in (([site_x, 1e6, 0], 90, 0),
                        ([site_x + 1e6, 0, 0], None, 90)):
        inertial = transform.transformPosition(Vector3D(*xyz))
        position = tell.PositionT(time=newyear, cartesian=np.array(inertial.toArray()) * u.m,
                                  frame=frame)
        observation = tell.aereci(position, location)
        assert observation.obs["range"].to_value(u.km) == pytest.approx(1000, abs=1e-8)
        assert observation.obs["elev"].to_value(u.deg) == pytest.approx(el, abs=1e-8)
        if az is not None:
            assert observation.obs["azim"].to_value(u.deg) == pytest.approx(az, abs=1e-8)


def test_observation_series_and_site_vector():
    location = tell.GeodeticLocation(38 * u.deg, -77 * u.deg)
    times = newyear + [0, 60] * u.s
    observation = tell.azelrange([10, 250] * u.deg, [30, -10] * u.deg,
                                [1000, 2000] * u.km, location, times)
    positions = tell.eciaer(observation)
    assert positions.frame == tell.FrameDescriptor("Earth", "EME2000")
    recovered = tell.aereci(positions, location)
    for field in ("azim", "elev", "range"):
        np.testing.assert_allclose(recovered.obs[field], observation.obs[field],
                                   rtol=0, atol=1e-8 * observation.obs[field].unit)
    site = tell.site_state(location, times, unitlookup=tell.siunits)
    assert site.frame == positions.frame
    assert site.position_vector.unit == u.m
    assert site.velocity_vector.unit == u.m / u.s
    scalar_site = tell.sitevec(location, newyear)
    assert scalar_site.isscalar
    assert scalar_site.frame == positions.frame
    np.testing.assert_allclose(scalar_site.position_vector, site[0].position_vector,
                               rtol=0, atol=1e-8 * u.m)

    broadcast = tell.azelrange(10 * u.deg, 30 * u.deg, [1000, 2000] * u.km,
                               location, times)
    broadcast_result = tell.aereci(tell.eciaer(broadcast), location)
    np.testing.assert_allclose(broadcast_result.obs["azim"].to_value(u.deg),
                               [10, 10], rtol=0, atol=1e-8)
    np.testing.assert_allclose(broadcast_result.obs["range"], broadcast.obs["range"],
                               rtol=0, atol=1e-8 * u.km)


def test_observation_inverse_requires_range_and_matching_epochs():
    location = tell.GeodeticLocation(0 * u.deg, 0 * u.deg)
    no_range = tell.azelrange(10 * u.deg, 20 * u.deg, None, location, newyear)
    with pytest.raises(ValueError, match="range is required"):
        tell.eciaer(no_range)
    mismatched = tell.azelrange([10, 20, 30] * u.deg, [20, 30, 40] * u.deg,
                                [100, 200, 300] * u.km, location,
                                newyear + [0, 60] * u.s)
    with pytest.raises(ValueError, match="match the observation times"):
        tell.eciaer(mismatched)


def test_observation_range_rate_is_optional_and_partial():
    location = tell.GeodeticLocation(38*u.deg, -77*u.deg)
    observation = tell.azelrange(10*u.deg, 20*u.deg, None, location, newyear,
                                 rangerate=-320*u.m/u.s)
    assert observation.obs["rangerate"].to_value(u.m/u.s) == pytest.approx(-320)
    assert "range" not in observation.obs.dtype.names
    with pytest.raises(ValueError, match="range is required"):
        tell.observation_to_position(observation)
    doppler = tell.azelrange(None, None, None, location, newyear,
                             rangerate=-320*u.m/u.s)
    assert doppler.obs.dtype.names == ("rangerate",)
    mixed = tell.azelrange(10*u.deg, 20*u.deg, [1000, 1100]*u.km,
                           location, newyear + [0, 10]*u.s, rangerate=30*u.m/u.s)
    np.testing.assert_allclose(mixed.obs["rangerate"].to_value(u.m/u.s), [30, 30])
    with pytest.raises(ValueError, match="azimuth and elevation"):
        tell.observation_to_position(tell.azelrange(None, None, 1000*u.km,
                                                    location, newyear))
    with pytest.raises(ValueError, match="at least one"):
        tell.azelrange(None, None, None, location, newyear)
    with pytest.raises(u.UnitConversionError):
        tell.azelrange(None, None, None, location, newyear, rangerate=10*u.km)

    observation = tell.azelrange(10*u.deg, 20*u.deg, 1000*u.km, location, newyear,
                                 rangerate=-320*u.m/u.s)
    position = tell.observation_to_position(observation)
    assert isinstance(position, tell.PositionT)
    assert not position.has_velocity
    position_from_state = tell.observation_to_state(observation)
    np.testing.assert_allclose(position.position_vector, position_from_state.position_vector)
    assert "rangerate" not in tell.state_to_observation(position, location).obs.dtype.names


def test_state_observation_range_rate_and_frame_invariance():
    location = tell.GeodeticLocation(38*u.deg, -77*u.deg)
    eci = tell.FrameDescriptor("Earth", "EME2000")
    bary = tell.FrameDescriptor("Solar System Barycenter", "ICRF")
    state = tell.pvtcart([7000, 2000, 1000, -1, 7, 2], newyear, frame=eci)
    observation = tell.state_to_observation(state=state, location=location)
    rate = observation.obs["rangerate"].to_value(u.m/u.s)

    # A centered range difference also exercises the moving station.
    h = 0.1*u.s
    distances = []
    for sign in (-1, 1):
        position = tell.PositionT(
            time=newyear + sign*h,
            cartesian=state.position_vector + sign*h*state.velocity_vector,
            frame=eci,
        )
        distances.append(tell.state_to_observation(position, location).obs["range"].to_value(u.m))
    assert rate == pytest.approx((distances[1] - distances[0]) / (2*h.to_value(u.s)),
                                 abs=1e-4)
    bary_obs = tell.state_to_observation(state.transform_to(bary), location)
    assert bary_obs.obs["rangerate"].to_value(u.m/u.s) == pytest.approx(rate, abs=1e-6)
    legacy = tell.aereci(postime=state, location=location)
    assert legacy.obs["rangerate"].to_value(u.m/u.s) == pytest.approx(rate)


def test_state_observation_range_rate_series():
    location = tell.GeodeticLocation(38*u.deg, -77*u.deg)
    state = tell.pvtcart([7000, 2000, 1000, -1, 7, 2], newyear,
                         frame=tell.FrameDescriptor("Earth", "EME2000"))
    series = tell.propagate(state, [0, 60]*u.s, propagator="keplerian",
                            output="pvt").pvt()
    observations = tell.state_to_observation(series, location)
    rates = observations.obs["rangerate"].to_value(u.m/u.s)
    expected = [tell.state_to_observation(item, location).obs["rangerate"].to_value(u.m/u.s)
                for item in series]
    np.testing.assert_allclose(rates, expected, rtol=0, atol=1e-9)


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
