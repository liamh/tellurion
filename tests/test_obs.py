import astropy.coordinates as coord
import astropy.units as u
import numpy as np
import pytest

import tellurion as tell
from tellurion import od

newyear = tell.abstime("2025-01-01T00:00:00")
prop5m1h = np.linspace(
    5.0 * u.minute, 60.0 * u.minute, 12
)  # Step every 5 minutes for an hour
kickapoo = tell.Station(
    tell.lla(33.552361 * u.deg, -98.763839 * u.deg, 0 * u.m), "Kickapoo"
)


def test_siderealtime():
    np.testing.assert_allclose(
        tell.siderealtime(newyear), coord.Longitude(100.89974637, u.deg)
    )
    np.testing.assert_allclose(
        tell.siderealtime(newyear + prop5m1h),
        coord.Longitude(
            [
                102.15316876,
                103.40659114,
                104.66001353,
                105.91343592,
                107.16685831,
                108.4202807,
                109.67370309,
                110.92712548,
                112.18054787,
                113.43397026,
                114.68739264,
                115.94081503,
            ],
            u.deg,
        ),
    )
    # Local sidereal time = Greenwich sidereal time + east longitude (-98.763839 deg).
    np.testing.assert_allclose(
        tell.siderealtime(newyear + prop5m1h, kickapoo),
        coord.Longitude(
            [
                3.38932961,
                4.642752,
                5.89617439,
                7.14959678,
                8.40301917,
                9.65644156,
                10.90986395,
                12.16328634,
                13.41670873,
                14.67013112,
                15.92355351,
                17.1769759,
            ],
            u.deg,
        ),
    )


@pytest.mark.parametrize("longitude", [-98.763839, 0.0, 9.5, 139.7, -179.9])
def test_local_sidereal_time_matches_astropy(longitude):
    """LST adds the east longitude, as Astropy's local mean sidereal time does (#63)."""
    times = newyear + prop5m1h
    station = tell.Station(tell.lla(33.5 * u.deg, longitude * u.deg, 0 * u.m))
    mine = tell.siderealtime(times, station)
    expected = times.sidereal_time("mean", longitude=longitude * u.deg)
    difference = ((mine - expected + 180 * u.deg) % (360 * u.deg)) - 180 * u.deg
    assert np.max(np.abs(difference)).to_value(u.arcsec) < 1e-3
    gst = tell.siderealtime(times)
    np.testing.assert_allclose(
        ((mine - gst) % (360 * u.deg)).to_value(u.deg), longitude % 360, atol=1e-9
    )


@pytest.mark.parametrize("model", ["iers2010", "wgs84"])
def test_station_earthlocation_and_lla_geodetic_point(model):
    from tellurion.ork import force, geog

    earth = force._resolve_environment(tell.ForceEnvironment(earth_model=model)).earth
    location = coord.EarthLocation.from_geodetic(27 * u.deg, 52 * u.deg, 200 * u.m)
    cartesian = geog._geodetic_point(tell.Station(location), earth)
    expected_xyz = np.array([q.to_value(u.m) for q in location.to_geocentric()])
    actual_xyz = earth.transform(cartesian).toArray()
    np.testing.assert_allclose(actual_xyz, expected_xyz, rtol=0, atol=1e-8)

    astropy_geo = location.geodetic
    coordinates = tell.lla(astropy_geo.lat, astropy_geo.lon, astropy_geo.height)
    geodetic = geog._geodetic_point(
        tell.Station(coordinates, height="ellipsoidal"), earth
    )
    assert geodetic.getLatitude() == pytest.approx(astropy_geo.lat.radian)
    assert geodetic.getAltitude() == pytest.approx(astropy_geo.height.to_value(u.m))
    if model == "iers2010":
        assert (
            np.linalg.norm(np.array(earth.transform(geodetic).toArray()) - expected_xyz)
            > 0.1
        )
    assert tell.siderealtime(
        newyear, tell.Station(coordinates)
    ).degree == pytest.approx(tell.siderealtime(newyear, tell.Station(location)).degree)
    alternate = coord.EarthLocation.from_geodetic(
        27 * u.deg, 52 * u.deg, 200 * u.m, ellipsoid="WGS72"
    )
    converted = geog._geodetic_point(tell.Station(alternate), earth)
    np.testing.assert_allclose(
        earth.transform(converted).toArray(),
        [q.to_value(u.m) for q in alternate.to_geocentric()],
        rtol=0,
        atol=1e-8,
    )


def test_station_location_validation():
    with pytest.raises(ValueError, match="scalar"):
        tell.Station(tell.lla([0, 1] * u.deg, 0 * u.deg, 0 * u.m))
    with pytest.raises(ValueError):
        tell.Station(coord.EarthLocation.from_geocentric(0, 0, 0, unit=u.m))
    with pytest.raises(ValueError):
        tell.Station(coord.EarthLocation.from_geocentric(np.nan, 0, 0, unit=u.m))
    with pytest.raises(ValueError):
        tell.Station(
            coord.EarthLocation.from_geocentric([1, 2], [1, 2], [1, 2], unit=u.m)
        )
    for not_a_location in (
        [1, 2, 3] * u.m,
        object(),
        tell.PositionT(time=None, cartesian=[1, 2, 3] * u.m),
    ):
        with pytest.raises(TypeError, match="station location"):
            tell.Station(not_a_location)


def test_station_contract():
    location = coord.EarthLocation.from_geodetic(-104 * u.deg, 30 * u.deg)
    station = tell.Station(location, "McDonald", 12 * u.deg)
    assert station.location is location
    assert station.name == "McDonald"
    assert station.minimum_elevation == 12 * u.deg
    assert tell.Station(location).minimum_elevation == 10 * u.deg
    assert tell.Station(location, "Site", 15).minimum_elevation == 15 * u.deg
    with pytest.raises(AttributeError):
        station.name = "Other"
    with pytest.raises(ValueError, match="name"):
        tell.Station(location, " ")
    with pytest.raises(ValueError, match="minimum_elevation"):
        tell.Station(location, "Site", 91 * u.deg)
    with pytest.raises(ValueError, match="minimum_elevation"):
        tell.Station(location, "Site", 10 * u.m)
    for function, args in (
        (tell.site_state, (location, newyear)),
        (tell.siderealtime, (newyear, location)),
        (
            tell.state_to_observation,
            (tell.PositionT(time=newyear, cartesian=[7000, 0, 0] * u.km), location),
        ),
    ):
        with pytest.raises(TypeError, match="tell.Station"):
            function(*args)


# EGM96 geoid heights (m) above WGS84 from the PROJ egm96_15 grid.
EGM96 = {
    "Greenwich": (51.4769, -0.0005, 45.80),
    "McDonald": (30.6717, -104.0217, -22.16),
    "Mauna Kea": (19.8261, -155.4747, 24.29),
    "Washington": (38.872, -77.017, -33.31),
}


@pytest.mark.parametrize("model", ["iers2010", "wgs84", "WGS84"])
def test_geoid_height_matches_egm96(model):
    latitude, longitude, expected = (
        np.array(values) for values in zip(*EGM96.values(), strict=True)
    )
    points = tell.lla(latitude * u.deg, longitude * u.deg, 0 * u.m)
    actual = tell.geoid_height(points, earth_model=model)
    assert actual.shape == (4,)
    np.testing.assert_allclose(actual.to_value(u.m), expected, rtol=0, atol=1.0)
    assert tell.geoid_height(points[0], earth_model=model).isscalar
    grid = tell.lla([[0], [45]] * u.deg, [0, 90, 180] * u.deg, 0 * u.m)
    assert tell.geoid_height(grid).shape == (2, 3)
    with pytest.raises(ValueError, match="earth_model"):
        tell.geoid_height(points, earth_model="GRS80")
    with pytest.raises(ValueError, match="LLA"):
        tell.geoid_height([1, 2, 3] * u.m)


def test_station_height_reference():
    lla = tell.lla(30.6717 * u.deg, -104.0217 * u.deg, 2075 * u.m)
    assert tell.Station(lla).height == "orthometric"
    assert tell.Station(lla, height=" Ellipsoidal ").height == "ellipsoidal"
    with pytest.raises(ValueError, match="height must be"):
        tell.Station(lla, height="msl")
    location = coord.EarthLocation.from_geodetic(
        -104.0217 * u.deg, 30.6717 * u.deg, 2075 * u.m
    )
    assert tell.Station(location).height is None
    with pytest.raises(ValueError, match="EarthLocation"):
        tell.Station(location, height="orthometric")


@pytest.mark.parametrize("model", ["iers2010", "wgs84"])
def test_orthometric_station_is_raised_by_geoid_height(model):
    from tellurion.ork import force, geog

    env = tell.ForceEnvironment(earth_model=model)
    earth = force._view_environment(env).earth
    lla = tell.lla(
        51.4769 * u.deg, -0.0005 * u.deg, 46 * u.m
    )  # Greenwich, 46 m above sea level
    orthometric = tell.Station(lla, "Greenwich")
    ellipsoidal = tell.Station(lla, "Greenwich", height="ellipsoidal")
    undulation = tell.geoid_height(lla, earth_model=model).to_value(u.m)
    assert undulation == pytest.approx(45.8, abs=1.0)
    assert geog._geodetic_point(orthometric, earth).getAltitude() == pytest.approx(
        46 + undulation
    )
    assert geog._geodetic_point(ellipsoidal, earth).getAltitude() == pytest.approx(46)
    # The station moves straight up by N, and observations see the change.
    up = (
        tell.site_state(orthometric, newyear, forceenv=env).position_vector
        - tell.site_state(ellipsoidal, newyear, forceenv=env).position_vector
    )
    assert np.linalg.norm(up.to_value(u.m)) == pytest.approx(undulation, abs=1e-6)
    zenith = tell.observation_to_position(
        od.Measurements(
            newyear, ellipsoidal, azim=0 * u.deg, elev=90 * u.deg, range=1000 * u.km
        ),
        forceenv=env,
    )
    seen = tell.state_to_observation(zenith, orthometric, forceenv=env)
    assert seen.obs["range"].to_value(u.m) == pytest.approx(1e6 - undulation, abs=1e-3)


def test_visibility_requires_station(leo1):
    location = coord.EarthLocation.from_geodetic(-104 * u.deg, 30 * u.deg)
    with pytest.raises(ValueError, match="tell.Station"):
        tell.prepare(
            leo1["pvt"],
            1 * u.s,
            propagator="keplerian",
            events={"altitude": 125 * u.km, "eclipse": [], "visibility": [location]},
        )
    station = tell.Station(location, "Site")
    with pytest.raises(ValueError, match="unique"):
        tell.prepare(
            leo1["pvt"],
            1 * u.s,
            propagator="keplerian",
            events={
                "altitude": 125 * u.km,
                "eclipse": [],
                "visibility": [station, station],
            },
        )


@pytest.mark.parametrize("model", ["iers2010", "wgs84"])
def test_lla_and_earthlocation_stations_agree(model, leo1):
    coordinates = tell.lla(38 * u.deg, -77 * u.deg, 13 * u.m)
    xyz = tell.geodetic_to_earth_fixed(coordinates, earth_model=model)
    stations = [
        tell.Station(coordinates, "station0", height="ellipsoidal"),
        tell.Station(coord.EarthLocation.from_geocentric(*xyz), "station1"),
    ]
    env = tell.ForceEnvironment(earth_model=model)
    target = leo1["pvt"]
    reference = tell.site_state(stations[0], newyear, forceenv=env)
    expected = tell.state_to_observation(target.position, stations[0], forceenv=env)
    inverse = tell.observation_to_position(expected, forceenv=env)
    station = stations[1]
    actual = tell.site_state(station, newyear, forceenv=env)
    assert actual.name == "station1"
    np.testing.assert_allclose(
        actual.position_vector.to_value(u.m),
        reference.position_vector.to_value(u.m),
        rtol=0,
        atol=1e-7,
    )
    observation = tell.state_to_observation(target.position, station, forceenv=env)
    assert observation.stations["station1"] is station
    recovered = tell.observation_to_position(observation, forceenv=env)
    np.testing.assert_allclose(
        recovered.position_vector.to_value(u.m),
        inverse.position_vector.to_value(u.m),
        rtol=0,
        atol=1e-7,
    )
    for field in ("azim", "elev", "range"):
        np.testing.assert_allclose(
            observation.obs[field],
            expected.obs[field],
            rtol=0,
            atol=1e-8 * expected.obs[field].unit,
        )
    result = tell.propagate(
        target,
        [5, 10] * u.min,
        output="pvt",
        forceenv=env,
        propagator="keplerian",
        events={"altitude": 125 * u.km, "eclipse": [], "visibility": stations},
    )
    assert list(result.states.aux["station0 visibility"]) == list(
        result.states.aux["station1 visibility"]
    )


def test_lla_station_uses_environment_ellipsoid_but_earthlocation_is_fixed():
    coordinates = tell.lla(45 * u.deg, 30 * u.deg, 100 * u.m)
    fixed = coord.EarthLocation.from_geocentric(
        *tell.geodetic_to_earth_fixed(coordinates, earth_model="wgs84")
    )
    iers = tell.ForceEnvironment(earth_model="iers2010")
    direct = tell.site_state(
        tell.Station(coordinates, height="ellipsoidal"), newyear, forceenv=iers
    )
    preserved = tell.site_state(tell.Station(fixed), newyear, forceenv=iers)
    assert (
        np.linalg.norm(
            (direct.position_vector - preserved.position_vector).to_value(u.m)
        )
        > 0.1
    )


def test_observation_of_earth_fixed_state_matches_inertial():
    station = tell.Station(tell.lla(38 * u.deg, -77 * u.deg, 0 * u.m), "Site")
    state = tell.pvtcart(
        [7000, 2000, 1000, -1, 7, 2],
        newyear,
        frame=tell.FrameDescriptor("Earth", "EME2000"),
    )
    fixed = state.transform_to(
        tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)
    )
    inertial_obs = tell.state_to_observation(state, station)
    fixed_obs = tell.state_to_observation(fixed, station)
    for field in ("azim", "elev", "range", "rangerate"):
        np.testing.assert_allclose(
            fixed_obs.obs[field],
            inertial_obs.obs[field],
            rtol=1e-12,
            atol=1e-9 * inertial_obs.obs[field].unit,
        )


def test_observation_roundtrip_and_units():
    station = tell.Station(tell.lla(38 * u.deg, -77 * u.deg, 13 * u.m))
    observation = od.Measurements(
        newyear, station, azim=255 * u.deg, elev=80 * u.deg, range=1455 * u.km
    )
    position = tell.observation_to_position(observation, unitlookup=tell.siunits)
    assert position.frame == tell.FrameDescriptor("Earth", "EME2000")
    assert position.cartesian.unit == u.m
    recovered = tell.state_to_observation(position, station)
    for field in ("azim", "elev", "range"):
        np.testing.assert_allclose(
            recovered.obs[field],
            observation.obs[field],
            rtol=0,
            atol=1e-8 * observation.obs[field].unit,
        )

    km_position = tell.PositionT(
        time=position.time, cartesian=position.cartesian.to(u.km)
    )
    km_observation = tell.state_to_observation(km_position, station)
    np.testing.assert_allclose(
        km_observation.obs["range"], observation.obs["range"], rtol=0, atol=1e-8 * u.km
    )


def test_observation_uses_declared_frame():
    station = tell.Station(tell.lla(38 * u.deg, -77 * u.deg, 0 * u.m))
    eci = tell.FrameDescriptor("Earth", "EME2000")
    initial = tell.pvtcart([7000, 2000, 1000, 0, 7, 1], newyear, frame=eci)
    expected = tell.state_to_observation(initial.position, station)
    for target in (
        tell.FrameDescriptor("Earth", "GCRF"),
        tell.FrameDescriptor("Solar System Barycenter", "ICRF"),
    ):
        converted = initial.transform_to(target)
        actual = tell.state_to_observation(converted.position, station)
        for field in ("azim", "elev", "range"):
            np.testing.assert_allclose(
                actual.obs[field],
                expected.obs[field],
                rtol=0,
                atol=1e-6 * expected.obs[field].unit,
            )
    initial.frame = tell.FrameDescriptor(
        "reference", "LVLH", kind=tell.FrameKind.LOCAL_ORBITAL
    )
    with pytest.raises(ValueError, match="resolution"):
        tell.state_to_observation(initial.position, station)


def test_observation_geometry_east_and_zenith():
    from org.hipparchus.geometry.euclidean.threed import Vector3D

    from tellurion.ork import force

    env = force._view_environment(force.deffe)
    earth = env.earth
    station = tell.Station(
        tell.lla(0 * u.deg, 0 * u.deg, 0 * u.m), height="ellipsoidal"
    )
    site_x = earth.getEquatorialRadius()
    transform = earth.getBodyFrame().getTransformTo(
        env.celestial_frame, tellurion_date()
    )
    frame = tell.FrameDescriptor("Earth", "EME2000")
    for xyz, az, el in (([site_x, 1e6, 0], 90, 0), ([site_x + 1e6, 0, 0], None, 90)):
        inertial = transform.transformPosition(Vector3D(*xyz))
        position = tell.PositionT(
            time=newyear, cartesian=np.array(inertial.toArray()) * u.m, frame=frame
        )
        observation = tell.state_to_observation(position, station)
        assert observation.obs["range"].to_value(u.km) == pytest.approx(1000, abs=1e-8)
        assert observation.obs["elev"].to_value(u.deg) == pytest.approx(el, abs=1e-8)
        if az is not None:
            assert observation.obs["azim"].to_value(u.deg) == pytest.approx(
                az, abs=1e-8
            )


def test_observation_series_and_site_vector():
    station = tell.Station(tell.lla(38 * u.deg, -77 * u.deg, 0 * u.m))
    times = newyear + [0, 60] * u.s
    observation = od.Measurements(
        times,
        station,
        azim=[10, 250] * u.deg,
        elev=[30, -10] * u.deg,
        range=[1000, 2000] * u.km,
    )
    positions = tell.observation_to_position(observation)
    assert positions.frame == tell.FrameDescriptor("Earth", "EME2000")
    recovered = tell.state_to_observation(positions, station)
    for field in ("azim", "elev", "range"):
        np.testing.assert_allclose(
            recovered.obs[field],
            observation.obs[field],
            rtol=0,
            atol=1e-8 * observation.obs[field].unit,
        )
    site = tell.site_state(station, times, unitlookup=tell.siunits)
    assert site.frame == positions.frame
    assert site.position_vector.unit == u.m
    assert site.velocity_vector.unit == u.m / u.s
    scalar_site = tell.site_state(station, newyear)
    assert scalar_site.isscalar
    assert scalar_site.frame == positions.frame
    np.testing.assert_allclose(
        scalar_site.position_vector, site[0].position_vector, rtol=0, atol=1e-8 * u.m
    )

    broadcast = od.Measurements(
        times, station, azim=10 * u.deg, elev=30 * u.deg, range=[1000, 2000] * u.km
    )
    broadcast_result = tell.state_to_observation(
        tell.observation_to_position(broadcast), station
    )
    np.testing.assert_allclose(
        broadcast_result.obs["azim"].to_value(u.deg), [10, 10], rtol=0, atol=1e-8
    )
    np.testing.assert_allclose(
        broadcast_result.obs["range"], broadcast.obs["range"], rtol=0, atol=1e-8 * u.km
    )


def test_observation_inverse_requires_a_direction_and_range():
    station = tell.Station(tell.lla(38 * u.deg, -77 * u.deg, 0 * u.m), "Site")
    angles = {"azim": 10 * u.deg, "elev": 20 * u.deg}
    whole = od.Measurements(newyear, station, **angles, range=1000 * u.km)
    no_range = od.Measurements(
        newyear + 1 * u.min, station, **angles, rangerate=-320 * u.m / u.s
    )
    no_angles = od.Measurements(newyear, station, range=1000 * u.km)
    # Missing from every sighting, or only from one
    for observation in (no_range, whole + no_range):
        with pytest.raises(ValueError, match="range is required"):
            tell.observation_to_position(observation)
    for observation in (no_angles, whole + no_angles):
        with pytest.raises(ValueError, match="azimuth and elevation are required"):
            tell.observation_to_position(observation)
    with pytest.raises(ValueError, match="no sightings"):
        tell.observation_to_position(whole[:0])
    with pytest.raises(TypeError, match=r"od\.Measurements"):
        tell.observation_to_position(whole.obs)


def test_range_rate_does_not_give_a_velocity():
    station = tell.Station(tell.lla(38 * u.deg, -77 * u.deg, 0 * u.m))
    observation = od.Measurements(
        newyear,
        station,
        azim=10 * u.deg,
        elev=20 * u.deg,
        range=1000 * u.km,
        rangerate=-320 * u.m / u.s,
    )
    position = tell.observation_to_position(observation)
    assert isinstance(position, tell.PositionT)
    assert not position.has_velocity
    assert (
        "rangerate" not in tell.state_to_observation(position, station).obs.dtype.names
    )


def test_observations_from_several_stations_give_positions_in_time_order():
    """Two stations, in turn, watching the same satellite."""
    stations = [
        tell.Station(tell.lla(lat * u.deg, lon * u.deg, 0 * u.m), name)
        for name, lat, lon in (("East", 38, -77), ("West", 34, -118))
    ]
    states = tell.propagate(
        tell.sample_orbit("leo2"), np.arange(6) * u.min, output="pvt"
    ).pvt()
    seen = tell.state_to_observation(states[::2], stations[0])
    seen += tell.state_to_observation(states[1::2], stations[1])
    assert set(seen.station) == {"East", "West"}
    positions = tell.observation_to_position(seen)
    assert np.all(positions.time == states.time)
    np.testing.assert_allclose(
        positions.position_vector.to_value(u.m),
        states.position_vector.to_value(u.m),
        rtol=0,
        atol=1e-5,
    )


def test_an_observation_is_measurements():
    """One row for each state, one for a single state, without uncertainties."""
    station = tell.Station(tell.lla(38 * u.deg, -77 * u.deg, 0 * u.m), "Site")
    state = tell.sample_orbit("leo2").pvt()
    seen = tell.state_to_observation(state, station)
    assert isinstance(seen, od.Measurements)
    assert len(seen) == 1
    assert seen.sigma is None
    assert seen.time[0] == state.time


def test_state_observation_range_rate_and_frame_invariance():
    station = tell.Station(tell.lla(38 * u.deg, -77 * u.deg, 0 * u.m))
    eci = tell.FrameDescriptor("Earth", "EME2000")
    bary = tell.FrameDescriptor("Solar System Barycenter", "ICRF")
    state = tell.pvtcart([7000, 2000, 1000, -1, 7, 2], newyear, frame=eci)
    observation = tell.state_to_observation(state=state, station=station)
    rate = observation.obs["rangerate"].to_value(u.m / u.s)

    # A centered range difference also exercises the moving station.
    h = 0.1 * u.s
    distances = []
    for sign in (-1, 1):
        position = tell.PositionT(
            time=newyear + sign * h,
            cartesian=state.position_vector + sign * h * state.velocity_vector,
            frame=eci,
        )
        distances.append(
            tell.state_to_observation(position, station).obs["range"].to_value(u.m)
        )
    assert rate == pytest.approx(
        (distances[1] - distances[0]) / (2 * h.to_value(u.s)), abs=1e-4
    )
    bary_obs = tell.state_to_observation(state.transform_to(bary), station)
    assert bary_obs.obs["rangerate"].to_value(u.m / u.s) == pytest.approx(
        rate, abs=1e-6
    )


def test_state_observation_range_rate_series():
    station = tell.Station(tell.lla(38 * u.deg, -77 * u.deg, 0 * u.m))
    state = tell.pvtcart(
        [7000, 2000, 1000, -1, 7, 2],
        newyear,
        frame=tell.FrameDescriptor("Earth", "EME2000"),
    )
    series = tell.propagate(
        state, [0, 60] * u.s, propagator="keplerian", output="pvt"
    ).pvt()
    observations = tell.state_to_observation(series, station)
    rates = observations.obs["rangerate"].to_value(u.m / u.s)
    expected = [
        tell.state_to_observation(item, station).obs["rangerate"][0].to_value(u.m / u.s)
        for item in series
    ]
    np.testing.assert_allclose(rates, expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize("model", ["iers2010", "wgs84"])
def test_location_geometry_shared_with_multibody_environment(model):
    from tellurion.ork import force, geog

    earth_env = tell.ForceEnvironment(earth_model=model)
    mb_env = tell.ForceEnvironment(
        point_mass_bodies=("Sun", "Earth", "Moon"), earth_model=model
    )
    station = tell.Station(tell.lla(65 * u.deg, -30 * u.deg, 120 * u.m))
    earth_frame = geog._topoframe(station, forceenv=earth_env)
    mb_frame = geog._topoframe(station, forceenv=mb_env)
    earth_body = force._view_environment(earth_env).earth
    mb_body = force._view_environment(mb_env).earth
    assert earth_body.getEquatorialRadius() == mb_body.getEquatorialRadius()
    assert earth_body.getFlattening() == mb_body.getFlattening()
    date = earth_frame.getTransformTo(
        earth_body.getBodyFrame(), tellurion_date()
    ).getTranslation()
    other = mb_frame.getTransformTo(
        mb_body.getBodyFrame(), tellurion_date()
    ).getTranslation()
    np.testing.assert_allclose(date.toArray(), other.toArray(), rtol=0, atol=1e-8)
    earth_site = geog.site_state(station, tell.abstime([newyear]), forceenv=earth_env)
    mb_site = geog.site_state(station, tell.abstime([newyear]), forceenv=mb_env)
    np.testing.assert_allclose(
        earth_site.position_vector.to_value(u.m),
        mb_site.position_vector.to_value(u.m),
        rtol=0,
        atol=1e-8,
    )


def test_earth_model_selection_does_not_change_gravity_field():
    from org.orekit.utils import Constants

    from tellurion.ork import force

    iers = force._resolve_environment(
        tell.ForceEnvironment(2, 0, earth_model="iers2010")
    )
    wgs = force._resolve_environment(tell.ForceEnvironment(2, 0, earth_model="wgs84"))
    assert (
        iers.earth.getEquatorialRadius() == Constants.IERS2010_EARTH_EQUATORIAL_RADIUS
    )
    assert wgs.earth.getEquatorialRadius() == Constants.WGS84_EARTH_EQUATORIAL_RADIUS
    assert iers.gravity.getAe() == wgs.gravity.getAe()
    assert iers.gravity.getMu() == wgs.gravity.getMu()


def tellurion_date():
    from tellurion.ork import convert

    return convert._abstime_to_okad(newyear)
