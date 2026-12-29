"""A station's topocentric frame, and azimuth, elevation and range as its
spherical coordinates (#230)."""

import pickle

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import EarthLocation

import tellurion as tell
from tellurion.astro import quantity_utils as quant

try:
    # At collection, as in the other HDF5 tests: importing the serializers
    # again later, after a test has re-imported modules, registers them twice
    from fsc.hdf5_io import load, save

    from tellurion.core import posvel_hdf5  # noqa: F401 - registers PVT
except ImportError:
    load = save = None

pytestmark = pytest.mark.requires_orekit_data

KOKEE = tell.Station(tell.lla(22.13 * u.deg, -159.67 * u.deg, 1170 * u.m), "Kokee Park")
GCRF = tell.FrameDescriptor("Earth", "GCRF")
EPOCH = tell.abstime("2026-01-01T00:00:00")


@pytest.fixture(scope="module")
def pass_states():
    """leo2 through its first pass over Kokee Park, every 20 s, in GCRF."""
    result = tell.propagate(
        tell.pvt(tell.sample_orbit("leo2")),
        110 * u.min,
        events={"visibility": [KOKEE]},
        mode="ephemeris",
    )
    rise = result.events["visibility"]["Kokee Park"].time[0]
    states = result.trajectory.at(rise + np.arange(0, 400, 20) * u.s).states
    return states.transform_to(GCRF)


def test_station_frame():
    frame = KOKEE.frame
    assert frame.kind is tell.FrameKind.TOPOCENTRIC
    assert (frame.origin, frame.axes) == ("Kokee Park", "ENZ")
    assert frame.station is KOKEE
    assert frame == KOKEE.frame
    assert hash(frame) == hash(KOKEE.frame)  # a Station isn't hashable
    other = tell.Station(
        tell.lla(22 * u.deg, -159.67 * u.deg, 1170 * u.m), "Kokee Park"
    )
    assert frame != other.frame
    assert pickle.loads(pickle.dumps(frame)) == frame
    assert tell.spherical_angle_names(frame) == ("azim", "elev")


def test_a_topocentric_frame_needs_its_station():
    with pytest.raises(ValueError, match="needs its station"):
        tell.FrameDescriptor("Kokee Park", "ENZ", tell.FrameKind.TOPOCENTRIC)
    with pytest.raises(ValueError, match="only a topocentric"):
        tell.FrameDescriptor("Earth", "GCRF", station=KOKEE)


def test_spherical_coordinates_are_orekits_azimuth_elevation_and_range(pass_states):
    from org.orekit.utils import PVCoordinates

    from tellurion.ork import convert
    from tellurion.ork.frame import resolve_orekit_frame

    local = pass_states.transform_to(KOKEE.frame)
    assert local.frame == KOKEE.frame
    sph = local.spherical
    assert sph.dtype.names == ("azim", "elev", "range", "azim_r", "elev_r", "range_r")
    topocentric = resolve_orekit_frame(KOKEE.frame)
    gcrf = resolve_orekit_frame(GCRF)
    for k in range(len(pass_states)):
        pv = convert._tspvc(pass_states[k])
        date = pv.getDate()
        position = pv.getPosition()
        expected = [
            topocentric.getAzimuth(position, gcrf, date),
            topocentric.getElevation(position, gcrf, date),
            topocentric.getRange(position, gcrf, date),
            topocentric.getRangeRate(
                PVCoordinates(position, pv.getVelocity()), gcrf, date
            ),
        ]
        actual = [
            sph["azim"][k].to_value(u.rad),
            sph["elev"][k].to_value(u.rad),
            sph["range"][k].to_value(u.m),
            sph["range_r"][k].to_value(u.m / u.s),
        ]
        np.testing.assert_allclose(actual[:2], expected[:2], rtol=0, atol=1e-12)
        np.testing.assert_allclose(actual[2:], expected[2:], rtol=1e-12, atol=1e-9)


@pytest.mark.parametrize(
    ("east", "north", "azimuth"),
    [(0, 1, 0), (1, 0, 90), (0, -1, 180), (-1, 0, 270), (1, 1, 45), (-1, 1, 315)],
)
def test_azimuth_is_clockwise_from_north(east, north, azimuth):
    position = tell.PositionT(
        time=EPOCH, cartesian=[east, north, 0] * u.km, frame=KOKEE.frame
    )
    assert position.spherical["azim"].to_value(u.deg) == pytest.approx(
        azimuth, abs=1e-12
    )
    assert 0 <= position.spherical["azim"].to_value(u.deg) < 360
    assert position.spherical["elev"].to_value(u.deg) == pytest.approx(0, abs=1e-12)


def test_rates(pass_states):
    # The azimuth rate is minus the spherical longitude's: the azimuth turns
    # the other way
    local = pass_states.transform_to(KOKEE.frame)
    custom = tell.FrameDescriptor("Kokee Park", "ENZ", tell.FrameKind.CUSTOM)
    relabelled = tell.PositionVelocityT(
        time=local.time, cartesian=local.cartesian, frame=custom
    )
    np.testing.assert_allclose(
        local.spherical["azim_r"].to_value(u.deg / u.s),
        -relabelled.spherical["lon_r"].to_value(u.deg / u.s),
    )
    np.testing.assert_allclose(
        local.spherical["elev"].to_value(u.deg),
        relabelled.spherical["lat"].to_value(u.deg),
    )


def test_from_spherical_and_back(pass_states):
    local = pass_states.transform_to(KOKEE.frame)
    again = tell.PositionVelocityT(
        time=local.time, spherical=local.spherical, frame=KOKEE.frame
    )
    np.testing.assert_allclose(
        again.position_vector.to_value(u.m),
        local.position_vector.to_value(u.m),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        again.velocity_vector.to_value(u.m / u.s),
        local.velocity_vector.to_value(u.m / u.s),
        atol=1e-9,
    )
    back = again.transform_to(GCRF)
    np.testing.assert_allclose(
        back.position_vector.to_value(u.m),
        pass_states.position_vector.to_value(u.m),
        atol=1e-5,
    )


def test_wrong_names_are_rejected():
    lonlat = quant.make_quantity(
        {"lon": 1 * u.deg, "lat": 2 * u.deg, "distance": 3 * u.km},
        {"lon": "angle", "lat": "angle", "distance": "length"},
        True,
    )
    with pytest.raises(ValueError, match="'azim', 'elev', 'range'"):
        tell.PositionT(time=EPOCH, spherical=lonlat, frame=KOKEE.frame)


def test_observations_use_the_station_frame(pass_states):
    observation = tell.state_to_observation(pass_states, KOKEE)
    local = pass_states.transform_to(KOKEE.frame).spherical
    for obs_name, name in (
        ("azim", "azim"),
        ("elev", "elev"),
        ("range", "range"),
        ("rangerate", "range_r"),
    ):
        np.testing.assert_allclose(
            observation.obs[obs_name].value,
            local[name].to(observation.obs[obs_name].unit).value,
        )
    positions = tell.observation_to_position(observation).transform_to(GCRF)
    np.testing.assert_allclose(
        positions.position_vector.to_value(u.m),
        pass_states.position_vector.to_value(u.m),
        atol=1e-5,
    )


@pytest.mark.parametrize(
    "station",
    [
        KOKEE,
        tell.Station(
            tell.lla(22.13 * u.deg, -159.67 * u.deg, 1170 * u.m),
            "Kokee Park",
            5 * u.deg,
            "ellipsoidal",
        ),
        tell.Station(
            EarthLocation.from_geodetic(-159.67 * u.deg, 22.13 * u.deg, 1170 * u.m),
            "GPS",
        ),
    ],
)
def test_hdf5_keeps_the_station(tmp_path, station, pass_states):
    if save is None:
        pytest.skip("needs the hdf5 extra")
    local = pass_states.transform_to(station.frame)
    path = tmp_path / "local.h5"
    save(local, str(path))
    loaded = load(str(path))
    assert loaded.frame == station.frame
    # Resolved again from the saved station
    np.testing.assert_allclose(
        loaded.transform_to(GCRF).position_vector.to_value(u.m),
        pass_states.position_vector.to_value(u.m),
        atol=1e-5,
    )


# The station frame on another Earth model (#233)

WGS84_ENV = tell.ForceEnvironment(earth_model="wgs84")


def test_frame_on():
    assert KOKEE.frame.earth_model == "iers2010"
    on_wgs84 = KOKEE.frame_on("WGS84")
    assert on_wgs84.earth_model == "wgs84"
    assert on_wgs84 == KOKEE.frame_on(WGS84_ENV)
    assert KOKEE.frame == KOKEE.frame_on("iers2010")
    assert on_wgs84 != KOKEE.frame
    assert hash(on_wgs84) != hash(KOKEE.frame)
    assert pickle.loads(pickle.dumps(on_wgs84)) == on_wgs84
    with pytest.raises(ValueError, match="earth_model must be"):
        KOKEE.frame_on("grs80")
    with pytest.raises(ValueError, match="only a topocentric frame"):
        tell.FrameDescriptor("Earth", "GCRF", earth_model="wgs84")


def test_frames_on_the_two_models(pass_states):
    on_iers = pass_states.transform_to(KOKEE.frame)
    on_wgs84 = pass_states.transform_to(KOKEE.frame_on("wgs84"))
    assert on_wgs84.frame.earth_model == "wgs84"
    # The origin moves, measured 0.42 m at Kokee Park; the axes don't
    gaps = (on_iers.position_vector - on_wgs84.position_vector).to_value(u.m)
    np.testing.assert_allclose(gaps, np.broadcast_to(gaps[0], gaps.shape), atol=1e-6)
    assert 0.3 < np.linalg.norm(gaps[0]) < 0.5
    # A station at Earth-fixed coordinates is at the same point on either;
    # up, perpendicular to each ellipsoid, differs by about 1e-9 rad, a few
    # millimeters at the satellite
    gps = tell.Station(
        EarthLocation.from_geodetic(-159.67 * u.deg, 22.13 * u.deg, 1170 * u.m), "GPS"
    )
    np.testing.assert_allclose(
        pass_states.transform_to(gps.frame).position_vector.to_value(u.m),
        pass_states.transform_to(gps.frame_on("wgs84")).position_vector.to_value(u.m),
        atol=0.01,
    )


def test_observations_use_the_force_environments_model(pass_states):
    observation = tell.state_to_observation(pass_states, KOKEE, forceenv=WGS84_ENV)
    local = pass_states.transform_to(KOKEE.frame_on(WGS84_ENV)).spherical
    for name in ("azim", "elev", "range"):
        unit = observation.obs[name].unit
        np.testing.assert_allclose(
            local[name].to_value(unit), observation.obs[name].value, rtol=0, atol=1e-9
        )
    back = tell.observation_to_position(observation, forceenv=WGS84_ENV)
    np.testing.assert_allclose(
        back.transform_to(GCRF).position_vector.to_value(u.m),
        pass_states.position_vector.to_value(u.m),
        atol=1e-5,
    )


def test_hdf5_keeps_the_earth_model(tmp_path, pass_states):
    if save is None:
        pytest.skip("needs the hdf5 extra")
    import h5py

    local = pass_states.transform_to(KOKEE.frame_on("wgs84"))
    path = tmp_path / "local.h5"
    save(local, str(path))
    assert load(str(path)).frame == KOKEE.frame_on("wgs84")
    # A file written before frames had an Earth model reads as the default
    with h5py.File(path, "r+") as handle:
        for group in [
            handle,
            *(item for item in handle.values() if isinstance(item, h5py.Group)),
        ]:
            if "frame_earth_model" in group.attrs:
                del group.attrs["frame_earth_model"]
    assert load(str(path)).frame == KOKEE.frame
