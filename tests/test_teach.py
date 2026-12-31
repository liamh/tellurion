"""The teaching tools in tellurion.teach (#227)."""

import doctest
import subprocess
import sys

import astropy.units as u
import numpy as np
import pytest
from astropy.time import Time

import tellurion as tell
import tellurion.teach as teach
from tellurion.teach.gravity import normalization_factor

pytestmark = pytest.mark.requires_orekit_data


def test_not_imported_with_tellurion():
    # Like tellurion.plot and tellurion.viz, imported only when asked for
    run = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import sys, tellurion; print('tellurion.teach' in sys.modules)",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    assert run.stdout.strip() == "False"
    assert not hasattr(tell, "gravity_coefficients")
    assert "gravity_coefficients" in teach.__all__
    assert "station_geometry" in teach.__all__


def test_unnormcoef_is_gone():
    import tellurion.ork.force as force

    assert not hasattr(force, "unnormcoef")


@pytest.mark.parametrize(
    ("n", "m", "factor"),
    [
        (2, 0, np.sqrt(5)),
        (2, 1, np.sqrt(2 * 5 / 6)),  # 1! / 3!
        (2, 2, np.sqrt(2 * 5 / 24)),  # 0! / 4!
        (3, 0, np.sqrt(7)),
        (4, 3, np.sqrt(2 * 9 / 5040)),  # 1! / 7!
    ],
)
def test_normalization_factor(n, m, factor):
    assert normalization_factor(n, m) == pytest.approx(factor, rel=1e-14)


def test_normalization_factor_at_high_degree():
    # (n + m)! alone overflows a float; the factor itself doesn't underflow
    assert normalization_factor(86, 86) == pytest.approx(4.0261019993e-155, rel=1e-9)


def test_table_rows_and_columns():
    table = teach.gravity_coefficients(4)
    assert table.colnames == [
        "n",
        "m",
        "C",
        "S",
        "C_normalized",
        "S_normalized",
        "factor",
    ]
    expected = [(n, m) for n in range(2, 5) for m in range(n + 1)]
    assert list(zip(table["n"], table["m"], strict=True)) == expected
    zonal = teach.gravity_coefficients(4, 0)
    assert list(zonal["n"]) == [2, 3, 4]
    assert set(zonal["m"]) == {0}
    assert teach.gravity_coefficients(4, 2)["m"].max() == 2
    np.testing.assert_array_equal(table["S"][table["m"] == 0], 0)


def test_j2():
    table = teach.gravity_coefficients(2)
    c20, c20_normalized = table["C"][0], table["C_normalized"][0]
    j2 = -c20
    assert j2 == pytest.approx(1.0826e-3, rel=1e-4)
    assert c20_normalized == pytest.approx(-j2 / np.sqrt(5), rel=1e-14)


@pytest.mark.parametrize("degree", [8, 86])
def test_unnormalized_is_normalized_times_factor(degree):
    table = teach.gravity_coefficients(degree)
    for name in ("C", "S"):
        raw = table[name]
        nonzero = raw != 0
        np.testing.assert_allclose(
            raw[nonzero],
            table[f"{name}_normalized"][nonzero] * table["factor"][nonzero],
            rtol=1e-12,
        )


def test_meta():
    meta = teach.gravity_coefficients(2).meta
    assert meta["mu"].to_value(u.km**3 / u.s**2) == pytest.approx(398600.4415)
    assert meta["radius"].to_value(u.km) == pytest.approx(6378.13646)
    assert meta["tide_system"] == "TIDE_FREE"
    assert abs(meta["time"] - meta["reference_epoch"]) < 1 * u.ms


def test_time():
    # The model's coefficients drift slowly: C20 changes in its seventh
    # significant digit from 2005 to 2025
    later = Time("2025-01-01T00:00:00", scale="utc")
    table = teach.gravity_coefficients(2, time=later)
    assert abs(table.meta["time"] - later) < 1 * u.ms
    then = teach.gravity_coefficients(2)["C_normalized"][0]
    now = table["C_normalized"][0]
    assert now != then
    assert now == pytest.approx(then, rel=1e-6)
    from_string = teach.gravity_coefficients(2, time="2025-01-01T00:00:00")
    assert from_string["C_normalized"][0] == now


@pytest.mark.parametrize(
    ("degree", "order", "message"),
    [
        (1, None, "degree must be from 2 to 86"),
        (87, None, "lose precision"),
        (4, 5, "order must be from 0 to the degree"),
        (4, -1, "order must be from 0 to the degree"),
    ],
)
def test_bad_degree_or_order(degree, order, message):
    with pytest.raises(ValueError, match=message):
        teach.gravity_coefficients(degree, order)


# Station geometry: the "Locating a satellite from one station" tutorial's

KOKEE = tell.Station(tell.lla(22.13 * u.deg, -159.67 * u.deg, 1170 * u.m), "Kokee Park")
ITRF = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)


@pytest.fixture(scope="module")
def kokee_result():
    """Three passes over Kokee Park, in ephemeris mode."""
    return tell.propagate(
        tell.sample_orbit("leo2").pvt(),
        290 * u.min,
        events={"visibility": [KOKEE]},
        mode="ephemeris",
    )


@pytest.fixture(scope="module")
def geometry(kokee_result):
    return teach.station_geometry(kokee_result, KOKEE)


def test_station_axes_are_the_station_frames():
    from tellurion.ork.frame import (
        resolve_orekit_frame,
    )

    axes = teach.station_axes(KOKEE)
    assert axes.station is KOKEE
    frame = resolve_orekit_frame(KOKEE.frame)
    for mine, theirs in (
        (axes.east, frame.getEast()),
        (axes.north, frame.getNorth()),
        (axes.up, frame.getZenith()),
    ):
        np.testing.assert_allclose(
            mine, [theirs.getX(), theirs.getY(), theirs.getZ()], atol=1e-15
        )
    assert axes.latitude.to_value(u.deg) == pytest.approx(22.13)
    assert axes.longitude.to_value(u.deg) == pytest.approx(-159.67)
    # Near the Earth's equatorial radius, a little above it at 1170 m
    assert 6370 * u.km < np.linalg.norm(axes.position) < 6380 * u.km


def test_station_axes_follow_the_formulas():
    # The formulas station_axes's docstring gives, from latitude and longitude
    axes = teach.station_axes(KOKEE)
    lat, lon = axes.latitude.to_value(u.rad), axes.longitude.to_value(u.rad)
    np.testing.assert_allclose(axes.east, [-np.sin(lon), np.cos(lon), 0], atol=1e-15)
    np.testing.assert_allclose(
        axes.north,
        [-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)],
        atol=1e-15,
    )
    np.testing.assert_allclose(
        axes.up,
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)],
        atol=1e-15,
    )


def test_look_direction_follows_the_formula():
    axes = teach.station_axes(KOKEE)
    azimuth, elevation = [10, 200, 300] * u.deg, [5, 45, 80] * u.deg
    a, e = azimuth.to_value(u.rad)[:, None], elevation.to_value(u.rad)[:, None]
    formula = (
        np.cos(e) * (np.sin(a) * axes.east + np.cos(a) * axes.north)
        + np.sin(e) * axes.up
    )
    np.testing.assert_allclose(
        teach.look_direction(azimuth, elevation, axes), formula, atol=1e-14
    )


def test_look_direction():
    axes = teach.station_axes(KOKEE)
    np.testing.assert_allclose(
        teach.look_direction(0 * u.deg, 0 * u.deg, axes), axes.north, atol=1e-15
    )
    directions = teach.look_direction([90, 180, 0] * u.deg, [0, 0, 90] * u.deg, axes)
    assert directions.shape == (3, 3)
    np.testing.assert_allclose(
        directions, [axes.east, -axes.north, axes.up], atol=1e-15
    )
    slanted = teach.look_direction(30 * u.deg, 40 * u.deg, axes)
    assert np.linalg.norm(slanted) == pytest.approx(1)
    assert slanted @ axes.up == pytest.approx(np.sin(np.radians(40)))


def test_geometry_points_are_the_satellite(geometry, kokee_result):
    assert len(geometry.passes) == 3
    assert len(geometry.times) == len(geometry.range) == len(geometry.points)
    for rise, set_ in geometry.passes:
        inside = (geometry.times >= rise) & (geometry.times <= set_)
        assert inside.sum() > 40  # 10 s steps over passes of 7 min or more
    states = kokee_result.trajectory.at(geometry.times).states
    truth = states.transform_to(ITRF).position_vector
    gaps = np.linalg.norm(geometry.points - truth, axis=1)
    assert gaps.max() < 1e-5 * u.m
    assert geometry.elevation.min() >= KOKEE.minimum_elevation - 1e-5 * u.deg


def test_geometry_needs_an_ephemeris_with_the_stations_visibility(kokee_result):
    direct = tell.propagate(tell.sample_orbit("leo2").pvt(), 10 * u.min)
    with pytest.raises(ValueError, match="mode='ephemeris'"):
        teach.station_geometry(direct, KOKEE)
    other = tell.Station(tell.lla(0 * u.deg, 0 * u.deg, 0 * u.m), "Elsewhere")
    with pytest.raises(ValueError, match="no visibility events for 'Elsewhere'"):
        teach.station_geometry(kokee_result, other)


def test_packets(geometry):
    pytest.importorskip("czml3")

    def ids(shown):
        return [packet.id for packet in geometry.packets(shown)]

    assert ids(["azimuth"]) == ["azimuth"]
    assert ids(["range"]) == ["range"]
    # Two surfaces give the direction, three the point
    assert ids(["elevation", "azimuth"]) == [
        "azimuth",
        "elevation",
        "direction-end",
        "direction",
    ]
    assert ids(["azimuth", "elevation", "range"])[-1] == "fix"
    with pytest.raises(ValueError, match="unknown surfaces"):
        geometry.packets(["distance"])


def test_show_and_the_tickboxes(geometry):
    pytest.importorskip("czml3")
    pytest.importorskip("ipywidgets")
    start = geometry.passes[0][0] + 2 * tell.tq("1min")
    globe = geometry.show(start=start, name="leo2")
    viewer = globe.viewer
    assert {"kokee-park", "azimuth", "elevation", "range", "fix"} <= set(viewer._ids())
    assert abs(viewer.current_time - start) < 1 * u.ms
    globe.boxes["range"].value = False
    assert "range" not in viewer._ids()
    assert "fix" not in viewer._ids()
    assert "direction" in viewer._ids()
    assert abs(viewer.current_time - start) < 1 * u.ms


def test_siderealtime_published_example():
    # Vallado, Fundamentals of Astrodynamics and Applications, example 3-5:
    # 1992 August 20, 12:14 UT1, at 104 degrees west. This time is in UTC; UT1
    # is within a second of it, which is 0.004 degrees.
    time = "1992-08-20 12:14:00"
    greenwich = teach.siderealtime(time)
    local = teach.siderealtime(time, -104 * u.deg)
    assert greenwich.to_value(u.deg) == pytest.approx(152.578788, abs=0.004)
    assert local.to_value(u.deg) == pytest.approx(48.578788, abs=0.004)


@pytest.mark.parametrize("longitude", [-159.67, 0.0, 76.5, 179.9])
def test_siderealtime_matches_station(longitude):
    time = tell.abstime("2025-03-20 09:00:00")
    station = tell.Station(tell.lla(35 * u.deg, longitude * u.deg, 500 * u.m), "S")
    expected = tell.siderealtime(time, station)
    angle = teach.siderealtime(time, longitude * u.deg)
    assert angle.unit == u.deg
    assert 0 <= angle.value < 360
    assert abs((angle - expected).wrap_at(180 * u.deg)) < 1e-9 * u.deg


def test_siderealtime_longitude_forms():
    time = tell.abstime("2025-03-20 09:00:00")
    expected = teach.siderealtime(time, -76.94 * u.deg).value
    # A number is in degrees; other angle units convert; 360 degrees more is
    # the same meridian
    for longitude in (-76.94, np.radians(-76.94) * u.rad, 283.06 * u.deg):
        assert teach.siderealtime(time, longitude).value == pytest.approx(expected)
    assert teach.siderealtime(time) == tell.siderealtime(time)
    with pytest.raises(u.UnitsError):
        teach.siderealtime(time, 5 * u.km)


def test_siderealtime_many_times():
    times = tell.abstime("2025-03-20 09:00:00") + [0, 6, 12] * u.hour
    angles = teach.siderealtime(times, 10 * u.deg)
    assert angles.shape == (3,)
    for time, angle in zip(times, angles, strict=True):
        assert angle.value == pytest.approx(teach.siderealtime(time, 10).value)
    # The Earth turns 15.041 degrees an hour relative to the equinox
    assert (angles[1] - angles[0]).to_value(u.deg) % 360 == pytest.approx(
        6 * 15.04107, abs=1e-3
    )


def test_siderealtime_docstring_example():
    examples = doctest.DocTestFinder().find(teach.siderealtime, "siderealtime")
    results = [doctest.DocTestRunner().run(example) for example in examples]
    assert sum(result.attempted for result in results) > 0
    assert sum(result.failed for result in results) == 0


@pytest.mark.parametrize("body", ["sun", "moon", "mars"])
def test_body_position_default_is_orekits(body):
    time = tell.abstime("2025-03-20 09:00:00")
    position = teach.body_position(body, time)
    expected = teach.astropy_way.orekit_body_position(body, time)
    assert isinstance(position, tell.PositionT)
    assert position.frame == tell.FrameDescriptor("Earth", "GCRF")
    assert np.all(position.position_vector == expected.position_vector)


@pytest.mark.parametrize(
    ("name", "descriptor"),
    [
        ("TEME", tell.FrameDescriptor("Earth", "TEME")),
        ("eme2000", tell.FrameDescriptor("Earth", "EME2000")),
        ("ITRF", tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)),
    ],
)
def test_body_position_frame(name, descriptor):
    time = tell.abstime("2025-03-20 09:00:00")
    expected = teach.body_position("sun", time).transform_to(descriptor)
    for frame in (name, descriptor):
        position = teach.body_position("sun", time, frame=frame)
        assert position.frame == descriptor
        assert np.all(position.position_vector == expected.position_vector)


def test_body_position_from_a_station():
    station = tell.Station(tell.lla(38.99 * u.deg, -76.94 * u.deg, 50 * u.m), "UMD")
    time = tell.abstime("2025-03-20 17:00:00")
    sun = teach.body_position("sun", time, frame=station.frame)
    expected = teach.body_position("sun", time).transform_to(station.frame)
    assert np.all(sun.position_vector == expected.position_vector)
    # Near noon at an equinox, the Sun's elevation is about 90 - latitude
    assert sun.spherical["elev"].to_value(u.deg) == pytest.approx(51, abs=0.3)


def test_body_position_published_example():
    # Vallado, Fundamentals of Astrodynamics and Applications, example 5-1: the
    # Sun on 2006 April 2, 00:00 UTC, in the mean-of-date frame, from a formula
    # good to 0.01 degrees and for the apparent Sun, 0.006 degrees away
    sun = teach.body_position("sun", "2006-04-02 00:00:00", frame="MOD")
    ra, dec = sun.spherical["rtasc"], sun.spherical["decl"]
    assert ra.to_value(u.deg) == pytest.approx(11.140899, abs=0.02)
    assert dec.to_value(u.deg) == pytest.approx(4.788425, abs=0.02)


def test_body_position_times():
    text = ["2025-03-20 09:00:00", "2025-03-21 09:00:00"]
    times = Time(text, scale="utc")
    for frame in ("GCRF", "TEME"):
        moon = teach.body_position("Moon", times, frame=frame)
        assert moon.position_vector.shape == (2, 3)
        same = teach.body_position("moon", text, frame=frame)
        assert np.all(same.position_vector == moon.position_vector)
        for i in range(2):
            one = teach.body_position("moon", text[i], frame=frame)
            assert u.allclose(
                one.position_vector, moon.position_vector[i], atol=1 * u.mm, rtol=0
            )


@pytest.mark.parametrize("body", ["earth", "vulcan", "", None])
def test_body_position_unknown_body(body):
    with pytest.raises(ValueError, match="sun, moon, mercury.*neptune"):
        teach.body_position(body, "2025-03-20 09:00:00")


def test_body_position_unknown_frame():
    with pytest.raises(ValueError, match="NOPE"):
        teach.body_position("sun", "2025-03-20 09:00:00", frame="nope")


def test_body_position_docstring_example():
    examples = doctest.DocTestFinder().find(teach.body_position, "body_position")
    results = [doctest.DocTestRunner().run(example) for example in examples]
    assert sum(result.attempted for result in results) > 0
    assert sum(result.failed for result in results) == 0


def test_solar_illumination_shadow_cylinder(monkeypatch):
    from tellurion.teach import illumination

    times = Time(["2025-03-20", "2025-03-21", "2025-03-22", "2025-03-23"])
    frame = tell.FrameDescriptor("Earth", "GCRF")
    radius = 6378.1366  # IERS 2010 equatorial radius, in km
    positions = np.array(
        [[7000, 0, 0], [-7000, 0, 0], [-7000, radius + 1, 0], [-7000, radius, 0]]
    )
    state = tell.PositionT(time=times, cartesian=positions * u.km, frame=frame)
    monkeypatch.setattr(
        illumination,
        "body_position",
        lambda body, time: tell.PositionT(
            time=time, cartesian=np.tile([1, 0, 0], (len(time), 1)) * u.km, frame=frame
        ),
    )
    result = teach.solar_illumination(state)
    assert result.colnames == ["time", "along_sun", "cross_sun", "sunlit"]
    assert np.all(result["time"] == times)
    assert u.allclose(result["along_sun"], positions[:, 0] * u.km)
    assert u.allclose(result["cross_sun"], positions[:, 1] * u.km)
    assert result["sunlit"].tolist() == [True, False, True, True]


def test_solar_illumination_phase_and_frames():
    times = Time(["2025-03-20 09:00:00", "2025-03-21 09:00:00"])
    station = tell.Station(tell.lla(38.99 * u.deg, -76.94 * u.deg, 50 * u.m), "UMD")
    gcrf = tell.FrameDescriptor("Earth", "GCRF")
    itrf = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)
    state = tell.PositionT(
        time=times,
        cartesian=np.array([[7000, 1000, 2000], [-5000, 4000, 3000]]) * u.km,
        frame=gcrf,
    )
    result = teach.solar_illumination(state, station)
    station_position = (
        tell.site_state(station, times).transform_to(gcrf).position_vector
    )
    to_station = (station_position - state.position_vector).to_value(u.km)
    sun = teach.body_position("sun", times).position_vector.to_value(u.km)
    cos_angle = np.sum(sun * to_station, axis=1) / (
        np.linalg.norm(sun, axis=1) * np.linalg.norm(to_station, axis=1)
    )
    expected = np.degrees(np.arccos(np.clip(cos_angle, -1, 1))) * u.deg
    assert u.allclose(result["phase_angle"], expected, atol=1e-10 * u.deg)
    transformed = teach.solar_illumination(state.transform_to(itrf), station)
    for column in ("along_sun", "cross_sun", "phase_angle"):
        assert u.allclose(
            transformed[column], result[column], rtol=0, atol=1e-8 * result[column].unit
        )
    assert np.array_equal(transformed["sunlit"], result["sunlit"])
    one = teach.solar_illumination(state[0], station)
    assert len(one) == 1
    assert one["time"][0] == times[0]
    assert u.allclose(one["phase_angle"], result["phase_angle"][:1])
    assert len(teach.solar_illumination(state[0])) == 1
    topocentric = teach.solar_illumination(state.transform_to(station.frame), station)
    assert u.allclose(topocentric["along_sun"], result["along_sun"], atol=1e-8 * u.km)
    assert u.allclose(
        topocentric["phase_angle"], result["phase_angle"], atol=1e-8 * u.deg
    )


def test_solar_illumination_phase_known_angles(monkeypatch):
    from tellurion.teach import illumination

    times = Time(["2025-03-20", "2025-03-21", "2025-03-22"])
    station = tell.Station(tell.lla(0 * u.deg, 0 * u.deg, 0 * u.m), "Origin")
    frame = tell.FrameDescriptor("Earth", "GCRF")
    site = tell.site_state(station, times).transform_to(frame).position_vector
    offsets = np.array([[-1000, 0, 0], [0, -1000, 0], [1000, 0, 0]]) * u.km
    state = tell.PositionT(time=times, cartesian=site + offsets, frame=frame)
    monkeypatch.setattr(
        illumination,
        "body_position",
        lambda body, time: tell.PositionT(
            time=time, cartesian=np.tile([1, 0, 0], (len(time), 1)) * u.km, frame=frame
        ),
    )
    angles = teach.solar_illumination(state, station)["phase_angle"]
    assert u.allclose(angles, [0, 90, 180] * u.deg, atol=1e-10 * u.deg)


def test_solar_illumination_phase_coincident_station():
    time = Time("2025-03-20")
    station = tell.Station(tell.lla(38.99 * u.deg, -76.94 * u.deg, 50 * u.m), "UMD")
    gcrf = tell.FrameDescriptor("Earth", "GCRF")
    site = tell.site_state(station, time).transform_to(gcrf)
    position = site.position_vector
    for state in (
        site,
        tell.PositionT(time=time, cartesian=np.zeros(3) * u.km, frame=station.frame),
    ):
        assert np.isnan(teach.solar_illumination(state, station)["phase_angle"][0])
    nearby = tell.PositionT(
        time=time, cartesian=position + [0.001, 0, 0] * u.m, frame=gcrf
    )
    assert np.isfinite(teach.solar_illumination(nearby, station)["phase_angle"][0])


def test_solar_illumination_docstring_example():
    examples = doctest.DocTestFinder().find(
        teach.solar_illumination, "solar_illumination"
    )
    results = [doctest.DocTestRunner().run(example) for example in examples]
    assert sum(result.attempted for result in results) > 0
    assert sum(result.failed for result in results) == 0
