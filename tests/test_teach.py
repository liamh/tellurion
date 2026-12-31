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
