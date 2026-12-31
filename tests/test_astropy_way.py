"""The Astropy way, plain and bridged with Orekit's data (#224)."""

import subprocess
import sys
import warnings

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import EarthLocation
from astropy.time import Time
from astropy.utils import iers

import tellurion as tell
import tellurion.teach.astropy_way as astropy_way

pytestmark = pytest.mark.requires_orekit_data

KOKEE = tell.Station(tell.lla(22.13 * u.deg, -159.67 * u.deg, 1170 * u.m), "Kokee Park")
GCRF = tell.FrameDescriptor("Earth", "GCRF")
# Days covered by the Earth orientation tables bundled with Astropy, so the
# plain functions run offline; on the daily nodes, and between them
NODES = Time("2020-06-01T00:00:00", scale="utc") + np.arange(3) * u.day
BETWEEN = Time("2020-06-01T03:00:00", scale="utc") + np.arange(0, 3, 0.25) * u.day
# Bridged only: Orekit's data covers these, whatever Astropy has
YEARS = Time(
    [
        "1980-03-01T06:00:00",
        "1995-06-01T00:00:00",
        "2010-01-01T12:34:56",
        "2026-12-23T07:00:00",
    ],
    scale="utc",
)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(iers.conf, "auto_download", False)


def _arcsec(a, b):
    return np.abs((a - b).wrap_at(180 * u.deg)).to(u.arcsec)


def test_importing_doesnt_start_java():
    script = "import jpype, tellurion.teach.astropy_way; print(jpype.isJVMStarted())"
    run = subprocess.run(
        [sys.executable, "-I", "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    assert run.stdout.strip() == "False"


def test_orekit_earth_orientation_is_orekits():
    from tellurion.ork.geog import _eop_history

    table = astropy_way.orekit_earth_orientation()
    history, start, end = _eop_history()
    entries = list(history.getEntries())
    middle = entries[len(entries) // 2]
    row = table[np.flatnonzero(table["MJD"].to_value(u.d) == middle.getMjd())[0]]
    assert row["UT1_UTC"].to_value(u.s) == middle.getUT1MinusUTC()
    assert row["PM_x"].to(u.rad).value == pytest.approx(middle.getX(), rel=1e-12)
    assert row["dY_2000A"].to(u.rad).value == pytest.approx(
        middle.getDy(), rel=1e-12, abs=1e-20
    )
    # Zero before and after Orekit's data, as Orekit takes it
    assert (
        table["MJD"][1].to_value(u.d) < start.mjd < table["MJD"][2].to_value(u.d) + 1e-9
    )
    for name in ("UT1_UTC", "PM_x", "PM_y"):
        assert table[name][0] == table[name][-1] == 0


def test_orekit_iers_gives_orekits_ut1():
    with astropy_way.orekit_iers():
        inside = Time(NODES.isot, scale="utc")
        bridged = (
            inside.ut1.jd1 - inside.utc.jd1 + inside.ut1.jd2 - inside.utc.jd2
        ) * 86400
    np.testing.assert_allclose(bridged, tell.ut1_utc(NODES).to_value(u.s), atol=1e-9)
    # Astropy's own tables again afterwards
    assert (
        iers.earth_orientation_table.get() is not astropy_way.orekit_earth_orientation()
    )


@pytest.mark.parametrize("station", [None, KOKEE])
def test_siderealtime(station):
    # Bridged, equal on the daily nodes, and within the libraries' different
    # interpolation between them (measured 4e-4 arcsec)
    # Locally, Astropy adds the TIO locator s' and polar motion: 1e-5 arcsec
    exact = 1e-6 if station is None else 1e-4
    assert (
        _arcsec(
            astropy_way.siderealtime(NODES, station, bridged=True),
            tell.siderealtime(NODES, station),
        ).max()
        < exact * u.arcsec
    )
    assert (
        _arcsec(
            astropy_way.siderealtime(BETWEEN, station, bridged=True),
            tell.siderealtime(BETWEEN, station),
        ).max()
        < 1e-3 * u.arcsec
    )
    # Astropy's own, from its bundled tables, which for 2020 hold final values
    assert (
        _arcsec(
            astropy_way.siderealtime(BETWEEN, station),
            tell.siderealtime(BETWEEN, station),
        ).max()
        < 1e-2 * u.arcsec
    )


def test_bridged_siderealtime_over_the_years():
    assert (
        _arcsec(
            astropy_way.siderealtime(YEARS, bridged=True), tell.siderealtime(YEARS)
        ).max()
        < 1e-3 * u.arcsec
    )


def test_the_time_is_left_alone():
    time = Time("2020-06-01T00:00:00", scale="utc")
    astropy_way.siderealtime(time, bridged=True)
    astropy_way.site_state(KOKEE, time)
    assert getattr(time, "_delta_ut1_utc", None) is None


def test_station_location():
    plain = astropy_way.station_location(KOKEE)
    bridged = astropy_way.station_location(KOKEE, bridged=True)
    assert plain.lat.to_value(u.deg) == pytest.approx(22.13)
    assert plain.height.to_value(u.m) == pytest.approx(1170)
    # The geoid's height at Kokee Park, and the ellipsoids' difference
    apart = np.linalg.norm(
        [
            (a - b).to_value(u.m)
            for a, b in zip(plain.geocentric, bridged.geocentric, strict=True)
        ]
    )
    assert 10 < apart < 20
    # On the same ellipsoid with the same height, the libraries agree
    same = tell.geodetic_to_earth_fixed(KOKEE.location, earth_model="wgs84")
    assert np.linalg.norm((u.Quantity(plain.geocentric) - same).to_value(u.m)) < 1e-6
    wgs72 = astropy_way.station_location(KOKEE, ellipsoid="WGS72")
    assert 1 < np.linalg.norm((u.Quantity(wgs72.geocentric) - same).to_value(u.m)) < 3
    located = tell.Station(EarthLocation.from_geodetic(-159.67, 22.13, 1170), "GPS")
    assert astropy_way.station_location(located) is located.location


@pytest.mark.parametrize("times", [BETWEEN, YEARS], ids=["2020", "years"])
def test_bridged_site_state(times):
    # Within the libraries' different interpolation of the daily polar
    # motion (measured up to 66 mm, in 1980)
    state = astropy_way.site_state(KOKEE, times, bridged=True)
    assert state.frame == GCRF
    assert state.name == "Kokee Park"
    reference = tell.site_state(KOKEE, times).transform_to(GCRF)
    position = np.linalg.norm(
        (state.position_vector - reference.position_vector).to_value(u.m), axis=-1
    )
    velocity = np.linalg.norm(
        (state.velocity_vector - reference.velocity_vector).to_value(u.m / u.s), axis=-1
    )
    assert position.max() < 0.1
    assert velocity.max() < 1e-4


def test_plain_site_state_differs_by_the_station_position():
    plain = astropy_way.site_state(KOKEE, BETWEEN)
    reference = tell.site_state(KOKEE, BETWEEN).transform_to(GCRF)
    gaps = np.linalg.norm(
        (plain.position_vector - reference.position_vector).to_value(u.m), axis=-1
    )
    a, b = (
        astropy_way.station_location(KOKEE),
        astropy_way.station_location(KOKEE, bridged=True),
    )
    apart = np.linalg.norm(
        [(x - y).to_value(u.m) for x, y in zip(a.geocentric, b.geocentric, strict=True)]
    )
    np.testing.assert_allclose(gaps, apart, atol=0.05)


@pytest.mark.filterwarnings("ignore:.*dubious year")
def test_bridged_warns_outside_orekits_data():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=Warning)
        later = Time("2040-01-01T00:00:00", scale="utc")
    with pytest.warns(
        UserWarning, match="outside Orekit's Earth orientation data"
    ) as caught:
        astropy_way.siderealtime(later, bridged=True)
    (ours,) = [w for w in caught if "Earth orientation" in str(w.message)]
    assert ours.filename == __file__


@pytest.fixture(scope="module")
def pass_states():
    """leo2 through its first pass over Kokee Park, every 20 s, in EME2000.

    January 2026, inside Astropy's bundled Earth orientation tables.
    """
    result = tell.propagate(
        tell.sample_orbit("leo2").pvt(),
        110 * u.min,
        events={"visibility": [KOKEE]},
        mode="ephemeris",
    )
    rise = result.events["visibility"]["Kokee Park"].time[0]
    return result.trajectory.at(rise + np.arange(0, 400, 20) * u.s).states


def _meters(observation, reference):
    """The largest gaps in azimuth, elevation and range, in meters at the
    satellite."""
    a, b = observation.obs, reference.obs
    rng = b["range"].to_value(u.m)
    azim = (a["azim"] - b["azim"] + 180 * u.deg) % (360 * u.deg) - 180 * u.deg
    return (
        (np.abs(azim * np.cos(b["elev"])).to_value(u.rad) * rng).max(),
        (np.abs(a["elev"] - b["elev"]).to_value(u.rad) * rng).max(),
        np.abs(a["range"] - b["range"]).to_value(u.m).max(),
    )


def test_bridged_observation_is_tellurions(pass_states):
    reference = tell.state_to_observation(pass_states, KOKEE)
    bridged = astropy_way.state_to_observation(pass_states, KOKEE, bridged=True)
    assert bridged.stations == {KOKEE.name: KOKEE}
    assert np.all(bridged.time == pass_states.time)
    assert "rangerate" not in bridged.obs.dtype.names
    # Measured 13 mm, from the interpolation of the daily polar motion
    assert max(_meters(bridged, reference)) < 0.05


def test_plain_observation_differs_by_the_station_position(pass_states):
    reference = tell.state_to_observation(pass_states, KOKEE)
    azim, elev, rng = _meters(
        astropy_way.state_to_observation(pass_states, KOKEE), reference
    )
    # The station is 13.8 m away, mostly vertically
    assert azim < 1
    assert 10 < max(elev, rng) < 15


def test_apparent_observation_applies_annual_aberration(pass_states):
    reference = tell.state_to_observation(pass_states, KOKEE)
    apparent = astropy_way.state_to_observation(
        pass_states, KOKEE, bridged=True, apparent=True
    )
    # Up to 20.5 arcsec at the Earth's center, hundreds of meters at the
    # satellite (measured up to 622 m)
    assert 300 < max(_meters(apparent, reference)) < 1000


def test_topocentric_radec(pass_states):
    gcrf = pass_states.transform_to(GCRF)
    site = tell.site_state(KOKEE, pass_states.time).transform_to(GCRF)
    relative = gcrf.position_vector - site.position_vector

    def gap(sky):
        xyz = np.moveaxis(sky.cartesian.xyz, 0, -1)
        return np.linalg.norm((xyz - relative).to_value(u.m), axis=-1).max()

    bridged = astropy_way.topocentric_radec(pass_states, KOKEE, bridged=True)
    assert gap(bridged) < 0.05
    assert bridged.ra.unit.is_equivalent(u.deg)
    assert 10 < gap(astropy_way.topocentric_radec(pass_states, KOKEE)) < 15
    apparent = astropy_way.topocentric_radec(
        pass_states, KOKEE, bridged=True, apparent=True
    )
    assert 300 < gap(apparent) < 1000


def test_observation_needs_a_frame(pass_states):
    untagged = tell.PositionT(
        time=pass_states.time, cartesian=pass_states.position_vector.value
    )
    with pytest.raises(ValueError, match="no frame descriptor"):
        astropy_way.state_to_observation(untagged, KOKEE)


MONTH = Time("2020-06-01T00:00:00", scale="utc") + np.arange(0, 30, 3) * u.day


def _apart(a, b):
    """The largest distance between two sets of positions."""
    gaps = np.linalg.norm(
        (a.position_vector - b.position_vector).to_value(u.km), axis=-1
    )
    return gaps.max() * u.km


def _direction_and_distance(a, b):
    """The largest angle between two sets of positions, seen from the
    Earth's center, and the largest difference in their distances.

    Light time moves a body along the line of sight as well as across it,
    so the two are measured separately.
    """
    a, b = a.position_vector.to_value(u.km), b.position_vector.to_value(u.km)
    ra, rb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    cos = np.clip(np.sum(a * b, axis=-1) / (ra * rb), -1, 1)
    return (np.arccos(cos) * u.rad).to(u.arcsec).max(), np.abs(ra - rb).max() * u.km


def test_orekit_body_position_is_tellurions_sun():
    origin = tell.PositionT(
        time=MONTH,
        cartesian=np.zeros((len(MONTH), 3)) * u.km,
        frame=tell.FrameDescriptor("Sun", "ICRF"),
    )
    sun = astropy_way.orekit_body_position("sun", MONTH)
    assert sun.frame == GCRF
    assert _apart(origin.transform_to(GCRF), sun) < 1 * u.mm
    assert astropy_way.orekit_body_position("Moon", MONTH[0]).position_vector.shape == (
        3,
    )


@pytest.mark.parametrize(
    ("body", "bound"),
    [
        ("sun", 20 * u.km),
        ("moon", 20 * u.km),
        ("mars", 15 * u.arcsec),
        ("uranus", 15 * u.arcsec),
    ],
)
def test_builtin_geometric_body_positions(body, bound):
    # Astropy's built-in analytic ephemeris against DE440, in June 2020:
    # measured 9 km for the Sun and Moon, 5.7 arcsec for Mars, 7.2 for Uranus
    ours = astropy_way.body_position(body, MONTH, apparent=False)
    reference = astropy_way.orekit_body_position(body, MONTH)
    if bound.unit is u.km:
        assert _apart(ours, reference) < bound
    else:
        assert _direction_and_distance(ours, reference)[0] < bound


def test_apparent_sun_has_aberration():
    apparent = astropy_way.body_position("sun", MONTH)
    geometric = astropy_way.body_position("sun", MONTH, apparent=False)
    assert apparent.frame == GCRF
    # Aberration, up to 20.5 arcsec: about 15,000 km at the Sun
    angle, distance = _direction_and_distance(apparent, geometric)
    assert 15 * u.arcsec < angle < 25 * u.arcsec
    assert 10000 * u.km < _apart(apparent, geometric) < 20000 * u.km
    assert distance < 20 * u.km


def test_apparent_moon_light_time_and_aberration_cancel():
    # The Moon moves around the Sun with the Earth: in direction, light time
    # (about 17 km across the line of sight) and aberration (about 16 km
    # back) nearly cancel, to 0.74 arcsec; its distance changes by about
    # 40 km, as the light time moves it along the line of sight
    apparent = astropy_way.body_position("moon", MONTH)
    geometric = astropy_way.body_position("moon", MONTH, apparent=False)
    angle, distance = _direction_and_distance(apparent, geometric)
    assert angle < 2 * u.arcsec
    assert 20 * u.km < distance < 60 * u.km


TEME_FRAME = tell.FrameDescriptor("Earth", "TEME")
ITRF = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)


@pytest.fixture(scope="module")
def teme_states():
    """leo2 over a day, in TEME: 1995, 2010 and 2020."""
    initial = tell.sample_orbit("leo2").pvt()
    states = []
    for date in ("1995-06-01T00:00:00", "2010-01-01T12:00:00", "2020-06-01T00:00:00"):
        moved = tell.PositionVelocityT(
            time=Time(date, scale="utc"),
            cartesian=initial.cartesian,
            frame=initial.frame,
        )
        result = tell.propagate(moved, 1 * u.day, mode="ephemeris")
        times = moved.time + np.arange(0, 1, 1 / 16) * u.day
        states.append(result.trajectory.at(times).states.transform_to(TEME_FRAME))
    return states


def _gaps(a, b):
    position = np.linalg.norm(
        (a.position_vector - b.position_vector).to_value(u.m), axis=-1
    )
    velocity = np.linalg.norm(
        (a.velocity_vector - b.velocity_vector).to_value(u.m / u.s), axis=-1
    )
    return position.max(), velocity.max()


@pytest.mark.parametrize("target", [GCRF, ITRF], ids=["GCRF", "ITRF"])
@pytest.mark.parametrize("bridged", [False, True], ids=["plain", "bridged"])
def test_transform_teme(teme_states, target, bridged):
    # The older precession-nutation models' error: measured 0.5-1.1 m
    for states in teme_states:
        states.name = "leo2"
        ours = astropy_way.transform_teme(states, target.axes, bridged=bridged)
        assert ours.frame == target
        assert ours.name == "leo2"
        position, velocity = _gaps(ours, states.transform_to(target))
        assert 0.1 < position < 2
        assert velocity < 2e-3


def test_the_teme_definitions_differ_by_the_older_models():
    # Rebuild both from ERFA's models: Orekit's, IAU 1976/1980 and the
    # equation of the equinoxes; Astropy's, GMST82 from the pseudo-fixed
    # frame, and IAU 2006/2000A
    import erfa

    def r3(angle):
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])

    time = Time("2020-06-01T00:00:00", scale="utc")
    tt, ut1 = time.tt, time.ut1
    astropy_teme = (
        r3(-erfa.gmst82(ut1.jd1, ut1.jd2))
        @ r3(erfa.era00(ut1.jd1, ut1.jd2))
        @ erfa.c2i06a(tt.jd1, tt.jd2)
    )
    orekit_teme = (
        r3(erfa.eqeq94(tt.jd1, tt.jd2))
        @ erfa.nutm80(tt.jd1, tt.jd2)
        @ erfa.pmat76(tt.jd1, tt.jd2)
        @ erfa.bp00(tt.jd1, tt.jd2)[0]
    )
    position = [7000.0, 1000.0, 500.0] * u.km
    from tellurion.core import pvhelper

    state = tell.PositionT(
        time=time, cartesian=pvhelper._cartesianpv((position,), None), frame=TEME_FRAME
    )
    # GCRF positions of the same TEME vector, by each definition
    by_astropy = astropy_teme.T @ position.to_value(u.m)
    by_orekit = orekit_teme.T @ position.to_value(u.m)
    assert np.linalg.norm(by_astropy - by_orekit) > 0.5
    np.testing.assert_allclose(
        astropy_way.transform_teme(state).position_vector.to_value(u.m),
        by_astropy,
        atol=0.01,
    )
    np.testing.assert_allclose(
        state.transform_to(GCRF).position_vector.to_value(u.m), by_orekit, atol=0.01
    )


def test_transform_teme_needs_teme(pass_states):
    with pytest.raises(ValueError, match="TEME frame"):
        astropy_way.transform_teme(pass_states)
    with pytest.raises(ValueError, match="'GCRF' or 'ITRF'"):
        astropy_way.transform_teme(pass_states.transform_to(TEME_FRAME), "EME2000")


def test_leap_second_tables_agree_from_1961():
    table = astropy_way.leap_seconds()
    assert set(table.colnames) == {"date", "astropy", "orekit", "agree"}
    modern = table["date"] >= Time("1961-01-01", scale="utc")
    assert np.all(table["agree"][modern])
    # Orekit's table starts in 1961, and takes TAI - UTC as 0 before it;
    # ERFA's starts in 1960, at about 1 s
    early = table[~modern]
    assert len(early) == 1
    assert early["orekit"][0] == 0 * u.s
    assert 0.9 * u.s < early["astropy"][0] < 1.5 * u.s
    last = table[np.argmax(table["date"].jd)]
    assert last["date"].iso.startswith("2017-01-01")
    assert last["astropy"] == last["orekit"] == 37 * u.s
    assert table.meta["expires"] > Time("2017-01-01", scale="utc")


@pytest.mark.parametrize(
    "isot",
    [
        "1965-03-01T06:00:00",
        "1999-01-01T00:00:00",
        "2016-12-31T23:59:60.5",
        "2026-01-01T09:30:00",
    ],
)
def test_a_utc_time_is_the_same_tai_instant_in_both(isot):
    from org.orekit.time import TimeScalesFactory

    from tellurion.ork.convert import _abstime_to_okad

    time = Time(isot, scale="utc")
    tai = _abstime_to_okad(time).getComponents(TimeScalesFactory.getTAI())
    day, clock = tai.getDate(), tai.getTime()
    orekit_tai = Time(
        {
            "year": day.getYear(),
            "month": day.getMonth(),
            "day": day.getDay(),
            "hour": clock.getHour(),
            "minute": clock.getMinute(),
            "second": clock.getSecond(),
        },
        format="ymdhms",
        scale="tai",
    )
    assert abs((orekit_tai - time.tai).to_value(u.s)) < 1e-6
