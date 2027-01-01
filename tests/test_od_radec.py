"""Right ascension and declination in orbit determination (#38)."""

import pickle

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell
from tellurion import od
from tellurion.teach import astropy_way

pytestmark = pytest.mark.requires_orekit_data

MAUI = tell.Station(tell.lla(20.7 * u.deg, -156.3 * u.deg, 3 * u.km), "Maui")
DIEGO = tell.Station(tell.lla(-7.3 * u.deg, 72.4 * u.deg, 0 * u.km), "Diego Garcia")
TIMES = tell.abstime("2026-01-01T09:38:30") + [0, 30] * u.s
RADEC = {"rtasc": [350, 370] * u.deg, "decl": [-60, 60] * u.deg}
GCRF = tell.FrameDescriptor("Earth", "GCRF")


def test_values_and_uncertainties():
    optical = od.Measurements(TIMES, MAUI, **RADEC, sigma={"radec": 2 * u.arcsec})
    assert optical.obs.dtype.names == ("rtasc", "decl")
    np.testing.assert_allclose(optical.obs["rtasc"].to_value(u.deg), [350, 10])
    np.testing.assert_allclose(optical.sigma["decl"].to_value(u.arcsec), 2)
    # Right ascension is 1/cos(60 deg) less certain
    np.testing.assert_allclose(optical.sigma["rtasc"].to_value(u.arcsec), 4)
    table = optical.ephemeris()
    assert table.meta["frame"] == GCRF
    assert {"rtasc", "rtasc_sigma", "decl", "decl_sigma"} <= set(table.colnames)
    assert "rtasc and decl in GCRF" in repr(optical)
    assert od.Measurements(TIMES, MAUI, **RADEC).sigma is None


@pytest.mark.parametrize(
    ("frame", "axes"),
    [
        (None, "GCRF"),
        ("icrs", "GCRF"),
        ("J2000", "EME2000"),
        ("TEME", "TEME"),
        (tell.FrameDescriptor("Earth", "TOD"), "TOD"),
    ],
)
def test_frame(frame, axes):
    optical = od.Measurements(TIMES, MAUI, **RADEC, frame=frame)
    assert optical.frame == tell.FrameDescriptor("Earth", axes)
    assert optical[0].frame == optical.frame
    assert pickle.loads(pickle.dumps(optical)) == optical


def test_frames_when_joining():
    optical = od.Measurements(TIMES, MAUI, **RADEC)
    ranging = od.Measurements(TIMES + 1 * u.min, MAUI, range=1000 * u.km)
    assert ranging.frame is None
    for both in (optical + ranging, ranging + optical):
        assert both.frame == GCRF
        # Without its right ascension, there is no frame
        assert both[2:].frame is None
    of_date = od.Measurements(TIMES, MAUI, **RADEC, frame="TOD")
    assert of_date != optical
    with pytest.raises(ValueError, match="different frames, GCRF and TOD"):
        optical + of_date


@pytest.mark.parametrize(
    ("given", "message"),
    [
        ({"rtasc": 1 * u.deg}, "rtasc and decl must be given together"),
        ({"rtasc": 1 * u.deg, "decl": 91 * u.deg}, "decl must be between"),
        ({**RADEC, "frame": "ITRF"}, "frame must be 'GCRF'"),
        ({**RADEC, "frame": MAUI.frame}, "frame must be 'GCRF'"),
        ({"range": 1 * u.km, "frame": "GCRF"}, "only for rtasc and decl"),
        ({**RADEC, "sigma": {"angles": 1}}, "which was not measured"),
        ({**RADEC, "sigma": {"radec": 1, "decl": 1}}, "'radec', or for"),
    ],
)
def test_errors(given, message):
    with pytest.raises(ValueError, match=message):
        od.Measurements(TIMES, MAUI, **given)


def test_simulated_directions_agree_with_astropy():
    """From the station at reception to the satellite when the signal left it."""
    orbit = tell.sample_orbit("leo2")
    exact = od.simulate(
        orbit, MAUI, 20 * u.min, sigma={"radec": 1e-6 * u.arcsec, "range": 1 * u.mm}
    )
    light_time = (exact.obs["range"] / (299792.458 * u.km / u.s)).to(u.s)
    left = (exact.time - orbit.time).to(u.s) - light_time
    satellite = tell.propagate(orbit, left, include_init=False, output="pvt").pvt()
    satellite = satellite.transform_to(GCRF).position_vector
    location = astropy_way.station_location(MAUI, bridged=True)
    with astropy_way._bridge(True):
        station = location.get_gcrs_posvel(exact.time)[0].xyz.T
    toward = (satellite - station).to_value(u.km)
    toward /= np.linalg.norm(toward, axis=1)[:, None]
    ra, dec = (exact.obs[name].to_value(u.rad) for name in ("rtasc", "decl"))
    measured = np.stack(
        [np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=1
    )
    off = np.linalg.norm(np.cross(toward, measured), axis=1) * u.rad
    assert np.all(off < 0.05 * u.arcsec)


def test_errors_near_a_celestial_pole_are_small_on_the_sky():
    """At the pole, right ascension can be anything."""
    far_north = tell.Station(tell.lla(89.95 * u.deg, 0 * u.deg, 0 * u.km), "North")
    orbit = tell.kepler(
        {
            "altper": 800 * u.km,
            "ecc": 0.001,
            "inc": 90 * u.deg,
            "raan": 0 * u.deg,
            "argper": 0 * u.deg,
            "ta": 60 * u.deg,
        },
        TIMES[0],
    )
    options = {"step": 5 * u.s, "seed": 1}
    exact, noisy = (
        od.simulate(orbit, far_north, 15 * u.min, sigma={"radec": error}, **options)
        for error in (1e-6 * u.arcsec, 1 * u.deg)
    )
    assert np.max(exact.obs["decl"]) > 88 * u.deg
    (ra1, dec1), (ra2, dec2) = (
        (m.obs["rtasc"].to_value(u.rad), m.obs["decl"].to_value(u.rad))
        for m in (exact, noisy)
    )
    cosine = np.sin(dec1) * np.sin(dec2) + np.cos(dec1) * np.cos(dec2) * np.cos(
        ra1 - ra2
    )
    assert np.all(np.degrees(np.arccos(np.clip(cosine, -1, 1))) < 6)


@pytest.mark.parametrize("frame", ["GCRF", "TEME"])
def test_fit(frame):
    orbit = tell.sample_orbit("geo1")
    optical = od.simulate(
        orbit, DIEGO, 8 * u.hour, step=20 * u.min, sigma={"radec": 1 * u.arcsec}, seed=2
    )
    if frame != "GCRF":
        # The same directions, as a position far away along each
        far = tell.pvtcart(
            np.stack(
                [
                    np.cos(optical.obs["decl"]) * np.cos(optical.obs["rtasc"]),
                    np.cos(optical.obs["decl"]) * np.sin(optical.obs["rtasc"]),
                    np.sin(optical.obs["decl"]),
                ],
                axis=1,
            ).value
            * u.km,
            optical.time,
            frame=GCRF,
        ).transform_to(tell.FrameDescriptor("Earth", frame))
        x, y, z = far.position_vector.to_value(u.km).T
        optical = od.Measurements(
            optical.time,
            DIEGO,
            rtasc=np.arctan2(y, x) * u.rad,
            decl=np.arcsin(z) * u.rad,
            sigma={"radec": 1 * u.arcsec},
            frame=frame,
        )
    fit = od.fit(optical, od.gooding(optical))
    assert 0.6 < fit.rms < 1.4
    assert fit.residuals.dtype.names == ("rtasc", "decl")
    assert np.all(np.abs(fit.residuals["rtasc"]) < 6 * u.arcsec)
    true = tell.propagate(orbit, fit.state.time, output="pvt").pvt()
    error = np.linalg.norm(fit.state.position_vector - true.position_vector)
    assert error < 5 * np.linalg.norm(fit.sigma["position"])
