"""Corrections to measurements, and rejecting bad ones."""

import astropy.units as u
import erfa
import numpy as np
import pytest
from astropy import constants
from astropy.coordinates import get_body_barycentric_posvel

import tellurion as tell
from tellurion import od

TRUTH = tell.sample_orbit("leo2")
SEA = tell.Station(tell.lla(-7.3 * u.deg, 72.4 * u.deg, 0 * u.km), "Diego Garcia")
MOUNTAIN = tell.Station(tell.lla(20.7 * u.deg, -156.3 * u.deg, 3 * u.km), "Maui")
STATIONS = [SEA, MOUNTAIN]
SIGMA = {
    "angles": 20 * u.arcsec,
    "radec": 1 * u.arcsec,
    "range": 5 * u.m,
    "rangerate": 1 * u.cm / u.s,
}
TINY = {
    "angles": 1e-7 * u.arcsec,
    "radec": 1e-7 * u.arcsec,
    "range": 1 * u.nm,
    "rangerate": 1 * u.nm / u.s,
}
ALL = ("troposphere", "refraction", "aberration")


def _simulate(stations=STATIONS, sigma=SIGMA, corrections=None, **kwargs):
    kwargs = {"duration": 12 * u.hour, "step": 60 * u.s, "seed": 1} | kwargs
    return od.simulate(TRUTH, stations, sigma=sigma, corrections=corrections, **kwargs)


def _effect(station, correction, **kwargs):
    """The measurements without the effect, and what it adds to them."""
    plain = _simulate(station, TINY, **kwargs)
    real = _simulate(station, TINY, correction, **kwargs)
    return plain, {
        name: real.obs[name] - plain.obs[name] for name in plain.obs.dtype.names
    }


def _error(fit):
    return np.linalg.norm(fit.state.position_vector - TRUTH.pvt().position_vector)


@pytest.fixture(scope="module")
def real():
    return _simulate(corrections=ALL)


def test_troposphere_delay():
    plain, effect = _effect(SEA, "troposphere", step=10 * u.s, duration=3 * u.hour)
    elev = plain.obs["elev"]
    # Straight up, Saastamoinen's formula gives 2.277 mm for each hPa of
    # pressure, 2.31 m at sea level, and about 0.1 m more for water vapor.
    # Along a slant, a flat atmosphere is longer by 1/sin(elevation)
    high = elev > 20 * u.deg
    zenith = (effect["range"] * np.sin(elev))[high]
    assert np.all((zenith > 2.3 * u.m) & (zenith < 2.5 * u.m))
    # Range rate has the rate of change of the delay
    seconds = (plain.time - plain.time[0]).to(u.s)
    one_pass = seconds < seconds[0] + 30 * u.min
    rate = np.gradient(effect["range"][one_pass], seconds[one_pass])
    difference = (effect["rangerate"][one_pass] - rate)[1:-1]
    assert np.all(np.abs(difference) < 0.1 * np.max(np.abs(rate)))
    for name in ("azim", "elev", "rtasc", "decl"):
        assert np.all(np.abs(effect[name]) < 1e-3 * u.arcsec)


def test_troposphere_is_thinner_on_a_mountain():
    for station, low, high in ((SEA, 2.3, 2.5), (MOUNTAIN, 1.5, 1.8)):
        plain, effect = _effect(station, "troposphere")
        up = plain.obs["elev"] > 20 * u.deg
        zenith = (effect["range"] * np.sin(plain.obs["elev"]))[up].to_value(u.m)
        assert np.all((zenith > low) & (zenith < high))


@pytest.mark.parametrize(
    "station, pressure, temperature", [(SEA, 1013.25, 15.0), (MOUNTAIN, 701.1, -4.5)]
)
def test_refraction_agrees_with_erfa(station, pressure, temperature):
    """ERFA has a different model, as accurate in visible light."""
    plain, effect = _effect(station, "refraction")
    seen = plain.obs["elev"] + effect["elev"]
    a, b = erfa.refco(pressure, temperature, 0.0, 0.55)
    tangent = np.tan(90 * u.deg - seen).value
    expected = (a * tangent + b * tangent**3) * u.rad
    assert np.all(np.abs(effect["elev"] / expected - 1) < 0.1)
    for name in ("azim", "range", "rangerate", "rtasc", "decl"):
        assert np.all(np.abs(effect[name].value) < 1e-9)


def test_aberration_is_the_direction_in_the_solar_system():
    """Without the Earth's motion, the light goes straight.

    Seen from the solar system's barycenter, it leaves the satellite when the
    Earth was elsewhere, and its direction among the stars is from there.
    """
    plain, effect = _effect(MOUNTAIN, "aberration")
    ranges = plain.obs["range"]
    _, velocity = get_body_barycentric_posvel("earth", plain.time)

    def vectors(rtasc, decl):
        return np.stack(
            [
                np.cos(decl) * np.cos(rtasc),
                np.cos(decl) * np.sin(rtasc),
                np.sin(decl),
            ],
            axis=-1,
        )

    rtasc, decl = plain.obs["rtasc"], plain.obs["decl"]
    path = ranges[:, np.newaxis] * vectors(rtasc, decl)
    path = path - velocity.xyz.T * (ranges / constants.c)[:, np.newaxis]
    expected = path / np.linalg.norm(path, axis=1)[:, np.newaxis]
    found = vectors(rtasc + effect["rtasc"], decl + effect["decl"])
    off = np.linalg.norm((found - expected).to_value(u.one), axis=1) * u.rad
    assert np.all(off < 0.001 * u.arcsec)
    size = np.linalg.norm((found - vectors(rtasc, decl)).value, axis=1) * u.rad
    assert 5 * u.arcsec < np.max(size) < 21 * u.arcsec


@pytest.mark.parametrize("frame", ["EME2000", "TEME", "TOD", "MOD"])
def test_aberration_in_other_frames(frame):
    """The same directions, in another frame's axes, give the same orbit."""
    gcrf = _simulate(MOUNTAIN, {"radec": 1e-4 * u.arcsec}, "aberration")
    assert od.fit(gcrf, TRUTH, corrections="aberration").rms < 1.3
    from org.hipparchus.geometry.euclidean.threed import Vector3D

    from tellurion.ork import convert
    from tellurion.ork.frame import resolve_orekit_frame

    axes = od.Measurements(
        gcrf.time, MOUNTAIN, rtasc=0 * u.deg, decl=0 * u.deg, frame=frame
    ).frame
    turned = [
        resolve_orekit_frame(gcrf.frame)
        .getStaticTransformTo(resolve_orekit_frame(axes), date)
        .transformVector(Vector3D(float(ra), float(dec)))
        for date, ra, dec in zip(
            convert._abstime_to_okad(gcrf.time),
            gcrf.obs["rtasc"].to_value(u.rad),
            gcrf.obs["decl"].to_value(u.rad),
            strict=True,
        )
    ]
    other = od.Measurements(
        gcrf.time,
        MOUNTAIN,
        rtasc=[float(vector.getAlpha()) for vector in turned] * u.rad,
        decl=[float(vector.getDelta()) for vector in turned] * u.rad,
        sigma={"radec": 1e-4 * u.arcsec},
        frame=frame,
    )
    assert od.fit(other, TRUTH, corrections="aberration").rms < 1.3


def test_fit_allows_for_the_effects(real):
    fit = od.fit(real, TRUTH, corrections=ALL)
    assert 0.8 < fit.rms < 1.2
    assert _error(fit) < 4 * np.linalg.norm(fit.sigma["position"])
    for left_out in ALL:
        rest = [name for name in ALL if name != left_out]
        assert od.fit(real, TRUTH, corrections=rest).rms > 1.1 * fit.rms


def test_one_correction_as_a_string():
    assert _simulate(corrections="refraction") == _simulate(corrections=["refraction"])


def test_correction_errors(real):
    with pytest.raises(ValueError, match="'ionosphere' is not a correction"):
        od.fit(real, TRUTH, corrections="ionosphere")
    with pytest.raises(ValueError, match="'refraction' correction is for azimuth"):
        _simulate(sigma={"range": 5 * u.m}, corrections="refraction")
    angles = _simulate(sigma={"angles": 20 * u.arcsec})
    with pytest.raises(ValueError, match="'troposphere' correction is for range"):
        od.fit(angles, TRUTH, corrections=["refraction", "troposphere"])


def _spoil(measurements, rows, **errors):
    """The same measurements, with errors added to some rows."""
    obs = {name: measurements.obs[name] for name in measurements.obs.dtype.names}
    for name, error in errors.items():
        obs[name][rows] += error
    return od.Measurements(
        measurements.time,
        [measurements.stations[name] for name in measurements.station],
        sigma={
            name: measurements.sigma[name] for name in measurements.sigma.dtype.names
        },
        **obs,
    )


@pytest.fixture(scope="module")
def clean():
    return _simulate(sigma={"angles": 20 * u.arcsec, "rangerate": 1 * u.cm / u.s})


def test_rejected_measurements_do_not_count(clean):
    rows = [3, 11, 20]
    bad = _spoil(clean, rows, elev=[0.1, -3, 20] * u.deg)
    bad = _spoil(bad, [7], rangerate=-1 * u.m / u.s)
    fit = od.fit(bad, TRUTH, reject=5)
    assert np.flatnonzero(fit.rejected["elev"]).tolist() == rows
    # The two angles go together, and the range rate stays
    assert np.array_equal(fit.rejected["azim"], fit.rejected["elev"])
    assert np.flatnonzero(fit.rejected["rangerate"]).tolist() == [7]
    assert 0.8 < fit.rms < 1.2
    assert _error(fit) < 4 * np.linalg.norm(fit.sigma["position"])
    assert "4 measurements rejected" in repr(fit)
    assert len(fit.measurements) == len(clean)
    assert abs(fit.residuals["elev"][20] - 20 * u.deg) < 0.1 * u.deg
    # Without reject, they spoil the fit
    spoiled = od.fit(bad, TRUTH)
    assert spoiled.rms > 100
    assert not spoiled.rejected["elev"].any()
    assert "rejected" not in repr(spoiled)


def test_reject_is_the_same_as_leaving_out(clean):
    bad = _spoil(clean, [5], azim=1 * u.deg, rangerate=1 * u.km / u.s)
    fit = od.fit(bad, TRUTH, reject=5)
    others = od.fit(clean[np.arange(len(clean)) != 5], TRUTH)
    assert np.linalg.norm(
        fit.state.position_vector - others.state.position_vector
    ) < 0.01 * np.linalg.norm(others.sigma["position"])
    np.testing.assert_allclose(fit.covariance, others.covariance, rtol=1e-3)
    assert fit.rms == pytest.approx(others.rms, rel=1e-3)


def test_good_measurements_are_kept(clean):
    fit = od.fit(clean, TRUTH, reject=5)
    assert not any(fit.rejected[name].any() for name in fit.rejected.dtype.names)
    plain = od.fit(clean, TRUTH)
    assert np.array_equal(fit.state.position_vector, plain.state.position_vector)


def test_missing_measurements_are_not_rejected(clean):
    mixed = clean[::2] + _simulate(MOUNTAIN, {"range": 5 * u.m}, duration=3 * u.hour)
    fit = od.fit(mixed, TRUTH, reject=5)
    assert not fit.rejected["range"].any()
    assert not fit.rejected["elev"].any()


def test_reject_with_the_wrong_forces_keeps_most_measurements():
    """Every residual is large, and none of the measurements is bad."""
    tracking = _simulate(
        sigma={"angles": 20 * u.arcsec}, forceenv=tell.setgravity(8, 8)
    )
    fit = od.fit(tracking, TRUTH, reject=5)
    assert fit.rms > 5
    assert np.mean(fit.rejected["elev"]) < 0.2


@pytest.mark.parametrize("reject", [0, 0.5, np.inf, np.nan, [5], "many"])
def test_reject_must_be_a_number_of_uncertainties(clean, reject):
    with pytest.raises(ValueError, match="reject must be a number"):
        od.fit(clean, TRUTH, reject=reject)
