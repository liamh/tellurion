"""Measurements with two stations, for orbit determination."""

import pickle

import astropy.units as u
import numpy as np
import pytest
from astropy import constants

import tellurion as tell
from tellurion import od
from tellurion.core.frame import FrameKind

ORBIT = tell.sample_orbit("leo2")
STATE = ORBIT.pvt()
GRAVITY = tell.setgravity(8, 8)
MAUI = tell.Station(tell.lla(20.7 * u.deg, -156.3 * u.deg, 3 * u.km), "Maui")
KAUAI = tell.Station(tell.lla(22.1 * u.deg, -159.7 * u.deg, 0.1 * u.km), "Kauai")
ITRF = tell.FrameDescriptor("Earth", "ITRF", FrameKind.BODY_FIXED)
LIGHT = constants.c.value
L_BAND = 1.5 * u.GHz
TIMES = tell.abstime("2026-01-01T10:00:00") + [0, 1] * u.min
SIGMA = {
    "turnaround_range": 10 * u.m,
    "bistatic_range": 10 * u.m,
    "bistatic_rangerate": 1 * u.cm / u.s,
    "tdoa": 30 * u.ns,
    "fdoa": 0.1 * u.Hz,
}


def _simulate(duration=6 * u.hour, sigma=SIGMA, **kwargs):
    options = {"second_station": KAUAI, "forceenv": GRAVITY, "seed": 1}
    if "fdoa" in sigma:
        options["transmit_freq"] = L_BAND
    return od.simulate(ORBIT, MAUI, duration, sigma=sigma, **(options | kwargs))


@pytest.fixture(scope="module")
def tracking():
    return _simulate()


@pytest.fixture(scope="module")
def dense():
    """Almost without errors, every second of a pass, in two-body motion."""
    exact = {
        name: 1e-9 * u.m / (u.s if name.endswith("rate") else 1)
        for name in ("range", "rangerate", *list(SIGMA)[:3])
    }
    exact |= {"tdoa": 1e-18 * u.s, "fdoa": 1e-9 * u.Hz}
    return _simulate(16 * u.min, exact, step=1 * u.s, forceenv=None)


def _satellite(times):
    """Its position in meters, in two-body motion."""
    states = tell.propagate(ORBIT, times, include_init=False, output="pvt").pvt()
    return states.position_vector.to_value(u.m)


def _place(station, times):
    """A station's position in meters, in the same axes as the satellite's."""
    above = tell.observation_to_position(
        od.Measurements(
            times[0], station, azim=0 * u.deg, elev=90 * u.deg, range=1 * u.mm
        )
    )
    fixed = above.transform_to(ITRF).position_vector[0]
    fixed = np.broadcast_to(fixed, (len(times), 3), subok=True)
    return (
        tell.pvtcart((fixed, np.zeros((len(times), 3)) * u.km / u.s), times, frame=ITRF)
        .transform_to(STATE.frame)
        .position_vector.to_value(u.m)
    )


def _leg(known, other, start, sign):
    """The time of a signal between a place now and another, moving, later or before."""
    delay = np.zeros(len(known))
    for _ in range(5):
        there = other(start + sign * delay * u.s)
        delay = np.linalg.norm(there - known, axis=1) / LIGHT
    return delay


def test_signal_paths(dense):
    """From the geometry, with each leg at the speed of light."""
    rows = slice(20, None, 60)
    received = dense.time[rows]

    def maui(times):
        return _place(MAUI, times)

    def kauai(times):
        return _place(KAUAI, times)

    down = _leg(maui(received), _satellite, received, -1)
    relayed = received - down * u.s
    satellite = _satellite(relayed)
    up = _leg(satellite, kauai, relayed, -1)
    np.testing.assert_allclose(
        dense.obs["bistatic_range"][rows].to_value(u.m), (down + up) * LIGHT, atol=0.02
    )
    arrival = _leg(satellite, kauai, relayed, 1)
    np.testing.assert_allclose(
        dense.obs["tdoa"][rows].to_value(u.ns), (down - arrival) * 1e9, atol=0.05
    )
    turned = relayed - up * u.s
    first_down = _leg(kauai(turned), _satellite, turned, -1)
    first_relayed = turned - first_down * u.s
    first_up = _leg(_satellite(first_relayed), maui, first_relayed, -1)
    np.testing.assert_allclose(
        dense.obs["turnaround_range"][rows].to_value(u.m),
        (down + up + first_down + first_up) * LIGHT / 2,
        atol=0.02,
    )


def _slope(values):
    """Derivative by time, to fourth order, without two rows at each end."""
    return (values[:-4] - 8 * values[1:-3] + 8 * values[3:-1] - values[4:]) / 12


def test_bistatic_doppler_shift(dense):
    """The frequency ratio is how fast the time of sending goes by, as received."""
    slope = _slope(dense.obs["bistatic_range"].to_value(u.m))
    shifted = od.Measurements(
        dense.time[2:-2],
        MAUI,
        second_station=KAUAI,
        bistatic_rangerate=-slope / LIGHT * L_BAND,
        transmit_freq=L_BAND,
        sigma={"bistatic_rangerate": 1 * u.Hz},
    )
    assert shifted.transmit_freq is None
    total = dense.obs["bistatic_rangerate"][2:-2].to_value(u.m / u.s)
    found = shifted.obs["bistatic_rangerate"].to_value(u.m / u.s)
    # The conversion takes each way to have half of the rate, when they differ
    down = dense.obs["rangerate"][2:-2].to_value(u.m / u.s)
    unequal = total * (total - 2 * down) / (2 * LIGHT)
    assert 0.02 < np.max(np.abs(unequal)) < 0.1
    np.testing.assert_allclose(found - unequal, total, atol=0.015)
    one_hertz = (constants.c / L_BAND).to_value(u.m / (u.s * u.Hz))
    sigma = shifted.sigma["bistatic_rangerate"].to_value(u.m / u.s)
    np.testing.assert_allclose(sigma, one_hertz)


def test_fdoa_is_the_rate_of_change_of_tdoa(dense):
    """Both stations receive the same signal, more stretched at one of them."""
    slope = _slope(dense.obs["tdoa"].to_value(u.s))
    difference = dense.obs["fdoa"][2:-2] + slope * L_BAND
    assert np.max(np.abs(dense.obs["fdoa"])) > 1 * u.kHz
    # Orekit leaves out terms of the speed squared, over the speed of light squared
    assert np.max(np.abs(difference)) < 0.3 * u.Hz


def test_signs(dense):
    """Arriving at the first station, minus arriving at the second."""
    other = od.simulate(
        ORBIT, KAUAI, 16 * u.min, step=1 * u.s, sigma={"range": 1 * u.nm}
    )
    _, first, second = np.intersect1d(
        dense.time.unix, other.time.unix, return_indices=True
    )
    farther = (dense.obs["range"][first] - other.obs["range"][second]).to(u.m)
    tdoa = dense.obs["tdoa"][first]
    clear = np.abs(farther) > 1 * u.km
    assert np.all(np.sign(farther[clear]) == np.sign(tdoa[clear]))
    total = dense.obs["range"][first] + other.obs["range"][second]
    for name in ("bistatic_range", "turnaround_range"):
        np.testing.assert_allclose(
            dense.obs[name][first].to_value(u.km), total.to_value(u.km), atol=0.5
        )


def test_troposphere_delays_each_station():
    sigma = {name: value * 1e-9 for name, value in SIGMA.items()}
    plain, delayed = (
        _simulate(corrections=c, sigma=sigma) for c in (None, "troposphere")
    )
    added = {name: (delayed.obs[name] - plain.obs[name]).si.value for name in SIGMA}
    alone = {}
    for station in (MAUI, KAUAI):
        plain, delayed = (
            od.simulate(
                ORBIT,
                station,
                6 * u.hour,
                sigma={"range": 1 * u.nm},
                forceenv=GRAVITY,
                corrections=corrections,
            )
            for corrections in (None, "troposphere")
        )
        delay = (delayed.obs["range"] - plain.obs["range"]).to_value(u.m)
        alone[station.name] = dict(zip(plain.time.isot, delay, strict=True))
    times = _simulate().time.isot
    maui, kauai = (np.array([alone[n][t] for t in times]) for n in ("Maui", "Kauai"))
    assert np.max(maui) > 3
    for name in ("turnaround_range", "bistatic_range"):
        np.testing.assert_allclose(added[name], maui + kauai, rtol=2e-3)
    np.testing.assert_allclose(added["tdoa"] * LIGHT, maui - kauai, atol=0.02)
    assert 0.01 < np.max(np.abs(added["bistatic_rangerate"])) < 1
    # Orekit has no model for it
    np.testing.assert_allclose(added["fdoa"], 0, atol=1e-6)


@pytest.mark.parametrize("name", SIGMA)
def test_fit_with_each(name):
    """With a radar's range for three dimensions, each fits the true orbit."""
    tracking = _simulate(sigma={name: SIGMA[name], "range": 10 * u.m})
    fit = od.fit(tracking, ORBIT, forceenv=GRAVITY)
    assert 0.7 < fit.rms < 1.3
    error = np.linalg.norm(fit.state.position_vector - STATE.position_vector)
    assert error < 4 * np.linalg.norm(fit.sigma["position"])


def test_fit_and_filter_all(tracking):
    fit = od.fit(tracking, ORBIT, forceenv=GRAVITY)
    assert 0.8 < fit.rms < 1.2
    assert fit.residuals["tdoa"].unit == u.ns
    table = fit.ephemeris()
    assert set(table["second_station"]) == {"Kauai"}
    start = {"position": 10 * u.km, "velocity": 10 * u.m / u.s}
    filtered = od.kalman(tracking, ORBIT, sigma=start, forceenv=GRAVITY)
    assert 0.8 < filtered.rms < 1.2
    last = fit.covariance.propagate(tracking.time[-1], forceenv=GRAVITY)
    difference = np.linalg.norm(
        filtered.state.position_vector - last.state.position_vector
    )
    assert difference < 0.2 * np.linalg.norm(last.sigma["position"])


def test_with_other_measurements(tracking):
    """Only the rows that need a second station or a frequency have one."""
    radar = od.simulate(
        ORBIT,
        [MAUI, KAUAI],
        6 * u.hour,
        sigma={"angles": 20 * u.arcsec, "range": 10 * u.m},
        forceenv=GRAVITY,
        seed=2,
    )
    both = tracking + radar
    assert set(both.stations) == {"Maui", "Kauai"}
    assert np.sum(both.second_station == "Kauai") == len(tracking)
    assert np.sum(~both.transmit_freq.mask) == len(tracking)
    assert both[both.second_station != ""] == tracking
    back = both[both.second_station == ""]
    assert back == radar
    assert back.transmit_freq is None
    assert "second_station" not in back.ephemeris().colnames
    assert "second_station" in both.ephemeris().colnames
    assert 0.8 < od.fit(both, ORBIT, forceenv=GRAVITY).rms < 1.2


def test_a_frequency_for_each_row():
    pair = od.Measurements(
        TIMES,
        MAUI,
        second_station=[KAUAI, KAUAI],
        range=[np.nan, 900] * u.km,
        fdoa=[1, np.nan] * u.kHz,
        transmit_freq=[1, 2] * u.GHz,
    )
    assert pair.second_station.tolist() == ["Kauai", ""]
    assert pair.transmit_freq[0] == 1 * u.GHz
    assert pair.transmit_freq.mask.tolist() == [False, True]
    assert pair != od.Measurements(
        TIMES,
        MAUI,
        second_station=KAUAI,
        range=[np.nan, 900] * u.km,
        fdoa=[1, np.nan] * u.kHz,
        transmit_freq=3 * u.GHz,
    )


def test_position_from_a_bistatic_radar():
    """The second station makes no sighting of its own."""
    radar = _simulate(sigma={"angles": 1 * u.arcsec, "range": 1 * u.m, **SIGMA})
    assert len(tell.observation_to_position(radar)) == len(radar)


def test_pickle_and_hdf5(tracking, tmp_path):
    bare = od.Measurements(TIMES, MAUI, second_station=KAUAI, tdoa=[1, -2] * u.ms)
    hdf5 = pytest.importorskip("fsc.hdf5_io")
    for original in (tracking, bare, tracking[:0]):
        assert pickle.loads(pickle.dumps(original)) == original
        hdf5.save(original, tmp_path / "tracking.hdf5")
        loaded = hdf5.load(tmp_path / "tracking.hdf5")
        assert loaded == original
        assert loaded.second_station.tolist() == original.second_station.tolist()
        assert repr(loaded) == repr(original)


@pytest.mark.parametrize(
    "given, message",
    [
        ({"tdoa": 1 * u.ms}, "tdoa needs second_station"),
        ({"tdoa": 1 * u.ms, "second_station": MAUI}, "are the same"),
        ({"range": 1 * u.km, "second_station": KAUAI}, "second_station is only for"),
        ({"tdoa": 1 * u.km, "second_station": KAUAI}, "in units of time"),
        ({"fdoa": 1 * u.Hz, "second_station": KAUAI}, "fdoa needs transmit_freq"),
        (
            {
                "fdoa": 1 * u.Hz,
                "second_station": KAUAI,
                "transmit_freq": [1, 2, 3] * u.Hz,
            },
            "one value, or one for each time",
        ),
        (
            {"bistatic_range": -1 * u.km, "second_station": KAUAI},
            "must be positive",
        ),
        (
            {
                "tdoa": 1 * u.ms,
                "second_station": tell.Station(KAUAI.frame.station.location, "Maui"),
            },
            "two different stations are named 'Maui'",
        ),
    ],
)
def test_errors(given, message):
    with pytest.raises(ValueError, match=message):
        od.Measurements(TIMES, MAUI, **given)


@pytest.mark.parametrize(
    "sigma, options, message",
    [
        ({"tdoa": 1 * u.ns}, {"second_station": None}, "needs second_station"),
        ({"tdoa": 1 * u.ns}, {"second_station": MAUI}, "is one of stations"),
        ({"range": 1 * u.m}, {}, "second_station is only for"),
        ({"fdoa": 1 * u.Hz}, {"transmit_freq": None}, "both or neither"),
        ({"tdoa": 1 * u.ns}, {"transmit_freq": L_BAND}, "both or neither"),
    ],
)
def test_errors_of_simulate(sigma, options, message):
    with pytest.raises(ValueError, match=message):
        _simulate(sigma=sigma, **options)


def test_never_seen_by_both():
    far = tell.Station(tell.lla(-20 * u.deg, 24 * u.deg, 1 * u.km), "Far")
    with pytest.raises(ValueError, match="and the second station's too"):
        _simulate(sigma={"tdoa": 1 * u.ns}, second_station=far)
