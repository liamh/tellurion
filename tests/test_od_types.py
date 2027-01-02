"""Two-way measurements, Doppler shifts and positions, for orbit determination."""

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
ITRF = tell.FrameDescriptor("Earth", "ITRF", FrameKind.BODY_FIXED)
RECEIVER = {"position": 10 * u.m, "velocity": 5 * u.cm / u.s}
TIMES = tell.abstime("2026-01-01T10:00:00") + [0, 1] * u.min


def _gps(**kwargs):
    options = {"sigma": RECEIVER, "step": 5 * u.min, "seed": 1, "forceenv": GRAVITY}
    return od.simulate(ORBIT, None, 3 * u.hour, **(options | kwargs))


def _radar(**kwargs):
    options = {
        "sigma": {"angles": 20 * u.arcsec, "twoway_range": 10 * u.m},
        "seed": 1,
        "forceenv": GRAVITY,
    }
    return od.simulate(ORBIT, MAUI, 3 * u.hour, **(options | kwargs))


@pytest.fixture(scope="module")
def gps():
    return _gps()


@pytest.fixture(scope="module")
def radar():
    return _radar()


@pytest.fixture(scope="module")
def dense():
    """Each range and rate, almost without errors, every second of a pass."""
    return od.simulate(
        ORBIT,
        MAUI,
        16 * u.min,
        step=1 * u.s,
        sigma={
            "range": 1 * u.nm,
            "twoway_range": 1 * u.nm,
            "rangerate": 1 * u.nm / u.s,
            "twoway_rangerate": 1 * u.nm / u.s,
        },
    )


def _error(state):
    return np.linalg.norm(state.position_vector - STATE.position_vector).to(u.m)


def test_twoway_range_is_half_of_the_round_trip(dense):
    """From the geometry: a signal up, and one down, each at the speed of light."""
    row = 20
    received = dense.time[row]

    def satellite(time):
        return (
            tell.propagate(ORBIT, time, include_init=False, output="pvt")
            .pvt()
            .position_vector.to_value(u.m)
        )

    def station(time):
        place = tell.pvtcart((fixed, np.zeros(3) * u.km / u.s), time, frame=ITRF)
        return place.transform_to(STATE.frame).position_vector.to_value(u.m)

    # From a position straight above it
    above = tell.observation_to_position(
        od.Measurements(received, MAUI, azim=0 * u.deg, elev=90 * u.deg, range=1 * u.mm)
    )
    fixed = above.transform_to(ITRF).position_vector[0]
    speed = constants.c.value
    receiver = station(received)
    down = up = dense.obs["range"][row].to_value(u.m) / speed
    for _ in range(4):
        place = satellite(received - down * u.s)
        down = np.linalg.norm(place - receiver) / speed
    for _ in range(4):
        up = np.linalg.norm(place - station(received - (down + up) * u.s)) / speed
    assert dense.obs["range"][row].to_value(u.m) == pytest.approx(
        down * speed, abs=0.01
    )
    assert dense.obs["twoway_range"][row].to_value(u.m) == pytest.approx(
        (down + up) / 2 * speed, abs=0.01
    )


@pytest.mark.parametrize("name, ways", [("rangerate", 1), ("twoway_rangerate", 2)])
def test_doppler_shift_gives_the_range_rate(dense, name, ways):
    """The frequency ratio is how fast the time of sending goes by, as received."""
    distance = dense.obs[name.replace("rate", "")].to_value(u.m) * ways
    # Numerical derivative to fourth order, without the two rows at each end
    slope = np.zeros(len(distance))
    slope[2:-2] = (
        distance[:-4] - 8 * distance[1:-3] + 8 * distance[3:-1] - distance[4:]
    ) / 12
    ratio = 1 - slope / constants.c.value
    transmit_freq = 2.2 * u.GHz
    shifted = od.Measurements(
        dense.time,
        MAUI,
        **{name: (ratio - 1) * transmit_freq},
        transmit_freq=transmit_freq,
        sigma={name: 1 * u.Hz},
    )
    difference = (shifted.obs[name] - dense.obs[name])[2:-2].to_value(u.m / u.s)
    # The station's own speed leaves less than 1 cm/s. The square of the
    # satellite's speed, v**2/c, would be 15 cm/s
    assert np.max(np.abs(difference)) < 0.012
    one_hertz = (constants.c / transmit_freq / ways).to_value(u.m / (u.s * u.Hz))
    np.testing.assert_allclose(shifted.sigma[name].to_value(u.m / u.s), one_hertz)


def test_troposphere_delays_two_ways_as_one():
    """Two-way values are for half the way, so the delay is the same."""
    sigma = {
        name: 1 * u.nm / (u.s if name.endswith("rate") else 1)
        for name in ("range", "rangerate", "twoway_range", "twoway_rangerate")
    }
    plain, delayed = (
        _radar(sigma=sigma, corrections=corrections)
        for corrections in (None, "troposphere")
    )
    for one, two in (("range", "twoway_range"), ("rangerate", "twoway_rangerate")):
        added = {name: (delayed.obs[name] - plain.obs[name]).si for name in (one, two)}
        assert np.max(np.abs(added[one])) > 0.01 * added[one].unit
        np.testing.assert_allclose(added[one].value, added[two].value, rtol=1e-3)


def test_positions(gps):
    assert gps.obs.dtype.names == ("position", "velocity")
    assert gps.obs["position"].shape == gps.sigma["position"].shape == (37, 3)
    assert gps.frame.axes == "GCRF"
    assert gps.stations == {}
    assert set(gps.station) == {""}
    assert "37 positions in GCRF" in repr(gps)
    true = tell.propagate(
        ORBIT, gps.time, include_init=False, forceenv=GRAVITY, output="pvt"
    ).pvt()
    errors = gps.obs["position"] - true.transform_to(gps.frame).position_vector
    assert np.std(errors.to_value(u.m)) == pytest.approx(10, rel=0.2)
    assert gps.ephemeris()["position"].shape == (37, 3)
    assert len(gps.passes()) == 1


def test_positions_and_sightings_together(gps, radar):
    both = gps + radar
    assert len(both) == len(gps) + len(radar)
    assert both.obs["position"].mask.any(axis=1).sum() == len(radar)
    assert both[both.station == ""] == gps
    assert both[both.station == "Maui"] == radar
    title = f"{len(radar)} sightings from 1 station; 37 positions in GCRF"
    assert title in repr(both)
    alone, joined = (od.fit(m, ORBIT, forceenv=GRAVITY) for m in (gps, both))
    for fit in alone, joined:
        assert 0.7 < fit.rms < 1.2
        assert _error(fit.state) < 4 * np.linalg.norm(fit.sigma["position"])
    assert np.all(joined.sigma["position"] < alone.sigma["position"])
    assert joined.ephemeris().colnames[-2:] == ["velocity_residual", "velocity_sigma"]


def test_positions_alone_determine_an_orbit(gps):
    """Without velocity, and some with it."""
    positions = od.Measurements(
        gps.time, position=gps.obs["position"], sigma={"position": 10 * u.m}
    )
    fit = od.fit(positions, ORBIT, forceenv=GRAVITY)
    assert fit.residuals.dtype.names == ("position",)
    assert _error(fit.state) < 4 * np.linalg.norm(fit.sigma["position"])
    some = positions[:20] + gps[20:]
    assert np.all(
        od.fit(some, ORBIT, forceenv=GRAVITY).sigma["position"] < fit.sigma["position"]
    )
    with pytest.raises(ValueError, match="a position as three"):
        od.fit(positions[:1], ORBIT)


@pytest.mark.parametrize("frame", ["ITRF", "TEME", "EME2000"])
def test_positions_in_other_frames(frame):
    """Exact positions fit the true orbit, whatever frame they are in."""
    times = STATE.time + np.arange(1, 13) * 10 * u.min
    true = tell.propagate(
        ORBIT, times, include_init=False, forceenv=GRAVITY, output="pvt"
    ).pvt()
    descriptor = ITRF if frame == "ITRF" else tell.FrameDescriptor("Earth", frame)
    moved = true.transform_to(descriptor)
    measured = od.Measurements(
        times,
        position=moved.position_vector,
        velocity=moved.velocity_vector,
        frame=frame,
        sigma={"position": 1 * u.m, "velocity": 1 * u.mm / u.s},
    )
    assert measured.frame == descriptor
    fit = od.fit(measured, ORBIT, forceenv=GRAVITY)
    assert fit.rms < 1e-3
    assert _error(fit.state) < 1 * u.mm
    start = {"position": 1 * u.km, "velocity": 1 * u.m / u.s}
    offset = tell.pvtcart(
        (STATE.position_vector + [0.5, 0, 0] * u.km, STATE.velocity_vector),
        STATE.time,
        frame=STATE.frame,
    )
    filtered = od.kalman(measured, offset, sigma=start, forceenv=GRAVITY)
    # The innovations are in the frame of the positions too
    predicted = (
        tell.propagate(
            offset, times[:1], include_init=False, forceenv=GRAVITY, output="pvt"
        )
        .pvt()
        .transform_to(descriptor)
    )
    for name, vector in (
        ("position", predicted.position_vector),
        ("velocity", predicted.velocity_vector),
    ):
        expected = measured.obs[name][0] - vector[0]
        np.testing.assert_allclose(
            filtered.innovations[name][0].si.value, expected.si.value, atol=1e-3
        )


def test_kalman_agrees_with_the_fit(gps, radar):
    both = gps + radar
    fit = od.fit(both, ORBIT, forceenv=GRAVITY)
    start = {"position": 100 * u.km, "velocity": 100 * u.m / u.s}
    filtered = od.kalman(both, ORBIT, sigma=start, forceenv=GRAVITY)
    assert 0.7 < filtered.rms < 1.2
    assert filtered.innovation_sigma["position"].shape == (len(both), 3)
    last = fit.covariance.propagate(both.time[-1], forceenv=GRAVITY)
    difference = np.linalg.norm(
        filtered.state.position_vector - last.state.position_vector
    )
    assert difference < 0.2 * np.linalg.norm(last.sigma["position"])


@pytest.mark.parametrize("solve", ["fit", "kalman"])
def test_a_bad_position_is_rejected(gps, solve):
    position = gps.obs["position"]
    position[5, 1] += 3 * u.km
    spoiled = od.Measurements(
        gps.time, position=position, velocity=gps.obs["velocity"], sigma=RECEIVER
    )
    if solve == "fit":
        result = od.fit(spoiled, ORBIT, forceenv=GRAVITY, reject=5)
    else:
        start = {"position": 100 * u.m, "velocity": 1 * u.m / u.s}
        result = od.kalman(spoiled, ORBIT, sigma=start, forceenv=GRAVITY, reject=5)
    for name in ("position", "velocity"):
        assert np.flatnonzero(result.rejected[name]).tolist() == [5]
    assert result.rms < 1.2
    assert "1 measurement rejected" in repr(result)


def test_twoway_range_gives_a_first_orbit(radar):
    one_pass = radar.passes()[0]
    state = od.gibbs(one_pass)
    fit = od.fit(radar, state, forceenv=GRAVITY)
    assert 0.7 < fit.rms < 1.3


def test_pickle_and_hdf5(gps, radar, tmp_path):
    directions = od.simulate(
        ORBIT, MAUI, 20 * u.min, sigma={"radec": 1 * u.arcsec}, seed=1
    )
    bare = od.Measurements(
        TIMES,
        tell.Station(MAUI.frame.station.location, "Ellipsoidal", height="ellipsoidal"),
        range=[1000, 1001] * u.km,
    )
    hdf5 = pytest.importorskip("fsc.hdf5_io")
    for original in (gps, radar, gps + radar, gps + directions, bare, radar[:0]):
        assert pickle.loads(pickle.dumps(original)) == original
        hdf5.save(original, tmp_path / "tracking.hdf5")
        loaded = hdf5.load(tmp_path / "tracking.hdf5")
        assert loaded == original
        assert loaded.stations == original.stations
        assert repr(loaded) == repr(original)


@pytest.mark.parametrize(
    "given, message",
    [
        ({"range": 1 * u.km}, "station is required"),
        ({"velocity": [1, 2, 3] * u.km / u.s}, "must be given with position"),
        ({"position": [1, 2] * u.km}, r"of shape \(2, 3\)"),
        ({"position": 1 * u.km}, r"of shape \(2, 3\)"),
        (
            {"station": MAUI, "position": [7000, 0, 0] * u.km},
            "so leave out station",
        ),
        (
            {"station": MAUI, "position": [7000, 0, 0] * u.km, "range": 1 * u.km},
            "make separate Measurements",
        ),
        ({"position": [7000, 0, 0] * u.km, "frame": "RTN"}, "or 'ITRF'"),
        (
            {"station": MAUI, "range": 1 * u.km, "frame": "ITRF"},
            "frame is only for",
        ),
        (
            {"station": MAUI, "rangerate": 1 * u.km / u.s, "transmit_freq": 2 * u.GHz},
            "transmit_freq is for",
        ),
        (
            {"station": MAUI, "rangerate": 1 * u.kHz, "transmit_freq": 2 * u.km},
            "transmit_freq must be a frequency",
        ),
        ({"station": MAUI, "twoway_range": -1 * u.km}, "must be positive"),
    ],
)
def test_errors(given, message):
    with pytest.raises(ValueError, match=message):
        od.Measurements(TIMES, **given)


def test_errors_of_simulate_and_add(gps):
    with pytest.raises(ValueError, match="give None for stations"):
        od.simulate(ORBIT, MAUI, 1 * u.hour, sigma=RECEIVER)
    with pytest.raises(ValueError, match="at least one station is required"):
        od.simulate(ORBIT, None, 1 * u.hour, sigma={"range": 1 * u.m})
    with pytest.raises(ValueError, match="simulate them separately"):
        od.simulate(ORBIT, None, 1 * u.hour, sigma=RECEIVER | {"range": 1 * u.m})
    fixed = od.Measurements(TIMES, position=[7000, 0, 0] * u.km, frame="ITRF")
    with pytest.raises(ValueError, match="in different frames"):
        gps + fixed
