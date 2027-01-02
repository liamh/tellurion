"""Observers and relays in space, for orbit determination."""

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
ITRF = tell.FrameDescriptor("Earth", "ITRF", FrameKind.BODY_FIXED)
LIGHT = constants.c.value
GUAM = tell.Station(tell.lla(13.6 * u.deg, 144.9 * u.deg, 0.2 * u.km), "Guam")
TIMES = STATE.time + [0, 1] * u.min


def _circular(radius, angle, inclination=0 * u.deg):
    """A state on a circular orbit, at an angle from the ascending node."""
    speed = np.sqrt(constants.GM_earth / radius).to(u.km / u.s)
    node, up = (
        np.array([1, 0, 0]),
        np.array([0, np.cos(inclination), np.sin(inclination)]),
    )
    return tell.pvtcart(
        (
            radius * (np.cos(angle) * node + np.sin(angle) * up),
            speed * (np.cos(angle) * up - np.sin(angle) * node),
        ),
        STATE.time,
        frame=STATE.frame,
    )


def _geostationary(longitude):
    """A state over the equator, at this longitude."""
    above = tell.pvtcart(
        (
            42164.17 * u.km * np.array([np.cos(longitude), np.sin(longitude), 0]),
            np.zeros(3) * u.km / u.s,
        ),
        STATE.time,
        frame=ITRF,
    )
    return above.transform_to(STATE.frame)


RELAY = od.SpaceObserver(_geostationary(174 * u.deg), "Relay", GRAVITY)
CHASER = od.SpaceObserver(
    _circular(7200 * u.km, 70 * u.deg, 40 * u.deg), "Chaser", GRAVITY
)
EXACT = {"range": 1 * u.nm, "rangerate": 1 * u.nm / u.s, "twoway_range": 1 * u.nm}


def _positions(state, times):
    states = tell.propagate(
        state, times, include_init=False, forceenv=GRAVITY, output="pvt"
    ).pvt()
    assert states.frame == STATE.frame
    return states.position_vector.to_value(u.m)


def _leg(known, other, start):
    """The time a signal took that arrived at a place from another, which moves."""
    delay = np.zeros(len(known))
    for _ in range(5):
        there = other(start - delay * u.s)
        delay = np.linalg.norm(there - known, axis=1) / LIGHT
    return delay


def _error(state):
    return np.linalg.norm(state.position_vector - STATE.position_vector).to(u.m)


def test_range_between_satellites():
    """From the geometry, with the signal at the speed of light."""
    tracking = od.simulate(
        ORBIT, CHASER, 2 * u.hour, step=5 * u.min, sigma=EXACT, forceenv=GRAVITY
    )[1:]
    received = tracking.time

    def satellite(times):
        return _positions(ORBIT, times)

    def chaser(times):
        return _positions(CHASER.state, times)

    down = _leg(chaser(received), satellite, received)
    relayed = received - down * u.s
    up = _leg(satellite(relayed), chaser, relayed)
    np.testing.assert_allclose(
        tracking.obs["range"].to_value(u.m), down * LIGHT, atol=0.01
    )
    np.testing.assert_allclose(
        tracking.obs["twoway_range"].to_value(u.m), (down + up) * LIGHT / 2, atol=0.01
    )
    later, earlier = (
        _leg(chaser(received + dt * u.s), satellite, received + dt * u.s)
        for dt in (0.5, -0.5)
    )
    np.testing.assert_allclose(
        tracking.obs["rangerate"].to_value(u.m / u.s),
        (later - earlier) * LIGHT,
        atol=0.3,
    )


def test_direction_from_space():
    tracking = od.simulate(
        ORBIT,
        CHASER,
        2 * u.hour,
        step=5 * u.min,
        sigma={"radec": 1e-6 * u.arcsec},
        forceenv=GRAVITY,
    )[1:]
    received = tracking.time
    own = _positions(CHASER.state, received)
    delay = _leg(own, lambda times: _positions(ORBIT, times), received)
    toward = _positions(ORBIT, received - delay * u.s) - own
    toward /= np.linalg.norm(toward, axis=1)[:, np.newaxis]
    # The propagation frame is EME2000, and the measured directions in the GCRF
    seen = tell.pvtcart(
        (toward * 1e6 * u.km, np.zeros_like(toward) * u.km / u.s),
        received,
        frame=STATE.frame,
    ).transform_to(tracking.frame)
    x, y, z = seen.position_vector.to_value(u.km).T / 1e6
    rtasc, decl = tracking.obs["rtasc"], tracking.obs["decl"]
    measured = [
        np.cos(decl) * np.cos(rtasc),
        np.cos(decl) * np.sin(rtasc),
        np.sin(decl),
    ]
    np.testing.assert_allclose(measured, [x, y, z], atol=5e-9)


def test_fourway_range():
    """Up to the relay, over to the satellite, and back."""
    tracking = od.simulate(
        ORBIT,
        GUAM,
        3 * u.hour,
        step=5 * u.min,
        second_station=RELAY,
        sigma={"fourway_range": 1 * u.nm},
        forceenv=GRAVITY,
    )[1:]
    received = tracking.time

    above = tell.observation_to_position(
        od.Measurements(
            received[0], GUAM, azim=0 * u.deg, elev=90 * u.deg, range=1 * u.mm
        )
    )
    fixed = above.transform_to(ITRF).position_vector[0]

    def guam(times):
        place = np.broadcast_to(fixed, (len(times), 3), subok=True)
        still = np.zeros((len(times), 3)) * u.km / u.s
        states = tell.pvtcart((place, still), times, frame=ITRF)
        return states.transform_to(STATE.frame).position_vector.to_value(u.m)

    def relay(times):
        return _positions(RELAY.state, times)

    def satellite(times):
        return _positions(ORBIT, times)

    total, when, place = 0, received, guam
    for source in (relay, satellite, relay, guam):
        leg = _leg(place(when), source, when)
        total, when, place = total + leg, when - leg * u.s, source
    assert np.all(total > 0.47)
    np.testing.assert_allclose(
        tracking.obs["fourway_range"].to_value(u.m), total * LIGHT / 2, atol=0.02
    )


def test_visibility():
    """An observer sees the satellite unless the Earth is between them."""
    tracking = od.simulate(
        ORBIT, RELAY, 6 * u.hour, step=1 * u.min, sigma={"range": 1 * u.m}
    )
    times = STATE.time + np.arange(361) * u.min
    satellite, relay = (
        tell.propagate(state, times[1:], include_init=True, forceenv=f, output="pvt")
        .pvt()
        .position_vector.to_value(u.km)
        for state, f in ((ORBIT, tell.setgravity(0, 0)), (RELAY.state, GRAVITY))
    )
    # Hidden when it is in the Earth's shadow, for a light at the relay
    away = np.linalg.norm(relay, axis=1)
    toward = satellite - relay
    distance = np.linalg.norm(toward, axis=1)
    angle = np.arccos(-np.sum(toward * relay, axis=1) / (distance * away))
    limb = np.arcsin(6378.1366 / away)
    hidden = (angle < limb) & (distance > away * np.cos(limb))
    assert 50 < np.sum(hidden) < 250
    seen = np.isin(times.isot, tracking.time.isot)
    np.testing.assert_array_equal(seen, ~hidden)


def test_fit_from_space():
    """A space telescope and a relay, with the observers' motion."""
    optical = od.simulate(
        ORBIT,
        CHASER,
        6 * u.hour,
        step=2 * u.min,
        sigma={"radec": 5 * u.arcsec},
        corrections="aberration",
        forceenv=GRAVITY,
        seed=1,
    )
    fit = od.fit(optical, ORBIT, forceenv=GRAVITY, corrections="aberration")
    assert 0.9 < fit.rms < 1.1
    assert _error(fit.state) < 4 * np.linalg.norm(fit.sigma["position"])


@pytest.mark.parametrize("corrections", [None, "troposphere"])
def test_fit_through_a_relay(corrections):
    relayed = od.simulate(
        ORBIT,
        GUAM,
        6 * u.hour,
        second_station=RELAY,
        sigma={"fourway_range": 5 * u.m},
        corrections=corrections,
        forceenv=GRAVITY,
        seed=1,
    )
    fit = od.fit(relayed, ORBIT, forceenv=GRAVITY, corrections=corrections)
    assert 0.9 < fit.rms < 1.1
    assert _error(fit.state) < 4 * np.linalg.norm(fit.sigma["position"])
    start = {"position": 10 * u.km, "velocity": 10 * u.m / u.s}
    filtered = od.kalman(
        relayed, ORBIT, sigma=start, forceenv=GRAVITY, corrections=corrections
    )
    last = fit.covariance.propagate(relayed.time[-1], forceenv=GRAVITY)
    difference = np.linalg.norm(
        filtered.state.position_vector - last.state.position_vector
    )
    assert difference < 0.2 * np.linalg.norm(last.sigma["position"])


def test_troposphere_of_a_relay():
    """It delays the two legs to the ground, each half of them as one way."""
    plain, delayed = (
        od.simulate(
            ORBIT,
            GUAM,
            1 * u.hour,
            second_station=RELAY,
            sigma={"fourway_range": 1 * u.nm},
            corrections=corrections,
        )
        for corrections in (None, "troposphere")
    )
    added = (delayed.obs["fourway_range"] - plain.obs["fourway_range"]).to(u.m)
    toward_relay = [
        od.simulate(
            RELAY.state,
            GUAM,
            1 * u.hour,
            sigma={"range": 1 * u.nm},
            forceenv=GRAVITY,
            corrections=corrections,
        ).obs["range"][0]
        for corrections in (None, "troposphere")
    ]
    expected = (toward_relay[1] - toward_relay[0]).to_value(u.m)
    assert expected > 2
    np.testing.assert_allclose(added.value, expected, rtol=0.01)


def test_troposphere_is_not_in_space():
    plain, delayed = (
        od.simulate(
            ORBIT, [CHASER, GUAM], 6 * u.hour, sigma={"range": 1 * u.nm}, corrections=c
        )
        for c in (None, "troposphere")
    )
    added = (delayed.obs["range"] - plain.obs["range"]).to_value(u.m)
    space = plain.station == "Chaser"
    assert np.all(np.abs(added[space]) < 1e-5)
    assert np.all(added[~space] > 2)
    with pytest.raises(ValueError, match="can't be used for tdoa with an observer"):
        od.simulate(
            ORBIT,
            GUAM,
            6 * u.hour,
            second_station=CHASER,
            sigma={"tdoa": 1 * u.ns},
            corrections="troposphere",
        )


@pytest.mark.parametrize("method", [od.gauss, od.gooding])
def test_first_orbit_from_a_space_telescope(method):
    watcher = od.SpaceObserver(RELAY.state, "Watcher")
    tracking = od.simulate(
        ORBIT,
        watcher,
        30 * u.min,
        step=1 * u.min,
        sigma={"radec": 0.01 * u.arcsec},
        seed=1,
    )
    state = method(tracking, spacing=4 * u.min)
    fit = od.fit(tracking, state)
    true = tell.propagate(
        ORBIT,
        [state.time],
        include_init=False,
        forceenv=tell.setgravity(0, 0),
        output="pvt",
    ).pvt()
    error = np.linalg.norm(fit.state.position_vector - true.position_vector[0])
    assert error < 4 * np.linalg.norm(fit.sigma["position"])


def test_elements_and_a_fit_as_observers():
    for state in (ORBIT, tell.sample_orbit("geo1")):
        observer = od.SpaceObserver(state, "Observer")
        assert observer == od.SpaceObserver(state, "Observer")
        assert observer != od.SpaceObserver(state, "Observer", GRAVITY)
        assert observer != GUAM
    tracking = od.simulate(
        RELAY.state,
        od.SpaceObserver(ORBIT, "LEO"),
        1 * u.hour,
        sigma={"range": 1 * u.m},
    )
    assert set(tracking.stations) == {"LEO"}


def test_pickle_and_hdf5(tmp_path):
    drag = tell.dragforce(tell.setgravity(4, 4), dragcoef=2.2)
    observers = [
        CHASER,
        GUAM,
        od.SpaceObserver(tell.sample_orbit("geo1"), "Elements", drag),
    ]
    tracking = od.simulate(
        ORBIT, observers, 3 * u.hour, sigma={"range": 1 * u.m}, seed=1
    ) + od.simulate(
        ORBIT, GUAM, 1 * u.hour, second_station=RELAY, sigma={"fourway_range": 1 * u.m}
    )
    assert pickle.loads(pickle.dumps(tracking)) == tracking
    hdf5 = pytest.importorskip("fsc.hdf5_io")
    hdf5.save(tracking, tmp_path / "tracking.hdf5")
    loaded = hdf5.load(tmp_path / "tracking.hdf5")
    assert loaded == tracking
    assert loaded.stations["Elements"].forceenv == drag


@pytest.mark.parametrize(
    "given, message",
    [
        (
            {"azim": 1 * u.deg, "elev": 1 * u.deg, "station": CHASER},
            "use rtasc and decl",
        ),
        (
            {
                "fourway_range": 1 * u.km,
                "second_station": tell.Station(GUAM.location, "B"),
            },
            "use turnaround_range",
        ),
        ({"fourway_range": -1 * u.km, "second_station": RELAY}, "must be positive"),
        (
            {"range": 1 * u.km, "station": [CHASER, od.SpaceObserver(ORBIT, "Chaser")]},
            "two different stations",
        ),
    ],
)
def test_errors(given, message):
    with pytest.raises(ValueError, match=message):
        od.Measurements(TIMES, **({"station": GUAM} | given))


def test_errors_of_the_observer():
    with pytest.raises(TypeError, match="state must be"):
        od.SpaceObserver(GUAM, "A")
    with pytest.raises(ValueError, match="at a single time"):
        od.SpaceObserver(tell.propagate(ORBIT, [0, 1] * u.min, output="pvt").pvt(), "A")
    with pytest.raises(ValueError, match="nonempty"):
        od.SpaceObserver(ORBIT, " ")
    with pytest.raises(TypeError, match="ForceEnvironment"):
        od.SpaceObserver(ORBIT, "A", {})
    with pytest.raises(ValueError, match="point_mass_bodies"):
        od.SpaceObserver(ORBIT, "A", tell.ForceEnvironment(point_mass_bodies=["Earth"]))


def test_errors_of_simulate():
    both = {"fourway_range": 1 * u.m, "range": 1 * u.m}
    with pytest.raises(ValueError, match="simulate it separately"):
        od.simulate(ORBIT, GUAM, 1 * u.hour, sigma=both, second_station=RELAY)
    other = tell.Station(GUAM.location, "B")
    with pytest.raises(ValueError, match="needs a relay in space"):
        od.simulate(
            ORBIT,
            GUAM,
            1 * u.hour,
            sigma={"fourway_range": 1 * u.m},
            second_station=other,
        )
    with pytest.raises(TypeError, match=r"tell\.Station or an od\.SpaceObserver"):
        od.Measurements(TIMES, "Guam", range=1 * u.km)
