"""The Kalman filters and the smoother."""

import pickle

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell
from tellurion import od

STATIONS = [
    tell.Station(tell.lla(20.7 * u.deg, -156.3 * u.deg, 3 * u.km), "Maui"),
    tell.Station(tell.lla(-7.3 * u.deg, 72.4 * u.deg, 0 * u.km), "Diego Garcia"),
    tell.Station(tell.lla(28.5 * u.deg, -80.6 * u.deg, 0 * u.km), "Canaveral"),
]
TRUTH = tell.sample_orbit("leo2")
GRAVITY = tell.setgravity(8, 8)
SIGMA = {"angles": 20 * u.arcsec, "rangerate": 5 * u.cm / u.s}
LOOSE = {"position": 10 * u.km, "velocity": 10 * u.m / u.s}
NOISE = u.m**2 / u.s**3
METHODS = ["extended", "unscented"]


@pytest.fixture(scope="module")
def tracking():
    return od.simulate(TRUTH, STATIONS, 12 * u.hour, sigma=SIGMA, step=60 * u.s, seed=1)


@pytest.fixture(scope="module")
def perturbed():
    """Tracking of a satellite in a gravity field of degree and order 8."""
    return od.simulate(
        TRUTH,
        STATIONS,
        12 * u.hour,
        sigma=SIGMA,
        step=60 * u.s,
        seed=1,
        forceenv=GRAVITY,
    )


def _offset(position):
    state = TRUTH.pvt()
    return tell.pvtcart(
        (state.position_vector + position, state.velocity_vector),
        state.time,
        frame=state.frame,
    )


def _propagated(state, times, forceenv=None):
    """The states at times that may be repeated."""
    elapsed, rows = np.unique((times - state.time).to_value(u.s), return_inverse=True)
    kwargs = {} if forceenv is None else {"forceenv": forceenv}
    states = tell.propagate(
        state, elapsed * u.s, include_init=False, output="pvt", **kwargs
    ).pvt()
    return states[rows]


def _distances(first, second):
    return np.linalg.norm(first.position_vector - second.position_vector, axis=-1)


@pytest.mark.parametrize("method", METHODS)
def test_agrees_with_the_batch_fit(tracking, method):
    """Without process noise, both are the same least-squares problem."""
    start = _offset([1, -1, 1] * u.km)
    fit = od.fit(tracking, start)
    expected = _propagated(fit.state, tracking.time)
    size = np.linalg.norm(fit.sigma["position"])

    filtered = od.kalman(tracking, start, sigma=LOOSE, method=method)
    assert not filtered.smoothed
    assert _distances(filtered.states, expected)[-1] < 0.1 * size
    # The first state uses only the first sighting
    assert _distances(filtered.states, expected)[0] > size

    smoothed = od.kalman(tracking, start, sigma=LOOSE, method=method, smooth=True)
    assert smoothed.smoothed
    assert np.all(_distances(smoothed.states, expected) < 0.2 * size)
    # Smoothing changes the states, not the predictions, or the last state
    assert np.array_equal(smoothed.innovations, filtered.innovations)
    assert _distances(smoothed.states, filtered.states)[-1] < 1e-3 * u.m
    assert np.all(
        smoothed.sigmas["position"] < filtered.sigmas["position"] + 1e-3 * u.m
    )


def test_result(tracking):
    filtered = od.kalman(tracking, TRUTH, sigma=LOOSE)
    rows = len(tracking)
    assert np.all(filtered.states.time == tracking.time)
    assert filtered.covariances.shape == (rows, 6, 6)
    assert np.array_equal(filtered.covariance, filtered.covariances[-1])
    assert np.array_equal(filtered.sigma["position"], filtered.sigmas["position"][-1])
    np.testing.assert_allclose(
        filtered.sigma["velocity"].value,
        np.sqrt(np.diag(filtered.covariance))[3:],
    )
    assert filtered.state.time == tracking.time[-1]
    assert filtered.innovations.dtype.names == tracking.obs.dtype.names
    assert filtered.innovations["elev"].unit == u.arcsec
    assert 0.8 < filtered.rms < 1.2
    # The estimate is closer to the measurements than the prediction was
    assert np.all(
        np.abs(filtered.residuals["rangerate"][:3])
        <= np.abs(filtered.innovations["rangerate"][:3]) + 1 * u.mm / u.s
    )
    # The expected error is that of the prediction and the measurement
    assert np.all(filtered.innovation_sigma["elev"] >= 20 * u.arcsec)
    table = filtered.ephemeris(elapsed=False, reftime=None)
    assert table.colnames[:4] == [
        "time",
        "station",
        "azim_innovation",
        "azim_sigma",
    ]
    text = repr(filtered)
    assert text.startswith(f"Filtered: {rows} sightings, weighted RMS innovation")
    again = pickle.loads(pickle.dumps(filtered))
    assert np.array_equal(again.covariances, filtered.covariances)


def test_errors_agree_with_the_covariance():
    """Over many sets of errors, the last state's error is as expected."""
    ratios = []
    rng = np.random.default_rng(0)
    for seed in range(12):
        tracking = od.simulate(
            TRUTH, STATIONS[:2], 4 * u.hour, sigma=SIGMA, step=60 * u.s, seed=seed
        )
        filtered = od.kalman(
            tracking, _offset(rng.standard_normal(3) * 10 * u.km), sigma=LOOSE
        )
        error = (
            filtered.state.position_vector
            - _propagated(TRUTH.pvt(), tracking.time[-1:]).position_vector[0]
        ).to_value(u.m)
        ratios.append(error @ np.linalg.solve(filtered.covariance[:3, :3], error))
    # Chi-squared with 3 degrees of freedom each: mean 3, deviation 0.7
    assert 1 < np.mean(ratios) < 5


def test_process_noise_keeps_the_filter_open(perturbed):
    """With the wrong forces, the filter needs process noise."""
    j2 = tell.setgravity(2, 0)
    first = perturbed.passes()[0]
    later = perturbed[perturbed.time > first.time[-1]]
    fit = od.fit(first, TRUTH, forceenv=j2)
    true = _propagated(TRUTH.pvt(), later.time, GRAVITY)
    sure = od.kalman(later, fit)
    open_ = od.kalman(later, fit, noise=1e-6 * NOISE)
    smooth = od.kalman(later, fit, noise=1e-6 * NOISE, smooth=True)
    assert sure.forceenv == j2
    assert sure.rms > 5
    assert open_.rms < 1.3
    errors = [np.median(_distances(run.states, true)) for run in (sure, open_, smooth)]
    assert errors[0] > 2 * errors[1] > 2 * errors[2]
    assert np.all(open_.sigma["position"] > sure.sigma["position"])


def test_process_noise_covariance():
    """It agrees with integrating the covariance's differential equation."""
    from tellurion.ork import (  # noqa: F401 - starts Java  # noqa: PLC0415
        convert,
        force,
        kalman,
        prop,
    )

    resolved = force._resolve_environment(force.deffe)
    orbit = prop._convert_to_orbit(TRUTH, resolved)
    mu = resolved.earth_mu.to_value(u.m**3 / u.s**2)
    state = TRUTH.pvt()
    y = np.concatenate(
        [
            state.position_vector.to_value(u.m),
            state.velocity_vector.to_value(u.m / u.s),
        ]
    )
    density, duration, steps = 1e-8, 5400.0, 540
    noise = np.zeros((6, 6))
    noise[3:, 3:] = density * np.eye(3)

    def slope(y, p):
        r, distance = y[:3], np.linalg.norm(y[:3])
        a = np.zeros((6, 6))
        a[:3, 3:] = np.eye(3)
        a[3:, :3] = mu * (3 * np.outer(r, r) / distance**5 - np.eye(3) / distance**3)
        return np.concatenate([y[3:], -mu * r / distance**3]), a @ p + p @ a.T + noise

    p, h = np.zeros((6, 6)), duration / steps
    for _ in range(steps):
        k1 = slope(y, p)
        k2 = slope(y + h / 2 * k1[0], p + h / 2 * k1[1])
        k3 = slope(y + h / 2 * k2[0], p + h / 2 * k2[1])
        k4 = slope(y + h * k3[0], p + h * k3[1])
        y, p = (
            old + h / 6 * (a + 2 * b + 2 * c + d)
            for old, a, b, c, d in zip((y, p), k1, k2, k3, k4, strict=True)
        )
    found = kalman._process_noise(orbit, duration, density)
    scale = np.sqrt(np.diag(p))
    np.testing.assert_allclose(
        found / np.outer(scale, scale), p / np.outer(scale, scale), atol=0.005
    )


@pytest.mark.parametrize("method", METHODS)
def test_rejected_measurements_do_not_count(tracking, method):
    obs = {name: tracking.obs[name] for name in tracking.obs.dtype.names}
    obs["elev"][10] += 2 * u.deg
    obs["rangerate"][30] += 1 * u.m / u.s
    bad = od.Measurements(
        tracking.time,
        [tracking.stations[name] for name in tracking.station],
        sigma={name: tracking.sigma[name] for name in tracking.sigma.dtype.names},
        **obs,
    )
    filtered = od.kalman(bad, TRUTH, sigma=LOOSE, reject=5, method=method)
    assert np.flatnonzero(filtered.rejected["elev"]).tolist() == [10]
    assert np.flatnonzero(filtered.rejected["azim"]).tolist() == [10]
    assert np.flatnonzero(filtered.rejected["rangerate"]).tolist() == [30]
    assert "2 measurements rejected" in repr(filtered)
    assert filtered.rms < 1.3
    assert abs(filtered.innovations["elev"][10] - 2 * u.deg) < 0.1 * u.deg
    spread = filtered.innovation_sigma["elev"]
    assert spread[10] < 1.2 * max(spread[9], spread[11])
    assert od.kalman(bad, TRUTH, sigma=LOOSE, method=method).rms > 10


def test_continue_from_an_earlier_result(tracking):
    first = tracking.passes()[0]
    later = tracking[tracking.time > first.time[-1]]
    fit = od.fit(first, TRUTH)
    once = od.kalman(later, fit)
    twice = od.kalman(later[20:], od.kalman(later[:20], fit))
    assert (
        np.linalg.norm(once.state.position_vector - twice.state.position_vector)
        < 1 * u.mm
    )
    np.testing.assert_allclose(twice.covariance, once.covariance, rtol=1e-4)
    # sigma, if given, is used instead
    other = od.kalman(later[:1], fit, sigma=LOOSE)
    assert np.all(other.sigma["position"] > once.sigma["position"])


def test_start_from_a_fit_with_drag():
    """The filter uses the coefficient, and doesn't estimate it."""
    forces = tell.dragforce(
        tell.setgravity(2, 0, mass=500 * u.kg), dragcoef=[2.5, True], dragarea=4.0
    )
    low = tell.kepler(
        {
            "altper": 300 * u.km,
            "ecc": 0.002,
            "inc": 30 * u.deg,
            "raan": 30 * u.deg,
            "argper": 0 * u.deg,
            "ta": 0 * u.deg,
        },
        tell.abstime("2026-01-01T00:00:00"),
    )
    tracking = od.simulate(
        low, STATIONS, 9 * u.hour, sigma=SIGMA, step=60 * u.s, seed=1, forceenv=forces
    )
    fit = od.fit(tracking[:-4], low, forceenv=forces, estimate="dragcoef")
    filtered = od.kalman(tracking[:-4], fit)
    assert filtered.covariance.shape == (6, 6)
    assert filtered.forceenv.drag.coefficient == fit.dragcoef
    assert filtered.rms < 1.3


def test_corrections():
    effects = ["refraction", "troposphere", "aberration"]
    sigma = {"angles": 20 * u.arcsec, "radec": 1 * u.arcsec, "range": 5 * u.m}
    real = od.simulate(
        TRUTH,
        STATIONS,
        12 * u.hour,
        sigma=sigma,
        step=60 * u.s,
        seed=1,
        corrections=effects,
    )
    allowed = od.kalman(real, TRUTH, sigma=LOOSE, corrections=effects)
    assert allowed.rms < 1.2
    assert od.kalman(real, TRUTH, sigma=LOOSE).rms > 3
    # Both are against the same measurements: late in the run they are close
    assert np.all(
        np.abs(allowed.innovations["rtasc"] - allowed.residuals["rtasc"])[-5:]
        < 1 * u.arcsec
    )


def test_missing_measurements_are_masked(tracking):
    ranges = od.simulate(
        TRUTH, STATIONS[0], 3 * u.hour, sigma={"range": 5 * u.m}, step=60 * u.s, seed=1
    )
    both = tracking[::2] + ranges
    filtered = od.kalman(both, TRUTH, sigma=LOOSE)
    missing = both.obs["range"].mask
    for values in (filtered.innovations, filtered.innovation_sigma, filtered.residuals):
        assert np.array_equal(values["range"].mask, missing)
    assert 0.7 < filtered.rms < 1.3


def test_unscented_filter_does_better_far_away():
    """From starts about 100 km off, where the motion is far from linear."""
    sigma = {"position": 100 * u.km, "velocity": 100 * u.m / u.s}
    rng = np.random.default_rng(5)
    good = dict.fromkeys(METHODS, 0)
    for seed in range(5):
        tracking = od.simulate(
            TRUTH, STATIONS, 6 * u.hour, sigma=SIGMA, step=60 * u.s, seed=seed
        )
        start = _offset(rng.standard_normal(3) * 100 * u.km)
        for method in METHODS:
            filtered = od.kalman(tracking, start, sigma=sigma, method=method)
            good[method] += filtered.rms < 1.5
    assert good["extended"] <= 1
    assert good["unscented"] >= 4


def test_errors(tracking):
    def run(start=TRUTH, measurements=tracking, **kwargs):
        od.kalman(measurements, start, **{"sigma": LOOSE, **kwargs})

    with pytest.raises(TypeError, match=r"od\.Measurements"):
        run(measurements=[1, 2])
    with pytest.raises(ValueError, match="no measurements"):
        run(measurements=tracking[[]])
    with pytest.raises(ValueError, match="sigma must say how uncertain"):
        run(sigma=None)
    for sigma in (
        1 * u.km,
        {"position": 1 * u.km},
        {"position": 1 * u.km, "velocity": 1 * u.km},
        {"position": 1, "velocity": 1},
    ):
        with pytest.raises(ValueError, match="sigma must have a position"):
            run(sigma=sigma)
    with pytest.raises(ValueError, match="sigma must be positive"):
        run(sigma={"position": 0 * u.km, "velocity": 1 * u.m / u.s})
    with pytest.raises(ValueError, match="noise must have units"):
        run(noise=1e-9)
    with pytest.raises(ValueError, match="noise must be a single number"):
        run(noise=-1e-9 * NOISE)
    with pytest.raises(ValueError, match="method must be"):
        run(method="extanded")
    with pytest.raises(ValueError, match="before the starting state"):
        run(start=od.kalman(tracking, TRUTH, sigma=LOOSE))
    with pytest.raises(ValueError, match="not a correction"):
        run(corrections="ionosphere")
    with pytest.raises(ValueError, match="reject must be a number"):
        run(reject=0)
    unsure = od.Measurements(
        tracking.time[:3], STATIONS[0], azim=1 * u.deg, elev=2 * u.deg
    )
    with pytest.raises(ValueError, match="some of azim has none"):
        run(measurements=unsure)
