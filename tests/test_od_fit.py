"""Batch least squares: a state, its covariance and residuals (#267)."""

import pickle
from dataclasses import replace

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell
from tellurion import od

pytestmark = pytest.mark.requires_orekit_data

TRUTH = tell.sample_orbit("leo2").pvt()
GRAVITY = tell.setgravity(8, 8)
STATIONS = [
    tell.Station(tell.lla(20.7 * u.deg, -156.3 * u.deg, 3 * u.km), "Maui"),
    tell.Station(tell.lla(-7.3 * u.deg, 72.4 * u.deg, 0 * u.km), "Diego Garcia"),
]
SIGMA = {"angles": 20 * u.arcsec, "range": 10 * u.m, "rangerate": 5 * u.cm / u.s}


def _track(duration=6 * u.hour, sigma=SIGMA, seed=1, step=60 * u.s, **kwargs):
    return od.simulate(
        TRUTH, STATIONS, duration, sigma=sigma, seed=seed, step=step, **kwargs
    )


def _offset(state, position=2 * u.km, velocity=2 * u.m / u.s):
    """A start that is wrong by this much in every component."""
    return tell.pvtcart(
        (state.position_vector + position, state.velocity_vector + velocity),
        state.time,
        frame=state.frame,
    )


def _error(state, truth=TRUTH):
    """The six components of a state's error, in meters and m/s."""
    return np.concatenate(
        [
            (state.position_vector - truth.position_vector).to_value(u.m),
            (state.velocity_vector - truth.velocity_vector).to_value(u.m / u.s),
        ]
    )


@pytest.fixture(scope="module")
def tracking():
    return _track()


@pytest.fixture(scope="module")
def fitted(tracking):
    return od.fit(tracking, _offset(TRUTH))


def test_perfect_measurements_give_the_true_orbit():
    """However small the uncertainties, the fit must not stop where it starts."""
    tiny = {
        "angles": 1e-6 * u.arcsec,
        "range": 1 * u.um,
        "rangerate": 1 * u.nm / u.s,
    }
    fit = od.fit(_track(sigma=tiny), _offset(TRUTH))
    np.testing.assert_allclose(_error(fit.state)[:3], 0, atol=1e-3)
    np.testing.assert_allclose(_error(fit.state)[3:], 0, atol=1e-6)


@pytest.mark.slow
def test_errors_agree_with_the_covariance():
    """Over many sets of random errors, the state's error has the covariance
    the fit gives.

    e' P^-1 e then has a chi-squared distribution with 6 degrees of freedom:
    its mean is 6, with a standard deviation of sqrt(12/n) for n sets.
    """
    distances, scaled = [], []
    n = 60
    for seed in range(n):
        fit = od.fit(_track(3 * u.hour, seed=seed), _offset(TRUTH))
        error = _error(fit.state)
        distances.append(error @ np.linalg.solve(fit.covariance, error))
        sigma = np.sqrt(np.diag(fit.covariance))
        scaled.append(error / sigma)
    assert abs(np.mean(distances) - 6) < 4 * np.sqrt(12 / n)
    # Each component too: no bias, and the right spread
    assert np.all(np.abs(np.mean(scaled, axis=0)) < 4 / np.sqrt(n))
    np.testing.assert_allclose(np.std(scaled, axis=0), 1, atol=4 / np.sqrt(2 * n))


def test_residuals_are_measured_minus_computed(tracking, fitted):
    """Against tracking simulated from the fitted state, almost without noise."""
    tiny = {"angles": 1e-7 * u.arcsec, "range": 1 * u.nm, "rangerate": 1 * u.nm / u.s}
    computed = _computed_from(fitted.state, tracking, tiny)
    residuals = fitted.residuals
    assert residuals.dtype.names == ("azim", "elev", "range", "rangerate")
    for name, atol in (("azim", 1e-4), ("elev", 1e-4), ("range", 1e-3)):
        expected = tracking.obs[name] - computed.obs[name]
        if name == "azim":
            expected = (expected + 180 * u.deg) % (360 * u.deg) - 180 * u.deg
        np.testing.assert_allclose(
            residuals[name].value, expected.to_value(residuals[name].unit), atol=atol
        )


def _computed_from(state, tracking, sigma):
    result = od.simulate(state, STATIONS, 6 * u.hour, sigma=sigma, step=60 * u.s)
    assert np.all(abs(result.time - tracking.time).to(u.us) < 1 * u.us)
    return result


def test_rms_is_near_one_when_the_forces_are_right(tracking, fitted):
    sigma = tracking.sigma
    ratios = [
        (fitted.residuals[name] / sigma[name]).to_value(u.one)
        for name in fitted.residuals.dtype.names
    ]
    assert fitted.rms == pytest.approx(np.sqrt(np.mean(np.square(ratios))))
    assert 0.85 < fitted.rms < 1.15


def test_better_forces_fit_better():
    """Tracking under an 8x8 field, which two-body motion can't match."""
    tracking = _track(forceenv=GRAVITY)
    two_body = od.fit(tracking, TRUTH)
    fit = od.fit(tracking, TRUTH, forceenv=GRAVITY)
    assert two_body.rms > 20
    assert 0.85 < fit.rms < 1.15
    error = _error(fit.state)
    assert error @ np.linalg.solve(fit.covariance, error) < 30


def test_the_state_and_its_uncertainty(fitted):
    assert isinstance(fitted.state, tell.PositionVelocityT)
    assert fitted.state.time == TRUTH.time
    assert fitted.state.frame == TRUTH.frame
    tell.propagate(fitted.state, 1 * u.hour)
    assert fitted.covariance.matrix.shape == (6, 6)
    np.testing.assert_array_equal(fitted.covariance.matrix, fitted.covariance.matrix.T)
    assert np.all(np.linalg.eigvalsh(fitted.covariance) > 0)
    diagonal = np.sqrt(np.diag(fitted.covariance))
    np.testing.assert_allclose(fitted.sigma["position"].to_value(u.m), diagonal[:3])
    np.testing.assert_allclose(
        fitted.sigma["velocity"].to_value(u.m / u.s), diagonal[3:]
    )
    assert fitted.iterations > 1
    assert "weighted RMS" in repr(fitted)


@pytest.mark.parametrize("hours", [-1, 2, 8])
def test_the_epoch_may_be_before_during_or_after_the_tracking(tracking, fitted, hours):
    start = tell.propagate(
        TRUTH, [hours] * u.hour, include_init=False, output="pvt"
    ).pvt()[0]
    fit = od.fit(tracking, _offset(start))
    assert fit.state.time == start.time
    assert fit.rms == pytest.approx(fitted.rms, rel=1e-4)
    error = _error(fit.state, start)
    assert error @ np.linalg.solve(fit.covariance, error) < 30


def test_a_start_may_be_an_element_set(tracking, fitted):
    fit = od.fit(tracking, _offset(TRUTH).kepler())
    np.testing.assert_allclose(_error(fit.state, fitted.state), 0, atol=1e-2)


def test_from_gauss_to_a_fit_of_everything(tracking):
    one_pass = tracking.passes()[0]
    first = od.fit(one_pass, od.gauss(one_pass))
    final = od.fit(tracking, first.state)
    assert 0.85 < final.rms < 1.15


def test_sightings_with_different_measurements():
    angles = _track(sigma={"angles": 20 * u.arcsec})
    ranges = _track(sigma={"range": 10 * u.m}, seed=2)
    both = angles[angles.station == "Maui"] + ranges[ranges.station == "Diego Garcia"]
    fit = od.fit(both, _offset(TRUTH))
    assert 0.8 < fit.rms < 1.2
    np.testing.assert_array_equal(fit.residuals.mask["range"], both.station == "Maui")
    table = fit.ephemeris()
    assert np.all(table["range_residual"].mask == (both.station == "Maui"))


def test_residual_table(tracking, fitted):
    table = fitted.ephemeris(elapsed=False, reftime=None)
    assert table.colnames == [
        "time",
        "station",
        "azim_residual",
        "azim_sigma",
        "elev_residual",
        "elev_sigma",
        "range_residual",
        "range_sigma",
        "rangerate_residual",
        "rangerate_sigma",
    ]
    assert len(table) == len(tracking)
    assert table["elev_residual"].unit == table["elev_sigma"].unit == u.arcsec
    np.testing.assert_allclose(table["elev_sigma"].value, 20)
    assert {"elapsed", "from epoch"} <= set(fitted.ephemeris().colnames)


def test_drag_is_used_but_not_estimated():
    """Selecting a drag parameter asks `propagate` for a derivative, not the
    fit for an estimate."""
    drag = tell.dragforce(tell.setgravity(2, 0), "hp", dragcoef=2.2, dragarea=4.0)
    selected = replace(drag, drag=replace(drag.drag, coefficient_selected=True))
    tracking = _track(3 * u.hour, forceenv=drag)
    fits = [od.fit(tracking, TRUTH, forceenv=f) for f in (drag, selected)]
    assert fits[1].covariance.matrix.shape == (6, 6)
    np.testing.assert_array_equal(fits[0].covariance, fits[1].covariance)
    assert 0.75 < fits[0].rms < 1.25  # 84 values: 1 +- 0.08
    assert selected.drag.coefficient_selected


LOW = tell.kepler(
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


def _drag(coefficient, **kwargs):
    gravity = tell.setgravity(2, 0, mass=500 * u.kg)
    return tell.dragforce(gravity, dragcoef=coefficient, dragarea=4.0, **kwargs)


@pytest.fixture(scope="module")
def low_tracking():
    return od.simulate(
        LOW,
        STATIONS,
        9 * u.hour,
        sigma=SIGMA,
        step=60 * u.s,
        seed=1,
        forceenv=_drag(2.5),
    )


def test_drag_coefficient_is_estimated(low_tracking):
    given = _drag([1.0, True])
    fit = od.fit(low_tracking, LOW, forceenv=given, estimate="dragcoef")
    assert abs(fit.dragcoef - 2.5) < 4 * fit.sigma["dragcoef"] < 0.25
    assert 0.75 < fit.rms < 1.25
    assert fit.covariance.matrix.shape == (7, 7)
    assert fit.sigma["dragcoef"] == np.sqrt(fit.covariance.matrix[6, 6])
    assert np.all(np.abs(_error(fit.state, LOW.pvt())) < 5 * _sigmas(fit))
    assert "drag coefficient 2.5" in repr(fit)
    # Only the coefficient differs from the forces that were given
    expected = replace(given, drag=replace(given.drag, coefficient=fit.dragcoef))
    assert fit.forceenv == expected
    assert given.drag.coefficient == 1.0
    assert pickle.loads(pickle.dumps(fit)).dragcoef == fit.dragcoef


def _sigmas(fit):
    return np.sqrt(np.diag(fit.covariance))[:6]


def test_the_start_of_the_drag_coefficient_does_not_matter(low_tracking):
    fits = [
        od.fit(low_tracking, LOW, forceenv=_drag(start), estimate="dragcoef")
        for start in (0.0, 10.0)
    ]
    assert abs(fits[0].dragcoef - fits[1].dragcoef) < 1e-3


def test_a_wrong_drag_coefficient_shows_in_the_rms(low_tracking):
    fixed = od.fit(low_tracking, LOW, forceenv=_drag(2.0))
    assert fixed.rms > 2
    assert fixed.dragcoef is None
    assert fixed.forceenv.drag.coefficient == 2.0
    assert fixed.sigma.dtype.names == ("position", "velocity")


def test_fitted_forces_predict_the_orbit(low_tracking):
    fit = od.fit(low_tracking, LOW, forceenv=_drag(1.0), estimate="dragcoef")
    later = [
        tell.propagate(state, 15 * u.hour, forceenv=forces, output="pvt").pvt()
        for state, forces in ((LOW, _drag(2.5)), (fit.state, fit.forceenv))
    ]
    error = later[1].position_vector - later[0].position_vector
    assert np.linalg.norm(error) < 1 * u.km


@pytest.mark.parametrize(
    "altitude, hours, match",
    [
        (800, 4, "did not converge"),
        (800, 12, "drag coefficient is negative"),
        (1500, 4, "don't determine the orbit"),
    ],
)
def test_drag_coefficient_that_is_not_determined(altitude, hours, match):
    """High up there is too little drag, and the error says so."""
    high = tell.kepler(
        {
            "altper": altitude * u.km,
            "ecc": 0.002,
            "inc": 51.6 * u.deg,
            "raan": 30 * u.deg,
            "argper": 0 * u.deg,
            "ta": 0 * u.deg,
        },
        tell.abstime("2026-01-01T00:00:00"),
    )
    forces = _drag(2.2, atmdensname="hp")
    tracking = od.simulate(
        high,
        STATIONS,
        hours * u.hour,
        sigma={"angles": 1 * u.arcmin},
        step=60 * u.s,
        seed=0,
        forceenv=_drag(2.5, atmdensname="hp"),
    )
    with pytest.raises(ValueError, match=match) as error:
        od.fit(tracking, high, forceenv=forces, estimate="dragcoef")
    assert "may not determine the drag coefficient" in str(error.value)


def test_drag_estimate_errors(tracking, low_tracking):
    with pytest.raises(ValueError, match="forceenv with drag"):
        od.fit(tracking, TRUTH, estimate="dragcoef")
    with pytest.raises(ValueError, match="forceenv with drag"):
        od.fit(tracking, TRUTH, forceenv=GRAVITY, estimate="dragcoef")
    with pytest.raises(ValueError, match="'drag' can't be estimated; use 'dragcoef'"):
        od.fit(tracking, TRUTH, forceenv=_drag(2.2), estimate="drag")
    no_area = tell.dragforce(GRAVITY, dragcoef=2.2, dragarea=0.0)
    with pytest.raises(ValueError, match="area of 0"):
        od.fit(tracking, TRUTH, forceenv=no_area, estimate="dragcoef")
    angles = od.Measurements(
        low_tracking.time[:3],
        STATIONS[0],
        azim=1 * u.deg,
        elev=2 * u.deg,
        sigma={"angles": 1 * u.arcsec},
    )
    with pytest.raises(ValueError, match="at least seven measured values, not 6"):
        od.fit(angles, LOW, forceenv=_drag(2.2), estimate="dragcoef")


def test_pickle(fitted):
    copy = pickle.loads(pickle.dumps(fitted))
    assert copy.state == fitted.state
    assert copy.rms == fitted.rms
    assert copy.measurements == fitted.measurements
    assert np.all(copy.residuals == fitted.residuals)
    np.testing.assert_array_equal(copy.covariance, fitted.covariance)


def test_measurements_that_cannot_give_an_orbit(tracking):
    with pytest.raises(TypeError, match=r"od\.Measurements"):
        od.fit(tracking.obs, TRUTH)
    ranges = od.Measurements(tracking.time, STATIONS[0], range=1000 * u.km)
    with pytest.raises(ValueError, match="some of range has none"):
        od.fit(ranges, TRUTH)
    partly = tracking + ranges[:1]
    with pytest.raises(ValueError, match="some of range has none"):
        od.fit(partly, TRUTH)
    with pytest.raises(ValueError, match="at least six measured values, not 4"):
        od.fit(tracking[:1], TRUTH)
    # Six values, but one direction, distance and rate say nothing new when
    # they are repeated
    same = tracking[[0, 0]]
    with pytest.raises(ValueError, match="don't determine the orbit"):
        od.fit(same, TRUTH)


def test_a_start_too_far_away_says_so(tracking):
    far = tell.sample_orbit("geo1").pvt()
    start = tell.pvtcart(
        (far.position_vector, far.velocity_vector), TRUTH.time, frame=far.frame
    )
    with pytest.raises(ValueError, match="did not converge; use a better starting"):
        od.fit(tracking, start, forceenv=GRAVITY)


def test_point_mass_bodies_are_not_supported(tracking):
    bodies = tell.ForceEnvironment(point_mass_bodies=("earth", "moon"))
    with pytest.raises(ValueError, match="point_mass_bodies"):
        od.fit(tracking, TRUTH, forceenv=bodies)
