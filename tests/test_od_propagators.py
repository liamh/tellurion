"""Orbit fits with other propagators, of TLEs, and how they converge (#44)."""

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell
from tellurion import od

pytestmark = pytest.mark.requires_orekit_data

TRUTH = tell.sample_orbit("leo2").pvt()
GRAVITY = tell.setgravity(5, 5)
STATIONS = [
    tell.Station(tell.lla(20.7 * u.deg, -156.3 * u.deg, 3 * u.km), "Maui"),
    tell.Station(tell.lla(-7.3 * u.deg, 72.4 * u.deg, 0 * u.km), "Diego Garcia"),
]
SIGMA = {"angles": 20 * u.arcsec, "range": 10 * u.m}
SATELLITE = tell.MeanElementSetT(
    tle="""SENTINEL 3A
1 41335U 16011A   26075.29441245  .00000119  00000-0  67121-4 0  9998
2 41335  98.6216 143.9843 0001241  96.1282 264.0040 14.26736471524815"""
)


def _offset(state, position=2 * u.km, velocity=2 * u.m / u.s):
    return tell.pvtcart(
        (state.position_vector + position, state.velocity_vector + velocity),
        state.time,
        frame=state.frame,
    )


def _distance(state, other):
    return np.linalg.norm(state.position_vector - other.position_vector).to(u.m)


def _z(fit, truth):
    """The fit's error, in the number of sigmas of a chi-square with 6 numbers."""
    error = np.concatenate(
        [
            (fit.state.position_vector - truth.position_vector).to_value(u.m),
            (fit.state.velocity_vector - truth.velocity_vector).to_value(u.m / u.s),
        ]
    )
    return error @ np.linalg.solve(fit.covariance.matrix[:6, :6], error)


def _sgp4(elements=SATELLITE):
    return tell.propagate(elements, 0 * u.s, output="pvt").pvt()


@pytest.fixture(scope="module")
def tracking():
    return od.simulate(
        TRUTH,
        STATIONS,
        6 * u.hour,
        sigma=SIGMA,
        forceenv=GRAVITY,
        step=2 * u.min,
        seed=1,
    )


@pytest.fixture(scope="module")
def numerical(tracking):
    return od.fit(tracking, _offset(TRUTH), forceenv=GRAVITY)


@pytest.fixture(scope="module")
def satellite_tracking():
    return od.simulate(
        SATELLITE, STATIONS, 2 * u.day, sigma=SIGMA, step=2 * u.min, seed=2
    )


@pytest.fixture(scope="module")
def tle_fit(satellite_tracking):
    return od.fit(satellite_tracking, SATELLITE)


def test_dsst_agrees_with_numerical(tracking, numerical):
    dsst = od.fit(tracking, _offset(TRUTH), forceenv=GRAVITY, propagator="dsst")
    assert numerical.propagator == "numerical"
    assert dsst.propagator == "dsst"
    assert dsst.rms < 1.3
    assert dsst.mean_elements is None
    # DSST leaves out some short-period motion, of some 10 m
    assert _distance(dsst.state, numerical.state) < 50 * u.m
    # Its elements have been turned into a Cartesian state, and so has their
    # covariance
    np.testing.assert_allclose(
        dsst.covariance.matrix, numerical.covariance.matrix, rtol=0.05
    )


def test_dsst_finds_its_own_orbit():
    """With perfect measurements, the residuals are zero."""
    states = tell.propagate(
        TRUTH,
        np.arange(0, 181, 10) * u.min,
        forceenv=GRAVITY,
        propagator="dsst",
        state_type="osculating",
        output="pvt",
    ).pvt()
    positions = od.Measurements(
        states.time,
        position=states.position_vector,
        frame=states.frame,
        sigma={"position": 1 * u.m},
    )
    fit = od.fit(positions, _offset(TRUTH), forceenv=GRAVITY, propagator="dsst")
    assert fit.rms < 1e-2
    assert _distance(fit.state, TRUTH) < 5 * u.cm


@pytest.mark.slow
def test_dsst_finds_a_drag_coefficient():
    drag = tell.dragforce(tell.setgravity(2, 0), dragcoef=2.2)
    states = tell.propagate(
        TRUTH,
        np.arange(0, 1441, 30) * u.min,
        forceenv=drag,
        propagator="dsst",
        state_type="osculating",
        output="pvt",
    ).pvt()
    positions = od.Measurements(
        states.time,
        position=states.position_vector,
        frame=states.frame,
        sigma={"position": 10 * u.m},
    )
    guess = tell.dragforce(tell.setgravity(2, 0), dragcoef=1.5)
    fit = od.fit(
        positions, TRUTH, forceenv=guess, propagator="dsst", estimate="dragcoef"
    )
    assert abs(fit.dragcoef - 2.2) < 0.05


def test_two_body_motion_in_a_gravity_field(tracking):
    two_body = od.fit(tracking, TRUTH, forceenv=GRAVITY, propagator="keplerian")
    assert two_body.propagator == "keplerian"
    plain = od.fit(tracking, TRUTH)
    assert plain.propagator == "keplerian"
    assert two_body.rms == pytest.approx(plain.rms, rel=1e-6)


def test_fits_a_tle(tle_fit):
    assert tle_fit.propagator == "sgp4"
    assert 0.8 < tle_fit.rms < 1.2
    elements = tle_fit.mean_elements
    assert elements.scdata["catid"] == 41335
    assert elements.scdata["name"] == "SENTINEL 3A"
    assert elements.time == SATELLITE.time
    # 16.8 would be exceeded once in 100 times; rounding the TLE adds to it
    assert _z(tle_fit, _sgp4()) < 30
    # B* is as it was
    assert elements.els["B"] == SATELLITE.els["B"]


def test_the_state_and_covariance_of_a_tle_are_in_the_usual_frame(tle_fit):
    assert tle_fit.state.frame.axes == "EME2000"
    assert _distance(tle_fit.state, _sgp4(tle_fit.mean_elements)) < 1 * u.mm
    moved = tell.propagate(tle_fit.mean_elements, 1 * u.hour, output="pvt").pvt()
    assert moved.frame == tle_fit.state.frame


def test_finds_bstar(satellite_tracking):
    wrong = [SATELLITE.tle[0].replace(" 67121-4", " 00000-0"), SATELLITE.tle[1]]
    wrong[0] = wrong[0][:68] + str(
        sum(int(c) if c.isdecimal() else c == "-" for c in wrong[0][:68]) % 10
    )
    fit = od.fit(satellite_tracking, tell.MeanElementSetT(tle=wrong), estimate="bstar")
    found, sigma = fit.parameters["bstar"], fit.sigma["bstar"]
    assert found.unit == sigma.unit == u.earthRad**-1
    assert sigma.value < 2e-5
    assert abs(found.value - 6.7121e-5) < 4 * sigma.value
    assert fit.covariance.names[-1] == "bstar"
    assert "bstar" in repr(fit)
    with pytest.raises(ValueError, match=r"B\* can't be propagated"):
        fit.covariance.propagate(1 * u.hour)


def test_a_tle_from_a_state(satellite_tracking, tle_fit):
    """Without a TLE to start from, with a B* of zero."""
    start = _offset(_sgp4())
    # Not at a time that a TLE can have
    start = tell.propagate(start, 0.3 * u.ms, output="pvt").pvt()
    fit = od.fit(satellite_tracking, start, propagator="sgp4")
    assert abs(fit.state.time - start.time) < 0.5 * u.ms
    assert fit.state.time == fit.mean_elements.time
    assert fit.mean_elements.scdata["catid"] == 99999
    assert _distance(fit.state, tle_fit.state) < 500 * u.m


@pytest.mark.parametrize("name", ["leo1", "geo1", "ell1", "gps1"])
def test_a_tle_follows_another_orbit(name):
    orbit = tell.sample_orbit(name)
    states = tell.propagate(
        orbit, np.arange(0, 25) * u.hour, forceenv=GRAVITY, output="pvt"
    ).pvt()
    positions = od.Measurements(
        states.time,
        position=states.position_vector,
        frame=states.frame,
        sigma={"position": 1 * u.km},
    )
    fit = od.fit(positions, orbit, propagator="sgp4")
    # The TLE's epoch is rounded, so it can be just after the first time
    later = states[1:]
    predicted = tell.propagate(
        fit.mean_elements, later.time, include_init=False, output="pvt"
    ).pvt()
    off = np.linalg.norm(predicted.position_vector - later.position_vector, axis=1)
    # SGP4 doesn't follow any orbit better than this, and some much worse
    assert off.max() < (20 if name == "ell1" else 5) * u.km
    np.testing.assert_allclose(
        np.linalg.norm(fit.residuals["position"][1:], axis=1).to_value(u.m),
        off.to_value(u.m),
        atol=0.01,
    )


def test_the_epoch_can_be_in_the_middle(tracking, numerical):
    middle = tell.propagate(
        numerical.state, 3 * u.hour, forceenv=GRAVITY, output="pvt"
    ).pvt()
    for name, far in (("dsst", 50), ("sgp4", 2000)):
        fit = od.fit(tracking, middle, forceenv=GRAVITY, propagator=name)
        assert _distance(fit.state, middle) < far * u.m


def test_what_cannot_be_fitted(tracking):
    with pytest.raises(ValueError, match="Brouwer-Lyddane"):
        od.fit(tracking, TRUTH, forceenv=GRAVITY, propagator="brouwer-lyddane")
    with pytest.raises(ValueError, match="must be one of 'auto', 'keplerian'"):
        od.fit(tracking, TRUTH, propagator="cowell")
    with pytest.raises(ValueError, match="needs a gravity field"):
        od.fit(
            tracking,
            TRUTH,
            forceenv=tell.ForceEnvironment(gravity_degree=None, gravity_order=None),
            propagator="dsst",
        )
    with pytest.raises(ValueError, match="mean elements for SGP4"):
        od.fit(tracking, SATELLITE, forceenv=GRAVITY, propagator="numerical")
    with pytest.raises(ValueError, match="no 'bstar' to estimate; it is for 'sgp4'"):
        od.fit(tracking, TRUTH, estimate="bstar")
    with pytest.raises(ValueError, match="different propagators"):
        od.fit(
            tracking,
            TRUTH,
            forceenv=tell.dragforce(GRAVITY),
            estimate=["bstar", "dragcoef"],
        )
    series = tell.MeanElementSetT(tle=SATELLITE.tle + SATELLITE.tle)
    with pytest.raises(ValueError, match="one TLE, not a series"):
        od.fit(tracking, series)


@pytest.mark.parametrize("optimizer", ["levenberg-marquardt", "gauss-newton"])
def test_history(tracking, numerical, optimizer):
    start = _offset(TRUTH)
    fit = od.fit(tracking, start, forceenv=GRAVITY, optimizer=optimizer)
    assert _distance(fit.state, numerical.state) < 1 * u.cm
    history = fit.history
    assert len(history) == fit.iterations + 1
    np.testing.assert_allclose(
        history["position"][0].to_value(u.km), start.position_vector.to_value(u.km)
    )
    np.testing.assert_allclose(
        history["velocity"][-1].to_value(u.km / u.s),
        fit.state.velocity_vector.to_value(u.km / u.s),
        atol=1e-9,
    )
    assert history["rms"][0] > 100
    # The second is another orbit than the first
    assert history["rms"][1] < history["rms"][0] / 2
    assert history["rms"][-1].value == pytest.approx(fit.rms, rel=1e-6)
    residuals = fit.residual_history
    assert residuals.dtype.names == fit.residuals.dtype.names
    for name in residuals.dtype.names:
        assert residuals[name].shape == (len(history), len(tracking))
        assert residuals[name].unit == fit.residuals[name].unit
        np.testing.assert_allclose(
            residuals[name][-1].value, fit.residuals[name].value, atol=1e-3
        )


def test_residual_history_of_positions_is_in_their_frame():
    """And is masked where there is no measurement, or a rejected one."""
    positions = od.simulate(
        TRUTH, None, 2 * u.hour, sigma={"position": 10 * u.m}, step=10 * u.min, seed=1
    )
    rotating = tell.FrameDescriptor("Earth", "TOD")
    states = tell.propagate(
        TRUTH, positions.time, include_init=False, output="pvt"
    ).pvt()
    vectors = states.transform_to(rotating).position_vector
    vectors[3] += 5 * u.km
    turned = od.Measurements(
        positions.time, position=vectors, frame=rotating, sigma={"position": 10 * u.m}
    )
    fit = od.fit(turned, TRUTH, reject=5)
    assert np.flatnonzero(fit.rejected["position"]).tolist() == [3]
    history = fit.residual_history["position"]
    assert history.shape == (len(fit.history), 13, 3)
    assert not history.mask[0].any()
    assert history.mask[-1][3].all()
    good = np.arange(13) != 3
    np.testing.assert_allclose(
        history[-1][good].unmasked.to_value(u.m),
        fit.residuals["position"][good].to_value(u.m),
        atol=1e-3,
    )
    np.testing.assert_allclose(
        history[0][3].unmasked.to_value(u.km), 5 * np.ones(3), atol=0.01
    )


def test_tolerance_and_max_iterations(tracking, numerical):
    start = _offset(TRUTH)
    loose = od.fit(tracking, start, forceenv=GRAVITY, tolerance=100 * u.m)
    assert loose.iterations < numerical.iterations
    with pytest.raises(ValueError, match=r"did not converge; .*after 2 iterations"):
        od.fit(tracking, start, forceenv=GRAVITY, max_iterations=2)
    for bad in (0 * u.m, 1e-3, 1 * u.s, np.nan * u.m, [1, 2] * u.m, "little"):
        with pytest.raises(ValueError, match="tolerance must be a positive length"):
            od.fit(tracking, start, tolerance=bad)
    for bad in (0, 2.5, True, None):
        with pytest.raises(ValueError, match="max_iterations must be a whole number"):
            od.fit(tracking, start, max_iterations=bad)
    with pytest.raises(ValueError, match="optimizer must be 'levenberg-marquardt'"):
        od.fit(tracking, start, optimizer="newton")
