"""The covariance of a state, in other forms and at other times."""

import pickle

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell
from tellurion import od

ORBIT = tell.sample_orbit("leo2")
STATE = ORBIT.pvt()
GRAVITY = tell.setgravity(8, 8)


def _matrix(size=6, seed=0):
    """A covariance of about 10 m and 1 cm/s, with correlations."""
    factors = np.random.default_rng(seed).standard_normal((size, 2 * size))
    scale = np.array([10.0] * 3 + [0.01] * 3 + [0.05] * (size - 6))
    return factors @ factors.T / (2 * size) * np.outer(scale, scale)


@pytest.fixture(scope="module")
def covariance():
    return od.Covariance(STATE, _matrix())


def _samples(matrix, count=2000):
    """States that scatter around STATE, and their mean exactly STATE."""
    rng = np.random.default_rng(1)
    offsets = rng.multivariate_normal(np.zeros(6), matrix, count, method="cholesky")
    offsets -= offsets.mean(axis=0)
    return offsets, np.cov(offsets.T, bias=True)


def _moved(offset):
    return tell.pvtcart(
        (
            STATE.position_vector + offset[:3] * u.m,
            STATE.velocity_vector + offset[3:] * u.m / u.s,
        ),
        STATE.time,
        frame=STATE.frame,
    )


def _vector(state):
    return np.concatenate(
        [
            state.position_vector.to_value(u.m),
            state.velocity_vector.to_value(u.m / u.s),
        ]
    )


def _derivatives(function):
    """Numerical derivatives of a function of the state."""
    columns = []
    for column, step in enumerate([10.0] * 3 + [0.01] * 3):
        offset = np.zeros(6)
        offset[column] = step
        difference = function(_moved(offset)) - function(_moved(-offset))
        columns.append(difference / (2 * step))
    return np.array(columns).T


def _close(found, expected, tolerance=1e-4):
    """Compare matrices relative to the uncertainties."""
    scale = np.sqrt(np.diag(expected))
    np.testing.assert_allclose(
        found / np.outer(scale, scale),
        expected / np.outer(scale, scale),
        atol=tolerance,
    )


def test_values(covariance):
    assert covariance.form == "EME2000"
    assert covariance.names == ("x", "y", "z", "vx", "vy", "vz")
    assert covariance.state == STATE
    assert covariance.time == STATE.time
    np.testing.assert_array_equal(covariance.matrix, _matrix())
    np.testing.assert_array_equal(np.asarray(covariance), _matrix())
    deviations = np.sqrt(np.diag(_matrix()))
    np.testing.assert_allclose(
        covariance.sigma["position"].to_value(u.m), deviations[:3]
    )
    np.testing.assert_allclose(
        covariance.sigma["velocity"].to_value(u.m / u.s), deviations[3:]
    )
    correlation = covariance.correlation
    np.testing.assert_allclose(np.diag(correlation), 1)
    assert np.all(np.abs(correlation) < 1 + 1e-12)
    assert "position" in repr(covariance)
    # The matrix is a copy
    covariance.matrix[0, 0] = 0
    assert covariance.matrix[0, 0] == _matrix()[0, 0]


@pytest.mark.parametrize("form, relative", [("LVLH", tell.lvlh), ("NTW", tell.ntw)])
def test_local_axes_agree_with_relative_states(covariance, form, relative):
    derivatives = _derivatives(lambda state: _vector(relative(state, STATE)))
    expected = derivatives @ _matrix() @ derivatives.T
    _close(covariance.to(form).matrix, expected)
    assert covariance.to(form).form == form
    assert covariance.to(form.lower()) == covariance.to(form)


@pytest.mark.parametrize("axes", ["GCRF", "TEME", "TOD", "MOD", "ITRF"])
def test_other_frames_agree_with_transformed_states(covariance, axes):
    frame = (
        tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)
        if axes == "ITRF"
        else tell.FrameDescriptor("Earth", axes)
    )
    derivatives = _derivatives(lambda state: _vector(state.transform_to(frame)))
    found = covariance.to(axes)
    _close(found.matrix, derivatives @ _matrix() @ derivatives.T)
    assert found.form == axes
    assert covariance.to(frame) == found


@pytest.mark.parametrize("kind", ["kepler", "equinoctial", "circular"])
def test_elements_agree_with_element_sets(covariance, kind):
    found = covariance.to(kind)

    def elements(state):
        values = getattr(state, kind)().elements
        return np.array(
            [
                values[name].to_value(
                    u.m if name == "sma" else u.rad if values[name].unit == u.deg else 1
                )
                for name in found.names
            ]
        )

    derivatives = _derivatives(elements)
    _close(found.matrix, derivatives @ _matrix() @ derivatives.T, 1e-3)
    sigma = found.sigma
    assert sigma.dtype.names == found.names
    assert sigma["sma"].unit == u.m
    np.testing.assert_allclose(
        sigma["sma"].value, np.sqrt(found.matrix[0, 0]), rtol=1e-12
    )
    if kind == "kepler":
        assert sigma["inc"].unit == u.deg
        np.testing.assert_allclose(
            sigma["inc"].to_value(u.rad), np.sqrt(found.matrix[2, 2])
        )


@pytest.mark.parametrize("form", ["LVLH", "NTW", "TEME", "ITRF", "kepler"])
def test_a_matrix_may_be_given_in_any_form(covariance, form):
    given = od.Covariance(STATE, covariance.to(form).matrix, form)
    assert given.form == form
    _close(given.to("EME2000").matrix, _matrix(), 1e-6)


def test_propagate_agrees_with_scattered_states():
    """The spread of many states, each propagated on its own."""
    offsets, sampled = _samples(_matrix(), 60)
    times = [45, 90] * u.min
    found = od.Covariance(STATE, sampled).propagate(times, forceenv=GRAVITY)
    assert len(found) == 2
    later = np.array(
        [
            [
                _vector(state)
                for state in tell.propagate(
                    _moved(offset),
                    times,
                    include_init=False,
                    forceenv=GRAVITY,
                    output="pvt",
                ).pvt()
            ]
            for offset in offsets
        ]
    )
    for index in range(2):
        _close(found[index].matrix, np.cov(later[:, index].T, bias=True), 2e-3)
    assert np.all(found.time == STATE.time + times)


def test_propagate_keeps_the_form_and_goes_back(covariance):
    there = covariance.to("LVLH").propagate(1 * u.hour)
    assert there.form == "LVLH"
    assert there == covariance.propagate(STATE.time + 1 * u.hour).to("LVLH")
    _close(there.propagate(-1 * u.hour).to("EME2000").matrix, _matrix(), 1e-5)
    # Along the track, the error grows with every orbit
    radial, along, cross = there.sigma["position"]
    assert along > 5 * cross
    assert along > 2 * radial


def _growth(start, end):
    """The state transition matrix between these seconds, by differences."""

    def after(seconds):
        """Each column is the change in the state per unit change of STATE."""
        if seconds == 0:
            return np.eye(6)
        return _derivatives(
            lambda state: _vector(
                tell.propagate(
                    state, seconds * u.s, include_init=False, output="pvt"
                ).pvt()
            ).ravel()
        )

    return after(end) @ np.linalg.inv(after(start))


def test_noise_makes_it_less_certain(covariance):
    noise = 1e-8 * u.m**2 / u.s**3
    plain = covariance.propagate([0, 30] * u.min)
    noisy = covariance.propagate([0, 30] * u.min, noise=noise)
    assert np.array_equal(plain.matrix[0], noisy.matrix[0])
    # Each moment's random change in velocity grows until the end. Add them up with
    # Simpson's rule, and get the growth by differences.
    nodes = np.linspace(0, 1800, 13)
    weights = np.array([1, *[4, 2] * 5, 4, 1]) * nodes[1] / 3
    expected = np.zeros((6, 6))
    for elapsed, weight in zip(nodes, weights, strict=True):
        growth = _growth(elapsed, 1800)[:, 3:]
        expected += 1e-8 * weight * growth @ growth.T
    # The package adds it up in steps of a minute, each on a straight line, which is
    # good to about 0.2%
    _close(noisy.matrix[1] - plain.matrix[1], expected, 3e-3)
    # In two steps, it is the same
    steps = covariance.propagate(15 * u.min, noise=noise).propagate(
        15 * u.min, noise=noise
    )
    _close(steps.matrix, noisy.matrix[1], 1e-3)
    with pytest.raises(ValueError, match="only for later times"):
        covariance.propagate(-10 * u.min, noise=noise)


def test_series(covariance):
    series = covariance.propagate([1, 2, 3] * u.hour).to("LVLH")
    assert len(series) == 3
    assert series.sigma["position"].shape == (3, 3)
    assert series[1].matrix.shape == (6, 6)
    assert series[1] == covariance.propagate(2 * u.hour).to("LVLH") or np.allclose(
        series[1].matrix, covariance.propagate(2 * u.hour).to("LVLH").matrix, rtol=1e-6
    )
    assert series[1:].form == "LVLH"
    assert len(series[1:]) == 2
    table = series.ephemeris()
    assert table.colnames[-2:] == ["position_sigma", "velocity_sigma"]
    assert len(covariance.ephemeris(elapsed=False, reftime=None)) == 1
    assert "3 states" in repr(series)
    with pytest.raises(ValueError, match="covariance of one state"):
        series.propagate(1 * u.hour)
    with pytest.raises(TypeError, match="has no length"):
        len(covariance)
    with pytest.raises(TypeError, match="use covariance.matrix"):
        covariance[0]


def test_drag_coefficient():
    """A fit's uncertain drag coefficient makes its prediction uncertain."""
    forces = tell.dragforce(
        tell.setgravity(2, 0, mass=500 * u.kg), dragcoef=2.5, dragarea=4.0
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
    stations = [
        tell.Station(tell.lla(20.7 * u.deg, -156.3 * u.deg, 3 * u.km), "Maui"),
        tell.Station(tell.lla(-7.3 * u.deg, 72.4 * u.deg, 0 * u.km), "Diego Garcia"),
    ]
    tracking = od.simulate(
        low,
        stations,
        9 * u.hour,
        sigma={"angles": 20 * u.arcsec, "rangerate": 5 * u.cm / u.s},
        step=60 * u.s,
        seed=1,
        forceenv=forces,
    )
    fit = od.fit(tracking, low, forceenv=forces, estimate="dragcoef")
    assert fit.covariance.names[-1] == "dragcoef"
    later = fit.covariance.propagate(12 * u.hour, forceenv=fit.forceenv)
    assert later.sigma["dragcoef"] == pytest.approx(fit.sigma["dragcoef"])
    # By differences: one sigma more drag moves the satellite this far
    size = fit.sigma["dragcoef"].value

    def position(coefficient):
        drag = tell.dragforce(
            tell.setgravity(2, 0, mass=500 * u.kg), dragcoef=coefficient, dragarea=4.0
        )
        return (
            tell.propagate(fit.state, 12 * u.hour, forceenv=drag, output="pvt")
            .pvt()
            .position_vector.to_value(u.m)
        )

    moved = (position(fit.dragcoef + size) - position(fit.dragcoef - size)) / 2
    only = np.zeros((7, 7))
    only[6, 6] = size**2
    alone = od.Covariance(fit.state, only, _parameters=("dragcoef",)).propagate(
        12 * u.hour, forceenv=fit.forceenv
    )
    np.testing.assert_allclose(
        alone.sigma["position"].to_value(u.m),
        np.abs(moved),
        atol=0.02 * np.linalg.norm(moved),
    )
    assert later.to("kepler").sigma["sma"] > 0 * u.m
    with pytest.raises(ValueError, match="forceenv=fit.forceenv"):
        fit.covariance.propagate(1 * u.hour)


def test_start_a_filter():
    tracking = od.simulate(
        ORBIT,
        tell.Station(tell.lla(20.7 * u.deg, -156.3 * u.deg, 3 * u.km), "Maui"),
        3 * u.hour,
        sigma={"angles": 20 * u.arcsec, "range": 10 * u.m},
        step=60 * u.s,
        seed=1,
    )
    start = od.Covariance(STATE, np.diag([1e6] * 3 + [1.0] * 3))
    sigma = {"position": 1 * u.km, "velocity": 1 * u.m / u.s}
    filtered = od.kalman(tracking, start.to("LVLH"))
    expected = od.kalman(tracking, STATE, sigma=sigma)
    _close(filtered.covariance.matrix, expected.covariance.matrix)
    with pytest.raises(ValueError, match="leave out sigma"):
        od.kalman(tracking, start, sigma=sigma)
    # The filter's result is one covariance for each sighting
    assert len(filtered.covariances.to("LVLH")) == len(tracking)
    with pytest.raises(ValueError, match="covariance of one state"):
        od.kalman(tracking, filtered.covariances)


@pytest.mark.parametrize("form", [None, "LVLH", "kepler", "ITRF"])
def test_pickle_and_hdf5(covariance, form, tmp_path):
    original = covariance if form is None else covariance.to(form)
    assert pickle.loads(pickle.dumps(original)) == original
    hdf5 = pytest.importorskip("fsc.hdf5_io")
    for name, value in {
        "one": original,
        "series": original.propagate([1, 2] * u.hour),
    }.items():
        hdf5.save(value, tmp_path / f"{name}.hdf5")
        loaded = hdf5.load(tmp_path / f"{name}.hdf5")
        assert loaded.form == value.form
        np.testing.assert_array_equal(loaded.matrix, value.matrix)
        np.testing.assert_array_equal(
            loaded.to("EME2000").matrix, value.to("EME2000").matrix
        )


def test_errors(covariance):
    with pytest.raises(TypeError, match=r"pvt\(\) method"):
        od.Covariance(ORBIT, _matrix())
    with pytest.raises(ValueError, match=r"shape \(6, 6\)"):
        od.Covariance(STATE, np.eye(3))
    with pytest.raises(ValueError, match="must be finite"):
        od.Covariance(STATE, np.full((6, 6), np.nan))
    with pytest.raises(ValueError, match="can't be negative"):
        od.Covariance(STATE, -np.eye(6))
    lopsided = np.eye(6)
    lopsided[0, 1] = 0.5
    with pytest.raises(ValueError, match="symmetric"):
        od.Covariance(STATE, lopsided)
    lopsided[1, 0] = lopsided[0, 1] = 2
    with pytest.raises(ValueError, match="larger than the product"):
        od.Covariance(STATE, lopsided)
    with pytest.raises(ValueError, match="'RTN' is not a form"):
        covariance.to("RTN")
