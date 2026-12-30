"""State transition matrices and drag Jacobians against finite differences (#58)."""

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell

EPOCH = "2025-01-01T00:00:00"
R0 = np.array([6378137.0 + 375e3, 0.0, 0.0])
V0 = np.array([0.0, 4400.0, 6300.0])
STEPS = np.array([1.0, 1.0, 1.0, 1e-3, 1e-3, 1e-3])
STM_EVENTS = {"altitude": 125 * u.km, "eclipse": [], "visibility": [], "stm": True}


def _state(delta=np.zeros(6)):
    return tell.pvtcart(
        ((R0 + delta[:3]) * u.m, (V0 + delta[3:]) * u.m / u.s), tell.abstime(EPOCH)
    )


def _vector(pvt):
    return np.r_[
        pvt.position_vector.to_value(u.m), pvt.velocity_vector.to_value(u.m / u.s)
    ]


def _final(initial, duration, **options):
    result = tell.propagate(
        initial, duration, include_init=False, output="pvt", **options
    )
    return _vector(result.final_state), result.final_derivatives


def _finite_difference_stm(duration, **options):
    columns = []
    for index, step in enumerate(STEPS):
        delta = np.zeros(6)
        delta[index] = step
        plus, _ = _final(_state(delta), duration, **options)
        minus, _ = _final(_state(-delta), duration, **options)
        columns.append((plus - minus) / (2 * step))
    return np.array(columns).T


def _relative_error(actual, expected):
    return np.abs(actual - expected).max() / np.abs(expected).max()


@pytest.fixture(scope="module")
def brouwer_lyddane():
    # A tight conversion tolerance, so that the finite differences of the
    # trajectory follow the exact osculating-to-mean map the STM differentiates.
    options = dict(
        propagator="brouwer-lyddane",
        forceenv=tell.setgravity(6, 0),
        integrator_options=tell.IntegratorOptions(mean_conversion_tolerance=1e-11),
    )
    return options, _finite_difference_stm(30 * u.min, **options)


def test_brouwer_lyddane_one_step_stm_matches_finite_differences(brouwer_lyddane):
    options, expected = brouwer_lyddane
    _, derivatives = _final(_state(), 30 * u.min, events=STM_EVENTS, **options)
    assert _relative_error(derivatives.stm, expected) < 1e-6


def test_brouwer_lyddane_prepared_stm_matches_finite_differences(brouwer_lyddane):
    options, expected = brouwer_lyddane
    generator = tell.prepare(_state(), 30 * u.min, events=STM_EVENTS, **options)
    assert _relative_error(generator["final"]["stm"], expected) < 1e-6


def test_brouwer_lyddane_trajectory_matches_mean_initialization():
    """Building from the osculating orbit does not move the trajectory."""
    from tellurion.ork import ensure_orekit_initialized

    ensure_orekit_initialized()
    from org.orekit.propagation import PropagationType
    from org.orekit.propagation.analytical import BrouwerLyddanePropagator

    from tellurion.ork import convert, force
    from tellurion.ork.prop import _DEFAULT_MEAN_TOLERANCE, _convert_to_orbit

    forceenv = force._view_environment(
        force._resolve_environment(tell.setgravity(6, 0))
    )
    orbit = _convert_to_orbit(_state(), forceenv)
    provider = forceenv.gravity_unnormalized
    options = tell.IntegratorOptions()
    mean = BrouwerLyddanePropagator.computeMeanOrbit(
        orbit,
        provider,
        provider.onDate(orbit.getDate()),
        0.0,
        _DEFAULT_MEAN_TOLERANCE,
        options.mean_conversion_max_iterations,
    )
    reference = BrouwerLyddanePropagator(mean, provider, PropagationType.MEAN, 0.0)
    final = reference.propagate(orbit.getDate().shiftedBy(1800.0))
    expected = _vector(convert._pvt(final))
    actual, _ = _final(
        _state(),
        30 * u.min,
        propagator="brouwer-lyddane",
        forceenv=tell.setgravity(6, 0),
    )
    assert np.abs(actual[:3] - expected[:3]).max() < 1e-4
    assert np.abs(actual[3:] - expected[3:]).max() < 1e-7


def _drag(area=3.0, coefficient=2.2, select_area=True, select_coefficient=False):
    return tell.dragforce(
        tell.setgravity(2, 0),
        "hp",
        dragcoef=[coefficient, select_coefficient],
        dragarea=[area, select_area],
    )


def _drag_final(**drag):
    return _final(_state(), 30 * u.min, propagator="numerical", forceenv=_drag(**drag))[
        0
    ]


@pytest.fixture(scope="module")
def drag_finite_differences():
    area = (_drag_final(area=3.03) - _drag_final(area=2.97)) / 0.06
    coefficient = (
        _drag_final(coefficient=2.222) - _drag_final(coefficient=2.178)
    ) / 0.044
    return {"drag area": area, "drag coefficient": coefficient}


@pytest.mark.parametrize(
    "selected",
    [
        {"select_area": True, "select_coefficient": False},
        {"select_area": False, "select_coefficient": True},
        {"select_area": True, "select_coefficient": True},
    ],
)
def test_drag_jacobian_matches_finite_differences(drag_finite_differences, selected):
    options = dict(propagator="numerical", forceenv=_drag(**selected))
    _, derivatives = _final(_state(), 30 * u.min, **options)
    expected_names = tuple(
        name
        for name, flag in (
            ("drag area", selected["select_area"]),
            ("drag coefficient", selected["select_coefficient"]),
        )
        if flag
    )
    assert sorted(derivatives.parameter_names) == sorted(expected_names)
    for column, name in enumerate(derivatives.parameter_names):
        np.testing.assert_allclose(
            derivatives.parameter_jacobian[:, column],
            drag_finite_differences[name],
            rtol=1e-3,
        )

    generator = tell.prepare(_state(), 30 * u.min, **options)
    assert generator["final"]["parameter names"] == derivatives.parameter_names
    np.testing.assert_allclose(
        generator["final"]["parameters jacobian"],
        derivatives.parameter_jacobian,
        rtol=1e-9,
    )


TLE = [
    "1 25544U 98067A   24306.50000000  .00001234  00000-0  23456-4 0  9991",
    "2 25544  51.6436 150.1234 0001234  90.1234 270.0123 15.49567890123456",
]


@pytest.mark.parametrize(
    "propagator,drag,message",
    [
        ("dsst", False, "derivatives are not supported"),
        ("dsst", True, "derivatives are not supported"),
        ("sgp4", False, "derivatives are not supported"),
        ("brouwer-lyddane", True, "drag parameter derivatives"),
        ("keplerian", True, "drag parameter derivatives"),
    ],
)
@pytest.mark.parametrize("workflow", ["prepare", "one-step"])
def test_unsupported_derivatives_are_rejected(propagator, drag, message, workflow):
    if propagator == "sgp4":
        initial = tell.MeanElementSetT(
            {}, tell.abstime("2024-11-01T12:00:00"), TLE, "SGP4", {}
        )
    else:
        initial = _state()
    options = {"propagator": propagator}
    if drag:
        options["forceenv"] = tell.dragforce(
            tell.setgravity(5, 0), "hp", dragcoef=[2.2, True]
        )
    else:
        options["events"] = STM_EVENTS
        if propagator == "dsst":
            options["forceenv"] = tell.setgravity(2, 0)
    with pytest.raises(ValueError, match=message):
        if workflow == "prepare":
            tell.prepare(initial, 10 * u.min, **options)
        else:
            tell.propagate(initial, 10 * u.min, include_init=False, **options)
