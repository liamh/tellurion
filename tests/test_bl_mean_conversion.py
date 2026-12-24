"""Brouwer-Lyddane osculating-to-mean conversion for near-circular orbits.

For leo2 (HST-like, osculating e = 0.0022, i = 28.5 deg) the mean
eccentricity is about 0.0006, comparable to J2's short-period change in
eccentricity. Orekit's undamped fixed-point conversion then cycles between
two mean eccentricities (one iteration eigenvalue has magnitude 1.42);
damping by 0.5 converges.
"""

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell

BL = dict(propagator="brouwer-lyddane")
STM_EVENTS = {"altitude": 125 * u.km, "eclipse": [], "visibility": [], "stm": True}


def _gravity():
    return tell.setgravity(5, 0)


def _vector(pvt):
    return np.r_[
        pvt.position_vector.to_value(u.m), pvt.velocity_vector.to_value(u.m / u.s)
    ]


def test_undamped_conversion_fails_for_leo2(leo2):
    options = tell.IntegratorOptions(mean_conversion_damping=1.0)
    with pytest.raises(ValueError, match="did not converge with damping 1 in 500"):
        tell.prepare(
            leo2["pvt"],
            1 * u.hour,
            forceenv=_gravity(),
            integrator_options=options,
            **BL,
        )


@pytest.mark.parametrize("damping", [None, 0.5])
def test_damped_conversion_reproduces_the_initial_state(leo2, damping):
    options = tell.IntegratorOptions(
        mean_conversion_damping=damping, mean_conversion_tolerance=1e-12
    )
    result = tell.propagate(
        leo2["pvt"],
        [0, 30] * u.min,
        forceenv=_gravity(),
        integrator_options=options,
        include_init=False,
        output="pvt",
        **BL,
    )
    # The mean orbit found converts back to the osculating initial state
    initial = _vector(result.initial_state) - _vector(leo2["pvt"])
    assert np.abs(initial[:3]).max() < 1e-3
    assert np.abs(initial[3:]).max() < 1e-6


@pytest.mark.parametrize("state_type", ["osculating", "mean"])
def test_one_step_and_prepared_agree_for_leo2(leo2, state_type):
    # leo2's mean conversion is marginal: nanometre changes in its initial
    # state decide whether the final state converges in 500 iterations, so
    # allow more, as the error message advises (#71)
    options = dict(
        forceenv=_gravity(),
        state_type=state_type,
        integrator_options=tell.IntegratorOptions(mean_conversion_max_iterations=2000),
        **BL,
    )
    generator = tell.prepare(leo2["pvt"], 1 * u.hour, **options)
    prepared = tell.propagate(
        generator, [20, 40] * u.min, include_init=False, output="pvt"
    )
    direct = tell.propagate(
        leo2["pvt"], [20, 40] * u.min, include_init=False, output="pvt", **options
    )
    for index in range(2):
        np.testing.assert_allclose(
            _vector(direct.states[index]), _vector(prepared[index]), atol=1e-6
        )


@pytest.mark.parametrize("workflow", ["prepare", "one-step"])
def test_leo2_stm_is_rejected_before_propagation(leo2, workflow):
    options = dict(forceenv=_gravity(), events=STM_EVENTS, **BL)
    with pytest.raises(ValueError, match="STM is not available for this orbit"):
        if workflow == "prepare":
            tell.prepare(leo2["pvt"], 30 * u.min, **options)
        else:
            tell.propagate(leo2["pvt"], 30 * u.min, include_init=False, **options)


def test_unconverged_state_reports_value_error():
    """Damping 1, 0.5, 0.25, 0.1 and 0.05 all fail for this state."""
    kepler = tell.kepler(
        {
            "sma": 6918.1366 * u.km,
            "ecc": 0.0015,
            "inc": 28.5 * u.deg,
            "argper": 40 * u.deg,
            "raan": 40 * u.deg,
            "ma": -30 * u.deg,
        },
        tell.abstime("2026-01-01T09:30:00"),
    )
    with pytest.raises(ValueError, match="numerical or DSST"):
        tell.prepare(tell.pvt(kepler), 30 * u.min, forceenv=_gravity(), **BL)
