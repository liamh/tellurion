"""Batch least squares with Orekit: fit an orbit to measurements."""

import dataclasses

import astropy.units as u
import numpy as np

from tellurion.core.fit import Fit, _residuals
from tellurion.core.force import ForceEnvironment
from tellurion.core.integrator import IntegratorOptions
from tellurion.core.measurements import Measurements, _fields, _mask
from tellurion.ork import convert, ensure_orekit_initialized, force, prop
from tellurion.ork.measurements import _computed, _od_environment, _to_orekit

ensure_orekit_initialized()

from org.hipparchus.exception import MathRuntimeException
from org.hipparchus.optim.nonlinear.vector.leastsquares import (
    LevenbergMarquardtOptimizer,
)
from org.orekit.errors import OrekitException
from org.orekit.estimation.leastsquares import BatchLSEstimator
from org.orekit.forces.gravity import HolmesFeatherstoneAttractionModel
from org.orekit.orbits import OrbitType, PositionAngleType
from org.orekit.propagation.conversion import (
    DormandPrince853IntegratorBuilder,
    KeplerianPropagatorBuilder,
    NumericalPropagatorBuilder,
)

# The fit adjusts the state in steps of this size, and has converged when no
# component changes by more than a thousandth of it (in velocity, the change
# that has the same effect on the orbit's energy)
_POSITION_SCALE = 1.0
_CONVERGED = 1e-3
# How far the first iteration may go. Orekit's usual 100 is a distance of about
# 100 measurement uncertainties. That is short for precise measurements: a fit
# takes many iterations, or stops where it started as if it had converged. No
# limit at all makes some fits of many passes diverge.
_FIRST_STEP = 1e6
_MAX_ITERATIONS = 50
_MAX_EVALUATIONS = 100
_WITHOUT_DRAG = (
    "; or the measurements may not determine the drag coefficient, which takes a "
    "low orbit or a long time: fit the orbit alone, without estimate"
)


def fit(measurements, start, forceenv, estimate):
    """See `tellurion.od.fit`."""
    if not isinstance(measurements, Measurements):
        raise TypeError("fit takes od.Measurements, such as od.simulate gives")
    forceenv = _od_environment(forceenv)
    drag = _estimates_drag(estimate, forceenv)
    _check_measurements(measurements, 7 if drag else 6)
    given = forceenv
    forceenv = _selecting(forceenv, drag)
    resolved = force._resolve_environment(forceenv)
    orbit = OrbitType.CARTESIAN.convertType(prop._convert_to_orbit(start, resolved))
    estimator = BatchLSEstimator(
        LevenbergMarquardtOptimizer().withInitialStepBoundFactor(_FIRST_STEP),
        _propagator_builder(orbit, resolved),
    )
    for _, _, measurement in _to_orekit(measurements, resolved):
        estimator.addMeasurement(measurement)
    estimator.setParametersConvergenceThreshold(_CONVERGED)
    estimator.setMaxIterations(_MAX_ITERATIONS)
    estimator.setMaxEvaluations(_MAX_EVALUATIONS)
    try:
        propagator = estimator.estimate()[0]
    except (OrekitException, MathRuntimeException) as exc:
        raise ValueError(
            "the fit did not converge; use a better starting state, or fit "
            "measurements closer to its time first, such as one pass, and start "
            "from the result" + (_WITHOUT_DRAG if drag else "")
        ) from exc
    covariance = _covariance(estimator, drag)
    if drag:
        given = _with_coefficient(given, _fitted_coefficient(estimator))
        # For the residuals
        forceenv = _selecting(given, False)
        resolved = force._resolve_environment(forceenv)
    state = convert._pvt(propagator.getInitialState().getOrbit())
    return Fit(
        state=state,
        covariance=covariance,
        measurements=measurements,
        residuals=_residuals(
            measurements,
            _computed(
                measurements, _states(state, measurements.time, forceenv), resolved
            ),
        ),
        iterations=int(estimator.getIterationsCount()),
        forceenv=given,
    )


def _check_measurements(measurements, unknowns):
    obs, sigma = _fields(measurements.obs), _fields(measurements.sigma)
    for name, column in obs.items():
        if name not in sigma or np.any(_mask(sigma[name]) & ~_mask(column)):
            raise ValueError(
                f"the fit weights each measurement by its uncertainty, but some "
                f"of {name} has none; give sigma when making the Measurements"
            )
    count = sum(int(np.sum(~_mask(column))) for column in obs.values())
    if count < unknowns:
        what, least = {
            6: ("an orbit has six unknowns", "six"),
            7: ("an orbit and a drag coefficient are seven unknowns", "seven"),
        }[unknowns]
        raise ValueError(
            f"{what}, so the fit needs at least {least} measured values, not "
            f"{count}; azimuth and elevation count as two"
        )


def _estimates_drag(estimate, forceenv):
    """Whether to estimate the drag coefficient, which needs drag."""
    if estimate is None:
        return False
    if estimate != "dragcoef":
        raise ValueError(f"estimate must be 'dragcoef' or None, not {estimate!r}")
    if not isinstance(forceenv, ForceEnvironment) or forceenv.drag is None:
        raise ValueError(
            "to estimate the drag coefficient, give a forceenv with drag, such as "
            "tell.dragforce(tell.setgravity(8, 8), dragcoef=2.2)"
        )
    if forceenv.drag.area == 0:
        raise ValueError("the drag coefficient has no effect with a drag area of 0")
    return True


def _selecting(forceenv, coefficient):
    """The same forces, with only the drag coefficient selected, or nothing.

    Orekit estimates the parameters that are selected, and `propagate` computes
    derivatives for them.
    """
    if not isinstance(forceenv, ForceEnvironment) or forceenv.drag is None:
        return forceenv
    drag = dataclasses.replace(
        forceenv.drag, coefficient_selected=coefficient, area_selected=False
    )
    return dataclasses.replace(forceenv, drag=drag)


def _with_coefficient(forceenv, coefficient):
    drag = dataclasses.replace(forceenv.drag, coefficient=coefficient)
    return dataclasses.replace(forceenv, drag=drag)


def _fitted_coefficient(estimator):
    (driver,) = estimator.getPropagatorParametersDrivers(True).getDrivers()
    value = float(driver.getValue())
    if value < 0:
        raise ValueError(
            f"the fitted drag coefficient is negative ({value:.3g})" + _WITHOUT_DRAG
        )
    return value


def _propagator_builder(orbit, forceenv):
    """Orekit's builder of the propagators to try, for these forces."""
    if forceenv.gravity_degree_order in (None, (0, 0)) and forceenv.drag_force is None:
        return KeplerianPropagatorBuilder(
            orbit, PositionAngleType.TRUE, _POSITION_SCALE
        )
    options = IntegratorOptions()
    low, high, _ = options._steps_for("numerical")
    builder = NumericalPropagatorBuilder(
        orbit,
        DormandPrince853IntegratorBuilder(
            low, high, options.position_tolerance.to_value(u.m)
        ),
        PositionAngleType.TRUE,
        _POSITION_SCALE,
    )
    builder.setMass(forceenv.mass)
    builder.addForceModel(
        HolmesFeatherstoneAttractionModel(forceenv.earth_frame, forceenv.gravity)
    )
    if forceenv.drag_force is not None:
        builder.addForceModel(forceenv.drag_force)
    return builder


def _covariance(estimator, drag):
    """The covariance of the Cartesian state and any drag coefficient, in SI."""
    try:
        matrix = estimator.getPhysicalCovariances(1e-15)
    except (OrekitException, MathRuntimeException) as exc:
        raise ValueError(
            "these measurements don't determine the orbit; add some at other "
            "times, from other stations or of other quantities"
            + (_WITHOUT_DRAG if drag else "")
        ) from exc
    covariance = np.array(matrix.getData(), dtype=float)
    # Rounding leaves it very slightly asymmetric
    return (covariance + covariance.T) / 2


def _states(state, times, forceenv):
    """The satellite's state at each time, before or after its epoch."""
    elapsed = (times - state.time).to_value(u.s)
    unique, rows = np.unique(elapsed, return_inverse=True)
    parts = [
        prop.propagate(
            state,
            part * u.s,
            include_init=False,
            forceenv=forceenv,
            events={"altitude": None},
            output="pvt",
        ).pvt()
        for part in (unique[unique < 0][::-1], unique[unique >= 0])
        if len(part)
    ]
    if len(parts) == 2:
        parts = [parts[0][::-1].concatenate(parts[1])]
        return parts[0][rows]
    return (parts[0] if elapsed.max() >= 0 else parts[0][::-1])[rows]
