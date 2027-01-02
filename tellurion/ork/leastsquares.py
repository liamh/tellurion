"""Batch least squares with Orekit: fit an orbit to measurements."""

import dataclasses

import astropy.units as u
import numpy as np

from tellurion.core.covariance import Covariance
from tellurion.core.fit import Fit, _parameter_unit, _residuals, _si
from tellurion.core.integrator import IntegratorOptions
from tellurion.core.measurements import _VECTORS, Measurements, _fields, _mask
from tellurion.ork import convert, ensure_orekit_initialized, force, prop
from tellurion.ork.corrections import _check_corrections
from tellurion.ork.measurements import (
    _KINDS,
    _computed,
    _od_environment,
    _to_orekit,
)
from tellurion.ork.parameters import (
    _AXES,
    _bias_quantities,
    _check_bias,
    _check_estimate,
    _measured,
    _moved,
    _name,
)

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


# After this many rounds of rejection, a rejected measurement stays so
_ROUNDS = 10


def fit(measurements, start, forceenv, estimate, corrections, bias, reject):
    """See `tellurion.od.fit`."""
    if not isinstance(measurements, Measurements):
        raise TypeError("fit takes od.Measurements, such as od.simulate gives")
    forceenv = _od_environment(forceenv)
    drag, estimated = _check_estimate(estimate, forceenv, measurements)
    bias = _check_bias(bias, measurements.stations, _measured(measurements))
    corrections = _check_corrections(corrections, _fields(measurements.obs))
    reject = _check_reject(reject)
    unknowns = 6 + drag + len(estimated)
    _check_measurements(measurements, unknowns)
    # With the stations where the fit has them, and how far each has moved
    placed, offsets = measurements, {}
    sigma = _fields(measurements.sigma)
    # By name, whether each sighting's value is rejected
    rejected = {name: np.zeros(len(measurements), bool) for name in sigma}
    iterations = rounds = 0
    while True:
        state, covariance, forceenv, fitted, count = _solve(
            placed, rejected, start, forceenv, drag, corrections, bias, estimated
        )
        iterations += count
        bias = {name: dict(values) for name, values in bias.items()}
        moves = {}
        for (station, quantity), value in fitted.items():
            if quantity in _AXES:
                moves.setdefault(station, []).append(value)
            else:
                bias.setdefault(station, {})[quantity] = value
        # With nothing selected, for speed
        forces = force._selecting(forceenv, False)
        resolved = force._resolve_environment(forces)
        if moves:
            placed = placed._at_stations(
                {
                    name: _moved(placed.stations[name], offset, resolved)
                    for name, offset in moves.items()
                }
            )
            offsets = {
                name: np.add(offset, offsets.get(name, 0))
                for name, offset in moves.items()
            }
        residuals = _residuals(
            placed,
            _computed(
                placed,
                _states(state, placed.time, forces),
                resolved,
                corrections,
                bias,
            ),
        )
        if reject is None:
            break
        rounds += 1
        previous, rejected = rejected, _outliers(_fields(residuals), sigma, reject)
        if rounds > _ROUNDS:
            rejected = {name: rejected[name] | previous[name] for name in rejected}
        if all(np.array_equal(rejected[name], previous[name]) for name in rejected):
            break
        _check_measurements(measurements, unknowns, rejected)
        start = state
    return Fit(
        covariance=Covariance(
            state,
            covariance,
            _parameters=("dragcoef",) * drag
            + tuple(_name(*each) for each in estimated),
        ),
        parameters=_parameters(forceenv, drag, estimated, bias, offsets),
        bias=_bias_quantities(bias),
        stations=placed.stations,
        measurements=measurements,
        residuals=residuals,
        iterations=iterations,
        forceenv=forceenv,
        rejected=np.rec.fromarrays(list(rejected.values()), names=list(rejected)).view(
            np.ndarray
        ),
    )


def _parameters(forceenv, drag, estimated, bias, offsets):
    """The values of what was estimated besides the orbit, by name."""
    result = {"dragcoef": forceenv.drag.coefficient * u.one} if drag else {}
    for station, quantity in estimated:
        if quantity in _AXES:
            value = offsets[station][_AXES.index(quantity)]
        else:
            value = bias[station][quantity]
        name = _name(station, quantity)
        unit = _parameter_unit(name)
        result[name] = (float(value) * _si(unit)).to(unit)
    return result


def _solve(measurements, rejected, start, forceenv, drag, corrections, bias, estimated):
    """Fit the measurements that aren't rejected.

    Returns the state, the covariance, the forces with any fitted drag
    coefficient, the other parameters in SI units by station and name, and the
    number of iterations.
    """
    resolved = force._resolve_environment(force._selecting(forceenv, drag))
    orbit = OrbitType.CARTESIAN.convertType(prop._convert_to_orbit(start, resolved))
    estimator = BatchLSEstimator(
        LevenbergMarquardtOptimizer().withInitialStepBoundFactor(_FIRST_STEP),
        _propagator_builder(orbit, resolved),
    )
    for row, kind, measurement in _to_orekit(
        measurements,
        resolved,
        corrections,
        orbit.getFrame(),
        bias=bias,
        estimated=estimated,
    ):
        if not rejected[kind[0]][row]:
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
            "from the result" + _without(drag, estimated)
        ) from exc
    # Orekit sorts the parameters in its own way
    drivers = {
        str(driver.getName()): float(driver.getValue())
        for driver in estimator.getMeasurementsParametersDrivers(True).getDrivers()
    }
    names = [_orekit_name(*each) for each in estimated]
    order = [*range(6 + drag), *(6 + drag + list(drivers).index(n) for n in names)]
    covariance = _covariance(estimator, drag, estimated)[np.ix_(order, order)]
    if drag:
        forceenv = _with_coefficient(forceenv, _fitted_coefficient(estimator))
    return (
        convert._pvt(propagator.getInitialState().getOrbit()),
        covariance,
        forceenv,
        {each: drivers[name] for each, name in zip(estimated, names, strict=True)},
        int(estimator.getIterationsCount()),
    )


def _check_reject(reject):
    """The number of uncertainties, or None."""
    if reject is None:
        return None
    try:
        reject = float(reject)
    except (TypeError, ValueError):
        reject = np.nan
    if not 1 <= reject < np.inf:
        raise ValueError(
            "reject must be a number of uncertainties, 1 or more, such as 5"
        )
    return reject


def _outliers(residuals, sigma, reject):
    """Whether each value is off by more than ``reject`` uncertainties.

    If the typical residual of a quantity is larger than its uncertainty, as it
    is before the fit is good, it counts instead. Otherwise one bad measurement,
    which pulls the orbit away from the good ones, would have them rejected. The
    typical residual is the median, scaled to be 1 sigma for Gaussian errors.
    """
    result = {}
    for kind in _KINDS:
        kind = [name for name in kind if name in residuals]
        if not kind:
            continue
        ratios = []
        for name in kind:
            ratio = np.abs(residuals[name] / sigma[name]).to(u.one)
            missing = _mask(ratio)
            ratio = getattr(ratio, "unmasked", ratio).value.reshape(len(missing), -1)
            ratio[missing] = 0
            typical = np.median(ratio[~missing]) / 0.6745
            ratios.append(ratio.max(axis=1) / max(1, typical))
        # The two angles are one measurement of a direction, and so are the
        # components of a position and velocity
        result |= dict.fromkeys(kind, np.max(ratios, axis=0) > reject)
    return {name: result[name] for name in residuals}


def _check_sigma(measurements):
    """Check that every measurement has an uncertainty."""
    obs, sigma = _fields(measurements.obs), _fields(measurements.sigma)
    for name, column in obs.items():
        if name not in sigma or np.any(_mask(sigma[name]) & ~_mask(column)):
            raise ValueError(
                f"each measurement counts according to its uncertainty, but some "
                f"of {name} has none; give sigma when making the Measurements"
            )


def _check_measurements(measurements, unknowns, rejected=None):
    """Check the uncertainties, and that there are enough values."""
    _check_sigma(measurements)
    obs = _fields(measurements.obs)
    count = 0
    for name, column in obs.items():
        known = ~_mask(column)
        if rejected is not None:
            known &= ~rejected[name]
        count += int(np.sum(known)) * (3 if name in _VECTORS else 1)
    if count < unknowns:
        what = "an orbit has six unknowns"
        if unknowns > 6:
            what += f", and estimate adds {unknowns - 6}"
        least = {6: "six", 7: "seven", 8: "eight", 9: "nine"}.get(unknowns, unknowns)
        raise ValueError(
            f"{what}, so the fit needs at least {least} measured values, not "
            f"{count}; azimuth and elevation count as two, and a position as three"
        )


def _without(drag, estimated):
    """What else to try when a fit that estimates more than the orbit fails."""
    if not estimated:
        return _WITHOUT_DRAG if drag else ""
    return (
        "; or the measurements may not determine everything in estimate: fit the "
        "orbit alone first, and then add one of them at a time"
    )


def _orekit_name(station, quantity):
    """The name of a parameter's driver, by which Orekit tells them apart."""
    suffix = {
        "clock": "-offset-clock",
        "east": "-offset-East",
        "north": "-offset-North",
        "up": "-offset-Zenith",
    }.get(quantity)
    return _name(station, quantity) if suffix is None else station + suffix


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


def _covariance(estimator, drag, estimated):
    """The covariance of the Cartesian state and the other parameters, in SI."""
    try:
        matrix = estimator.getPhysicalCovariances(1e-15)
    except (OrekitException, MathRuntimeException) as exc:
        raise ValueError(
            "these measurements don't determine the orbit; add some at other "
            "times, from other stations or of other quantities"
            + _without(drag, estimated)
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
