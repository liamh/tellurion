"""Batch least squares with Orekit: fit an orbit to measurements."""

import dataclasses
from typing import Any, NamedTuple

import astropy.units as u
import numpy as np
from astropy.utils.masked import Masked
from jpype import JImplements, JOverride

from tellurion.core.covariance import Covariance
from tellurion.core.fit import (
    _RESIDUAL_UNITS,
    Fit,
    _parameter_unit,
    _residuals,
    _si,
)
from tellurion.core.measurements import (
    _VECTORS,
    Measurements,
    _fields,
    _mask,
    _structured,
)
from tellurion.core.spacetrack import MeanElementSetT
from tellurion.ork import ensure_orekit_initialized, force
from tellurion.ork.corrections import _check_corrections
from tellurion.ork.fit_models import (
    _POSITION_SCALE,
    _choose_propagator,
    _mean_elements,
    _parameter_si,
    _propagator_builder,
    _select_bstar,
    _state_of,
    _states,
    _tle_from_state,
    _to_cartesian,
)
from tellurion.ork.measurements import (
    _KINDS,
    _UNITS,
    _computed,
    _od_environment,
    _to_orekit,
    _turn,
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
    GaussNewtonOptimizer,
    LevenbergMarquardtOptimizer,
)
from org.orekit.errors import OrekitException
from org.orekit.estimation.leastsquares import BatchLSEstimator

# How far the first iteration may go. Orekit's usual 100 is a distance of about
# 100 measurement uncertainties. That is short for precise measurements: a fit
# takes many iterations, or stops where it started as if it had converged. No
# limit at all makes some fits of many passes diverge.
_FIRST_STEP = 1e6
_OPTIMIZERS = ("levenberg-marquardt", "gauss-newton")
_WITHOUT_DRAG = (
    "; or the measurements may not determine the drag coefficient, which takes a "
    "low orbit or a long time: fit the orbit alone, without estimate"
)


# After this many rounds of rejection, a rejected measurement stays so
_ROUNDS = 10


def fit(
    measurements,
    start,
    *,
    forceenv,
    propagator,
    estimate,
    corrections,
    bias,
    reject,
    tolerance,
    max_iterations,
    optimizer,
):
    """See `tellurion.od.fit`."""
    if not isinstance(measurements, Measurements):
        raise TypeError("fit takes od.Measurements, such as od.simulate gives")
    forceenv = _od_environment(forceenv)
    settings = _check_settings(tolerance, max_iterations, optimizer)
    parameter, estimated = _check_estimate(estimate, forceenv, measurements)
    propagator = _choose_propagator(propagator, start, forceenv, parameter)
    bias = _check_bias(bias, measurements.stations, _measured(measurements))
    corrections = _check_corrections(corrections, _fields(measurements.obs))
    reject = _check_reject(reject)
    unknowns = 6 + bool(parameter) + len(estimated)
    _check_measurements(measurements, unknowns)
    if propagator == "sgp4" and not isinstance(start, MeanElementSetT):
        start = _tle_from_state(start, force._resolve_environment(forceenv))
    # With the stations where the fit has them, and how far each has moved
    placed, offsets = measurements, {}
    sigma = _fields(measurements.sigma)
    # By name, whether each sighting's value is rejected
    rejected = {name: np.zeros(len(measurements), bool) for name in sigma}
    steps, rounds = [], 0
    while True:
        solved = _solve(
            placed,
            rejected,
            start,
            forceenv,
            propagator,
            parameter,
            corrections,
            bias,
            estimated,
            settings,
        )
        start, forceenv = solved["start"], solved["forceenv"]
        # Each round starts where the last one ended
        steps += solved["steps"][1:] if steps else solved["steps"]
        bias = {name: dict(values) for name, values in bias.items()}
        moves = {}
        for (station, quantity), value in solved["parameters"].items():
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
                _states(start, placed.time, forces, propagator),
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
    value = solved["value"]
    return Fit(
        covariance=Covariance(
            solved["state"],
            solved["covariance"],
            _parameters=(parameter,) * bool(parameter)
            + tuple(_name(*each) for each in estimated),
        ),
        parameters=_parameters(parameter, value, estimated, bias, offsets),
        bias=_bias_quantities(bias),
        stations=placed.stations,
        measurements=measurements,
        residuals=residuals,
        history=_history(steps),
        residual_history=_residual_history(steps),
        forceenv=forceenv,
        propagator=propagator,
        mean_elements=start if propagator == "sgp4" else None,
        rejected=np.rec.fromarrays(list(rejected.values()), names=list(rejected)).view(
            np.ndarray
        ),
    )


def _parameters(parameter, value, estimated, bias, offsets):
    """The values of what was estimated besides the orbit, by name."""
    result = {parameter: value * _parameter_unit(parameter)} if parameter else {}
    for station, quantity in estimated:
        if quantity in _AXES:
            value = offsets[station][_AXES.index(quantity)]
        else:
            value = bias[station][quantity]
        name = _name(station, quantity)
        unit = _parameter_unit(name)
        result[name] = (float(value) * _si(unit)).to(unit)
    return result


def _solve(
    measurements,
    rejected,
    start,
    forceenv,
    propagator,
    parameter,
    corrections,
    bias,
    estimated,
    settings,
):
    """Fit the measurements that aren't rejected.

    Returns a dictionary with the state; what to start another fit from, which
    for SGP4 is its TLE; the covariance; the forces with any fitted drag
    coefficient; the value of ``parameter``; the other parameters in SI units by
    station and name; and the steps, from the start to the result.
    """
    resolved = force._resolve_environment(
        force._selecting(forceenv, parameter == "dragcoef")
    )
    builder = _propagator_builder(start, resolved, propagator)
    if propagator == "sgp4":
        _select_bstar(builder, parameter == "bstar")
    if settings.optimizer == "gauss-newton":
        optimizer = GaussNewtonOptimizer()
    else:
        optimizer = LevenbergMarquardtOptimizer().withInitialStepBoundFactor(
            _FIRST_STEP
        )
    estimator = BatchLSEstimator(optimizer, builder)
    entries = [
        entry
        for entry in _to_orekit(
            measurements,
            resolved,
            corrections,
            builder.getFrame(),
            bias=bias,
            estimated=estimated,
        )
        if not rejected[entry[1][0]][entry[0]]
    ]
    for _, _, measurement in entries:
        estimator.addMeasurement(measurement)
    estimator.setParametersConvergenceThreshold(settings.tolerance / _POSITION_SCALE)
    estimator.setMaxIterations(settings.max_iterations)
    # Levenberg-Marquardt can try several steps in an iteration
    estimator.setMaxEvaluations(2 * settings.max_iterations)
    record = _Record(entries, settings.optimizer == "levenberg-marquardt")
    estimator.setObserver(record)
    count = bool(parameter)
    try:
        fitted = estimator.estimate()[0]
    except (OrekitException, MathRuntimeException) as exc:
        raise ValueError(
            "the fit did not converge; use a better starting state, or fit "
            "measurements closer to its time first, such as one pass, and start "
            "from the result" + _without(parameter, estimated) + _tried(record)
        ) from exc
    # Orekit sorts the parameters in its own way
    drivers = {
        str(driver.getName()): float(driver.getValue())
        for driver in estimator.getMeasurementsParametersDrivers(True).getDrivers()
    }
    names = [_orekit_name(*each) for each in estimated]
    order = [*range(6 + count), *(6 + count + list(drivers).index(n) for n in names)]
    covariance = _covariance(estimator, parameter, estimated)[np.ix_(order, order)]
    # To the state in the usual frame, and SI units
    inertial = resolved.celestial_frame
    change = np.eye(len(covariance))
    change[:6, :6] = _to_cartesian(
        builder, fitted.getInitialState().getOrbit(), inertial
    )
    value = None
    if parameter:
        change[6, 6] = _parameter_si(parameter)
        (driver,) = estimator.getPropagatorParametersDrivers(True).getDrivers()
        value = float(driver.getValue())
    covariance = change @ covariance @ change.T
    if parameter == "dragcoef":
        if value < 0:
            raise ValueError(
                f"the fitted drag coefficient is negative ({value:.3g})" + _WITHOUT_DRAG
            )
        forceenv = _with_coefficient(forceenv, value)
    if propagator == "sgp4":
        # As its text has it, with fewer digits
        following = _mean_elements(fitted.getTLE(), start.scdata)
        state = _states(following, following.time.reshape(1), forceenv, "sgp4")[0]
    else:
        following = state = _state_of(fitted.getInitialState().getOrbit(), inertial)
    return {
        "state": state,
        "start": following,
        # Rounding leaves it very slightly asymmetric
        "covariance": (covariance + covariance.T) / 2,
        "forceenv": forceenv,
        "value": value,
        "parameters": {
            each: drivers[name] for each, name in zip(estimated, names, strict=True)
        },
        "steps": [
            _Step(
                step.rms,
                _state_of(step.orbit, inertial),
                _off(step, entries, measurements, builder.getFrame()),
            )
            for step in record.steps
        ],
    }


class _Settings(NamedTuple):
    """When to stop, and how to look for the orbit."""

    tolerance: float
    max_iterations: int
    optimizer: str


def _check_settings(tolerance, max_iterations, optimizer):
    try:
        length = u.Quantity(tolerance, dtype=float).to_value(u.m)
        good = np.ndim(length) == 0 and 0 < length < np.inf
    except (TypeError, ValueError, u.UnitConversionError):
        good = False
    if not good:
        raise ValueError("tolerance must be a positive length, such as 1*u.mm")
    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, (int, np.integer))
        or max_iterations < 1
    ):
        raise ValueError("max_iterations must be a whole number, 1 or more")
    if optimizer not in _OPTIMIZERS:
        raise ValueError(
            f"optimizer must be {' or '.join(map(repr, _OPTIMIZERS))}, not "
            f"{optimizer!r}"
        )
    return _Settings(float(length), int(max_iterations), optimizer)


class _Step(NamedTuple):
    """One of the orbits that a fit tried, and how far off its measurements are."""

    rms: float
    orbit: Any
    off: Any


@JImplements("org.orekit.estimation.leastsquares.BatchLSObserver")
class _Record:
    """Keeps the orbit of each iteration, the start's first."""

    def __init__(self, entries, downhill):
        self.index = {entry[2]: index for index, entry in enumerate(entries)}
        # Whether the optimizer goes back from a step that makes the fit worse
        self.downhill = downhill
        self.steps = []

    @JOverride
    def evaluationPerformed(
        self, iterations, _evaluations, orbits, _orbital, _forces, _others, each, lsp
    ):
        rms = float(lsp.getRMS())
        # Gauss-Newton counts the start as its first iteration
        if not self.steps:
            self.first = int(iterations)
        iterations = int(iterations) - self.first
        if self.steps:
            # An iteration without an orbit of its own stayed where it was
            self.steps += [self.steps[-1]] * (iterations + 1 - len(self.steps))
            if self.downhill and rms >= self.steps[-1].rms:
                return
        off = [None] * len(self.index)
        for number in range(each.getNumber()):
            computed = each.getEstimatedMeasurement(number)
            off[self.index[computed.getObservedMeasurement()]] = np.subtract(
                computed.getObservedValue(), computed.getEstimatedValue()
            )
        self.steps[iterations:] = [_Step(rms, orbits[0], off)]


def _tried(record):
    """The weighted RMS residual of the last iterations, for an error message."""
    if not record.steps:
        return ""
    shown = ", ".join(f"{step.rms:.3g}" for step in record.steps[-5:])
    return (
        f". It stopped after {len(record.steps) - 1} iterations; the weighted RMS "
        f"residual of the last ones was {shown}"
    )


def _off(step, entries, measurements, inertial):
    """How far off each measurement is at one step, by quantity in SI units."""
    result = {
        name: np.full(column.shape, np.nan)
        for name, column in _fields(measurements.obs).items()
    }
    for (row, kind, measurement), off in zip(entries, step.off, strict=True):
        if kind[0] in _VECTORS:
            # From the fit's frame to that of the measurement
            off = _turn(inertial, measurements.frame, measurement) @ off
        for index, name in enumerate(kind):
            part = slice(3 * index, 3 * index + 3) if name in _VECTORS else index
            result[name][row] = off[part]
    return result


def _history(steps):
    """The RMS and the state of each iteration, as a structured quantity."""
    return _structured(
        {
            "rms": np.array([step.rms for step in steps]) * u.one,
            "position": u.Quantity([s.orbit.position_vector for s in steps]).to(u.km),
            "velocity": u.Quantity([s.orbit.velocity_vector for s in steps]).to(
                u.km / u.s
            ),
        }
    )


def _residual_history(steps):
    """The residuals of each iteration, as a structured quantity."""
    result = {}
    for name in steps[0].off:
        column = np.array([step.off[name] for step in steps])
        column = (column * _UNITS[name]).to(_RESIDUAL_UNITS[name])
        missing = np.isnan(column)
        result[name] = Masked(column, mask=missing) if np.any(missing) else column
    return _structured(result)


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


def _without(parameter, estimated):
    """What else to try when a fit that estimates more than the orbit fails."""
    if not estimated:
        return _WITHOUT_DRAG if parameter == "dragcoef" else ""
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


def _covariance(estimator, parameter, estimated):
    """The covariance of what Orekit adjusted, in its units."""
    try:
        matrix = estimator.getPhysicalCovariances(1e-15)
    except (OrekitException, MathRuntimeException) as exc:
        raise ValueError(
            "these measurements don't determine the orbit; add some at other "
            "times, from other stations or of other quantities"
            + _without(parameter, estimated)
        ) from exc
    return np.array(matrix.getData(), dtype=float)
