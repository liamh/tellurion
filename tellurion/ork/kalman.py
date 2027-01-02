"""Sequential orbit determination with Orekit's Kalman filters."""

import astropy.units as u
import numpy as np
from jpype import JDouble, JImplements, JOverride

from tellurion.core.covariance import Covariance
from tellurion.core.filtered import Filtered
from tellurion.core.fit import _RESIDUAL_UNITS, Fit, _residuals
from tellurion.core.measurements import (
    _VECTORS,
    Measurements,
    _fields,
    _mask,
    _masked,
    _structured,
)
from tellurion.core.posvel import pvtcart
from tellurion.ork import convert, ensure_orekit_initialized, force, frame, prop
from tellurion.ork.corrections import _check_corrections
from tellurion.ork.leastsquares import (
    _check_reject,
    _check_sigma,
    _propagator_builder,
)
from tellurion.ork.measurements import (
    _UNITS,
    _computed,
    _od_environment,
    _to_orekit,
)
from tellurion.ork.noise import _density, _process_noise
from tellurion.ork.parameters import (
    _bias_quantities,
    _check_bias,
    _measured,
    _still_measured,
)

ensure_orekit_initialized()

from org.hipparchus.exception import MathRuntimeException
from org.hipparchus.linear import MatrixUtils
from org.hipparchus.util import MerweUnscentedTransform
from org.orekit.errors import OrekitException
from org.orekit.estimation.measurements.modifiers import DynamicOutlierFilter
from org.orekit.estimation.sequential import (
    KalmanEstimatorBuilder,
    RtsSmoother,
    UnscentedKalmanEstimatorBuilder,
)
from org.orekit.orbits import OrbitType
from org.orekit.utils import CartesianDerivativesFilter


def kalman(
    measurements,
    start,
    sigma,
    noise,
    forceenv,
    method,
    smooth,
    corrections,
    bias,
    reject,
):
    """See `tellurion.od.kalman`."""
    if not isinstance(measurements, Measurements):
        raise TypeError("kalman takes od.Measurements, such as od.simulate gives")
    if not len(measurements):
        raise ValueError("there are no measurements")
    if method not in ("extended", "unscented"):
        raise ValueError(f"method must be 'extended' or 'unscented', not {method!r}")
    _check_sigma(measurements)
    corrections = _check_corrections(corrections, _fields(measurements.obs))
    reject = _check_reject(reject)
    density = _density(noise)
    placed, located, given = measurements, {}, None
    measured = _measured(measurements)
    if isinstance(start, (Fit, Filtered)):
        # A fit can have found the locations and biases of the same stations
        located = start._located
        placed = measurements._at_stations(located)
        if bias is None:
            # All of them are kept, for a later filter
            given = start.bias
            bias = _still_measured(given, placed.stations, measured)
    bias = _check_bias(bias, placed.stations, measured)
    start, covariance, forceenv = _start(start, sigma, forceenv)
    forceenv = force._selecting(_od_environment(forceenv), False)
    resolved = force._resolve_environment(forceenv)
    orbit = OrbitType.CARTESIAN.convertType(prop._convert_to_orbit(start, resolved))
    state = convert._pvt(orbit)
    if covariance is None:
        covariance = _initial_covariance(sigma)
    elif start.frame != state.frame:
        raise ValueError(
            f"the covariance to start from is in {start.frame.axes}, and the "
            f"filter would run in {state.frame.axes}"
        )
    if measurements.time[0] < state.time:
        raise ValueError(
            "some measurements are before the starting state; leave them out, as in "
            "tracking[tracking.time > start.time], or propagate the state to an "
            "earlier time"
        )

    entries = _to_orekit(placed, resolved, corrections, orbit.getFrame(), bias=bias)
    if method == "extended":
        builder = KalmanEstimatorBuilder()
    else:
        builder = UnscentedKalmanEstimatorBuilder().unscentedTransformProvider(
            MerweUnscentedTransform(6)
        )
    estimator = builder.addPropagationConfiguration(
        _propagator_builder(orbit, resolved), _Noise(covariance, density)
    ).build()
    record = _Record(RtsSmoother(estimator) if smooth else None)
    estimator.setObserver(record)
    try:
        for _, _, measurement in entries:
            if reject is not None:
                measurement.addModifier(DynamicOutlierFilter(0, reject))
            estimator.estimationStep(measurement)
        if smooth:
            record.smooth()
    except (OrekitException, MathRuntimeException) as exc:
        raise ValueError(
            "the filter failed; start with a better state, or a smaller sigma for it"
        ) from exc

    # Each sighting's state is the one after its last measurement
    last = {row: index for index, (row, _, _) in enumerate(entries)}
    chosen = [last[row] for row in range(len(measurements))]
    vectors = np.array(record.states)[chosen]
    if not np.all(np.isfinite(vectors)):
        raise ValueError(
            "the filter diverged; start with a better state, or a larger sigma for it"
        )
    states = pvtcart(
        (vectors[:, :3] * u.m, vectors[:, 3:] * u.m / u.s),
        measurements.time,
        frame=state.frame,
    )
    innovations, spread, rejected = (
        {
            name: np.full(column.shape[:dimensions], fill)
            for name, column in _fields(measurements.obs).items()
        }
        for fill, dimensions in ((np.nan, 2), (np.nan, 2), (False, 1))
    )
    for (row, kind, measurement), (off, matrix, left_out) in zip(
        entries, record.innovations, strict=True
    ):
        if kind[0] in _VECTORS:
            # From the filter's frame to that of the measurement
            turn = _turn(orbit.getFrame(), measurements.frame, measurement)
            off, matrix = turn @ off, turn @ matrix @ turn.T
        deviation = np.sqrt(np.diag(matrix))
        for index, name in enumerate(kind):
            # One component, or the three of a vector
            part = slice(index, None, len(kind))
            if name in _VECTORS:
                part = slice(3 * index, 3 * index + 3)
            innovations[name][row] = off[part].squeeze()
            spread[name][row] = deviation[part].squeeze()
            rejected[name][row] = left_out
    return Filtered(
        covariances=Covariance(states, np.array(record.covariances)[chosen]),
        measurements=measurements,
        innovations=_quantity(innovations, measurements),
        innovation_sigma=_quantity(spread, measurements),
        residuals=_residuals(
            placed, _computed(placed, states, resolved, corrections, bias)
        ),
        rejected=np.rec.fromarrays(list(rejected.values()), names=list(rejected)).view(
            np.ndarray
        ),
        forceenv=forceenv,
        smoothed=bool(smooth),
        bias=_bias_quantities(bias) if given is None else given,
        located=located,
    )


def _quantity(columns, measurements):
    """Columns in SI units as one quantity, masked as the measurements are."""
    result = {}
    for name, measured in _fields(measurements.obs).items():
        column = (columns[name] * _UNITS[name]).to(_RESIDUAL_UNITS[name])
        result[name] = _masked(column, _mask(measured))
    return _structured(result)


def _turn(inertial, axes, measurement):
    """Derivatives of a measured position, with any velocity, in its own frame."""
    jacobian = JDouble[6, 6]
    inertial.getTransformTo(
        frame.resolve_orekit_frame(axes), measurement.getDate()
    ).getJacobian(CartesianDerivativesFilter.USE_PV, jacobian)
    size = int(measurement.getDimension())
    return np.array(jacobian, dtype=float)[:size, :size]


def _start(start, sigma, forceenv):
    """The state to start from, any covariance it has, and the forces."""
    if isinstance(start, Covariance):
        if sigma is not None:
            raise ValueError("start has an uncertainty already, so leave out sigma")
        if len(start.matrix.shape) != 2:
            raise ValueError("start must be the covariance of one state")
        return start.state, start._own[:6, :6], forceenv
    if not isinstance(start, (Fit, Filtered)):
        if sigma is None:
            raise ValueError(
                "sigma must say how uncertain the starting state is, such as "
                '{"position": 10*u.km, "velocity": 10*u.m/u.s}, unless start is '
                "the result of od.fit or od.kalman, or an od.Covariance"
            )
        return start, None, forceenv
    # Without the drag coefficient, if the fit estimated it
    covariance = None if sigma is not None else start.covariance.matrix[:6, :6]
    return (
        start.state,
        covariance,
        start.forceenv if forceenv is None else forceenv,
    )


def _initial_covariance(sigma):
    """The covariance of a state from the uncertainty of each component."""
    example = '{"position": 10*u.km, "velocity": 10*u.m/u.s}'
    try:
        position, velocity = (
            u.Quantity(sigma[name]).to_value(unit)
            for name, unit in (("position", u.m), ("velocity", u.m / u.s))
        )
        deviations = np.concatenate(
            [np.broadcast_to(position, 3), np.broadcast_to(velocity, 3)]
        )
    except (KeyError, IndexError, TypeError, ValueError, u.UnitConversionError) as exc:
        raise ValueError(
            f"sigma must have a position and a velocity with units, such as {example}"
        ) from exc
    if not np.all(np.isfinite(deviations) & (deviations > 0)):
        raise ValueError(f"sigma must be positive, such as {example}")
    return np.diag(deviations**2)


@JImplements("org.orekit.estimation.sequential.CovarianceMatrixProvider")
class _Noise:
    """The initial covariance, and the noise added between measurements."""

    def __init__(self, initial, density):
        self.initial = initial
        self.density = density

    @JOverride
    def getInitialCovarianceMatrix(self, initial):
        return _matrix(self.initial)

    @JOverride
    def getProcessNoiseMatrix(self, previous, current):
        seconds = float(current.getDate().durationFrom(previous.getDate()))
        if not self.density or seconds <= 0:
            return _matrix(np.zeros((6, 6)))
        return _matrix(_process_noise(previous.getOrbit(), seconds, self.density))


def _matrix(array):
    return MatrixUtils.createRealMatrix(array.tolist())


def _array(matrix):
    """A covariance matrix; rounding leaves it very slightly asymmetric."""
    array = np.array(matrix.getData(), dtype=float)
    return (array + array.T) / 2


@JImplements("org.orekit.estimation.sequential.KalmanObserver")
class _Record:
    """Keeps the filter's result after each measurement."""

    def __init__(self, smoother):
        self.smoother = smoother
        self.states, self.covariances, self.innovations = [], [], []

    @JOverride
    def init(self, estimation):
        if self.smoother is not None:
            self.smoother.init(estimation)

    @JOverride
    def evaluationPerformed(self, estimation):
        if self.smoother is not None:
            self.smoother.evaluationPerformed(estimation)
        covariance = _array(estimation.getPhysicalEstimatedCovarianceMatrix())
        self.states.append(list(estimation.getPhysicalEstimatedState().toArray()))
        self.covariances.append(covariance)
        predicted = estimation.getPredictedMeasurement()
        measured = np.array(predicted.getObservedValue(), dtype=float)
        rejected = str(predicted.getStatus()) == "REJECTED"
        if rejected:
            # Orekit doesn't keep the matrix, but the covariance is unchanged
            observed = predicted.getObservedMeasurement()
            again = observed.estimate(0, 0, estimation.getPredictedSpacecraftStates())
            slope = np.array(again.getStateDerivatives(0), dtype=float)
            noise = observed.getTheoreticalStandardDeviation()
            spread = slope @ covariance @ slope.T
            spread += np.diag(np.array(noise, dtype=float) ** 2)
        else:
            spread = _array(estimation.getPhysicalInnovationCovarianceMatrix())
        self.innovations.append(
            (
                measured - np.array(predicted.getEstimatedValue(), dtype=float),
                spread,
                rejected,
            )
        )

    def smooth(self):
        """Replace the states and covariances with the smoothed ones."""
        # The first may be the starting state
        smoothed = list(self.smoother.backwardsSmooth())[-len(self.states) :]
        self.states = [list(state.getState().toArray()) for state in smoothed]
        self.covariances = [_array(state.getCovarianceMatrix()) for state in smoothed]
