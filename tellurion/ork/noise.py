"""Process noise: what random accelerations add to a state's uncertainty."""

import astropy.units as u
import numpy as np

from tellurion.ork import ensure_orekit_initialized

ensure_orekit_initialized()

from org.orekit.propagation.analytical import KeplerianPropagator

# Process noise is summed in steps of this many seconds, in which the
# satellite's relative motion is nearly a straight line, but not more than this
# many of them
_NOISE_STEP = 60.0
_NOISE_STEPS = 500


def _density(noise):
    """The process noise in m2/s3."""
    if noise is None:
        return 0.0
    try:
        density = u.Quantity(noise).to_value(u.m**2 / u.s**3)
    except (TypeError, u.UnitConversionError) as exc:
        raise ValueError(
            "noise must have units of acceleration squared times time, such as "
            "1e-9*u.m**2/u.s**3"
        ) from exc
    if np.ndim(density) or not 0 <= density < np.inf:
        raise ValueError("noise must be a single number, zero or more")
    return float(density)


def _noise_covariance(seconds, density):
    """What a random acceleration adds in a short time, on a straight line."""
    block = [[seconds**3 / 3, seconds**2 / 2], [seconds**2 / 2, seconds]]
    return density * np.kron(block, np.eye(3))


def _process_noise(orbit, seconds, density):
    """What a random acceleration adds to the covariance over this time.

    The errors it makes grow as they move along the orbit, which two-body
    motion describes well enough. This matters in the gaps between passes.
    """
    steps = int(np.clip(np.ceil(seconds / _NOISE_STEP), 1, _NOISE_STEPS))
    each = _noise_covariance(seconds / steps, density)
    if steps == 1:
        return each
    propagator = KeplerianPropagator(orbit)
    harvester = propagator.setupMatricesComputation("stm", None, None)
    transitions = [
        np.array(
            harvester.getStateTransitionMatrix(
                propagator.propagate(orbit.getDate().shiftedBy(seconds * i / steps))
            ).getData()
        )
        for i in range(1, steps + 1)
    ]
    total = np.zeros((6, 6))
    for transition in transitions:
        onward = np.linalg.solve(transition.T, transitions[-1].T).T
        total += onward @ each @ onward.T
    return (total + total.T) / 2
