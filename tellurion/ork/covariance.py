"""Covariances in other forms and at other times, with Orekit."""

import numpy as np
from astropy import units as u
from jpype import JDouble

from tellurion.core.force import ForceEnvironment
from tellurion.core.frame import FrameDescriptor
from tellurion.ork import convert, ensure_orekit_initialized, force, frame, prop
from tellurion.ork.noise import _density, _process_noise

ensure_orekit_initialized()

from org.orekit.frames import LOFType
from org.orekit.orbits import CartesianOrbit, OrbitType, PositionAngleType
from org.orekit.utils import CartesianDerivativesFilter

_LOCAL = {"LVLH": LOFType.LVLH, "NTW": LOFType.NTW}
_ORBITS = {
    "kepler": OrbitType.KEPLERIAN,
    "equinoctial": OrbitType.EQUINOCTIAL,
    "circular": OrbitType.CIRCULAR,
}


def jacobian(state, form):
    """Derivatives of a form of the state, by its position and velocity.

    In SI units and radians, with the order of `Covariance.names`.
    """
    if state.frame is None:
        raise ValueError(
            "the state must have a frame, such as "
            "tell.FrameDescriptor('Earth', 'EME2000')"
        )
    source = frame.resolve_orekit_frame(state.frame)
    result = JDouble[6, 6]
    if isinstance(form, FrameDescriptor):
        target = frame.resolve_orekit_frame(form)
        transform = source.getTransformTo(target, convert._abstime_to_okad(state.time))
        transform.getJacobian(CartesianDerivativesFilter.USE_PV, result)
        return np.array(result, dtype=float)
    if not source.isPseudoInertial():
        raise ValueError(
            f"{form!r} needs a state in an inertial frame, and this one is in "
            f"{state.frame.axes}"
        )
    # As an orbit it has the acceleration of two-body motion, which turns the axes
    orbit = CartesianOrbit(convert._tspvc(state), source, _mu())
    if form in _LOCAL:
        transform = _LOCAL[form].transformFromInertial(
            orbit.getDate(), orbit.getPVCoordinates()
        )
        transform.getJacobian(CartesianDerivativesFilter.USE_PV, result)
    else:
        _ORBITS[form].convertType(orbit).getJacobianWrtCartesian(
            PositionAngleType.MEAN, result
        )
    return np.array(result, dtype=float)


def _mu():
    return force._resolve_environment(force.deffe).earth_mu.to_value(u.m**3 / u.s**2)


def propagate(state, matrix, parameters, times, forceenv, noise):
    """The states and covariance matrices at other times."""
    density = _density(noise)
    forceenv = force.deffe if forceenv is None else forceenv
    # Biases and station locations don't affect the motion
    drag = "dragcoef" in parameters
    if "bstar" in parameters:
        raise ValueError(
            "a covariance with B* can't be propagated, since only SGP4 uses it; fit "
            "the TLE without estimating 'bstar'"
        )
    if drag:
        if not isinstance(forceenv, ForceEnvironment) or forceenv.drag is None:
            raise ValueError(
                "this covariance includes the drag coefficient, so give a forceenv "
                "with drag, such as the fit's: forceenv=fit.forceenv"
            )
        forceenv = force._selecting(forceenv, True)
    else:
        forceenv = force._selecting(forceenv, False)
    result = prop.propagate(
        state,
        times,
        include_init=False,
        forceenv=forceenv,
        events={"altitude": None, "stm": True},
        output="pvt",
    )
    states, derivatives = result.pvt(), result.derivatives
    size = 6 + len(parameters)
    transition = np.zeros((*derivatives.stm.shape[:-2], size, size))
    transition[...] = np.eye(size)
    transition[..., :6, :6] = derivatives.stm
    if drag:
        transition[..., :6, 6:7] = derivatives.parameter_jacobian
    matrices = transition @ matrix @ np.swapaxes(transition, -1, -2)
    if density:
        elapsed = np.atleast_1d((states.time - state.time).to_value(u.s))
        if np.any(elapsed < 0):
            raise ValueError("noise is only for later times than the state's")
        orbit = prop._convert_to_orbit(state, force._resolve_environment(forceenv))
        added = np.zeros((len(elapsed), size, size))
        for row, seconds in enumerate(elapsed):
            if seconds:
                added[row, :6, :6] = _process_noise(orbit, float(seconds), density)
        matrices = matrices + added.reshape(matrices.shape)
    return states, (matrices + np.swapaxes(matrices, -1, -2)) / 2
