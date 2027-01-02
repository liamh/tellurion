"""Orekit's circular restricted three-body problem, in normalized units."""

import numpy as np

from tellurion.ork import ensure_orekit_initialized

ensure_orekit_initialized()

from org.hipparchus.exception import MathRuntimeException
from org.hipparchus.geometry.euclidean.threed import Vector3D
from org.hipparchus.ode.nonstiff import DormandPrince853Integrator
from org.orekit.bodies import CelestialBodyFactory, CR3BPSystem
from org.orekit.errors import OrekitException
from org.orekit.propagation import SpacecraftState
from org.orekit.propagation.numerical import NumericalPropagator
from org.orekit.propagation.numerical.cr3bp import CR3BPForceModel
from org.orekit.time import AbsoluteDate
from org.orekit.utils import AbsolutePVCoordinates, PVCoordinates

_MIN_STEP, _MAX_STEP, _TOLERANCE = 1e-12, 0.1, 1e-13


def _system(mass_ratio):
    """Orekit's system. Its equations depend only on the mass ratio.

    Orekit wants two bodies that it knows, for the directions of its rotating
    frame, which aren't used here. So the Earth and the Moon stand in for any.
    """
    return CR3BPSystem(
        CelestialBodyFactory.getEarth(),
        CelestialBodyFactory.getMoon(),
        1.0,
        float(mass_ratio),
    )


def _leg(system, values, times):
    """States at times that are all after, or all before, the start."""
    frame, start = system.getRotatingFrame(), AbsoluteDate.J2000_EPOCH
    engine = NumericalPropagator(
        DormandPrince853Integrator(_MIN_STEP, _MAX_STEP, _TOLERANCE, _TOLERANCE)
    )
    engine.setOrbitType(None)
    engine.setIgnoreCentralAttraction(True)
    engine.addForceModel(CR3BPForceModel(system))
    initial = PVCoordinates(
        Vector3D(*map(float, values[:3])), Vector3D(*map(float, values[3:]))
    )
    engine.setInitialState(
        SpacecraftState(AbsolutePVCoordinates(frame, start, initial))
    )
    generator = engine.getEphemerisGenerator()
    last = times[np.argmax(np.abs(times))]
    try:
        # One normalized unit of time is a second to Orekit
        engine.propagate(start.shiftedBy(float(last)))
    except (OrekitException, MathRuntimeException) as exc:
        raise RuntimeError(
            "the propagation failed, probably because the trajectory passes too "
            f"close to the center of a body: {exc.getMessage()}"
        ) from exc
    ephemeris = generator.getGeneratedEphemeris()
    found = []
    for time in times:
        date = start.shiftedBy(float(time))
        state = ephemeris.propagate(date).getAbsPVA()
        vectors = state.getPosition(date, frame), state.getVelocity(date, frame)
        found.append([value for vector in vectors for value in vector.toArray()])
    return np.array(found)


def propagate(values, times, mass_ratio):
    """States at times from the start, a row of six for each."""
    system = _system(mass_ratio)
    found = np.tile(np.asarray(values, float), (len(times), 1))
    for chosen in (times > 0, times < 0):
        if chosen.any():
            found[chosen] = _leg(system, values, times[chosen])
    return found
