"""What moves the satellite in an orbit fit: Orekit's propagator builders.

A builder makes the propagators that a fit tries, each from slightly different
values of the orbit and of any parameter of its forces.
"""

import astropy.units as u
import numpy as np
from jpype import JDouble

from tellurion.core.fit import _parameter_unit, _si
from tellurion.core.integrator import IntegratorOptions
from tellurion.core.spacetrack import MeanElementSetT
from tellurion.ork import convert, ensure_orekit_initialized, force, prop

ensure_orekit_initialized()

from org.hipparchus.exception import MathRuntimeException
from org.orekit.errors import OrekitException
from org.orekit.forces.gravity import HolmesFeatherstoneAttractionModel
from org.orekit.frames import FramesFactory
from org.orekit.orbits import (
    CartesianOrbit,
    KeplerianOrbit,
    OrbitType,
    PositionAngleType,
)
from org.orekit.propagation import PropagationType, SpacecraftState
from org.orekit.propagation.analytical.tle import TLE
from org.orekit.propagation.analytical.tle.generation import (
    FixedPointTleGenerationAlgorithm,
)
from org.orekit.propagation.conversion import (
    DormandPrince853IntegratorBuilder,
    DSSTPropagatorBuilder,
    KeplerianPropagatorBuilder,
    NumericalPropagatorBuilder,
    TLEPropagatorBuilder,
)
from org.orekit.time import TimeScalesFactory
from org.orekit.utils import CartesianDerivativesFilter

# A fit adjusts the state in steps of this size, in meters
_POSITION_SCALE = 1.0
# Not Brouwer-Lyddane: Orekit 13.1.9 multiplies derivatives by the Cartesian state
# by those of Keplerian elements (AbstractBatchLSModel.fetchEvaluatedMeasurement),
# so a fit stops at its start as if it had converged. Its conversion to mean
# elements also fails for many nearly circular orbits.
_PROPAGATORS = ("keplerian", "numerical", "dsst", "sgp4")
# What a fit can estimate of the forces, and the propagators that have it
_FORCE_PARAMETERS = {"dragcoef": ("numerical", "dsst"), "bstar": ("sgp4",)}
# A catalog number for a TLE made from a state, which isn't any satellite's
_NO_CATALOG_NUMBER = 99999


def _choose_propagator(propagator, start, forceenv, parameter):
    """The name of the propagator for a fit, and a check that it can do it."""
    tle = isinstance(start, MeanElementSetT)
    if tle and not start.time.isscalar:
        raise ValueError("start from one TLE, not a series: select it, as in start[-1]")
    if propagator == "auto":
        propagator = prop._select_propagator(start, forceenv)
        if propagator == "numerical" and _is_two_body(
            force._view_environment(forceenv)
        ):
            propagator = "keplerian"
    if propagator == "brouwer-lyddane":
        raise ValueError(
            "a fit can't use the Brouwer-Lyddane propagator, because Orekit's "
            "derivatives for it are wrong; use 'dsst' or 'numerical'"
        )
    if propagator not in _PROPAGATORS:
        raise ValueError(
            "propagator must be one of 'auto', "
            f"{', '.join(map(repr, _PROPAGATORS))}, not {propagator!r}"
        )
    if tle and propagator != "sgp4":
        raise ValueError(
            f"a TLE has mean elements for SGP4, and not for {propagator}; start from "
            "a state, such as tell.propagate(satellite, 0*u.s).pvt()"
        )
    if propagator != "sgp4":
        prop._check_environment(propagator, forceenv)
    if parameter and propagator not in _FORCE_PARAMETERS[parameter]:
        raise ValueError(
            f"the {propagator} propagator has no {parameter!r} to estimate; it is for "
            + " and ".join(map(repr, _FORCE_PARAMETERS[parameter]))
        )
    return propagator


def _is_two_body(forceenv):
    """Whether only the Earth's point mass acts on the satellite."""
    return (
        forceenv.gravity_degree_order in (None, (0, 0)) and forceenv.drag_force is None
    )


def _propagator_builder(start, forceenv, propagator="numerical"):
    """Orekit's builder of the propagators to try, for these forces.

    ``start`` is a state, or for SGP4 a `~tellurion.MeanElementSetT`.
    """
    if propagator == "sgp4":
        return TLEPropagatorBuilder(
            TLE(*start.tle),
            PositionAngleType.TRUE,
            _POSITION_SCALE,
            FixedPointTleGenerationAlgorithm(),
        )
    orbit = prop._convert_to_orbit(start, forceenv)
    # DSST's derivatives are by these elements, and the others' by the state
    orbit = (
        OrbitType.EQUINOCTIAL if propagator == "dsst" else OrbitType.CARTESIAN
    ).convertType(orbit)
    if propagator == "keplerian" or (
        propagator == "numerical" and _is_two_body(forceenv)
    ):
        return KeplerianPropagatorBuilder(
            orbit, PositionAngleType.TRUE, _POSITION_SCALE
        )
    options = IntegratorOptions()
    low, high, _ = options._steps_for(propagator)
    integrator = DormandPrince853IntegratorBuilder(
        low, high, options.position_tolerance.to_value(u.m)
    )
    if propagator == "dsst":
        builder = DSSTPropagatorBuilder(
            orbit,
            integrator,
            _POSITION_SCALE,
            PropagationType.OSCULATING,
            PropagationType.OSCULATING,
        )
        # Imported here: it imports prop
        from tellurion.ork.dsst import _force_models  # noqa: PLC0415

        models = _force_models(forceenv)
    else:
        builder = NumericalPropagatorBuilder(
            orbit, integrator, PositionAngleType.TRUE, _POSITION_SCALE
        )
        models = [
            HolmesFeatherstoneAttractionModel(forceenv.earth_frame, forceenv.gravity)
        ]
        if forceenv.drag_force is not None:
            models.append(forceenv.drag_force)
    builder.setMass(forceenv.mass)
    for model in models:
        builder.addForceModel(model)
    return builder


def _select_bstar(builder, select):
    (driver,) = builder.getPropagationParametersDrivers().getDrivers()
    driver.setSelected(select)


def _tle_from_state(start, forceenv):
    """A TLE with which SGP4 has this state at its epoch.

    The epoch is rounded as a TLE's is, to 1e-8 days or 0.9 ms.
    """
    orbit = prop._convert_to_orbit(start, forceenv)
    frame = FramesFactory.getTEME()
    orbit = KeplerianOrbit(
        orbit.getPVCoordinates(frame), frame, orbit.getDate(), orbit.getMu()
    )
    rounded = _make_tle(orbit)
    epoch = TLE(rounded.getLine1(), rounded.getLine2()).getDate()
    orbit = KeplerianOrbit(orbit.shiftedBy(epoch.durationFrom(orbit.getDate())))
    try:
        tle = FixedPointTleGenerationAlgorithm().generate(
            SpacecraftState(orbit), _make_tle(orbit)
        )
    except (OrekitException, MathRuntimeException) as exc:
        raise ValueError(
            "no TLE was found that has the starting state; start from a TLE of a "
            "similar orbit, as tell.MeanElementSetT(tle=...)"
        ) from exc
    return _mean_elements(tle)


def _make_tle(orbit):
    """A TLE with the elements of an orbit, as if they were mean ones."""
    date = orbit.getDate()
    return TLE(
        _NO_CATALOG_NUMBER,
        "U",
        date.getComponents(TimeScalesFactory.getUTC()).getDate().getYear(),
        0,
        "A",
        TLE.DEFAULT,
        0,
        date,
        orbit.getKeplerianMeanMotion(),
        0.0,
        0.0,
        orbit.getE(),
        orbit.getI(),
        orbit.getPerigeeArgument(),
        orbit.getRightAscensionOfAscendingNode(),
        orbit.getMeanAnomaly(),
        0,
        0.0,
    )


def _mean_elements(tle, scdata=None):
    return MeanElementSetT(
        tle=[str(tle.getLine1()), str(tle.getLine2())], scdata=scdata
    )


def _to_cartesian(builder, orbit, inertial):
    """Derivatives of the state in a frame by what the fit adjusted."""
    jacobian = JDouble[6, 6]
    orbit.getFrame().getTransformTo(inertial, orbit.getDate()).getJacobian(
        CartesianDerivativesFilter.USE_PV, jacobian
    )
    result = np.array(jacobian, dtype=float)
    if builder.getOrbitType() != OrbitType.CARTESIAN:
        by_elements = JDouble[6, 6]
        builder.getOrbitType().convertType(orbit).getJacobianWrtParameters(
            builder.getPositionAngleType(), by_elements
        )
        result = result @ np.array(by_elements, dtype=float)
    return result


def _parameter_si(name):
    """The size of Orekit's unit for a parameter of the forces, in SI units."""
    unit = _parameter_unit(name)
    return unit.to(_si(unit))


def _states(start, times, forceenv, propagator):
    """The satellite's state at each time, before or after its epoch."""
    elapsed = (times - start.time).to_value(u.s)
    unique, rows = np.unique(elapsed, return_inverse=True)
    options = {} if propagator != "dsst" else {"state_type": "osculating"}
    parts = [
        prop.propagate(
            start,
            part * u.s,
            include_init=False,
            forceenv=forceenv,
            propagator=propagator,
            events={"altitude": None},
            output="pvt",
            **options,
        ).pvt()
        for part in (unique[unique < 0][::-1], unique[unique >= 0])
        if len(part)
    ]
    if len(parts) == 2:
        parts = [parts[0][::-1].concatenate(parts[1])]
        return parts[0][rows]
    return (parts[0] if elapsed.max() >= 0 else parts[0][::-1])[rows]


def _state_of(orbit, inertial):
    """The state of an Orekit orbit, in a frame."""
    return convert._pvt(
        CartesianOrbit(
            orbit.getPVCoordinates(inertial), inertial, orbit.getDate(), orbit.getMu()
        )
    )
