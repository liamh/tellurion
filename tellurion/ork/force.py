from dataclasses import replace

import astropy.units as u
import numpy as np

from tellurion.core.force import DragOptions, ForceEnvironment
from tellurion.ork import ensure_orekit_initialized

ensure_orekit_initialized()

from org.orekit.bodies import CelestialBodyFactory, OneAxisEllipsoid
from org.orekit.forces.drag import DragForce, IsotropicDrag
from org.orekit.forces.gravity.potential import GravityFieldFactory
from org.orekit.frames import FramesFactory
from org.orekit.models.earth.atmosphere import (
    DTM2000,
    NRLMSISE00,
    HarrisPriester,
)
from org.orekit.models.earth.atmosphere.data import CssiSpaceWeatherData
from org.orekit.time import TimeScalesFactory

# from .
from org.orekit.utils import Constants, IERSConventions

OneAxisEllipsoid.__repr__ = lambda self: (
    f"<Near-spherical body equatorial radius {self.getEquatorialRadius()}m, "
    f"polar radius difference {-self.getEquatorialRadius() * self.getFlattening()}m >"
)


def celestial(force):
    efr = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
    efl = Constants.IERS2010_EARTH_FLATTENING
    return {
        "earthframe": efr,
        "celestialframe": FramesFactory.getEME2000(),
        "earthangspd": Constants.IERS2010_EARTH_ANGULAR_VELOCITY,
        "earthflat": efl,
        "sun": CelestialBodyFactory.getSun(),
        "sunrad": Constants.SUN_RADIUS * u.m,
        "gmst": IERSConventions.IERS_2010.getGMSTFunction(
            TimeScalesFactory.getUT1(IERSConventions.IERS_2010, True)
        ),
        "earth": OneAxisEllipsoid(force["earthrad"].si.value, efl, efr),
        "sphalt": OneAxisEllipsoid(force["earthrad"].si.value, 0.0, efr),
        "moon": OneAxisEllipsoid(
            Constants.MOON_EQUATORIAL_RADIUS,
            0.0012,
            CelestialBodyFactory.getMoon().getBodyOrientedFrame(),
        ),
    }


def setgravity(degree, order, mass=100.0):
    """Create an Earth gravity environment; numeric mass is in kilograms."""
    return ForceEnvironment(degree, order, mass)


def kepleranalytic():
    """Create the analytic two-body Earth environment."""
    return ForceEnvironment(None, None)


def _build_environment(environment):
    """Build fresh Orekit objects for an immutable force configuration."""
    degree = environment.gravity_degree
    order = environment.gravity_order
    eg = GravityFieldFactory.getNormalizedProvider(
        0 if degree is None else degree, 0 if order is None else order
    )
    values = {"earthrad": eg.getAe() * u.m, "earthmu": eg.getMu() * u.m**3 / u.s**2}
    if degree is not None:
        values.update({
            "gravity": eg,
            "gravity-unnorm": GravityFieldFactory.getUnnormalizedProvider(degree, order),
            "gravity-degree-order": [eg.getMaxDegree(), eg.getMaxOrder()],
            "mass": environment.mass,
        })
    values = celestial(values) | values
    if environment.drag is not None:
        values = _add_drag(values, environment.drag)
    return values


def _resolve_environment(environment):
    if isinstance(environment, ForceEnvironment):
        return _build_environment(environment)
    if isinstance(environment, dict):
        return environment
    raise TypeError("forceenv must be a ForceEnvironment or legacy dictionary")


# Default force & environment
deffe = setgravity(0, 0)

_swdata = CssiSpaceWeatherData("SpaceWeather-All-v1.2.txt")


# This will find the unnormalized coefficients independent of any simulation.
# Returns three arrays: zonals (J2,...), Cnm, Snm
def unnormcoef(degree, order, when=0.0 * u.s):
    provider = GravityFieldFactory.getUnnormalizedProvider(degree, order)
    deg = provider.maxDegree
    ord = provider.maxOrder
    if deg > 0:
        if ord > 0:
            cnm = np.zeros((deg - 1, ord))
            with np.nditer(cnm, flags=["multi_index"], op_flags=["writeonly"]) as it:
                for x in it:
                    n = it.multi_index[0] + 2
                    m = it.multi_index[1]
                    if n >= m:
                        x[...] = provider.onDate(when).getUnnormalizedCnm(n, m)
            snm = np.zeros((deg - 1, ord))
            with np.nditer(snm, flags=["multi_index"], op_flags=["writeonly"]) as it:
                for x in it:
                    n = it.multi_index[0] + 2
                    m = it.multi_index[1]
                    if n >= m:
                        x[...] = provider.onDate(when).getUnnormalizedSnm(n, m)
        else:
            cnm = np.zeros(deg - 1)
            with np.nditer(cnm, flags=["multi_index"], op_flags=["writeonly"]) as it:
                for x in it:
                    provider_on_date = provider.onDate(when)
                    x[...] = provider_on_date.getUnnormalizedCnm(
                        it.multi_index[0] + 2, 0
                    )
            snm = np.zeros(deg - 1)
            with np.nditer(snm, flags=["multi_index"], op_flags=["writeonly"]) as it:
                for x in it:
                    provider_on_date = provider.onDate(when)
                    x[...] = provider_on_date.getUnnormalizedSnm(
                        it.multi_index[0] + 2, 0
                    )
        znl = -cnm[:, 0]
    else:
        znl = None
        cnm = None
        snm = None
    return (znl, cnm, snm)


default_atmdens = "hp"  # Harris-Priester


def dragforce(force, atmdensname=default_atmdens, dragcoef=1.0, dragarea=1.0):
    """Add atmospheric drag force to the force model. Default
    spacecraft parameters gives B = C_D A/m = 0.01 m^2/kg
    `atmdens` is one of `'hp'` for Harris-Priester (default), `'dtm'`
    for DTM2000, or `'msis'` for NRLMSIS.

    The parameters `dragcoef` and `dragarea` should be either a
    numerical value, or a list of numerical value and a boolean. The
    boolean specifies whether the Jacobian matrix should be computed;
    if only a number is given, then the Jacobian will not be computed
    for that parameter.
    """
    def parameter(value, name):
        if isinstance(value, (list, tuple)):
            if len(value) != 2:
                raise ValueError(f"{name} must be a value or [value, selected]")
            return value
        return value, False

    dc, dcjac = parameter(dragcoef, "dragcoef")
    da, dajac = parameter(dragarea, "dragarea")
    options = DragOptions(atmdensname, dc, da, dcjac, dajac)
    if isinstance(force, ForceEnvironment):
        return replace(force, drag=options)
    if isinstance(force, dict):
        return _add_drag(force, options)
    raise TypeError("force must be a ForceEnvironment or legacy dictionary")


def _add_drag(force, options):
    match options.model:
        case "hp":  # Harris-Priester atmospheric density model
            atmdens = HarrisPriester(force["sun"], force["earth"])
        case "dtm":  # DTM2000 atmospheric density model
            atmdens = DTM2000(_swdata, force["sun"], force["earth"])
        case "msis":
            atmdens = NRLMSISE00(_swdata, force["sun"], force["earth"])
    mass = force["mass"]
    da, dc = options.area, options.coefficient
    df = DragForce(atmdens, IsotropicDrag(da, dc))
    df.getParametersDrivers()[0].setSelected(options.area_selected)
    df.getParametersDrivers()[1].setSelected(options.coefficient_selected)
    drforce = {
        "dragarea": da,
        # Cross-sectional area perpendicular to atmosphere direction, m^2
        "dragcoef": dc,  # Coefficient of drag
        "B": da * dc / mass,
        "atmdens": atmdens,
        "dragforce": df,
    }
    return force | drforce


def compute_drag_pjac(forceenv):
    """Boolean indicating whether the atmospheric drag parameters Jacobian
    should be calculated."""
    return forceenv.get("dragforce") and (
        forceenv["dragforce"].getParametersDrivers()[0].isSelected()
        or forceenv["dragforce"].getParametersDrivers()[1].isSelected()
    )


# def atmdens(location, time, model = 'hp'):
#     return(envct[model].getDensity(time, location, envct['celestialframe']))
