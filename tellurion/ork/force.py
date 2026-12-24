from __future__ import annotations

from dataclasses import dataclass, fields, replace

import astropy.units as u
import numpy as np

from tellurion.core.force import DragOptions, ForceEnvironment
from tellurion.ork import ensure_orekit_initialized

ensure_orekit_initialized()

from org.orekit.bodies import CelestialBody, CelestialBodyFactory, OneAxisEllipsoid
from org.orekit.forces.drag import DragForce, DragSensitive, IsotropicDrag
from org.orekit.forces.gravity.potential import (
    GravityFieldFactory,
    NormalizedSphericalHarmonicsProvider,
    UnnormalizedSphericalHarmonicsProvider,
)
from org.orekit.frames import Frame, FramesFactory
from org.orekit.models.earth.atmosphere import (
    DTM2000,
    NRLMSISE00,
    Atmosphere,
    HarrisPriester,
)
from org.orekit.models.earth.atmosphere.data import CssiSpaceWeatherData
from org.orekit.time import TimeScalarFunction, TimeScalesFactory

# from .
from org.orekit.utils import Constants, IERSConventions

from tellurion.core.geodetic import DEFAULT_EARTH_MODEL, earth_model_parameters

MOON_FLATTENING = 0.0012

OneAxisEllipsoid.__repr__ = lambda self: (
    f"<Near-spherical body equatorial radius {self.getEquatorialRadius()}m, "
    f"polar radius difference {-self.getEquatorialRadius() * self.getFlattening()}m >"
)

_LEGACY_NAMES = {
    "earth_frame": "earthframe",
    "celestial_frame": "celestialframe",
    "earth_angular_speed": "earthangspd",
    "earth_flattening": "earthflat",
    "sun_radius": "sunrad",
    "spherical_earth": "sphalt",
    "earth_radius": "earthrad",
    "earth_mu": "earthmu",
    "gravity_unnormalized": "gravity-unnorm",
    "gravity_degree_order": "gravity-degree-order",
    "drag_force": "dragforce",
    "drag_area": "dragarea",
    "drag_coefficient": "dragcoef",
    "ballistic_coefficient": "B",
    "atmosphere": "atmdens",
    "srp_model": "srpmodel",
}


@dataclass(frozen=True)
class _ResolvedEnvironment:
    """Run-specific Orekit objects and physical constants."""

    earth_frame: Frame | None = None
    celestial_frame: Frame | None = None
    earth_angular_speed: float | None = None
    earth_flattening: float | None = None
    sun: CelestialBody | None = None
    sun_radius: u.Quantity | None = None
    gmst: TimeScalarFunction | None = None
    earth: OneAxisEllipsoid | None = None
    spherical_earth: OneAxisEllipsoid | None = None
    moon: OneAxisEllipsoid | None = None
    earth_radius: u.Quantity | None = None
    earth_mu: u.Quantity | None = None
    gravity: NormalizedSphericalHarmonicsProvider | None = None
    gravity_unnormalized: UnnormalizedSphericalHarmonicsProvider | None = None
    gravity_degree_order: tuple[int, int] | None = None
    mass: float | None = None
    atmosphere: Atmosphere | None = None
    drag_force: DragForce | None = None
    drag_area: float | None = None
    drag_coefficient: float | None = None
    ballistic_coefficient: float | None = None
    srp_model: object | None = None
    crp: float | None = None
    area: float | None = None
    extra: dict[str, object] | None = None

    @classmethod
    def from_legacy(cls, values):
        names = {f.name for f in fields(cls)} - {"extra"}
        aliases = {legacy: name for name, legacy in _LEGACY_NAMES.items()}
        kwargs = {}
        extra = {}
        for key, value in values.items():
            name = aliases.get(key, key)
            if name in names:
                kwargs[name] = value
            else:
                extra[key] = value
        if kwargs.get("gravity_degree_order") is not None:
            kwargs["gravity_degree_order"] = tuple(kwargs["gravity_degree_order"])
        return cls(**kwargs, extra=extra or None)

    def to_legacy(self):
        values = dict(self.extra or {})
        for item in fields(self):
            if item.name == "extra":
                continue
            value = getattr(self, item.name)
            if value is not None:
                if item.name == "gravity_degree_order":
                    value = list(value)
                values[_LEGACY_NAMES.get(item.name, item.name)] = value
        return values

    def body(self, name):
        if name == "earth":
            body = self.earth
        elif name == "moon":
            body = self.moon
        else:
            body = None
        if body is not None:
            return body
        if self.extra is not None and name in self.extra:
            return self.extra[name]
        raise KeyError(name)


def celestial(force):
    efr = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
    _, efl = earth_model_parameters(DEFAULT_EARTH_MODEL)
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
            MOON_FLATTENING,
            CelestialBodyFactory.getMoon().getBodyOrientedFrame(),
        ),
    }


def setgravity(degree, order, mass=100.0, *, earth_model=DEFAULT_EARTH_MODEL):
    """Create an Earth gravity environment; numeric mass is in kilograms."""
    return ForceEnvironment(degree, order, mass, earth_model=earth_model)


def kepleranalytic(*, earth_model=DEFAULT_EARTH_MODEL):
    """Create the analytic two-body Earth environment."""
    return ForceEnvironment(None, None, earth_model=earth_model)


def _build_environment(environment):
    """Build fresh Orekit objects for an immutable force configuration."""
    if environment.central_body != "Earth":
        raise ValueError("Moon-centered force environments are not yet supported")
    if environment.gravity_model is not None:
        raise ValueError("explicit gravity models are not yet supported")
    degree = environment.gravity_degree
    order = environment.gravity_order
    eg = GravityFieldFactory.getNormalizedProvider(
        0 if degree is None else degree, 0 if order is None else order
    )
    earth_frame = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
    radius, flattening = earth_model_parameters(environment.earth_model)
    values = _ResolvedEnvironment(
        earth_frame=earth_frame,
        celestial_frame=FramesFactory.getEME2000(),
        earth_angular_speed=Constants.IERS2010_EARTH_ANGULAR_VELOCITY,
        earth_flattening=flattening,
        sun=CelestialBodyFactory.getSun(),
        sun_radius=Constants.SUN_RADIUS * u.m,
        gmst=IERSConventions.IERS_2010.getGMSTFunction(
            TimeScalesFactory.getUT1(IERSConventions.IERS_2010, True)
        ),
        earth=OneAxisEllipsoid(radius, flattening, earth_frame),
        spherical_earth=OneAxisEllipsoid(radius, 0.0, earth_frame),
        moon=OneAxisEllipsoid(
            Constants.MOON_EQUATORIAL_RADIUS,
            MOON_FLATTENING,
            CelestialBodyFactory.getMoon().getBodyOrientedFrame(),
        ),
        earth_radius=radius * u.m,
        earth_mu=eg.getMu() * u.m**3 / u.s**2,
        gravity=eg if degree is not None else None,
        gravity_unnormalized=(
            GravityFieldFactory.getUnnormalizedProvider(degree, order)
            if degree is not None
            else None
        ),
        gravity_degree_order=(
            (eg.getMaxDegree(), eg.getMaxOrder()) if degree is not None else None
        ),
        mass=environment.mass if degree is not None else None,
    )
    if environment.drag is not None:
        values = _add_drag(values, environment.drag)
    return values


def _resolve_environment(environment):
    if isinstance(environment, _ResolvedEnvironment):
        return environment
    if isinstance(environment, ForceEnvironment):
        return _build_environment(environment)
    if isinstance(environment, dict):
        return _ResolvedEnvironment.from_legacy(environment)
    raise TypeError("forceenv must be a ForceEnvironment or legacy dictionary")


def _view_environment(environment):
    if isinstance(environment, ForceEnvironment):
        if environment.point_mass_bodies is not None:
            return _build_environment(environment)
        return environment._resolved_view
    return _resolve_environment(environment)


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
        return force | _add_drag(_resolve_environment(force), options).to_legacy()
    raise TypeError("force must be a ForceEnvironment or legacy dictionary")


def _add_drag(force, options):
    match options.model:
        case "hp":  # Harris-Priester atmospheric density model
            atmdens = HarrisPriester(force.sun, force.earth)
        case "dtm":  # DTM2000 atmospheric density model
            atmdens = DTM2000(_swdata, force.sun, force.earth)
        case "msis":
            atmdens = NRLMSISE00(_swdata, force.sun, force.earth)
    mass = force.mass
    da, dc = options.area, options.coefficient
    df = DragForce(atmdens, IsotropicDrag(da, dc))
    # Orekit has no area driver: the area derivative comes from the global
    # drag factor's (see `drag_parameter_columns`).
    area = _drag_driver(df, DragSensitive.GLOBAL_DRAG_FACTOR)
    area.setSelected(options.area_selected)
    _drag_driver(df, DragSensitive.DRAG_COEFFICIENT).setSelected(
        options.coefficient_selected)
    return replace(
        force,
        drag_area=da,
        drag_coefficient=dc,
        ballistic_coefficient=da * dc / mass,
        atmosphere=atmdens,
        drag_force=df,
    )


def _drag_driver(drag_force, name):
    for driver in drag_force.getParametersDrivers():
        if driver.getName() == name:
            return driver
    raise RuntimeError(f"Orekit drag force has no {name!r} parameter")


def compute_drag_pjac(forceenv):
    """Boolean indicating whether the atmospheric drag parameters Jacobian
    should be calculated."""
    drag = _view_environment(forceenv).drag_force
    return drag is not None and any(
        driver.isSelected() for driver in drag.getParametersDrivers()
    )


def drag_parameter_columns(forceenv, column_names):
    """Tellurion names and scale factors for Orekit's parameter Jacobian columns.

    Orekit names a column after the driver's time span, e.g.
    ``'Spandrag coefficient0'``. The drag area has no driver of its own: the
    acceleration is proportional to the global drag factor times the area,
    so the area derivative is the drag factor's divided by the area (the
    factor is 1).
    """
    environment = _view_environment(forceenv)
    names = {}
    for driver in environment.drag_force.getParametersDrivers():
        span = driver.getNamesSpanMap().getFirstSpan()
        while span is not None:
            names[str(span.getData())] = str(driver.getName())
            span = span.next()
    columns = []
    for column in column_names:
        name = names.get(str(column), str(column))
        if name == DragSensitive.GLOBAL_DRAG_FACTOR:
            columns.append(("drag area", 1.0 / environment.drag_area))
        else:
            columns.append((name, 1.0))
    return columns


# def atmdens(location, time, model = 'hp'):
#     return(envct[model].getDensity(time, location, envct['celestialframe']))
