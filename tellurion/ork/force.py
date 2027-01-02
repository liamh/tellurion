from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from typing import Any, overload

import astropy.units as u

from tellurion.core.force import (
    DragOptions,
    ForceEnvironment,
    SRPOptions,
    _warn_legacy,
)
from tellurion.core.geodetic import DEFAULT_EARTH_MODEL, earth_model_parameters
from tellurion.ork import ensure_orekit_initialized

ensure_orekit_initialized()

from org.orekit.bodies import CelestialBody, CelestialBodyFactory, OneAxisEllipsoid
from org.orekit.forces.drag import DragForce, DragSensitive, IsotropicDrag
from org.orekit.forces.gravity.potential import (
    GravityFieldFactory,
    NormalizedSphericalHarmonicsProvider,
    UnnormalizedSphericalHarmonicsProvider,
)
from org.orekit.forces.radiation import (
    IsotropicRadiationSingleCoefficient,
    RadiationSensitive,
    SolarRadiationPressure,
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
from org.orekit.utils import Constants, IERSConventions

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
    "srp_force": "srpforce",
    "srp_area": "srparea",
    "srp_coefficient": "srpcoef",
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
    srp_force: SolarRadiationPressure | None = None
    srp_area: float | None = None
    srp_coefficient: float | None = None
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


def setgravity(
    degree: int,
    order: int,
    mass: float | u.Quantity = 100.0,
    *,
    earth_model: str = DEFAULT_EARTH_MODEL,
) -> ForceEnvironment:
    """Make a force environment with the Earth's gravity field.

    Pass it to `propagate` as ``forceenv``, or to `dragforce` or `srpforce` to
    add drag or solar radiation pressure.

    Parameters
    ----------
    degree : int
        Highest degree of the gravity field. 0 is a point mass, and 2 with
        order 0 is J2 alone. The field in the standard Orekit data goes to
        degree 240.
    order : int
        Highest order, from 0 to ``degree``. 0 keeps only the zonal terms, which
        don't depend on longitude.
    mass : `~astropy.units.Quantity` or float, optional
        The spacecraft's mass, by default 100 kg; a number is in kilograms. It
        affects the orbit only through drag and solar radiation pressure.
    earth_model : {"iers2010", "wgs84"}, optional
        The reference ellipsoid, by default ``"iers2010"``, for altitude,
        eclipse and visibility events and for ground stations.

    Returns
    -------
    `~tellurion.ForceEnvironment`
        The environment, with gravity alone. It is immutable.

    Raises
    ------
    ValueError
        If ``degree`` and ``order`` aren't integers with
        0 ≤ ``order`` ≤ ``degree``, or ``mass`` isn't a positive mass.

    See Also
    --------
    dragforce : Add atmospheric drag.
    srpforce : Add solar radiation pressure.
    ForceEnvironment : The Sun, Moon and planets as point masses.

    Examples
    --------
    >>> import astropy.units as u
    >>> import tellurion as tell
    >>> j2 = tell.setgravity(2, 0)
    >>> field = tell.setgravity(20, 20, mass=500 * u.kg)
    >>> print(field.gravity_degree, field.gravity_order, field.mass)
    20 20 500.0
    """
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
    if environment.srp is not None:
        values = _add_srp(values, environment.srp)
    return values


def _resolve_environment(environment):
    if isinstance(environment, _ResolvedEnvironment):
        return environment
    if isinstance(environment, ForceEnvironment):
        return _build_environment(environment)
    if isinstance(environment, dict):
        _warn_legacy(
            "a dictionary as a force environment is deprecated: use "
            "tell.setgravity(...), tell.dragforce(...) or tell.ForceEnvironment(...)"
        )
        return _ResolvedEnvironment.from_legacy(environment)
    raise TypeError(
        f"forceenv must be a ForceEnvironment, not {type(environment).__name__}; "
        "use forceenv=tell.setgravity(2, 0)"
    )


def _view_environment(environment):
    if isinstance(environment, ForceEnvironment):
        if environment.point_mass_bodies is not None:
            return _build_environment(environment)
        return environment._resolved_view
    return _resolve_environment(environment)


# Default force & environment
deffe = setgravity(0, 0)

_swdata = CssiSpaceWeatherData("SpaceWeather-All-v1.2.txt")


default_atmdens = "hp"  # Harris-Priester


@overload
def dragforce(
    force: ForceEnvironment,
    atmdensname: str = default_atmdens,
    dragcoef: float | u.Quantity | Sequence[float | u.Quantity | bool] = 1.0,
    dragarea: float | u.Quantity | Sequence[float | u.Quantity | bool] = 1.0,
) -> ForceEnvironment: ...


@overload
def dragforce(
    force: dict[str, Any],
    atmdensname: str = default_atmdens,
    dragcoef: float | u.Quantity | Sequence[float | u.Quantity | bool] = 1.0,
    dragarea: float | u.Quantity | Sequence[float | u.Quantity | bool] = 1.0,
) -> dict[str, Any]: ...


def dragforce(
    force: ForceEnvironment | dict[str, Any],
    atmdensname: str = default_atmdens,
    dragcoef: float | u.Quantity | Sequence[float | u.Quantity | bool] = 1.0,
    dragarea: float | u.Quantity | Sequence[float | u.Quantity | bool] = 1.0,
) -> ForceEnvironment | dict[str, Any]:
    """Add atmospheric drag to a force environment.

    Parameters
    ----------
    force : `~tellurion.ForceEnvironment`
        The environment to add drag to, for example from `setgravity`, which
        also sets the spacecraft's mass. It isn't changed.
    atmdensname : {"hp", "dtm", "msis"}, optional
        The atmosphere's density model: Harris-Priester (the default), DTM2000
        or NRLMSISE-00.
    dragcoef : float or [float, bool], optional
        The drag coefficient, by default 1. In a list with True, as in
        ``[2.2, True]``, the derivatives of the state with respect to it are
        computed too, in numerical propagation.
    dragarea : float, `~astropy.units.Quantity` or [value, bool], optional
        The cross-sectional area, by default 1 m²; a number is in square meters.
        A list with True asks for derivatives, as for ``dragcoef``.

    Returns
    -------
    `~tellurion.ForceEnvironment`
        A new environment with drag.

    Raises
    ------
    ValueError
        If the model is unknown, the coefficient or area is negative or has the
        wrong kind of unit, or ``force`` has no gravity field.

    See Also
    --------
    setgravity : The gravity field and the spacecraft's mass.
    srpforce : Add solar radiation pressure.
    DragOptions : The drag settings, in the result's ``drag``.

    Notes
    -----
    Drag is proportional to the ballistic coefficient ``B = C_D A / m``. The
    defaults, with the default mass of 100 kg, give 0.01 m²/kg. Give your
    spacecraft's own values, since its lifetime depends on them.

    Examples
    --------
    >>> import astropy.units as u
    >>> import tellurion as tell
    >>> gravity = tell.setgravity(8, 8, mass=500 * u.kg)
    >>> forces = tell.dragforce(gravity, "hp", dragcoef=2.2, dragarea=4 * u.m**2)
    >>> print(forces.drag.coefficient, forces.drag.area)
    2.2 4.0
    """
    dc, dcjac = _value_selected(dragcoef, "dragcoef")
    da, dajac = _value_selected(dragarea, "dragarea")
    options = DragOptions(atmdensname, dc, da, dcjac, dajac)
    if isinstance(force, ForceEnvironment):
        return replace(force, drag=options)
    if isinstance(force, dict):
        return force | _add_drag(_resolve_environment(force), options).to_legacy()
    raise TypeError(
        f"force must be a ForceEnvironment, not {type(force).__name__}; "
        "use tell.dragforce(tell.setgravity(2, 0))"
    )


def _value_selected(value, name):
    """A parameter given as a value or ``[value, selected]``, as a pair."""
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(
                f"{name} must be a value or [value, selected]; "
                f"for example, use {name}=[1.0, False]"
            )
        return value
    return value, False


def srpforce(
    force: ForceEnvironment,
    srpcoef: float | u.Quantity | Sequence[float | u.Quantity | bool] = 1.5,
    srparea: float | u.Quantity | Sequence[float | u.Quantity | bool] = 1.0,
) -> ForceEnvironment:
    """Add solar radiation pressure to a force environment.

    Sunlight pushes on the spacecraft, away from the Sun, except in the Earth's
    shadow. Numerical and DSST propagation include it; other propagators raise
    an error.

    Parameters
    ----------
    force : `~tellurion.ForceEnvironment`
        The environment to add solar radiation pressure to, for example from
        `setgravity`, which also sets the spacecraft's mass, or from `dragforce`.
        It isn't changed.
    srpcoef : float or [float, bool], optional
        The radiation pressure coefficient, often written C_R, by default 1.5.
        It is 1 for a surface that absorbs all the light, and 2 for a flat mirror
        facing the Sun. In a list with True, as in ``[1.3, True]``, the
        derivatives of the state with respect to it are computed too, in
        numerical propagation.
    srparea : float, `~astropy.units.Quantity` or [value, bool], optional
        The cross-sectional area facing the Sun, by default 1 m²; a number is in
        square meters. It is separate from drag's area. A list with True asks for
        derivatives, as for ``srpcoef``.

    Returns
    -------
    `~tellurion.ForceEnvironment`
        A new environment with solar radiation pressure.

    Raises
    ------
    ValueError
        If the coefficient or area is negative or has the wrong kind of unit, or
        ``force`` has no gravity field.

    See Also
    --------
    setgravity : The gravity field and the spacecraft's mass.
    dragforce : Add atmospheric drag.
    SRPOptions : The settings, in the result's ``srp``.

    Notes
    -----
    In full sunlight the acceleration is ``P C_R A / m``, where ``P`` is the
    pressure of sunlight on a surface that absorbs it, about 4.56e-6 N/m² at 1
    au. The spacecraft is a sphere: the area is the same from every direction.
    Give your spacecraft's own values. Solar panels make the area of many
    satellites much larger than the body's.

    Examples
    --------
    >>> import astropy.units as u
    >>> import tellurion as tell
    >>> gravity = tell.setgravity(8, 8, mass=2000 * u.kg)
    >>> forces = tell.srpforce(gravity, srpcoef=1.3, srparea=20 * u.m**2)
    >>> print(forces.srp.coefficient, forces.srp.area)
    1.3 20.0
    """
    if not isinstance(force, ForceEnvironment):
        raise TypeError(
            f"force must be a ForceEnvironment, not {type(force).__name__}; "
            "use tell.srpforce(tell.setgravity(2, 0))"
        )
    cr, crjac = _value_selected(srpcoef, "srpcoef")
    area, areajac = _value_selected(srparea, "srparea")
    return replace(force, srp=SRPOptions(cr, area, crjac, areajac))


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
    # drag factor's (see `parameter_columns`).
    area = _driver(df, DragSensitive.GLOBAL_DRAG_FACTOR)
    area.setSelected(options.area_selected)
    _driver(df, DragSensitive.DRAG_COEFFICIENT).setSelected(
        options.coefficient_selected
    )
    return replace(
        force,
        drag_area=da,
        drag_coefficient=dc,
        ballistic_coefficient=da * dc / mass,
        atmosphere=atmdens,
        drag_force=df,
    )


def _add_srp(force, options):
    model = SolarRadiationPressure(
        force.sun,
        force.earth,
        IsotropicRadiationSingleCoefficient(options.area, options.coefficient),
    )
    # As for drag, the area derivative comes from the global factor's
    _driver(model, RadiationSensitive.GLOBAL_RADIATION_FACTOR).setSelected(
        options.area_selected
    )
    _driver(model, RadiationSensitive.REFLECTION_COEFFICIENT).setSelected(
        options.coefficient_selected
    )
    return replace(
        force,
        srp_force=model,
        srp_area=options.area,
        srp_coefficient=options.coefficient,
    )


def _driver(model, name):
    for driver in model.getParametersDrivers():
        if driver.getName() == name:
            return driver
    raise RuntimeError(f"Orekit force model {model} has no {name!r} parameter")


def _surface_forces(forceenv):
    """The drag and solar radiation pressure models that the environment has."""
    environment = _view_environment(forceenv)
    models = (environment.drag_force, environment.srp_force)
    return [model for model in models if model is not None]


def compute_pjac(forceenv):
    """Whether the Jacobian of drag or solar radiation pressure parameters
    should be calculated.
    """
    return any(
        driver.isSelected()
        for model in _surface_forces(forceenv)
        for driver in model.getParametersDrivers()
    )


def parameter_columns(forceenv, column_names):
    """Tellurion names and scale factors for Orekit's parameter Jacobian columns.

    Orekit names a column after the driver's time span, e.g.
    ``'Spandrag coefficient0'``. The areas have no drivers of their own: the
    acceleration is proportional to the force's global factor times the area,
    so the area derivative is the factor's divided by the area (the factor
    is 1).
    """
    environment = _view_environment(forceenv)
    names = {}
    for model in _surface_forces(environment):
        for driver in model.getParametersDrivers():
            span = driver.getNamesSpanMap().getFirstSpan()
            while span is not None:
                names[str(span.getData())] = str(driver.getName())
                span = span.next()
    areas = {
        str(DragSensitive.GLOBAL_DRAG_FACTOR): ("drag area", environment.drag_area),
        str(RadiationSensitive.GLOBAL_RADIATION_FACTOR): (
            "radiation area",
            environment.srp_area,
        ),
    }
    columns = []
    for column in column_names:
        name = names.get(str(column), str(column))
        if name in areas:
            name, area = areas[name]
            columns.append((name, 1.0 / area))
        else:
            columns.append((name, 1.0))
    return columns


# def atmdens(location, time, model = 'hp'):
#     return(envct[model].getDensity(time, location, envct['celestialframe']))
