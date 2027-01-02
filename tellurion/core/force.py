"""Immutable configuration for propagation force environments."""

import math
import numbers
import sys
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cached_property

import astropy.units as u

from tellurion.core.geodetic import DEFAULT_EARTH_MODEL, normalize_earth_model


def _warn_legacy(message):
    """Warn about the old dictionary interface (#218), at the line that used it.

    Skips Tellurion's own frames and those of `Mapping`, whose ``get`` and
    ``items`` call `ForceEnvironment` methods.
    """
    level, frame = 2, sys._getframe(1)
    while frame is not None and frame.f_globals.get("__name__", "").split(".")[0] in (
        "tellurion",
        "_collections_abc",
        "collections",
    ):
        level, frame = level + 1, frame.f_back
    warnings.warn(message, DeprecationWarning, stacklevel=level)


def _number(value, name, unit, *, positive=False):
    if isinstance(value, u.Quantity):
        try:
            value = value.to_value(unit)
        except u.UnitConversionError as exc:
            raise ValueError(
                f"{name} must have units compatible with {unit}, not {value.unit}; "
                f"pass a quantity in {unit}"
            ) from exc
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite scalar")
    value = float(value)
    if not math.isfinite(value) or (value <= 0 if positive else value < 0):
        raise ValueError(
            f"{name} must be finite and {'positive' if positive else 'nonnegative'}"
        )
    return value


@dataclass(frozen=True)
class DragOptions:
    """Atmospheric drag settings of a `ForceEnvironment`.

    `dragforce` makes these from its arguments, and is the simpler way to add
    drag.

    Parameters
    ----------
    model : {"hp", "dtm", "msis"}, optional
        The atmosphere's density model: Harris-Priester (the default), DTM2000
        or NRLMSISE-00.
    coefficient : float, optional
        The drag coefficient, by default 1.
    area : float or `~astropy.units.Quantity`, optional
        The cross-sectional area, by default 1 m²; a number is in square meters.
        It is stored as a number in square meters.
    coefficient_selected, area_selected : bool, optional
        Whether numerical propagation also computes the derivatives of the state
        with respect to that parameter. By default False.

    See Also
    --------
    dragforce : Add drag to a force environment.

    Examples
    --------
    >>> import astropy.units as u
    >>> import tellurion as tell
    >>> drag = tell.DragOptions("msis", coefficient=2.2, area=4 * u.m**2)
    >>> forces = tell.ForceEnvironment(8, 8, mass=500 * u.kg, drag=drag)
    >>> print(forces.drag.model, forces.drag.area)
    msis 4.0
    """

    model: str = "hp"
    coefficient: float | u.Quantity = 1.0
    area: float | u.Quantity = 1.0
    coefficient_selected: bool = False
    area_selected: bool = False

    def __post_init__(self):
        if self.model not in ("hp", "dtm", "msis"):
            raise ValueError(
                f"drag model must be 'hp', 'dtm', or 'msis', not {self.model!r}"
            )
        object.__setattr__(
            self,
            "coefficient",
            _number(self.coefficient, "coefficient", u.dimensionless_unscaled),
        )
        object.__setattr__(self, "area", _number(self.area, "area", u.m**2))
        if not isinstance(self.coefficient_selected, bool) or not isinstance(
            self.area_selected, bool
        ):
            raise ValueError("drag parameter selection flags must be bool")


@dataclass(frozen=True)
class SRPOptions:
    """Solar radiation pressure settings of a `ForceEnvironment`.

    `srpforce` makes these from its arguments, and is the simpler way to add
    solar radiation pressure.

    Parameters
    ----------
    coefficient : float, optional
        The radiation pressure coefficient, by default 1.5. It is 1 for a
        surface that absorbs all the light, and 2 for a flat mirror facing the
        Sun.
    area : float or `~astropy.units.Quantity`, optional
        The cross-sectional area facing the Sun, by default 1 m²; a number is in
        square meters. It is stored as a number in square meters. It is separate
        from drag's area.
    coefficient_selected, area_selected : bool, optional
        Whether numerical propagation also computes the derivatives of the state
        with respect to that parameter. By default False.

    See Also
    --------
    srpforce : Add solar radiation pressure to a force environment.

    Examples
    --------
    >>> import astropy.units as u
    >>> import tellurion as tell
    >>> srp = tell.SRPOptions(coefficient=1.3, area=20 * u.m**2)
    >>> forces = tell.ForceEnvironment(8, 8, mass=2000 * u.kg, srp=srp)
    >>> print(forces.srp.coefficient, forces.srp.area)
    1.3 20.0
    """

    coefficient: float | u.Quantity = 1.5
    area: float | u.Quantity = 1.0
    coefficient_selected: bool = False
    area_selected: bool = False

    def __post_init__(self):
        object.__setattr__(
            self,
            "coefficient",
            _number(self.coefficient, "coefficient", u.dimensionless_unscaled),
        )
        object.__setattr__(self, "area", _number(self.area, "area", u.m**2))
        if not isinstance(self.coefficient_selected, bool) or not isinstance(
            self.area_selected, bool
        ):
            raise ValueError(
                "solar radiation pressure parameter selection flags must be bool"
            )
        if self.area_selected and self.area == 0:
            raise ValueError(
                "derivatives with respect to the area need a positive area"
            )


@dataclass(frozen=True)
class ForceEnvironment(Mapping):
    """The forces on a spacecraft: gravity, drag and solar radiation pressure, or
    several bodies' gravity.

    For an orbit about the Earth, `setgravity`, `dragforce` and `srpforce` are
    the simpler way to make one. Make one directly for point masses, such as the
    Sun, Earth and Moon.

    Parameters
    ----------
    gravity_degree, gravity_order : int or None, optional
        Highest degree and order of the Earth's gravity field, by default 0 and
        0, a point mass. Set both to None for an environment that allows only
        analytic two-body propagation.
    mass : float or `~astropy.units.Quantity`, optional
        The spacecraft's mass, by default 100 kg; a number is in kilograms. It
        is stored as a number in kilograms.
    drag : `DragOptions`, optional
        Atmospheric drag; None, the default, is no drag. It needs a gravity
        field.
    point_mass_bodies : sequence of str, optional
        Unique Orekit body names, such as ``("Sun", "Earth", "Moon")``, for
        multibody propagation about the solar system's barycenter. It can't be
        combined with Earth harmonics, drag or solar radiation pressure. None,
        the default, is for Earth orbits.
    earth_model : {"iers2010", "wgs84"}, optional
        The Earth's reference ellipsoid, by default ``"iers2010"``, in any letter
        case. It applies to altitude, eclipse and visibility events and to
        ground stations given in LLA. The geodetic conversion functions take
        their own ``earth_model`` argument; pass this value to match.
    central_body : {"Earth", "Moon"}, optional
        By default ``"Earth"``. ``"Moon"`` is configuration only: it can't yet be
        used for propagation. With ``point_mass_bodies`` it doesn't select an
        attraction center.
    gravity_model : str, optional
        A gravity model's name. It is configuration only, like ``"Moon"``.
    srp : `SRPOptions`, optional
        Solar radiation pressure; None, the default, is none. It needs a gravity
        field, and works with numerical and DSST propagation.

    See Also
    --------
    setgravity : The Earth's gravity field.
    dragforce : Add drag.
    srpforce : Add solar radiation pressure.

    Notes
    -----
    The object is immutable; ``dataclasses.replace`` makes a changed copy.
    Reading it as a dictionary, with the keys it had before this class existed, is
    deprecated; use the attributes. Numerical controls, propagation mode
    and events are configured separately, in `propagate`.

    Examples
    --------
    >>> import tellurion as tell
    >>> cislunar = tell.ForceEnvironment(point_mass_bodies=("Sun", "Earth", "Moon"))
    >>> print(cislunar.point_mass_bodies)
    ('Sun', 'Earth', 'Moon')
    """

    gravity_degree: int | None = 0
    gravity_order: int | None = 0
    mass: float | u.Quantity = 100.0
    drag: DragOptions | None = None
    point_mass_bodies: Iterable[str] | None = None
    earth_model: str = DEFAULT_EARTH_MODEL
    central_body: str = "Earth"
    gravity_model: str | None = None
    srp: SRPOptions | None = None

    def __post_init__(self):
        if not isinstance(self.central_body, str) or (
            self.central_body.strip().casefold() not in ("earth", "moon")
        ):
            raise ValueError(
                f"central_body must be 'Earth' or 'Moon', not {self.central_body!r}"
            )
        object.__setattr__(self, "central_body", self.central_body.strip().title())
        if self.gravity_model is not None:
            if (
                not isinstance(self.gravity_model, str)
                or not self.gravity_model.strip()
            ):
                raise ValueError("gravity_model must be a nonempty string or None")
            object.__setattr__(self, "gravity_model", self.gravity_model.strip())
        object.__setattr__(self, "earth_model", normalize_earth_model(self.earth_model))
        degree, order = self.gravity_degree, self.gravity_order
        if (degree is None) != (order is None):
            raise ValueError(
                "gravity_degree and gravity_order must both be set or both be None; "
                "for example, pass gravity_degree=2, gravity_order=0"
            )
        if degree is not None:
            if (
                isinstance(degree, bool)
                or not isinstance(degree, numbers.Integral)
                or isinstance(order, bool)
                or not isinstance(order, numbers.Integral)
                or degree < 0
                or order < 0
                or order > degree
            ):
                raise ValueError(
                    "gravity degree and order must be integers with "
                    f"0 <= order <= degree, not degree={degree!r}, order={order!r}; "
                    "for example, use tell.setgravity(2, 0)"
                )
            object.__setattr__(self, "gravity_degree", int(degree))
            object.__setattr__(self, "gravity_order", int(order))
        object.__setattr__(
            self, "mass", _number(self.mass, "mass", u.kg, positive=True)
        )
        if self.drag is not None and not isinstance(self.drag, DragOptions):
            raise TypeError(
                "drag must be a DragOptions instance or None; "
                "use tell.DragOptions() or tell.dragforce(tell.setgravity(2, 0))"
            )
        if self.drag is not None and degree is None:
            raise ValueError(
                "drag requires a gravity field environment; "
                "set gravity_degree=2 and gravity_order=0"
            )
        if self.central_body != "Earth" and self.drag is not None:
            raise ValueError("drag is only supported for Earth-centered environments")
        if self.srp is not None:
            self._check_srp()
        if self.point_mass_bodies is not None:
            bodies = self.point_mass_bodies
            if isinstance(bodies, str):
                raise ValueError(
                    "point_mass_bodies must be a nonempty sequence of names"
                )
            bodies = tuple(bodies)
            if not bodies or any(
                not isinstance(b, str) or not b.strip() for b in bodies
            ):
                raise ValueError(
                    "point_mass_bodies must be a nonempty sequence of names"
                )
            bodies = tuple(b.strip() for b in bodies)
            if len({b.casefold() for b in bodies}) != len(bodies):
                raise ValueError("point_mass_bodies must not contain duplicates")
            if self.drag is not None or degree not in (None, 0):
                raise ValueError(
                    "point-mass bodies cannot be combined with Earth harmonics or drag"
                )
            if self.central_body != "Earth" or self.gravity_model is not None:
                raise ValueError(
                    "point-mass bodies cannot be combined with a central body "
                    "other than Earth or an explicit gravity model"
                )
            object.__setattr__(self, "point_mass_bodies", bodies)

    def _check_srp(self):
        if not isinstance(self.srp, SRPOptions):
            raise TypeError(
                "srp must be an SRPOptions instance or None; "
                "use tell.SRPOptions() or tell.srpforce(tell.setgravity(2, 0))"
            )
        if self.point_mass_bodies is not None:
            raise ValueError(
                "point-mass bodies cannot be combined with solar radiation pressure"
            )
        if self.gravity_degree is None:
            raise ValueError(
                "solar radiation pressure requires a gravity field environment; "
                "set gravity_degree=2 and gravity_order=0"
            )
        if self.central_body != "Earth":
            raise ValueError(
                "solar radiation pressure is only supported for Earth-centered "
                "environments"
            )

    @cached_property
    def _resolved_view(self):
        # Imported here: starts the JVM: only on use (#27)
        from tellurion.ork.force import _build_environment  # noqa: PLC0415

        if self.point_mass_bodies is not None:
            raise ValueError(
                "multibody environments cannot be represented as legacy dictionaries"
            )
        return _build_environment(self)

    @cached_property
    def _legacy_values(self):
        return self._resolved_view.to_legacy()

    def _read_legacy(self):
        _warn_legacy(
            "reading a ForceEnvironment as a dictionary is deprecated: use its "
            "attributes, such as forceenv.gravity_degree, forceenv.mass and "
            "forceenv.drag. The Orekit objects have no public replacement"
        )
        return self._legacy_values

    # Cached from Orekit, which can't be pickled; rebuilt when next used (#28)
    _CACHED = ("_resolved_view", "_legacy_values")

    def __getstate__(self):
        return {
            name: value
            for name, value in self.__dict__.items()
            if name not in self._CACHED
        }

    def __getitem__(self, key):
        return self._read_legacy()[key]

    def __iter__(self):
        return iter(self._read_legacy())

    def __len__(self):
        return len(self._read_legacy())
