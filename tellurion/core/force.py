"""Immutable configuration for propagation force environments."""

import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property

import astropy.units as u

from tellurion.core.geodetic import DEFAULT_EARTH_MODEL, normalize_earth_model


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
    """Atmospheric drag configuration; numeric area values are in m².

    The selection flags request derivatives with respect to the corresponding
    parameter when supported by the propagator.
    """

    model: str = "hp"
    coefficient: float = 1.0
    area: float = 1.0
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
class ForceEnvironment(Mapping):
    """Earth-orbit or multibody point-mass force configuration.

    ``central_body`` selects ``"Earth"`` (the default) or ``"Moon"``.
    ``gravity_model`` is an optional gravity-model identifier. Moon-centered
    environments and explicit gravity models are configuration only: they
    cannot yet be used for propagation or resolved to Orekit objects.
    ``gravity_degree`` and ``gravity_order`` select the gravity field;
    ``mass`` is in kg when given as a number. Set both gravity values to
    None for an analytic two-body environment.
    ``drag`` is a `DragOptions` instance or None. ``point_mass_bodies`` is
    a nonempty sequence of unique Orekit body names, or None for Earth-orbit
    propagation. Point masses cannot be combined with Earth harmonics or drag.
    For that separate barycentric mode, ``central_body`` retains its default
    and does not select an attraction center.
    ``earth_model`` selects the Earth reference ellipsoid, ``"iers2010"``
    (default) or ``"wgs84"`` in any letter case; it is stored in lowercase.
    It applies to the altitude, eclipse and visibility events and to ground
    stations given in LLA. The geodetic conversion functions take their own
    ``earth_model`` argument; pass this value to match.

    The object is immutable. Legacy dictionary keys can be read for
    compatibility, but are not the configuration API and cannot be assigned.
    Numerical controls, propagation mode and events are configured separately.
    """

    gravity_degree: int | None = 0
    gravity_order: int | None = 0
    mass: float = 100.0
    drag: DragOptions | None = None
    point_mass_bodies: tuple[str, ...] | None = None
    earth_model: str = DEFAULT_EARTH_MODEL
    central_body: str = "Earth"
    gravity_model: str | None = None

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

    # Cached from Orekit, which can't be pickled; rebuilt when next used (#28)
    _CACHED = ("_resolved_view", "_legacy_values")

    def __getstate__(self):
        return {
            name: value
            for name, value in self.__dict__.items()
            if name not in self._CACHED
        }

    def __getitem__(self, key):
        return self._legacy_values[key]

    def __iter__(self):
        return iter(self._legacy_values)

    def __len__(self):
        return len(self._legacy_values)
