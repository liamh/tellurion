"""Custom units

This module defines additional units beyond those in astropy.units.
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final
import warnings
import numpy as np
from tellurion.astro import quantity_utils as quant
from astropy.units.core import def_unit
import astropy.units as u
from astropy.coordinates import Angle

# Make the scalar structured quantity a singleton vector
def _tovector_method(self):
    warnings.warn(
        "Quantity.tovector is deprecated; use np.atleast_1d(q) instead.",
        DeprecationWarning, stacklevel=2,
    )
    return u.Quantity([self]) if self.isscalar else self

u.Quantity.tovector = _tovector_method

################################################################################
##### Default and SI units
################################################################################

def gravconstunits(d):
    """Return a copy of a units mapping with the gravitational-constant unit.

    The unit is length³/time² from the mapping's own length and time units,
    so a mapping made from another one stays consistent with it::

        myunits = tell.gravconstunits({**tell.prefunits, "length": u.m})

    The argument is not changed.
    """
    return {**d, "gravconst": d["length"] ** 3 / d["time"] ** 2}

# Define the unit - automatically registers in astropy.units namespace
def_unit(
    ['rev', 'revolution'],
    2 * np.pi * u.radian,
    namespace=globals(),
    doc="A revolution (full circle), useful for two-line elements (mean motion in rev/day)"
)

u.add_enabled_units(rev)
_units_getattr = getattr(u, "__getattr__", None)

def _deprecated_units_getattr(name):
    if name == "rev":
        warnings.warn(
            "astropy.units.rev is deprecated; use tell.rev instead.",
            DeprecationWarning, stacklevel=2,
        )
        return rev
    if _units_getattr is not None:
        return _units_getattr(name)
    raise AttributeError(f"module {u.__name__!r} has no attribute {name!r}")

u.__getattr__ = _deprecated_units_getattr

#: User's preferred units
prefunits: Final[Mapping[str, u.UnitBase]] = MappingProxyType(gravconstunits({
    "time": u.second, "length": u.km, "speed": u.km / u.second,
    "angle": u.degree, "angular speed": u.radian / u.second,
    "dimensionless": u.dimensionless_unscaled,
}))
""" Preferred units, used for displaying values. Read-only: to use other
units, pass your own mapping, such as one made with `gravconstunits`, where a
function takes ``unitlookup`` or ``specunits``. """

siunits: Final[Mapping[str, u.UnitBase]] = MappingProxyType(gravconstunits({
    "time": u.second, "length": u.m, "speed": u.m / u.second,
    "angle": u.radian, "angular speed": u.radian / u.second,
    "dimensionless": u.dimensionless_unscaled,
}))
""" SI units. Read-only. """

orkunits: Final[Mapping[str, u.UnitBase]] = siunits
""" Orekit uses SI units """

################################################################################
##### Angles
################################################################################

def normalizeangle(angle, wrapat=rev/2, exclude=()):
    """Add or subtract multiples of full revolutions so that angle
    falls in the semi-open range [-180 degrees, +180 degrees). The cut
    point can be changed by setting wrapat differently; for example,
    for [0, 360) degrees, set to tell.rev. Parts of structured quantities
    with names listed in `exclude` are not normalized. If
    exclude==True, no values are changed. Default is to exclude
    nothing. Excluding a structured field leaves all of its nested fields
    unchanged.
    """
    if exclude == True:
        return angle
    if type(angle) is u.Quantity:
        if type(angle.unit) is u.StructuredUnit:
            result = angle.copy()
            for k, v in quant.quantity_to_dict(angle).items():
                if k not in exclude:
                    result[k] = normalizeangle(v, wrapat, exclude)
            return result
        else:
            if u.get_physical_type(angle)=='angle':
                return normalizeangle(Angle(angle), wrapat)
            else:
                return angle
    elif type(angle) is Angle:
        return u.Quantity(angle.wrap_at(wrapat))
    else:
        return angle

# Export everything
__all__ = ['rev', 'revolution', 'prefunits', 'siunits', 'orkunits', 'gravconstunits', 'normalizeangle']
