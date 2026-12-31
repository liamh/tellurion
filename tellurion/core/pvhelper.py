import astropy.units as u
import numpy as np

from tellurion.astro import quantity_utils as quant, units

##################################################
####   Constants used to define field names   ####
##################################################

_eph_time = "time"
_eph_pos = "position"
_eph_vel = "velocity"
_ephemeris_columns = [_eph_time, _eph_pos, _eph_vel]
_ephemeris_columns_pos_only = [_eph_time, _eph_pos]
_posvel_pt = {_eph_pos: "length", _eph_vel: "speed"}
_sphpospt = ["angle", "angle", "length"]
_sphvelpt = ["angular speed", "angular speed", "speed"]


# These should be conditional on the units used
_pos_format = "10.3f"
_vel_format = "10.6f"

##################################################
####   Utility functions for coordinates      ####
##################################################

_ARRAY_WIDTHS = (3, 4, 6, 7)


def _normalize_cartesian_input(posvel):
    """Put Cartesian input in a form `_cartesianpv` accepts.

    Returns a ``(position, velocity)`` or ``(position,)`` tuple for Quantity
    input, so units are kept; a float array for plain numbers. Tuple parts
    are converted as needed and checked for matching Cartesian shapes. A list
    of tuples or Quantity arrays is handled per element by the caller.
    """
    if isinstance(posvel, tuple):
        example = "For example, use ([7000, 0, 0], [0, 7.5, 0])."
        if posvel and all(
            np.isscalar(part) or (isinstance(part, np.ndarray) and part.ndim == 0)
            for part in posvel
        ):
            raise ValueError(
                "For a flat Cartesian state, use a list, for example "
                "[7000, 0, 0, 0, 7.5, 0]."
            )
        if len(posvel) not in (1, 2):
            raise ValueError(f"A Cartesian tuple must have one or two parts. {example}")
        parts = []
        for part in posvel:
            if isinstance(part, (list, tuple)):
                try:
                    values = np.asarray(part, dtype=object)
                    if values.size and all(
                        isinstance(x, u.Quantity) and x.isscalar for x in values.flat
                    ):
                        part = u.Quantity(list(values.flat)).reshape(values.shape)
                    else:
                        part = np.asarray(part, dtype=float)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Invalid Cartesian tuple part. {example}"
                    ) from exc
            shape = np.shape(part)
            if len(shape) not in (1, 2) or shape[-1] != 3:
                raise ValueError(
                    f"Each Cartesian tuple part must have 3 columns, not shape "
                    f"{shape}. {example}"
                )
            parts.append(part)
        if len(parts) == 2 and np.shape(parts[0]) != np.shape(parts[1]):
            raise ValueError(
                f"Cartesian tuple parts must have matching shapes. {example}"
            )
        return tuple(parts)
    if isinstance(posvel, u.Quantity):
        if posvel.dtype.names:
            raise TypeError(
                "Structured Quantity input is not supported; pass a "
                "(position, velocity) tuple of Quantities."
            )
        if posvel.ndim == 0 or posvel.shape[-1] != 3:
            raise ValueError(
                f"A Quantity must have 3 position columns, not shape {posvel.shape}. "
                "Pass position and velocity as a (position, velocity) tuple of "
                "Quantities, since one Quantity can't mix length and speed units."
            )
        return (posvel,)
    if (
        isinstance(posvel, list)
        and posvel
        and all(isinstance(x, u.Quantity) and x.ndim == 0 for x in posvel)
    ):
        if len(posvel) not in (3, 6):
            raise ValueError(
                f"A list of Quantities must have 3 or 6 elements, not {len(posvel)}."
            )
        if len(posvel) == 3:
            return (u.Quantity(posvel),)
        return (u.Quantity(posvel[:3]), u.Quantity(posvel[3:]))
    arr = np.asarray(posvel, dtype=float)
    width = arr.shape[-1] if arr.ndim > 0 else 0
    if arr.ndim not in (1, 2) or width not in _ARRAY_WIDTHS:
        raise ValueError(
            f"Cartesian input must have 3, 4, 6 or 7 columns (position, position "
            f"and time, state, state and time), not shape {arr.shape}."
        )
    return arr


def _cartesianpv(posvel, isscalar, given=units.prefunits, convert=units.prefunits):
    """Create a u.Quantity position or position-velocity scalar or array."""
    scalar = isscalar
    pvunit = _posvel_pt
    posvel = _normalize_cartesian_input(posvel)

    if type(posvel) is tuple:
        scalar = len(posvel[0].shape) == 1
        if len(posvel) == 2:
            pv = {_eph_pos: posvel[0], _eph_vel: posvel[1]}
        else:
            pv = {_eph_pos: posvel[0]}
    else:
        # Convert to numpy array (handles list, ndarray, and other sequences)
        arr = np.asarray(posvel)
        width = arr.shape[-1] if arr.ndim > 0 else 0

        if width >= 6:
            if arr.ndim == 2:
                pv = {_eph_pos: arr[:, 0:3], _eph_vel: arr[:, 3:6]}
                scalar = False
            else:
                pv = {_eph_pos: arr[0:3], _eph_vel: arr[3:6]}
                scalar = True
        else:
            # Width 3, or 4 with a time column, which is dropped here.
            pvunit = _posvel_pt[_eph_pos]
            pv = {_eph_pos: arr[..., 0:3]}
            scalar = arr.ndim == 1

    for field, expected, example in (
        (_eph_pos, u.m, "[7000, 0, 0] * u.km"),
        (_eph_vel, u.m / u.s, "[0, 7.5, 0] * u.km / u.s"),
    ):
        value = pv.get(field)
        if isinstance(value, u.Quantity) and not value.unit.is_equivalent(expected):
            raise ValueError(
                f"Invalid {field} unit {value.unit!r}; expected units equivalent to "
                f"{expected}, for example {example}."
            )

    return quant.change_units(quant.make_quantity(pv, pvunit, scalar, given), convert)


def _sphericalpv(
    sph_position,
    sph_velocity=None,
    labels=("rtasc", "decl", "distance"),
    unitlookup=units.prefunits,
):
    """Make a spherical coordinate set for position and velocity

    Args:
        sph_position: [cylang, sphang, distance] where each can be:
            - Scalar number or u.Quantity
            - List of numbers or u.Quantity
            - np.array
        sph_velocity: Time derivatives of sph_position (optional, same format)
        labels: Field names for the coordinates
        unitlookup: Unit lookup dictionary

    Returns
    -------
        Structured quantity with spherical coordinates.
    """
    isscalar = np.ndim(sph_position[0]) == 0
    posdict = dict(zip(labels, sph_position, strict=True))
    if sph_velocity:
        # Include velocity components
        labels_r = [sym + "_r" for sym in labels]
        veldict = dict(zip(labels_r, sph_velocity, strict=True))
        unt = dict(zip([*labels, *labels_r], _sphpospt + _sphvelpt, strict=True))
        return quant.make_quantity(posdict | veldict, unt, isscalar, unitlookup)
    else:
        # Position only
        unt = dict(zip(labels, _sphpospt, strict=True))
        return quant.make_quantity(posdict, unt, isscalar, unitlookup)
