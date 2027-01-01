"""Impulsive burns, to give to `tellurion.propagate`."""

import numbers
from dataclasses import dataclass
from datetime import datetime

import astropy.units as u
import numpy as np
from astropy.time import Time

_FRAMES = ("NTW", "LVLH", "inertial")


def _checked(value, unit, name, example):
    """``value`` as a read-only copy in ``unit``, or a clear error."""
    advice = f"{name} must have units of {example}"
    if not isinstance(value, u.Quantity):
        raise TypeError(advice)
    try:
        value = u.Quantity(value, unit, dtype=float, copy=True)
    except u.UnitConversionError as exc:
        raise u.UnitConversionError(advice) from exc
    if not np.all(np.isfinite(value.value)):
        raise ValueError(f"{name} must be finite")
    value.flags.writeable = False
    return value


@dataclass(frozen=True, eq=False)
class Maneuver:
    """An impulsive burn: a sudden change of velocity at a given time.

    Give one or more to `propagate` as ``maneuvers``. The position doesn't
    change during the burn. The mass does, if ``isp`` is given, by the ideal
    rocket equation.

    Parameters
    ----------
    at : `~astropy.units.Quantity`, `~astropy.time.Time` or str
        When to burn: a duration from the initial epoch, negative for a time
        before it, or an absolute time. A string is read by
        `~tellurion.abstime`.
    dv : `~astropy.units.Quantity`
        The change of velocity, three components with units of speed, along
        the axes of ``frame``.
    frame : {"NTW", "LVLH", "inertial"}, optional
        The axes of ``dv``. The first two turn with the orbit about the Earth,
        and are those just before the burn:

        * ``"NTW"``, the default, as in `ntw`: normal to the velocity in the
          orbit plane, along the velocity, and along the angular momentum;
        * ``"LVLH"``, as in `lvlh`: radially outward, along-track, and along
          the angular momentum;
        * ``"inertial"``: the axes of EME2000, or of ICRF for multibody
          propagation.
    isp : `~astropy.units.Quantity`, optional
        Specific impulse, with units of time. Without it, the mass doesn't
        change.

    Raises
    ------
    TypeError
        If ``dv`` or ``isp`` isn't a quantity, or ``at`` isn't a time.
    ValueError
        If ``dv`` doesn't have three finite components, ``frame`` isn't one of
        those, or ``isp`` isn't positive.
    astropy.units.UnitConversionError
        If a quantity has the wrong kind of units.

    See Also
    --------
    propagate : Propagate with maneuvers.
    setgravity : Sets the spacecraft's initial mass.

    Examples
    --------
    Raise an orbit with 50 m/s along the velocity, an hour after the epoch:

    >>> import astropy.units as u
    >>> import tellurion as tell
    >>> burn = tell.Maneuver(at=1 * u.hour, dv=[0, 50, 0] * u.m / u.s, isp=300 * u.s)
    >>> orbit = tell.sample_orbit("leo1")
    >>> result = tell.propagate(orbit, 2 * u.hour, maneuvers=[burn], output="pvt")
    >>> done = result.events["maneuver"]
    >>> print(done.aux["mass before"].round(2), done.aux["mass after"].round(2))
    [100.] kg [98.31] kg
    """

    at: u.Quantity | Time | str
    dv: u.Quantity
    frame: str = "NTW"
    isp: u.Quantity | None = None

    def __post_init__(self):
        at = self.at
        if isinstance(at, u.Quantity):
            at = _checked(at, at.unit, "at", "time, such as 10 * u.min")
            if not at.unit.is_equivalent(u.s):
                raise u.UnitConversionError(
                    "at must have units of time, such as 10 * u.min"
                )
        elif isinstance(at, numbers.Real) or not isinstance(at, (Time, str, datetime)):
            raise TypeError(
                "at must be a duration from the initial epoch, such as "
                "10 * u.min, or an absolute time"
            )
        if not getattr(at, "isscalar", True):
            raise ValueError("at must be a single time; give one Maneuver per burn")
        dv = _checked(self.dv, u.m / u.s, "dv", "speed, such as [0, 50, 0] * u.m / u.s")
        if dv.shape != (3,):
            raise ValueError("dv must have three components, along the axes of frame")
        if self.frame not in _FRAMES:
            raise ValueError(
                f"frame must be 'NTW', 'LVLH' or 'inertial', not {self.frame!r}"
            )
        isp = self.isp
        if isp is not None:
            isp = _checked(isp, u.s, "isp", "time, such as 300 * u.s")
            if not isp.isscalar or isp <= 0:
                raise ValueError("isp must be a single positive time")
        object.__setattr__(self, "at", at)
        object.__setattr__(self, "dv", dv)
        object.__setattr__(self, "isp", isp)
