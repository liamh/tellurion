"""Impulsive burns, to give to `tellurion.propagate`."""

import numbers
from dataclasses import dataclass
from datetime import datetime

import astropy.units as u
import numpy as np
from astropy.time import Time

_FRAMES = ("NTW", "LVLH", "inertial")
_EVENTS = ("apsis", "node", "altitude", "condition")


def _checked_event(at):
    """A copy of ``at``, with one event; `propagate` checks its options."""
    if len(at) != 1 or next(iter(at)) not in _EVENTS:
        raise ValueError(
            "at must have one event, 'apsis', 'node', 'altitude' or 'condition', "
            "such as at={'apsis': {'which': 'apogee'}}"
        )
    ((key, options),) = at.items()
    if options is None or options is False:
        raise ValueError(f"at={{{key!r}: {options!r}}} doesn't say when to burn")
    if isinstance(options, dict):
        if "stop" in options:
            raise ValueError("at can't have 'stop': a maneuver doesn't end the run")
        options = dict(options)
    return {key: options}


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
    """An impulsive burn: a sudden change of velocity at a time or an event.

    Give one or more to `propagate` as ``maneuvers``. The position doesn't
    change during the burn. The mass does, if ``isp`` is given, by the ideal
    rocket equation.

    Parameters
    ----------
    at : `~astropy.units.Quantity`, `~astropy.time.Time`, str or dict
        When to burn: a duration from the initial epoch, negative for a time
        before it, or an absolute time. A string is read by
        `~tellurion.abstime`.

        A dictionary is an event, as in the ``events`` of `propagate`, without
        ``"stop"``: ``{"apsis": {"which": "apogee"}}``,
        ``{"node": {"direction": "up"}}``,
        ``{"altitude": {"at": 500 * u.km, "direction": "down"}}``, or
        ``{"condition": function}``, with a function of the state or a
        dictionary with the function under ``"when"``.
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
    delay : `~astropy.units.Quantity`, optional
        How long after the event to burn, by default zero. Only for an event.
    count : int or None, optional
        How many times to burn, at successive events, by default 1. None is
        every time. Only for an event.

    Raises
    ------
    TypeError
        If ``dv`` or ``isp`` isn't a quantity, or ``at`` isn't a time.
    ValueError
        If ``dv`` doesn't have three finite components, ``frame`` isn't one of
        those, ``isp`` isn't positive, ``at`` doesn't have one of those events,
        ``delay`` is negative, ``count`` is less than 1, or ``delay`` or
        ``count`` is given without an event.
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

    Burn at the first apogee instead:

    >>> burn = tell.Maneuver(
    ...     at={"apsis": {"which": "apogee"}}, dv=[0, 50, 0] * u.m / u.s
    ... )
    >>> orbit = tell.sample_orbit("ell1")
    >>> result = tell.propagate(orbit, 1 * u.day, maneuvers=[burn], output="pvt")
    >>> print(len(result.events["maneuver"]))
    1
    """

    at: u.Quantity | Time | str | dict
    dv: u.Quantity
    frame: str = "NTW"
    isp: u.Quantity | None = None
    delay: u.Quantity = 0 * u.s
    count: int | None = 1

    def __post_init__(self):
        at = self.at
        if isinstance(at, dict):
            at = _checked_event(at)
        elif isinstance(at, u.Quantity):
            at = _checked(at, at.unit, "at", "time, such as 10 * u.min")
            if not at.unit.is_equivalent(u.s):
                raise u.UnitConversionError(
                    "at must have units of time, such as 10 * u.min"
                )
        elif isinstance(at, numbers.Real) or not isinstance(at, (Time, str, datetime)):
            raise TypeError(
                "at must be a duration from the initial epoch, such as "
                "10 * u.min, an absolute time, or a dictionary with an event"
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
        delay = _checked(self.delay, u.s, "delay", "time, such as 10 * u.min")
        if not delay.isscalar or delay < 0:
            raise ValueError("delay must be a single time, zero or positive")
        count = self.count
        if count is not None:
            if isinstance(count, bool) or not isinstance(count, numbers.Integral):
                raise TypeError("count must be a whole number, or None for every event")
            if count < 1:
                raise ValueError("count must be 1 or more, or None for every event")
        if not isinstance(at, dict) and (delay != 0 or count != 1):
            raise ValueError(
                "delay and count need an event, such as at={'apsis': "
                "{'which': 'apogee'}}; for a time, give one Maneuver per burn"
            )
        object.__setattr__(self, "delay", delay)
        object.__setattr__(self, "at", at)
        object.__setattr__(self, "dv", dv)
        object.__setattr__(self, "isp", isp)
