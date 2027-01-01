"""Burns, to give to `tellurion.propagate`."""

import numbers
from collections.abc import Callable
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


def _checked_profile(thrust):
    """The pieces of a thrust profile, as a tuple of (duration, coefficients)."""
    form = (
        "a thrust profile must be a list with, for each piece, how long it lasts "
        "and its coefficients, such as thrust=[(30 * u.s, [0, 400] * u.N)]"
    )
    try:
        pairs = [tuple(piece) for piece in thrust]
    except TypeError as exc:
        raise TypeError(form) from exc
    if not pairs or any(len(pair) != 2 for pair in pairs):
        raise ValueError(form)
    pieces = []
    for number, (duration, force) in enumerate(pairs, 1):
        name = f"the duration of piece {number} of thrust"
        duration = _checked(duration, u.s, name, "time, such as 30 * u.s")
        if not duration.isscalar or duration.value < 1e-3:
            raise ValueError(f"{name} must be a single time of at least 1 ms")
        name = f"the coefficients of piece {number} of thrust"
        force = _checked(force, u.N, name, "force, such as [0, 400] * u.N")
        if force.ndim != 1 or not force.size:
            raise ValueError(f"{name} must be a list, such as [0, 400] * u.N")
        if _least(force.value) < -1e-9 * np.abs(force.value).sum():
            raise ValueError(f"the thrust of piece {number} goes below zero")
        pieces.append((duration, force))
    if not any(force.value.any() for _, force in pieces):
        raise ValueError("a thrust profile must have some thrust")
    return tuple(pieces)


def _least(coefficients):
    """The least value of the polynomial for x from 0 to 1."""
    polynomial = np.polynomial.Polynomial(coefficients)
    turns = polynomial.deriv().roots()
    turns = turns.real[(turns.real > 0) & (turns.real < 1)]
    return polynomial(np.array([0.0, 1.0, *turns])).min()


def _checked_vector(value, name):
    """Three numbers that give a direction, as a read-only array."""
    advice = f"{name} must be three numbers, such as [0, 1, 0]"
    if isinstance(value, u.Quantity):
        raise TypeError(f"{advice}, without units")
    try:
        value = np.array(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError(advice) from exc
    if value.shape != (3,) or not np.all(np.isfinite(value)) or not value.any():
        raise ValueError(f"{advice}, and not all zero")
    value.flags.writeable = False
    return value


def _checked_ramp(ramp):
    """The times to ramp up and down, as two values."""
    ramp = _checked(ramp, u.s, "ramp", "time, such as 30 * u.s")
    if ramp.shape not in ((), (2,)) or np.any(ramp.value < 0):
        raise ValueError(
            "ramp must be one time for both ramps, or two, such as "
            "[20, 40] * u.s, and not negative"
        )
    return np.broadcast_to(ramp, (2,), subok=True)


def _checked_when(when, thrust):
    """A copy of ``when``; `propagate` checks the time between checks."""
    if when is None:
        return None
    if thrust is None:
        raise ValueError(
            "when needs thrust, such as thrust=400 * u.N; for an impulsive burn, "
            "give an event as at"
        )
    if isinstance(when, dict):
        if "when" not in when or when.keys() - {"when", "check every"}:
            raise ValueError(
                "when as a dictionary must have the function under 'when', and "
                "optionally 'check every'"
            )
        if callable(when["when"]):
            return dict(when)
    elif callable(when) or (isinstance(when, str) and when == "sunlight"):
        return when
    raise ValueError(
        "when must be 'sunlight' or a function that takes a state, such as "
        "lambda state: state.position_vector[2] > 0 * u.km"
    )


@dataclass(frozen=True, eq=False)
class Maneuver:
    """A burn, impulsive or with thrust, to give to `propagate`.

    Give one or more as ``maneuvers``. By default a burn is impulsive: the
    velocity changes at once, by ``dv``. The mass does too, if ``isp`` is
    given, by the ideal rocket equation. With ``thrust``, the burn starts at
    ``at`` and lasts as long as it takes.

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
        dictionary with the function under ``"when"``. A burn with thrust
        can't start at an event.
    dv : `~astropy.units.Quantity`, optional
        The change of velocity, three components with units of speed, along
        the axes of ``frame``. Needed unless ``thrust`` is a profile. With
        thrust, this is what the burn would change the velocity by without
        gravity, if it didn't turn.

        For a burn worked out from the orbit, as in stationkeeping, give a
        function instead. It gets the state just before the burn, a
        `~tellurion.PositionVelocityT`, and returns the change of velocity, or
        None for no burn.
    frame : {"NTW", "LVLH", "inertial"}, optional
        The axes of ``dv``. The first two turn with the orbit about the Earth,
        and are those just before an impulsive burn. During a burn with
        thrust, the thrust turns with them:

        * ``"NTW"``, the default, as in `ntw`: normal to the velocity in the
          orbit plane, along the velocity, and along the angular momentum;
        * ``"LVLH"``, as in `lvlh`: radially outward, along-track, and along
          the angular momentum;
        * ``"inertial"``: the axes of EME2000, or of ICRF for multibody
          propagation.
    isp : `~astropy.units.Quantity`, optional
        Specific impulse, with units of time. Without it, the mass doesn't
        change. Needed with ``thrust``.
    delay : `~astropy.units.Quantity`, optional
        How long after the event to burn, by default zero. Only for an event.
    count : int or None, optional
        How many times to burn, at successive events, by default 1. None is
        every time. Times when ``dv`` is a function that returns None don't
        count. Only for an event.
    thrust : `~astropy.units.Quantity` or list, optional
        The engine's thrust, with units of force. The burn lasts as long as it
        must to deliver ``dv``. Only for numerical propagation.

        A list is a thrust profile. Each item is a piece of the burn, in order:
        how long it lasts, and the coefficients ``[c0, c1, c2, ...]``, with
        units of force, of the thrust ``c0 + c1*x + c2*x**2 + ...``. Here ``x``
        is the fraction of the piece that has passed, from 0 to 1. So
        ``(30 * u.s, [0, 400] * u.N)`` rises from zero to 400 N in 30 s.
    ramp : `~astropy.units.Quantity`, optional
        How long the thrust takes to rise linearly to ``thrust``, and to fall
        to zero at the end. Two values give different times for the two.
    direction : array-like, optional
        The direction of the thrust, three numbers along the axes of
        ``frame``, in place of ``dv`` for a thrust profile. Its length doesn't
        matter.
    when : "sunlight", callable or dict, optional
        When the engine may run, in a maneuver with ``thrust``. By default it
        runs without a break. ``"sunlight"`` turns it off in the Earth's shadow
        and penumbra. A function of the state, as in
        ``events["condition"]`` of `propagate`, turns it off while the answer
        isn't true or positive; a dictionary with the function under ``"when"``
        can also set ``"check every"``. The burn goes on until the engine has
        run for as long as it must.

    Raises
    ------
    TypeError
        If ``at`` isn't a time, or a value that needs units has none.
    ValueError
        If ``dv`` doesn't have three finite components, ``frame`` isn't one of
        those, ``isp`` isn't positive, ``at`` doesn't have one of those events,
        ``delay`` is negative, ``count`` is less than 1, or ``delay`` or
        ``count`` is given without an event. If ``thrust`` isn't positive, a
        profile goes below zero, or ``thrust`` is given with an event, without
        ``isp`` or with a function for ``dv``. If ``dv``, ``direction``,
        ``ramp`` and ``thrust`` don't go together. If ``when`` isn't one of
        those, or is given without ``thrust``.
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
    >>> import numpy as np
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

    At each ascending node, make up for what drag has taken from the semimajor
    axis, once it is more than 500 m:

    >>> def raise_orbit(state):
    ...     low = 6878 * u.km - state.kepler().elements["sma"]
    ...     if low < 500 * u.m:
    ...         return None
    ...     speed = np.linalg.norm(state.velocity_vector)
    ...     return [0, 1, 0] * speed * low / (2 * 6878 * u.km)
    >>> keep = tell.Maneuver(
    ...     at={"node": {"direction": "up"}}, dv=raise_orbit, count=None
    ... )

    Raise an orbit with an engine of 10 N, and see how long that takes:

    >>> burn = tell.Maneuver(
    ...     at=1 * u.hour, dv=[0, 50, 0] * u.m / u.s, isp=300 * u.s, thrust=10 * u.N
    ... )
    >>> orbit = tell.sample_orbit("leo1")
    >>> result = tell.propagate(orbit, 2 * u.hour, maneuvers=[burn], output="pvt")
    >>> print(result.events["maneuver"].aux["duration"].round(1))
    [495.8] s
    """

    at: u.Quantity | Time | str | dict
    dv: u.Quantity | Callable | None = None
    frame: str = "NTW"
    isp: u.Quantity | None = None
    delay: u.Quantity = 0 * u.s
    count: int | None = 1
    thrust: u.Quantity | list | None = None
    ramp: u.Quantity | None = None
    direction: np.ndarray | None = None
    when: str | Callable | dict | None = None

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
        dv = self.dv
        if dv is not None and not callable(dv):
            dv = _checked(dv, u.m / u.s, "dv", "speed, such as [0, 50, 0] * u.m / u.s")
            if dv.shape != (3,):
                raise ValueError(
                    "dv must have three components, along the axes of frame"
                )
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
        self._check_thrust(at, dv, isp)
        object.__setattr__(self, "when", _checked_when(self.when, self.thrust))
        object.__setattr__(self, "delay", delay)
        object.__setattr__(self, "at", at)
        object.__setattr__(self, "dv", dv)
        object.__setattr__(self, "isp", isp)

    def _check_thrust(self, at, dv, isp):
        """Check and set the fields of a burn with thrust."""
        thrust, ramp, direction = self.thrust, self.ramp, self.direction
        profile = thrust is not None and not isinstance(thrust, u.Quantity)
        if profile:
            if isinstance(thrust, numbers.Real):
                raise TypeError("thrust must have units of force, such as 400 * u.N")
            thrust = _checked_profile(thrust)
            if dv is not None:
                raise ValueError(
                    "a thrust profile already fixes the delta-v; give direction, "
                    "such as [0, 1, 0], in place of dv"
                )
            if direction is None:
                raise ValueError(
                    "a thrust profile needs a direction, such as direction=[0, 1, 0]"
                )
            if ramp is not None:
                raise ValueError(
                    "ramp can't be used with a thrust profile; put the ramps in the "
                    "profile, such as (30 * u.s, [0, 400] * u.N)"
                )
            direction = _checked_vector(direction, "direction")
        else:
            if direction is not None:
                raise ValueError(
                    "direction is only for a thrust profile; otherwise dv gives the "
                    "direction"
                )
            if dv is None:
                raise ValueError("a maneuver needs dv, or a thrust profile")
            if thrust is None and ramp is not None:
                raise ValueError("ramp needs thrust, such as thrust=400 * u.N")
        if thrust is None:
            return
        if callable(dv):
            raise ValueError(
                "dv can't be a function in a maneuver with thrust; leave out thrust "
                "for an impulsive burn"
            )
        if not profile:
            thrust = _checked(thrust, u.N, "thrust", "force, such as 400 * u.N")
            if not thrust.isscalar or thrust <= 0:
                raise ValueError(
                    "thrust must be a single positive force, or a list with the "
                    "pieces of a profile"
                )
            if not dv.value.any():
                raise ValueError("a maneuver with thrust needs a dv that isn't zero")
            if ramp is not None:
                ramp = _checked_ramp(ramp)
        if isp is None:
            raise ValueError("a maneuver with thrust needs isp, such as 300 * u.s")
        if isinstance(at, dict):
            raise ValueError(
                "a maneuver with thrust can't start at an event; give its time, or "
                "leave out thrust for an impulsive burn"
            )
        object.__setattr__(self, "thrust", thrust)
        object.__setattr__(self, "ramp", ramp)
        object.__setattr__(self, "direction", direction)
