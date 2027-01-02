"""The circular restricted three-body problem (CR3BP): systems and states."""

import dataclasses
from types import MappingProxyType

import astropy.units as u
import numpy as np
from astropy.table import QTable


@dataclasses.dataclass(frozen=True)
class System:
    """Two bodies in circular orbits around their barycenter.

    `tellurion.cr3bp.SYSTEMS` has the usual ones, so you need this only for
    another pair of bodies, or to change a value.

    Parameters
    ----------
    name : str
        The two bodies, the larger first, such as ``"Earth-Moon"``.
    mass_ratio : float
        The smaller body's mass divided by the sum of both, often called μ.
        The motion in normalized units depends only on this.
    length : `~astropy.units.Quantity`
        The distance between the bodies, which is the normalized unit of
        length.
    time : `~astropy.units.Quantity`
        The normalized unit of time. The bodies go around in 2π of these.

    Examples
    --------
    >>> from tellurion import cr3bp
    >>> moon = cr3bp.SYSTEMS["earth-moon"]
    >>> print(f"{moon.period.to('day'):.2f}")
    27.85 d
    """

    name: str
    mass_ratio: float
    length: u.Quantity
    time: u.Quantity

    def __post_init__(self):
        ratio = float(self.mass_ratio)
        if not 0 < ratio <= 0.5:
            raise ValueError(
                "mass_ratio must be the smaller body's mass divided by the sum of "
                f"both, above 0 and up to 0.5, not {ratio:g}"
            )
        object.__setattr__(self, "mass_ratio", ratio)
        for name, unit in (("length", u.km), ("time", u.s)):
            value = getattr(self, name)
            try:
                value = u.Quantity(value).to(unit)
            except (TypeError, u.UnitConversionError) as exc:
                raise TypeError(
                    f"{name} must be a quantity, such as 1*u.{unit}"
                ) from exc
            if not value.isscalar or not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be one positive value")
            object.__setattr__(self, name, value)

    @property
    def speed(self):
        """The normalized unit of speed: ``length`` divided by ``time``."""
        return (self.length / self.time).to(u.km / u.s)

    @property
    def period(self):
        """Time in which the two bodies go around each other once."""
        return 2 * np.pi * self.time

    @property
    def primary(self):
        """Position of the larger body, in the rotating frame."""
        return [-self.mass_ratio, 0, 0] * self.length

    @property
    def secondary(self):
        """Position of the smaller body, in the rotating frame."""
        return [1 - self.mass_ratio, 0, 0] * self.length

    @property
    def libration_points(self):
        """Positions of the libration points, by name, ``"L1"`` to ``"L5"``.

        L1 is between the bodies, L2 is beyond the smaller body, and L3 beyond
        the larger. L4 is ahead of the smaller body in its orbit, and L5 behind.
        """
        # Orekit has these too, but stops up to 50 km short (Sun-Mars L1)
        ratio = self.mass_ratio
        height = np.sqrt(0.75)
        places = {
            "L1": [_balance(ratio, -ratio, 1 - ratio), 0, 0],
            "L2": [_balance(ratio, 1 - ratio, 2), 0, 0],
            "L3": [_balance(ratio, -2, -ratio), 0, 0],
            "L4": [0.5 - ratio, height, 0],
            "L5": [0.5 - ratio, -height, 0],
        }
        return {name: place * self.length for name, place in places.items()}


def _balance(ratio, low, high):
    """Where nothing accelerates along x, between two values of x, normalized.

    The acceleration grows with x all the way between two bodies, or from one
    outward, so halving the interval finds the only place.
    """
    while True:
        x = (low + high) / 2
        if not low < x < high:
            return x
        larger, smaller = x + ratio, x - 1 + ratio
        acceleration = (
            x
            - (1 - ratio) * larger / abs(larger) ** 3
            - ratio * smaller / abs(smaller) ** 3
        )
        if acceleration < 0:
            low = x
        else:
            high = x


def _system(name, ratio, length, time):
    return System(name, ratio, length * u.km, time * u.s)


# From JPL's three-body periodic orbits API, https://ssd-api.jpl.nasa.gov/doc/
# periodic_orbits.html, version 1.0, on 2027-01-02
SYSTEMS = MappingProxyType(
    {
        system.name.lower(): system
        for system in (
            _system(
                "Earth-Moon", 1.215058560962404e-2, 389703.264829278, 382981.289129055
            ),
            _system("Sun-Earth", 3.0542e-6, 149597870.7, 5022635.34820215),
            _system(
                "Sun-Mars", 3.227154996101724e-7, 208321281.703548, 8253621.92588451
            ),
            _system(
                "Mars-Phobos", 1.611081404409632e-8, 9468.25503898377, 4451.83899462989
            ),
            _system(
                "Jupiter-Europa", 2.52801752854e-5, 668518.69872684, 48562.3417930319
            ),
            _system(
                "Saturn-Enceladus",
                1.901109735892602e-7,
                238529.333386019,
                18913.2798604104,
            ),
            _system(
                "Saturn-Titan", 2.366393158331484e-4, 1195677.15191758, 212238.272684231
            ),
        )
    }
)


def _find_system(system):
    if isinstance(system, System):
        return system
    try:
        return SYSTEMS[system.lower()]
    except (AttributeError, KeyError):
        raise ValueError(
            f"unknown system {system!r}; give a cr3bp.System, or one of "
            + ", ".join(map(repr, SYSTEMS))
        ) from None


def _in_units(value, scale, name):
    """A quantity as given, or a plain number in normalized units."""
    value = u.Quantity(value, dtype=float)
    if value.unit.is_equivalent(u.one):
        return value.to_value(u.one) * scale
    try:
        return value.to(scale.unit)
    except u.UnitConversionError:
        raise u.UnitConversionError(
            f"{name} must be in a unit such as {scale.unit}, or a plain number in "
            f"the system's normalized unit, not in {value.unit}"
        ) from None


class StateT:
    """Positions and velocities in the CR3BP's rotating frame.

    The origin is the barycenter of the two bodies, x points to the smaller
    one, z along their angular velocity, and y completes the axes. The frame
    turns with the bodies, so they don't move in it, and the velocity is
    relative to it. There is no date: times count from any start you like.

    Parameters
    ----------
    system : `System` or str
        The two bodies, such as ``"earth-moon"``, a name in
        `tellurion.cr3bp.SYSTEMS`.
    pos, vel : `~astropy.units.Quantity` or array_like
        Position and velocity, with x, y and z along the last axis. Plain
        numbers are in normalized units, as in textbooks.
    time : `~astropy.units.Quantity` or array_like, optional
        Time of each state; zero if not given. Plain numbers are in normalized
        units.

    Attributes
    ----------
    system : `System`
        The two bodies.
    pos : `~astropy.units.Quantity`
        Position, in km unless you gave another unit.
    vel : `~astropy.units.Quantity`
        Velocity, in km/s unless you gave another unit.
    time : `~astropy.units.Quantity`
        Time of each state, in s unless you gave another unit.

    Examples
    --------
    >>> from tellurion import cr3bp
    >>> state = cr3bp.StateT("earth-moon", [0.8, 0, 0], [0, 0.3, 0])
    >>> print(state.pos)
    [311762.6119      0.          0.    ] km
    """

    def __init__(self, system, pos, vel, time=None):
        self.system = _find_system(system)
        self.pos = _in_units(pos, self.system.length, "pos")
        self.vel = _in_units(vel, self.system.speed, "vel")
        if self.pos.shape[-1:] != (3,) or self.pos.ndim > 2:
            raise ValueError(
                "pos must have x, y and z, for one state or one row per state"
            )
        if self.vel.shape != self.pos.shape:
            raise ValueError("vel must have the same shape as pos")
        time = np.zeros(self.shape) if time is None else time
        self.time = _in_units(time, self.system.time, "time")
        if self.time.shape != self.shape:
            raise ValueError("time must have one value per state")
        if not all(np.all(np.isfinite(x)) for x in (self.pos, self.vel, self.time)):
            raise ValueError("pos, vel and time must be finite")

    @property
    def shape(self):
        """``()`` for one state, and ``(n,)`` for n states."""
        return self.pos.shape[:-1]

    @property
    def isscalar(self):
        """Whether this is one state instead of a series."""
        return self.shape == ()

    def __len__(self):
        if self.isscalar:
            raise TypeError("a single state has no len()")
        return self.shape[0]

    def __getitem__(self, key):
        if self.isscalar:
            raise TypeError("a single state can't be indexed")
        if isinstance(key, tuple):
            raise IndexError("states have one index")
        return self._take(key)

    def _take(self, key):
        return StateT(self.system, self.pos[key], self.vel[key], self.time[key])

    def __repr__(self):
        what = "state" if self.isscalar else f"{len(self)} states"
        return f"<{type(self).__name__}, {self.system.name}, {what}>"

    @property
    def normalized(self):
        """The values in normalized units: x, y, z and their rates.

        An array with these six along its last axis, without units.
        """
        return np.concatenate(
            [
                (self.pos / self.system.length).to_value(u.one),
                (self.vel / self.system.speed).to_value(u.one),
            ],
            axis=-1,
        )

    @property
    def jacobi(self):
        """The Jacobi constant, in normalized units.

        It stays the same along a trajectory. With distances r₁ and r₂ to the
        larger and the smaller body, and speed v, it is
        x² + y² + 2(1−μ)/r₁ + 2μ/r₂ − v², as JPL defines it. Some books add
        μ(1−μ).
        """
        values, ratio = self.normalized, self.system.mass_ratio
        pos, vel = values[..., :3], values[..., 3:]
        larger = np.linalg.norm(pos + [ratio, 0, 0], axis=-1)
        smaller = np.linalg.norm(pos - [1 - ratio, 0, 0], axis=-1)
        return (
            pos[..., 0] ** 2
            + pos[..., 1] ** 2
            + 2 * (1 - ratio) / larger
            + 2 * ratio / smaller
            - np.sum(vel**2, axis=-1)
        )

    def ephemeris(self):
        """A table of the states, one row for each, to look at."""
        table = QTable()
        table["time"] = np.atleast_1d(self.time).to(u.day)
        for values, names in ((self.pos, "x y z"), (self.vel, "vx vy vz")):
            for column, name in enumerate(names.split()):
                table[name] = np.atleast_2d(values)[:, column]
        return table


def propagate(initial, times):
    """Propagate a state in the circular restricted three-body problem.

    Only the gravity of the system's two bodies acts, as if each were a point.
    Nothing stops a trajectory that goes below a body's surface. `tell.propagate
    <tellurion.propagate>` is for real dates and forces.

    Parameters
    ----------
    initial : `StateT`
        One state.
    times : `~astropy.units.Quantity` or array_like
        Times after the initial state's, or before it if negative. Plain
        numbers are in normalized units. They can be in any order.

    Returns
    -------
    `StateT`
        The state at each time, or one state if ``times`` is one value. Its
        ``time`` counts from the same start as ``initial.time``.

    Examples
    --------
    >>> import astropy.units as u
    >>> from tellurion import cr3bp
    >>> start = cr3bp.StateT("earth-moon", [0.8, 0, 0], [0, 0.3, 0])
    >>> path = cr3bp.propagate(start, [0, 1, 2] * u.day)
    >>> path
    <StateT, Earth-Moon, 3 states>
    """
    if not isinstance(initial, StateT) or not initial.isscalar:
        raise TypeError("initial must be one cr3bp.StateT")
    system = initial.system
    times = _in_units(times, system.time, "times")
    if times.ndim > 1 or times.size == 0 or not np.all(np.isfinite(times)):
        raise ValueError("times must be one finite time or a list of them")

    from tellurion.ork import ensure_orekit_initialized  # noqa: PLC0415

    ensure_orekit_initialized()
    from tellurion.ork.cr3bp import propagate as orekit_propagate  # noqa: PLC0415

    values = orekit_propagate(
        initial.normalized,
        np.atleast_1d((times / system.time).to_value(u.one)),
        system.mass_ratio,
    ).reshape(*times.shape, 6)
    return StateT(system, values[..., :3], values[..., 3:], initial.time + times)
