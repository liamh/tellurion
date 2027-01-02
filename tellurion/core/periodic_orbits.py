"""JPL's three-body periodic orbits."""

import json
import time
import urllib.error
import urllib.parse
import urllib.request

import astropy.units as u
import numpy as np

from tellurion.core.cr3bp import SYSTEMS, StateT, System, _find_system, _in_units

_URL = "https://ssd-api.jpl.nasa.gov/periodic_orbits.api"
_TRIES = 4

# For each family, JPL's name, the libration points and the branches it can have
_TRIANGLE, _LINE, _ALL = (
    ("L4", "L5"),
    ("L1", "L2", "L3"),
    ("L1", "L2", "L3", "L4", "L5"),
)
_NORTH, _EAST, _RATIO = ("N", "S"), ("E", "W"), "ratio"
_FAMILIES = {
    "halo": ("halo", _LINE, _NORTH),
    "lyapunov": ("lyapunov", _LINE, None),
    "vertical": ("vertical", _ALL, None),
    "axial": ("axial", _ALL, None),
    "long period": ("longp", _TRIANGLE, None),
    "short period": ("short", _TRIANGLE, None),
    "butterfly": ("butterfly", None, _NORTH),
    "dragonfly": ("dragonfly", None, _NORTH),
    "distant retrograde": ("dro", None, None),
    "distant prograde": ("dpo", None, None),
    "low prograde": ("lpo", None, _EAST),
    "resonant": ("resonant", None, _RATIO),
}
_SHORT = {short: name for name, (short, *_) in _FAMILIES.items()}


class PeriodicOrbitT(StateT):
    """Periodic orbits of the CR3BP, each given by one of its states.

    `tellurion.cr3bp.periodic_orbits` makes these. Index it to choose one
    orbit, or some of them with a slice or a mask.

    Parameters
    ----------
    system, pos, vel
        As for `StateT`.
    period : `~astropy.units.Quantity` or array_like
        Time in which each orbit repeats. Plain numbers are in normalized
        units.
    stability : array_like
        Stability index of each orbit. An orbit is stable at 1. With a large
        index, a small error grows by about twice the index in each period.
    family : str
        The family that the orbits belong to.

    Attributes
    ----------
    period : `~astropy.units.Quantity`
        In days, unless you gave another unit.
    stability : float or `~numpy.ndarray`
        Stability index.
    family : str
        The family.

    Notes
    -----
    It also has the attributes and methods of `StateT`, with times of zero.
    """

    def __init__(self, system, pos, vel, period, stability, family):
        super().__init__(system, pos, vel)
        period = u.Quantity(period, dtype=float)
        if period.unit.is_equivalent(u.one):
            period = _in_units(period, self.system.time, "period").to(u.day)
        self.period = period
        self.stability = np.asarray(stability, dtype=float)[()]
        self.family = family
        for name in ("period", "stability"):
            if np.shape(getattr(self, name)) != self.shape:
                raise ValueError(f"{name} must have one value per orbit")
        if not self.period.unit.is_equivalent(u.s) or not np.all(self.period > 0):
            raise ValueError("period must be a positive time")

    def _take(self, key):
        return PeriodicOrbitT(
            self.system,
            self.pos[key],
            self.vel[key],
            self.period[key],
            self.stability[key],
            self.family,
        )

    def __repr__(self):
        what = f"1 {self.family} orbit"
        if not self.isscalar:
            what = f"{len(self)} {self.family} orbits"
        return f"<{type(self).__name__}, {self.system.name}, {what}>"

    def ephemeris(self):
        """A table of the orbits, one row for each, to look at."""
        table = super().ephemeris()
        table.remove_column("time")
        table.add_columns(
            [
                np.atleast_1d(self.period).to(u.day),
                np.atleast_1d(self.jacobi),
                np.atleast_1d(self.stability),
            ],
            names=["period", "jacobi", "stability"],
            indexes=[0, 0, 0],
        )
        return table


def _fetch(query):
    """JPL's answer, as a dictionary."""
    url = f"{_URL}?{urllib.parse.urlencode(query)}"
    for attempt in range(1, _TRIES + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code == 400:
                message = json.loads(exc.read()).get("message", "")
                raise ValueError(f"JPL refused the request: {message}") from exc
            # It sometimes gives 502, and works when asked again
            if exc.code < 500 or attempt == _TRIES:
                raise ConnectionError(
                    f"JPL's periodic orbits service answered with error {exc.code}"
                ) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise ConnectionError(
                f"can't reach JPL's periodic orbits service: {exc}"
            ) from exc
        time.sleep(attempt)
    raise AssertionError


def _choice(name, value, allowed, family):
    """A value that a family needs, or a reason why it can't have it."""
    if allowed is None:
        if value is not None:
            raise ValueError(f"{family} orbits have no {name}")
        return None
    if allowed is _RATIO:
        parts = str(value).split(":")
        if len(parts) != 2 or not all(x.isdigit() and len(x) == 1 for x in parts):
            raise ValueError(
                "resonant orbits need branch, the resonance, such as '1:2'"
            )
        return "".join(parts)
    chosen = str(value).upper()
    if chosen not in allowed:
        raise ValueError(f"{family} orbits need {name}: {', '.join(allowed)}")
    return chosen


def _range(name, limits):
    try:
        low, high = limits
    except (TypeError, ValueError):
        low = high = np.nan
    if not low <= high or high <= 0:
        raise ValueError(f"{name} must be a lowest and a highest value")
    # JPL doesn't take 0 or infinity; leaving a limit out means the same
    found = {f"{name}min": low} if low > 0 else {}
    return found | ({f"{name}max": high} if np.isfinite(high) else {})


def periodic_orbits(
    system,
    family,
    *,
    point=None,
    branch=None,
    period=None,
    jacobi=None,
    stability=None,
):
    """Get a family of periodic orbits from JPL's three-body catalog.

    It needs a network connection, but no account. A whole family can have
    thousands of orbits.

    Parameters
    ----------
    system : str
        The two bodies, one of `tellurion.cr3bp.SYSTEMS`.
    family : str
        ``"halo"``, ``"lyapunov"``, ``"vertical"``, ``"axial"``,
        ``"long period"``, ``"short period"``, ``"butterfly"``,
        ``"dragonfly"``, ``"distant retrograde"`` (or ``"dro"``),
        ``"distant prograde"`` (``"dpo"``), ``"low prograde"`` (``"lpo"``) or
        ``"resonant"``. JPL doesn't have all of them for every system.
    point : str, optional
        The libration point, needed for halo and Lyapunov orbits (``"L1"`` to
        ``"L3"``), long and short period orbits (``"L4"`` or ``"L5"``), and
        vertical and axial orbits (any of the five).
    branch : str, optional
        ``"N"`` or ``"S"``, north or south, for halo, butterfly and dragonfly
        orbits; ``"E"`` or ``"W"``, east or west, for low prograde orbits; and
        the resonance, such as ``"1:2"``, for resonant orbits.
    period : `~astropy.units.Quantity` or array_like, optional
        Shortest and longest period, such as ``[6, 8] * u.day``. Plain numbers
        are in normalized units.
    jacobi, stability : array_like, optional
        Lowest and highest Jacobi constant and stability index.

    Returns
    -------
    `PeriodicOrbitT`
        The orbits, in the order of the catalog.

    Raises
    ------
    ValueError
        If the catalog has no such orbits.
    ConnectionError
        If JPL's service can't be reached.

    Notes
    -----
    The data is from NASA/JPL's `Three-Body Periodic Orbits
    <https://ssd.jpl.nasa.gov/tools/periodic_orbits.html>`_.
    """
    system = _find_system(system)
    key = system.name.lower()
    if SYSTEMS.get(key) != system:
        raise ValueError(
            f"JPL has no periodic orbits for this {system.name} system; it has "
            + ", ".join(SYSTEMS)
        )
    name = str(family).lower()
    name = _SHORT.get(name, name)
    if name not in _FAMILIES:
        raise ValueError(f"unknown family {family!r}; choose from {list(_FAMILIES)}")
    code, points, branches = _FAMILIES[name]
    query = {"sys": key, "family": code}
    point = _choice("point", point, points, name)
    branch = _choice("branch", branch, branches, name)
    if point:
        query["libr"] = point[1]
    if branch:
        query["branch"] = branch
    if period is not None:
        limits = _in_units(period, system.time, "period") / system.time
        query |= _range("period", np.atleast_1d(limits.to_value(u.one)).tolist())
    if jacobi is not None:
        query |= _range("jacobi", jacobi)
    if stability is not None:
        query |= _range("stab", stability)

    answer = _fetch(query)
    if not int(answer["count"]):
        raise ValueError(_nothing_found(answer, name, system))
    column = {field: place for place, field in enumerate(answer["fields"])}
    data = np.array(answer["data"], dtype=float)
    given = answer["system"]
    return PeriodicOrbitT(
        System(
            given["name"],
            float(given["mass_ratio"]),
            float(given["lunit"]) * u.km,
            float(given["tunit"]) * u.s,
        ),
        data[:, [column[x] for x in ("x", "y", "z")]],
        data[:, [column[x] for x in ("vx", "vy", "vz")]],
        data[:, column["period"]],
        data[:, column["stability"]],
        name,
    )


def _nothing_found(answer, name, system):
    message = f"JPL has no such {name} orbits for {system.name}"
    limits = answer.get("limits") or {}
    if not {"period", "jacobi", "stability"} <= limits.keys():
        return message
    low, high = (np.array(limits["period"], float) * system.time).to_value(u.day)
    return (
        f"{message}. This family has periods from {low:.4g} to {high:.4g} days, "
        "Jacobi constants from {:.4g} to {:.4g} and stability indices from "
        "{:.4g} to {:.4g}".format(
            *map(float, [*limits["jacobi"], *limits["stability"]])
        )
    )
