"""Orbital elements user interface."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, overload

import astropy.units as u
import numpy as np
from astropy.coordinates import Angle
from astropy.time import Time

from tellurion.astro import quantity_utils as quant, units as tunits
from tellurion.core.force import ForceEnvironment
from tellurion.core.geodetic import DEFAULT_EARTH_MODEL, earth_model_parameters

if TYPE_CHECKING:
    from tellurion.core.posvel import PositionVelocityT

# ----------------------------
# State function values
# ----------------------------


def statefnval(orbstate, quantname, sfdict, constants=None):
    """
    Compute value(s) given by function(s) of the orbital state.

    Arguments
      orbstate:   Representation of orbital state in any form
      quantname:  Name(s) of quantity; may be a list, e.g. ["sma", "ecc"]
      constants:  Quantities independent of the orbital state

    """
    if isinstance(quantname, list):
        return [statefnval(orbstate, itm, sfdict, constants) for itm in quantname]
    else:
        lookup = sfdict[quantname]
        getter = lookup["getter"]
        # Count parameters, not local variables (co_varnames has both)
        code = getattr(getter, "__code__", None)
        if code is not None and code.co_argcount > 1:
            orkval = getter(orbstate, constants)
        else:
            orkval = getter(orbstate)
        orkunit = lookup["orkunit"]
        value = u.Quantity(orkval, orkunit).to(tunits.prefunits[lookup["phystype"]])
        hyperbolic_ma = quantname == "ma" and (
            sfdict["ecc"]["getter"](orbstate) > 1
            or sfdict["sma"]["getter"](orbstate) < 0
        )
        if (
            lookup["phystype"] == "angle"
            and quantname not in _UNWRAPPED_ANGLES
            and not hyperbolic_ma
        ):
            value = _wrap_angle(value)
        return value


_UNWRAPPED_ANGLES = {"inc"}
"""Angle elements not wrapped to [0°, 360°): inclination is in [0°, 180°]."""


def _wrap_angle(angle):
    """Wrap an angle Quantity to [0°, 360°), keeping its unit."""
    return u.Quantity(Angle(angle).wrap_at(360 * u.deg))


def sfdict(sfvbl):
    """Make a state function dictionary of the state function variables."""
    keys = ["name", "description", "phystype", "orkunit", "getter"]
    return dict(
        zip(
            [ev[0] for ev in sfvbl],
            [dict(zip(keys, ev, strict=True)) for ev in sfvbl],
            strict=True,
        )
    )


# ----------------------------
#  Element sets
# ----------------------------


kepeltma_names = ["ecc", "sma", "inc", "argper", "raan", "ma"]
kepeltta_names = ["ecc", "sma", "inc", "argper", "raan", "ta"]
timeelements = ["ta", "ma"]


class ElementSetT:
    """
    An orbital element set paired with an epoch time.

    Parameters
    ----------
    elements : `~astropy.units.Quantity`
        Structured Quantity array of orbital elements (e.g. sma, ecc, inc, …).
    time : `~astropy.time.Time`
        The epoch associated with the element set.
    """

    def __init__(self, elements: u.Quantity, time: Time) -> None:
        if not isinstance(time, Time):
            raise TypeError(
                f"time must be an astropy Time, got {type(time)}; "
                "use tell.abstime('2025-01-01')"
            )
        shape = np.shape(elements)
        if time.shape != shape:
            have = "a scalar time" if time.isscalar else f"{time.size} time(s)"
            need = (
                "a single element set"
                if shape == ()
                else f"a series of {shape[0] if len(shape) == 1 else shape}"
            )
            raise ValueError(
                f"{have} for {need}: give a scalar time for a single element "
                "set, and one time per set for a series"
            )
        self.elements = elements
        self.time = time

    __hash__ = None  # mutable, so unhashable, like a list

    def __repr__(self):
        return f"ElementSetT(elements={self.elements!r}, time={self.time!r})"

    def __eq__(self, other):
        """Whether both hold the same elements and times; a single bool."""
        if not isinstance(other, ElementSetT):
            return NotImplemented
        if (
            np.shape(self.elements) != np.shape(other.elements)
            or self.time.shape != other.time.shape
        ):
            return False
        mine = getattr(self.elements, "dtype", None)
        theirs = getattr(other.elements, "dtype", None)
        names = [getattr(dtype, "names", None) or () for dtype in (mine, theirs)]
        if names[0] != names[1]:
            return False
        return bool(
            np.all(self.elements == other.elements) and np.all(self.time == other.time)
        )

    def __iter__(self):
        yield self.elements
        yield self.time

    def __getitem__(self, idx):
        return (self.elements, self.time)[idx]

    def pvt(
        self, forceenv: ForceEnvironment | Mapping[str, Any] | None = None
    ) -> PositionVelocityT:
        """
        Convert this element set to a Cartesian state.

        Parameters
        ----------
        forceenv : `~tellurion.ForceEnvironment`, optional
            Supplies the frame and gravitational parameter; default is the
            default environment (EME2000).

        Returns
        -------
        tellurion.core.posvel.PositionVelocityT
            Cartesian state at the same epoch as this element set, or a
            series for a series of element sets, tagged with the frame.

        Notes
        -----
        Unlike :class:`~tellurion.core.posvel.PositionVelocityT` conversion
        methods, this method does not accept ``mean_time_element`` because the
        element set already encodes whether it uses mean or true angular
        elements.
        This is an Orekit-backed conversion. Calling it may trigger lazy
        initialization of the JVM and Orekit data on first use.
        """
        ork_element = importlib.import_module("tellurion.ork.element")
        if forceenv is None:
            return ork_element.pvt(self)
        return ork_element.pvt(self, forceenv)


DEFAULT_EARTH_MU = 3.986004415e14 * u.m**3 / u.s**2
"""Earth's gravitational parameter, as in Orekit's EIGEN-6S gravity field."""

_keppt = {
    "inc": "angle",
    "argper": "angle",
    "raan": "angle",
    "ma": "angle",
    "ta": "angle",
    "ecc": "dimensionless",
    "sma": "length",
    "memo": "angular speed",
    "period": "time",
    "radper": "length",
    "radapo": "length",
    "altper": "length",
    "altapo": "length",
}

plane_names = ["sma", "ecc", "radper", "radapo", "altper", "altapo", "memo", "period"]
"""Element names describing an orbit's size and shape; `kepler` computes them all."""

# The fields' order in an element set, whatever order they're given in: the
# order the conversions from a state use, so that element sets for the same
# orbit compare equal and stack (#97)
_KEPLER_ORDER = ["sma", "ecc", "inc", "argper", "raan", "ma", "ta", *plane_names[2:]]
_EQUINOCTIAL_ORDER = ["sma", "ex", "ey", "hx", "hy", "ml", "tl"]
_CIRCULAR_ORDER = ["sma", "cex", "cey", "inc", "raan", "mla", "tla"]


def _in_order(values, order):
    """``values``, a dict, with its keys in ``order``."""
    return {name: values[name] for name in order if name in values}


_PLANE_SI = {
    "sma": u.m,
    "ecc": u.dimensionless_unscaled,
    "radper": u.m,
    "radapo": u.m,
    "altper": u.m,
    "altapo": u.m,
    "memo": u.rad / u.s,
    "period": u.s,
}
_PLANE_RTOL = 1e-9


def _plane_constants(forceenv):
    """Gravitational parameter and equatorial radius, in SI, for ``forceenv``."""
    if forceenv is None:
        return DEFAULT_EARTH_MU.si.value, earth_model_parameters(DEFAULT_EARTH_MODEL)[0]
    if isinstance(forceenv, ForceEnvironment):
        if forceenv.central_body != "Earth":
            raise ValueError(
                "orbit size and shape can only be computed for Earth orbits; "
                "use an Earth-centered force environment"
            )
        return DEFAULT_EARTH_MU.si.value, earth_model_parameters(forceenv.earth_model)[
            0
        ]
    if not (hasattr(forceenv, "earth_mu") and hasattr(forceenv, "earth_radius")):
        forceenv = importlib.import_module("tellurion.ork.force")._view_environment(
            forceenv
        )
    return forceenv.earth_mu.si.value, forceenv.earth_radius.si.value


def _plane(given, mu, radius):
    """Complete an orbit's size and shape from any two independent quantities.

    ``given`` maps names in `plane_names` to SI values. Returns SI values
    for all of them, after checking that every given value agrees.
    """
    a = e = rp = ra = None
    a_from = None
    for name in ("sma", "memo", "period"):
        if name in given:
            a_from = name
            break
    if "ecc" in given:
        e = given["ecc"]
    rp = given.get("radper", given["altper"] + radius if "altper" in given else None)
    ra = given.get("radapo", given["altapo"] + radius if "altapo" in given else None)
    if a_from == "sma":
        a = given["sma"]
    elif a_from == "memo":
        a = np.cbrt(mu / given["memo"] ** 2)
        if e is not None:
            a = np.where(e > 1, -a, a)
    elif a_from == "period":
        a = np.cbrt(mu * (given["period"] / (2 * np.pi)) ** 2)

    known = [
        q for q, v in (("a", a), ("e", e), ("rp", rp), ("ra", ra)) if v is not None
    ]
    if len(known) < 2:
        raise ValueError(
            "an orbit's size and shape need two independent quantities from: "
            "sma (or memo or period), ecc, radper (or altper), radapo (or altapo); "
            f"got {sorted(given) or 'none'}; for example, give sma and ecc"
        )
    if a is not None and e is not None:
        pass
    elif rp is not None and ra is not None:
        a, e = (rp + ra) / 2, (ra - rp) / (ra + rp)
    elif rp is not None and e is not None:
        a = rp / (1 - e)
    elif a is not None and rp is not None:
        e = 1 - rp / a
    elif a is not None and ra is not None:
        e = ra / a - 1
    else:
        a = ra / (1 + e)

    a, e = np.asarray(a, dtype=float), np.asarray(e, dtype=float)
    if np.any(e < 0):
        raise ValueError(
            "eccentricity is negative; use a nonnegative ecc and "
            "ensure perigee is not above apogee"
        )
    if np.any(e == 1) or not np.all(np.isfinite(a)):
        raise ValueError("parabolic orbits are not supported; use ecc below or above 1")
    hyperbolic = e > 1
    if np.any(hyperbolic) and a_from == "period":
        raise ValueError("a hyperbolic orbit has no period; give sma or memo instead")
    if np.any(hyperbolic & (a > 0)) or np.any(~hyperbolic & (a < 0)):
        raise ValueError(
            "sma must be positive for an ellipse and negative for a hyperbola; "
            "choose its sign to match ecc"
        )

    out = {"sma": a, "ecc": e, "radper": a * (1 - e)}
    out["radapo"] = np.where(hyperbolic, np.inf, a * (1 + e))
    out["altper"] = out["radper"] - radius
    out["altapo"] = out["radapo"] - radius
    out["memo"] = np.sqrt(mu / np.abs(a) ** 3)
    out["period"] = np.where(hyperbolic, np.inf, 2 * np.pi / out["memo"])

    for name, value in given.items():
        computed = out[name]
        if name in ("altper", "altapo"):
            value, computed = value + radius, computed + radius
        atol = _PLANE_RTOL if name == "ecc" else 0.0
        if not np.all(np.isclose(value, computed, rtol=_PLANE_RTOL, atol=atol)):
            unit = _PLANE_SI[name]
            shown = (value - (radius if name.startswith("alt") else 0)) * unit
            implied = (computed - (radius if name.startswith("alt") else 0)) * unit
            if unit is u.m:
                shown, implied = shown.to(u.km), implied.to(u.km)
            raise ValueError(
                f"inconsistent orbit size and shape: {name} = {shown} but "
                f"the other values given imply {implied}; remove or correct {name}"
            )
    return out


def _element_values(oes, time, phystypes, required, time_names, kind, unitlookup):
    """Check and normalize the elements given to `kepler`, `equinoctial` or
    `circular`.

    Returns a dict of Quantities broadcast to one common shape, a scalar or
    one value per time, and whether the set is a single one.
    """
    if isinstance(oes, u.Quantity) and oes.dtype.names is not None:
        oes = {name: oes[name] for name in oes.dtype.names}
    if not isinstance(oes, dict):
        raise TypeError(
            f"{kind} elements must be a dict or a structured Quantity; "
            "pass a dict of element names and values"
        )
    unknown = sorted(set(oes) - set(phystypes))
    if unknown:
        raise ValueError(
            f"unknown {kind} element(s) {unknown}; the known ones "
            f"are {sorted(phystypes)}; correct or remove the unknown names"
        )
    given_time = [name for name in time_names if name in oes]
    if len(given_time) != 1:
        raise ValueError(
            f"{kind} elements need exactly one of {' or '.join(time_names)}; "
            f"got {' and '.join(given_time) if given_time else 'neither'}; "
            f"give only one of {' or '.join(time_names)}"
        )
    missing = [name for name in required if name not in oes]
    if missing:
        raise ValueError(
            f"missing {kind} element(s) {missing}; add them to the elements dict"
        )

    values = {}
    for name, value in oes.items():
        phystype = phystypes[name]
        default = u.Unit(unitlookup[phystype])
        if isinstance(value, u.Quantity):
            value = u.Quantity(value)
            if not value.unit.is_equivalent(default):
                example = default.to_string() or "a plain number"
                raise ValueError(
                    f"{kind} element {name!r} must be of type {phystype}, "
                    f"not {value.unit}; use {example} for {name}"
                )
        else:
            value = u.Quantity(value, default)
        values[name] = value

    try:
        shape = np.broadcast_shapes(*(value.shape for value in values.values()))
    except ValueError:
        raise ValueError(
            f"{kind} element arrays have different lengths; "
            "use scalars or arrays of the same length"
        ) from None
    if len(shape) > 1:
        raise ValueError(
            f"{kind} elements must be scalars or one-dimensional arrays; "
            "pass one value per element set"
        )
    if time is not None and not time.isscalar:
        if shape not in ((), (len(time),)):
            raise ValueError(
                f"{shape[0]} {kind} element set(s) for {len(time)} times; "
                "give one time per element set"
            )
        shape = (len(time),)
    elif time is not None and shape != ():
        raise ValueError(
            f"a scalar time for {shape[0]} {kind} element sets; "
            "give one time per element set"
        )
    values = {
        name: np.broadcast_to(value, shape, subok=True).copy()
        for name, value in values.items()
    }
    if "inc" in values:
        inc = values["inc"].to_value(u.deg)
        if np.any((inc < 0) | (inc > 180)):
            raise ValueError(
                "inclination must be in [0°, 180°]; "
                "supply inc between 0 and 180 degrees"
            )
    return values, shape == ()


@overload
def kepler(
    oes: dict[str, Any] | u.Quantity,
    time: None = None,
    unitlookup: Mapping[str, Any] = tunits.prefunits,
    *,
    forceenv: ForceEnvironment | Mapping[str, Any] | None = None,
) -> u.Quantity: ...


@overload
def kepler(
    oes: dict[str, Any] | u.Quantity,
    time: Time,
    unitlookup: Mapping[str, Any] = tunits.prefunits,
    *,
    forceenv: ForceEnvironment | Mapping[str, Any] | None = None,
) -> ElementSetT: ...


@overload
def kepler(
    oes: dict[str, Any] | u.Quantity,
    time: Time | None,
    unitlookup: Mapping[str, Any] = tunits.prefunits,
    *,
    forceenv: ForceEnvironment | Mapping[str, Any] | None = None,
) -> ElementSetT | u.Quantity: ...


def kepler(
    oes: dict[str, Any] | u.Quantity,
    time: Time | None = None,
    unitlookup: Mapping[str, Any] = tunits.prefunits,
    *,
    forceenv: ForceEnvironment | Mapping[str, Any] | None = None,
) -> ElementSetT | u.Quantity:
    """Make a Keplerian element set.

    Give the elements as a dictionary. The result has the six elements, and the
    perigee and apogee, mean motion and period that follow from them.

    Parameters
    ----------
    oes : dict or structured Quantity
        The elements by name. ``inc``, ``raan`` and ``argper`` (inclination,
        right ascension of the ascending node and argument of perigee) are
        required, and exactly one of ``ma`` and ``ta`` (mean and true
        anomaly). So are two independent quantities for the orbit's size and
        shape, from:

        * ``sma``, or ``memo`` or ``period``: semimajor axis, mean motion or
          period;
        * ``ecc``: eccentricity;
        * ``radper`` or ``altper``: perigee radius or altitude;
        * ``radapo`` or ``altapo``: apogee radius or altitude.

        More may be given, such as a complete set from another element set, if
        they agree to a relative tolerance of 1e-9. Values may be scalars or
        one-dimensional arrays, broadcast together, with one value per time
        when ``time`` is a series.
    time : `~astropy.time.Time`, optional
        Epoch or epochs, for example from `abstime`. Without it, the result has
        no epoch, and can't be propagated.
    unitlookup : dict, optional
        Units for plain numbers and for the computed values. The default is km,
        degrees, seconds and rad/s.
    forceenv : `~tellurion.ForceEnvironment`, optional
        Supplies the Earth's gravitational parameter, for mean motion and
        period, and its equatorial radius, for altitudes. The defaults are
        `DEFAULT_EARTH_MU` and the IERS 2010 ellipsoid.

    Returns
    -------
    `~tellurion.ElementSetT` or structured `~astropy.units.Quantity`
        An element set if ``time`` is given, and otherwise only the elements.
        ``raan``, ``argper``, ``ta`` and elliptical ``ma`` are in [0°, 360°);
        ``inc`` and hyperbolic ``ma`` are not wrapped. Hyperbolic mean anomaly
        is negative before perigee. A hyperbolic orbit has a negative ``sma``
        and infinite ``radapo``, ``altapo`` and ``period``.

    Raises
    ------
    ValueError
        If an element is missing or unknown, has the wrong kind of unit, such
        as an inclination in meters, or conflicts with the others.

    See Also
    --------
    equinoctial, circular : Element sets for near-circular orbits.
    pvtcart : A state from its position and velocity.
    sample_orbit : Ready-made element sets.

    Notes
    -----
    The elements are osculating: they describe the orbit at the epoch. Those of
    a TLE are SGP4 mean elements, and give a different orbit here; propagate
    them with SGP4 instead (see `spacetrack_latest`).

    Examples
    --------
    >>> import astropy.units as u
    >>> import tellurion as tell
    >>> orbit = tell.kepler(
    ...     {
    ...         "altper": 410 * u.km,
    ...         "altapo": 420 * u.km,
    ...         "inc": 51.6 * u.deg,
    ...         "raan": 0 * u.deg,
    ...         "argper": 0 * u.deg,
    ...         "ma": 0 * u.deg,
    ...     },
    ...     tell.abstime("2027-01-01T00:00:00"),
    ... )
    >>> print(f"{orbit.elements['sma']:.1f}")
    6793.1 km
    >>> print(f"{orbit.elements['period'].to(u.min):.2f}")
    92.87 min
    """
    oes, isscalar = _element_values(
        oes,
        time,
        _keppt,
        ["inc", "raan", "argper"],
        timeelements,
        "Keplerian",
        unitlookup,
    )
    kepsq = quant.make_quantity(
        oes, {name: _keppt[name] for name in oes}, isscalar, unitlookup
    )
    names = kepsq.dtype.names
    given = {
        name: kepsq[name].to_value(
            _PLANE_SI[name], equivalencies=u.dimensionless_angles()
        )
        for name in plane_names
        if name in names
    }
    mu, radius = _plane_constants(forceenv)
    plane = _plane(given, mu, radius)
    values = {
        name: kepsq[name]
        if name in given
        else (plane[name] * _PLANE_SI[name]).to(
            unitlookup[_keppt[name]], equivalencies=u.dimensionless_angles()
        )
        for name in ("sma", "ecc")
    }
    values |= {name: kepsq[name] for name in names if name not in plane_names}
    values |= {
        name: kepsq[name]
        if name in given
        else (plane[name] * _PLANE_SI[name]).to(
            unitlookup[_keppt[name]], equivalencies=u.dimensionless_angles()
        )
        for name in plane_names[2:]
    }
    values = _in_order(values, _KEPLER_ORDER)
    kepsq = quant.make_quantity(
        values, {name: _keppt[name] for name in values}, isscalar, unitlookup
    )
    kepsqn = tunits.normalizeangle(
        kepsq, 360 * u.deg, sorted(_UNWRAPPED_ANGLES | {"ma"})
    )
    if "ma" in names:
        hyperbolic = (kepsq["ecc"] > 1) | (kepsq["sma"] < 0 * u.km)
        kepsqn["ma"] = np.where(hyperbolic, kepsq["ma"], _wrap_angle(kepsq["ma"]))
    if time is None:
        return kepsqn
    else:
        return ElementSetT(elements=kepsqn, time=time)


def iskepels(obj, est=True):
    if type(obj) is ElementSetT and est:
        return iskepels(obj.elements, False) and type(obj.time) is Time
    else:
        return (
            type(obj) is u.Quantity
            and obj.dtype.names is not None
            and (
                not (set(kepeltma_names) - set(obj.dtype.names))
                or not (set(kepeltta_names) - set(obj.dtype.names))
            )
        )


# --- Equinoctial elements ---
# a, ex=e·cos(ω+Ω), ey=e·sin(ω+Ω), hx=tan(i/2)·cos(Ω), hy=tan(i/2)·sin(Ω), λ
equeltma_names = ["sma", "ex", "ey", "hx", "hy", "ml"]  # mean longitude
equeltta_names = ["sma", "ex", "ey", "hx", "hy", "tl"]  # true longitude
equtimeelements = ["ml", "tl"]

# --- Circular elements ---
# a, ex=e·cos(αω), ey=e·sin(αω), i, Ω, u (latitude argument)
circeltma_names = ["sma", "cex", "cey", "inc", "raan", "mla"]  # mean latitude arg
circeltta_names = ["sma", "cex", "cey", "inc", "raan", "tla"]  # true latitude arg
circtimeelements = ["mla", "tla"]

_equpt = {
    "sma": "length",
    "ex": "dimensionless",
    "ey": "dimensionless",
    "hx": "dimensionless",
    "hy": "dimensionless",
    "ml": "angle",
    "tl": "angle",
}

_circpt = {
    "sma": "length",
    "cex": "dimensionless",
    "cey": "dimensionless",
    "inc": "angle",
    "raan": "angle",
    "mla": "angle",
    "tla": "angle",
}


@overload
def equinoctial(
    oes: dict[str, Any] | u.Quantity,
    time: None = None,
    unitlookup: Mapping[str, Any] = tunits.prefunits,
) -> u.Quantity: ...


@overload
def equinoctial(
    oes: dict[str, Any] | u.Quantity,
    time: Time,
    unitlookup: Mapping[str, Any] = tunits.prefunits,
) -> ElementSetT: ...


@overload
def equinoctial(
    oes: dict[str, Any] | u.Quantity,
    time: Time | None,
    unitlookup: Mapping[str, Any] = tunits.prefunits,
) -> ElementSetT | u.Quantity: ...


def equinoctial(
    oes: dict[str, Any] | u.Quantity,
    time: Time | None = None,
    unitlookup: Mapping[str, Any] = tunits.prefunits,
) -> ElementSetT | u.Quantity:
    """Make an equinoctial element set, for near-circular or equatorial orbits.

    Parameters
    ----------
    oes : dict or structured Quantity
        The elements by name, all required, with e, i, ω and Ω the
        eccentricity, inclination, argument of perigee and right ascension of
        the ascending node:

        * ``sma``: semimajor axis;
        * ``ex``, ``ey``: e cos(ω + Ω) and e sin(ω + Ω);
        * ``hx``, ``hy``: tan(i/2) cos Ω and tan(i/2) sin Ω;
        * ``ml`` or ``tl``, exactly one: mean or true longitude, the mean or
          true anomaly plus ω + Ω.

        Values may be scalars or one-dimensional arrays, as for `kepler`.
    time : `~astropy.time.Time`, optional
        Epoch or epochs. Without it, the result has no epoch.
    unitlookup : dict, optional
        Units for plain numbers. The default is km and degrees.

    Returns
    -------
    `~tellurion.ElementSetT` or structured `~astropy.units.Quantity`
        An element set if ``time`` is given, and otherwise only the elements.
        The longitude is in [0°, 360°).

    Raises
    ------
    ValueError
        If an element is missing or unknown, or has the wrong kind of unit.

    See Also
    --------
    kepler : Keplerian elements.
    circular : Elements that keep the inclination and node.

    Examples
    --------
    >>> import astropy.units as u
    >>> import tellurion as tell
    >>> orbit = tell.equinoctial(
    ...     {
    ...         "sma": 42164 * u.km,
    ...         "ex": 0.001,
    ...         "ey": 0.0,
    ...         "hx": 0.0,
    ...         "hy": 0.0,
    ...         "ml": 75 * u.deg,
    ...     },
    ...     tell.abstime("2027-01-01T00:00:00"),
    ... )
    >>> print(f"{orbit.pvt().kepler().elements['ecc']:.4f}")
    0.0010
    """
    oes, isscalar = _element_values(
        oes,
        time,
        _equpt,
        ["sma", "ex", "ey", "hx", "hy"],
        equtimeelements,
        "equinoctial",
        unitlookup,
    )
    oes = _in_order(oes, _EQUINOCTIAL_ORDER)
    eqsq = quant.make_quantity(
        oes, {name: _equpt[name] for name in oes}, isscalar, unitlookup
    )
    eqsqn = tunits.normalizeangle(eqsq, 360 * u.deg)
    return ElementSetT(elements=eqsqn, time=time) if time is not None else eqsqn


def isequels(obj, est=True):
    if type(obj) is ElementSetT and est:
        return isequels(obj.elements, False) and type(obj.time) is Time
    return (
        type(obj) is u.Quantity
        and obj.dtype.names is not None
        and (
            not set(equeltma_names) - set(obj.dtype.names)
            or not set(equeltta_names) - set(obj.dtype.names)
        )
    )


@overload
def circular(
    oes: dict[str, Any] | u.Quantity,
    time: None = None,
    unitlookup: Mapping[str, Any] = tunits.prefunits,
) -> u.Quantity: ...


@overload
def circular(
    oes: dict[str, Any] | u.Quantity,
    time: Time,
    unitlookup: Mapping[str, Any] = tunits.prefunits,
) -> ElementSetT: ...


@overload
def circular(
    oes: dict[str, Any] | u.Quantity,
    time: Time | None,
    unitlookup: Mapping[str, Any] = tunits.prefunits,
) -> ElementSetT | u.Quantity: ...


def circular(
    oes: dict[str, Any] | u.Quantity,
    time: Time | None = None,
    unitlookup: Mapping[str, Any] = tunits.prefunits,
) -> ElementSetT | u.Quantity:
    """Make a circular element set, for near-circular orbits.

    Unlike `equinoctial` elements, these keep the inclination and node, so they
    don't suit equatorial orbits.

    Parameters
    ----------
    oes : dict or structured Quantity
        The elements by name, all required, with e and ω the eccentricity and
        argument of perigee:

        * ``sma``: semimajor axis;
        * ``cex``, ``cey``: e cos ω and e sin ω;
        * ``inc``: inclination;
        * ``raan``: right ascension of the ascending node;
        * ``mla`` or ``tla``, exactly one: mean or true argument of latitude,
          the mean or true anomaly plus ω.

        Values may be scalars or one-dimensional arrays, as for `kepler`.
    time : `~astropy.time.Time`, optional
        Epoch or epochs. Without it, the result has no epoch.
    unitlookup : dict, optional
        Units for plain numbers. The default is km and degrees.

    Returns
    -------
    `~tellurion.ElementSetT` or structured `~astropy.units.Quantity`
        An element set if ``time`` is given, and otherwise only the elements.
        ``raan`` and the argument of latitude are in [0°, 360°); ``inc`` is
        not wrapped.

    Raises
    ------
    ValueError
        If an element is missing or unknown, or has the wrong kind of unit.

    See Also
    --------
    kepler : Keplerian elements.
    equinoctial : Elements that also suit equatorial orbits.

    Examples
    --------
    >>> import astropy.units as u
    >>> import tellurion as tell
    >>> orbit = tell.circular(
    ...     {
    ...         "sma": 7000 * u.km,
    ...         "cex": 0.0,
    ...         "cey": 0.001,
    ...         "inc": 98 * u.deg,
    ...         "raan": 30 * u.deg,
    ...         "mla": 0 * u.deg,
    ...     },
    ...     tell.abstime("2027-01-01T00:00:00"),
    ... )
    >>> print(f"{orbit.pvt().kepler().elements['argper']:.1f}")
    90.0 deg
    """
    oes, isscalar = _element_values(
        oes,
        time,
        _circpt,
        ["sma", "cex", "cey", "inc", "raan"],
        circtimeelements,
        "circular",
        unitlookup,
    )
    oes = _in_order(oes, _CIRCULAR_ORDER)
    csq = quant.make_quantity(
        oes, {name: _circpt[name] for name in oes}, isscalar, unitlookup
    )
    csqn = tunits.normalizeangle(csq, 360 * u.deg, sorted(_UNWRAPPED_ANGLES))
    return ElementSetT(elements=csqn, time=time) if time is not None else csqn


def iscircels(obj, est=True):
    if type(obj) is ElementSetT and est:
        return iscircels(obj.elements, False) and type(obj.time) is Time
    return (
        type(obj) is u.Quantity
        and obj.dtype.names is not None
        and (
            not set(circeltma_names) - set(obj.dtype.names)
            or not set(circeltta_names) - set(obj.dtype.names)
        )
    )


# -----------------------------------------
#     Element set types
# -----------------------------------------


def element_type(x):
    """The type of an orbital element set.

    Parameters
    ----------
    x : object
        Usually an `~tellurion.ElementSetT`, or its elements alone, a
        structured `~astropy.units.Quantity`. Single sets and series are
        both recognized.

    Returns
    -------
    str or None
        ``"keplerian"``, ``"equinoctial"`` or ``"circular"``, or None if
        ``x`` is not an element set.

    Examples
    --------
    >>> import tellurion as tell
    >>> orbit = tell.sample_orbit("leo2")
    >>> tell.element_type(orbit)
    'keplerian'
    >>> tell.element_type(orbit) == "circular"
    False
    """
    if iskepels(x):
        return "keplerian"
    if isequels(x):
        return "equinoctial"
    if iscircels(x):
        return "circular"
    return None
