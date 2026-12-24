"""
Orbital elements in Orekit
"""

import astropy.units as u
import numpy as np
from astropy.timeseries import TimeSeries

from tellurion.ork import ensure_orekit_initialized

ensure_orekit_initialized()

from org.orekit.orbits import (
    CartesianOrbit,
    CircularOrbit,
    EquinoctialOrbit,
    KeplerianOrbit,
    OrbitType,
    PositionAngleType,
)

from tellurion.astro import units
from tellurion.core import element, posvel
from tellurion.ork import convert, force
from tellurion.ork.frame import (
    _same_origin,
    _validate_pvt_frame,
    describe_orekit_frame,
    resolve_orekit_frame,
    transform_state,
)

###########################################
#### Element values from orbital state ####
###########################################

_eldict = element.sfdict(
    [
        ["sma", "semimajor axis", "length", u.meter, KeplerianOrbit.getA],
        [
            "ecc",
            "eccentricity",
            "dimensionless",
            u.dimensionless_unscaled,
            KeplerianOrbit.getE,
        ],
        ["inc", "inclination", "angle", u.radian, KeplerianOrbit.getI],
        [
            "argper",
            "argument of perigee",
            "angle",
            u.radian,
            KeplerianOrbit.getPerigeeArgument,
        ],
        [
            "radper",
            "radius of perigee",
            "length",
            u.meter,
            lambda kep: kep.getA() * (1.0 - kep.getE()),
        ],
        [
            "radapo",
            "radius of apogee",
            "length",
            u.meter,
            lambda kep: kep.getA() * (1.0 + kep.getE()),
        ],
        [
            "altper",
            "altitude of perigee",
            "length",
            u.meter,
            lambda kep, earthrad: kep.getA() * (1.0 - kep.getE()) - earthrad,
        ],
        [
            "altapo",
            "altitude of apogee",
            "length",
            u.meter,
            lambda kep, earthrad: kep.getA() * (1.0 + kep.getE()) - earthrad,
        ],
        [
            "raan",
            "right ascension of the ascending node",
            "angle",
            u.radian,
            KeplerianOrbit.getRightAscensionOfAscendingNode,
        ],
        ["ta", "true anomaly", "angle", u.radian, KeplerianOrbit.getTrueAnomaly],
        ["ma", "mean anomaly", "angle", u.radian, KeplerianOrbit.getMeanAnomaly],
        [
            "memo",
            "mean motion",
            "angular speed",
            u.radian / u.second,
            KeplerianOrbit.getKeplerianMeanMotion,
        ],
        [
            "period",
            "orbital period",
            "time",
            u.second,
            KeplerianOrbit.getKeplerianPeriod,
        ],
    ]
)

_elphystype = {key: value["phystype"] for key, value in _eldict.items()}


def elementval(
    orbstate, elt,
    earthrad=None,
    forceenv=force.deffe,
):
    """Compute orbital element(s) from any orbital state representation."""
    if earthrad is None:
        earthrad = force._view_environment(forceenv).earth_radius.si.value
    if element.iskepels(orbstate) or type(orbstate) is KeplerianOrbit:
        ko = _keplerianorbit(orbstate, forceenv=forceenv)
        return element.statefnval(ko, elt, _eldict, earthrad)
    elif element.isequels(orbstate) or type(orbstate) is EquinoctialOrbit:
        eo = _equinoctialorbit(orbstate, forceenv=forceenv)
        return element.statefnval(eo, elt, _eqdict)
    elif element.iscircels(orbstate) or type(orbstate) is CircularOrbit:
        co = _circularorbit(orbstate, forceenv=forceenv)
        return element.statefnval(co, elt, _circdict)
    else:
        # PVT or other Cartesian input: convert to Keplerian
        ko = _keplerianorbit(orbstate, forceenv=forceenv).withCachedPositionAngleType(
            PositionAngleType.MEAN
        )
        return element.statefnval(ko, elt, _eldict, earthrad)


# def elementval(orbstate, elt, earthrad=force.deffe["earthrad"].si.value):
#     """Compute orbital element(s) from any orbital state representation."""
#     if element.iskepels(orbstate) or type(orbstate) is KeplerianOrbit:
#         return element.statefnval(_keplerianorbit(orbstate), elt, _eldict, earthrad)
#     elif element.isequels(orbstate) or type(orbstate) is EquinoctialOrbit:
#         return element.statefnval(_equinoctialorbit(orbstate), elt, _eqdict)
#     elif element.iscircels(orbstate) or type(orbstate) is CircularOrbit:
#         return element.statefnval(_circularorbit(orbstate), elt, _circdict)
#     else:
#         # Fall back to Keplerian conversion (works from PVT etc.)
#         return element.statefnval(_keplerianorbit(orbstate), elt, _eldict, earthrad)


def tselements(ephem, elements, forceenv=force.deffe):
    """Make a time series of selected orbital elements."""
    return TimeSeries(
        time=ephem.time,
        data=[
            dict(zip(elements, elementval(ephrow, elements, forceenv=forceenv)))
            for ephrow in ephem.pvt()
        ],
    )


# def tselements(ephem, elements, forceenv=force.deffe):
#     """Make a time series of selected orbital elements, with angle-type
#     caching for equinoctial orbits to avoid redundant conversions."""

#     # Determine the best angle type to cache based on what's being requested
#     _mean_els = {'ml', 'ma', 'mla'}
#     _true_els = {'tl', 'ta', 'tla'}
#     elset = set(elements)
#     if elset & _mean_els:
#         pat = PositionAngleType.MEAN
#     elif elset & _true_els:
#         pat = PositionAngleType.TRUE
#     else:
#         pat = PositionAngleType.MEAN   # default

#     def _row_elementval(ephrow):
#         orb = _equinoctialorbit(ephrow, forceenv).withCachedPositionAngleType(pat)
#         return element.statefnval(orb, elements, _eqdict)

#     return TimeSeries(time=ephem.time,
#                       data=[dict(zip(elements, _row_elementval(ephrow)))
#                             for ephrow in ephem.pvt()])

# -----------------------------------------
#     Kepler element set
# -----------------------------------------


def _keplerianorbit(
    oes,
    units=(units.prefunits["length"], units.prefunits["angle"]),
    forceenv=force.deffe,
):
    """Make a org.orekit.orbits.KeplerianOrbit from anything"""
    forceenv = force._view_environment(forceenv)
    if element.iskepels(oes):
        return _keporb_from_components(oes.elements, oes.time, units, forceenv)
    elif type(oes) is KeplerianOrbit:
        return oes
    elif type(oes) is posvel.PositionVelocityT:
        _validate_pvt_frame(oes, forceenv.celestial_frame)
        co = CartesianOrbit(
            convert._tspvc(oes),
            forceenv.celestial_frame,
            forceenv.earth_mu.si.value,
        )
        return OrbitType.KEPLERIAN.convertType(co)
    else:
        raise ValueError("Cannot transform to Keplerian elements")


def _keporb_from_components(
    oes,
    epoch,
    units=(units.prefunits["length"], units.prefunits["angle"]),
    fe=force.deffe,
):
    """Make a org.orekit.orbits.KeplerianOrbit from orbital elements
    as a u.Quantity or Dict"""
    fe = force._view_environment(fe)
    oessi = oes.si.value
    if "ma" in oessi.dtype.names:
        pat = PositionAngleType.MEAN
        anom = float(oessi["ma"])
    elif "ta" in oessi.dtype.names:
        pat = PositionAngleType.TRUE
        anom = float(oessi["ta"])
    else:
        raise ValueError("Time element (ma or ta) required in element set")
    orb = KeplerianOrbit(
        float(oessi["sma"]),
        float(oessi["ecc"]),
        float(oessi["inc"]),
        float(oessi["argper"]),
        float(oessi["raan"]),
        anom,
        pat,
        fe.celestial_frame,
        convert._abstime_to_okad(epoch),
        fe.earth_mu.si.value,
    )
    return orb.withCachedPositionAngleType(pat)


# -----------------------------------------
# Non-Kepler elsets and converters
# -----------------------------------------

# ── Equinoctial element dict ───────────────────────────────────────────────
_eqdict = element.sfdict(
    [
        ["sma", "semimajor axis", "length", u.meter, EquinoctialOrbit.getA],
        [
            "ex",
            "equinoctial ex",
            "dimensionless",
            u.dimensionless_unscaled,
            EquinoctialOrbit.getEquinoctialEx,
        ],
        [
            "ey",
            "equinoctial ey",
            "dimensionless",
            u.dimensionless_unscaled,
            EquinoctialOrbit.getEquinoctialEy,
        ],
        [
            "hx",
            "equinoctial hx",
            "dimensionless",
            u.dimensionless_unscaled,
            EquinoctialOrbit.getHx,
        ],
        [
            "hy",
            "equinoctial hy",
            "dimensionless",
            u.dimensionless_unscaled,
            EquinoctialOrbit.getHy,
        ],
        ["ml", "mean longitude", "angle", u.radian, EquinoctialOrbit.getLM],
        ["tl", "true longitude", "angle", u.radian, EquinoctialOrbit.getLv],
        ["el", "eccentric longitude", "angle", u.radian, EquinoctialOrbit.getLE],
    ]
)

# ── Circular element dict ──────────────────────────────────────────────────
_circdict = element.sfdict(
    [
        ["sma", "semimajor axis", "length", u.meter, CircularOrbit.getA],
        [
            "cex",
            "circular ex",
            "dimensionless",
            u.dimensionless_unscaled,
            CircularOrbit.getCircularEx,
        ],
        [
            "cey",
            "circular ey",
            "dimensionless",
            u.dimensionless_unscaled,
            CircularOrbit.getCircularEy,
        ],
        ["inc", "inclination", "angle", u.radian, CircularOrbit.getI],
        [
            "raan",
            "right ascension of AN",
            "angle",
            u.radian,
            CircularOrbit.getRightAscensionOfAscendingNode,
        ],
        ["mla", "mean latitude argument", "angle", u.radian, CircularOrbit.getAlphaM],
        ["tla", "true latitude argument", "angle", u.radian, CircularOrbit.getAlphaV],
        ["ela", "eccentric lat argument", "angle", u.radian, CircularOrbit.getAlphaE],
    ]
)


def _equinoctialorbit(oes, forceenv=force.deffe):
    """Make an org.orekit.orbits.EquinoctialOrbit from anything."""
    forceenv = force._view_environment(forceenv)
    if element.isequels(oes):
        return _eqorb_from_components(oes.elements, oes.time, forceenv)
    elif type(oes) is EquinoctialOrbit:
        return oes
    elif type(oes) is posvel.PositionVelocityT:
        _validate_pvt_frame(oes, forceenv.celestial_frame)
        co = CartesianOrbit(
            convert._tspvc(oes),
            forceenv.celestial_frame,
            forceenv.earth_mu.si.value,
        )
        eo = OrbitType.EQUINOCTIAL.convertType(co)
        # Keep co alive to prevent GC while eo is being used
        eo._cartesian_orbit = co
        return eo
    else:
        # Try converting via Keplerian as intermediate
        ko = _keplerianorbit(oes, forceenv=forceenv)
        eo = OrbitType.EQUINOCTIAL.convertType(ko)
        # Keep ko alive
        eo._keplerian_orbit = ko
        return eo


def _eqorb_from_components(oes, epoch, fe=force.deffe):
    """Make an EquinoctialOrbit from a structured element Quantity."""
    fe = force._view_environment(fe)
    oessi = oes.si.value
    if "ml" in oessi.dtype.names:
        pat = PositionAngleType.MEAN
        lon = float(oessi["ml"])
    elif "tl" in oessi.dtype.names:
        pat = PositionAngleType.TRUE
        lon = float(oessi["tl"])
    else:
        raise ValueError("Time element (ml or tl) required in equinoctial set")

    orb = EquinoctialOrbit(
        float(oessi["sma"]),
        float(oessi["ex"]),
        float(oessi["ey"]),
        float(oessi["hx"]),
        float(oessi["hy"]),
        lon,
        pat,
        fe.celestial_frame,
        convert._abstime_to_okad(epoch),
        fe.earth_mu.si.value,
    )

    # Cache the construction angle type so reads of the same type are free
    orb = orb.withCachedPositionAngleType(pat)

    # Defensive check — getCachedPositionAngleType lets us verify this
    if orb.getCachedPositionAngleType() != pat:
        raise RuntimeError(
            f"Orekit cached {orb.getCachedPositionAngleType()} "
            f"but expected {pat}; check Orekit version compatibility"
        )

    return orb


def _circularorbit(oes, forceenv=force.deffe):
    """Make an org.orekit.orbits.CircularOrbit from anything."""
    forceenv = force._view_environment(forceenv)
    if element.iscircels(oes):
        return _circorb_from_components(oes.elements, oes.time, forceenv)
    elif type(oes) is CircularOrbit:
        return oes
    elif type(oes) is posvel.PositionVelocityT:
        _validate_pvt_frame(oes, forceenv.celestial_frame)
        co = CartesianOrbit(
            convert._tspvc(oes),
            forceenv.celestial_frame,
            forceenv.earth_mu.si.value,
        )
        circ = OrbitType.CIRCULAR.convertType(co)
        circ._cartesian_orbit = co
        return circ
    else:
        ko = _keplerianorbit(oes, forceenv=forceenv)
        circ = OrbitType.CIRCULAR.convertType(ko)
        circ._keplerian_orbit = ko
        return circ


def _circorb_from_components(oes, epoch, fe=force.deffe):
    """Make a CircularOrbit from a structured element Quantity."""
    fe = force._view_environment(fe)
    oessi = oes.si.value
    if "mla" in oessi.dtype.names:
        pat = PositionAngleType.MEAN
        lat = float(oessi["mla"])
    elif "tla" in oessi.dtype.names:
        pat = PositionAngleType.TRUE
        lat = float(oessi["tla"])
    else:
        raise ValueError("Time element (mla or tla) required in circular set")
    orb = CircularOrbit(
        float(oessi["sma"]),
        float(oessi["cex"]),
        float(oessi["cey"]),
        float(oessi["inc"]),
        float(oessi["raan"]),
        lat,
        pat,
        fe.celestial_frame,
        convert._abstime_to_okad(epoch),
        fe.earth_mu.si.value,
    )
    return orb.withCachedPositionAngleType(pat)


###############################
####  Transformations      ####
###############################

# Transformations between Cartesian state vector and Kepler elements


def _cartesian_orbits(state, forceenv):
    """Orekit Cartesian orbits of a state or series, in the environment's
    frame, and their times.

    A state tagged with another supported Earth-centered frame, such as
    GCRF or ITRF, is transformed to the environment's celestial frame at its
    own epochs, as `earth_fixed_to_geodetic` does. A state centered
    elsewhere, such as the Moon, is rejected: its elements about the Earth
    would be misleading.
    """
    if not isinstance(state, posvel.PositionVelocityT):
        raise TypeError("orbital elements need a PositionVelocityT state")
    if state.time is None:
        raise ValueError("converting a state to orbital elements needs its epoch")
    target = describe_orekit_frame(forceenv.celestial_frame)
    if state.frame is not None and target is not None and state.frame != target:
        source = resolve_orekit_frame(state.frame)
        if not _same_origin(source, forceenv.celestial_frame):
            raise ValueError(
                f"state frame does not match the orbit frame: {state.frame.origin} "
                f"{state.frame.axes} is not centered on the Earth, so it has no "
                "Earth orbital elements")
        state = transform_state(state, target)
    _validate_pvt_frame(state, forceenv.celestial_frame)
    rows = [state] if state.isscalar else [state[i] for i in range(len(state))]
    mu = forceenv.earth_mu.si.value
    orbits = [CartesianOrbit(convert._tspvc(row), forceenv.celestial_frame, mu)
              for row in rows]
    return orbits, state.time


def _elements_from_state(state, forceenv, orbit_type, names):
    """Element values from a state or series, as a dict of Quantities (one
    array per element for a series), and the times."""
    orbits, time = _cartesian_orbits(state, forceenv)
    values = [elementval(orbit_type.convertType(orbit), names, forceenv=forceenv)
              for orbit in orbits]
    if time.isscalar:
        return dict(zip(names, values[0])), time
    return {name: u.Quantity([row[index] for row in values])
            for index, name in enumerate(names)}, time


def _kepler(object, forceenv=force.deffe, mean_time_element=True):
    """The Kepler element set from the Cartesian PVT state or series"""
    forceenv = force._view_environment(forceenv)
    names = element.kepeltma_names if mean_time_element else element.kepeltta_names
    kepels, time = _elements_from_state(object, forceenv, OrbitType.KEPLERIAN, names)
    return element.kepler(kepels, time, forceenv=forceenv)


def _equinoctial(object, forceenv=force.deffe, mean_time_element=True):
    """The equinoctial element set from the Cartesian PVT state or series."""
    forceenv = force._view_environment(forceenv)
    names = element.equeltma_names if mean_time_element else element.equeltta_names
    equels, time = _elements_from_state(object, forceenv, OrbitType.EQUINOCTIAL, names)
    return element.equinoctial(equels, time)


def _circular(object, forceenv=force.deffe, mean_time_element=True):
    """The circular element set from the Cartesian PVT state or series."""
    forceenv = force._view_environment(forceenv)
    names = element.circeltma_names if mean_time_element else element.circeltta_names
    circs, time = _elements_from_state(object, forceenv, OrbitType.CIRCULAR, names)
    return element.circular(circs, time)


def pvt(object, forceenv=force.deffe):
    """The Cartesian state of an element set with an epoch.

    A series of element sets gives a state series. The state is in the
    force environment's celestial frame (EME2000 by default), which supplies
    the gravitational parameter, and is tagged with that frame.
    """
    forceenv = force._view_environment(forceenv)
    if element.iskepels(object, True):
        build = _keporb_from_components
    elif element.isequels(object, True):
        build = _eqorb_from_components
    elif element.iscircels(object, True):
        build = _circorb_from_components
    else:
        raise ValueError("Can only transform element sets with an epoch")
    if object.time.isscalar:
        return convert._pvt(build(object.elements, object.time, fe=forceenv))
    return convert._pvt([build(object.elements[index], object.time[index], fe=forceenv)
                         for index in range(len(object.time))])


def sma(input, altitude=False, forceenv=force.deffe, unitlookup=units.prefunits):
    """Find the semimajor axis from the mean motion, orbital period,
    altitude, or specific energy; if ``input`` is a number, it is
    assumed to be a mean motion in revolutions/sidereal day.

    Example of geosynchronous satellite semimajor axis::

        tell.sma(1.0)
        # -> <Quantity 42164.1696233 km>

    Example of orbital period::

        import astropy.units as u
        tell.sma(10000 * u.s)
        # -> <Quantity 10032.11910363 km>

    Example of specific energy::

        tell.sma(-20 * (u.km / u.s) ** 2)
    """
    forceenv = force._view_environment(forceenv)
    mu = forceenv.earth_mu
    if isinstance(input, u.Quantity):
        quant = u.Quantity(input)
    else:
        quant = input * 1.0 * u.rev / u.sday
    pdim = u.get_physical_type(quant)
    if pdim == "angular speed":
        s1 = np.cbrt(mu / quant**2)
        s = s1.to(unitlookup["length"], equivalencies=u.dimensionless_angles())
        if altitude:
            return s - forceenv.earth_radius
        else:
            return s
    elif pdim == "time":
        return sma(u.rev / quant, altitude, forceenv, unitlookup)
    elif pdim == "specific energy":
        return (-mu / (2 * quant)).to(unitlookup["length"])
    elif pdim == "length":
        return quant + forceenv.earth_radius
    else:
        raise ValueError("Cannot convert quantity to semimajor axis")
