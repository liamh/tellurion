"""What a fit can estimate besides the orbit: drag, biases and station locations.

A bias is a constant error of one station's measurements of one quantity:
measured minus true, as in Orekit. ``"clock"`` is the error of a station's
clock: the time it shows minus the true time.
"""

import dataclasses
from collections.abc import Mapping

import astropy.coordinates as coord
import astropy.units as u
import numpy as np

from tellurion.core.fit import _AXES, _BIAS_UNITS, _si
from tellurion.core.force import ForceEnvironment
from tellurion.core.measurements import (
    _DIRECTIONS,
    _QUANTITIES,
    _fields,
    _mask,
)
from tellurion.core.space_observer import SpaceObserver
from tellurion.ork import ensure_orekit_initialized, geog

ensure_orekit_initialized()

from org.hipparchus.geometry.euclidean.threed import Vector3D
from org.orekit.estimation.measurements.modifiers import Bias
from org.orekit.time import AbsoluteDate

# The fit adjusts biases in steps of this size, in SI units, and has converged when
# none changes by more than a thousandth of it
_SCALES = {"angle": 1e-6, "length": 1.0, "speed": 1e-3, "time": 1e-9, "frequency": 0.1}


def _measured(measurements):
    """The quantities that each station measures, by its name."""
    result = {name: set() for name in measurements.stations}
    for quantity, column in _fields(measurements.obs).items():
        for name in np.unique(measurements.station[~_mask(column)]):
            if name:
                result[str(name)].add(quantity)
    return result


def _has_clock(station, quantities):
    """Whether the error of its clock matters, and Orekit can allow for it."""
    return not isinstance(station, SpaceObserver) and "fourway_range" not in quantities


def _check_bias(bias, stations, measured):
    """The biases by station and quantity, in SI units.

    ``stations`` is a dictionary of them, and ``measured`` has the quantities that
    each one measures.
    """
    if bias is None:
        return {}
    example = '{"range": 20*u.m} or {"Maui": {"range": 20*u.m}}'
    if not isinstance(bias, Mapping):
        raise TypeError(f"bias must be a dictionary, such as {example}")
    each = [isinstance(value, Mapping) for value in bias.values()]
    if any(each) and not all(each):
        raise ValueError(
            "bias must be by quantity, for every station, or by station, such as "
            + example
        )
    result = {}
    if any(each):
        for name, values in bias.items():
            if name not in stations:
                raise ValueError(
                    f"bias is given for {name!r}, which isn't a station here; use one "
                    "of " + ", ".join(repr(known) for known in stations)
                )
            result[name] = {
                quantity: _bias_value(quantity, value)
                for quantity, value in values.items()
            }
            for quantity in values:
                if not _applies(quantity, stations[name], measured[name]):
                    raise ValueError(_not_measured(quantity, name, stations[name]))
        return {name: values for name, values in result.items() if values}
    for quantity, value in bias.items():
        value = _bias_value(quantity, value)
        chosen = [
            name
            for name in stations
            if _applies(quantity, stations[name], measured[name])
        ]
        if not chosen:
            raise ValueError(_not_measured(quantity))
        for name in chosen:
            result.setdefault(name, {})[quantity] = value
    return result


def _still_measured(bias, stations, measured):
    """Those of the biases that matter for other measurements."""
    return {
        name: {
            quantity: value
            for quantity, value in values.items()
            if _applies(quantity, stations[name], measured[name])
        }
        for name, values in bias.items()
        if name in stations
    }


def _applies(quantity, station, quantities):
    if quantity == "clock":
        return bool(quantities) and _has_clock(station, quantities)
    return quantity in quantities


def _not_measured(quantity, name=None, station=None):
    if quantity == "clock":
        return (
            "a clock bias is for a station on the ground that measures something "
            "other than fourway_range"
        )
    return f"{'no station' if name is None else repr(name)} " + (
        f"measures {quantity}, so it can't have a bias"
        if name is None
        else f"doesn't measure {quantity}, so it can't have a bias"
    )


def _bias_value(quantity, value):
    if quantity not in _BIAS_UNITS:
        raise ValueError(
            f"{quantity!r} can't have a bias; use "
            + ", ".join(repr(name) for name in _BIAS_UNITS)
        )
    unit = _BIAS_UNITS[quantity]
    try:
        number = u.Quantity(value).to_value(_si(unit))
    except (TypeError, u.UnitConversionError) as exc:
        raise ValueError(
            f"the bias of {quantity} must be a value with units, such as 1*u.{unit}"
        ) from exc
    if np.ndim(number) or not np.isfinite(number):
        raise ValueError(f"the bias of {quantity} must be one finite value")
    return float(number)


def _bias_quantities(bias):
    """The biases by station and quantity, with units."""
    return {
        name: {
            quantity: (value * _si(_BIAS_UNITS[quantity])).to(_BIAS_UNITS[quantity])
            for quantity, value in values.items()
        }
        for name, values in bias.items()
    }


def _check_estimate(estimate, forceenv, measurements):
    """What to estimate besides the orbit.

    Returns the parameter of the forces, ``"dragcoef"``, ``"bstar"`` or None, and the
    station and name of each of the others: a quantity or ``"clock"`` for its bias,
    or one of `_AXES`.
    """
    if estimate is None:
        return None, ()
    if isinstance(estimate, str):
        estimate = {estimate: None}
    elif not isinstance(estimate, Mapping):
        estimate = dict.fromkeys(estimate)
    stations, measured = measurements.stations, _measured(measurements)
    parameter, chosen = None, []
    for what, names in estimate.items():
        if what in ("dragcoef", "bstar"):
            if parameter:
                raise ValueError("'dragcoef' and 'bstar' are for different propagators")
            if what == "dragcoef":
                _check_drag(forceenv)
            parameter = what
            continue
        quantities = _ESTIMABLE.get(what)
        if quantities is None:
            raise ValueError(
                f"{what!r} can't be estimated; use 'dragcoef', 'bstar', "
                + ", ".join(repr(name) for name in _ESTIMABLE)
            )
        every = names is None
        names = [names] if isinstance(names, str) else names
        for name in stations if every else names:
            if name not in stations:
                raise ValueError(
                    f"to estimate {what!r}, give the name of a station in the "
                    f"measurements, not {name!r}"
                )
            if what == "location":
                applies = _has_clock(stations[name], measured[name])
            else:
                applies = _applies(quantities[0], stations[name], measured[name])
            if applies:
                chosen += [(name, quantity) for quantity in quantities]
            elif not every:
                raise ValueError(
                    f"{what!r} can't be estimated for {name!r}, from what it measures"
                )
        if every and not any(quantities[0] == quantity for _, quantity in chosen):
            raise ValueError(f"no station has measurements to estimate {what!r} from")
    # In the order of the stations
    chosen.sort(key=lambda pair: list(stations).index(pair[0]))
    _check_known(chosen, measurements)
    return parameter, tuple(chosen)


_ESTIMABLE = {
    f"{name}_bias": (name,)
    for name in _BIAS_UNITS
    if name not in ("azim", "elev", "rtasc", "decl")
}
_ESTIMABLE |= {f"{name}_bias": pair for name, pair in _DIRECTIONS.items()}
_ESTIMABLE["location"] = _AXES


def _check_known(chosen, measurements):
    """Check that something says how the orbit is turned around the Earth's axis.

    The orbit and all of the stations could be turned together, and an error of
    every clock does much the same.
    """
    names = {*measurements.station.tolist(), *measurements.second_station.tolist()}
    names.discard("")
    if {"rtasc", "position"} & set(_fields(measurements.obs)):
        return
    if {name for name, quantity in chosen if quantity == "east"} >= names:
        raise ValueError(
            "if no station's location is known, the orbit and all of them could be "
            "turned together around the Earth's axis without changing what is "
            "measured; leave out a station whose location is known, such as "
            'estimate={"location": "Maui"}'
        )
    # A clock's error adds to a one-way range too
    ranged = {
        name
        for name, quantities in _measured(measurements).items()
        if "range" in quantities and (name, "range") not in chosen
    }
    clocks = {name for name, quantity in chosen if quantity == "clock"}
    if clocks >= names and not ranged:
        raise ValueError(
            "if no station's clock is known, the orbit could be turned around the "
            "Earth's axis to make up for it; leave out a station whose clock is "
            'known, such as estimate={"clock_bias": "Maui"}'
        )


def _check_drag(forceenv):
    """Check that there is drag, to estimate its coefficient."""
    if not isinstance(forceenv, ForceEnvironment) or forceenv.drag is None:
        raise ValueError(
            "to estimate the drag coefficient, give a forceenv with drag, such as "
            "tell.dragforce(tell.setgravity(8, 8), dragcoef=2.2)"
        )
    if forceenv.drag.area == 0:
        raise ValueError("the drag coefficient has no effect with a drag area of 0")


def _name(station, quantity):
    """The name of a parameter in a covariance, such as ``"Maui range_bias"``."""
    return f"{station} {quantity}" + ("" if quantity in _AXES else "_bias")


def _station_drivers(ground):
    """A station's Orekit parameters, by the name of each here."""
    return {
        "clock": ground.getClockOffsetDriver(),
        "east": ground.getEastOffsetDriver(),
        "north": ground.getNorthOffsetDriver(),
        "up": ground.getZenithOffsetDriver(),
    }


def _bias_modifiers(station, values, estimated):
    """Orekit's biases of one station, by kind of measurement."""
    result = {}
    kinds = [*_DIRECTIONS.values()]
    kinds += [(name,) for name in _BIAS_UNITS if not any(name in k for k in kinds)]
    for kind in kinds:
        chosen = [name in estimated for name in kind]
        if kind == ("clock",) or not (any(chosen) or any(k in values for k in kind)):
            continue
        scales = [_SCALES[_QUANTITIES[name]] for name in kind]
        modifier = Bias(
            [_name(station, name) for name in kind],
            [values.get(name, 0.0) for name in kind],
            scales,
            [-np.inf] * len(kind),
            [np.inf] * len(kind),
        )
        for driver, select in zip(modifier.getParametersDrivers(), chosen, strict=True):
            driver.setSelected(select)
        result[kind] = modifier
    return result


def _moved(station, offset, forceenv):
    """The station, moved by meters to the east, north and up."""
    frame = geog._topoframe(station, forceenv)
    earth = forceenv.earth
    body, date = earth.getBodyFrame(), AbsoluteDate.ARBITRARY_EPOCH
    place = frame.getStaticTransformTo(body, date).transformPosition(
        Vector3D(*(float(value) for value in offset))
    )
    if isinstance(station.location, coord.EarthLocation):
        location = coord.EarthLocation.from_geocentric(*list(place.toArray()), unit=u.m)
        return dataclasses.replace(station, location=location)
    point = earth.transform(place, body, date)
    location = station.location.copy()
    location["latitude"] = float(point.getLatitude()) * u.rad
    location["longitude"] = float(point.getLongitude()) * u.rad
    if station.height == "orthometric":
        model = geog._earth_model_of(earth)
        geoid = geog.geoid_height(location, earth_model=model).to_value(u.m)
    else:
        geoid = 0.0
    location["altitude"] = (float(point.getAltitude()) - float(geoid)) * u.m
    return dataclasses.replace(station, location=location)
