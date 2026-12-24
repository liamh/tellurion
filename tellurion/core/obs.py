"""Observations from a ground station on Earth."""

from typing import NamedTuple

import astropy.units as u
from astropy.time import Time

from tellurion.astro import quantity_utils as quant, units
from tellurion.core.geog import Station, _require_station

obsdict1 = {
    "azim": "angle",
    "elev": "angle",
    "range": "length",
    "rangerate": "speed",
    "rtasc": "angle",
    "decl": "angle",
}


class EarthObservationT(NamedTuple):
    """Measurements made from a `~tellurion.Station` at an epoch or epochs."""

    station: Station
    obs: u.Quantity
    time: Time


def azelrange(
    azim,
    elev,
    rnge,
    station,
    obstime,
    unitlookup=units.prefunits,
    convunits=units.prefunits,
    *,
    rangerate=None,
):
    """Create an Earth observation from angular quantities and optional range.

    ``station`` is a `~tellurion.Station` and ``obstime`` an Astropy Time.
    The result's ``station``, ``obs`` and ``time`` fields hold the station,
    structured quantity, and epoch(s). Any observable may be ``None``, but
    at least one must be supplied. Azimuth, elevation and range are required
    for conversion to a position. ``rangerate`` is an optional line-of-sight
    speed, positive when range increases; it is not a full velocity vector.
    """
    _require_station(station)
    values = {
        key: value
        for key, value in (
            ("azim", azim),
            ("elev", elev),
            ("range", rnge),
            ("rangerate", rangerate),
        )
        if value is not None
    }
    if not values:
        raise ValueError("at least one observation value is required")
    if isinstance(rangerate, u.Quantity):
        rangerate.to(u.m / u.s)
    sq = quant.make_quantity(values, obsdict1, True, unitlookup)
    sqc = quant.change_units(sq, convunits)
    return EarthObservationT(station, sqc, obstime)
