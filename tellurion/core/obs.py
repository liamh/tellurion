"""Observations from a fixed location on earth"""

import collections

import astropy.units as u

from tellurion.astro import quantity_utils as quant, units

obsdict1 = {"azim": "angle", "elev": "angle", "range": "length", "rangerate": "speed", "rtasc": "angle", "decl": "angle"}

EarthObservationT = collections.namedtuple("EarthObservationT", "loc obs time")

def azelrange(azim, elev, rnge, obsloc, obstime, unitlookup=units.prefunits,
              convunits=units.prefunits, *, rangerate=None):
    """Create an Earth observation from angular quantities and optional range.

    ``obsloc`` is an Earth location and ``obstime`` an Astropy Time. The
    result's ``loc``, ``obs`` and ``time`` fields hold the location,
    structured quantity, and epoch(s). Any observable may be ``None``, but
    at least one must be supplied. Azimuth, elevation and range are required
    for conversion to a position. ``rangerate`` is an optional line-of-sight
    speed, positive when range increases; it is not a full velocity vector.
    """
    values = {key: value for key, value in
              (("azim", azim), ("elev", elev), ("range", rnge),
               ("rangerate", rangerate)) if value is not None}
    if not values:
        raise ValueError("at least one observation value is required")
    if isinstance(rangerate, u.Quantity):
        rangerate.to(u.m / u.s)
    sq = quant.make_quantity(values, obsdict1, True, unitlookup)
    sqc = quant.change_units(sq, convunits)
    return EarthObservationT(obsloc, sqc, obstime)
