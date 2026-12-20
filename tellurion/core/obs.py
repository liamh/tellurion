"""Observations from a fixed location on earth"""

import collections

from tellurion.astro import quantity_utils as quant, units

obsdict1 = {"azim": "angle", "elev": "angle", "range": "length", "rangerate": "speed", "rtasc": "angle", "decl": "angle"}

EarthObservationT = collections.namedtuple("EarthObservationT", "loc obs time")

def azelrange(azim, elev, rnge, obsloc, obstime, unitlookup=units.prefunits, convunits=units.prefunits):
    """Create an Earth observation from angular quantities and optional range.

    ``obsloc`` is an Earth location and ``obstime`` an Astropy Time. The
    result's ``loc``, ``obs`` and ``time`` fields hold the location,
    structured quantity, and epoch(s). Range may be ``None``, but is
    required for conversion to a position.
    """
    if rnge is None:
        sq = quant.make_quantity({"azim" : azim, "elev" : elev}, obsdict1, True, unitlookup)
    else:
        sq = quant.make_quantity({"azim" : azim, "elev" : elev, "range" : rnge}, obsdict1, True, unitlookup)
    sqc = quant.change_units(sq, convunits)
    return EarthObservationT(obsloc, sqc, obstime)
