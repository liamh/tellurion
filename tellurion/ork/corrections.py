"""Effects on measurements between the satellite and the station's instruments.

Each is an optional correction of `tellurion.od.simulate` and
`tellurion.od.fit`, by name.
"""

import astropy.units as u
import numpy as np
from astropy import constants
from astropy.coordinates import get_body_barycentric_posvel

from tellurion.ork import ensure_orekit_initialized

ensure_orekit_initialized()

from org.hipparchus.geometry.euclidean.threed import Vector3D
from org.orekit.estimation.measurements.modifiers import (
    AngularRadioRefractionModifier,
    BistaticRangeRateTroposphericDelayModifier,
    BistaticRangeTroposphericDelayModifier,
    RangeRateTroposphericDelayModifier,
    RangeTroposphericDelayModifier,
    TDOATroposphericDelayModifier,
    TurnAroundRangeTroposphericDelayModifier,
)
from org.orekit.frames import FramesFactory
from org.orekit.models.earth import EarthStandardAtmosphereRefraction
from org.orekit.models.earth.troposphere import ModifiedSaastamoinenModel

# What each correction applies to
_APPLIES_TO = {
    "troposphere": (
        "range",
        "rangerate",
        "twoway_range",
        "twoway_rangerate",
        "turnaround_range",
        "fourway_range",
        "bistatic_range",
        "bistatic_rangerate",
        "tdoa",
    ),
    "refraction": ("elev",),
    "aberration": ("rtasc",),
}


def _check_corrections(corrections, quantities):
    """The corrections as a set, each of use to one of the quantities."""
    if corrections is None:
        return frozenset()
    names = [corrections] if isinstance(corrections, str) else list(corrections)
    for name in names:
        if name not in _APPLIES_TO:
            raise ValueError(
                f"{name!r} is not a correction; use any of "
                + ", ".join(repr(known) for known in _APPLIES_TO)
            )
        if not any(quantity in quantities for quantity in _APPLIES_TO[name]):
            what = {
                "troposphere": "range, range rate and time difference of arrival",
                "refraction": "azimuth and elevation",
                "aberration": "right ascension and declination",
            }[name]
            raise ValueError(
                f"the {name!r} correction is for {what}, which the stations don't "
                "measure"
            )
    return frozenset(names)


def _delay_toward(ground, place, axes, date):
    """The delay in meters from a station to a place, by the lower atmosphere."""
    model = ModifiedSaastamoinenModel.getStandardModel()
    topocentric = ground.getBaseFrame()
    return float(
        model.pathDelay(
            topocentric.getTrackingCoordinates(place, axes, date),
            topocentric.getPoint(),
            model.getParameters(date),
            date,
        ).getDelay()
    )


def _modifiers(corrections, altitude):
    """Orekit's modifiers for a station at this altitude in meters, by kind."""
    result = {}
    if "troposphere" in corrections:
        # It adjusts a standard atmosphere at sea level to the station's height
        model = ModifiedSaastamoinenModel.getStandardModel()
        delay = RangeTroposphericDelayModifier(model)
        # Orekit doubles it for two ways, though its range rate is for one way, as
        # its range is
        rate = RangeRateTroposphericDelayModifier(model, False)
        result |= {("range",): delay, ("twoway_range",): delay}
        result |= {("rangerate",): rate, ("twoway_rangerate",): rate}
        # These add the delay at each station. Orekit has none for FDOA
        result |= {
            ("turnaround_range",): TurnAroundRangeTroposphericDelayModifier(model),
            ("bistatic_range",): BistaticRangeTroposphericDelayModifier(model),
            ("bistatic_rangerate",): BistaticRangeRateTroposphericDelayModifier(model),
            ("tdoa",): TDOATroposphericDelayModifier(model),
        }
    if "refraction" in corrections:
        # Named for radio, but the model decides, and this one is for light.
        # Orekit's radio model (ITU-R P.834) is for low elevations: at 45
        # degrees it gives about half of the true refraction
        result["azim", "elev"] = AngularRadioRefractionModifier(
            EarthStandardAtmosphereRefraction(*_standard_atmosphere(altitude))
        )
    return result


def _standard_atmosphere(altitude):
    """Pressure (Pa) and temperature (K) of the ISA troposphere."""
    temperature = 288.15 - 0.0065 * altitude
    return 101325.0 * (temperature / 288.15) ** 5.25588, temperature


def _earth_velocity(times, dates, axes):
    """The Earth's velocity around the solar system's barycenter.

    It is a fraction of the speed of light, in the axes of an Orekit frame,
    with a row for each time.
    """
    _, velocity = get_body_barycentric_posvel("earth", times, ephemeris="builtin")
    fractions = (velocity.xyz.T / constants.c).to_value(u.one)
    gcrf = FramesFactory.getGCRF()
    return np.array(
        [
            list(
                gcrf.getStaticTransformTo(axes, date)
                .transformVector(Vector3D(*row))
                .toArray()
            )
            for row, date in zip(fractions.tolist(), dates, strict=True)
        ]
    ).reshape(-1, 3)


def _remove_aberration(rtasc, decl, earth):
    """The real directions of a satellite that was measured against the stars.

    The Earth's motion moves the stars in the sky, but not a satellite, which
    shares it. So a position among the catalog's stars is off the other way.
    """
    seen = _unit_vectors(rtasc, decl)
    # The real direction is a unit vector along k*seen + earth
    along = np.sum(seen * earth, axis=-1)
    k = -along + np.sqrt(along**2 + 1 - np.sum(earth**2, axis=-1))
    return _angles(k[:, np.newaxis] * seen + earth)


def _add_aberration(rtasc, decl, earth):
    """The opposite of `_remove_aberration`."""
    return _angles(_unit_vectors(rtasc, decl) - earth)


def _unit_vectors(rtasc, decl):
    return np.stack(
        [np.cos(decl) * np.cos(rtasc), np.cos(decl) * np.sin(rtasc), np.sin(decl)],
        axis=-1,
    )


def _angles(vectors):
    x, y, z = vectors.T
    return np.arctan2(y, x), np.arctan2(z, np.hypot(x, y))
