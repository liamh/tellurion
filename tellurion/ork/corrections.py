"""Effects on measurements between the satellite and the station's instruments.

Each is an optional correction of `tellurion.od.simulate` and
`tellurion.od.fit`, by name.
"""

from collections.abc import Mapping
from functools import cache

import astropy.units as u
import numpy as np
from astropy import constants
from astropy.coordinates import get_body_barycentric_posvel
from jpype import JImplements, JOverride

from tellurion.ork import ensure_orekit_initialized, force

ensure_orekit_initialized()

from java.util import Collections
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
from org.orekit.models.earth.ionosphere.nequick import NeQuickItu
from org.orekit.models.earth.troposphere import ModifiedSaastamoinenModel
from org.orekit.time import TimeScalesFactory

_LIGHT = constants.c.to_value(u.m / u.s)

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
    "ionosphere": (
        "range",
        "rangerate",
        "twoway_range",
        "twoway_rangerate",
        "turnaround_range",
        "fourway_range",
        "bistatic_range",
        "bistatic_rangerate",
        "tdoa",
        "fdoa",
    ),
    "refraction": ("elev",),
    "aberration": ("rtasc",),
}


def _check_corrections(corrections, quantities):
    """The corrections by name, each of use to one of the quantities.

    That of the ionosphere has the signal's frequency in Hz, and the others True.
    """
    if corrections is None:
        return {}
    if isinstance(corrections, str):
        corrections = [corrections]
    if not isinstance(corrections, Mapping):
        corrections = dict.fromkeys(corrections, True)
    result = {}
    for name, value in corrections.items():
        if name not in _APPLIES_TO:
            raise ValueError(
                f"{name!r} is not a correction; use any of "
                + ", ".join(repr(known) for known in _APPLIES_TO)
            )
        if not any(quantity in quantities for quantity in _APPLIES_TO[name]):
            what = {
                "troposphere": "range, range rate and time difference of arrival",
                "ionosphere": "range, range rate and differences of arrival",
                "refraction": "azimuth and elevation",
                "aberration": "right ascension and declination",
            }[name]
            raise ValueError(
                f"the {name!r} correction is for {what}, which the stations don't "
                "measure"
            )
        if name == "ionosphere":
            result[name] = _signal_frequency(value)
        elif value is True:
            result[name] = True
        elif value is not False:
            raise ValueError(f"the {name!r} correction is True or False, not {value!r}")
    return result


def _signal_frequency(value):
    """The frequency in Hz of the signal that the ionosphere delays."""
    try:
        hertz = float(u.Quantity(value).to_value(u.Hz))
    except (TypeError, ValueError, u.UnitConversionError):
        hertz = np.nan
    if not 0 < hertz < np.inf:
        raise ValueError(
            "the ionosphere's effect depends on the signal's frequency, so give it, as "
            'in corrections={"ionosphere": 2.2*u.GHz}'
        )
    return hertz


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


# The delay in meters is this, times the electrons in a column of 1 m² from the
# station to the satellite, divided by the square of the frequency in Hz
_PER_ELECTRON = 40.3
_TEC_UNIT = 1e16
# The delay's rate is its change in this many seconds. The model integrates to about
# 1e-3, which makes the change in a shorter time uncertain
_RATE_STEP = 10.0


def _ionosphere_delay(ground, place, axes, date, hertz):
    """The delay in meters from a station to a place, by the ionosphere."""
    topocentric = ground.getBaseFrame()
    earth = topocentric.getParentShape()
    electrons = _nequick(round(float(force._swdata.getAverageFlux(date)))).stec(
        date, topocentric.getPoint(), earth.transform(place, axes, date)
    )
    return _PER_ELECTRON * _TEC_UNIT * float(electrons) / hertz**2


@cache
def _nequick(flux):
    """The model of the ionosphere for this radio flux from the Sun."""
    return NeQuickItu(float(flux), TimeScalesFactory.getUTC())


@JImplements("org.orekit.estimation.measurements.EstimationModifier")
class _Ionosphere:
    """An Orekit modifier that adds the ionosphere's effect to one measurement.

    Orekit's own also compute how the delay changes with the orbit, which takes ten
    times as long, and doesn't matter: a kilometer changes it by about a
    thousandth. Theirs also make the range rate larger when the delay grows. That
    is so for the rate of a range, which a signal's modulation measures. A Doppler
    shift is of the carrier, which the ionosphere advances by as much as it delays
    the modulation, so its sign is the opposite.

    ``quantity`` is what is measured, and ``grounds`` has its one or two stations.
    """

    def __init__(self, quantity, grounds, hertz, transmitted=None):
        self._grounds = grounds
        self._hertz = hertz
        self._rate = quantity.endswith("rate") or quantity == "fdoa"
        self._signs = (1, -1) if quantity in ("tdoa", "fdoa") else (1, 1)
        self._factor = {"tdoa": 1 / _LIGHT, "fdoa": (transmitted or 0) / _LIGHT}.get(
            quantity, -1 if self._rate else 1
        )

    def _effect(self, state):
        total = 0.0
        for ground, sign in zip(self._grounds, self._signs, strict=False):
            if self._rate:
                before, after = (
                    self._delay(ground, state.shiftedBy(seconds))
                    for seconds in (-_RATE_STEP / 2, _RATE_STEP / 2)
                )
                total += sign * (after - before) / _RATE_STEP
            else:
                total += sign * self._delay(ground, state)
        return self._factor * total

    def _delay(self, ground, state):
        return _ionosphere_delay(
            ground, state.getPosition(), state.getFrame(), state.getDate(), self._hertz
        )

    @JOverride
    def getEffectName(self):
        return "ionosphere"

    @JOverride
    def getParametersDrivers(self):
        return Collections.emptyList()

    @JOverride
    def modifyWithoutDerivatives(self, estimated):
        value = float(estimated.getEstimatedValue()[0])
        effect = self._effect(estimated.getStates()[0])
        estimated.modifyEstimatedValue(self, [value + effect])

    @JOverride
    def modify(self, estimated):
        self.modifyWithoutDerivatives(estimated)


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
