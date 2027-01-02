"""Observers and relays in space, for Orekit's measurements.

Orekit's measurements are by ground stations, except for the range between two
satellites. Here an observer in space is a ground station too, on a body of its own:
a sphere of 1 m, which moves with the satellite and doesn't turn. Then every
measurement of a station can be made from space.
"""

from functools import cache

import astropy.units as u
import numpy as np
from astropy import constants
from jpype import JImplements, JOverride

from tellurion.ork import ensure_orekit_initialized, force, prop

ensure_orekit_initialized()

from org.hipparchus.geometry.euclidean.threed import Vector3D
from org.orekit.bodies import GeodeticPoint, OneAxisEllipsoid
from org.orekit.estimation.measurements import GroundStation
from org.orekit.frames import (
    FieldTransform,
    Frame,
    FramesFactory,
    TopocentricFrame,
    Transform,
)
from org.orekit.time import AbsoluteDate
from org.orekit.utils import IERSConventions, PVCoordinates

_LIGHT = constants.c.value
# The observer's orbit is computed for this much longer than the measurements, as
# signals left earlier than they arrived
_MARGIN = 1 * u.min
_RADIUS = 1.0
# The observer is at this point of its body
_SURFACE = (0.0, 0.0, 0.0)
_TO_SURFACE = Vector3D(_RADIUS, 0.0, 0.0)


@cache
def _earth_orientation():
    """What a ground station needs, which one in space doesn't use. It is slow."""
    return FramesFactory.getEOPHistory(IERSConventions.IERS_2010, True)


class _Trajectory:
    """The known orbit of an observer, over the times of the measurements."""

    def __init__(self, observer, times):
        forceenv = force.deffe if observer.forceenv is None else observer.forceenv
        options = {
            "forceenv": force._selecting(forceenv, False),
            "events": {"altitude": None},
            "include_init": False,
            "output": "pvt",
        }
        first, last = times.min() - _MARGIN, times.max() + _MARGIN
        start = prop.propagate(observer.state, first, **options).pvt()
        run = prop.propagate(start, last, mode="ephemeris", **options)
        self.name = observer.name
        self.provider = run.trajectory._provider
        inertial = self.provider.getFrame()
        self.body = OneAxisEllipsoid(
            _RADIUS,
            0.0,
            Frame(inertial, _Moving(self.provider, inertial), observer.name, False),
        )

    def positions(self, dates, frame):
        """The observer's positions in meters, in an Orekit frame."""
        return np.array(
            [list(self.provider.getPosition(date, frame).toArray()) for date in dates],
            dtype=float,
        ).reshape(-1, 3)

    def station(self, date, label="", received=0.0):
        """Orekit's estimation station at the observer.

        Measurements by it are of signals that arrive ``received`` seconds before
        their date. A station with its own value of that needs its own ``label``,
        because Orekit knows a station's parameters by their names.
        """
        ground = GroundStation(
            TopocentricFrame(
                self.body, GeodeticPoint(*_SURFACE), f"{self.name}{label}"
            ),
            _earth_orientation(),
        )
        ground.getClockOffsetDriver().setValue(received)
        return _with_reference_date(ground, date)


@JImplements("org.orekit.frames.TransformProvider")
class _Moving:
    """To the frame of an observer's body, which has the inertial axes."""

    def __init__(self, provider, inertial):
        self.provider = provider
        self.inertial = inertial

    def _at(self, date):
        observer = self.provider.getPVCoordinates(date, self.inertial)
        # An Orekit translation is that of the coordinates, not of the origin
        return Transform(
            date,
            PVCoordinates(
                observer.getPosition().subtract(_TO_SURFACE),
                observer.getVelocity(),
                observer.getAcceleration(),
            ).negate(),
        )

    @JOverride
    def getTransform(self, date):
        if isinstance(date, AbsoluteDate):
            return self._at(date)
        # A date with derivatives
        plain = date.toAbsoluteDate()
        return FieldTransform(date.getField(), self._at(plain)).shiftedBy(
            date.durationFrom(plain)
        )


def _with_reference_date(ground, date):
    """The station, whose Earth-orientation parameters are zero corrections.

    Orekit needs a reference date for them to compute any measurement.
    """
    for driver in (
        ground.getPrimeMeridianOffsetDriver(),
        ground.getPrimeMeridianDriftDriver(),
        ground.getPolarOffsetXDriver(),
        ground.getPolarDriftXDriver(),
        ground.getPolarOffsetYDriver(),
        ground.getPolarDriftYDriver(),
    ):
        driver.setReferenceDate(date)
    return ground


def _clear_of_earth(one, other, radius):
    """Whether the Earth isn't between two positions, for each row."""
    along = other - one
    squared = np.sum(along**2, axis=1)
    # The fraction of the way at which the line is closest to the Earth's center
    nearest = np.clip(-np.sum(one * along, axis=1) / np.maximum(squared, 1e-9), 0, 1)
    closest = one + nearest[:, np.newaxis] * along
    return np.linalg.norm(closest, axis=1) > radius


class _Relay:
    """What the legs between a station and a relay add to a range from the relay.

    A four-way signal goes from the station to the relay, the satellite, the relay
    and the station. So its range, half of that, is the relay's two-way range to
    the satellite, and half of the two legs between the station and the relay.
    Distances are in meters, and ``delay`` gives that of the atmosphere, or is None.
    """

    def __init__(self, ground, relay, date, inertial, delay):
        self._ground, self._date, self._inertial = ground, date, inertial
        self._delay = delay
        self._motion = {each: _motion(each, date, inertial) for each in (ground, relay)}
        self._relay = relay
        # From the relay, backward from its arrival at the station
        here = self._place(ground, 0.0)
        distance = 0.0
        for _ in range(4):
            there = self._place(relay, -distance / _LIGHT)
            distance = np.linalg.norm(here - there)
        self.received = float(distance / _LIGHT)
        self._down = distance + self._atmosphere(there, -self.received)

    def _place(self, station, seconds):
        # Over the signal's half second, the next term is less than 1 mm
        position, velocity, acceleration = self._motion[station]
        return position + seconds * (velocity + seconds / 2 * acceleration)

    def _atmosphere(self, relay, seconds):
        if self._delay is None:
            return 0.0
        return self._delay(
            self._ground,
            Vector3D(*relay.tolist()),
            self._inertial,
            self._date.shiftedBy(float(seconds)),
        )

    def legs(self, twoway):
        """Half of the legs, for this two-way range from the relay."""
        sent = -self.received - 2 * twoway / _LIGHT
        there = self._place(self._relay, sent)
        distance = 0.0
        for _ in range(4):
            here = self._place(self._ground, sent - distance / _LIGHT)
            distance = np.linalg.norm(here - there)
        return float(self._down + distance + self._atmosphere(there, sent)) / 2

    def twoway(self, fourway):
        """The two-way range from the relay that gives a four-way one."""
        result = fourway - float(self._down)
        for _ in range(3):
            result = fourway - self.legs(result)
        return result


def _motion(station, date, inertial):
    """A station's position, velocity and acceleration, in an inertial frame."""
    still = PVCoordinates(Vector3D.ZERO, Vector3D.ZERO, Vector3D.ZERO)
    moving = station.getOffsetToInertial(inertial, date, True).transformPVCoordinates(
        still
    )
    return [
        np.array(list(vector.toArray()), dtype=float)
        for vector in (
            moving.getPosition(),
            moving.getVelocity(),
            moving.getAcceleration(),
        )
    ]
