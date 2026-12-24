"""Convert Cartesian state vectors to and from Orekit objects

All functions accept or return Orekit objects are for internal use
and thus begins with `_`.

"""

import collections.abc
import datetime

import astropy.time
import astropy.units as u
import erfa
import numpy as np

import tellurion.astro.time as atime
from tellurion.astro import quantity_utils as quant, units as tunits
from tellurion.core import posvel
from tellurion.core.frame import FrameDescriptor
from tellurion.ork import ensure_orekit_initialized

ensure_orekit_initialized()

from org.hipparchus.geometry.euclidean.threed import Vector3D
from org.orekit.time import (
    AbsoluteDate,
    DateComponents,
    TimeComponents,
    TimeScalesFactory,
)
from org.orekit.utils import TimeStampedPVCoordinates

posvelsiu = u.StructuredUnit((u.meter, u.meter / u.second))

# ------------------------------
#    Cartesian posvel
# ------------------------------

# Convert to and from Orekit representations of position and velocity,
# or position, velocity and time.
# _pvt(): Convert from orekit objects to PV or PVT
# _tspvc(): Convert from PV/PVT to org.orekit.utils.PVCoordinates or
# TimeStampedPVCoordinates


def _pvt(object, additional=None, frame=None):
    """Make the postion, velocity (), and time tuple
    (astropy.time.Time) or position and velocity from the Orekit
    object or iterable of Orekit objects that has them defined; there
    is no transformation (e.g., from Kepler elements).

    The result is tagged with ``frame``: a `~tellurion.FrameDescriptor`,
    or an Orekit ``Frame``, which is described with
    `tellurion.ork.frame.describe_orekit_frame`. Without ``frame``, objects
    that carry their own frame (orbits, spacecraft states, absolute PV
    coordinates) are tagged with it. Objects without one, such as
    ``TimeStampedPVCoordinates``, are left untagged.
    """
    result = _pvt_untagged(object, additional)
    result.frame = _frame_descriptor(object, frame)
    return result


def _frame_descriptor(object, frame):
    """The descriptor for ``frame``, or for the Orekit objects' own frame."""
    # Imported here: ork.frame imports convert
    from tellurion.ork.frame import describe_orekit_frame  # noqa: PLC0415

    if isinstance(frame, FrameDescriptor):
        return frame
    if frame is not None:
        return describe_orekit_frame(frame)
    objects = list(object) if isinstance(object, collections.abc.Iterable) else [object]
    frames = [obj.getFrame() for obj in objects if hasattr(obj, "getFrame")]
    if not frames or len(frames) != len(objects):
        return None
    if any(not other.equals(frames[0]) for other in frames[1:]):
        return None
    return describe_orekit_frame(frames[0])


def _pvt_untagged(object, additional=None):

    def orkpv(obj):
        """Extract the position and velocity from the Orekit object
        and return a tuple of them.
        """

        def _quant_from_v3d(arg, unit):
            return quant.make_quantity(
                np.array([arg.getX(), arg.getY(), arg.getZ()]), unit
            )

        if hasattr(obj, "getPosition") and hasattr(obj, "getVelocity"):
            pos = _quant_from_v3d(obj.getPosition(), tunits.orkunits["length"])
            vel = _quant_from_v3d(obj.getVelocity(), tunits.orkunits["speed"])
            return (pos, vel)
        elif hasattr(obj, "getPVCoordinates"):
            return orkpv(obj.getPVCoordinates())
        elif hasattr(obj, "initialState"):
            return orkpv(obj.initialState)
        else:
            raise ValueError("Cannot find position and velocity in Orekit object")

    def orktime(obj):
        if hasattr(obj, "getDate"):
            tm = _abstime_from_okad(obj.getDate())
        elif type(additional) is astropy.time.Time:
            tm = additional
        else:
            raise ValueError(
                "Cannot find time in Orekit object nor interpret `additional` as a time"
            )
        return tm

    if isinstance(object, collections.abc.Iterable):
        objects = list(object)
        pvlist = [orkpv(obj) for obj in objects]
        if all(hasattr(obj, "getDate") for obj in objects):
            times = _abstime_from_okad([obj.getDate() for obj in objects])
        elif isinstance(additional, astropy.time.Time):
            times = additional
        else:
            raise ValueError(
                "Cannot find time in Orekit object nor interpret `additional` as a time"
            )
        return posvel.pvtcart(pvlist, times)
    else:
        return posvel.pvtcart(orkpv(object), orktime(object))


def _pvt_from_coordinates(obj, time, frame):
    """Get PVT by calling getPVCoordinates with time and frame.

    Parameters
    ----------
    obj : Orekit object
        Object that has a getPVCoordinates method
    time : AbsoluteDate or iterable of AbsoluteDate
        Single time or sequence of times
    frame : Frame
        Reference frame for the coordinates

    Returns
    -------
    PositionVelocityT
        Position, velocity, and time data
    """
    if isinstance(time, collections.abc.Iterable) and not (
        isinstance(time, astropy.time.Time) and time.isscalar
    ):
        pv_list = [obj.getPVCoordinates(_abstime_to_okad(tm), frame) for tm in time]
        return _pvt(pv_list, additional=time, frame=frame)
    else:
        return _pvt(
            obj.getPVCoordinates(_abstime_to_okad(time), frame),
            additional=time,
            frame=frame,
        )


def _tspvc(pvt):
    """Convert tuple (posvel.pv(), astropy.time.Time) or ephemeris row
    to Orekit TimeStampedPVCoordinates or posvel.pv() to
    PVCoordinates
    """
    vecp = Vector3D(pvt.position_vector.si.value.tolist())
    if pvt.has_velocity:
        vecv = Vector3D(pvt.velocity_vector.si.value.tolist())
        return TimeStampedPVCoordinates(_abstime_to_okad(pvt.time), vecp, vecv)
    else:
        return TimeStampedPVCoordinates(_abstime_to_okad(pvt.time), vecp, Vector3D.ZERO)


# Dates cross between Astropy and Orekit as UTC calendar fields, with the
# seconds to the nanosecond. Each library converts UTC to and from its other
# scales itself, so an instant arrives at the same moment whatever scale it
# is in; Python datetime is not used, since it carries no scale (a TT time
# was read as UTC, 69.184 s off), can't represent a leap second, and stops
# at microseconds. Whole and decimal seconds come out exactly as written, so
# a time read back from Orekit equals the Time parsed from the same string.
_NS_DIGITS = 9


def _abstime_from_okad(dates):
    """Convert an Orekit AbsoluteDate, or a sequence of them, to an Astropy
    Time in UTC (an array for a sequence).
    """
    scalar = not isinstance(dates, (list, tuple))
    utc = TimeScalesFactory.getUTC()
    fields = {key: [] for key in ("year", "month", "day", "hour", "minute", "second")}
    for date in [dates] if scalar else dates:
        components = date.getComponents(utc)
        day, time = components.getDate(), components.getTime()
        second = time.getSecond()
        rounded = round(second, _NS_DIGITS)
        if rounded >= 60.0 > second:  # don't round up into a leap second
            rounded = second
        for key, value in zip(
            fields,
            (
                day.getYear(),
                day.getMonth(),
                day.getDay(),
                time.getHour(),
                time.getMinute(),
                rounded,
            ),
            strict=True,
        ):
            fields[key].append(value)
    times = astropy.time.Time(
        {key: np.array(values) for key, values in fields.items()},
        format="ymdhms",
        scale="utc",
    )
    times.format = "isot"
    return times[0] if scalar else times


def _abstime_to_okad(t):
    """Convert an Astropy Time (scalar or array), `datetime.datetime` or
    `numpy.datetime64` to an Orekit AbsoluteDate, or a list of them for an
    array. Naive datetimes are taken as UTC.
    """
    if isinstance(t, (datetime.datetime, np.datetime64)):
        t = atime.abstime(t)
    if not isinstance(t, astropy.time.Time):
        raise TypeError(f"Cannot convert {type(t).__name__} to an Orekit AbsoluteDate")
    utc = t.utc
    year, month, day, hmsf = erfa.d2dtf("UTC", _NS_DIGITS, utc.jd1, utc.jd2)
    scale = TimeScalesFactory.getUTC()

    def date(fields):
        y, mo, d, (h, mi, sec, ns) = fields
        return AbsoluteDate(
            DateComponents(int(y), int(mo), int(d)),
            TimeComponents(int(h), int(mi), int(sec) + int(ns) * 1e-9),
            scale,
        )

    if t.isscalar:
        return date((year, month, day, hmsf))
    return [
        date(fields)
        for fields in zip(
            np.ravel(year), np.ravel(month), np.ravel(day), np.ravel(hmsf), strict=True
        )
    ]
