"""Optional CCSDS Orbit Ephemeris Message support."""

import importlib
import warnings

import astropy.units as u
import numpy as np
from astropy.time import Time

import tellurion.astro.time as atime
from tellurion.core.frame import FrameDescriptor, FrameKind
from tellurion.core.posvel import pvtcart

_OEM_UNITS = {
    "time": u.s,
    "length": u.km,
    "speed": u.km / u.s,
    "angle": u.deg,
    "angular speed": u.rad / u.s,
    "dimensionless": u.dimensionless_unscaled,
}

_INERTIAL_AXES = {
    "earthicrf",
    "earthmj2000ec",
    "earthmj2000eq",
    "eme2000",
    "gcrf",
    "icrf",
    "j2000",
    "lunamj2000eq",
    "m50",
    "mod",
    "moonmj2000eq",
    "teme",
    "tod",
}
_LOCAL_AXES = {"lvlh", "ntw", "rsw", "rtn", "tnw", "vnc"}


def _frame_kind(axes):
    key = " ".join(axes.casefold().replace("_", " ").replace("-", " ").split())
    if key in _INERTIAL_AXES:
        return FrameKind.INERTIAL
    if key in _LOCAL_AXES:
        return FrameKind.LOCAL_ORBITAL
    if key.startswith(("itrf", "iau ", "pck")) or key == "tdr":
        return FrameKind.BODY_FIXED
    return FrameKind.CUSTOM


def _center_name(center):
    key = " ".join(center.casefold().replace("_", " ").replace("-", " ").split())
    aliases = {
        "earth": "Earth",
        "earth barycenter": "Earth Barycenter",
        "moon": "Moon",
        "luna": "Moon",
        "sun": "Sun",
        "ssb": "Solar System Barycenter",
        "solar system barycenter": "Solar System Barycenter",
        "earth moon barycenter": "Earth-Moon Barycenter",
    }
    return aliases.get(key, center)


def oempvt(file):
    """Read a CCSDS OEM file as frame-tagged PVT state(s).

    The optional ``oem`` package is imported only when this function is
    called; install it with ``tellurion[oem]``. OEM positions and velocities
    use km and km/s. Each segment's ``CENTER_NAME`` and ``REF_FRAME`` form
    its :class:`~tellurion.FrameDescriptor`.

    Returns a single PVT when all adjacent segments share a frame, or a
    tuple of PVT objects when the file changes frame. Each contiguous run
    is kept separate so no states from different frames are concatenated.
    Unknown origins and reference frames are preserved in custom descriptors.

    Parameters
    ----------
    file : str or path-like
        Path to a KVN or XML OEM file.

    Returns
    -------
    PositionVelocityT or tuple of PositionVelocityT
        The ephemeris data, with each PVT carrying its frame descriptor.
    """
    try:
        oem = importlib.import_module("oem")
    except ModuleNotFoundError as exc:
        if exc.name != "oem":
            raise
        raise ImportError(
            "OEM reading requires the optional 'oem' package; "
            "install it with `pip install tellurion[oem]`"
        ) from exc

    with warnings.catch_warnings():
        # The oem package can't represent GPS time and warns; _segment_times
        # handles it.
        warnings.filterwarnings("ignore", message="Unsupported TIME_SYSTEM 'gps'")
        message = oem.OrbitEphemerisMessage.open(file)
    segments = message.segments
    if not segments:
        raise ValueError("OEM file contains no ephemeris segments")

    result = []
    current_frame = None
    current_pvt = None
    for segment in segments:
        center = segment.metadata["CENTER_NAME"]
        axes = segment.metadata["REF_FRAME"]
        frame = FrameDescriptor(_center_name(center), axes, kind=_frame_kind(axes))
        states = list(segment.states)
        if not states:
            raise ValueError("OEM segment contains no states")
        cartesian = np.asarray(
            [np.concatenate((state.position, state.velocity)) for state in states]
        )
        times = _segment_times(segment, states)
        pvt = pvtcart(cartesian, times, _OEM_UNITS, frame=frame)

        if current_frame == frame:
            current_pvt.concatenate(pvt)
        else:
            if current_pvt is not None:
                result.append(current_pvt)
            current_frame = frame
            current_pvt = pvt
    result.append(current_pvt)
    return result[0] if len(result) == 1 else tuple(result)


# GPS time runs a fixed 19 s behind TAI.
_GPS_MINUS_TAI = -19 * u.s


def _segment_times(segment, states):
    """The segment's epochs as an Astropy Time in the file's time system.

    The oem package gives Astropy Times for the scales Astropy has. For
    others it gives the clock readings with no scale: naive datetimes
    before oem 1.0, and Times on Astropy's "local" scale from 1.0. Read
    as they are, they'd be taken as UTC or as times with no offset; GPS is
    converted through TAI, and any other system raises ValueError.
    """
    epochs = [state.epoch for state in states]
    scaled = all(isinstance(epoch, Time) and epoch.scale != "local" for epoch in epochs)
    if scaled:
        return atime.abstime(epochs)
    system = segment.metadata["TIME_SYSTEM"].upper()
    if system == "GPS":
        return _clock_readings(epochs, "tai") - _GPS_MINUS_TAI
    raise ValueError(f"OEM TIME_SYSTEM {system} is not supported")


def _clock_readings(epochs, scale):
    """Epochs with no scale, datetimes or "local" Times, read on ``scale``."""
    if all(isinstance(epoch, Time) for epoch in epochs):
        local = Time(epochs)
        return Time(local.jd1, local.jd2, format="jd", scale=scale)
    return Time(epochs, scale=scale)
