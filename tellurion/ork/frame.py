"""Orekit frame lookup and state transformations."""

import re
from functools import lru_cache

import astropy.units as u
import jpype
import numpy as np

from tellurion.core.frame import FrameDescriptor, FrameKind
from tellurion.core.posvel import PositionT, PositionVelocityT
from tellurion.ork import ensure_orekit_initialized

from . import convert

ensure_orekit_initialized()

from org.hipparchus.geometry.euclidean.threed import Vector3D
from org.orekit.bodies import CelestialBodyFactory
from org.orekit.frames import (
    FieldTransform,
    Frame,
    FramesFactory,
    ITRFVersion,
    Transform,
    TransformProvider,
)
from org.orekit.time import AbsoluteDate, FieldAbsoluteDate
from org.orekit.utils import IERSConventions

_EARTH = {"earth"}
_SSB = {"solar system barycenter", "solar-system barycenter", "ssb"}


class _BodyTranslation:
    """An Orekit TransformProvider from the ICRF to a body-centered frame.

    The frame has ICRF axes and its origin at ``body``.
    """

    def __init__(self, body):
        self.body = body
        self.parent = FramesFactory.getICRF()

    def getTransform(self, date):
        pv = self.body.getPVCoordinates(date, self.parent).negate()
        if isinstance(date, FieldAbsoluteDate):
            return FieldTransform(date, pv)
        return Transform(date, pv)

    def getStaticTransform(self, date):
        # TransformProvider's default getStaticTransform is a Java default
        # method, which a JPype proxy doesn't inherit; Orekit calls it, for
        # example in TopocentricFrame.getAzimuth. A Transform is also a
        # StaticTransform, as a FieldTransform is a FieldStaticTransform.
        return self.getTransform(date)


def _body_icrf(body, name):
    provider = jpype.JProxy(TransformProvider, inst=_BodyTranslation(body))
    return Frame(FramesFactory.getICRF(), provider, name, True)


@lru_cache(maxsize=1)
def _moon_icrf():
    return _body_icrf(CelestialBodyFactory.getMoon(), "Moon/ICRF")


@lru_cache(maxsize=1)
def _sun_icrf():
    return _body_icrf(CelestialBodyFactory.getSun(), "Sun/ICRF")


def _key(value):
    return " ".join(value.casefold().replace("_", " ").split())


def resolve_orekit_frame(descriptor):
    """Resolve a supported frame descriptor to an Orekit ``Frame``.

    Supports:

    * Earth-centered inertial EME2000 (or J2000), GCRF, TEME, and the
      true-of-date (TOD) and mean-of-date (MOD) frames, the last two with
      IERS 2010 conventions;
    * the Earth-fixed ITRF (body-fixed kind; IERS 2010 conventions, the
      same frame as the force environment's Earth), and named ITRF
      realizations such as ``ITRF2014`` or ``ITRF-93``, as used in OEM
      files;
    * barycentric ICRF, Sun- and Moon-centered ICRF-aligned axes, Orekit's
      lunar equator/node frame, and its Moon body-oriented frame;
    * a station's topocentric frame, from `Station.frame
      <tellurion.Station.frame>` or `Station.frame_on
      <tellurion.Station.frame_on>`: Orekit's ``TopocentricFrame``, with
      east, north and zenith axes, on the descriptor's Earth model.
    """
    if not isinstance(descriptor, FrameDescriptor):
        raise TypeError(
            "descriptor must be a FrameDescriptor; "
            "use tell.FrameDescriptor('Earth', 'EME2000')"
        )
    if descriptor.kind is FrameKind.TOPOCENTRIC:
        from tellurion.ork.geog import _topoframe_on  # noqa: PLC0415 - imports this

        return _topoframe_on(descriptor.station, descriptor.earth_model)

    origin = _key(descriptor.origin)
    axes = _key(descriptor.axes)
    if (
        origin == "moon"
        and axes == "orekit moon equator"
        and descriptor.kind is FrameKind.CUSTOM
    ):
        return CelestialBodyFactory.getMoon().getInertiallyOrientedFrame()
    if (
        origin == "moon"
        and axes == "iau moon"
        and descriptor.kind is FrameKind.BODY_FIXED
    ):
        return CelestialBodyFactory.getMoon().getBodyOrientedFrame()
    if origin in _EARTH and descriptor.kind is FrameKind.BODY_FIXED:
        if axes in {"itrf", "itrs"}:
            return FramesFactory.getITRF(IERSConventions.IERS_2010, True)
        if _ITRF_VERSION.fullmatch(axes):
            return _itrf_version(axes)
        raise ValueError(
            f"Unsupported Earth-fixed frame {descriptor.axes!r}: use 'ITRF', or "
            "a named realization such as 'ITRF2014'"
        )
    if descriptor.kind is not FrameKind.INERTIAL:
        raise ValueError(
            f"Orekit resolution is not supported for {descriptor.kind.value!r} frames; "
            "choose a supported inertial, body-fixed, or station frame"
        )

    if origin in _EARTH and axes in {"eme2000", "j2000"}:
        return FramesFactory.getEME2000()
    if origin in _EARTH and axes == "gcrf":
        return FramesFactory.getGCRF()
    if origin in _EARTH and axes == "teme":
        return FramesFactory.getTEME()
    if origin in _EARTH and axes == "tod":
        return FramesFactory.getTOD(IERSConventions.IERS_2010, True)
    if origin in _EARTH and axes == "mod":
        return FramesFactory.getMOD(IERSConventions.IERS_2010)
    if origin in _SSB and axes == "icrf":
        return FramesFactory.getICRF()
    if origin == "moon" and axes in {"icrf", "icrf/earth-equator"}:
        return _moon_icrf()
    if origin == "sun" and axes == "icrf":
        return _sun_icrf()
    if origin in _EARTH and (axes in {"itrf", "itrs"} or _ITRF_VERSION.fullmatch(axes)):
        raise ValueError(
            "Unsupported inertial frame descriptor "
            f"(origin={descriptor.origin!r}, axes={descriptor.axes!r}); "
            "for Earth-fixed ITRF use "
            "tell.FrameDescriptor('Earth', 'ITRF', tell.FrameKind.BODY_FIXED)"
        )
    raise ValueError(
        "Unsupported inertial frame descriptor "
        f"(origin={descriptor.origin!r}, axes={descriptor.axes!r}); "
        "use tell.FrameDescriptor('Earth', 'EME2000') for an Earth inertial frame"
    )


_ITRF_VERSION = re.compile(r"itrf[ -]?(\d{2}|\d{4})")


def _itrf_version(axes):
    """A named ITRF realization, such as ITRF2014 or ITRF-93."""
    digits = _ITRF_VERSION.fullmatch(axes).group(1)
    try:
        version = ITRFVersion.getITRFVersion(f"ITRF-{digits}")
    except Exception as exc:
        raise ValueError(
            f"Unknown ITRF realization {axes.upper()!r}; use 'ITRF' or 'ITRF2014'"
        ) from exc
    return FramesFactory.getITRF(version, IERSConventions.IERS_2010, True)


def _known_descriptors():
    """The descriptors of frames that `describe_orekit_frame` recognizes."""
    return (
        FrameDescriptor("Earth", "EME2000"),
        FrameDescriptor("Earth", "GCRF"),
        FrameDescriptor("Earth", "TEME"),
        FrameDescriptor("Earth", "TOD"),
        FrameDescriptor("Earth", "MOD"),
        FrameDescriptor("Earth", "ITRF", FrameKind.BODY_FIXED),
        FrameDescriptor("Solar System Barycenter", "ICRF"),
        FrameDescriptor("Moon", "ICRF"),
        FrameDescriptor("Sun", "ICRF"),
        FrameDescriptor("Moon", "Orekit Moon equator", FrameKind.CUSTOM),
        FrameDescriptor("Moon", "IAU Moon", FrameKind.BODY_FIXED),
    )


def describe_orekit_frame(frame):
    """The frame descriptor of an Orekit ``Frame``, or None if unrecognized.

    Recognizes the frames that `resolve_orekit_frame` returns, except
    named ITRF realizations, which are described by their Orekit name.
    Conversions from Orekit objects use this to tag the states they return.
    """
    if frame is None:
        return None
    for descriptor in _known_descriptors():
        if frame.equals(resolve_orekit_frame(descriptor)):
            return descriptor
    name = str(frame.getName())
    match = re.match(r"ITRF[ -]?(\d{4})", name)
    if match:
        return FrameDescriptor("Earth", f"ITRF{match.group(1)}", FrameKind.BODY_FIXED)
    return None


def _same_origin(frame, other):
    """Whether two Orekit frames share an origin, tested at J2000."""
    transform = frame.getTransformTo(other, AbsoluteDate.J2000_EPOCH)
    return transform.getTranslation().getNorm() < 1.0


def transform_state(state, target_frame):
    """Transform a position or PVT state or series to a supported frame.

    Orekit's date-dependent frame transform includes origin translation and,
    when velocity is present, transport velocity: a state transformed to the
    Earth-fixed ITRF has velocity relative to the rotating Earth. The input
    must have a frame descriptor and an epoch.
    """
    if not isinstance(state, (PositionT, PositionVelocityT)):
        raise TypeError("state must be a PositionT or PositionVelocityT")
    if state.frame is None:
        raise ValueError(
            "state must have a frame descriptor; give the frame the coordinates "
            "are in when constructing the state, for example "
            "tell.FrameDescriptor('Earth', 'EME2000')"
        )
    if state.time is None:
        raise ValueError(
            "state must have an epoch; supply a time such as "
            "tell.abstime('2025-01-01') when constructing the state"
        )
    if not isinstance(target_frame, FrameDescriptor):
        raise TypeError(
            "target_frame must be a FrameDescriptor; give the frame to convert to, "
            "for example tell.FrameDescriptor('Earth', 'ITRF', "
            "tell.FrameKind.BODY_FIXED)"
        )
    return _transform_between(
        state,
        resolve_orekit_frame(state.frame),
        resolve_orekit_frame(target_frame),
        target_frame,
    )


def _transform_between(state, source, target, target_frame):
    """Transform a state or series from the Orekit frame ``source`` to
    ``target``, tagging the result with the descriptor ``target_frame``.
    """

    def transform_one(state):
        date = convert._abstime_to_okad(state.time)
        transform = source.getTransformTo(target, date)
        if isinstance(state, PositionVelocityT):
            transformed = transform.transformPVCoordinates(convert._tspvc(state))
            result = convert._pvt(transformed)
            result.time = state.time  # the input's time and scale, not Orekit's
        else:
            vector = Vector3D(*state.position_vector.to_value(u.m))
            transformed = transform.transformPosition(vector)
            result = PositionT(
                time=state.time, cartesian=np.array(transformed.toArray()) * u.m
            )
        result.frame = target_frame
        result.aux = state.aux.copy()
        if hasattr(state, "name"):
            result.name = state.name
        return result

    if state.isscalar:
        return transform_one(state)
    if len(state) == 0:
        raise ValueError("Cannot transform an empty state series")

    if isinstance(state, PositionT):
        positions = [
            transform_one(state[index]).position_vector.to_value(u.m)
            for index in range(len(state))
        ]
        result = PositionT(
            time=state.time,
            cartesian=np.stack(positions) * u.m,
            frame=target_frame,
            aux=state.aux.copy(),
        )
        if hasattr(state, "name"):
            result.name = state.name
        return result

    result = transform_one(state[0])
    for index in range(1, len(state)):
        result.concatenate(transform_one(state[index]))
    if len(state) == 1:
        result = PositionVelocityT(
            time=state.time,
            cartesian=np.atleast_1d(result.cartesian),
            frame=target_frame,
            aux=state.aux.copy(),
        )
    if hasattr(state, "name"):
        result.name = state.name
    return result


def transform_pvt(pvt, target_frame):
    """Transform a PVT state or series to a supported frame."""
    if not isinstance(pvt, PositionVelocityT):
        raise TypeError("pvt must be a PositionVelocityT")
    return transform_state(pvt, target_frame)


def _validate_pvt_frame(pvt, expected):
    descriptor = getattr(pvt, "frame", None)
    if descriptor is not None and not resolve_orekit_frame(descriptor).equals(expected):
        raise ValueError("state frame does not match the orbit frame")
