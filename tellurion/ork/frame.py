"""Orekit frame lookup and state transformations."""

from functools import lru_cache

import jpype

from tellurion.ork import ensure_orekit_initialized

ensure_orekit_initialized()

from org.orekit.bodies import CelestialBodyFactory
from org.orekit.frames import (
    FieldTransform,
    Frame,
    FramesFactory,
    Transform,
    TransformProvider,
)
from org.orekit.time import FieldAbsoluteDate

from tellurion.core.frame import FrameDescriptor, FrameKind
from tellurion.core.posvel import PositionVelocityT

from . import convert


_EARTH = {"earth"}
_SSB = {"solar system barycenter", "solar-system barycenter", "ssb"}


class _MoonTranslation:
    def __init__(self):
        self.body = CelestialBodyFactory.getMoon()
        self.parent = FramesFactory.getICRF()

    def getTransform(self, date):
        pv = self.body.getPVCoordinates(date, self.parent).negate()
        if isinstance(date, FieldAbsoluteDate):
            return FieldTransform(date, pv)
        return Transform(date, pv)


@lru_cache(maxsize=1)
def _moon_icrf():
    provider = jpype.JProxy(TransformProvider, inst=_MoonTranslation())
    return Frame(FramesFactory.getICRF(), provider, "Moon/ICRF", True)


def _key(value):
    return " ".join(value.casefold().replace("_", " ").split())


def resolve_orekit_frame(descriptor):
    """Resolve a supported frame descriptor to an Orekit ``Frame``.

    Supports Earth-centered EME2000 and GCRF, barycentric ICRF, Moon-centered
    ICRF-aligned axes, Orekit's lunar equator/node frame, and its Moon
    body-oriented frame.
    """
    if not isinstance(descriptor, FrameDescriptor):
        raise TypeError("descriptor must be a FrameDescriptor")

    origin = _key(descriptor.origin)
    axes = _key(descriptor.axes)
    if (origin == "moon" and axes == "orekit moon equator"
            and descriptor.kind is FrameKind.CUSTOM):
        return CelestialBodyFactory.getMoon().getInertiallyOrientedFrame()
    if (origin == "moon" and axes == "iau moon"
            and descriptor.kind is FrameKind.BODY_FIXED):
        return CelestialBodyFactory.getMoon().getBodyOrientedFrame()
    if descriptor.kind is not FrameKind.INERTIAL:
        raise ValueError(
            f"Orekit resolution is not supported for {descriptor.kind.value!r} frames"
        )

    if origin in _EARTH and axes in {"eme2000", "j2000"}:
        return FramesFactory.getEME2000()
    if origin in _EARTH and axes == "gcrf":
        return FramesFactory.getGCRF()
    if origin in _SSB and axes == "icrf":
        return FramesFactory.getICRF()
    if origin == "moon" and axes in {"icrf", "icrf/earth-equator"}:
        return _moon_icrf()
    raise ValueError(
        "Unsupported inertial frame descriptor "
        f"(origin={descriptor.origin!r}, axes={descriptor.axes!r})"
    )


def transform_pvt(pvt, target_frame):
    """Transform a PVT state or series to a supported frame.

    Orekit's date-dependent frame transform is applied to the full position
    and velocity state, including origin translation and transport velocity.
    The input PVT must have a frame descriptor and an epoch.
    """
    if not isinstance(pvt, PositionVelocityT):
        raise TypeError("pvt must be a PositionVelocityT")
    if pvt.frame is None:
        raise ValueError("pvt must have a frame descriptor")
    if pvt.time is None:
        raise ValueError("pvt must have an epoch")
    if not isinstance(target_frame, FrameDescriptor):
        raise TypeError("target_frame must be a FrameDescriptor")

    source = resolve_orekit_frame(pvt.frame)
    target = resolve_orekit_frame(target_frame)

    def transform_one(state):
        date = convert._abstime_to_okad(state.time)
        transform = source.getTransformTo(target, date)
        transformed = transform.transformPVCoordinates(convert._tspvc(state))
        result = convert._pvt(transformed)
        result.frame = target_frame
        result.aux = state.aux.copy()
        if hasattr(state, "name"):
            result.name = state.name
        return result
    if pvt.isscalar:
        return transform_one(pvt)
    if len(pvt) == 0:
        raise ValueError("Cannot transform an empty PVT series")

    result = transform_one(pvt[0])
    for index in range(1, len(pvt)):
        result.concatenate(transform_one(pvt[index]))
    if hasattr(pvt, "name"):
        result.name = pvt.name
    return result


def _validate_pvt_frame(pvt, expected):
    descriptor = getattr(pvt, "frame", None)
    if descriptor is not None and not resolve_orekit_frame(descriptor).equals(expected):
        raise ValueError("state frame does not match the orbit frame")
