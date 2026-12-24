"""Orekit frame lookup and state transformations."""

from functools import lru_cache

import jpype
import astropy.units as u
import numpy as np

from tellurion.ork import ensure_orekit_initialized

ensure_orekit_initialized()

from org.orekit.bodies import CelestialBodyFactory
from org.hipparchus.geometry.euclidean.threed import Vector3D
from org.orekit.frames import (
    FieldTransform,
    Frame,
    FramesFactory,
    Transform,
    TransformProvider,
)
from org.orekit.time import FieldAbsoluteDate
from org.orekit.utils import IERSConventions

from tellurion.core.frame import FrameDescriptor, FrameKind
from tellurion.core.posvel import PositionT, PositionVelocityT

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

    Supports Earth-centered EME2000 and GCRF, the Earth-fixed ITRF (body-fixed
    kind; IERS 2010 conventions, the same frame as the force environment's
    Earth), barycentric ICRF, Moon-centered ICRF-aligned axes, Orekit's lunar
    equator/node frame, and its Moon body-oriented frame.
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
    if (origin in _EARTH and axes in {"itrf", "itrs"}
            and descriptor.kind is FrameKind.BODY_FIXED):
        return FramesFactory.getITRF(IERSConventions.IERS_2010, True)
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
        raise ValueError("state must have a frame descriptor")
    if state.time is None:
        raise ValueError("state must have an epoch")
    if not isinstance(target_frame, FrameDescriptor):
        raise TypeError("target_frame must be a FrameDescriptor")

    source = resolve_orekit_frame(state.frame)
    target = resolve_orekit_frame(target_frame)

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
            result = PositionT(time=state.time,
                               cartesian=np.array(transformed.toArray()) * u.m)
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
        positions = [transform_one(state[index]).position_vector.to_value(u.m)
                     for index in range(len(state))]
        result = PositionT(time=state.time, cartesian=np.stack(positions) * u.m,
                           frame=target_frame, aux=state.aux.copy())
        if hasattr(state, "name"):
            result.name = state.name
        return result

    result = transform_one(state[0])
    for index in range(1, len(state)):
        result.concatenate(transform_one(state[index]))
    if len(state) == 1:
        result = PositionVelocityT(time=state.time, cartesian=result.cartesian.tovector(),
                                   frame=target_frame, aux=state.aux.copy())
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
