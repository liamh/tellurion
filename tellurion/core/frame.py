"""Typed coordinate-frame metadata for Tellurion state objects."""

import dataclasses
from enum import Enum


class FrameKind(str, Enum):  # noqa: UP042 (StrEnum changes the string representation)
    """Classify a coordinate frame by how its origin and axes are defined."""

    INERTIAL = "inertial"
    BODY_FIXED = "body-fixed"
    LOCAL_ORBITAL = "local-orbital"
    TOPOCENTRIC = "topocentric"
    CUSTOM = "custom"


@dataclasses.dataclass(frozen=True, slots=True)
class FrameDescriptor:
    """Describe the origin and axis convention of a state vector.

    This value object is independent of Orekit and is safe to inspect or
    serialize. Orekit ``Frame`` instances should be resolved from this
    metadata at the integration boundary rather than stored here.

    Parameters
    ----------
    origin : str
        Origin of the coordinates, such as ``"Earth"`` or
        ``"Solar System Barycenter"``.
    axes : str
        Axis convention, such as ``"EME2000"``, ``"ICRF"``, ``"LVLH"``,
        or ``"NTW"``.
    kind : FrameKind, optional
        Whether the frame is inertial, body-fixed, local orbital,
        topocentric, or custom.
    reference : str, optional
        Identifier for the object defining a local frame, when available.
        This is descriptive metadata; it is not the reference trajectory.
    station : `~tellurion.Station`, optional
        The station whose east, north and zenith axes a topocentric frame
        has, and only for that kind; `Station.frame
        <tellurion.Station.frame>` gives the descriptor.
    earth_model : str, optional
        For a topocentric frame only, the Earth model, ``"iers2010"`` or
        ``"wgs84"``, that a station given by latitude, longitude and
        altitude is placed on; the default model if not given.
        `Station.frame_on <tellurion.Station.frame_on>` gives the descriptor
        on another model.
    """

    origin: str
    axes: str
    kind: FrameKind = FrameKind.INERTIAL
    reference: str | None = None
    # Not hashed: a Station holds a quantity, which can't be
    station: object = dataclasses.field(default=None, hash=False)
    earth_model: str | None = None

    def __post_init__(self):
        if not isinstance(self.origin, str) or not self.origin.strip():
            raise ValueError("Frame origin must be a non-empty string, such as 'Earth'")
        if not isinstance(self.axes, str) or not self.axes.strip():
            raise ValueError("Frame axes must be a non-empty string, such as 'EME2000'")
        if not isinstance(self.kind, FrameKind):
            try:
                object.__setattr__(self, "kind", FrameKind(self.kind))
            except ValueError as exc:
                raise ValueError(
                    f"Unknown frame kind: {self.kind!r}; use 'inertial', "
                    "'body-fixed', 'local-orbital', 'topocentric', or 'custom'"
                ) from exc
        if self.reference is not None and (
            not isinstance(self.reference, str) or not self.reference.strip()
        ):
            raise ValueError(
                "Frame reference must be a non-empty string or None; "
                "omit reference if it is not known"
            )
        if (self.kind is FrameKind.TOPOCENTRIC) != (self.station is not None):
            raise ValueError(
                "a topocentric frame needs its station, and only a topocentric "
                "frame has one: use Station.frame"
            )
        if self.kind is FrameKind.TOPOCENTRIC:
            # Imported here: the geodetic module imports the state classes,
            # which import this one
            from tellurion.core.geodetic import (  # noqa: PLC0415
                DEFAULT_EARTH_MODEL,
                normalize_earth_model,
            )

            model = (
                DEFAULT_EARTH_MODEL if self.earth_model is None else self.earth_model
            )
            object.__setattr__(self, "earth_model", normalize_earth_model(model))
        elif self.earth_model is not None:
            raise ValueError(
                "only a topocentric frame has an Earth model: use Station.frame_on"
            )
