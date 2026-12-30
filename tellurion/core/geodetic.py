"""Frame-independent geodetic coordinate quantities."""

import astropy.units as u
import erfa
import numpy as np

from tellurion.core.frame import FrameDescriptor, FrameKind
from tellurion.core.posvel import PositionBase

DEFAULT_EARTH_MODEL = "iers2010"
"""The Earth reference ellipsoid used when ``earth_model`` is not given."""

# Equatorial radius (m) and flattening, matching Orekit Constants. These are
# the only Earth models; ForceEnvironment and the conversion functions share
# this table, so a name means the same shape everywhere.
EARTH_MODELS = {
    "iers2010": (6378136.6, 0.003352819697896193),
    "wgs84": (6378137.0, 0.0033528106647474805),
}


def normalize_earth_model(earth_model):
    """Return the canonical lowercase name of an Earth model.

    Accepts ``"iers2010"`` or ``"wgs84"`` in any letter case, with
    surrounding whitespace ignored; anything else raises ``ValueError``.
    """
    if isinstance(earth_model, str):
        name = earth_model.strip().casefold()
        if name in EARTH_MODELS:
            return name
    choices = " or ".join(repr(name) for name in EARTH_MODELS)
    raise ValueError(f"earth_model must be {choices}, not {earth_model!r}")


def earth_model_parameters(earth_model):
    """Return equatorial radius (m) and flattening for an Earth model name."""
    return EARTH_MODELS[normalize_earth_model(earth_model)]


def lla(latitude, longitude, altitude):
    """Create geodetic latitude, longitude and ellipsoidal-height quantities.

    The three inputs must have angular, angular and length units respectively.
    They may be scalars or broadcastable arrays. The result is a structured
    Quantity with ``latitude``, ``longitude`` and ``altitude`` fields. It
    carries no epoch, frame or ellipsoid; altitude is ellipsoidal height, not
    height above mean sea level.

    The long names ``latitude`` and ``longitude`` are reserved for geodetic
    angles, measured from the reference ellipsoid. The spherical angles
    ``lat`` and ``lon`` of an Earth-fixed state's ``.spherical`` are
    geocentric and differ from these; see `~tellurion.spherical_angle_names`.
    """
    converted = []
    for name, value, unit, example in (
        ("latitude", latitude, u.deg, "38 * u.deg"),
        ("longitude", longitude, u.deg, "-77 * u.deg"),
        ("altitude", altitude, u.m, "10 * u.m"),
    ):
        try:
            converted.append(u.Quantity(value).to(unit))
        except u.UnitConversionError as exc:
            raise type(exc)(
                f"{name} must have units compatible with {unit}; "
                f"for example, use {example}"
            ) from exc
    lat, lon, alt = converted
    lat_values, lon_values, alt_values = np.broadcast_arrays(
        lat.value, lon.value, alt.value
    )
    if not all(
        np.all(np.isfinite(value)) for value in (lat_values, lon_values, alt_values)
    ):
        raise ValueError(
            "latitude, longitude and altitude must be finite; "
            "supply finite angles and a finite altitude"
        )
    if np.any(np.abs(lat_values) > 90):
        raise ValueError(
            "latitude must be between -90 and 90 degrees; supply an angle in that range"
        )
    names = ("latitude", "longitude", "altitude")
    values = np.empty(lat_values.shape, dtype=[(name, float) for name in names])
    for name, value in zip(names, (lat_values, lon_values, alt_values), strict=True):
        values[name] = value
    return u.Quantity(values, unit=u.StructuredUnit((u.deg, u.deg, u.m), names=names))


def geodetic_to_earth_fixed(coordinates, *, earth_model=DEFAULT_EARTH_MODEL):
    """Convert LLA to Earth-fixed Cartesian positions on an Earth model.

    ``coordinates`` is a structured quantity as returned by `lla`.
    ``earth_model`` names the reference ellipsoid, ``"iers2010"`` (default)
    or ``"wgs84"``, as for `~tellurion.ForceEnvironment`. It is not taken
    from any force environment: to match one, pass
    ``earth_model=forceenv.earth_model``. Returns a length Quantity with
    shape ``(..., 3)``. No frame or datum transformation is performed.
    """
    if (
        not isinstance(coordinates, u.Quantity)
        or coordinates.dtype.names is None
        or set(coordinates.dtype.names) != {"latitude", "longitude", "altitude"}
    ):
        raise ValueError("coordinates must be an LLA structured quantity")
    coordinates = lla(
        coordinates["latitude"], coordinates["longitude"], coordinates["altitude"]
    )
    radius, flattening = earth_model_parameters(earth_model)
    xyz = erfa.gd2gce(
        radius,
        flattening,
        coordinates["longitude"].to_value(u.rad),
        coordinates["latitude"].to_value(u.rad),
        coordinates["altitude"].to_value(u.m),
    )
    return xyz * u.m


def _is_earth_fixed(descriptor):

    return (
        descriptor is not None
        and descriptor.kind == FrameKind.BODY_FIXED
        and descriptor.origin.casefold() == "earth"
        and descriptor.axes.casefold() in ("itrf", "itrs")
    )


def earth_fixed_to_geodetic(position, *, earth_model=DEFAULT_EARTH_MODEL):
    """Convert positions to geodetic latitude, longitude and altitude.

    ``position`` is one of:

    * A `~tellurion.PositionT` or `~tellurion.PositionVelocityT`, scalar or
      series, tagged with a frame descriptor. A state in the Earth-fixed
      frame (``FrameDescriptor("Earth", "ITRF", FrameKind.BODY_FIXED)``) is
      converted directly. A state in any other supported frame, such as
      EME2000, GCRF or a barycentric or lunar frame, is first transformed to
      ITRF at its own epoch or epochs; this starts Orekit and requires an
      epoch. Velocity is ignored.
    * A raw length Quantity with shape ``(..., 3)``, which the caller
      asserts is already Earth-fixed; no frame transformation is possible
      without a frame and epoch.

    An untagged state is rejected, because its frame is unknown.
    ``earth_model`` names the reference ellipsoid, ``"iers2010"`` (default)
    or ``"wgs84"``, as for `~tellurion.ForceEnvironment`. It is not taken
    from any force environment: to match the altitude used by propagation
    events, pass ``earth_model=forceenv.earth_model``. The result is a
    structured Quantity as returned by `lla`, whose geodetic ``latitude`` and
    ``longitude`` differ from the geocentric spherical ``lat`` and ``lon`` of
    the Earth-fixed state.
    """
    if isinstance(position, PositionBase):
        if position.frame is None:
            raise ValueError(
                "state has no frame descriptor; tag it with its frame so it "
                "can be transformed to the Earth-fixed frame"
            )
        if not _is_earth_fixed(position.frame):
            # Imported here: starts the JVM: only on use (#27)
            from tellurion.ork.frame import transform_state  # noqa: PLC0415

            position = transform_state(
                position, FrameDescriptor("Earth", "ITRF", FrameKind.BODY_FIXED)
            )
        position = position.position_vector
    position = u.Quantity(position)
    if position.dtype.names is not None:
        raise ValueError(
            "position must be a Cartesian length Quantity or a tagged state"
        )
    xyz = position.to_value(u.m)
    if xyz.ndim == 0 or xyz.shape[-1] != 3:
        raise ValueError("position must have shape (..., 3)")
    if not np.all(np.isfinite(xyz)) or np.any(np.all(xyz == 0, axis=-1)):
        raise ValueError("position must contain finite, nonzero vectors")
    radius, flattening = earth_model_parameters(earth_model)
    longitude, latitude, altitude = erfa.gc2gde(radius, flattening, xyz)
    return lla(latitude * u.rad, longitude * u.rad, altitude * u.m)
