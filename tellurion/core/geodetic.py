"""Frame-independent geodetic coordinate quantities."""

import astropy.units as u
import erfa
import numpy as np

DEFAULT_EARTH_ELLIPSOID = "iers2010"

# Equatorial radius (m) and flattening, matching Orekit Constants.
EARTH_ELLIPSOIDS = {
    "iers2010": (6378136.6, 0.003352819697896193),
    "wgs84": (6378137.0, 0.0033528106647474805),
}


def earth_ellipsoid_parameters(ellipsoid):
    """Return equatorial radius and flattening for a Tellurion Earth model."""
    try:
        return EARTH_ELLIPSOIDS[ellipsoid.casefold()]
    except (AttributeError, KeyError) as exc:
        choices = ", ".join(EARTH_ELLIPSOIDS)
        raise ValueError(f"ellipsoid must be one of: {choices}") from exc


def lla(latitude, longitude, altitude):
    """Create geodetic latitude, longitude and ellipsoidal-height quantities.

    The three inputs must have angular, angular and length units respectively.
    They may be scalars or broadcastable arrays. The result is a structured
    Quantity with ``latitude``, ``longitude`` and ``altitude`` fields. It
    carries no epoch, frame or ellipsoid; altitude is ellipsoidal height, not
    height above mean sea level.
    """
    lat = u.Quantity(latitude).to(u.deg)
    lon = u.Quantity(longitude).to(u.deg)
    alt = u.Quantity(altitude).to(u.m)
    lat_values, lon_values, alt_values = np.broadcast_arrays(
        lat.value, lon.value, alt.value
    )
    if not all(np.all(np.isfinite(value)) for value in (lat_values, lon_values, alt_values)):
        raise ValueError("latitude, longitude and altitude must be finite")
    if np.any(np.abs(lat_values) > 90):
        raise ValueError("latitude must be between -90 and 90 degrees")
    names = ("latitude", "longitude", "altitude")
    values = np.empty(lat_values.shape, dtype=[(name, float) for name in names])
    for name, value in zip(names, (lat_values, lon_values, alt_values)):
        values[name] = value
    return u.Quantity(values, unit=u.StructuredUnit((u.deg, u.deg, u.m), names=names))


def geodetic_to_earth_fixed(coordinates, *, ellipsoid=DEFAULT_EARTH_ELLIPSOID):
    """Convert LLA to Earth-fixed Cartesian positions using an ellipsoid.

    ``coordinates`` is a structured quantity as returned by `lla`.
    ``ellipsoid`` is ``"iers2010"`` (default) or ``"wgs84"``. Returns a length
    Quantity with shape ``(..., 3)``. No frame or datum transformation is
    performed.
    """
    if (not isinstance(coordinates, u.Quantity) or coordinates.dtype.names is None
            or set(coordinates.dtype.names) != {"latitude", "longitude", "altitude"}):
        raise ValueError("coordinates must be an LLA structured quantity")
    coordinates = lla(coordinates["latitude"], coordinates["longitude"],
                      coordinates["altitude"])
    radius, flattening = earth_ellipsoid_parameters(ellipsoid)
    xyz = erfa.gd2gce(
        radius, flattening,
        coordinates["longitude"].to_value(u.rad),
        coordinates["latitude"].to_value(u.rad),
        coordinates["altitude"].to_value(u.m),
    )
    return xyz * u.m


def earth_fixed_to_geodetic(position, *, ellipsoid=DEFAULT_EARTH_ELLIPSOID):
    """Convert Earth-fixed Cartesian positions to LLA using an ellipsoid.

    ``position`` is a length Quantity with shape ``(..., 3)``, or a
    structured Cartesian position-velocity Quantity with a ``position``
    field. Velocity is ignored. ``ellipsoid`` is ``"iers2010"`` (default)
    or ``"wgs84"``. The result is a structured Quantity as returned by
    `lla`. No frame or datum transformation is performed; the caller must
    supply coordinates in the appropriate Earth-fixed frame.
    """
    position = u.Quantity(position)
    if position.dtype.names is not None:
        if "position" not in position.dtype.names:
            raise ValueError("structured Cartesian input must have a position field")
        position = position["position"]
    xyz = position.to_value(u.m)
    if xyz.ndim == 0 or xyz.shape[-1] != 3:
        raise ValueError("position must have shape (..., 3)")
    if not np.all(np.isfinite(xyz)) or np.any(np.all(xyz == 0, axis=-1)):
        raise ValueError("position must contain finite, nonzero vectors")
    radius, flattening = earth_ellipsoid_parameters(ellipsoid)
    longitude, latitude, altitude = erfa.gc2gde(
        radius, flattening, xyz
    )
    return lla(latitude * u.rad, longitude * u.rad, altitude * u.m)


# Backward-compatible names.
lla_to_cartesian = geodetic_to_earth_fixed
cartesian_to_lla = earth_fixed_to_geodetic
