"""Frame-independent geodetic coordinate quantities."""

import astropy.units as u
import numpy as np
from astropy.coordinates import EarthLocation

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


def lla_to_cartesian(coordinates, *, ellipsoid):
    """Convert LLA to Earth-fixed Cartesian positions using an ellipsoid.

    ``coordinates`` is a structured quantity as returned by `lla`.
    ``ellipsoid`` is an Astropy ellipsoid name (``"WGS84"``, ``"GRS80"``
    or ``"WGS72"``). Returns a length Quantity with shape ``(..., 3)``.
    No frame or datum transformation is performed.
    """
    if (not isinstance(coordinates, u.Quantity) or coordinates.dtype.names is None
            or set(coordinates.dtype.names) != {"latitude", "longitude", "altitude"}):
        raise ValueError("coordinates must be an LLA structured quantity")
    coordinates = lla(coordinates["latitude"], coordinates["longitude"],
                      coordinates["altitude"])
    location = EarthLocation.from_geodetic(
        lon=coordinates["longitude"], lat=coordinates["latitude"],
        height=coordinates["altitude"], ellipsoid=ellipsoid,
    )
    xyz = location.to_geocentric()
    return np.stack([component.to_value(u.m) for component in xyz], axis=-1) * u.m


def cartesian_to_lla(position, *, ellipsoid):
    """Convert Earth-fixed Cartesian positions to LLA using an ellipsoid.

    ``position`` is a length Quantity with shape ``(..., 3)`` and
    ``ellipsoid`` is an Astropy ellipsoid name. The result is a structured
    Quantity as returned by `lla`. No frame or datum transformation is
    performed; the caller must supply coordinates in the appropriate
    Earth-fixed frame.
    """
    xyz = u.Quantity(position).to_value(u.m)
    if xyz.ndim == 0 or xyz.shape[-1] != 3:
        raise ValueError("position must have shape (..., 3)")
    if not np.all(np.isfinite(xyz)) or np.any(np.all(xyz == 0, axis=-1)):
        raise ValueError("position must contain finite, nonzero vectors")
    location = EarthLocation.from_geocentric(
        xyz[..., 0] * u.m, xyz[..., 1] * u.m, xyz[..., 2] * u.m
    )
    geodetic = location.to_geodetic(ellipsoid=ellipsoid)
    return lla(geodetic.lat, geodetic.lon, geodetic.height)
