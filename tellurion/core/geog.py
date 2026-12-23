"""Earth-fixed locations and observer station configurations."""

# Site vector calculation
import astropy.coordinates as coord
import astropy.units as u
import numpy as np

from tellurion.astro import units
from tellurion.core.frame import FrameDescriptor, FrameKind
from tellurion.core.geodetic import DEFAULT_EARTH_ELLIPSOID, geodetic_to_earth_fixed, lla
from tellurion.core.posvel import PositionT


_EARTH_FIXED = FrameDescriptor("Earth", "ITRF", FrameKind.BODY_FIXED)


def observer_location(location, name="Unnamed", minimum_elevation=coord.Angle(10.0, u.deg)):
    """Create a named station configuration for visibility calculations.

    ``location`` may be a fixed `~tellurion.PositionT`, a Cartesian length
    3-vector, an LLA quantity, or an Astropy ``EarthLocation``. LLA is
    interpreted using the propagation environment's ellipsoid. A numeric
    ``minimum_elevation`` uses preferred angle units.

    Returns a dictionary with ``location``, ``name`` and ``minelev`` keys.
    Use this configuration in ``events["visibility"]``; a location by itself
    is not a station configuration.
    """
    if type(minimum_elevation) is coord.Angle:
        me = minimum_elevation
    else:
        me = coord.Angle(minimum_elevation, units.prefunits["angle"])
    station = {"location": location, "name": name, "minelev": me}
    if not is_station(station):
        raise ValueError(
            "station requires a valid Earth location, a nonempty name, and "
            "a finite scalar minimum elevation between -90 and 90 degrees"
        )
    return station

def _location_coordinates(location):
    """Normalize a fixed location to a scalar LLA or Cartesian quantity."""
    if isinstance(location, coord.EarthLocation):
        if not location.isscalar:
            raise ValueError("EarthLocation must be scalar")
        location = u.Quantity(location.to_geocentric())
    if isinstance(location, PositionT):
        descriptor = location.frame
        if location.time is not None:
            raise ValueError("fixed Earth location must not have a time")
        if descriptor is not None and not (
            descriptor.kind == FrameKind.BODY_FIXED
            and descriptor.origin.casefold() == "earth"
            and descriptor.axes.casefold() in ("itrf", "itrs")
        ):
            raise ValueError("location frame must be Earth-fixed ITRF or ITRS")
        location = location.position_vector
    if not isinstance(location, u.Quantity):
        raise TypeError("location must be an LLA quantity, Cartesian quantity, PositionT or EarthLocation")
    if location.dtype.names is not None:
        if set(location.dtype.names) != {"latitude", "longitude", "altitude"}:
            raise ValueError("location must have latitude, longitude and altitude fields")
        result = lla(location["latitude"], location["longitude"], location["altitude"])
        if not result.isscalar:
            raise ValueError("Earth location must be scalar")
        return result
    xyz = location.to(u.m)
    if xyz.shape != (3,) or not np.all(np.isfinite(xyz.value)) or not np.any(xyz.value):
        raise ValueError("Earth location must be a finite, nonzero Cartesian 3-vector")
    return xyz


def is_station(value):
    """Return whether ``value`` is a valid ``observer_location`` result.

    A station is a mapping with ``location``, ``name`` and ``minelev``
    fields. The location must be a supported fixed Earth location, the name
    a nonempty string, and the minimum elevation a finite scalar angle in
    the range -90 to 90 degrees.
    """
    if not isinstance(value, dict) or set(value) != {"location", "name", "minelev"}:
        return False
    if not isinstance(value["name"], str) or not value["name"].strip():
        return False
    minimum_elevation = value["minelev"]
    if not isinstance(minimum_elevation, coord.Angle) or not minimum_elevation.isscalar:
        return False
    elevation = minimum_elevation.to_value(u.deg)
    if not np.isfinite(elevation) or not -90 <= elevation <= 90:
        return False
    try:
        _location_coordinates(value["location"])
    except (TypeError, ValueError, u.UnitConversionError):
        return False
    return True


def earthloc(location, *, ellipsoid=None):
    """Create a fixed Earth location as a time-free Cartesian `~tellurion.PositionT`.

    Pass one fixed location: an LLA structured quantity, Earth-fixed
    Cartesian length 3-vector, time-free ``PositionT``, or scalar Astropy
    ``EarthLocation``. LLA coordinates use ``ellipsoid`` (default IERS 2010);
    Cartesian coordinates are preserved and must already be Earth-fixed.
    No frame or datum transformation is performed.
    """
    coordinates = _location_coordinates(location)
    if coordinates.dtype.names is not None:
        if ellipsoid is None:
            ellipsoid = DEFAULT_EARTH_ELLIPSOID
        xyz = geodetic_to_earth_fixed(coordinates, ellipsoid=ellipsoid)
    else:
        if ellipsoid is not None:
            raise ValueError("ellipsoid applies only to geodetic coordinates")
        xyz = coordinates
    xyz = _location_coordinates(xyz)
    descriptor = (location.frame if isinstance(location, PositionT) and location.frame
                  else _EARTH_FIXED)
    return PositionT(time=None, cartesian=xyz, frame=descriptor)

nullisland = earthloc(lla(0*u.deg, 0*u.deg, 0*u.m))
