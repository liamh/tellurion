"""Computation of GeodeticPoint and ECI computation of site vectors
and angles & range observation eciobs()

"""

from dataclasses import dataclass, field

# Site vector calculation
import astropy.coordinates as coord
import astropy.units as u
import numpy as np

from tellurion.astro import units
from tellurion.core import geonames
from tellurion.core.frame import FrameDescriptor, FrameKind
from tellurion.core.geodetic import DEFAULT_EARTH_ELLIPSOID, geodetic_to_earth_fixed, lla
from tellurion.core.posvel import PositionT


_EARTH_FIXED = FrameDescriptor("Earth", "ITRF", FrameKind.BODY_FIXED)


@dataclass(frozen=True)
class GeodeticLocation:
    """Geodetic coordinates interpreted on the selected Orekit Earth ellipsoid.

    Latitude and longitude must be scalar angles, and height a scalar length
    measured above the ellipsoid, not mean sea level.
    """

    latitude: u.Quantity
    longitude: u.Quantity
    height: u.Quantity = field(default_factory=lambda: 0 * u.m)

    def __post_init__(self):
        try:
            latitude = coord.Latitude(self.latitude)
            longitude = coord.Longitude(self.longitude)
            height = u.Quantity(self.height).to(u.m)
        except (TypeError, ValueError, u.UnitConversionError) as exc:
            raise ValueError("latitude, longitude and height require angular and length units") from exc
        if (not latitude.isscalar or not longitude.isscalar or not height.isscalar
                or not all(np.isfinite(v) for v in (latitude.radian, longitude.radian, height.value))):
            raise ValueError("geodetic coordinates must be finite scalars")
        object.__setattr__(self, "latitude", latitude)
        object.__setattr__(self, "longitude", longitude)
        object.__setattr__(self, "height", height)


def observer_location(location, name="Unnamed", minimum_elevation=coord.Angle(10.0, u.deg)):
    """Create a named station configuration for visibility calculations.

    ``location`` may be a fixed `~tellurion.PositionT`, a Cartesian length
    3-vector, an LLA quantity, or a supported legacy location. LLA is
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

# List of sites: astropy.coordinates.EarthLocation.get_site_names()

def _location_coordinates(location):
    """Normalize a fixed location to a scalar LLA or Cartesian quantity."""
    if isinstance(location, GeodeticLocation):
        return lla(location.latitude, location.longitude, location.height)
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


def earthloc(lon=None, lat=None, elevation=None, *, ellipsoid=None, location=None):
    """Create a fixed Earth location as a time-free Cartesian `~tellurion.PositionT`.

    Pass an LLA structured quantity as the first argument or ``location=``;
    ``ellipsoid`` defaults to ``"iers2010"`` and may be ``"wgs84"``. A Cartesian length
    3-vector, fixed PositionT, or Astropy EarthLocation may be passed instead;
    its Earth-fixed Cartesian coordinates are preserved. No frame or datum
    transformation is performed.

    The legacy form ``earthloc(lon, lat, elevation=...)`` accepts angles
    and uses the same default ellipsoid. Its elevation defaults
    to zero ellipsoidal height; ``elevation="Lookup"`` explicitly requests
    the online terrain-elevation service. A lookup is not a conversion from
    terrain elevation to ellipsoidal height.
    """
    if location is not None:
        if lon is not None or lat is not None:
            raise ValueError("location cannot be combined with lon or lat")
        lon = location
    if lat is not None:
        longitude, latitude = coord.Angle(lon), coord.Angle(lat)
        if elevation is None:
            elevation = 0 * u.m
        if isinstance(elevation, str) and elevation.casefold() == "lookup":
            elevation = geonames.elev(latitude.degree, longitude.degree)
            if elevation is None:
                raise RuntimeError("terrain elevation lookup failed")
            elevation = elevation * u.m
        coordinates = lla(latitude, longitude, elevation)
    else:
        if elevation is not None:
            raise ValueError("elevation requires longitude and latitude")
        coordinates = _location_coordinates(lon)
    if coordinates.dtype.names is not None:
        if ellipsoid is None:
            ellipsoid = DEFAULT_EARTH_ELLIPSOID
        xyz = geodetic_to_earth_fixed(coordinates, ellipsoid=ellipsoid)
    else:
        if ellipsoid is not None:
            raise ValueError("ellipsoid applies only to geodetic coordinates")
        xyz = coordinates
    xyz = _location_coordinates(xyz)
    descriptor = lon.frame if isinstance(lon, PositionT) and lon.frame else _EARTH_FIXED
    return PositionT(time=None, cartesian=xyz, frame=descriptor)

nullisland = earthloc(0*u.deg, 0*u.deg, 0*u.m)
