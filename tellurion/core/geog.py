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


@dataclass(frozen=True)
class EarthLocationInput:
    """Astropy EarthLocation and its interpretation by Orekit.

    ``cartesian`` preserves Earth-fixed Cartesian coordinates. ``geodetic``
    preserves the latitude, longitude and height from Astropy's ellipsoid.
    """

    location: coord.EarthLocation
    conversion: str = "cartesian"

    def __post_init__(self):
        if not isinstance(self.location, coord.EarthLocation) or not self.location.isscalar:
            raise ValueError("location must be a scalar Astropy EarthLocation")
        if self.conversion not in ("cartesian", "geodetic"):
            raise ValueError("conversion must be 'cartesian' or 'geodetic'")
        xyz = np.array([q.to_value(u.m) for q in self.location.to_geocentric()])
        if not np.all(np.isfinite(xyz)) or not np.any(xyz):
            raise ValueError("EarthLocation must have finite, nonzero Cartesian coordinates")


def observer_location(location, name="Unnamed", minimum_elevation=coord.Angle(10.0, u.deg)):
    """Define an observer's location; location is an
    `astropy.coordinates.earth.EarthLocation`, `GeodeticLocation`, or
    `EarthLocationInput`. The `minimum_elevation` is used for visibility
    calculation; if a number is specified, angle preferred units
    `prefunits['angle']` are assumed.
    """
    if type(minimum_elevation) is coord.Angle:
        me = minimum_elevation
    else:
        me = coord.Angle(minimum_elevation, units.prefunits["angle"])
    return {"location": location, "name": name, "minelev": me}

# List of sites: astropy.coordinates.EarthLocation.get_site_names()

def earthloc(lon, lat, elevation=None):
    """Make an earth location; if elev=None (default), look it up."""
    longi = coord.Angle(lon)
    latit = coord.Angle(lat)
    if elevation is None:
        try:
            elevation = geonames.elev(latit.value, longi.value)*u.m
        except:
            elevation = 0.0*u.m
    return coord.EarthLocation.from_geodetic(lon=longi, lat=latit, height=elevation.si)

nullisland = earthloc(0*u.deg, 0*u.deg, 0*u.m)
