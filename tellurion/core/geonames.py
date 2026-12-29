"""
Find lat, lon, elev of places by name; see
https://gitlab.com/-/snippets/3743091 for info on how to get a
geonames id.
 from astrodynamics import geonames
 utspaceeng = geonames.location('speedway parking garage')
"""

import warnings

import geocoder
import requests

from tellurion.core import _credentials

#: Seconds to wait for the elevation service
_TIMEOUT = 30

#: Deprecated: set ``GEONAMES_USERID`` or call ``tell.set_credentials`` instead
userid = ""


def gnuserid():
    """The GeoNames userid, needed for the GeoNames place-name service.

    Get one by creating an account at https://www.geonames.org/login and
    enabling web services at https://www.geonames.org/manageaccount. It
    comes from a `~tellurion.credentials` context,
    `~tellurion.set_credentials`, the ``GEONAMES_USERID`` environment
    variable, or a prompt in an interactive session, in that order;
    otherwise `~tellurion.CredentialsError` is raised.

    Setting this module's ``userid`` still works, but is deprecated.
    """
    if userid:
        warnings.warn(
            "setting tellurion.core.geonames.userid is deprecated: set "
            'GEONAMES_USERID, or call tell.set_credentials("geonames", userid=...)',
            DeprecationWarning,
            stacklevel=2,
        )
        return userid
    return _credentials.lookup("geonames")["userid"]


def location(place):
    """Find the location in Geonames from the name."""
    try:
        resp = geocoder.geonames(place, key=gnuserid())
        props = resp.geojson["features"][0]["properties"]
        lat = float(props["lat"])
        lon = float(props["lng"])
        return [
            lat,
            lon,
            elev(lat, lon),
            props["address"],
            props["state"],
            props["country"],
        ]
    except (requests.RequestException, KeyError, IndexError, TypeError, ValueError):
        # No match, or the service failed or returned something unexpected
        return None


def elev(lat, lon):
    """Find the elevation from the latitude and longitude from opentopodata.org."""
    try:
        r = requests.get(
            "https://api.opentopodata.org/v1/aster30m",
            params={"locations": f"{lat},{lon}"},
            timeout=_TIMEOUT,
        )
        data = r.json()
        return data["results"][0]["elevation"]
    except (requests.RequestException, KeyError, IndexError, TypeError, ValueError):
        # The service failed, timed out or returned something unexpected
        return None
