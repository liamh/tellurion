"""
Find lat, lon, elev of places by name; see
https://gitlab.com/-/snippets/3743091 for info on how to get a
geonames id.
 from astrodynamics import geonames
 utspaceeng = geonames.location('speedway parking garage')
"""

import os

import geocoder
import requests

#: Seconds to wait for the elevation service
_TIMEOUT = 30

userid = ""


def gnuserid():
    """The Geonames userid, which is necessary to use the Geonames
    placename server and obtained by going to
    https://www.geonames.org/manageaccount and enabling API use with
    box at bottom. Set environment variable in shell export GEONAMES_USERID=xxxx.
    """
    global userid
    if userid is None or userid == "":
        userid = os.getenv("GEONAMES_USERID")
    if userid is None or userid == "":
        userid = input("Enter your geonames userid: ")
        print(f"Avoid prompting with `export GEONAMES_USERID={userid}` from shell")
    return userid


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
