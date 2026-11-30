"""Computation of GeodeticPoint and ECI computation of site vectors
and angles & range observation. These definitions are not necessary as
AstroPy does the same computation (see ../geog.py), unless the
specific earth frame used for Orekit is needed to high accuracy.

"""

import astropy.coordinates as coord
import astropy.units as u
import numpy as np

from tellurion.ork import ensure_orekit_initialized

ensure_orekit_initialized()

from org.hipparchus.geometry.euclidean.threed import Vector3D
from org.orekit.bodies import GeodeticPoint
from org.orekit.frames import TopocentricFrame
from org.orekit.time import AbsoluteDate

import tellurion.astro.time as atime
from tellurion.astro import quantity_utils as quant, units
from tellurion.core import obs
from tellurion.core.geog import EarthLocationInput, GeodeticLocation
from tellurion.ork import convert, force


def siderealtime(time=None, location=None, forceenv=force.deffe):
    """The Greenwich or local sidereal time(s). Default `time` is the
    current time, default `location` is the prime meridian (i.e.,
    Greenwich sidereal time).
    """
    forceenv = force._view_environment(forceenv)
    if not time:
        time = atime.abstime(0)

    def gst(time):
        if time.isscalar:
            vs = forceenv.gmst.value(convert._abstime_to_okad(time))
        else:
            vs = [gst(tm) for tm in time]
        return coord.Longitude(vs, u.radian).to(u.deg)

    if location is None:
        return gst(time)
    longitude = geodpt(location, forceenv.earth).getLongitude() * u.rad
    return coord.Longitude(gst(time) - longitude)


def geodpt(location, earth=None):
    """Resolve a location using the selected Orekit Earth ellipsoid."""
    if earth is None:
        earth = force._view_environment(force.deffe).earth
    if isinstance(location, GeodeticLocation):
        return GeodeticPoint(float(location.latitude.radian),
                             float(location.longitude.radian),
                             float(location.height.to_value(u.m)))
    if isinstance(location, coord.EarthLocation):
        location = EarthLocationInput(location)
    if not isinstance(location, EarthLocationInput):
        raise TypeError("location must be an EarthLocation, EarthLocationInput or GeodeticLocation")
    if location.conversion == "geodetic":
        geod = location.location.geodetic
        return GeodeticPoint(float(geod.lat.radian), float(geod.lon.radian),
                             float(geod.height.to_value(u.m)))
    coordinates = location.location.to_geocentric()
    xyz = [float(component.to_value(u.m)) for component in coordinates]
    return earth.transform(Vector3D(*xyz), earth.getBodyFrame(), AbsoluteDate.ARBITRARY_EPOCH)


def _topoframe(loc, name="", forceenv=force.deffe):
    forceenv = force._view_environment(forceenv)
    return TopocentricFrame(forceenv.earth, geodpt(loc, forceenv.earth), name)


def sitevec(
    loc, times, name="sitevec", unitlookup=units.prefunits, forceenv=force.deffe
):
    """The site vector for an earth location at the specified times."""
    forceenv = force._view_environment(forceenv)
    tf = _topoframe(loc, name, forceenv)
    ret = convert._pvt_from_coordinates(tf, times, forceenv.celestial_frame)
    if name:
        ret.name = name
    return ret


def eciaer(observation, name="", unitlookup=units.prefunits, forceenv=force.deffe):
    """Find the ECI position and time of the az-el-range observations
    made from the location. If observation is a Time or multiple
    times, find the site vector(s). Uses Orekit.
    """
    forceenv = force._view_environment(forceenv)
    tf = _topoframe(observation.loc, name, forceenv)
    aerork = quant.change_units(observation.obs, units.orkunits)
    tf = TopocentricFrame(
        forceenv.earth,
        tf.pointAtDistance(
            float(aerork["azim"].value),
            float(aerork["elev"].value),
            float(aerork["range"].value),
        ),
        name,
    )
    tspvc = tf.getPVCoordinates(
        convert._abstime_to_okad(observation.time), forceenv.celestial_frame
    )
    pvt = convert._pvt(tspvc)
    return pvt.position


def aereci(postime, location, forceenv=force.deffe):
    """The EarthObservation (az-el-range) for a PositionT from an observer location"""
    forceenv = force._view_environment(forceenv)
    tf = _topoframe(location, "local frame", forceenv)
    cf = forceenv.celestial_frame

    def aer(postime):
        if postime.isscalar:
            pt = Vector3D(postime.cartesian.value.tolist())
            oktime = convert._abstime_to_okad(postime.time)
            azm = tf.getAzimuth(pt, cf, oktime)
            elv = tf.getElevation(pt, cf, oktime)
            rng = tf.getRange(pt, cf, oktime)
            return [azm, elv, rng]
        else:
            return [aer(pt) for pt in postime]

    data = np.array(aer(postime))
    if data.ndim == 1:
        azm = coord.Angle(data[0], u.radian)
        elv = coord.Angle(data[1], u.radian)
        rng = data[2] * u.m
    else:
        azm = coord.Angle(data[:, 0], u.radian)
        elv = coord.Angle(data[:, 1], u.radian)
        rng = data[:, 2] * u.m
    return obs.azelrange(azm, elv, rng, location, postime.time)
