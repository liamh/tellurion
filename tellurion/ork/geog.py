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
from org.orekit.frames import FramesFactory, TopocentricFrame
from org.orekit.time import AbsoluteDate

import tellurion.astro.time as atime
from tellurion.astro import quantity_utils as quant, units
from tellurion.core import obs
from tellurion.core.frame import FrameDescriptor
from tellurion.core.geog import EarthLocationInput, GeodeticLocation
from tellurion.core.posvel import PositionT
from tellurion.ork import convert, force, frame


def _celestial_descriptor(celestial_frame):
    for axes, orekit_frame in (("EME2000", FramesFactory.getEME2000()),
                               ("GCRF", FramesFactory.getGCRF())):
        if celestial_frame.equals(orekit_frame):
            return FrameDescriptor("Earth", axes)
    return None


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
    """Return the Earth site's position and velocity at the specified times.

    The `~tellurion.PositionVelocityT` is expressed in the environment's
    celestial frame; its velocity is the Earth-fixed site's inertial
    velocity. ``unitlookup`` selects output position and velocity units.
    """
    forceenv = force._view_environment(forceenv)
    tf = _topoframe(loc, name, forceenv)
    ret = convert._pvt_from_coordinates(tf, times, forceenv.celestial_frame)
    ret.cartesian = quant.change_units(ret.cartesian, unitlookup)
    ret.frame = _celestial_descriptor(forceenv.celestial_frame)
    if name:
        ret.name = name
    return ret


def eciaer(observation, name="", unitlookup=units.prefunits, forceenv=force.deffe):
    """Convert azimuth, elevation and range observations to positions.

    The result is a scalar or series `~tellurion.PositionT` in the
    environment's celestial frame. Range is required. Observations must
    have a scalar epoch or a one-dimensional series of matching epochs;
    scalar angles and range may be broadcast across a series.
    """
    forceenv = force._view_environment(forceenv)
    tf = _topoframe(observation.loc, name, forceenv)
    aerork = quant.change_units(observation.obs, units.orkunits)
    if "range" not in aerork.dtype.names:
        raise ValueError("range is required to compute a position")
    azimuth, elevation, distance = np.broadcast_arrays(
        aerork["azim"].to_value(u.rad), aerork["elev"].to_value(u.rad),
        aerork["range"].to_value(u.m),
    )
    shape = () if observation.time.isscalar else observation.time.shape
    if len(shape) > 1 or (shape and shape[0] == 0):
        raise ValueError("observation times must be scalar or a nonempty one-dimensional series")
    try:
        azimuth, elevation, distance = (
            np.broadcast_to(value, shape) for value in (azimuth, elevation, distance)
        )
    except ValueError as exc:
        raise ValueError("observation values must match the observation times") from exc

    def position(az, el, rng, time):
        horizontal = rng * np.cos(el)
        local = Vector3D(float(horizontal * np.sin(az)),
                         float(horizontal * np.cos(az)), float(rng * np.sin(el)))
        transform = tf.getTransformTo(forceenv.celestial_frame,
                                      convert._abstime_to_okad(time))
        return np.array(transform.transformPosition(local).toArray())

    if observation.time.isscalar:
        xyz = position(azimuth, elevation, distance, observation.time)
    else:
        xyz = np.array([position(az, el, rng, time) for az, el, rng, time in
                        zip(azimuth, elevation, distance, observation.time)])
    return PositionT(time=observation.time,
                     cartesian=quant.change_units(xyz * u.m, unitlookup),
                     frame=_celestial_descriptor(forceenv.celestial_frame))


def aereci(postime, location, forceenv=force.deffe):
    """Find azimuth, elevation and range of a position from an Earth location.

    A declared frame is resolved by Orekit. An untagged position is assumed
    to use the environment's celestial frame, for backward compatibility.
    Azimuth is clockwise from north and elevation is above the local horizon.
    """
    forceenv = force._view_environment(forceenv)
    tf = _topoframe(location, "local frame", forceenv)
    cf = (frame.resolve_orekit_frame(postime.frame) if postime.frame is not None
          else forceenv.celestial_frame)

    def aer(postime):
        if postime.isscalar:
            pt = Vector3D(postime.position_vector.to_value(u.m).tolist())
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
