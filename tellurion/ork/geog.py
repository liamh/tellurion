"""Ground-station geometry with Orekit: sidereal time, station states,
and conversions between states and azimuth/elevation/range observations.
"""

from functools import lru_cache

import astropy.coordinates as coord
import astropy.units as u
import numpy as np

from tellurion.ork import ensure_orekit_initialized

ensure_orekit_initialized()

from org.hipparchus.geometry.euclidean.threed import Vector3D
from org.orekit.bodies import GeodeticPoint
from org.orekit.forces.gravity.potential import GravityFieldFactory
from org.orekit.frames import FramesFactory, TopocentricFrame
from org.orekit.models.earth import Geoid, ReferenceEllipsoid
from org.orekit.time import AbsoluteDate
from org.orekit.utils import IERSConventions, PVCoordinates

import tellurion.astro.time as atime
from tellurion.astro import quantity_utils as quant, units
from tellurion.core import obs
from tellurion.core.frame import FrameDescriptor
from tellurion.core.geodetic import (
    DEFAULT_EARTH_MODEL, EARTH_MODELS, normalize_earth_model,
)
from tellurion.core.geog import _require_station
from tellurion.core.posvel import PositionT
from tellurion.ork import convert, force, frame


_GEOID_MAX_DEGREE = 360


@lru_cache(maxsize=1)
def _geoid_field():
    """The highest-degree normalized gravity field in the Orekit data."""
    low, high = 2, _GEOID_MAX_DEGREE
    while low < high:
        middle = (low + high + 1) // 2
        try:
            GravityFieldFactory.getNormalizedProvider(middle, middle)
            low = middle
        except Exception:
            high = middle - 1
    return GravityFieldFactory.getNormalizedProvider(low, low)


@lru_cache(maxsize=None)
def _geoid(earth_model):
    itrf = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
    ellipsoid = (ReferenceEllipsoid.getWgs84(itrf) if earth_model == "wgs84"
                 else ReferenceEllipsoid.getIers2010(itrf))
    return Geoid(_geoid_field(), ellipsoid)


def geoid_height(coordinates, *, earth_model=DEFAULT_EARTH_MODEL):
    """Height of the geoid above the ``earth_model`` ellipsoid.

    ``coordinates`` is an LLA quantity from `~tellurion.lla`; only latitude
    and longitude are used, and any shape is accepted. Returns the geoid
    undulation N as a length Quantity of the same shape, so that ellipsoidal
    height h and orthometric height H (above the geoid, "above sea level")
    are related by ``h = H + N``. ``earth_model`` is ``"iers2010"``
    (default) or ``"wgs84"``.

    The geoid is computed with Orekit from the highest-degree gravity field
    in the Orekit data (EIGEN-6S to degree 240 in the standard data set),
    tide-free, at J2000. It agrees with EGM96 to about 1 m, which is also
    the typical offset between national sea-level datums and a global geoid.
    """
    if (not isinstance(coordinates, u.Quantity) or coordinates.dtype.names is None
            or set(coordinates.dtype.names) != {"latitude", "longitude", "altitude"}):
        raise ValueError("coordinates must be an LLA structured quantity")
    geoid = _geoid(normalize_earth_model(earth_model))
    latitude = np.asarray(coordinates["latitude"].to_value(u.rad), dtype=float)
    longitude = np.asarray(coordinates["longitude"].to_value(u.rad), dtype=float)
    undulation = np.vectorize(
        lambda lat, lon: geoid.getUndulation(float(lat), float(lon),
                                             AbsoluteDate.J2000_EPOCH),
        otypes=[float],
    )(latitude, longitude)
    return undulation * u.m


def _earth_model_of(earth):
    """The Earth model name of a resolved Orekit Earth ellipsoid."""
    shape = (earth.getEquatorialRadius(), earth.getFlattening())
    for name, parameters in EARTH_MODELS.items():
        if np.allclose(shape, parameters, rtol=0, atol=1e-12):
            return name
    raise ValueError("unrecognized Earth ellipsoid")


def _celestial_descriptor(celestial_frame):
    for axes, orekit_frame in (("EME2000", FramesFactory.getEME2000()),
                               ("GCRF", FramesFactory.getGCRF())):
        if celestial_frame.equals(orekit_frame):
            return FrameDescriptor("Earth", axes)
    return None


def siderealtime(time=None, station=None, forceenv=force.deffe):
    """The Greenwich or local sidereal time(s).

    Default ``time`` is the current time. Without a `~tellurion.Station`
    the result is Greenwich mean sidereal time; with one, it is the local
    mean sidereal time at the station: Greenwich sidereal time plus the
    station's east longitude.
    """
    # Why Orekit's GMST rather than Astropy's Time.sidereal_time: the two agree
    # (to ~1e-4 arcsec) only where both have measured Earth orientation data.
    # Sidereal time depends on UT1, and each library has its own UT1 source:
    # Orekit uses the EOP files bundled with Tellurion; Astropy downloads IERS
    # tables at run time (iers.conf.auto_download). For recent dates the two
    # use different prediction releases (0.32 arcsec apart on 2026-12-23), and
    # beyond the tables Orekit assumes UT1-UTC = 0 while Astropy holds the last
    # prediction (4.8 arcsec apart in 2028). Station positions, visibility, ITRF
    # transforms and geodetic conversions all use Orekit's EOP, so sidereal time
    # must too, or it would disagree with how the rest of Tellurion rotates the
    # Earth (up to ~150 m at the equator). Astropy would also add network access
    # at run time. Using Astropy with Orekit's UT1 (Time.delta_ut1_utc) would be
    # consistent, but still needs the JVM.
    forceenv = force._view_environment(forceenv)
    if not time:
        time = atime.abstime(0)

    def gst(time):
        if time.isscalar:
            vs = forceenv.gmst.value(convert._abstime_to_okad(time))
        else:
            vs = [gst(tm) for tm in time]
        return coord.Longitude(vs, u.radian).to(u.deg)

    if station is None:
        return gst(time)
    longitude = _geodetic_point(station, forceenv.earth).getLongitude() * u.rad
    return coord.Longitude(gst(time) + longitude)


def _geodetic_point(station, earth):
    """The station's Orekit GeodeticPoint on the given Earth ellipsoid.

    An orthometric height is converted to ellipsoidal height on the same
    Earth model as ``earth``.
    """
    location = _require_station(station).location
    if isinstance(location, coord.EarthLocation):
        xyz = [q.to_value(u.m) for q in location.to_geocentric()]
        return earth.transform(Vector3D(*xyz), earth.getBodyFrame(),
                               AbsoluteDate.ARBITRARY_EPOCH)
    altitude = float(location["altitude"].to_value(u.m))
    if station.height == "orthometric":
        altitude += float(geoid_height(location, earth_model=_earth_model_of(earth))
                          .to_value(u.m))
    return GeodeticPoint(float(location["latitude"].to_value(u.rad)),
                         float(location["longitude"].to_value(u.rad)),
                         altitude)


def _topoframe(station, forceenv=force.deffe):
    forceenv = force._view_environment(forceenv)
    return TopocentricFrame(forceenv.earth, _geodetic_point(station, forceenv.earth),
                            station.name)


def site_state(station, times, unitlookup=units.prefunits, forceenv=force.deffe):
    """Return the station's position and velocity at the specified times.

    The `~tellurion.PositionVelocityT` is expressed in the environment's
    celestial frame; its velocity is the station's inertial velocity due to
    Earth rotation. The result is named after the station. ``unitlookup``
    selects output position and velocity units.
    """
    forceenv = force._view_environment(forceenv)
    tf = _topoframe(station, forceenv)
    ret = convert._pvt_from_coordinates(tf, times, forceenv.celestial_frame)
    ret.cartesian = quant.change_units(ret.cartesian, unitlookup)
    ret.frame = _celestial_descriptor(forceenv.celestial_frame)
    ret.name = station.name
    return ret


def observation_to_position(observation, unitlookup=units.prefunits, forceenv=force.deffe):
    """Convert azimuth, elevation and range observations to positions.

    The result is a scalar or series `~tellurion.PositionT` in the
    environment's celestial frame. Range is required. Observations must
    have a scalar epoch or a one-dimensional series of matching epochs;
    scalar angles and range may be broadcast across a series. Any range
    rate is not used: it does not determine the full velocity.
    """
    forceenv = force._view_environment(forceenv)
    tf = _topoframe(observation.station, forceenv)
    aerork = quant.change_units(observation.obs, units.orkunits)
    if "range" not in aerork.dtype.names:
        raise ValueError("range is required to compute a position")
    if not {"azim", "elev"}.issubset(aerork.dtype.names):
        raise ValueError("azimuth and elevation are required to compute a position")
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


def state_to_observation(state, station, forceenv=force.deffe):
    """Find geometric azimuth, elevation, range and optional range rate.

    A declared frame is resolved by Orekit. An untagged position is assumed
    to use the environment's celestial frame, for backward compatibility.
    Azimuth is clockwise from north and elevation is above the local horizon.
    A position-velocity input adds ``rangerate``, positive for increasing
    range; observer motion and Earth rotation are included.
    """
    _require_station(station)
    forceenv = force._view_environment(forceenv)
    tf = _topoframe(station, forceenv)
    cf = (frame.resolve_orekit_frame(state.frame) if state.frame is not None
          else forceenv.celestial_frame)

    def aer(postime):
        if postime.isscalar:
            pt = Vector3D(postime.position_vector.to_value(u.m).tolist())
            oktime = convert._abstime_to_okad(postime.time)
            azm = tf.getAzimuth(pt, cf, oktime)
            elv = tf.getElevation(pt, cf, oktime)
            rng = tf.getRange(pt, cf, oktime)
            if not postime.has_velocity:
                return [azm, elv, rng]
            if rng == 0:
                raise ValueError("range rate is undefined at zero range")
            vel = Vector3D(*postime.velocity_vector.to_value(u.m / u.s))
            local = cf.getTransformTo(tf, oktime).transformPVCoordinates(
                PVCoordinates(pt, vel)
            )
            rate = Vector3D.dotProduct(local.getPosition(), local.getVelocity()) / rng
            return [azm, elv, rng, rate]
        else:
            return [aer(pt) for pt in postime]

    data = np.array(aer(state))
    if data.ndim == 1:
        azm = coord.Angle(data[0], u.radian)
        elv = coord.Angle(data[1], u.radian)
        rng = data[2] * u.m
    else:
        azm = coord.Angle(data[:, 0], u.radian)
        elv = coord.Angle(data[:, 1], u.radian)
        rng = data[:, 2] * u.m
    rangerate = (data[..., 3] * u.m / u.s) if state.has_velocity else None
    return obs.azelrange(azm, elv, rng, station, state.time, rangerate=rangerate)
