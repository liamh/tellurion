"""Ground-station geometry with Orekit: sidereal time, station states,
and conversions between states and azimuth/elevation/range observations.
"""

from __future__ import annotations

import sys
import warnings
from collections.abc import Mapping
from functools import cache, lru_cache
from pathlib import Path
from typing import Any

import astropy.coordinates as coord
import astropy.units as u
import numpy as np
from astropy.time import Time

import tellurion.astro.time as atime
from tellurion.astro import quantity_utils as quant, units
from tellurion.core.geodetic import (
    DEFAULT_EARTH_MODEL,
    EARTH_MODELS,
    normalize_earth_model,
)
from tellurion.core.geog import Station, _require_station
from tellurion.core.measurements import Measurements, _mask
from tellurion.core.posvel import PositionBase, PositionT
from tellurion.ork import convert, ensure_orekit_initialized, force, frame

ensure_orekit_initialized()

from org.hipparchus.geometry.euclidean.threed import Vector3D
from org.orekit.bodies import GeodeticPoint, OneAxisEllipsoid
from org.orekit.errors import OrekitException
from org.orekit.forces.gravity.potential import GravityFieldFactory
from org.orekit.frames import FramesFactory, TopocentricFrame
from org.orekit.models.earth import Geoid, ReferenceEllipsoid
from org.orekit.time import AbsoluteDate, TimeScalesFactory
from org.orekit.utils import IERSConventions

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
        except OrekitException:
            high = middle - 1
    return GravityFieldFactory.getNormalizedProvider(low, low)


@cache
def _geoid(earth_model):
    itrf = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
    ellipsoid = (
        ReferenceEllipsoid.getWgs84(itrf)
        if earth_model == "wgs84"
        else ReferenceEllipsoid.getIers2010(itrf)
    )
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
    if (
        not isinstance(coordinates, u.Quantity)
        or coordinates.dtype.names is None
        or set(coordinates.dtype.names) != {"latitude", "longitude", "altitude"}
    ):
        raise ValueError("coordinates must be an LLA structured quantity")
    geoid = _geoid(normalize_earth_model(earth_model))
    latitude = np.asarray(coordinates["latitude"].to_value(u.rad), dtype=float)
    longitude = np.asarray(coordinates["longitude"].to_value(u.rad), dtype=float)
    undulation = np.vectorize(
        lambda lat, lon: geoid.getUndulation(
            float(lat), float(lon), AbsoluteDate.J2000_EPOCH
        ),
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


# The tellurion package, for warnings that point at the caller's code
_PACKAGE = str(Path(__file__).parent.parent)  # as code objects name their files


def _outside_stacklevel():
    """The ``stacklevel`` of the first caller outside Tellurion, for a warning
    raised by the function that calls this.
    """
    level, caller = 1, sys._getframe(1)
    while caller is not None and caller.f_code.co_filename.startswith(_PACKAGE):
        caller = caller.f_back
        level += 1
    return level


@cache
def _eop_history():
    """Orekit's Earth orientation history, the one sidereal time uses, with
    the times it covers.
    """
    history = TimeScalesFactory.getUT1(IERSConventions.IERS_2010, True).getEOPHistory()
    start = convert._abstime_from_okad(history.getStartDate())
    end = convert._abstime_from_okad(history.getEndDate())
    return history, start, end


def _ut1_utc(time):
    if not isinstance(time, Time):
        time = atime.abstime(time)
    history, start, end = _eop_history()
    times = [time] if time.isscalar else time
    values = np.array(
        [history.getUT1MinusUTC(convert._abstime_to_okad(t)) for t in times]
    )
    outside = int(np.count_nonzero((time < start) | (time > end)))
    if outside:
        warnings.warn(
            f"{'the time is' if time.isscalar else f'{outside} of the times are'} "
            f"outside Orekit's Earth orientation data ({start.isot[:10]} to "
            f"{end.isot[:10]}), where UT1 - UTC is taken as 0: UT1 may be off by "
            "up to 0.9 s, and sidereal time by up to 14 arcsec. Newer Orekit "
            "data extends the tables (see the Orekit data section of the "
            "installation guide).",
            stacklevel=_outside_stacklevel(),
        )
    return (values[0] if time.isscalar else values) * u.s


def ut1_utc(time):
    """UT1 - UTC from the Earth orientation data Tellurion uses.

    UT1 follows the Earth's irregular rotation, and is the time that sets
    sidereal time and the Earth-fixed frames. This is the value Tellurion
    uses for them, from the Earth orientation data bundled for Orekit, not
    from the IERS tables Astropy downloads for ``Time.ut1``: those use
    other predictions, so they differ slightly from Tellurion's for recent
    and future dates. To make Astropy agree with Tellurion, use `with_ut1`.

    Parameters
    ----------
    time : `~astropy.time.Time`
        A time or times, in any scale; anything `~tellurion.abstime` accepts.

    Returns
    -------
    `~astropy.units.Quantity`
        UT1 - UTC in seconds, a scalar or one per time.

    Warns
    -----
    UserWarning
        If a time is outside the Earth orientation data (from 1973 to about a
        year after the Orekit data was taken), where Orekit takes UT1 - UTC
        as 0. UT1 may then be off by up to 0.9 s.
    """
    return _ut1_utc(time)


def with_ut1(time):
    """A copy of ``time`` whose UT1 agrees with Tellurion's.

    The copy has ``delta_ut1_utc`` set from `ut1_utc`, so Astropy's
    ``Time.ut1`` and ``Time.sidereal_time`` use the Earth orientation data
    Tellurion uses, with no download, and agree with
    `~tellurion.siderealtime`. ``time`` itself isn't changed.

    Parameters
    ----------
    time : `~astropy.time.Time`
        A time or times, in any scale.

    Returns
    -------
    `~astropy.time.Time`
        The copy, in the same scale.

    Warns
    -----
    UserWarning
        If a time is outside the Earth orientation data, as for `ut1_utc`.

    Examples
    --------
    >>> import tellurion as tell
    >>> t = tell.with_ut1(tell.abstime("2025-01-01T00:00:00"))
    >>> gmst = t.sidereal_time("mean", "greenwich")  # agrees with tell.siderealtime(t)
    """
    copy = time.copy() if isinstance(time, Time) else atime.abstime(time)
    copy.delta_ut1_utc = _ut1_utc(copy).to_value(u.s)
    return copy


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
        return earth.transform(
            Vector3D(*xyz), earth.getBodyFrame(), AbsoluteDate.ARBITRARY_EPOCH
        )
    altitude = float(location["altitude"].to_value(u.m))
    if station.height == "orthometric":
        altitude += float(
            geoid_height(location, earth_model=_earth_model_of(earth)).to_value(u.m)
        )
    return GeodeticPoint(
        float(location["latitude"].to_value(u.rad)),
        float(location["longitude"].to_value(u.rad)),
        altitude,
    )


def _topoframe(station, forceenv=force.deffe):
    forceenv = force._view_environment(forceenv)
    return TopocentricFrame(
        forceenv.earth, _geodetic_point(station, forceenv.earth), station.name
    )


@cache
def _earth_ellipsoid(earth_model):
    """The Earth's ellipsoid on a named model, in the ITRF, as a force
    environment with that model builds it.
    """
    radius, flattening = EARTH_MODELS[normalize_earth_model(earth_model)]
    return OneAxisEllipsoid(
        radius, flattening, FramesFactory.getITRF(IERSConventions.IERS_2010, True)
    )


def _topoframe_on(station, earth_model):
    """The station's Orekit topocentric frame on a named Earth model: the
    frame `Station.frame_on` describes.
    """
    earth = _earth_ellipsoid(earth_model)
    return TopocentricFrame(earth, _geodetic_point(station, earth), station.name)


def _station_frame(station, forceenv):
    """The descriptor of the station's frame on a resolved force
    environment's Earth model.
    """
    return station.frame_on(_earth_model_of(forceenv.earth))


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
    ret.frame = frame.describe_orekit_frame(forceenv.celestial_frame)
    ret.name = station.name
    return ret


def observation_to_position(
    observation: Measurements,
    unitlookup: Mapping[str, Any] = units.prefunits,
    forceenv: force.ForceEnvironment | dict[str, Any] = force.deffe,
) -> PositionT:
    """Find a satellite's position from its azimuth, elevation and range.

    Parameters
    ----------
    observation : `~tellurion.od.Measurements`
        Sightings that each have azimuth, elevation and range, from one or more
        stations. Any range rate is ignored, since it doesn't determine the
        velocity, and so are uncertainties.
    unitlookup : dict, optional
        Units of the result, by default km; pass ``tell.siunits`` for meters.
    forceenv : `~tellurion.ForceEnvironment`, optional
        Supplies the result's celestial frame, and the Earth model that a station
        given in LLA is placed on.

    Returns
    -------
    `~tellurion.PositionT`
        A series with the position at each sighting, in the environment's
        celestial frame, EME2000 by default, and tagged with it.

    Raises
    ------
    ValueError
        If a sighting has no azimuth and elevation, or no range.

    See Also
    --------
    state_to_observation : The inverse.

    Examples
    --------
    >>> import astropy.units as u
    >>> import numpy as np
    >>> import tellurion as tell
    >>> station = tell.Station(
    ...     tell.lla(38.9 * u.deg, -77.0 * u.deg, 50 * u.m), "Washington"
    ... )
    >>> state = tell.sample_orbit("leo1").pvt()
    >>> look = tell.state_to_observation(state, station)
    >>> position = tell.observation_to_position(look)
    >>> bool(np.allclose(position.position_vector[0], state.position_vector))
    True
    """
    if not isinstance(observation, Measurements):
        raise TypeError(
            "observation must be od.Measurements, such as state_to_observation gives"
        )
    if not len(observation):
        raise ValueError("there are no sightings to compute a position from")
    forceenv = force._view_environment(forceenv)
    obs = observation.obs
    names = obs.dtype.names
    if "azim" not in names or np.any(_mask(obs["azim"])):
        raise ValueError("azimuth and elevation are required to compute a position")
    # From a sighting with both ranges, the one-way range
    distance = np.full(len(observation), np.nan) * u.km
    for name in ("twoway_range", "range"):
        if name in names:
            known = ~_mask(obs[name])
            distance[known] = getattr(obs[name], "unmasked", obs[name])[known]
    if np.any(np.isnan(distance)):
        raise ValueError("range is required to compute a position")
    obs = getattr(obs, "unmasked", obs)
    time = observation.time
    names = observation.station
    celestial = frame.describe_orekit_frame(forceenv.celestial_frame)
    cartesian = np.empty((len(observation), 3)) * u.m
    for name, station in observation.stations.items():
        rows = names == name
        if not np.any(rows):
            # Only a second station
            continue
        # In the station's frame, from azimuth, elevation and range, the
        # spherical coordinates of that frame; then to the celestial frame
        local = PositionT(
            time=time[rows],
            spherical=quant.make_quantity(
                {
                    "azim": obs["azim"][rows],
                    "elev": obs["elev"][rows],
                    "range": distance[rows],
                },
                {"azim": "angle", "elev": "angle", "range": "length"},
                False,
            ),
            frame=_station_frame(station, forceenv),
        )
        cartesian[rows] = frame._transform_between(
            local, _topoframe(station, forceenv), forceenv.celestial_frame, celestial
        ).position_vector
    return PositionT(
        time=time,
        cartesian=quant.change_units(cartesian, unitlookup),
        frame=celestial,
    )


def state_to_observation(
    state: PositionBase,
    station: Station,
    forceenv: force.ForceEnvironment | dict[str, Any] = force.deffe,
) -> Measurements:
    """Find a satellite's azimuth, elevation, range and range rate from a station.

    Parameters
    ----------
    state : `~tellurion.PositionVelocityT` or `~tellurion.PositionT`
        The satellite's state, or a series of them, in any supported frame. One
        without a frame descriptor is taken to be in the environment's celestial
        frame, EME2000 by default.
    station : `~tellurion.Station`
        The station.
    forceenv : `~tellurion.ForceEnvironment`, optional
        Supplies the Earth model that a station given in LLA is placed on.

    Returns
    -------
    `~tellurion.od.Measurements`
        One sighting for each state, in time order; a single state gives one
        sighting. ``obs`` has the fields ``azim``, clockwise from north,
        ``elev``, above the horizon, ``range`` and, if the state has a
        velocity, ``rangerate``, positive when the satellite is moving away.
        They are exact values, with no uncertainty.

    See Also
    --------
    observation_to_position : The inverse, for a position.
    tellurion.od.simulate : Measurements with light time and random errors.
    Station.frame : The station's frame, for transforming states to it.

    Notes
    -----
    The values are geometric: they don't include light time or refraction, and
    the elevation is negative for a satellite below the horizon. Range rate
    includes the station's motion with the rotating Earth.

    Examples
    --------
    >>> import astropy.units as u
    >>> import tellurion as tell
    >>> station = tell.Station(
    ...     tell.lla(38.9 * u.deg, -77.0 * u.deg, 50 * u.m), "Washington"
    ... )
    >>> state = tell.sample_orbit("leo1").pvt()
    >>> look = tell.state_to_observation(state, station)
    >>> print(look.obs.dtype.names)
    ('azim', 'elev', 'range', 'rangerate')
    """
    _require_station(station)
    forceenv = force._view_environment(forceenv)
    tf = _topoframe(station, forceenv)
    cf = (
        frame.resolve_orekit_frame(state.frame)
        if state.frame is not None
        else forceenv.celestial_frame
    )

    # The state in the station's frame, whose spherical coordinates are
    # azimuth, elevation and range, and with velocity their rates
    local = frame._transform_between(
        state, cf, tf, _station_frame(station, forceenv)
    ).spherical
    rng = local["range"]
    rangerate = None
    if state.has_velocity:
        if np.any(rng == 0):
            raise ValueError("range rate is undefined at zero range")
        rangerate = local["range_r"]
    azm, elv = coord.Angle(local["azim"]), coord.Angle(local["elev"])
    return Measurements(
        state.time, station, azim=azm, elev=elv, range=rng, rangerate=rangerate
    )
