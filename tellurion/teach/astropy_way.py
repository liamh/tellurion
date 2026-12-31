"""The Astropy way: Astropy's own versions of calculations Tellurion does
with Orekit.

Tellurion computes everything that depends on the Earth's orientation,
ephemerides and frames with Orekit, and uses Astropy for times, quantities
and tables. But Astropy can do some of the same calculations itself, such as
``Time.sidereal_time`` and ``EarthLocation.get_gcrs_posvel``, with its own
data and models, and gets slightly different answers. Each function here
mirrors a Tellurion function, computed the Astropy way:

- with ``bridged=False``, the default, as Astropy does it by itself, with its
  own Earth orientation tables (which it downloads when they're out of date)
  and its own conventions;
- with ``bridged=True``, with Astropy given what Orekit uses: Orekit's Earth
  orientation data, through `orekit_iers`, and Tellurion's station positions.
  The results then agree with Tellurion's closely, showing which differences
  are only data and conventions.

Importing this module doesn't start Java; the bridged functions do.
"""

import contextlib
import functools

import astropy.units as u
import numpy as np
from astropy.coordinates import (
    GCRS,
    ITRS,
    TEME,
    AltAz,
    CartesianDifferential,
    CartesianRepresentation,
    EarthLocation,
    Longitude,
)
from astropy.table import QTable
from astropy.time import Time
from astropy.utils import iers

__all__ = [
    "body_position",
    "leap_seconds",
    "orekit_body_position",
    "orekit_earth_orientation",
    "orekit_iers",
    "siderealtime",
    "site_state",
    "state_to_observation",
    "station_location",
    "topocentric_radec",
    "transform_teme",
]

#: Beyond Orekit's Earth orientation data, Orekit takes every value as 0;
#: the table ends in rows of zeros, so that Astropy does too
_PAD_MJD = 1e-5


@functools.cache
def orekit_earth_orientation():
    """Orekit's Earth orientation data, as an Astropy IERS table.

    The table has Orekit's daily UT1 - UTC, polar motion and celestial pole
    offsets, from the data bundled with Tellurion. Set it as Astropy's with
    `orekit_iers`. Before and after Orekit's data, its values are 0, as
    Orekit takes them.

    Returns
    -------
    `astropy.utils.iers.IERS`
        With columns ``MJD``, ``UT1_UTC``, ``PM_x``, ``PM_y``, ``dX_2000A``
        and ``dY_2000A``.
    """
    from tellurion.ork import ensure_orekit_initialized  # noqa: PLC0415

    ensure_orekit_initialized()
    from tellurion.ork.geog import _eop_history  # noqa: PLC0415

    history, _, _ = _eop_history()
    arcsec = (1 * u.rad).to_value(u.arcsec)
    rows = np.array(
        [
            [
                entry.getMjd(),
                entry.getUT1MinusUTC(),
                entry.getX() * arcsec,
                entry.getY() * arcsec,
                entry.getDx() * arcsec,
                entry.getDy() * arcsec,
            ]
            for entry in history.getEntries()
        ]
    )
    first, last = rows[0, 0], rows[-1, 0]
    zeros = np.zeros((2, rows.shape[1]))
    before, after = zeros.copy(), zeros.copy()
    before[:, 0] = [0, first - _PAD_MJD]
    after[:, 0] = [last + _PAD_MJD, 200000]
    rows = np.vstack([before, rows, after])
    return iers.IERS(
        QTable(
            {
                "MJD": rows[:, 0] * u.d,
                "UT1_UTC": rows[:, 1] * u.s,
                "PM_x": rows[:, 2] * u.arcsec,
                "PM_y": rows[:, 3] * u.arcsec,
                "dX_2000A": rows[:, 4] * u.arcsec,
                "dY_2000A": rows[:, 5] * u.arcsec,
            }
        )
    )


@contextlib.contextmanager
def orekit_iers():
    """Make Astropy use Orekit's Earth orientation data, within a ``with``.

    Inside, Astropy's UT1, sidereal time and Earth-fixed frames use the same
    UT1 - UTC, polar motion and celestial pole offsets as Tellurion. Astropy
    interpolates the daily values linearly, and Orekit with a cubic, so
    between days they differ slightly.

    A `~astropy.time.Time` keeps the UT1 - UTC it first used, so use times
    made inside, or copies, for calculations inside.

    Examples
    --------
    >>> import tellurion.teach.astropy_way as astropy_way
    >>> with astropy_way.orekit_iers():  # doctest: +SKIP
    ...     t = Time("2026-12-23T00:00:00", scale="utc")
    ...     gmst = t.sidereal_time("mean", "greenwich")
    """
    with iers.earth_orientation_table.set(orekit_earth_orientation()):
        yield


def _fresh(time):
    """A copy of ``time`` without a cached UT1 - UTC, so that the tables in
    use now give it.
    """
    time = time if isinstance(time, Time) else Time(time, scale="utc")
    return Time(time.jd1, time.jd2, format="jd", scale=time.scale)


def _warn_outside(time, bridged):
    """Warn, as Tellurion does, for bridged times outside Orekit's data.

    Called by each function itself, not inside a context manager, so that
    the warning names the caller's line.
    """
    if bridged:
        from tellurion.ork.geog import _ut1_utc  # noqa: PLC0415 - starts the JVM

        _ut1_utc(time)


def _bridge(bridged):
    """Orekit's Earth orientation data, when bridged; else nothing."""
    return orekit_iers() if bridged else contextlib.nullcontext()


def station_location(station, *, bridged=False, ellipsoid="WGS84"):
    """A station's position as an Astropy `~astropy.coordinates.EarthLocation`.

    A station given by geodetic latitude, longitude and altitude has a
    position only once it is placed on an ellipsoid, with its altitude read
    as some kind of height. Without bridging, Astropy's way: on one of
    Astropy's ellipsoids, WGS84 by default, with the altitude taken as height
    above the ellipsoid. Tellurion places an `~tellurion.lla` station on its
    force environment's Earth model, IERS 2010 by default, and by default
    takes the altitude as height above the geoid, "above sea level"; see
    `~tellurion.geoid_height` and the user guide's sections on the Earth
    model and station height. The two can be tens of meters apart.

    Both use ERFA's conversion from geodetic to Earth-fixed coordinates, so
    on the same ellipsoid with the same height they agree to a nanometer.

    Parameters
    ----------
    station : `~tellurion.Station`
    bridged : bool
        If true, the position Tellurion uses, in the Earth-fixed frame.
    ellipsoid : {"WGS84", "GRS80", "WGS72"}
        Astropy's ellipsoid, without bridging.

    Returns
    -------
    `~astropy.coordinates.EarthLocation`
    """
    location = station.location
    if isinstance(location, EarthLocation):
        return location
    if not bridged:
        return EarthLocation.from_geodetic(
            location["longitude"], location["latitude"], location["altitude"], ellipsoid
        )
    import tellurion.teach as teach  # noqa: PLC0415

    return EarthLocation.from_geocentric(*teach.station_axes(station).position)


def siderealtime(time, station=None, *, bridged=False):
    """Greenwich or local mean sidereal time, the Astropy way.

    Mirrors `tellurion.siderealtime`, with Astropy's
    ``Time.sidereal_time("mean")``. Sidereal time depends on UT1. Without
    bridging, Astropy takes UT1 from its own Earth orientation tables, which
    it downloads when they're out of date, and which differ from Orekit's in
    their predictions for recent and future dates. Bridged, it takes Orekit's,
    and the two agree to better than a milliarcsecond.

    For local sidereal time, Tellurion adds the station's longitude to
    Greenwich sidereal time. Astropy also includes the TIO locator s′, a
    slow drift of the Earth's terrestrial origin, and polar motion, which
    together add about 1e-5 arcsecond today.

    Parameters
    ----------
    time : `~astropy.time.Time`
    station : `~tellurion.Station`, optional
        For local sidereal time at the station's longitude.
    bridged : bool
        If true, with Orekit's Earth orientation data.

    Returns
    -------
    `~astropy.coordinates.Longitude`
    """
    time = _fresh(time)
    longitude = "greenwich"
    if station is not None:
        longitude = station_location(station, bridged=bridged).lon
    _warn_outside(time, bridged)
    with _bridge(bridged):
        return Longitude(time.sidereal_time("mean", longitude)).to(u.deg)


def site_state(station, times, *, bridged=False):
    """A station's position and velocity in the GCRF, the Astropy way.

    Mirrors `tellurion.site_state`, with Astropy's
    ``EarthLocation.get_gcrs_posvel``, which rotates the station's
    Earth-fixed position to the celestial frame with Astropy's Earth
    orientation data. Tellurion's is in its force environment's celestial
    frame, EME2000 by default; transform it to the GCRF to compare.

    Without bridging, the station is placed the Astropy way, on the WGS84
    ellipsoid at its altitude (see `station_location`), and rotated with
    Astropy's tables. Bridged, it is placed where Tellurion places it, and
    rotated with Orekit's Earth orientation data; the two then agree to a few
    centimeters, the rest from the libraries' different interpolation of the
    daily data.

    Parameters
    ----------
    station : `~tellurion.Station`
    times : `~astropy.time.Time`
    bridged : bool
        If true, Tellurion's station position and Orekit's Earth orientation
        data.

    Returns
    -------
    `~tellurion.PositionVelocityT`
        Tagged with the GCRF, and named after the station.
    """
    from tellurion.core import pvhelper  # noqa: PLC0415
    from tellurion.core.frame import FrameDescriptor  # noqa: PLC0415
    from tellurion.core.posvel import PositionVelocityT  # noqa: PLC0415

    fresh = _fresh(times)
    location = station_location(station, bridged=bridged)
    _warn_outside(fresh, bridged)
    with _bridge(bridged):
        position, velocity = location.get_gcrs_posvel(fresh)
    state = PositionVelocityT(
        time=times,
        cartesian=pvhelper._cartesianpv(
            (np.moveaxis(position.xyz, 0, -1), np.moveaxis(velocity.xyz, 0, -1)), None
        ),
        frame=FrameDescriptor("Earth", "GCRF"),
    )
    state.name = station.name
    return state


def _gcrs(state, time):
    """A state's positions as an Astropy GCRS frame: Tellurion's GCRF."""
    from tellurion.core.frame import FrameDescriptor  # noqa: PLC0415

    gcrf = FrameDescriptor("Earth", "GCRF")
    if state.frame is None:
        raise ValueError("state has no frame descriptor; tag it with its frame")
    if state.frame != gcrf:
        state = state.transform_to(gcrf)
    position = np.moveaxis(state.position_vector, -1, 0)
    return GCRS(CartesianRepresentation(position), obstime=time)


def state_to_observation(state, station, *, bridged=False, apparent=False):
    """Azimuth, elevation and range, the Astropy way.

    Mirrors `tellurion.state_to_observation`, with Astropy's
    `~astropy.coordinates.AltAz` frame. The state is first transformed to the
    GCRF, which is Astropy's `~astropy.coordinates.GCRS`; velocity is
    ignored, so there is no range rate.

    Tellurion's observations are geometric: where the satellite is at the
    time, seen from the station. With ``apparent=False``, the default,
    Astropy's are too: the satellite is taken to the Earth-fixed ITRS, the
    station's position subtracted, and the difference turned to azimuth and
    elevation, as Astropy recommends for nearby objects. With
    ``apparent=True``, the GCRS position is transformed to ``AltAz``
    directly, which applies the corrections for a star: annual aberration,
    from the Earth's motion around the Sun, up to 20.5 arcseconds, and
    gravitational light deflection. A satellite moves around the Sun with
    the Earth, so for it the aberration is spurious; Astropy applies it to
    the direction from the Earth's center, which moves the satellite
    hundreds of meters. Refraction is not applied, since the ``AltAz``
    frame's pressure is 0.

    Parameters
    ----------
    state : `~tellurion.PositionT` or `~tellurion.PositionVelocityT`
        Tagged with its frame.
    station : `~tellurion.Station`
    bridged : bool
        If true, Tellurion's station position and Orekit's Earth orientation
        data.
    apparent : bool
        If true, Astropy's corrections for a star.

    Returns
    -------
    `~tellurion.od.Measurements`
        One sighting for each state, in time order.
    """
    from tellurion.core.measurements import Measurements  # noqa: PLC0415

    time = _fresh(state.time)
    location = station_location(station, bridged=bridged)
    _warn_outside(time, bridged)
    with _bridge(bridged):
        sky = _gcrs(state, time)
        frame = AltAz(obstime=time, location=location)
        if apparent:
            seen = sky.transform_to(frame)
        else:
            itrs = sky.transform_to(ITRS(obstime=time))
            relative = itrs.cartesian - location.get_itrs(time).cartesian
            seen = ITRS(relative, obstime=time, location=location).transform_to(frame)
    return Measurements(
        state.time, station, azim=seen.az, elev=seen.alt, range=seen.distance
    )


def topocentric_radec(state, station, *, bridged=False, apparent=False):
    """Topocentric right ascension, declination and range, the Astropy way.

    The direction of the satellite from the station, in the GCRS's axes.
    Geometric, with ``apparent=False``: the station's GCRS position, from
    `site_state`, subtracted from the satellite's. In Tellurion, the same is
    ``(state - station state)`` in the GCRF, in spherical coordinates.
    With ``apparent=True``, the satellite's geocentric GCRS position is
    transformed to a GCRS frame at the station, which applies, as for a
    star, the change in aberration and light deflection between the Earth's
    center and the station; as in `state_to_observation`, that moves a
    satellite hundreds of meters.

    Parameters
    ----------
    state : `~tellurion.PositionT` or `~tellurion.PositionVelocityT`
        Tagged with its frame.
    station : `~tellurion.Station`
    bridged : bool
        If true, Tellurion's station position and Orekit's Earth orientation
        data.
    apparent : bool
        If true, Astropy's corrections for a star.

    Returns
    -------
    `~astropy.coordinates.SkyCoord`
        In a GCRS frame at the station, with ``ra``, ``dec`` and
        ``distance``.
    """
    from astropy.coordinates import SkyCoord  # noqa: PLC0415

    time = _fresh(state.time)
    location = station_location(station, bridged=bridged)
    _warn_outside(time, bridged)
    with _bridge(bridged):
        sky = _gcrs(state, time)
        position, velocity = location.get_gcrs_posvel(time)
        at_station = GCRS(obstime=time, obsgeoloc=position, obsgeovel=velocity)
        if apparent:
            return SkyCoord(sky).transform_to(at_station)
        return SkyCoord(
            at_station.realize_frame(sky.cartesian - position),
            representation_type="spherical",
        )


def _gcrf_positions(time, xyz):
    """A GCRF `~tellurion.PositionT` from positions with shape (..., 3)."""
    from tellurion.core import pvhelper  # noqa: PLC0415
    from tellurion.core.frame import FrameDescriptor  # noqa: PLC0415
    from tellurion.core.posvel import PositionT  # noqa: PLC0415

    return PositionT(
        time=time,
        cartesian=pvhelper._cartesianpv((xyz,), None),
        frame=FrameDescriptor("Earth", "GCRF"),
    )


def body_position(body, times, *, apparent=True, ephemeris="builtin"):
    """A solar system body's position from the Earth's center, the Astropy way.

    With ``apparent=True``, the default, Astropy's
    `~astropy.coordinates.get_body`: where the body is seen from the Earth's
    center, corrected for the light's travel time and for aberration, the
    shift in direction from the Earth's motion, up to 20.5 arcseconds. For
    the Sun, that is about 15,000 km. With ``apparent=False``, the geometric
    position, the body's barycentric position less the Earth's, as Orekit
    gives it (see `orekit_body_position`).

    Light time moves a body along the line of sight as well as across it,
    so compare directions and distances separately. For the Moon, which
    moves around the Sun with the Earth, light time and aberration nearly
    cancel in direction, to 0.7 arcseconds, but its distance changes by
    about 40 km.

    Astropy's built-in ephemeris, the default, is an analytic
    approximation: over 1995 to 2026, within 9 km of DE440 for the Sun,
    18 km (10 arcseconds) for the Moon, and from 1.4 arcseconds for Mercury
    to 88 for Saturn. Orekit uses JPL's DE440. For a JPL ephemeris in
    Astropy, pass its name, such as ``"de440"``; that needs the
    ``jplephem`` package, and downloads the ephemeris the first time.

    Parameters
    ----------
    body : str
        ``"sun"``, ``"moon"``, or a planet's name, such as ``"mars"``.
    times : `~astropy.time.Time`
    apparent : bool
        If true, as seen, with light time and aberration; if false, where it
        is.
    ephemeris : str
        Astropy's solar system ephemeris.

    Returns
    -------
    `~tellurion.PositionT`
        In the GCRF.
    """
    from astropy.coordinates import (  # noqa: PLC0415
        get_body,
        get_body_barycentric,
        solar_system_ephemeris,
    )

    times = times if isinstance(times, Time) else Time(times, scale="utc")
    with solar_system_ephemeris.set(ephemeris):
        if apparent:
            xyz = get_body(body, times).cartesian.xyz
        else:
            relative = get_body_barycentric(body, times) - get_body_barycentric(
                "earth", times
            )
            xyz = relative.xyz
    return _gcrf_positions(times, np.moveaxis(xyz, 0, -1))


def orekit_body_position(body, times):
    """A solar system body's position from the Earth's center, Orekit's way.

    Orekit's geometric position, from JPL's DE440, as Tellurion uses it for
    eclipses, third-body gravity and multibody propagation. For the Sun and
    the Moon, it is also the origin of Tellurion's Sun- and Moon-centered
    frames transformed to the GCRF.

    Parameters
    ----------
    body : str
        ``"sun"``, ``"moon"``, or a planet's name, such as ``"mars"``.
    times : `~astropy.time.Time`

    Returns
    -------
    `~tellurion.PositionT`
        In the GCRF.
    """
    from tellurion.ork import ensure_orekit_initialized  # noqa: PLC0415

    ensure_orekit_initialized()
    from org.orekit.bodies import CelestialBodyFactory  # noqa: PLC0415
    from org.orekit.frames import FramesFactory  # noqa: PLC0415

    from tellurion.ork.convert import _abstime_to_okad  # noqa: PLC0415

    times = times if isinstance(times, Time) else Time(times, scale="utc")
    orekit_body = CelestialBodyFactory.getBody(body.strip().capitalize())
    gcrf = FramesFactory.getGCRF()
    dates = _abstime_to_okad(times.ravel())
    xyz = np.array(
        [list(orekit_body.getPosition(date, gcrf).toArray()) for date in dates]
    )
    return _gcrf_positions(times, xyz.reshape(times.shape + (3,)) * u.m)


def transform_teme(state, target="GCRF", *, bridged=False):
    """Transform a TEME state, from SGP4, the Astropy way.

    Mirrors ``state.transform_to(target)`` for a state in the TEME frame,
    with Astropy's `~astropy.coordinates.TEME`. TEME, "true equator, mean
    equinox", is the frame of SGP4's output, and has two definitions in use:

    - Astropy follows Vallado et al. (2006): TEME is the frame that
      Greenwich mean sidereal time (the 1982 formula) turns into the
      Earth's pseudo-fixed frame. From there, Astropy takes it to the ITRS
      with polar motion, and to the GCRS with the IAU 2006/2000A
      precession and nutation models.
    - Orekit builds it from the GCRF with the IAU 1976 precession and 1980
      nutation models, without corrections, and the equation of the
      equinoxes.

    The two differ by the error of the older models, 16 to 33
    milliarcseconds at dates from 1995 to 2026: about a meter in low Earth
    orbit, against SGP4's own error of about a kilometer. To the GCRF,
    Earth orientation data hardly matters, because Astropy turns the Earth
    forward with it and then back; to the ITRF it does, and
    ``bridged=True`` uses Orekit's.

    Parameters
    ----------
    state : `~tellurion.PositionT` or `~tellurion.PositionVelocityT`
        Tagged with ``FrameDescriptor("Earth", "TEME")``.
    target : {"GCRF", "ITRF"}
        The celestial GCRF or the Earth-fixed ITRF.
    bridged : bool
        If true, with Orekit's Earth orientation data.

    Returns
    -------
    `~tellurion.PositionT` or `~tellurion.PositionVelocityT`
        In ``target``, with ``state``'s name, if it has one.
    """
    from tellurion.core import pvhelper  # noqa: PLC0415
    from tellurion.core.frame import FrameDescriptor, FrameKind  # noqa: PLC0415

    if state.frame != FrameDescriptor("Earth", "TEME"):
        raise ValueError(f"state must be in the TEME frame, not {state.frame}")
    targets = {
        "GCRF": (GCRS, FrameDescriptor("Earth", "GCRF")),
        "ITRF": (ITRS, FrameDescriptor("Earth", "ITRF", FrameKind.BODY_FIXED)),
    }
    key = target.strip().upper() if isinstance(target, str) else target
    if key not in targets:
        raise ValueError(f"target must be 'GCRF' or 'ITRF', not {target!r}")
    astropy_frame, descriptor = targets[key]

    time = _fresh(state.time)
    position = np.moveaxis(state.position_vector, -1, 0)
    if state.has_velocity:
        velocity = CartesianDifferential(np.moveaxis(state.velocity_vector, -1, 0))
        representation = CartesianRepresentation(position, differentials=velocity)
    else:
        representation = CartesianRepresentation(position)
    _warn_outside(time, bridged)
    with _bridge(bridged):
        result = TEME(representation, obstime=time).transform_to(
            astropy_frame(obstime=time)
        )
    parts = (np.moveaxis(result.cartesian.xyz, 0, -1),)
    if state.has_velocity:
        parts += (np.moveaxis(result.velocity.d_xyz, 0, -1),)
    transformed = type(state)(
        time=state.time, cartesian=pvhelper._cartesianpv(parts, None), frame=descriptor
    )
    if hasattr(state, "name"):
        transformed.name = state.name
    return transformed


def leap_seconds():
    """Astropy's and Orekit's leap-second tables, side by side.

    Times cross between Astropy and Orekit as UTC calendar fields, and each
    library converts UTC to its other time scales with its own table of TAI
    - UTC. If the tables disagreed, the same UTC time would be different
    instants in the two. Astropy's table comes with Astropy, and Astropy
    downloads a new one when it expires; Orekit's comes with the Orekit
    data bundled with Tellurion.

    From 1961 to 1971, UTC's offset from TAI changed continuously as well
    as in steps; from 1972, only by whole leap seconds. Each row is a date
    on which either table changes, with TAI - UTC at noon that day in each,
    clear of the step at midnight.

    Returns
    -------
    `~astropy.table.QTable`
        With columns ``date`` (a UTC `~astropy.time.Time`), ``astropy`` and
        ``orekit`` (TAI - UTC, in seconds) and ``agree``; and in ``meta``,
        ``expires``, when Astropy's table needs renewing.
    """
    import erfa  # noqa: PLC0415
    from astropy.time import update_leap_seconds  # noqa: PLC0415

    from tellurion.ork import ensure_orekit_initialized  # noqa: PLC0415

    ensure_orekit_initialized()
    from org.orekit.time import (  # noqa: PLC0415
        AbsoluteDate,
        DateComponents,
        TimeComponents,
        TimeScalesFactory,
    )

    update_leap_seconds()  # Astropy's own way: renews an expired table
    astropy_starts = {
        (int(row["year"]), int(row["month"]), 1) for row in erfa.leap_seconds.get()
    }
    utc = TimeScalesFactory.getUTC()
    orekit_starts = set()
    for offset in utc.getUTCTAIOffsets():
        day = DateComponents(DateComponents.MODIFIED_JULIAN_EPOCH, offset.getMJD())
        orekit_starts.add((day.getYear(), day.getMonth(), day.getDay()))
    starts = sorted(astropy_starts | orekit_starts)
    year, month, day = (np.array(column) for column in zip(*starts, strict=True))
    by_astropy = erfa.dat(year, month, day, 0.5)
    by_orekit = np.array(
        [
            -utc.offsetFromTAI(
                AbsoluteDate(DateComponents(*start), TimeComponents.H12, utc)
            ).toDouble()
            for start in starts
        ]
    )
    table = QTable(
        {
            "date": Time(
                {
                    "year": year,
                    "month": month,
                    "day": day,
                    "hour": np.full(day.shape, 12),
                },
                format="ymdhms",
                scale="utc",
            ),
            "astropy": by_astropy * u.s,
            "orekit": (by_orekit + 0.0) * u.s,  # no negative zero before 1961
            "agree": np.abs(by_astropy - by_orekit) < 1e-9,
        },
        meta={"expires": Time(erfa.leap_seconds.expires, scale="utc")},
    )
    table["date"].format = "iso"
    table["date"].out_subfmt = "date"
    return table
