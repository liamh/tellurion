"""The cylindrical shadow test and solar phase angle."""

import astropy.units as u
import numpy as np
from astropy.table import QTable

import tellurion as tell
from tellurion.core.frame import FrameDescriptor
from tellurion.core.geodetic import DEFAULT_EARTH_MODEL, earth_model_parameters

from .bodies import body_position


def solar_illumination(state, station=None):
    """Show the cylindrical shadow test and, optionally, the phase angle.

    The Sun is treated as infinitely far away: its direction from the Earth
    is also its direction from the satellite. The shadow is a cylinder with
    the IERS 2010 equatorial radius, Tellurion's default Earth model, from
    Orekit's IERS 2010 constants. There is no penumbra; eclipse events from
    `~tellurion.propagate` instead use the finite Sun and Earth's ellipsoid.

    Parameters
    ----------
    state : `~tellurion.PositionT` or `~tellurion.PositionVelocityT`
        Satellite position or state, at one time or a series of times, with
        its frame and time given. It is transformed to the GCRF.
    station : `~tellurion.Station`, optional
        Observer for the phase angle, placed on the default Earth model.

    Returns
    -------
    `~astropy.table.QTable`
        One row per time. ``time``, ``along_sun`` (r · ŝ) and
        ``cross_sun`` (|r × ŝ|) show the test in the GCRF, in km;
        ``sunlit`` is false when the first is negative and the second is
        less than the Earth's equatorial radius. With a station,
        ``phase_angle`` is the angle in degrees between the satellite-to-Sun
        and satellite-to-station directions, 0° for the fully lit side. It
        is NaN if the satellite and station coincide within frame-conversion
        floating-point precision.

    Examples
    --------
    >>> import tellurion as tell
    >>> import tellurion.teach as teach
    >>> state = tell.sample_orbit("leo1").pvt()
    >>> table = teach.solar_illumination(state)
    >>> len(table), table["along_sun"].unit, table["sunlit"].dtype.kind
    (1, Unit("km"), 'b')
    """
    gcrf = FrameDescriptor("Earth", "GCRF")
    state = state.transform_to(gcrf)
    time = state.time
    position = np.atleast_2d(state.position_vector.to_value(u.km))
    sun = np.atleast_2d(body_position("sun", time).position_vector.to_value(u.km))
    sun_hat = sun / np.linalg.norm(sun, axis=1)[:, None]
    along = np.sum(position * sun_hat, axis=1)
    cross = np.linalg.norm(np.cross(position, sun_hat), axis=1)
    radius = (earth_model_parameters(DEFAULT_EARTH_MODEL)[0] * u.m).to_value(u.km)

    table = QTable(
        {
            "time": time.reshape((1,)) if time.isscalar else time,
            "along_sun": along * u.km,
            "cross_sun": cross * u.km,
            "sunlit": ~((along < 0) & (cross < radius)),
        }
    )
    if station is not None:
        site = tell.site_state(station, time).transform_to(gcrf)
        site_position = np.atleast_2d(site.position_vector.to_value(u.km))
        toward_station = site_position - position
        dot = np.sum(sun_hat * toward_station, axis=1)
        cross = np.linalg.norm(np.cross(sun_hat, toward_station), axis=1)
        angle = np.arctan2(cross, dot)
        # Allow for roundoff from transforming both positions to the GCRF.
        scale = np.maximum(
            np.linalg.norm(position, axis=1), np.linalg.norm(site_position, axis=1)
        )
        tolerance = 32 * np.finfo(float).eps * scale
        angle = np.where(
            np.linalg.norm(toward_station, axis=1) <= tolerance, np.nan, angle
        )
        table["phase_angle"] = (angle * u.rad).to(u.deg)
    return table
