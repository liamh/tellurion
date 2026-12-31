"""Sidereal time at a longitude."""

import astropy.units as u
from astropy.coordinates import Angle, Longitude

from tellurion.astro.time import abstime


def siderealtime(time, longitude=0 * u.deg):
    r"""The sidereal time at a longitude; by default, at Greenwich.

    Sidereal time is the angle from the vernal equinox east to a meridian,
    so it says how far the Earth has turned. The local sidereal time at east
    longitude :math:`\lambda` is Greenwich's plus the longitude,

    .. math::

        \theta = \theta_G + \lambda.

    Only the longitude matters, not the latitude or the altitude. This is
    `tellurion.siderealtime` without having to make a `~tellurion.Station`:
    the mean sidereal time, from the Earth orientation data Tellurion uses.

    Parameters
    ----------
    time : `~astropy.time.Time` or str
        A time or times; anything `~tellurion.abstime` accepts. A string is
        in UTC.
    longitude : `~astropy.units.Quantity` or float
        East longitude, negative to the west. A number is in degrees. By
        default 0, for Greenwich sidereal time.

    Returns
    -------
    `~astropy.coordinates.Longitude`
        The sidereal time as an angle, in degrees from 0 to 360. For hours,
        use ``.to(u.hourangle)``; 24 sidereal hours are 360 degrees.

    Examples
    --------
    >>> import astropy.units as u
    >>> import tellurion.teach as teach
    >>> time = "2025-03-20 09:00:00"
    >>> print(f"{teach.siderealtime(time).to_value(u.deg):.2f}")
    313.15
    >>> print(f"{teach.siderealtime(time, -76.94 * u.deg).to_value(u.deg):.2f}")
    236.21
    """
    import tellurion as tell  # noqa: PLC0415

    greenwich = tell.siderealtime(abstime(time))
    return Longitude(greenwich + Angle(longitude, u.deg)).to(u.deg)
