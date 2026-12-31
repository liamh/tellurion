"""Ground stations: fixed observing sites on the Earth's surface."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import astropy.coordinates as coord
import astropy.units as u
import numpy as np

from tellurion.astro import units
from tellurion.core.frame import FrameDescriptor, FrameKind
from tellurion.core.geodetic import DEFAULT_EARTH_MODEL, lla

if TYPE_CHECKING:
    from tellurion.core.force import ForceEnvironment

HEIGHTS = ("orthometric", "ellipsoidal")


@dataclasses.dataclass(frozen=True)
class Station:
    """A named observing site fixed to the Earth.

    Parameters
    ----------
    location : Quantity or astropy.coordinates.EarthLocation
        A scalar geodetic quantity from `~tellurion.lla`, or a scalar Astropy
        ``EarthLocation``. Geodetic coordinates are placed on the force
        environment's ``earth_model`` each time the station is used. An
        ``EarthLocation`` keeps its Earth-fixed Cartesian coordinates, so its
        physical position does not depend on ``earth_model``.
    name : str
        Nonempty name, used to label observations and visibility results.
    minimum_elevation : Angle or float
        Elevation above which the station can see an object, for visibility
        events; by default 10°. A number is in degrees. Must be in
        [-90, 90] degrees.
    height : {"orthometric", "ellipsoidal"}
        What the LLA ``altitude`` field measures. ``"orthometric"`` (the
        default for an LLA location) is height above the geoid, which is
        what "elevation above sea level" usually means; it is converted to
        ellipsoidal height with `~tellurion.geoid_height`. ``"ellipsoidal"``
        is height above the ``earth_model`` ellipsoid, as from GNSS. Must not
        be given for an ``EarthLocation``, for which it is ``None``.

    Raises
    ------
    TypeError
        If ``location`` is neither of these.
    ValueError
        If ``name`` is empty, ``minimum_elevation`` isn't an angle in range, or
        ``height`` isn't one of its values.

    See Also
    --------
    lla : The location's latitude, longitude and altitude.
    state_to_observation : What the station sees of a satellite.
    propagate : Finds passes, with ``events={"visibility": [station]}``.

    Examples
    --------
    >>> import astropy.units as u
    >>> import tellurion as tell
    >>> station = tell.Station(
    ...     tell.lla(38.9 * u.deg, -77.0 * u.deg, 50 * u.m),
    ...     "Washington",
    ...     minimum_elevation=5 * u.deg,
    ... )
    >>> print(station.name, station.height)
    Washington orthometric
    """

    location: u.Quantity | coord.EarthLocation
    name: str = "Unnamed"
    minimum_elevation: u.Quantity | float = dataclasses.field(
        default_factory=lambda: coord.Angle(10.0, u.deg)
    )
    height: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "location", _normalize_location(self.location))
        if isinstance(self.location, coord.EarthLocation):
            if self.height is not None:
                raise ValueError(
                    "height applies only to an LLA location; an "
                    "EarthLocation is already Cartesian; omit height"
                )
        else:
            height = "orthometric" if self.height is None else self.height
            if not isinstance(height, str) or height.strip().casefold() not in HEIGHTS:
                raise ValueError(
                    f"height must be 'orthometric' or 'ellipsoidal', not {height!r}"
                )
            object.__setattr__(self, "height", height.strip().casefold())
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(
                "station name must be a nonempty string, such as 'Station'"
            )
        elevation = self.minimum_elevation
        if not isinstance(elevation, u.Quantity):
            elevation = elevation * units.prefunits["angle"]
        try:
            elevation = coord.Angle(elevation)
        except u.UnitTypeError as exc:
            raise ValueError(
                "minimum_elevation must be an angle, such as 10 * u.deg"
            ) from exc
        if (
            not elevation.isscalar
            or not np.isfinite(elevation.degree)
            or not -90 <= elevation.degree <= 90
        ):
            raise ValueError(
                "minimum_elevation must be a finite angle between -90 and 90 degrees; "
                "for example, use 10 * u.deg"
            )
        object.__setattr__(self, "minimum_elevation", elevation)

    @property
    def frame(self) -> FrameDescriptor:
        """The station's topocentric frame: east, north and zenith axes.

        A state transformed to it, with ``state.transform_to(station.frame)``,
        is the satellite's position relative to the station, and its
        spherical coordinates are ``azim``, ``elev`` and ``range``: azimuth
        clockwise from north, elevation above the horizon and range, as the
        station measures them. Zenith is perpendicular to the Earth's
        ellipsoid at the station.

        A station given by latitude, longitude and altitude is placed on the
        default Earth model, IERS 2010; `frame_on` gives the frame on another
        model, or a force environment's.

        Returns
        -------
        `~tellurion.FrameDescriptor`
        """
        return self.frame_on(DEFAULT_EARTH_MODEL)

    def frame_on(self, earth_model: str | ForceEnvironment) -> FrameDescriptor:
        """The station's topocentric frame, on a given Earth model.

        A station given by latitude, longitude and altitude has a position
        only once it is placed on an ellipsoid. `frame` places it on the
        default Earth model; this places it on ``earth_model``, the one
        `~tellurion.state_to_observation` uses with the same force
        environment. On WGS84 instead of IERS 2010, the frame's origin moves
        by about 0.4 m; its axes don't change, since the geodetic latitude
        and longitude are the same. A station given as an
        `~astropy.coordinates.EarthLocation` is at the same point on either,
        and only its up direction changes, by about a billionth of a radian.

        Parameters
        ----------
        earth_model : str or `~tellurion.ForceEnvironment`
            ``"iers2010"`` or ``"wgs84"``, or a force environment, for its
            ``earth_model``.

        Returns
        -------
        `~tellurion.FrameDescriptor`
        """
        model = getattr(earth_model, "earth_model", earth_model)
        return FrameDescriptor(
            self.name, "ENZ", FrameKind.TOPOCENTRIC, station=self, earth_model=model
        )


def _normalize_location(location):
    """Validate a station location: scalar LLA quantity or EarthLocation."""
    if isinstance(location, coord.EarthLocation):
        if not location.isscalar:
            raise ValueError("EarthLocation must be scalar; give one station location")
        xyz = np.array([q.to_value(u.m) for q in location.to_geocentric()])
        if not np.all(np.isfinite(xyz)) or not np.any(xyz):
            raise ValueError("EarthLocation must have finite, nonzero coordinates")
        return location
    if (
        isinstance(location, u.Quantity)
        and location.dtype.names is not None
        and set(location.dtype.names) == {"latitude", "longitude", "altitude"}
    ):
        result = lla(location["latitude"], location["longitude"], location["altitude"])
        if not result.isscalar:
            raise ValueError("station location must be scalar; give one LLA location")
        return result
    raise TypeError(
        "station location must be an LLA quantity from tell.lla "
        "or an astropy EarthLocation"
    )


def _require_station(station):
    if not isinstance(station, Station):
        raise TypeError("station must be a tell.Station")
    return station
