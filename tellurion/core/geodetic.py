"""Frame-independent geodetic coordinate quantities."""

from collections.abc import Sequence

import astropy.units as u
import erfa
import numpy as np

from tellurion.core.frame import FrameDescriptor, FrameKind
from tellurion.core.posvel import PositionBase

DEFAULT_EARTH_MODEL = "iers2010"
"""The Earth reference ellipsoid used when ``earth_model`` is not given."""

# Equatorial radius (m) and flattening, matching Orekit Constants. These are
# the only Earth models; ForceEnvironment and the conversion functions share
# this table, so a name means the same shape everywhere.
EARTH_MODELS = {
    "iers2010": (6378136.6, 0.003352819697896193),
    "wgs84": (6378137.0, 0.0033528106647474805),
}


def normalize_earth_model(earth_model):
    """Return the canonical lowercase name of an Earth model.

    Accepts ``"iers2010"`` or ``"wgs84"`` in any letter case, with
    surrounding whitespace ignored; anything else raises ``ValueError``.
    """
    if isinstance(earth_model, str):
        name = earth_model.strip().casefold()
        if name in EARTH_MODELS:
            return name
    choices = " or ".join(repr(name) for name in EARTH_MODELS)
    raise ValueError(f"earth_model must be {choices}, not {earth_model!r}")


def earth_model_parameters(earth_model):
    """Return equatorial radius (m) and flattening for an Earth model name."""
    return EARTH_MODELS[normalize_earth_model(earth_model)]


def lla(
    latitude: u.Quantity | Sequence[u.Quantity] | str,
    longitude: u.Quantity | Sequence[u.Quantity] | str,
    altitude: u.Quantity | Sequence[u.Quantity] | str,
) -> u.Quantity:
    """Make geodetic coordinates from latitude, longitude and altitude.

    Parameters
    ----------
    latitude : `~astropy.units.Quantity`
        Geodetic latitude, an angle from -90° to 90°, positive north. It comes
        first; Astropy's ``EarthLocation.from_geodetic`` takes longitude first.
    longitude : `~astropy.units.Quantity`
        Longitude, an angle, positive east.
    altitude : `~astropy.units.Quantity`
        Height above the reference ellipsoid, a length. It is not height above
        sea level, except in the location of a `Station`, which by default reads
        it as that.

    Returns
    -------
    structured `~astropy.units.Quantity`
        Fields ``latitude`` and ``longitude``, in degrees, and ``altitude``, in
        meters. The three inputs are broadcast together. It carries no epoch,
        frame or ellipsoid.

    Raises
    ------
    `~astropy.units.UnitConversionError`
        If an input has no unit, or the wrong kind.
    ValueError
        If a latitude is outside [-90°, 90°], or a value isn't finite.

    See Also
    --------
    geodetic_to_earth_fixed : Earth-fixed Cartesian coordinates.
    Station : A ground station at a location.

    Notes
    -----
    The long names ``latitude`` and ``longitude`` are reserved for geodetic
    angles, measured from the reference ellipsoid. The spherical angles ``lat``
    and ``lon`` of an Earth-fixed state's ``.spherical`` are geocentric and
    differ from these; see `~tellurion.spherical_angle_names`.

    Examples
    --------
    >>> import astropy.units as u
    >>> import tellurion as tell
    >>> point = tell.lla(38.9 * u.deg, -77.0 * u.deg, 50 * u.m)
    >>> print(point["latitude"], point["altitude"])
    38.9 deg 50.0 m
    """
    converted = []
    for name, value, unit, example in (
        ("latitude", latitude, u.deg, "38 * u.deg"),
        ("longitude", longitude, u.deg, "-77 * u.deg"),
        ("altitude", altitude, u.m, "10 * u.m"),
    ):
        try:
            converted.append(u.Quantity(value).to(unit))
        except u.UnitConversionError as exc:
            raise type(exc)(
                f"{name} must have units compatible with {unit}; "
                f"for example, use {example}"
            ) from exc
    lat, lon, alt = converted
    lat_values, lon_values, alt_values = np.broadcast_arrays(
        lat.value, lon.value, alt.value
    )
    if not all(
        np.all(np.isfinite(value)) for value in (lat_values, lon_values, alt_values)
    ):
        raise ValueError(
            "latitude, longitude and altitude must be finite; "
            "supply finite angles and a finite altitude"
        )
    if np.any(np.abs(lat_values) > 90):
        raise ValueError(
            "latitude must be between -90 and 90 degrees; supply an angle in that range"
        )
    names = ("latitude", "longitude", "altitude")
    values = np.empty(lat_values.shape, dtype=[(name, float) for name in names])
    for name, value in zip(names, (lat_values, lon_values, alt_values), strict=True):
        values[name] = value
    return u.Quantity(values, unit=u.StructuredUnit((u.deg, u.deg, u.m), names=names))


def geodetic_to_earth_fixed(
    coordinates: u.Quantity, *, earth_model: str = DEFAULT_EARTH_MODEL
) -> u.Quantity:
    """Convert geodetic coordinates to Earth-fixed Cartesian positions.

    Parameters
    ----------
    coordinates : structured `~astropy.units.Quantity`
        Latitude, longitude and altitude, as returned by `lla`.
    earth_model : {"iers2010", "wgs84"}, optional
        The reference ellipsoid, by default ``"iers2010"``. It isn't taken from
        any force environment: to match one, pass
        ``earth_model=forceenv.earth_model``.

    Returns
    -------
    `~astropy.units.Quantity`
        Positions in meters, with shape ``(..., 3)``. No frame or datum
        transformation is performed.

    Raises
    ------
    ValueError
        If ``coordinates`` isn't a quantity as returned by `lla`.

    See Also
    --------
    earth_fixed_to_geodetic : The inverse.

    Examples
    --------
    >>> import astropy.units as u
    >>> import tellurion as tell
    >>> equator = tell.lla(0 * u.deg, 90 * u.deg, 0 * u.m)
    >>> xyz = tell.geodetic_to_earth_fixed(equator)
    >>> print(f"{xyz[1].to(u.km):.3f}")
    6378.137 km
    """
    if (
        not isinstance(coordinates, u.Quantity)
        or coordinates.dtype.names is None
        or set(coordinates.dtype.names) != {"latitude", "longitude", "altitude"}
    ):
        raise ValueError("coordinates must be an LLA structured quantity")
    coordinates = lla(
        coordinates["latitude"], coordinates["longitude"], coordinates["altitude"]
    )
    radius, flattening = earth_model_parameters(earth_model)
    xyz = erfa.gd2gce(
        radius,
        flattening,
        coordinates["longitude"].to_value(u.rad),
        coordinates["latitude"].to_value(u.rad),
        coordinates["altitude"].to_value(u.m),
    )
    return xyz * u.m


def _is_earth_fixed(descriptor):

    return (
        descriptor is not None
        and descriptor.kind == FrameKind.BODY_FIXED
        and descriptor.origin.casefold() == "earth"
        and descriptor.axes.casefold() in ("itrf", "itrs")
    )


def earth_fixed_to_geodetic(
    position: PositionBase | u.Quantity | Sequence[u.Quantity],
    *,
    earth_model: str = DEFAULT_EARTH_MODEL,
) -> u.Quantity:
    """Convert positions to geodetic latitude, longitude and altitude.

    Give it propagated states as they are, for a ground track: they are
    transformed to the Earth-fixed frame first.

    Parameters
    ----------
    position : `~tellurion.PositionT`, `~tellurion.PositionVelocityT` or Quantity
        One of:

        * A state or position, or a series of them, tagged with its frame. One
          in the Earth-fixed frame, ``FrameDescriptor("Earth", "ITRF",
          FrameKind.BODY_FIXED)``, is converted directly. One in any other
          supported frame, such as EME2000, GCRF or a barycentric or lunar
          frame, is first transformed to ITRF at its own epoch; this starts
          Orekit and requires an epoch. Velocity is ignored.
        * A length Quantity with shape ``(..., 3)``, which must already be
          Earth-fixed: without a frame and epoch it can't be transformed.
    earth_model : {"iers2010", "wgs84"}, optional
        The reference ellipsoid, by default ``"iers2010"``. It isn't taken from
        any force environment: to match the altitude used by propagation
        events, pass ``earth_model=forceenv.earth_model``.

    Returns
    -------
    structured `~astropy.units.Quantity`
        Fields ``latitude`` and ``longitude``, in degrees, and ``altitude``
        above the ellipsoid, in meters, as returned by `lla`. The angles are
        geodetic, and differ from the geocentric spherical ``lat`` and ``lon``
        of the Earth-fixed state.

    Raises
    ------
    ValueError
        If a state has no frame descriptor, since its frame is unknown, or a
        position doesn't have three components.

    See Also
    --------
    geodetic_to_earth_fixed : The inverse, for Earth-fixed positions.
    tellurion.plot.plot_groundtrack : Draw a ground track.

    Examples
    --------
    >>> import astropy.units as u
    >>> import tellurion as tell
    >>> orbit = tell.sample_orbit("leo1")
    >>> result = tell.propagate(orbit, [0, 10, 20] * u.min, output="pvt")
    >>> track = tell.earth_fixed_to_geodetic(result.pvt())
    >>> print(track["latitude"].shape, track["altitude"].unit)
    (3,) m
    """
    if isinstance(position, PositionBase):
        if position.frame is None:
            raise ValueError(
                "state has no frame descriptor; tag it with its frame so it "
                "can be transformed to the Earth-fixed frame"
            )
        if not _is_earth_fixed(position.frame):
            # Imported here: starts the JVM: only on use (#27)
            from tellurion.ork.frame import transform_state  # noqa: PLC0415

            position = transform_state(
                position, FrameDescriptor("Earth", "ITRF", FrameKind.BODY_FIXED)
            )
        position = position.position_vector
    position = u.Quantity(position)
    if position.dtype.names is not None:
        raise ValueError(
            "position must be a Cartesian length Quantity or a tagged state"
        )
    xyz = position.to_value(u.m)
    if xyz.ndim == 0 or xyz.shape[-1] != 3:
        raise ValueError("position must have shape (..., 3)")
    if not np.all(np.isfinite(xyz)) or np.any(np.all(xyz == 0, axis=-1)):
        raise ValueError("position must contain finite, nonzero vectors")
    radius, flattening = earth_model_parameters(earth_model)
    longitude, latitude, altitude = erfa.gc2gde(radius, flattening, xyz)
    return lla(latitude * u.rad, longitude * u.rad, altitude * u.m)
