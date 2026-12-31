"""Positions of the Sun, the Moon and the planets."""

from tellurion.astro.time import abstime
from tellurion.core.frame import FrameDescriptor, FrameKind

from .astropy_way import orekit_body_position

_BODIES = (
    "sun",
    "moon",
    "mercury",
    "venus",
    "mars",
    "jupiter",
    "saturn",
    "uranus",
    "neptune",
)


def _frame(frame):
    """The descriptor of an Earth-centered frame given by name."""
    if not isinstance(frame, str):
        return frame
    axes = frame.strip().upper()
    fixed = axes.startswith("ITR")
    kind = FrameKind.BODY_FIXED if fixed else FrameKind.INERTIAL
    return FrameDescriptor("Earth", axes, kind)


def body_position(body, time, *, frame="GCRF"):
    """The position of the Sun, the Moon or a planet from the Earth's center.

    This is the geometric position, where the body is, from JPL's DE440: what
    Tellurion uses for eclipses and third-body gravity. A telescope sees the
    body slightly elsewhere, because of the light's travel time and
    aberration: about 20 arcseconds for the Sun.
    `tellurion.teach.astropy_way.body_position` is Astropy's version, which
    gives that apparent position by default.

    In the result, ``.position_vector`` is the vector, and ``.spherical`` the
    right ascension, declination and distance, ``"rtasc"``, ``"decl"`` and
    ``"distance"``.

    Parameters
    ----------
    body : str
        ``"sun"``, ``"moon"``, or a planet's name, such as ``"mars"``.
    time : `~astropy.time.Time` or str
        A time or times; anything `~tellurion.abstime` accepts. A string is
        in UTC.
    frame : str or `~tellurion.FrameDescriptor`
        The frame for the result. A string names an Earth-centered frame:
        ``"GCRF"``, the default, ``"EME2000"``, ``"TEME"``, the frame of
        positions from TLEs, ``"TOD"``, ``"MOD"``, or the Earth-fixed
        ``"ITRF"``. For a station's azimuth and elevation, use its
        `~tellurion.Station.frame`; the position is then from the station.

    Returns
    -------
    `~tellurion.PositionT`
        In ``frame``.

    Raises
    ------
    ValueError
        If ``body`` or ``frame`` isn't one of those.

    Examples
    --------
    >>> import tellurion.teach as teach
    >>> sun = teach.body_position("sun", "2025-06-21 02:42:00", frame="TEME")
    >>> print(f"{sun.spherical['rtasc']:.2f}, {sun.spherical['decl']:.2f}")
    90.01 deg, 23.44 deg
    """
    name = body.strip().lower() if isinstance(body, str) else body
    if name not in _BODIES:
        raise ValueError(f"body must be one of {', '.join(_BODIES)}, not {body!r}")
    frame = _frame(frame)
    position = orekit_body_position(name, abstime(time))
    if frame == position.frame:
        return position
    return position.transform_to(frame)
