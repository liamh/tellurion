"""Sky tracks: a satellite's passes over a ground station, on its sky."""

import csv
import importlib.resources
import itertools
from functools import lru_cache
from numbers import Real

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import tellurion as tell

from ._states import (
    by_eye_intervals,
    check_time_ticks,
    state_series,
    tick_label,
    tick_times,
)
from .groundtrack import _shades

# The distance at which RA/Dec grid directions are placed: far enough that
# the station's offset from the Earth's center changes them by under 0.01″
_SKY_DISTANCE = 1e14 * u.km

# The RA/Dec grid is ochre, so it stands apart from the grey azimuth and
# elevation grid and from a blue track, also for red-green color blindness
RADEC_COLOR = "#b8860b"
RADEC_LABEL_COLOR = "#8a6508"

# The Sun and the Moon: a gold disk and a pale grey one, each with a darker
# edge so it shows on the white sky, under the track
BODY_STYLES = {
    "Sun": {
        "markersize": 14,
        "markerfacecolor": "#f6c343",
        "markeredgecolor": "#b7791f",
    },
    "Moon": {
        "markersize": 12,
        "markerfacecolor": "#dcdcdc",
        "markeredgecolor": "#6b6b6b",
    },
}


def _unwrap_degrees(angles):
    """Unwrap angles in degrees along each run between NaNs."""
    angles = np.asarray(angles, dtype=float).copy()
    finite = np.isfinite(angles)
    edges = np.flatnonzero(np.diff(np.r_[False, finite, False].astype(int)))
    for start, stop in zip(edges[::2], edges[1::2], strict=True):
        angles[start:stop] = np.degrees(np.unwrap(np.radians(angles[start:stop])))
    return angles


def _passes(seconds, azimuth, elevation, minimum):
    """Split a track into passes above ``minimum`` elevation, in degrees.

    Returns ``(seconds, azimuth, elevation)`` for each pass. Azimuth is
    unwrapped, so a pass crossing north doesn't jump by 360°. A pass that
    rises or sets between states starts or ends at the interpolated point
    where the elevation crosses ``minimum``.
    """
    azimuth = _unwrap_degrees(azimuth)
    above = elevation >= minimum
    edges = np.flatnonzero(np.diff(np.r_[False, above, False].astype(int)))
    passes = []
    for start, stop in zip(edges[::2], edges[1::2], strict=True):
        s, a, e = seconds[start:stop], azimuth[start:stop], elevation[start:stop]
        for before, after, at_start in (
            (start - 1, start, True),
            (stop - 1, stop, False),
        ):
            if before < 0 or after >= seconds.size:
                continue
            f = (minimum - elevation[before]) / (elevation[after] - elevation[before])
            point = [
                seconds[before] + f * (seconds[after] - seconds[before]),
                azimuth[before] + f * (azimuth[after] - azimuth[before]),
                minimum,
            ]
            if at_start:
                s, a, e = np.r_[point[0], s], np.r_[point[1], a], np.r_[point[2], e]
            else:
                s, a, e = np.r_[s, point[0]], np.r_[a, point[1]], np.r_[e, point[2]]
        passes.append((s, a, e))
    return passes


def _sky_axes(ax, station, minimum):
    """Set up polar axes as the sky, seen looking up: north up, east left.

    As on a star chart, azimuth runs counterclockwise, the zenith is at the
    center and the horizon at the edge.
    """
    if ax is None:
        _, ax = plt.subplots(
            subplot_kw={"projection": "polar"}, figsize=(6, 6), layout="constrained"
        )
    elif ax.name != "polar":
        raise ValueError(
            "a sky track needs polar axes: subplot_kw={'projection': 'polar'}"
        )
    ax.set_theta_zero_location("N")
    # Looking up at the sky with north at the top, east is on the left: the
    # mirror image of a map, which is seen looking down
    ax.set_theta_direction(1)
    ax.set_rlim(0, 90)
    ax.set_rticks([0, 30, 60, 90])
    ax.set_yticklabels(["90°", "60°", "30°", "0°"], fontsize=8)
    ax.set_rlabel_position(22.5)
    ax.set_thetagrids(
        np.arange(0, 360, 45), ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    )
    ax.grid(True, alpha=0.4)
    if minimum > 0:
        theta = np.linspace(0, 2 * np.pi, 361)
        ax.plot(theta, np.full(theta.size, 90 - minimum), "k--", linewidth=0.8)
    ax.set_title(station.name, pad=18)
    return ax


def _fixed_directions(station, time, forceenv, ra, dec):
    """Azimuth and elevation (deg) at ``time`` of directions fixed in the GCRF."""
    direction = np.column_stack(
        [np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]
    )
    points = tell.pvtcart(
        direction * _SKY_DISTANCE,
        time + np.zeros(ra.size) * u.s,
        frame=tell.FrameDescriptor("Earth", "GCRF"),
    )
    kwargs = {} if forceenv is None else {"forceenv": forceenv}
    seen = tell.state_to_observation(points, station, **kwargs).obs
    return seen["azim"].to_value(u.deg), seen["elev"].to_value(u.deg)


def _radec_grid(ax, station, time, forceenv):
    """Draw lines of constant right ascension and declination at ``time``."""
    lines = [
        (np.full(91, ra), np.linspace(-90, 90, 91), f"{ra // 15:.0f}h")
        for ra in range(0, 360, 30)
    ]
    lines += [
        (np.linspace(0, 360, 145), np.full(145, dec), None)
        for dec in (-60, -30, 0, 30, 60)
    ]
    ra = np.concatenate([line[0] for line in lines]) * u.deg
    dec = np.concatenate([line[1] for line in lines]) * u.deg
    azimuth, elevation = _fixed_directions(station, time, forceenv, ra, dec)
    start = 0
    for line_ra, _, label in lines:
        stop = start + line_ra.size
        az = azimuth[start:stop].copy()
        el = elevation[start:stop].copy()
        az[el < 0] = np.nan
        ax.plot(
            np.radians(_unwrap_degrees(az)),
            90 - el,
            color=RADEC_COLOR,
            linewidth=0.7,
            linestyle="--",
            zorder=1,
            gid="radec-grid",
        )
        if label is not None:
            # Label the hour line where it crosses the celestial equator
            middle = line_ra.size // 2
            if el[middle] >= 0:
                ax.text(
                    np.radians(az[middle]),
                    90 - el[middle],
                    label,
                    fontsize=7,
                    color=RADEC_LABEL_COLOR,
                    ha="center",
                    va="center",
                )
        start = stop


def _sky_bodies(ax, station, time, forceenv, names):
    """Mark where the Sun and the Moon (``names``) are at ``time``, if up."""
    kwargs = {} if forceenv is None else {"forceenv": forceenv}
    for name in names:
        # The body's center is its own frame's origin
        center = tell.pvtcart(
            np.zeros((1, 3)) * u.km,
            time + np.zeros(1) * u.s,
            frame=tell.FrameDescriptor(name, "ICRF"),
        )
        seen = tell.state_to_observation(center, station, **kwargs).obs
        azimuth = seen["azim"].to_value(u.deg)[0]
        elevation = seen["elev"].to_value(u.deg)[0]
        if elevation < 0:
            continue
        ax.plot(
            np.radians(azimuth),
            90 - elevation,
            "o",
            # An explicit color, so the marker doesn't take the track's
            # from the axes' color cycle
            color=BODY_STYLES[name]["markeredgecolor"],
            zorder=2,
            gid="sky-bodies",
            **BODY_STYLES[name],
        )
        ax.annotate(
            name,
            (np.radians(azimuth), 90 - elevation),
            xytext=(0, -11),
            textcoords="offset points",
            fontsize=7,
            color=BODY_STYLES[name]["markeredgecolor"],
            ha="center",
            va="top",
            gid="sky-bodies",
        )


# The bundled star table goes to this magnitude, and stars=True draws stars
# to STARS_DEFAULT; stars brighter than STAR_LABEL_LIMIT are named
STARS_LIMIT = 4.0
STARS_DEFAULT = 3.0
STAR_LABEL_LIMIT = 1.0
STAR_COLOR = "#3b3b4f"


@lru_cache(maxsize=1)
def _bright_stars():
    """The bundled bright-star table: RA and Dec (deg), magnitude, name."""
    table = importlib.resources.files("tellurion.plot") / "data" / "bright_stars.csv"
    with table.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    return (
        np.array([float(row["ra"]) for row in rows]),
        np.array([float(row["dec"]) for row in rows]),
        np.array([float(row["vmag"]) for row in rows]),
        np.array([row["name"] for row in rows]),
    )


def _star_limit(stars):
    """The magnitude limit for ``stars=``, or None to draw no stars."""
    if stars is False or stars is None:
        return None
    if stars is True:
        return STARS_DEFAULT
    if isinstance(stars, Real) and not isinstance(stars, bool):
        if stars <= STARS_LIMIT:
            return float(stars)
        raise ValueError(
            f"stars goes to magnitude {STARS_LIMIT:g}, the faintest in the"
            f" bundled table, not {stars:g}"
        )
    raise TypeError(f"stars must be True, False or a magnitude, not {stars!r}")


def _star_size(magnitude):
    """A star's marker area in points², larger for brighter stars."""
    return 1.6 * (4.6 - magnitude) ** 2


def _sky_stars(ax, station, time, forceenv, limit):
    """Draw the stars brighter than magnitude ``limit`` that are up at ``time``."""
    ra, dec, magnitude, names = _bright_stars()
    keep = magnitude <= limit
    ra, dec, magnitude, names = ra[keep], dec[keep], magnitude[keep], names[keep]
    azimuth, elevation = _fixed_directions(
        station, time, forceenv, ra * u.deg, dec * u.deg
    )
    up = elevation >= 0
    ax.scatter(
        np.radians(azimuth[up]),
        90 - elevation[up],
        s=_star_size(magnitude[up]),
        color=STAR_COLOR,
        linewidths=0,
        zorder=1.5,
        gid="sky-stars",
    )
    for a, e, m, name in zip(
        azimuth[up], elevation[up], magnitude[up], names[up], strict=True
    ):
        if name and m < STAR_LABEL_LIMIT:
            ax.annotate(
                name,
                (np.radians(a), 90 - e),
                xytext=(4, 3),
                textcoords="offset points",
                fontsize=6.5,
                color=STAR_COLOR,
                gid="sky-stars",
            )


# Constellation lines are a faint slate blue, apart from the ochre grid,
# the near-black stars and the track
CONSTELLATION_COLOR = "#8796b0"


def _great_circle(ra, dec, step=2.0):
    """Fill in great circles between successive (``ra``, ``dec``) points.

    The points are in degrees, at most ``step`` degrees apart.
    """
    ra, dec = np.radians(ra), np.radians(dec)
    vectors = np.column_stack(
        [np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]
    )
    points = [vectors[:1]]
    for a, b in itertools.pairwise(vectors):
        angle = np.arccos(np.clip(a @ b, -1, 1))
        count = max(1, int(np.ceil(np.degrees(angle) / step - 1e-9)))
        f = np.linspace(0, 1, count + 1)[1:, None]
        if angle < 1e-12:
            between = np.repeat(b[None], count, axis=0)
        else:
            between = (np.sin((1 - f) * angle) * a + np.sin(f * angle) * b) / np.sin(
                angle
            )
        points.append(between)
    xyz = np.concatenate(points)
    return (
        np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0])) % 360,
        np.degrees(np.arcsin(np.clip(xyz[:, 2], -1, 1))),
    )


@lru_cache(maxsize=1)
def _constellation_lines():
    """The bundled constellation figures, filled in along great circles.

    A list of (RA, Dec) polylines, in degrees.
    """
    table = (
        importlib.resources.files("tellurion.plot") / "data" / "constellation_lines.csv"
    )
    lines = {}
    with table.open(encoding="utf-8") as f:
        for row in csv.DictReader(line for line in f if not line.startswith("#")):
            key = (row["constellation"], row["line"])
            lines.setdefault(key, []).append((float(row["ra"]), float(row["dec"])))
    return [_great_circle(*np.array(points).T) for points in lines.values()]


def _sky_constellations(ax, station, time, forceenv):
    """Draw the constellation figures, as they stand at ``time``."""
    lines = _constellation_lines()
    ra = np.concatenate([line[0] for line in lines]) * u.deg
    dec = np.concatenate([line[1] for line in lines]) * u.deg
    azimuth, elevation = _fixed_directions(station, time, forceenv, ra, dec)
    theta, r, start = [], [], 0
    for line_ra, _ in lines:
        stop = start + line_ra.size
        az, el = azimuth[start:stop].copy(), elevation[start:stop].copy()
        below = el < 0
        az[below], el[below] = np.nan, np.nan
        # One line for all the figures, with a gap between them
        theta.append(np.r_[np.radians(_unwrap_degrees(az)), np.nan])
        r.append(np.r_[90 - el, np.nan])
        start = stop
    ax.plot(
        np.concatenate(theta),
        np.concatenate(r),
        color=CONSTELLATION_COLOR,
        linewidth=0.8,
        zorder=1.4,
        gid="sky-constellations",
    )


def _sky_background(ax, station, time, forceenv, background):
    """Draw what moves with the sky at ``time``, as `_background` describes."""
    if background["constellations"]:
        _sky_constellations(ax, station, time, forceenv)
    if background["stars"] is not None:
        _sky_stars(ax, station, time, forceenv, background["stars"])
    if background["radec_grid"]:
        _radec_grid(ax, station, time, forceenv)
    if background["bodies"]:
        _sky_bodies(ax, station, time, forceenv, background["bodies"])


# How many times wider the part of a pass visible by eye is, with ``by_eye``
_BY_EYE_WIDTH = 3


def _mark_by_eye(ax, line, seen, seconds, azimuth, elevation):
    """Widen ``line``, a pass, between each (start, end) in ``seen``."""
    for start, stop in seen:
        start, stop = max(start, seconds[0]), min(stop, seconds[-1])
        if start >= stop:
            continue
        inside = (seconds > start) & (seconds < stop)
        at = np.r_[start, seconds[inside], stop]
        ax.plot(
            np.radians(np.interp(at, seconds, azimuth)),
            90 - np.interp(at, seconds, elevation),
            color=line.get_color(),
            alpha=line.get_alpha(),
            linewidth=_BY_EYE_WIDTH * line.get_linewidth(),
            solid_capstyle="butt",
            zorder=3,
            gid="by-eye",
        )


def _by_eye_legend(ax, line):
    """Explain the two widths, below the sky to the left."""
    color, width = line.get_color(), line.get_linewidth()
    wide = Line2D([], [], color=color, linewidth=_BY_EYE_WIDTH * width)
    thin = Line2D([], [], color=color, linewidth=width, linestyle=line.get_linestyle())
    ax.legend(
        [wide, thin],
        ["Visible by eye", "In view only"],
        loc="lower left",
        bbox_to_anchor=(-0.12, -0.12),
        frameon=False,
    )


def _background(
    radec_grid=False, sun=False, moon=False, stars=False, constellations=False
):
    """What to draw on the sky behind the track, or None for nothing."""
    background = {
        "radec_grid": bool(radec_grid),
        "bodies": [name for name, wanted in (("Sun", sun), ("Moon", moon)) if wanted],
        "stars": _star_limit(stars),
        "constellations": bool(constellations),
    }
    if any(value not in (False, None, []) for value in background.values()):
        return background
    return None


def plot_skytrack(
    source,
    station,
    *,
    ax=None,
    forceenv=None,
    start_marker=True,
    end_marker=True,
    time_ticks=None,
    time_labels="elapsed",
    radec_grid=False,
    sun=False,
    moon=False,
    stars=False,
    constellations=False,
    grid_time=None,
    by_eye=False,
    **style,
):
    """Plot a satellite's passes over a ground station, on the station's sky.

    The sky is a disk seen from below, looking up, as on a star chart: north
    at the top, east to the left and west to the right, so azimuth runs
    counterclockwise, the zenith at the center and the horizon at the edge,
    with the distance from the center 90° minus the elevation.
    Each pass is the part of the track above the station's
    ``minimum_elevation``, drawn as a dashed circle; with several passes,
    each is a shade of the track's color, from light for the first to the
    full color for the last.

    Parameters
    ----------
    source : PropagationResult, PositionVelocityT or ephemeris table
        The states to plot, as for `plot_groundtrack`. Their frame must be
        known, as it is for propagation results.
    station : `~tellurion.Station`
        The ground station, whose ``minimum_elevation`` sets where a pass
        begins and ends.
    ax : `~matplotlib.axes.Axes`, optional
        Polar axes to draw on. By default a new figure is made.
    forceenv : `~tellurion.ForceEnvironment`, optional
        Force environment for the azimuth and elevation, as for
        `~tellurion.state_to_observation`: its Earth model places the
        station.
    start_marker : bool
        Mark where each pass begins with a circle. Default True.
    end_marker : bool
        Mark where each pass ends with a square. Default True.
    time_ticks : `~astropy.units.Quantity`, optional
        Draw a dot on the passes at this interval from the first state, for
        example ``1*u.min``, interpolated between states.
    time_labels : {"elapsed", "absolute", None}
        How to label the time ticks, as for `plot_groundtrack`.
    radec_grid : bool
        Draw lines of constant right ascension, every 2 hours and labeled
        where they cross the celestial equator, and of constant declination,
        every 30°, dashed in ochre. Default False.
    sun, moon : bool
        Mark the Sun, as a gold disk, and the Moon, as a grey one, where
        they are at ``grid_time``, if above the horizon. Default False.
    stars : bool or float
        Draw the stars above the horizon at ``grid_time``, as dots sized by
        brightness, with names for those brighter than magnitude 1. True
        draws stars to magnitude 3, about 170 in the whole sky; a number is
        the faintest magnitude to draw, up to 4. Default False.
    constellations : bool
        Draw the constellation figures above the horizon at ``grid_time``,
        as faint lines joining their stars. Default False.
    grid_time : `~astropy.time.Time`, optional
        The time for the RA/Dec grid, the Sun and Moon, the stars and the
        constellations, which move with the sky. By default the middle of
        the first pass.
    by_eye : bool
        Draw the part of each pass that can be seen without instruments
        three times as wide as the rest, with a legend. The source must be a
        result with the ``"visible by eye"`` event for the station. Default
        False.
    **style
        Passed to `~matplotlib.axes.Axes.plot` for the passes, for example
        ``label`` or ``color``. A ``label`` labels the last pass only.

    Returns
    -------
    `~matplotlib.axes.Axes`
        The polar axes.

    Raises
    ------
    ValueError
        If the satellite is never above the station's minimum elevation, or
        ``by_eye`` is True and the source lacks the event for the station.

    Notes
    -----
    Azimuth and elevation are geometric, from
    `~tellurion.state_to_observation`, without refraction or aberration.
    The RA/Dec grid is computed the same way, with Tellurion's Earth
    orientation data, for directions fixed in the GCRF, so that it lines up
    with the track; it is not an apparent-place sky chart. The Sun and the
    Moon are Orekit's, from its planetary ephemeris, seen from the station
    in the same way, so the Moon's parallax, up to about 1°, is included.
    A marker is the body's center; it isn't drawn to scale. The stars are
    from the Yale Bright Star Catalogue, with names from the IAU Catalog of
    Star Names, placed by their J2000 positions as fixed directions in the
    GCRF, like the grid, without proper motion. The constellation figures
    are d3-celestial's, after the IAU's constellation charts, with each
    line drawn as a great-circle arc. A pass that rises
    or sets between states begins or ends where the elevation crossing is
    interpolated, so sample often enough to follow a pass: every 30 s to a
    minute in low Earth orbit.
    """
    time_ticks = check_time_ticks(time_ticks, time_labels)
    states = state_series(source)
    kwargs = {} if forceenv is None else {"forceenv": forceenv}
    seen = tell.state_to_observation(states, station, **kwargs).obs
    azimuth = seen["azim"].to_value(u.deg)
    elevation = seen["elev"].to_value(u.deg)
    seconds = (states.time - states.time[0]).to_value(u.s)
    minimum = station.minimum_elevation.to_value(u.deg)
    passes = _passes(seconds, azimuth, elevation, minimum)
    if not passes:
        raise ValueError(
            f"the satellite is never above {station.name}'s minimum elevation"
            f" of {minimum:g}°; propagate over a pass"
        )

    seen_by_eye = by_eye_intervals(source, states, station, seconds) if by_eye else []

    ax = _sky_axes(ax, station, minimum)
    background = _background(radec_grid, sun, moon, stars, constellations)
    if background is not None:
        if grid_time is None:
            first = passes[0][0]
            grid_time = states.time[0] + (first[0] + first[-1]) / 2 * u.s
        _sky_background(ax, station, grid_time, forceenv, background)

    label = style.pop("label", None)
    shades = None
    for k, (s, a, e) in enumerate(passes):
        piece_style = dict(style)
        if k == len(passes) - 1 and label is not None:
            piece_style["label"] = label
        if shades is not None:
            piece_style["color"] = shades[k]
        (line,) = ax.plot(np.radians(a), 90 - e, zorder=3, **piece_style)
        if shades is None:
            shades = _shades(line.get_color(), len(passes))
            line.set_color(shades[0])
        color = shades[k]
        _mark_by_eye(ax, line, seen_by_eye, s, a, e)
        if start_marker:
            ax.plot(np.radians(a[0]), 90 - e[0], "o", color=color, zorder=4)
        if end_marker:
            ax.plot(np.radians(a[-1]), 90 - e[-1], "s", color=color, zorder=4)
        if time_ticks is not None:
            at = tick_times(seconds, time_ticks)
            at = at[(at >= s[0]) & (at <= s[-1])]
            ta, te = np.interp(at, s, a), np.interp(at, s, e)
            ax.plot(
                np.radians(ta),
                90 - te,
                "o",
                color=color,
                markersize=3,
                linestyle="none",
                zorder=4,
            )
            if time_labels is not None:
                for i, (t, x, y) in enumerate(zip(at, ta, te, strict=True)):
                    ax.annotate(
                        tick_label(
                            states, t, time_ticks, time_labels, i == 0 and k == 0
                        ),
                        (np.radians(x), 90 - y),
                        xytext=(3, 3),
                        textcoords="offset points",
                        fontsize=7,
                        color=color,
                    )
    if by_eye:
        _by_eye_legend(ax, line)
    return ax
