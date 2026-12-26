"""Animated ground tracks: the satellite moving over the map."""

import base64
import io
import re

import astropy.units as u
import numpy as np
from matplotlib.animation import FuncAnimation

import tellurion as tell

from ._states import state_series
from .groundtrack import (
    LAND_COLOR,
    WATER_COLOR,
    _interpolate_track,
    _is_cartopy_axes,
    _plot_split,
    plot_groundtrack,
    split_at_antimeridian,
)


def _clock_label(states, seconds, span_unit, time_labels):
    if time_labels == "elapsed":
        return f"{(seconds * u.s).to_value(span_unit):.1f} {span_unit.to_string()}"
    return f"{(states.time[0] + seconds * u.s).utc.strftime('%Y-%m-%d %H:%M:%S')} UTC"


def animate_groundtrack(
    source,
    *,
    frames=120,
    duration=10 * u.s,
    ax=None,
    earth_model=None,
    stations=(),
    visibility=False,
    time_labels="elapsed",
    cartopy=None,
    land=LAND_COLOR,
    water=WATER_COLOR,
    **style,
):
    """Animate a ground track: the satellite moving along it over the map.

    Each frame is a moment of the orbit, evenly spaced from the first state
    to the last, so the animation plays the orbit's time in ``duration``.
    The whole track is drawn faintly; on top of it, the track flown so far
    grows behind a marker for the satellite, and a clock shows the time.

    Parameters
    ----------
    source : PropagationResult, PositionVelocityT or ephemeris table
        The states to animate, as for `plot_groundtrack`.
    frames : int
        The number of frames. Default 120. In a notebook player each frame
        is stored as an image, so more frames make a larger page.
    duration : `~astropy.units.Quantity`
        How long the animation plays, at normal speed. Default 10 s.
    ax : `~matplotlib.axes.Axes`, optional
        Axes to draw on, plain or Cartopy. By default a new figure is made,
        as by `plot_groundtrack`.
    earth_model, stations, visibility, cartopy, land, water
        As for `plot_groundtrack`.
    time_labels : {"elapsed", "absolute", None}
        The clock: ``"elapsed"`` (the default), time since the first state;
        ``"absolute"``, the UTC time; or None for no clock.
    **style
        Passed to `~matplotlib.axes.Axes.plot` for the track, for example
        ``color``.

    Returns
    -------
    `~matplotlib.animation.FuncAnimation`
        The animation. In a notebook, `player` turns it into a player with
        a slider and buttons to play, pause and step.
        ``anim.save("track.mp4")`` writes a video if ffmpeg is installed,
        and ``plt.show()`` plays it in a window.

    Notes
    -----
    The satellite's position between states is interpolated linearly, as
    for the time ticks of `plot_groundtrack`, so sample often enough that it
    moves little between them.
    """
    if time_labels not in ("elapsed", "absolute", None):
        raise ValueError(
            f"time_labels must be 'elapsed', 'absolute' or None, not {time_labels!r}"
        )
    if not isinstance(frames, (int, np.integer)) or frames < 2:
        raise ValueError(f"frames must be an integer of 2 or more, not {frames!r}")
    duration = u.Quantity(duration)
    if duration.unit.physical_type != "time" or duration <= 0:
        raise ValueError(f"duration must be a positive time, not {duration}")

    states = state_series(source)
    kwargs = {} if earth_model is None else {"earth_model": earth_model}
    track = tell.earth_fixed_to_geodetic(states, **kwargs)
    lon = track["longitude"].to_value(u.deg)
    lat = track["latitude"].to_value(u.deg)
    seconds = (states.time - states.time[0]).to_value(u.s)

    # The whole track, faint, with the map, stations and circles under it
    faint = dict(style)
    faint.setdefault("alpha", 0.3)
    before = 0 if ax is None else len(ax.lines)
    ax = plot_groundtrack(
        states,
        ax=ax,
        earth_model=earth_model,
        stations=stations,
        end_marker=False,
        visibility=visibility,
        cartopy=cartopy,
        land=land,
        water=water,
        **faint,
    )
    color = ax.lines[before].get_color()
    extra = {}
    if _is_cartopy_axes(ax):
        import cartopy.crs as ccrs  # noqa: PLC0415 (optional dependency)

        extra["transform"] = ccrs.PlateCarree()

    trail_style = {k: v for k, v in style.items() if k not in ("alpha", "label")}
    trail_style["color"] = color
    (marker,) = ax.plot([], [], "o", color=color, markersize=7, zorder=5, **extra)
    clock = None
    if time_labels is not None:
        clock = ax.text(
            0.01,
            0.98,
            "",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9,
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
            zorder=6,
        )
    span_unit = (
        u.day
        if seconds[-1] >= 3 * 86400
        else (u.hour if seconds[-1] >= 3 * 3600 else u.min)
    )
    times = np.linspace(seconds[0], seconds[-1], frames)
    now_lon, now_lat = _interpolate_track(seconds, lon, lat, times)
    trail = []

    def draw(k):
        for line in trail:
            line.remove()
        trail.clear()
        flown = seconds < times[k]
        tlon = np.r_[lon[flown], now_lon[k]]
        tlat = np.r_[lat[flown], now_lat[k]]
        if tlon.size > 1:
            trail.extend(
                _plot_split(ax, *split_at_antimeridian(tlon, tlat), extra, trail_style)
            )
        marker.set_data([now_lon[k]], [now_lat[k]])
        if clock is not None:
            clock.set_text(_clock_label(states, times[k], span_unit, time_labels))
        return [*trail, marker] + ([clock] if clock is not None else [])

    interval = duration.to_value(u.ms) / frames
    return FuncAnimation(ax.figure, draw, frames=frames, interval=interval, repeat=True)


_PNG_FRAME = re.compile(r"data:image/png;base64,([A-Za-z0-9+/=\\\n]+)")


def _palette_frames(html, colors):
    """Store each PNG frame of a player with a palette of ``colors`` colors."""
    from PIL import Image  # noqa: PLC0415 (a Matplotlib dependency)

    def shrink(match):
        data = base64.b64decode(match.group(1).replace("\\", "").replace("\n", ""))
        frame = Image.open(io.BytesIO(data)).convert("RGB")
        frame = frame.quantize(
            colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
        )
        buffer = io.BytesIO()
        frame.save(buffer, format="PNG", optimize=True)
        return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()

    return _PNG_FRAME.sub(shrink, html)


def player(anim, *, colors=64, dpi=72, loop=True):
    """Return an animation as a player for a notebook or a web page.

    The player has the standard controls: a slider to move through the
    frames, and buttons to play, pause, step and change the speed. Each
    frame is stored in it as a PNG image. With a palette of 64 colors, which
    a map with a few fills and lines doesn't visibly lose, a 120-frame map
    animation is about 3 MB, a quarter of its size in full color.

    Parameters
    ----------
    anim : `~matplotlib.animation.Animation`
        The animation, for example from `animate_groundtrack`.
    colors : int or None
        The number of colors in each frame's palette, up to 256; None keeps
        full color. Default 64.
    dpi : float
        Resolution of the frames, in dots per inch. Default 72.
    loop : bool
        Whether the player starts set to loop. Default True.

    Returns
    -------
    `IPython.display.HTML` or str
        The player, which a notebook displays; a string of HTML if IPython
        isn't installed. The animation's figure is closed, so that a
        notebook doesn't also show it as a still image.
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415

    if colors is not None and not (
        isinstance(colors, (int, np.integer)) and 2 <= colors <= 256
    ):
        raise ValueError(f"colors must be from 2 to 256, or None, not {colors!r}")
    with plt.rc_context({"animation.frame_format": "png", "savefig.dpi": dpi}):
        html = anim.to_jshtml(default_mode="loop" if loop else "once")
    if colors is not None:
        html = _palette_frames(html, colors)
    # Matplotlib keeps an animation's figure only as this private attribute
    plt.close(anim._fig)
    try:
        from IPython.display import HTML  # noqa: PLC0415
    except ImportError:
        return html
    return HTML(html)
