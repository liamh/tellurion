"""Animated tracks: the satellite moving over the map and across stations' skies."""

import base64
import importlib.util
import io
import re

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

import tellurion as tell

from ._states import state_series
from .groundtrack import (
    LAND_COLOR,
    MAP_TRACK_COLOR,
    WATER_COLOR,
    _interpolate_track,
    _is_cartopy_axes,
    _new_axes,
    _plot_split,
    plot_groundtrack,
    split_at_antimeridian,
)
from .passes import _access, _duration, _observe
from .skytrack import _background, _passes, _sky_axes, _sky_background


def _clock_label(states, seconds, span_unit, time_labels):
    if time_labels == "elapsed":
        return f"{(seconds * u.s).to_value(span_unit):.1f} {span_unit.to_string()}"
    return f"{(states.time[0] + seconds * u.s).utc.strftime('%Y-%m-%d %H:%M:%S')} UTC"


def _check_animation(
    frames, duration, time_labels, pass_slowdown, skip_gaps=None, grid_refresh=None
):
    """Check the options every animation shares; return the duration."""
    if time_labels not in ("elapsed", "absolute", None):
        raise ValueError(
            f"time_labels must be 'elapsed', 'absolute' or None, not {time_labels!r}"
        )
    if not isinstance(frames, (int, np.integer)) or frames < 2:
        raise ValueError(f"frames must be an integer of 2 or more, not {frames!r}")
    duration = u.Quantity(duration)
    if duration.unit.physical_type != "time" or duration <= 0:
        raise ValueError(f"duration must be a positive time, not {duration}")
    if not np.isscalar(pass_slowdown) or not pass_slowdown >= 1:
        raise ValueError(f"pass_slowdown must be 1 or more, not {pass_slowdown!r}")
    if skip_gaps is not None:
        skip_gaps = u.Quantity(skip_gaps)
        if skip_gaps.unit.physical_type != "time" or skip_gaps <= 0:
            raise ValueError(f"skip_gaps must be a positive time, not {skip_gaps}")
    if grid_refresh is not None:
        grid_refresh = u.Quantity(grid_refresh)
        if grid_refresh.unit.physical_type != "time" or grid_refresh <= 0:
            raise ValueError(
                f"grid_refresh must be a positive time or None, not {grid_refresh}"
            )
    return duration


def _gaps(seconds, skip_gaps):
    """The gaps between states longer than ``skip_gaps``, as (start, end) seconds."""
    if skip_gaps is None:
        return []
    longer = np.flatnonzero(np.diff(seconds) > u.Quantity(skip_gaps).to_value(u.s))
    return [(seconds[i], seconds[i + 1]) for i in longer]


def _frame_times(seconds, frames, intervals, slowdown, gaps=()):
    """The orbit time of each frame, in seconds after the first state.

    Frames are evenly spaced in time, except that within ``intervals``, the
    passes, time runs ``slowdown`` times slower, so the passes get that many
    times more frames, and ``gaps`` get no frames: time jumps across them.
    """
    if slowdown == 1:
        intervals = []
    if not intervals and not gaps:
        return np.linspace(seconds[0], seconds[-1], frames)
    edges = np.array([*intervals, *gaps], dtype=float).ravel()
    grid = np.unique(np.r_[seconds[0], seconds[-1], edges])
    grid = grid[(grid >= seconds[0]) & (grid <= seconds[-1])]
    middle = (grid[:-1] + grid[1:]) / 2
    rate = np.ones(middle.size)
    for start, stop in intervals:
        rate[(middle > start) & (middle < stop)] = slowdown
    for start, stop in gaps:
        rate[(middle > start) & (middle < stop)] = 0
    # Play time grows by slowdown for each second of a pass, by nothing in a
    # gap, and by one otherwise
    played = np.r_[0, np.cumsum(np.diff(grid) * rate)]
    if played[-1] == 0:
        raise ValueError("skip_gaps leaves no time to animate")
    # A gap adds no play time, so its two ends have the same play time: keep
    # the far end, so time jumps across the gap, but open on the first state
    keep = np.r_[np.diff(played) > 0, True]
    times = np.interp(np.linspace(0, played[-1], frames), played[keep], grid[keep])
    times[0] = seconds[0]
    return times


def _in_passes(t, intervals):
    return any(start <= t <= stop for start, stop in intervals)


def _span_unit(seconds):
    if seconds[-1] >= 3 * 86400:
        return u.day
    return u.hour if seconds[-1] >= 3 * 3600 else u.min


def _clock(ax, x, y, ha, va):
    return ax.text(
        x,
        y,
        "",
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=9,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
        zorder=6,
    )


def _all_passes(source, states, seconds, stations, forceenv):
    """Each station's passes, as (rise, set) seconds, from events if there are any."""
    return {
        station.name: _access(
            source, states, station, seconds, _observe(states, station, forceenv)
        )
        for station in stations
    }


def _groundtrack_layer(
    ax,
    states,
    seconds,
    earth_model,
    stations,
    visibility,
    cartopy,
    land,
    water,
    style,
):
    """Draw the faint ground track; return the axes, the track color and an update.

    The update takes an orbit time in seconds and draws the track flown so
    far and the satellite's marker, returning the artists it changed.
    """
    kwargs = {} if earth_model is None else {"earth_model": earth_model}
    track = tell.earth_fixed_to_geodetic(states, **kwargs)
    lon = track["longitude"].to_value(u.deg)
    lat = track["latitude"].to_value(u.deg)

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
    trail = []

    def update(t):
        for line in trail:
            line.remove()
        trail.clear()
        now_lon, now_lat = _interpolate_track(seconds, lon, lat, np.array([t]))
        flown = seconds < t
        tlon = np.r_[lon[flown], now_lon]
        tlat = np.r_[lat[flown], now_lat]
        if tlon.size > 1:
            trail.extend(
                _plot_split(ax, *split_at_antimeridian(tlon, tlat), extra, trail_style)
            )
        marker.set_data(now_lon, now_lat)
        return [*trail, marker]

    return ax, color, update


def _skytrack_layer(
    ax,
    states,
    seconds,
    station,
    forceenv,
    background,
    color,
    style,
    grid_refresh=None,
):
    """Draw a station's faint sky track; return the axes and an update.

    The update takes an orbit time in seconds and draws the passes flown so
    far, the satellite's marker while it is in view, and a line under the
    sky saying where it is or when it next rises.
    """
    observed = _observe(states, station, forceenv)
    minimum = station.minimum_elevation.to_value(u.deg)
    passes = _passes(
        seconds,
        observed["azim"].to_value(u.deg),
        observed["elev"].to_value(u.deg),
        minimum,
    )
    line_style = {k: v for k, v in style.items() if k not in ("alpha", "label")}
    ax = _sky_axes(ax, station, minimum)
    grid = {"time": None, "artists": []}
    refresh = None if grid_refresh is None else u.Quantity(grid_refresh).to_value(u.s)

    def draw_grid(t):
        """Draw the sky's background as it stands at ``t``, replacing the last.

        That's the constellations, the stars, the RA/Dec grid and the Sun
        and Moon, as asked for.
        """
        for artist in grid["artists"]:
            artist.remove()
        lines, texts, collections = len(ax.lines), len(ax.texts), len(ax.collections)
        _sky_background(ax, station, states.time[0] + t * u.s, forceenv, background)
        grid["artists"] = [
            *ax.lines[lines:],
            *ax.texts[texts:],
            *ax.collections[collections:],
        ]
        grid["time"] = t

    if background is not None:
        if refresh is None:
            # Fixed, as the sky stands in the middle of the first pass, as
            # plot_skytrack draws it
            draw_grid(
                (passes[0][0][0] + passes[0][0][-1]) / 2 if passes else seconds[-1] / 2
            )
        else:
            draw_grid(seconds[0])
    if color is None:
        color = line_style.get("color", "C0")
    line_style["color"] = color
    # The passes, all faint in one shade, to be drawn over as they are flown
    for _, a, e in passes:
        ax.plot(
            np.radians(a), 90 - e, zorder=2, alpha=style.get("alpha", 0.3), **line_style
        )

    trails = [ax.plot([], [], zorder=3, **line_style)[0] for _ in passes]
    (marker,) = ax.plot([], [], "o", color=color, markersize=7, zorder=5)
    status = ax.text(
        0.5, -0.1, "", transform=ax.transAxes, ha="center", va="top", fontsize=9
    )

    def update(t):
        changed = []
        if (
            background is not None
            and refresh is not None
            and abs(t - grid["time"]) > refresh
        ):
            # The sky has turned more than grid_refresh's worth: redraw it
            draw_grid(t)
            changed = list(grid["artists"])
        marker.set_data([], [])
        text = "No pass in this span" if not passes else "No more passes"
        for trail, (s, a, e) in zip(trails, passes, strict=True):
            if t < s[0]:
                trail.set_data([], [])
                if text == "No more passes":
                    text = f"Rises in {_duration(s[0] - t)}"
                continue
            flown = s <= t
            ta, te = a[flown], e[flown]
            if t <= s[-1]:
                now_a, now_e = np.interp(t, s, a), np.interp(t, s, e)
                ta, te = np.r_[ta, now_a], np.r_[te, now_e]
                marker.set_data([np.radians(now_a)], [90 - now_e])
                text = f"In view: elevation {now_e:.0f}°, azimuth {now_a % 360:.0f}°"
            trail.set_data(np.radians(ta), 90 - te)
        status.set_text(text)
        return [*changed, *trails, marker, status]

    return ax, update


def _animation(fig, updates, times, duration, clock, clock_text):
    frames = len(times)

    def draw(k):
        artists = []
        for update in updates:
            artists.extend(update(times[k]))
        if clock is not None:
            clock.set_text(clock_text(times[k]))
            artists.append(clock)
        return artists

    interval = duration.to_value(u.ms) / frames
    return FuncAnimation(fig, draw, frames=frames, interval=interval, repeat=True)


def _clock_text(states, seconds, time_labels, intervals, slowdown):
    span_unit = _span_unit(seconds)

    def text(t):
        label = _clock_label(states, t, span_unit, time_labels)
        if slowdown > 1 and _in_passes(t, intervals):
            label += f"\nslowed {slowdown:g}×"  # noqa: RUF001
        return label

    return text


def _check_stations(stations, at_least_one):
    if isinstance(stations, tell.Station):
        stations = [stations]
    stations = list(stations)
    if at_least_one and not stations:
        raise ValueError("give at least one station")
    names = [station.name for station in stations]
    if len(set(names)) != len(names):
        raise ValueError("station names must be unique")
    return stations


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
    pass_slowdown=1,
    skip_gaps=None,
    forceenv=None,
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
    pass_slowdown : float
        Run time this many times slower while any of ``stations`` can see
        the satellite, so its passes get more frames; the clock says so.
        Default 1, no slowdown.
    skip_gaps : `~astropy.units.Quantity`, optional
        Give no frames to gaps between states longer than this, for example
        ``1*u.hour``, so the clock jumps across them. By default every
        moment from the first state to the last gets its share of frames,
        and the satellite's position across a gap is interpolated. A
        propagation's result begins with the initial state, so propagating
        to times long after the epoch leaves such a gap.
    forceenv : `~tellurion.ForceEnvironment`, optional
        Force environment for finding the passes, as for
        `~tellurion.state_to_observation`.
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
    duration = _check_animation(frames, duration, time_labels, pass_slowdown, skip_gaps)
    stations = _check_stations(stations, at_least_one=False)
    states = state_series(source)
    seconds = (states.time - states.time[0]).to_value(u.s)
    ax, _, update = _groundtrack_layer(
        ax,
        states,
        seconds,
        earth_model,
        stations,
        visibility,
        cartopy,
        land,
        water,
        style,
    )
    intervals = []
    if pass_slowdown > 1:
        for found in _all_passes(source, states, seconds, stations, forceenv).values():
            intervals.extend(found)
    times = _frame_times(
        seconds, frames, intervals, pass_slowdown, _gaps(seconds, skip_gaps)
    )
    clock = None if time_labels is None else _clock(ax, 0.01, 0.98, "left", "top")
    return _animation(
        ax.figure,
        [update],
        times,
        duration,
        clock,
        _clock_text(states, seconds, time_labels, intervals, pass_slowdown),
    )


def animate_skytrack(
    source,
    station,
    *,
    frames=120,
    duration=10 * u.s,
    ax=None,
    forceenv=None,
    radec_grid=False,
    sun=False,
    moon=False,
    stars=False,
    constellations=False,
    grid_refresh=10 * u.min,
    time_labels="elapsed",
    pass_slowdown=1,
    skip_gaps=None,
    **style,
):
    """Animate a sky track: the satellite crossing a ground station's sky.

    Each frame is a moment of the orbit, evenly spaced from the first state
    to the last, as for `animate_groundtrack`. The passes are drawn faintly,
    as by `plot_skytrack`; on top of them, each pass is drawn as it is
    flown, behind a marker for the satellite while it is in view. A line
    under the sky gives the satellite's elevation and azimuth during a pass,
    and the time to the next rise between passes.

    Parameters
    ----------
    source : PropagationResult, PositionVelocityT or ephemeris table
        The states to animate, as for `plot_skytrack`.
    station : `~tellurion.Station`
        The ground station.
    frames, duration, time_labels
        As for `animate_groundtrack`.
    ax : `~matplotlib.axes.Axes`, optional
        Polar axes to draw on. By default a new figure is made.
    forceenv, radec_grid, sun, moon, stars, constellations
        As for `plot_skytrack`.
    grid_refresh : `~astropy.units.Quantity` or None
        Redraw the RA/Dec grid, the Sun and Moon, the stars and the
        constellations, as the sky stands at the frame's time, when they
        are more than this out of date. The sky turns 15° an hour, so the
        default, 10 minutes, keeps them within 2.5°, whether a pass lasts
        minutes, in low Earth orbit, or hours, in medium Earth orbit. None
        draws them once, for the middle of the first pass, as
        `plot_skytrack` does.
    pass_slowdown : float
        Run time this many times slower during the passes, so they get more
        frames; the clock says so. Default 1, no slowdown. A pass is a few
        minutes in low Earth orbit, so without it a long span may give a
        pass only a frame or two.
    skip_gaps : `~astropy.units.Quantity`, optional
        As for `animate_groundtrack`.
    **style
        Passed to `~matplotlib.axes.Axes.plot` for the passes, for example
        ``color``.

    Returns
    -------
    `~matplotlib.animation.FuncAnimation`
        The animation; see `animate_groundtrack`.

    Notes
    -----
    The satellite's azimuth and elevation between states are interpolated
    linearly, so sample often enough to follow a pass: every 20 or 30
    seconds in low Earth orbit.
    """
    duration = _check_animation(
        frames, duration, time_labels, pass_slowdown, skip_gaps, grid_refresh
    )
    states = state_series(source)
    seconds = (states.time - states.time[0]).to_value(u.s)
    ax, update = _skytrack_layer(
        ax,
        states,
        seconds,
        station,
        forceenv,
        _background(radec_grid, sun, moon, stars, constellations),
        style.get("color"),
        style,
        grid_refresh,
    )
    intervals = (
        _all_passes(source, states, seconds, [station], forceenv)[station.name]
        if pass_slowdown > 1
        else []
    )
    times = _frame_times(
        seconds, frames, intervals, pass_slowdown, _gaps(seconds, skip_gaps)
    )
    clock = None if time_labels is None else _clock(ax, -0.08, 1.08, "left", "top")
    return _animation(
        ax.figure,
        [update],
        times,
        duration,
        clock,
        _clock_text(states, seconds, time_labels, intervals, pass_slowdown),
    )


def animate_tracks(
    source,
    stations,
    *,
    frames=120,
    duration=10 * u.s,
    earth_model=None,
    forceenv=None,
    visibility=True,
    radec_grid=False,
    sun=False,
    moon=False,
    stars=False,
    constellations=False,
    grid_refresh=10 * u.min,
    time_labels="elapsed",
    pass_slowdown=1,
    skip_gaps=None,
    cartopy=None,
    land=LAND_COLOR,
    water=WATER_COLOR,
    **style,
):
    """Animate a ground track and the matching sky tracks together.

    One figure holds the ground track, with the stations and, by default,
    their visibility circles, and a sky track for each station, all played
    on one clock: as the satellite crosses a station's circle on the map, it
    crosses that station's sky. For one station the sky is beside the map;
    for several, they are in a row under it. The track has the same color
    in every panel.

    Parameters
    ----------
    source : PropagationResult, PositionVelocityT or ephemeris table
        The states to animate.
    stations : `~tellurion.Station` or sequence of them
        The ground stations, each with its own sky. Their names must be
        unique.
    frames, duration, time_labels
        As for `animate_groundtrack`.
    earth_model, cartopy, land, water
        As for `plot_groundtrack`.
    forceenv, radec_grid, sun, moon, stars, constellations
        As for `plot_skytrack`.
    grid_refresh : `~astropy.units.Quantity` or None
        As for `animate_skytrack`.
    visibility : bool
        Draw each station's visibility circle on the map. Default True.
    pass_slowdown : float
        Run time this many times slower while any station can see the
        satellite; the clock says so. Default 1, no slowdown.
    skip_gaps : `~astropy.units.Quantity`, optional
        As for `animate_groundtrack`.
    **style
        Passed to `~matplotlib.axes.Axes.plot` for the tracks, for example
        ``color``.

    Returns
    -------
    `~matplotlib.animation.FuncAnimation`
        The animation; see `animate_groundtrack`. Its figure is
        ``anim._fig``.
    """
    duration = _check_animation(
        frames, duration, time_labels, pass_slowdown, skip_gaps, grid_refresh
    )
    stations = _check_stations(stations, at_least_one=True)
    background = _background(radec_grid, sun, moon, stars, constellations)
    states = state_series(source)
    seconds = (states.time - states.time[0]).to_value(u.s)

    count = len(stations)
    if count == 1:
        fig = plt.figure(figsize=(12, 4.6), layout="constrained")
        grid = fig.add_gridspec(1, 2, width_ratios=[2.2, 1])
        map_spec, sky_specs = grid[0, 0], [grid[0, 1]]
    else:
        fig = plt.figure(figsize=(max(9, 3.6 * count), 4.6 + 3.8), layout="constrained")
        grid = fig.add_gridspec(2, count, height_ratios=[4.6, 3.8])
        map_spec, sky_specs = grid[0, :], [grid[1, k] for k in range(count)]
    if cartopy is None:
        cartopy = importlib.util.find_spec("cartopy") is not None
    map_ax = _new_axes(cartopy, land, water, fig=fig, spec=map_spec)
    track_style = dict(style)
    if cartopy and (land is not None or water is not None):
        track_style.setdefault("color", MAP_TRACK_COLOR)

    map_ax, color, map_update = _groundtrack_layer(
        map_ax,
        states,
        seconds,
        earth_model,
        stations,
        visibility,
        cartopy,
        land,
        water,
        track_style,
    )
    updates = [map_update]
    for spec, station in zip(sky_specs, stations, strict=True):
        sky_ax = fig.add_subplot(spec, projection="polar")
        _, update = _skytrack_layer(
            sky_ax,
            states,
            seconds,
            station,
            forceenv,
            background,
            color,
            track_style,
            grid_refresh,
        )
        updates.append(update)

    intervals = []
    if pass_slowdown > 1:
        for found in _all_passes(source, states, seconds, stations, forceenv).values():
            intervals.extend(found)
    times = _frame_times(
        seconds, frames, intervals, pass_slowdown, _gaps(seconds, skip_gaps)
    )
    clock = None if time_labels is None else _clock(map_ax, 0.01, 0.98, "left", "top")
    return _animation(
        fig,
        updates,
        times,
        duration,
        clock,
        _clock_text(states, seconds, time_labels, intervals, pass_slowdown),
    )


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
