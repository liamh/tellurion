"""Orbits in 3D around the Earth, drawn with Plotly."""

import importlib.util

import astropy.units as u
import numpy as np

import tellurion as tell
from tellurion.core.geodetic import DEFAULT_EARTH_MODEL

from ._states import state_series
from .groundtrack import LAND_COLOR, MAP_TRACK_COLOR, WATER_COLOR

_GCRF = tell.FrameDescriptor("Earth", "GCRF")
_ITRF = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)
_FRAME_CHOICES = ("inertial", "earth-fixed")


def _plot_frame(states, frame, fig):
    """The frame to draw in, as a `~tellurion.FrameDescriptor`.

    An inertial plot keeps the states' own frame when it is an Earth-centered
    inertial one, such as EME2000 or GCRF, and otherwise uses the GCRF, as
    the Earth must be at the origin. A figure from an earlier call keeps its
    frame, so that every orbit on it is drawn in one frame.
    """
    if frame not in _FRAME_CHOICES:
        raise ValueError(f"frame must be 'inertial' or 'earth-fixed', not {frame!r}")
    stored = None if fig is None else (fig.layout.meta or {}).get("tellurion_frame")
    if stored is not None:
        origin, axes, kind = stored
        descriptor = tell.FrameDescriptor(origin, axes, tell.FrameKind(kind))
        is_fixed = descriptor.kind is tell.FrameKind.BODY_FIXED
        if is_fixed != (frame == "earth-fixed"):
            raise ValueError(
                f"the figure is drawn in {descriptor.axes}; pass"
                f" frame={'earth-fixed' if is_fixed else 'inertial'!r} to add to it"
            )
        return descriptor
    if frame == "earth-fixed":
        return _ITRF
    own = states.frame
    if (
        own is not None
        and own.kind is tell.FrameKind.INERTIAL
        and own.origin.strip().casefold() == "earth"
    ):
        return own
    return _GCRF


EARTH_COLOR = "#cfdfee"
GRID_COLOR = "#8a9bb0"
COAST_COLOR = "#5b6b7d"
ORBIT_COLOR = "#1f77b4"

# Lines on the Earth's surface are drawn this much above it, so the surface
# doesn't hide them
_LIFT = 1.002

# The surface's grid, in degrees, of an animated Earth that turns: each turn
# adds the whole Earth to the figure
_TURNING_STEP = 3


def _check_plotly():
    try:
        import plotly.graph_objects as go  # noqa: PLC0415 (optional dependency)
    except ImportError as exc:
        raise ImportError(
            'plot_orbit3d needs Plotly: pip install "tellurion[plot]"'
        ) from exc
    return go


def _surface_points(latitude, longitude, earth_model, lift=1.0):
    """Earth-fixed points (km) on the ellipsoid, scaled by ``lift``."""
    xyz = tell.geodetic_to_earth_fixed(
        tell.lla(latitude * u.deg, longitude * u.deg, 0 * u.m),
        earth_model=earth_model,
    )
    return xyz.to_value(u.km) * lift


def _rotation(time, frame):
    """The rotation from the Earth-fixed ITRF to ``frame`` at ``time``.

    Both frames are centered on the Earth, so at one instant the change
    from one to the other is a rotation; three axis directions give it.
    """
    if frame.kind is tell.FrameKind.BODY_FIXED:
        return np.eye(3)
    axes = tell.pvtcart(np.eye(3) * 1e4 * u.km, time + np.zeros(3) * u.s, frame=_ITRF)
    turned = tell.transform_state(axes, frame).position_vector.to_value(u.km)
    # Column k is where the ITRF's k-th axis points in ``frame``
    return turned.T / 1e4


def _to_frame(xyz, rotation):
    """Earth-fixed points (km, shape (..., 3)) turned by ``rotation``."""
    return xyz @ rotation.T


def _land_mask(latitude, longitude):
    """Whether each point is on land, from Natural Earth's 1:110m land.

    The same land as the filled ground-track maps, through Cartopy.
    """
    import shapely  # noqa: PLC0415 (optional dependency, with Cartopy)
    from cartopy.io import shapereader  # noqa: PLC0415 (optional dependency)

    path = shapereader.natural_earth(
        resolution="110m", category="physical", name="land"
    )
    land = shapely.unary_union(list(shapereader.Reader(path).geometries()))
    return shapely.contains_xy(land, longitude, latitude)


def _polylines(lines):
    """Join (n, 3) arrays into one array, with NaN rows between them."""
    gap = np.full((1, 3), np.nan)
    return np.concatenate([part for line in lines for part in (line, gap)])


def _graticule(earth_model, step=30):
    """Lines of constant latitude and longitude, every ``step`` degrees."""
    lon = np.linspace(-180, 180, 181)
    lat = np.linspace(-90, 90, 91)
    lines = [
        _surface_points(np.full(lon.size, phi), lon, earth_model, _LIFT)
        for phi in range(-90 + step, 90, step)
    ]
    lines += [
        _surface_points(lat, np.full(lat.size, lam), earth_model, _LIFT)
        for lam in range(-180, 180, step)
    ]
    return _polylines(lines)


def _coastlines(earth_model):
    """Natural Earth's 1:110m coastlines, from Cartopy, on the ellipsoid."""
    from cartopy.io import shapereader  # noqa: PLC0415 (optional dependency)

    path = shapereader.natural_earth(
        resolution="110m", category="physical", name="coastline"
    )
    lines = []
    for geometry in shapereader.Reader(path).geometries():
        parts = getattr(geometry, "geoms", [geometry])
        for part in parts:
            lon, lat = np.asarray(part.coords).T
            lines.append(_surface_points(lat, lon, earth_model, _LIFT))
    return _polylines(lines)


def _line(go, xyz, **kwargs):
    return go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="lines", **kwargs)


class _Earth:
    """The Earth to draw, worked out once in Earth-fixed coordinates.

    Its surface, with land and water, its grid and its coastlines; `traces`
    turns them into a frame with a rotation, which is all an animation
    needs to turn the Earth.
    """

    def __init__(self, earth_model, land, water, coastlines, step=1):
        lat, lon = np.meshgrid(
            np.linspace(-90, 90, round(180 / step) + 1),
            np.linspace(-180, 180, round(360 / step) + 1),
        )
        self.surface = _surface_points(lat, lon, earth_model)
        self.sea = EARTH_COLOR if water is None else water
        self.filled = (
            land is not None and importlib.util.find_spec("cartopy") is not None
        )
        self.on_land = (
            _land_mask(lat, lon) if self.filled else np.zeros(lat.shape, bool)
        )
        self.shore = land if self.filled else self.sea
        self.grid = _graticule(earth_model)
        if coastlines is None:
            coastlines = importlib.util.find_spec("cartopy") is not None
        self.coast = _coastlines(earth_model) if coastlines else None

    def turned(self, go, rotation):
        """Only the positions of the Earth's traces, turned by ``rotation``.

        For an animation's key frames, which need nothing else: the colors
        and styles stay as the figure first drew them. Four-byte floats, a
        few meters' precision, keep the figure small.
        """
        parts = [self.surface, self.grid]
        if self.coast is not None:
            parts.append(self.coast)
        out = []
        for k, part in enumerate(parts):
            xyz = _to_frame(part, rotation).astype(np.float32)
            kind = go.Surface if k == 0 else go.Scatter3d
            out.append(kind(x=xyz[..., 0], y=xyz[..., 1], z=xyz[..., 2]))
        return out

    def traces(self, go, rotation):
        """The Earth's traces, turned by ``rotation``.

        In four-byte floats, a few meters' precision, and the land as one
        byte a point, to keep the figure small.
        """
        surface = _to_frame(self.surface, rotation).astype(np.float32)
        traces = [
            go.Surface(
                x=surface[..., 0],
                y=surface[..., 1],
                z=surface[..., 2],
                surfacecolor=self.on_land.astype(np.uint8),
                cmin=0,
                cmax=1,
                colorscale=[
                    [0, self.sea],
                    [0.5, self.sea],
                    [0.5, self.shore],
                    [1, self.shore],
                ],
                showscale=False,
                hoverinfo="skip",
                name="Earth",
                lighting={"ambient": 0.9, "diffuse": 0.15, "specular": 0.02},
            ),
            _line(
                go,
                _to_frame(self.grid, rotation).astype(np.float32),
                line={"color": GRID_COLOR, "width": 1},
                hoverinfo="skip",
                showlegend=False,
                name="Earth grid",
            ),
        ]
        if self.coast is not None:
            traces.append(
                _line(
                    go,
                    _to_frame(self.coast, rotation).astype(np.float32),
                    line={"color": COAST_COLOR, "width": 2},
                    hoverinfo="skip",
                    showlegend=False,
                    name="coastlines",
                )
            )
        return traces


def plot_orbit3d(
    source,
    *,
    fig=None,
    frame="inertial",
    earth=True,
    coastlines=None,
    land=LAND_COLOR,
    water=WATER_COLOR,
    earth_model=None,
    earth_time=None,
    start_marker=True,
    end_marker=True,
    name=None,
    color=None,
):
    """Plot an orbit in 3D around the Earth, interactively, with Plotly.

    The figure can be turned and zoomed with the mouse, in Jupyter and in
    HTML exported with ``fig.write_html``. Distances are in kilometers.

    Parameters
    ----------
    source : PropagationResult, PositionVelocityT or ephemeris table
        The states to plot, as for `plot_groundtrack`. Their frame must be
        known, as it is for propagation results.
    fig : `plotly.graph_objects.Figure`, optional
        A figure from an earlier call to add the orbit to, to draw several
        orbits together, in that figure's frame; the Earth is drawn only
        once. By default a new figure is made.
    frame : {"inertial", "earth-fixed"}
        Draw the orbit in an inertial frame, the default, where it is a
        nearly closed curve, or in the Earth-fixed ITRF, where it winds
        around the turning Earth. The inertial frame is the states' own
        when it is an Earth-centered inertial one, such as EME2000 or GCRF,
        and otherwise the GCRF; the axes are labeled with it. When ``fig``
        is given, the orbit is drawn in the figure's frame.
    earth : bool
        Draw the Earth: its ellipsoid, with lines of latitude and longitude
        every 30°. Default True.
    coastlines : bool, optional
        Draw the coastlines on the Earth, from Natural Earth through
        Cartopy, which downloads them the first time. By default they are
        drawn if Cartopy is installed; the ``maps`` extra installs it.
    land, water : color or None
        Colors for the Earth's land and water, as for the filled ground-track
        maps: by default the same subtle tan and pale blue. The land is
        Natural Earth's, through Cartopy, which downloads it the first time;
        without Cartopy, or with ``land=None``, the whole Earth is the water
        color, and with ``water=None`` it is a pale grey-blue.
    earth_model : str, optional
        The ellipsoid to draw, as for `~tellurion.geodetic_to_earth_fixed`:
        ``"iers2010"`` (the default) or ``"wgs84"``.
    earth_time : `~astropy.time.Time`, optional
        In the inertial frame, the time at which the Earth is drawn, turned
        as it stands then: by default the first state's time. Ignored in
        the Earth-fixed frame.
    start_marker, end_marker : bool
        Mark the first state with a circle and the last with a square.
        Default True.
    name : str, optional
        The orbit's name in the legend and hover text. Default "orbit".
    color : str, optional
        The orbit's color. By default, for the first orbit in a figure, dark
        purple when the land is filled, as on the filled ground-track maps,
        and blue otherwise; Plotly's next color for each one after.

    Returns
    -------
    `plotly.graph_objects.Figure`
        The figure.

    Notes
    -----
    In the inertial frame, the Earth is drawn as it stands at
    ``earth_time``: its grid and coastlines are placed with Tellurion's
    Earth orientation, as the ground tracks are, so the orbit passes over
    the right places at that time. The Earth turns under the orbit at about
    15° an hour, so at other times the drawn Earth is that far behind.
    """
    go = _check_plotly()
    if earth_model is None:
        earth_model = DEFAULT_EARTH_MODEL
    states = state_series(source)
    descriptor = _plot_frame(states, frame, fig)
    if states.frame == descriptor:
        xyz = states.position_vector.to_value(u.km)
    else:
        xyz = tell.transform_state(states, descriptor).position_vector.to_value(u.km)
    if earth_time is None:
        earth_time = states.time[0]
    rotation = _rotation(earth_time, descriptor)

    new = fig is None
    if new:
        fig = go.Figure()
    has_earth = any(trace.name == "Earth" for trace in fig.data)
    filled = False
    if earth and not has_earth:
        # A point every degree, so the land follows the coastlines closely
        globe = _Earth(earth_model, land, water, coastlines, step=1)
        filled = globe.filled
        for trace in globe.traces(go, rotation):
            fig.add_trace(trace)

    if name is None:
        name = "orbit"
    if color is None:
        orbits = [t for t in fig.data if getattr(t, "meta", None) == "orbit"]
        if not orbits:
            color = MAP_TRACK_COLOR if filled else ORBIT_COLOR
        else:
            palette = fig.layout.template.layout.colorway or (ORBIT_COLOR,)
            color = palette[len(orbits) % len(palette)]
    times = [t.strftime("%Y-%m-%d %H:%M:%S") for t in states.time.utc.datetime]
    fig.add_trace(
        go.Scatter3d(
            x=xyz[:, 0],
            y=xyz[:, 1],
            z=xyz[:, 2],
            mode="lines",
            line={"color": color, "width": 4},
            name=name,
            meta="orbit",
            text=times,
            hovertemplate=(
                f"{name}<br>%{{text}} UTC<br>"
                "x %{x:.0f} km<br>y %{y:.0f} km<br>z %{z:.0f} km<extra></extra>"
            ),
        )
    )
    for show, index, symbol, label in (
        (start_marker, 0, "circle", "start"),
        (end_marker, -1, "square", "end"),
    ):
        if show:
            fig.add_trace(
                go.Scatter3d(
                    x=[xyz[index, 0]],
                    y=[xyz[index, 1]],
                    z=[xyz[index, 2]],
                    mode="markers",
                    marker={"color": color, "size": 5, "symbol": symbol},
                    name=f"{name} {label}",
                    showlegend=False,
                    text=[times[index]],
                    hovertemplate=f"{name} {label}<br>%{{text}} UTC<extra></extra>",
                )
            )

    if new:
        fig.update_layout(_layout(descriptor))
    return fig


def _layout(descriptor):
    """A new figure's layout: the scene, labeled with the frame it's in."""
    return {
        "meta": {
            "tellurion_frame": [
                descriptor.origin,
                descriptor.axes,
                descriptor.kind.value,
            ]
        },
        "scene": {
            "aspectmode": "data",
            "xaxis_title": f"x, {descriptor.axes} (km)",
            "yaxis_title": f"y, {descriptor.axes} (km)",
            "zaxis_title": f"z, {descriptor.axes} (km)",
        },
        "margin": {"l": 0, "r": 0, "t": 30, "b": 0},
        "legend": {"x": 0.01, "y": 0.99},
    }


def animate_orbit3d(
    source,
    *,
    frames=120,
    duration=10 * u.s,
    frame="inertial",
    earth=True,
    coastlines=None,
    land=LAND_COLOR,
    water=WATER_COLOR,
    earth_model=None,
    earth_refresh=10 * u.min,
    time_labels="elapsed",
    skip_gaps=None,
    name=None,
    color=None,
):
    """Animate an orbit in 3D around the Earth, with Plotly.

    The orbit is drawn faintly, as by `plot_orbit3d`; over it, a marker for
    the satellite flies along it, drawing the orbit as it goes, with a
    clock. The figure has a play button and a time slider, and can be
    turned and zoomed while it plays, in Jupyter and in HTML exported with
    ``fig.write_html``.

    Parameters
    ----------
    source : PropagationResult, PositionVelocityT or ephemeris table
        The states to animate, as for `plot_orbit3d`.
    frames, duration, time_labels, skip_gaps
        As for `animate_groundtrack`: the number of frames, evenly spaced
        from the first state to the last, how long the animation plays, the
        clock, and gaps between states to jump across.
    frame, earth, coastlines, land, water, earth_model, name, color
        As for `plot_orbit3d`.
    earth_refresh : `~astropy.units.Quantity` or None
        In an inertial frame, turn the Earth, as it stands at the frame's
        time, when it is more than this out of date. The Earth turns 15° an
        hour, so the default, 10 minutes, keeps it within 2.5°. Its surface
        is then drawn every 2° rather than every degree, to keep the figure
        small. None draws the Earth once, as it stands at the first state,
        as `plot_orbit3d` does. Ignored in the Earth-fixed frame, where the
        Earth stands still.

    Returns
    -------
    `plotly.graph_objects.Figure`
        The figure, with its animation frames.

    Notes
    -----
    The satellite's position between states is interpolated linearly, so
    sample often enough that the orbit looks smooth: every minute or so in
    low Earth orbit.

    Each turn of the Earth adds the whole Earth to the figure, so a long
    span with a short ``earth_refresh`` makes a large file; a turning Earth
    over a few revolutions in low Earth orbit is a few megabytes.
    """
    from .animation import (  # noqa: PLC0415 (avoids a circular import)
        _check_animation,
        _clock_text,
        _frame_times,
        _gaps,
    )

    go = _check_plotly()
    duration = _check_animation(
        frames, duration, time_labels, 1, skip_gaps, earth_refresh
    )
    if earth_model is None:
        earth_model = DEFAULT_EARTH_MODEL
    states = state_series(source)
    descriptor = _plot_frame(states, frame, None)
    if states.frame == descriptor:
        xyz = states.position_vector.to_value(u.km)
    else:
        xyz = tell.transform_state(states, descriptor).position_vector.to_value(u.km)
    seconds = (states.time - states.time[0]).to_value(u.s)
    times = _frame_times(seconds, frames, [], 1, _gaps(seconds, skip_gaps))
    clock = (
        None
        if time_labels is None
        else _clock_text(states, seconds, time_labels, [], 1)
    )
    turning = (
        earth
        and descriptor.kind is not tell.FrameKind.BODY_FIXED
        and earth_refresh is not None
    )

    fig = go.Figure()
    fig.update_layout(_layout(descriptor))
    filled = False
    earth_count = 0
    if earth:
        globe = _Earth(
            earth_model, land, water, coastlines, step=_TURNING_STEP if turning else 1
        )
        filled = globe.filled
        start = globe.traces(go, _rotation(states.time[0], descriptor))
        earth_count = len(start)
        for trace in start:
            fig.add_trace(trace)
    if name is None:
        name = "orbit"
    if color is None:
        color = MAP_TRACK_COLOR if filled else ORBIT_COLOR
    fig.add_trace(
        go.Scatter3d(
            x=xyz[:, 0],
            y=xyz[:, 1],
            z=xyz[:, 2],
            mode="lines",
            line={"color": color, "width": 3},
            opacity=0.3,
            name=name,
            hoverinfo="skip",
        )
    )
    trail_index, marker_index = earth_count + 1, earth_count + 2
    fig.add_trace(
        go.Scatter3d(
            x=[],
            y=[],
            z=[],
            mode="lines",
            line={"color": color, "width": 5},
            showlegend=False,
            hoverinfo="skip",
            name=f"{name} flown",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[],
            y=[],
            z=[],
            mode="markers",
            marker={"color": color, "size": 6},
            showlegend=False,
            hoverinfo="skip",
            name=f"{name} now",
        )
    )

    def at(t):
        return np.array([np.interp(t, seconds, xyz[:, k]) for k in range(3)])

    def clock_layout(t):
        if clock is None:
            return {}
        return {
            "annotations": [
                {
                    "text": clock(t).replace("\n", "<br>"),
                    "x": 0.99,
                    "y": 0.99,
                    "xref": "paper",
                    "yref": "paper",
                    "xanchor": "right",
                    "yanchor": "top",
                    "showarrow": False,
                    "align": "right",
                    "bgcolor": "rgba(255, 255, 255, 0.8)",
                }
            ]
        }

    refresh = None if not turning else u.Quantity(earth_refresh).to_value(u.s)
    animation_frames, names = [], []
    earth_time, base = None, None
    for k, t in enumerate(times):
        if turning and (earth_time is None or abs(t - earth_time) > refresh):
            # The Earth has turned more than earth_refresh's worth: a new
            # key frame holds it, and the frames that follow build on it
            earth_time, base = t, f"earth {len(animation_frames)}"
            rotation = _rotation(states.time[0] + t * u.s, descriptor)
            animation_frames.append(
                go.Frame(
                    name=base,
                    data=globe.turned(go, rotation),
                    traces=list(range(earth_count)),
                )
            )
        flown = seconds <= t
        now = at(t)
        trail = np.vstack([xyz[flown], now])
        animation_frames.append(
            go.Frame(
                name=str(k),
                data=[
                    go.Scatter3d(x=trail[:, 0], y=trail[:, 1], z=trail[:, 2]),
                    go.Scatter3d(x=[now[0]], y=[now[1]], z=[now[2]]),
                ],
                traces=[trail_index, marker_index],
                layout=clock_layout(t),
                baseframe=base,
            )
        )
        names.append(str(k))
    fig.frames = animation_frames
    first = next(f for f in animation_frames if f.name == "0")
    fig.update_traces(
        selector={"name": f"{name} flown"}, **first.data[0].to_plotly_json()
    )
    fig.update_traces(
        selector={"name": f"{name} now"}, **first.data[1].to_plotly_json()
    )
    fig.update_layout(clock_layout(times[0]))

    step = duration.to_value(u.ms) / frames
    play = {
        "frame": {"duration": step, "redraw": True},
        "transition": {"duration": 0},
        "fromcurrent": True,
        "mode": "immediate",
    }
    fig.update_layout(
        updatemenus=[
            {
                "type": "buttons",
                "direction": "left",
                "x": 0.01,
                "y": 0.02,
                "xanchor": "left",
                "yanchor": "bottom",
                "buttons": [
                    {"label": "Play", "method": "animate", "args": [names, play]},
                    {
                        "label": "Pause",
                        "method": "animate",
                        "args": [
                            [None],
                            {
                                "frame": {"duration": 0, "redraw": False},
                                "mode": "immediate",
                            },
                        ],
                    },
                ],
            }
        ],
        sliders=[
            {
                "x": 0.15,
                "len": 0.84,
                "y": 0.02,
                "yanchor": "bottom",
                "currentvalue": {"visible": False},
                "steps": [
                    {
                        "label": "",
                        "method": "animate",
                        "args": [
                            [frame_name],
                            {
                                "frame": {"duration": 0, "redraw": True},
                                "transition": {"duration": 0},
                                "mode": "immediate",
                            },
                        ],
                    }
                    for frame_name in names
                ],
            }
        ],
    )
    return fig
