"""Orbits in 3D around the Earth, drawn with Plotly."""

import importlib.util

import astropy.units as u
import numpy as np

import tellurion as tell
from tellurion.core.geodetic import DEFAULT_EARTH_MODEL

from ._states import state_series

_FRAMES = {
    "inertial": ("GCRF", tell.FrameDescriptor("Earth", "GCRF")),
    "earth-fixed": (
        "ITRF",
        tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED),
    ),
}

EARTH_COLOR = "#cfdfee"
GRID_COLOR = "#8a9bb0"
COAST_COLOR = "#5b6b7d"
ORBIT_COLOR = "#1f77b4"

# Lines on the Earth's surface are drawn this much above it, so the surface
# doesn't hide them
_LIFT = 1.002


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


def _to_frame(xyz, time, frame):
    """Earth-fixed points (km, shape (..., 3)) in ``frame`` at ``time``."""
    if frame == "earth-fixed":
        return xyz
    flat = xyz.reshape(-1, 3)
    good = np.all(np.isfinite(flat), axis=1)
    out = np.full(flat.shape, np.nan)
    points = tell.pvtcart(
        flat[good] * u.km,
        time + np.zeros(good.sum()) * u.s,
        frame=_FRAMES["earth-fixed"][1],
    )
    moved = tell.transform_state(points, _FRAMES[frame][1])
    out[good] = moved.position_vector.to_value(u.km)
    return out.reshape(xyz.shape)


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


def plot_orbit3d(
    source,
    *,
    fig=None,
    frame="inertial",
    earth=True,
    coastlines=None,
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
        A figure to add the orbit to, for example from an earlier call, to
        draw several orbits together; the Earth is drawn only once. By
        default a new figure is made.
    frame : {"inertial", "earth-fixed"}
        Draw the orbit in the inertial GCRF, the default, where it is a
        nearly closed curve, or in the Earth-fixed ITRF, where it winds
        around the turning Earth.
    earth : bool
        Draw the Earth: its ellipsoid, with lines of latitude and longitude
        every 30°. Default True.
    coastlines : bool, optional
        Draw the coastlines on the Earth, from Natural Earth through
        Cartopy, which downloads them the first time. By default they are
        drawn if Cartopy is installed; the ``maps`` extra installs it.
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
        The orbit's color. By default blue for the first orbit in a figure,
        and Plotly's next color for each one after.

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
    if frame not in _FRAMES:
        raise ValueError(f"frame must be 'inertial' or 'earth-fixed', not {frame!r}")
    if earth_model is None:
        earth_model = DEFAULT_EARTH_MODEL
    states = state_series(source)
    axes_name, descriptor = _FRAMES[frame]
    xyz = tell.transform_state(states, descriptor).position_vector.to_value(u.km)
    if earth_time is None:
        earth_time = states.time[0]

    new = fig is None
    if new:
        fig = go.Figure()
    has_earth = any(trace.name == "Earth" for trace in fig.data)
    if earth and not has_earth:
        lat, lon = np.meshgrid(np.linspace(-90, 90, 37), np.linspace(-180, 180, 73))
        surface = _to_frame(_surface_points(lat, lon, earth_model), earth_time, frame)
        fig.add_trace(
            go.Surface(
                x=surface[..., 0],
                y=surface[..., 1],
                z=surface[..., 2],
                colorscale=[[0, EARTH_COLOR], [1, EARTH_COLOR]],
                showscale=False,
                hoverinfo="skip",
                name="Earth",
                lighting={"ambient": 0.9, "diffuse": 0.15, "specular": 0.02},
            )
        )
        fig.add_trace(
            _line(
                go,
                _to_frame(_graticule(earth_model), earth_time, frame),
                line={"color": GRID_COLOR, "width": 1},
                hoverinfo="skip",
                showlegend=False,
                name="Earth grid",
            )
        )
        if coastlines is None:
            coastlines = importlib.util.find_spec("cartopy") is not None
        if coastlines:
            fig.add_trace(
                _line(
                    go,
                    _to_frame(_coastlines(earth_model), earth_time, frame),
                    line={"color": COAST_COLOR, "width": 2},
                    hoverinfo="skip",
                    showlegend=False,
                    name="coastlines",
                )
            )

    if name is None:
        name = "orbit"
    if color is None:
        orbits = [t for t in fig.data if getattr(t, "meta", None) == "orbit"]
        if not orbits:
            color = ORBIT_COLOR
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
        fig.update_layout(
            scene={
                "aspectmode": "data",
                "xaxis_title": f"x, {axes_name} (km)",
                "yaxis_title": f"y, {axes_name} (km)",
                "zaxis_title": f"z, {axes_name} (km)",
            },
            margin={"l": 0, "r": 0, "t": 30, "b": 0},
            legend={"x": 0.01, "y": 0.99},
        )
    return fig
