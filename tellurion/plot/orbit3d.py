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
        lat, lon = np.meshgrid(np.linspace(-90, 90, 181), np.linspace(-180, 180, 361))
        surface = _to_frame(_surface_points(lat, lon, earth_model), rotation)
        sea = EARTH_COLOR if water is None else water
        filled = land is not None and importlib.util.find_spec("cartopy") is not None
        on_land = _land_mask(lat, lon) if filled else np.zeros(lat.shape, bool)
        shore = land if filled else sea
        fig.add_trace(
            go.Surface(
                x=surface[..., 0],
                y=surface[..., 1],
                z=surface[..., 2],
                surfacecolor=on_land.astype(float),
                cmin=0,
                cmax=1,
                colorscale=[[0, sea], [0.5, sea], [0.5, shore], [1, shore]],
                showscale=False,
                hoverinfo="skip",
                name="Earth",
                lighting={"ambient": 0.9, "diffuse": 0.15, "specular": 0.02},
            )
        )
        fig.add_trace(
            _line(
                go,
                _to_frame(_graticule(earth_model), rotation),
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
                    _to_frame(_coastlines(earth_model), rotation),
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
        axes_name = descriptor.axes
        fig.update_layout(
            meta={
                "tellurion_frame": [
                    descriptor.origin,
                    descriptor.axes,
                    descriptor.kind.value,
                ]
            },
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
