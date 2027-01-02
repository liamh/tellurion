"""Ground tracks: the sub-satellite point on a map."""

import importlib.util
import warnings

import astropy.units as u
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

import tellurion as tell
from tellurion.core.geodetic import DEFAULT_EARTH_MODEL, earth_model_parameters

from ._states import check_time_ticks, state_series, tick_label, tick_times


def split_at_antimeridian(longitude, latitude):
    """Split a track where it crosses the ±180° meridian.

    Parameters
    ----------
    longitude, latitude : array_like or `~astropy.units.Quantity`
        The track, in degrees if not quantities, with longitudes in
        [-180°, 180°].

    Returns
    -------
    longitude, latitude : `numpy.ndarray`
        The track in degrees, with each crossing replaced by a point on the
        meridian at one edge, a NaN, and a point at the other edge. The
        latitude at the crossing is interpolated linearly, so the track
        reaches both edges of the map, and Matplotlib draws no line across
        it.

    Notes
    -----
    A crossing is where neighboring longitudes differ by more than 180°, so
    the states should be close enough that the track moves less than 180°
    of longitude between them: every few minutes in low Earth orbit.
    """
    lon = np.asarray(u.Quantity(longitude, u.deg).to_value(u.deg), dtype=float)
    lat = np.asarray(u.Quantity(latitude, u.deg).to_value(u.deg), dtype=float)
    crossings = np.flatnonzero(np.abs(np.diff(lon)) > 180)
    if not crossings.size:
        return lon, lat
    out_lon, out_lat = [], []
    start = 0
    for i in crossings:
        out_lon.append(lon[start : i + 1])
        out_lat.append(lat[start : i + 1])
        edge = 180.0 if lon[i] > lon[i + 1] else -180.0
        unwrapped = lon[i + 1] + 2 * edge
        fraction = (edge - lon[i]) / (unwrapped - lon[i])
        lat_edge = lat[i] + fraction * (lat[i + 1] - lat[i])
        out_lon.append([edge, np.nan, -edge])
        out_lat.append([lat_edge, np.nan, lat_edge])
        start = i + 1
    out_lon.append(lon[start:])
    out_lat.append(lat[start:])
    return np.concatenate(out_lon), np.concatenate(out_lat)


def visibility_circle(station, altitude, *, earth_model=None, points=361):
    r"""The ground below where a satellite at ``altitude`` is visible from a station.

    The satellite is above the station's ``minimum_elevation`` while the
    point below it is inside this circle, at the Earth central angle

    .. math::

        \lambda = \arccos\left(\frac{R \cos\varepsilon}{R + h}\right)
            - \varepsilon

    from the station, for minimum elevation :math:`\varepsilon` and altitude
    :math:`h`.

    Parameters
    ----------
    station : `~tellurion.Station`
        The station, with its ``minimum_elevation``.
    altitude : `~astropy.units.Quantity`
        The satellite's altitude above the ellipsoid.
    earth_model : {"iers2010", "wgs84"}, optional
        Ellipsoid whose radius at the station's latitude is used for
        :math:`R`. Default IERS 2010.
    points : int
        Number of points on the circle, the first and last the same.

    Returns
    -------
    longitude, latitude : `numpy.ndarray`
        The circle in degrees, with longitudes in [-180°, 180°). Pass them to
        `split_at_antimeridian` before plotting.

    Notes
    -----
    The circle treats the Earth as a sphere with the ellipsoid's radius at
    the station, and the satellite as being at one altitude. It is exact for
    neither, but close for a near-circular orbit: within a fraction of a
    degree in low Earth orbit. For an eccentric orbit, the altitude, and so
    the circle, changes around the orbit. A circle that encloses a pole
    crosses every meridian, and is drawn as a line across the map.
    """
    lon0, lat0 = np.radians(_station_lonlat(station))
    radius, flattening = earth_model_parameters(earth_model or DEFAULT_EARTH_MODEL)
    polar = radius * (1 - flattening)
    cos, sin = np.cos(lat0), np.sin(lat0)
    local = np.sqrt(
        ((radius**2 * cos) ** 2 + (polar**2 * sin) ** 2)
        / ((radius * cos) ** 2 + (polar * sin) ** 2)
    )
    height = u.Quantity(altitude, u.m).to_value(u.m)
    if height <= 0:
        raise ValueError(f"altitude must be positive, not {altitude}")
    elevation = station.minimum_elevation.to_value(u.rad)
    angle = np.arccos(local * np.cos(elevation) / (local + height)) - elevation

    bearing = np.linspace(0, 2 * np.pi, points)
    lat = np.arcsin(sin * np.cos(angle) + cos * np.sin(angle) * np.cos(bearing))
    lon = lon0 + np.arctan2(
        np.sin(bearing) * np.sin(angle) * cos, np.cos(angle) - sin * np.sin(lat)
    )
    lon = (np.degrees(lon) + 180) % 360 - 180
    return lon, np.degrees(lat)


def _station_lonlat(station):
    """Longitude and latitude of a `~tellurion.Station`, in degrees."""
    location = station.location
    if hasattr(location, "lon") and hasattr(location, "lat"):  # EarthLocation
        return location.lon.to_value(u.deg), location.lat.to_value(u.deg)
    return (
        location["longitude"].to_value(u.deg),
        location["latitude"].to_value(u.deg),
    )


def _plot_split(ax, lon, lat, extra, style):
    """Plot a line with NaN gaps, returning its Line2D objects.

    On plain axes it is one line. Cartopy reprojects lines with Shapely,
    which warns on NaN gaps, so there each piece is its own line, in one
    color and with one legend label.
    """
    if not extra:
        return ax.plot(lon, lat, **style)
    lines = []
    for piece in np.split(np.arange(lon.size), np.flatnonzero(np.isnan(lon))):
        keep = piece[np.isfinite(lon[piece])]
        if keep.size == 0:
            continue
        piece_style = dict(style)
        if lines:
            piece_style.pop("label", None)
            piece_style["color"] = lines[0].get_color()
        lines += ax.plot(lon[keep], lat[keep], **(extra | piece_style))
    return lines


def _interpolate_track(seconds, lon, lat, at):
    """The track at times ``at``, interpolated linearly between samples.

    The longitude is unwrapped before interpolating, so a time between two
    samples on either side of the ±180° meridian lands on the right side.
    """
    unwrapped = np.degrees(np.unwrap(np.radians(lon)))
    ilon = np.interp(at, seconds, unwrapped)
    return (ilon + 180) % 360 - 180, np.interp(at, seconds, lat)


def _revolution_pieces(seconds, lon, lat, period):
    """Split a track into pieces one orbital period long, from the first state.

    Each piece ends with the interpolated point where the next begins, so
    that the pieces join.
    """
    edges = np.arange(period, seconds[-1], period)
    blon, blat = _interpolate_track(seconds, lon, lat, edges)
    bounds = np.concatenate([[seconds[0]], edges, [seconds[-1]]])
    pieces = []
    for k in range(bounds.size - 1):
        inside = (seconds > bounds[k]) & (seconds < bounds[k + 1])
        plon, plat = lon[inside], lat[inside]
        if k > 0:
            plon, plat = np.r_[blon[k - 1], plon], np.r_[blat[k - 1], plat]
        else:
            plon, plat = np.r_[lon[0], plon], np.r_[lat[0], plat]
        if k < edges.size:
            plon, plat = np.r_[plon, blon[k]], np.r_[plat, blat[k]]
        else:
            plon, plat = np.r_[plon, lon[-1]], np.r_[plat, lat[-1]]
        pieces.append((plon, plat))
    return pieces


# The fills of a new map, and the track's color on it: a subtle tan and pale
# blue, and a dark purple with good contrast against both, also for viewers
# with any common color-vision deficiency
LAND_COLOR = "#efe6d2"
WATER_COLOR = "#e3eef7"
MAP_TRACK_COLOR = "#7b3294"


def _shades(color, count, lightest=0.6):
    """``count`` shades of ``color``, from light to the full color.

    The first is ``lightest`` of the way to white.
    """
    rgb = np.array(mcolors.to_rgb(color))
    if count == 1:
        return [tuple(rgb)]
    lightness = np.linspace(lightest, 0, count)
    return [tuple(rgb + (1 - rgb) * f) for f in lightness]


def _is_cartopy_axes(ax):
    return hasattr(ax, "projection") and hasattr(ax, "coastlines")


def _new_axes(use_cartopy, land=None, water=None, fig=None, spec=None):
    """New map axes, in a new figure or, given ``fig``, in its slot ``spec``."""
    if use_cartopy:
        try:
            import cartopy.crs as ccrs  # noqa: PLC0415 (optional dependency)
        except ModuleNotFoundError as error:
            raise ImportError(
                'map=True needs Cartopy: pip install "tellurion[maps]"'
            ) from error

        if fig is None:
            fig = plt.figure(figsize=(9, 4.8), layout="constrained")
            ax = fig.add_subplot(projection=ccrs.PlateCarree())
        else:
            ax = fig.add_subplot(spec, projection=ccrs.PlateCarree())
        ax.set_global()
        if water is not None:
            ax.set_facecolor(water)
        if land is not None:
            import cartopy.feature as cfeature  # noqa: PLC0415 (optional dependency)

            ax.add_feature(cfeature.LAND, facecolor=land, edgecolor="none", zorder=0)
        ax.coastlines(linewidth=0.6, color="0.4")
        gridlines = ax.gridlines(draw_labels=True, linewidth=0.4, alpha=0.5)
        gridlines.top_labels = gridlines.right_labels = False
        return ax
    if fig is None:
        _, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    else:
        ax = fig.add_subplot(spec)
    _format_map(ax)
    return ax


def _format_map(ax):
    """Set plain axes up as a longitude and latitude map."""
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_xticks(range(-180, 181, 60))
    ax.set_yticks(range(-90, 91, 30))
    ax.set_aspect("equal")
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")
    ax.grid(True, alpha=0.3)


def plot_groundtrack(
    source,
    *,
    ax=None,
    earth_model=None,
    stations=(),
    start_marker=True,
    end_marker=True,
    time_ticks=None,
    time_labels="elapsed",
    revolutions=False,
    visibility=False,
    map=None,
    land=LAND_COLOR,
    water=WATER_COLOR,
    cartopy=None,
    **style,
):
    """Plot a ground track: the geodetic latitude and longitude below the satellite.

    Parameters
    ----------
    source : PropagationResult, PositionVelocityT or ephemeris table
        The states to plot: a `~tellurion.PropagationResult` with retained
        samples, a `~tellurion.PositionVelocityT` series, or an ephemeris
        table. Their frame must be known, as it is for propagation results;
        see `~tellurion.earth_fixed_to_geodetic`.
    ax : `~matplotlib.axes.Axes`, optional
        Axes to draw on, plain or Cartopy. By default a new figure is made.
        Plain axes with nothing drawn on them yet are set up as a map, with
        longitude and latitude limits, ticks and labels; axes that already
        have data, such as an earlier track, are left as they are.
    earth_model : {"iers2010", "wgs84"}, optional
        Ellipsoid for the geodetic latitude, as for
        `~tellurion.earth_fixed_to_geodetic`. Default IERS 2010. Pass the
        force environment's ``earth_model`` if the propagation used another.
    stations : sequence of `~tellurion.Station`, optional
        Ground stations to mark and label.
    start_marker : bool
        Mark the first state with a circle. Default True.
    end_marker : bool
        Mark the last state with a square, so that the direction of travel
        shows. Default True.
    time_ticks : `~astropy.units.Quantity`, optional
        Draw a dot on the track at this interval from the first state, for
        example ``10*u.min``. The track is interpolated linearly between
        states, so the dots needn't fall on sample times.
    time_labels : {"elapsed", "absolute", None}
        How to label the time ticks: ``"elapsed"`` (the default), time since
        the first state, in the interval's unit; ``"absolute"``, the UTC
        time, with the date on the first label (and only the date on the
        others, from an interval of a day); or None for no labels.
    revolutions : bool
        Draw each revolution in a shade of the track's color, from light for
        the first to the full color for the last. A revolution is one
        orbital period, counted from the first state; see the notes. Default
        False.
    visibility : bool
        Draw each station's visibility circle, dashed: the satellite is
        above the station's ``minimum_elevation`` while the track is inside
        it. The circle is for the track's mean altitude; see
        `visibility_circle`. Default False.
    map : bool, optional
        Whether to draw new axes as a map, with Cartopy: a Plate Carrée map
        with coastlines. False draws plain longitude and latitude axes. By
        default a map is drawn if Cartopy is installed; the ``maps`` extra
        installs it. Cartopy downloads its coastline data the first time it
        draws them. Ignored when ``ax`` is given.
    land, water : color or None
        Fill colors for land and water on a new Cartopy map: by default a
        subtle tan and pale blue. None leaves that part unfilled. Cartopy
        downloads the land outlines the first time it fills them, as it does
        the coastlines. Ignored when ``ax`` is given or the axes are plain.
    cartopy : bool, optional
        Deprecated since 0.2.2: the former name of ``map``, which works as
        before with a `DeprecationWarning`.
    **style
        Passed to `~matplotlib.axes.Axes.plot` for the track, for example
        ``label`` or ``color``.

    Returns
    -------
    `~matplotlib.axes.Axes`
        The axes.

    Raises
    ------
    TypeError
        If ``map`` and ``cartopy`` are both given, with different values.

    Notes
    -----
    On a new filled map, the track is dark purple unless ``style`` gives a
    ``color``, and the shades of ``revolutions`` are lighter by less, so
    that they show against the fills. The colors keep a contrast of at least
    3:1 against both fills for viewers with normal vision and with each
    common color-vision deficiency.

    The track is split where it crosses the ±180° meridian (see
    `split_at_antimeridian`), so sample often enough that it moves less than
    180° of longitude between states.

    The orbital period for ``revolutions`` is the Keplerian period of the
    first state's osculating elements, from ``elementval(state, "period")``.
    Perturbations make the true period differ a little, for example by J2 in
    low Earth orbit, so over many revolutions the pieces drift from where
    the satellite starts a revolution.

    With ``revolutions``, a ``label`` in ``style`` labels the last
    revolution only, so the legend has one entry for the track.
    """
    if cartopy is not None:
        warnings.warn(
            "plot_groundtrack's cartopy= is deprecated; use map= instead",
            DeprecationWarning,
            stacklevel=2,
        )
        if map is not None and map != cartopy:
            raise TypeError("give map= only, not cartopy= as well")
        map = cartopy
    time_ticks = check_time_ticks(time_ticks, time_labels)
    states = state_series(source)
    kwargs = {} if earth_model is None else {"earth_model": earth_model}
    track = tell.earth_fixed_to_geodetic(states, **kwargs)
    raw_lon = track["longitude"].to_value(u.deg)
    raw_lat = track["latitude"].to_value(u.deg)
    seconds = (states.time - states.time[0]).to_value(u.s)

    filled = False
    if ax is None:
        use_map = (
            importlib.util.find_spec("cartopy") is not None if map is None else map
        )
        ax = _new_axes(use_map, land, water)
        filled = use_map and (land is not None or water is not None)
        if filled:
            style.setdefault("color", MAP_TRACK_COLOR)
    elif not _is_cartopy_axes(ax) and not ax.has_data():
        _format_map(ax)
    extra = {}
    if _is_cartopy_axes(ax):
        import cartopy.crs as ccrs  # noqa: PLC0415 (optional dependency)

        extra["transform"] = ccrs.PlateCarree()

    if revolutions:
        period = tell.elementval(states[0], "period").to_value(u.s)
        pieces = _revolution_pieces(seconds, raw_lon, raw_lat, period)
    else:
        pieces = [(raw_lon, raw_lat)]
    label = style.pop("label", None)
    shades = None
    for k, piece in enumerate(pieces):
        piece_style = dict(style)
        if k == len(pieces) - 1 and label is not None:
            piece_style["label"] = label
        if shades is not None:
            piece_style["color"] = shades[k]
        drawn = _plot_split(ax, *split_at_antimeridian(*piece), extra, piece_style)
        if shades is None:
            # The first piece takes the track's color, from style or the
            # color cycle; the revolutions are shades of it
            color = drawn[0].get_color()
            shades = _shades(color, len(pieces), 0.25 if filled else 0.6)
            for line in drawn:
                line.set_color(shades[0])

    if start_marker:
        ax.plot(raw_lon[0], raw_lat[0], "o", color=color, **extra)
    if end_marker:
        ax.plot(raw_lon[-1], raw_lat[-1], "s", color=color, **extra)
    if time_ticks is not None:
        at = tick_times(seconds, time_ticks)
        tlon, tlat = _interpolate_track(seconds, raw_lon, raw_lat, at)
        ax.plot(tlon, tlat, "o", color=color, markersize=3, linestyle="none", **extra)
        if time_labels is not None:
            coords = extra["transform"]._as_mpl_transform(ax) if extra else "data"
            for i, (t, x, y) in enumerate(zip(at, tlon, tlat, strict=True)):
                ax.annotate(
                    tick_label(states, t, time_ticks, time_labels, i == 0),
                    (x, y),
                    xycoords=coords,
                    xytext=(3, 3),
                    textcoords="offset points",
                    fontsize=7,
                    color=color,
                )
    altitude = np.mean(track["altitude"])
    for station in stations:
        slon, slat = _station_lonlat(station)
        ax.plot(slon, slat, "^", color="k", markersize=7, **extra)
        ax.text(slon + 2, slat + 2, station.name, fontsize=8, **extra)
        if visibility:
            circle = visibility_circle(station, altitude, **kwargs)
            _plot_split(
                ax,
                *split_at_antimeridian(*circle),
                extra,
                {"color": "k", "linestyle": "--", "linewidth": 0.8},
            )
    return ax
