"""Ground tracks: the sub-satellite point on a map."""

import importlib.util

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np

import tellurion as tell

from ._states import state_series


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


def _station_lonlat(station):
    """Longitude and latitude of a `~tellurion.Station`, in degrees."""
    location = station.location
    if hasattr(location, "lon") and hasattr(location, "lat"):  # EarthLocation
        return location.lon.to_value(u.deg), location.lat.to_value(u.deg)
    return (
        location["longitude"].to_value(u.deg),
        location["latitude"].to_value(u.deg),
    )


def _is_cartopy_axes(ax):
    return hasattr(ax, "projection") and hasattr(ax, "coastlines")


def _new_axes(use_cartopy):
    if use_cartopy:
        import cartopy.crs as ccrs  # noqa: PLC0415 (optional dependency)

        fig = plt.figure(figsize=(9, 4.8), layout="constrained")
        ax = fig.add_subplot(projection=ccrs.PlateCarree())
        ax.set_global()
        ax.coastlines(linewidth=0.6, color="0.4")
        gridlines = ax.gridlines(draw_labels=True, linewidth=0.4, alpha=0.5)
        gridlines.top_labels = gridlines.right_labels = False
        return ax
    _, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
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
        Mark the first state. Default True.
    cartopy : bool, optional
        Whether to make new axes with Cartopy: a Plate Carrée map with
        coastlines. By default Cartopy is used if it is installed. Cartopy
        downloads its coastline data the first time it draws them. Ignored
        when ``ax`` is given.
    **style
        Passed to `~matplotlib.axes.Axes.plot` for the track, for example
        ``label`` or ``color``.

    Returns
    -------
    `~matplotlib.axes.Axes`
        The axes.

    Notes
    -----
    The track is split where it crosses the ±180° meridian (see
    `split_at_antimeridian`), so sample often enough that it moves less than
    180° of longitude between states.
    """
    states = state_series(source)
    kwargs = {} if earth_model is None else {"earth_model": earth_model}
    track = tell.earth_fixed_to_geodetic(states, **kwargs)
    lon, lat = split_at_antimeridian(track["longitude"], track["latitude"])

    if ax is None:
        if cartopy is None:
            cartopy = importlib.util.find_spec("cartopy") is not None
        ax = _new_axes(cartopy)
    elif not _is_cartopy_axes(ax) and not ax.has_data():
        _format_map(ax)
    extra = {}
    if _is_cartopy_axes(ax):
        import cartopy.crs as ccrs  # noqa: PLC0415 (optional dependency)

        extra["transform"] = ccrs.PlateCarree()

    if extra:
        # Cartopy reprojects lines with Shapely, which warns on NaN gaps:
        # draw each piece of the track as its own line, in one color
        pieces = np.split(np.arange(lon.size), np.flatnonzero(np.isnan(lon)))
        line = None
        for piece in pieces:
            keep = piece[np.isfinite(lon[piece])]
            if keep.size == 0:
                continue
            piece_style = dict(style)
            if line is not None:
                piece_style.pop("label", None)
                piece_style["color"] = line.get_color()
            (segment,) = ax.plot(lon[keep], lat[keep], **(extra | piece_style))
            line = line or segment
    else:
        (line,) = ax.plot(lon, lat, **style)
    if start_marker:
        ax.plot(lon[0], lat[0], "o", color=line.get_color(), **extra)
    for station in stations:
        slon, slat = _station_lonlat(station)
        ax.plot(slon, slat, "^", color="k", markersize=7, **extra)
        ax.text(slon + 2, slat + 2, station.name, fontsize=8, **extra)
    return ax
