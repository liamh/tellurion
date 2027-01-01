"""Ground-station passes against time: observations and access."""

import astropy.units as u
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

import tellurion as tell
from tellurion.core.propagation import PropagationResult

from ._states import (
    break_at_jumps,
    by_eye_intervals,
    elapsed,
    state_series,
    transition_intervals,
)
from .skytrack import _passes

# What each observation is called on its axis, and the unit it is drawn in
_QUANTITIES = {
    "azim": ("Azimuth", u.deg),
    "elev": ("Elevation", u.deg),
    "range": ("Range", u.km),
    "rangerate": ("Range rate", u.km / u.s),
}

# How opaque the part of a pass not visible by eye is, with ``by_eye``
_NOT_BY_EYE_ALPHA = 0.3

# The shading of the passes on the observation axes
_PASS_SHADE = {"color": "0.5", "alpha": 0.12, "linewidth": 0}


def _check_time(time):
    if time not in ("elapsed", "absolute"):
        raise ValueError(f"time must be 'elapsed' or 'absolute', not {time!r}")


def _time_axis(states, time, span=None):
    """Return a function from seconds after the first state to x, and the label.

    ``"elapsed"`` gives time since the first state in minutes, hours or days,
    as `plot_elements` does, chosen for the whole span or, given ``span``
    (two times in seconds), for that part of it; ``"absolute"`` gives
    Matplotlib date numbers.
    """
    if time == "elapsed":
        times = states.time if span is None else states.time[0] + span * u.s
        _, unit = elapsed(times)
        scale = (1 * unit).to_value(u.s)
        return (
            lambda seconds: np.asarray(seconds) / scale,
            f"Time from {states.time[0].utc.iso[:19]} UTC ({unit})",
        )
    start = mdates.date2num(states.time[0].utc.datetime)
    return (lambda seconds: start + np.asarray(seconds) / 86400.0, "Time (UTC)")


def _date_axis(axis):
    """Label a date axis concisely: the date once, then the times of day."""
    locator = mdates.AutoDateLocator()
    axis.xaxis.set_major_locator(locator)
    axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def _observe(states, station, forceenv):
    """Azimuth, elevation, range and range rate of ``states`` from ``station``."""
    kwargs = {} if forceenv is None else {"forceenv": forceenv}
    return tell.state_to_observation(states, station, **kwargs).obs


def _access(source, states, station, seconds, observed):
    """The passes over ``station``, as (rise, set) seconds after the first state.

    A `PropagationResult` with visibility events for the station gives their
    times, which the propagator found exactly; otherwise, the elevation of the
    states is interpolated across the station's minimum elevation. A pass
    under way at the first or last state begins or ends there.
    """
    if isinstance(source, PropagationResult) and source.events:
        visibility = source.events.get("visibility") or {}
        if station.name in visibility:
            transitions = visibility[station.name]
            if transitions is not None and len(transitions):
                return transition_intervals(
                    transitions,
                    f"{station.name} visibility",
                    states.time[0],
                    seconds,
                )
    minimum = station.minimum_elevation.to_value(u.deg)
    passes = _passes(
        seconds,
        observed["azim"].to_value(u.deg),
        observed["elev"].to_value(u.deg),
        minimum,
    )
    return [(p[0][0], p[0][-1]) for p in passes]


def plot_observations(
    source,
    station,
    quantities=("elev", "range"),
    *,
    ax=None,
    time="elapsed",
    forceenv=None,
    shade_passes=True,
    pass_index=None,
    **style,
):
    """Plot what a ground station observes of a satellite against time.

    One axes per quantity, sharing the time axis. The passes, where the
    satellite is above the station's ``minimum_elevation``, are shaded on
    every axes, and the elevation axes marks the horizon and, dashed, the
    minimum elevation.

    Parameters
    ----------
    source : PropagationResult, PositionVelocityT or ephemeris table
        The states, as for `plot_elements`. Their frame must be known, as it
        is for propagation results.
    station : `~tellurion.Station`
        The ground station.
    quantities : str or sequence of str
        Which observations to plot, from ``"azim"`` (azimuth, clockwise from
        north), ``"elev"`` (elevation), ``"range"`` and ``"rangerate"``
        (positive for increasing range). Default ``("elev", "range")``.
    ax : `~matplotlib.axes.Axes` or sequence of them, optional
        One axes per quantity to draw on. By default a new figure is made.
    time : {"elapsed", "absolute"}
        Plot time since the first state, in minutes, hours or days (the
        default), or UTC dates and times.
    forceenv : `~tellurion.ForceEnvironment`, optional
        Force environment for the observations, as for
        `~tellurion.state_to_observation`.
    shade_passes : bool
        Shade the passes. Default True.
    pass_index : int, optional
        Zoom the time axis to this pass, counted from 0, with a margin of a
        fifth of its length on either side; negative counts from the last.
        By default the whole span is shown.
    **style
        Passed to `~matplotlib.axes.Axes.plot`, for example ``color``.

    Returns
    -------
    `~matplotlib.axes.Axes` or numpy.ndarray of them
        The axes, or one axes for a single quantity.

    Notes
    -----
    The passes come from the result's visibility events for the station,
    when it has them; otherwise the elevation is interpolated across the
    minimum between states, as in `plot_skytrack`. The observations are
    geometric, without refraction or light time.
    """
    _check_time(time)
    names = [quantities] if isinstance(quantities, str) else list(quantities)
    if not names:
        raise ValueError("give at least one quantity to plot")
    unknown = [name for name in names if name not in _QUANTITIES]
    if unknown:
        raise ValueError(
            f"unknown quantity {unknown[0]!r}; choose from {', '.join(_QUANTITIES)}"
        )
    states = state_series(source)
    observed = _observe(states, station, forceenv)
    if "rangerate" in names and "rangerate" not in observed.dtype.names:
        raise ValueError("range rate needs states with velocity")

    if ax is None:
        _, axes = plt.subplots(
            len(names),
            1,
            sharex=True,
            squeeze=False,
            figsize=(7, 1.2 + 1.8 * len(names)),
            layout="constrained",
        )
        axes = axes[:, 0]
    else:
        axes = np.atleast_1d(np.asarray(ax, dtype=object)).ravel()
        if axes.size != len(names):
            raise ValueError(
                f"got {axes.size} axes for {len(names)} quantities; give one each"
            )

    seconds = (states.time - states.time[0]).to_value(u.s)
    passes = _access(source, states, station, seconds, observed)
    intervals = passes if shade_passes else []
    window = None
    if pass_index is not None:
        if not passes:
            raise ValueError(f"the satellite never passes over {station.name}")
        try:
            rise, sets = passes[pass_index]
        except IndexError:
            raise ValueError(
                f"pass_index {pass_index} is out of range for {len(passes)} passes"
            ) from None
        margin = (sets - rise) / 5
        window = (rise - margin, sets + margin)
    to_x, xlabel = _time_axis(
        states, time, None if window is None else np.array(window)
    )
    x = to_x(seconds)
    if window is not None:
        axes[-1].set_xlim(to_x(window))
    minimum = station.minimum_elevation.to_value(u.deg)
    for axis, name in zip(axes, names, strict=True):
        label, unit = _QUANTITIES[name]
        y = observed[name].to_value(unit)
        xs = x
        if name == "azim":
            xs, y = break_at_jumps(x, y, 180)
        axis.plot(xs, y, **style)
        for start, stop in intervals:
            axis.axvspan(*to_x([start, stop]), **_PASS_SHADE)
        if name == "elev":
            axis.axhline(0, color="0.3", linewidth=0.8)
            if minimum != 0:
                axis.axhline(minimum, color="0.3", linewidth=0.8, linestyle="--")
            if window is None:
                axis.set_ylim(-90, 90)
                axis.set_yticks([-90, -45, 0, 45, 90])
        if window is not None and name != "azim":
            # Scale to the pass, not the whole span; elevation keeps the
            # horizon and the minimum elevation in view
            inside = (seconds >= window[0]) & (seconds <= window[1])
            shown = observed[name].to_value(unit)[inside]
            if name == "elev":
                shown = np.r_[shown, 0, minimum]
            if shown.size:
                low, high = shown.min(), shown.max()
                pad = 0.08 * (high - low) or 1
                axis.set_ylim(low - pad, high + pad)
        if name == "azim":
            axis.set_ylim(0, 360)
            axis.set_yticks([0, 90, 180, 270, 360])
        axis.set_ylabel(f"{label} ({unit.to_string()})")
        axis.grid(True, alpha=0.3)
    if time == "absolute":
        for axis in axes:
            _date_axis(axis)
    axes[-1].set_xlabel(xlabel)
    axes[0].set_title(station.name)
    return axes[0] if len(names) == 1 else axes


def _duration(seconds):
    """A short duration: seconds, minutes, or hours and minutes."""
    if seconds < 60:
        return f"{seconds:.0f} s"
    if seconds < 3600:
        return f"{seconds / 60:.1f} min"
    hours, minutes = divmod(round(seconds / 60), 60)
    return f"{hours} h {minutes:02d} min"


def plot_access(
    source,
    stations,
    *,
    ax=None,
    time="elapsed",
    forceenv=None,
    summary=True,
    by_eye=False,
    **style,
):
    """Plot when each ground station can see a satellite, as a timeline.

    One row per station, in the order given, from the top, with a bar for
    each pass above the station's ``minimum_elevation``.

    Parameters
    ----------
    source : PropagationResult, PositionVelocityT or ephemeris table
        The states, as for `plot_elements`.
    stations : `~tellurion.Station` or sequence of them
        The ground stations. Their names must be unique.
    ax : `~matplotlib.axes.Axes`, optional
        Axes to draw on. By default a new figure is made.
    time : {"elapsed", "absolute"}
        Plot time since the first state, in minutes, hours or days (the
        default), or UTC dates and times.
    forceenv : `~tellurion.ForceEnvironment`, optional
        Force environment for the elevations, as for
        `~tellurion.state_to_observation`.
    summary : bool
        Add the number of passes and the total time in view to each station's
        label. Default True.
    by_eye : bool
        Show when the satellite can be seen without instruments: that part of
        each bar is in full color and the rest is pale, and the summary adds
        its total time. The source must be a result with the
        ``"visible by eye"`` event for every station. Default False.
    **style
        Passed to `~matplotlib.axes.Axes.broken_barh` for the bars, for
        example ``color``. By default each station takes the next color.

    Returns
    -------
    `~matplotlib.axes.Axes`
        The axes.

    Raises
    ------
    ValueError
        If ``by_eye`` is True and the source lacks the event for a station.

    Notes
    -----
    The passes come from the result's visibility events, which the
    propagator finds exactly, for the stations it has them for; for others,
    the elevation is interpolated across the minimum between states, as in
    `plot_skytrack`. A pass under way at the first or last state is cut
    there.
    """
    _check_time(time)
    if isinstance(stations, tell.Station):
        stations = [stations]
    stations = list(stations)
    if not stations:
        raise ValueError("give at least one station")
    names = [station.name for station in stations]
    if len(set(names)) != len(names):
        raise ValueError("station names must be unique")
    states = state_series(source)
    seconds = (states.time - states.time[0]).to_value(u.s)
    to_x, xlabel = _time_axis(states, time)
    seen = (
        [by_eye_intervals(source, states, station, seconds) for station in stations]
        if by_eye
        else None
    )
    if ax is None:
        _, ax = plt.subplots(
            figsize=(7, 1.2 + 0.5 * len(stations)), layout="constrained"
        )

    cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["C0"])
    labels = []
    for row, station in enumerate(stations):
        intervals = _access(
            source, states, station, seconds, _observe(states, station, forceenv)
        )
        y = len(stations) - 1 - row

        def bars(spans):
            return [(to_x(start), to_x(stop) - to_x(start)) for start, stop in spans]

        bar_style = dict(style)
        if "color" not in bar_style and "facecolor" not in bar_style:
            bar_style["color"] = cycle[row % len(cycle)]
        if by_eye:
            pale = bar_style | {"alpha": _NOT_BY_EYE_ALPHA}
            ax.broken_barh(bars(intervals), (y - 0.3, 0.6), **pale)
            ax.broken_barh(bars(seen[row]), (y - 0.3, 0.6), **bar_style)
        else:
            ax.broken_barh(bars(intervals), (y - 0.3, 0.6), **bar_style)
        label = station.name
        if summary:
            total = sum(sets - rise for rise, sets in intervals)
            count = len(intervals)
            label += f"\n{count} pass{'' if count == 1 else 'es'}, {_duration(total)}"
            if by_eye:
                total = sum(stop - start for start, stop in seen[row])
                label += f"\n{_duration(total)} by eye"
        labels.append(label)

    ax.set_yticks(range(len(stations)), labels[::-1])
    ax.set_ylim(-0.6, len(stations) - 0.4)
    ax.set_xlim(to_x([seconds[0], seconds[-1]]))
    ax.grid(True, axis="x", alpha=0.3)
    ax.set_xlabel(xlabel)
    if by_eye:
        ax.legend(
            handles=[
                Patch(color="0.35", label="Visible by eye"),
                Patch(color="0.35", alpha=_NOT_BY_EYE_ALPHA, label="In view only"),
            ],
            loc="lower center",
            bbox_to_anchor=(0.5, 1.0),
            ncol=2,
            frameon=False,
        )
    if time == "absolute":
        _date_axis(ax)
    return ax
