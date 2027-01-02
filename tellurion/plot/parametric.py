"""One orbital element against another, with time marked along the curve."""

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.markers import MarkerStyle
from matplotlib.transforms import Affine2D

from ._states import (
    axis_label,
    check_time_ticks,
    element_columns,
    state_series,
    tick_label,
    tick_times,
)


def _is_angle(values):
    return values.unit.physical_type == "angle"


def _interpolate(seconds, values, at, wrap=True):
    """``values`` at times ``at``, interpolated linearly between samples.

    An angle is unwrapped before interpolating and, if ``wrap``, wrapped
    back after, to [0, 360°) or, if it has negative values, [-180°, 180°).
    """
    v = values.value
    if not _is_angle(values):
        return np.interp(at, seconds, v)
    turn = (360 * u.deg).to_value(values.unit)
    result = np.interp(at, seconds, np.unwrap(v, period=turn))
    if not wrap:
        return result
    low = -turn / 2 if np.nanmin(v) < 0 else 0.0
    return (result - low) % turn + low


def _break_wraps(x, y, xvalues, yvalues):
    """Leave a gap where either coordinate is an angle that wraps.

    Inserts a NaN point before each state where ``x`` or ``y`` jumps by over
    180°, so that Matplotlib doesn't join it to the one before.
    """
    jumps = np.zeros(len(x) - 1, dtype=bool)
    for values, v in ((xvalues, x), (yvalues, y)):
        if _is_angle(values):
            jumps |= np.abs(np.diff(v)) > (180 * u.deg).to_value(values.unit)
    breaks = np.flatnonzero(jumps) + 1
    return (
        np.insert(np.asarray(x, dtype=float), breaks, np.nan),
        np.insert(np.asarray(y, dtype=float), breaks, np.nan),
    )


def plot_parametric(
    source,
    x,
    y,
    *,
    ax=None,
    time_ticks=None,
    time_labels="elapsed",
    start_marker=True,
    end_marker=True,
    forceenv=None,
    **style,
):
    """Plot one orbital element against another, as the orbit evolves.

    The curve traces the two elements' values over the states, for example
    the eccentricity vector (``"ex"`` against ``"ey"``) or perigee altitude
    against apogee altitude as drag lowers the orbit. Cross ticks at a time
    interval, like the ties of a railroad track, show how fast the orbit
    moves along the curve.

    Parameters
    ----------
    source : PropagationResult, PositionVelocityT or ephemeris table
        The states to plot: a `~tellurion.PropagationResult` with retained
        samples, a `~tellurion.PositionVelocityT` series, or an ephemeris
        table.
    x, y : str
        Element names for the horizontal and vertical axes, as for
        `~tellurion.elementval`: for example ``"ex"`` and ``"ey"``, or
        ``"altper"`` and ``"altapo"``.
    ax : `~matplotlib.axes.Axes`, optional
        Axes to draw on. By default a new figure is made.
    time_ticks : `~astropy.units.Quantity`, optional
        Draw a tick across the curve at this interval from the first state,
        for example ``1*u.day``. The elements are interpolated linearly
        between states, so the ticks needn't fall on sample times.
    time_labels : {"elapsed", "absolute", None}
        How to label the time ticks: ``"elapsed"`` (the default), time since
        the first state, in the interval's unit; ``"absolute"``, the UTC
        time, with the date on the first label (and only the date on the
        others, from an interval of a day); or None for no labels.
    start_marker : bool
        Mark the first state with a circle. Default True.
    end_marker : bool
        Mark the last state with a square, so that the direction shows.
        Default True.
    forceenv : `~tellurion.ForceEnvironment`, optional
        Force environment for the element conversion, as for
        `~tellurion.elementval`: its Earth model sets altitudes, and its
        gravitational parameter the elements.
    **style
        Passed to `~matplotlib.axes.Axes.plot` for the curve, for example
        ``label`` or ``color``.

    Returns
    -------
    `~matplotlib.axes.Axes`
        The axes.

    Notes
    -----
    An angle that wraps, from 360° to 0° for example, is drawn with a gap
    rather than a line across the plot.

    The ticks are drawn across the curve as it appears when the function
    returns. Changing the axis limits or the figure's shape afterwards
    changes the curve's direction on screen but not the ticks', so they may
    no longer cross it squarely; set the limits first and pass ``ax``.
    """
    for name, value in (("x", x), ("y", y)):
        if not isinstance(value, str):
            raise TypeError(f"{name} must be an element name, not {value!r}")
    time_ticks = check_time_ticks(time_ticks, time_labels)

    states = state_series(source)
    xvalues, yvalues = element_columns(states, [x, y], forceenv)
    seconds = (states.time - states.time[0]).to_value(u.s)

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    (line,) = ax.plot(
        *_break_wraps(xvalues.value, yvalues.value, xvalues, yvalues), **style
    )
    color = line.get_color()
    if start_marker:
        ax.plot(xvalues.value[0], yvalues.value[0], "o", color=color)
    if end_marker:
        ax.plot(xvalues.value[-1], yvalues.value[-1], "s", color=color)
    ax.set_xlabel(axis_label(x, xvalues))
    ax.set_ylabel(axis_label(y, yvalues))
    # Small values, such as eccentricities, get a power of ten at the end of
    # the axis rather than long labels that run into each other
    ax.ticklabel_format(style="sci", scilimits=(-3, 4))
    ax.grid(True, alpha=0.3)

    if time_ticks is not None:
        _draw_ticks(
            ax, states, seconds, xvalues, yvalues, time_ticks, time_labels, color
        )
    return ax


def _draw_ticks(ax, states, seconds, xvalues, yvalues, time_ticks, time_labels, color):
    """Draw ticks across the curve, and their labels, at each interval."""
    at = tick_times(seconds, time_ticks)
    if not at.size:
        return
    tx = _interpolate(seconds, xvalues, at)
    ty = _interpolate(seconds, yvalues, at)

    # The curve's direction on screen at each tick, from points a little
    # before and after it. Angles aren't wrapped here, so the two points
    # stay together where the curve wraps. The limits are fixed first, so
    # that the direction is the one drawn.
    ax.autoscale_view()
    half = 0.01 * seconds[-1]
    points = [
        ax.transData.transform(
            np.column_stack(
                [
                    _interpolate(seconds, xvalues, t, wrap=False),
                    _interpolate(seconds, yvalues, t, wrap=False),
                ]
            )
        )
        for t in (np.clip(at - half, 0, None), np.clip(at + half, None, seconds[-1]))
    ]
    direction = points[1] - points[0]
    angles = np.degrees(np.arctan2(direction[:, 1], direction[:, 0]))

    for i, (t, px, py, angle) in enumerate(zip(at, tx, ty, angles, strict=True)):
        # "|" is a vertical tick: turned by the curve's angle, it crosses the curve
        marker = MarkerStyle("|", transform=Affine2D().rotate_deg(angle))
        ax.plot(
            px,
            py,
            marker=marker,
            color=color,
            markersize=9,
            markeredgewidth=1.2,
            linestyle="none",
        )
        if time_labels is not None:
            normal = np.radians(angle + 90)
            ax.annotate(
                tick_label(states, t, time_ticks, time_labels, i == 0),
                (px, py),
                xytext=(7 * np.cos(normal), 7 * np.sin(normal)),
                textcoords="offset points",
                ha="left" if np.cos(normal) >= 0 else "right",
                va="bottom" if np.sin(normal) >= 0 else "top",
                fontsize=7,
                color=color,
            )
