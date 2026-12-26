"""Orbital elements over time."""

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np

import tellurion as tell

from ._states import break_at_jumps, elapsed, state_series


def plot_elements(source, elements, *, ax=None, time="elapsed", forceenv=None, **style):
    """Plot orbital elements over time, one panel per element.

    Parameters
    ----------
    source : PropagationResult, PositionVelocityT or ephemeris table
        The states to plot: a `~tellurion.PropagationResult` with retained
        samples, a `~tellurion.PositionVelocityT` series, or an ephemeris
        table.
    elements : str or list of str
        Element names, as for `~tellurion.elementval`: for example
        ``"sma"``, ``["ecc", "inc", "raan"]`` or ``["ex", "ey"]``. Names of
        one element type, or names the types share.
    ax : `~matplotlib.axes.Axes` or sequence of Axes, optional
        Axes to draw on: one per element. By default a new figure is made,
        with the panels stacked and sharing the time axis.
    time : {"elapsed", "absolute"}
        ``"elapsed"`` (the default) plots time since the first state, in
        minutes, hours or days according to the span. ``"absolute"`` plots
        UTC dates.
    forceenv : `~tellurion.ForceEnvironment`, optional
        Force environment for the element conversion, as for
        `~tellurion.elementval`: its Earth model sets altitudes, and its
        gravitational parameter the elements.
    **style
        Passed to `~matplotlib.axes.Axes.plot`, for example ``label`` or
        ``color``.

    Returns
    -------
    `~matplotlib.axes.Axes` or `numpy.ndarray` of Axes
        The axes, one per element: a single Axes for a single name.

    Notes
    -----
    An angle that wraps, from 360° to 0° for example, is drawn with a gap
    rather than a line across the panel.
    """
    names = [elements] if isinstance(elements, str) else list(elements)
    if not names:
        raise ValueError("give at least one element name")
    if time not in ("elapsed", "absolute"):
        raise ValueError(f"time must be 'elapsed' or 'absolute', not {time!r}")

    states = state_series(source)
    kwargs = {} if forceenv is None else {"forceenv": forceenv}
    rows = [tell.elementval(state, names, **kwargs) for state in states]
    columns = [u.Quantity([row[i] for row in rows]) for i in range(len(names))]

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
        axes = np.atleast_1d(np.asarray(ax, dtype=object))
        if axes.size != len(names):
            raise ValueError(
                f"got {axes.size} axes for {len(names)} elements; give one each"
            )
        axes = axes.ravel()

    if time == "elapsed":
        span, unit = elapsed(states.time)
        x = span.value
        xlabel = f"Time from {states.time[0].utc.iso[:19]} UTC ({unit})"
    else:
        x = states.time.utc.datetime
        xlabel = "Time (UTC)"

    for axis, name, values in zip(axes, names, columns, strict=True):
        y = values.value
        xs = x
        if values.unit.physical_type == "angle":
            xs, y = break_at_jumps(x, y, 180 * u.deg.to(values.unit))
        axis.plot(xs, y, **style)
        if values.unit == u.dimensionless_unscaled:
            axis.set_ylabel(name)
        else:
            axis.set_ylabel(f"{name} ({values.unit.to_string()})")
        axis.grid(True, alpha=0.3)
    axes[-1].set_xlabel(xlabel)
    if time == "absolute":
        axes[-1].figure.autofmt_xdate()
    return axes[0] if len(names) == 1 else axes
