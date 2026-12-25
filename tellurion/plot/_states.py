"""Turn the objects the plots accept into a series of states."""

import astropy.units as u
import numpy as np

from tellurion.core.posvel import PositionVelocityT
from tellurion.core.propagation import PropagationResult


def state_series(source):
    """Return the states of ``source`` as a `PositionVelocityT` series.

    ``source`` is a `PropagationResult` with retained samples, a
    `PositionVelocityT` series, or an ephemeris table.
    """
    if isinstance(source, PropagationResult):
        if source.mode == "callback":
            raise ValueError(
                "a callback-mode result keeps no samples to plot; propagate "
                "with mode='direct' or 'ephemeris'"
            )
        states = source.pvt()
    elif isinstance(source, PositionVelocityT):
        states = source
    elif hasattr(source, "pvt") and hasattr(source, "time"):
        states = source.pvt()
    else:
        raise TypeError(
            "expected a PropagationResult, a PositionVelocityT series or an "
            f"ephemeris table, not {type(source).__name__}"
        )
    if states.isscalar:
        raise ValueError(
            "a single state can't be plotted over time; propagate to a "
            "sequence of times"
        )
    return states


def elapsed(times):
    """Return times since the first, in minutes, hours or days, and the unit.

    The unit is the largest of minutes, hours and days that gives a span of
    at least three.
    """
    span = (times - times[0]).to(u.s)
    total = abs(span[-1])
    for unit in (u.day, u.hour):
        if total >= 3 * unit:
            return span.to(unit), unit
    return span.to(u.min), u.min


def break_at_jumps(x, y, threshold):
    """Break the line between neighbors of ``y`` that differ by > threshold.

    Inserts a point with ``y`` NaN, at the later neighbor's ``x``, where
    Matplotlib then leaves a gap, so an angle that wraps from 360° to 0° is
    not joined by a line across the plot. ``x`` may hold numbers or dates.
    """
    x = np.asarray(x)
    y = np.asarray(y, dtype=float)
    breaks = np.flatnonzero(np.abs(np.diff(y)) > threshold) + 1
    if not breaks.size:
        return x, y
    return np.insert(x, breaks, x[breaks]), np.insert(y, breaks, np.nan)
