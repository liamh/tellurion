"""Turn the objects the plots accept into a series of states."""

import astropy.units as u
import numpy as np

import tellurion as tell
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


def transition_intervals(transitions, column, start, seconds):
    """The times an event's state was ``y``, as (start, end) pairs, in order.

    ``transitions`` is a table or series of ``ny`` and ``yn`` events, labeled
    in ``column``. The times are in seconds after ``start``. A state that holds
    at the first or last of ``seconds`` begins or ends there.
    """
    if hasattr(transitions, "colnames"):  # an ephemeris table
        kinds = np.asarray(transitions[column])
    else:  # states, with the transitions in their aux data
        kinds = np.asarray(transitions.aux[column])
    times = (transitions.time - start).to_value(u.s)
    order = np.argsort(times)
    intervals, begin = [], None
    if kinds[order[0]] == "yn":
        begin = np.min(seconds)
    for kind, when in zip(kinds[order], times[order], strict=True):
        if kind == "ny":
            begin = when
        elif begin is not None:
            intervals.append((begin, when))
            begin = None
    if begin is not None:
        intervals.append((begin, np.max(seconds)))
    return intervals


def by_eye_intervals(source, states, station, seconds):
    """When ``station`` can see the satellite by eye, as (start, end) seconds.

    The times are after the first of ``states`` and within ``seconds``. They
    come from the ``"visible by eye"`` event of ``source``.
    """
    key = "visible by eye"
    found = (source.events or {}) if isinstance(source, PropagationResult) else {}
    if station.name not in (found.get(key) or {}):
        raise ValueError(
            f"by_eye needs a propagation result with the {key!r} event for "
            f"{station.name}; propagate with events={{{key!r}: [station]}}"
        )
    column = f"{station.name} {key}"
    transitions = found[key][station.name]
    first, last = np.min(seconds), np.max(seconds)
    if transitions is None or not len(transitions):
        # No transitions: the same all along, as the first state's label says
        return [(first, last)] if states.aux[column][0] == "y" else []
    intervals = transition_intervals(transitions, column, states.time[0], seconds)
    clipped = [(max(begin, first), min(end, last)) for begin, end in intervals]
    return [(begin, end) for begin, end in clipped if begin < end]


def element_columns(states, names, forceenv=None):
    """Return each named element of ``states`` as a Quantity, one per name."""
    kwargs = {} if forceenv is None else {"forceenv": forceenv}
    rows = [tell.elementval(state, names, **kwargs) for state in states]
    return [u.Quantity([row[i] for row in rows]) for i in range(len(names))]


def axis_label(name, values):
    """An axis label for element ``name``, with the unit of ``values``."""
    if values.unit == u.dimensionless_unscaled:
        return name
    return f"{name} ({values.unit.to_string()})"


def check_time_ticks(time_ticks, time_labels):
    """Check the ``time_ticks`` and ``time_labels`` options; return the interval."""
    if time_labels not in ("elapsed", "absolute", None):
        raise ValueError(
            f"time_labels must be 'elapsed', 'absolute' or None, not {time_labels!r}"
        )
    if time_ticks is None:
        return None
    time_ticks = u.Quantity(time_ticks)
    if time_ticks.unit.physical_type != "time" or time_ticks <= 0:
        raise ValueError(f"time_ticks must be a positive time, not {time_ticks}")
    return time_ticks


def tick_times(seconds, time_ticks):
    """Seconds from the first state of each tick, one interval apart, to the last."""
    step = time_ticks.to_value(u.s)
    return np.arange(step, seconds[-1] + step * 1e-9, step)


def tick_label(states, seconds, interval, time_labels, first):
    """The label of a time tick ``seconds`` after the first state.

    ``"elapsed"`` gives the time in the interval's unit; ``"absolute"`` the
    UTC time, with the date on the ``first`` label. From an interval of a
    day, the labels after the first give the date, not the time of day,
    which is the same on each.
    """
    if time_labels == "elapsed":
        value = (seconds * u.s).to_value(interval.unit)
        return f"{value:g} {interval.unit.to_string()}"
    when = (states.time[0] + seconds * u.s).utc
    if interval >= 1 * u.day and not first:
        return when.strftime("%b %d")
    whole_minutes = interval.to_value(u.s) % 60 == 0
    clock = when.strftime("%H:%M" if whole_minutes else "%H:%M:%S")
    return f"{when.strftime('%Y-%m-%d')} {clock} UTC" if first else clock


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
