"""The `'visibility'` dictionary entry in the `events` argument to
`prepare()` is a sequence of `tell.Station` objects with unique names.
A transitions dictionary will be created by `prepare()` in
`['visibility']`, with the station names serving as
indices and the start of the pass indicated by 'ny' (no visibility to
yes visibility) and end by 'yn' (yes visibility to no visibility).

It can also be a dictionary with the stations under `"stations"` and, under
`"sample every"`, the longest time between the states that `propagate` adds
to its result during each pass.

See example `demod` in `demos/obsdemo.py`.
"""

import astropy.units as u
import numpy as np

import tellurion.astro.time as atime
from tellurion.core.geog import Station
from tellurion.ork import convert, ensure_orekit_initialized, geog

from . import util

ensure_orekit_initialized()

from org.orekit.frames import TopocentricFrame
from org.orekit.propagation.events import ElevationDetector, ElevationExtremumDetector

############################################
### Required by the propagator (prop.py) ###
############################################


def _mkdetlog(locations, propagator, forceenv):
    """Add detectors and loggers to the propagator giving visibility
    for an observer at the requested locations.

    `locations`: A sequence of `~tellurion.Station` objects with unique names.

    """

    def single(obsloc, observer_body="earth"):
        """Make a visibility detector and logger for a single location
        and add it to the `propagator`.
        """
        earth = forceenv.body(observer_body)
        tf = TopocentricFrame(earth, geog._geodetic_point(obsloc, earth), obsloc.name)
        detector = (
            ElevationDetector(tf)
            .withConstantElevation(obsloc.minimum_elevation.radian)
            .withMaxCheck(util._VISIBILITY_MAX_CHECK)
        )
        return (detector, util._make_evdet(propagator, detector, True))

    return [
        single(ol) for ol in locations
    ]  # Add detectors and loggers for all locations


def _gentrans(detlogs, events, generator, reftime, output="et"):
    """Generate visibility transitions for an observer at the requested locations."""

    def transtable(obsloc, logger):
        """Add a column with the visibility transitions for a single station."""
        colname = f"{obsloc.name} {_column_label}"
        if logger:
            pvt = util._event_transition_table(
                [logger],
                colname,
                _states,
                reftime,
                generator.get("event output frame"),
                generator.get("event frame descriptor"),
            )
            if pvt:
                if output == "pvt":
                    return pvt
                else:
                    return pvt.ephemeris()

    locations = events[_column_label]["stations"]
    names = [ol.name for ol in locations]
    generator["event detectors"][_column_label] = dict(
        zip(names, [dl[0] for dl in detlogs], strict=True)
    )
    # Make a dict of the visibility transition ephemerides for all the locations
    generator[_column_label] = dict(
        zip(
            names,
            [
                transtable(ol, dl[1])
                for (ol, dl) in zip(locations, detlogs, strict=True)
            ],
            strict=True,
        )
    )
    return generator


def _statechar(detectors, spacecraft_state):
    """A single character, one of 'n' or 'y', for each location at each time step."""
    if detectors:
        dvis = []
        for name, det in detectors.items():
            visst = det.g(spacecraft_state)
            colname = f"{name} {_column_label}"
            dvis.append((colname, util._label_positive_count([visst], _states)))
        return dvis
    return None


############################################
### Internal definitions                 ###
############################################

_column_label = "visibility"
_states = "ny"  # no/yes
# How far (s) inside a pass its first and last samples are. The event times
# are accurate to about a microsecond.
_EDGE = 1e-3


def _validate(value, key="visibility"):
    if value is None or value is False:
        value = []
    if not isinstance(value, (list, tuple)):
        raise ValueError(
            f"{key} must be a sequence of tell.Station objects; "
            f"use events={{'{key}': [station]}}"
        )
    if any(not isinstance(station, Station) for station in value):
        raise ValueError(
            f"{key} entries must be tell.Station objects; "
            f"use events={{'{key}': [station]}}"
        )
    names = [station.name for station in value]
    if len(set(names)) != len(names):
        raise ValueError(
            f"{key} observer names must be unique; give each station a different name"
        )
    return list(value)


def _validate_visibility(value):
    options = value if isinstance(value, dict) else {"stations": value}
    if "stations" not in options or options.keys() - {"stations", "sample every"}:
        raise ValueError(
            "visibility takes a list of stations, or a dictionary with 'stations' "
            "and, optionally, 'sample every'"
        )
    step = options.get("sample every")
    if step is not None:
        step = util._validate_interval(step, "visibility 'sample every'")
    return {"stations": _validate(options["stations"]), "sample every": step}


def _add(events, propagator, forceenv, log_altitude, backward):
    """The detectors and loggers of the passes and, to sample them, the maxima."""
    options = events[_column_label]
    passes = _mkdetlog(options["stations"], propagator, forceenv)
    maxima = (
        _max_detlogs(options["stations"], propagator, forceenv)
        if options["sample every"] is not None
        else None
    )
    return passes, maxima


def _register(detlogs, events, generator):
    generator["event detectors"][_column_label] = {
        station.name: detector
        for station, (detector, _) in zip(
            events[_column_label]["stations"], detlogs[0], strict=True
        )
    }


def _post(detlogs, events, generator, reftime, output):
    _gentrans(detlogs[0], events, generator, reftime, output)


def _pass_offsets(detlogs, step, epoch, low, high, final):
    """Times (s after ``epoch``) at which to sample the passes.

    Return two arrays: the rises, maxima and sets, and times at most ``step``
    apart from each rise to its set. ``low`` and ``high`` bound the part of
    the run to sample, and ``final`` is the state at its end. The rises and
    sets are moved ``_EDGE`` into the pass, so that those states are labeled
    visible.
    """
    exact, regular = [np.empty(0)], [np.empty(0)]
    for (detector, logger), (_, max_logger) in zip(*detlogs, strict=True):
        edges = sorted(
            (
                float(event.getState().getDate().durationFrom(epoch)),
                event.isIncreasing(),
            )
            for event in logger.getLoggedEvents()
        )
        rises = [time + _EDGE for time, increasing in edges if increasing]
        sets = [time - _EDGE for time, increasing in edges if not increasing]
        # A pass under way at either end of the run has only one edge, or none
        if edges:
            if not edges[0][1]:
                rises.insert(0, -np.inf)
            if edges[-1][1]:
                sets.append(np.inf)
        elif detector.g(final) > 0:
            rises, sets = [-np.inf], [np.inf]
        maxima = np.array(
            [
                float(event.getState().getDate().durationFrom(epoch))
                for event in max_logger.getLoggedEvents()
                if not event.isIncreasing()
            ]
        )
        for rise, setting in zip(rises, sets, strict=True):
            first, last = max(rise, low), min(setting, high)
            if first > last:
                continue
            exact += [[first, last], maxima[(maxima > first) & (maxima < last)]]
            count = int(np.ceil((last - first) / step)) + 1
            regular.append(np.linspace(first, last, count))
    return np.concatenate(exact), np.concatenate(regular)


def _with_pass_times(requested, count, detlogs, events, epoch, final):
    """The times reached, in order, with those at which to sample the passes.

    The run reached the first ``count`` of the times ``requested``; ``epoch`` is the
    Orekit date of its start and ``final`` the state at its end. Passes are
    sampled from the first time requested, or from the start if there is only
    one, to the end. A time within half of ``_EDGE`` of another is left out,
    first the regular samples, then the rises, maxima and sets.
    """
    step = float(events[_column_label]["sample every"].to_value(u.s))
    start = convert._abstime_from_okad(epoch)
    asked = (requested - start).to_value(u.s)
    kept = asked[:count]
    first = float(asked[0]) if asked.size > 1 else 0.0
    end = float(final.getDate().durationFrom(epoch))
    if (first > end) if asked[-1] >= 0 else (first < end):
        return requested[:count]  # stopped before the first time requested
    added = np.empty(0)
    for group in _pass_offsets(
        detlogs, step, epoch, min(first, end), max(first, end), final
    ):
        group = np.unique(group)
        group = group[np.diff(group, prepend=-np.inf) > _EDGE / 2]
        taken = np.concatenate([kept, added])
        if taken.size:
            distance = np.abs(group[:, None] - taken[None, :]).min(axis=1)
            group = group[distance > _EDGE / 2]
        added = np.concatenate([added, group])
    if not added.size:
        return requested[:count]
    offsets = np.concatenate([kept, added])
    merged = atime.time_concat(requested[:count], start + added * u.s)
    return merged[np.argsort(offsets if asked[-1] >= 0 else -offsets, kind="stable")]


_event_type = util._EventType(
    "visibility",
    [],
    _validate_visibility,
    lambda value: bool(value["stations"]),
    _add,
    _register,
    _post,
    _statechar,
    result_key="visibility",
)


_max_key = "max elevation"


def _max_detlogs(stations, propagator, forceenv):
    detlogs = []
    for station in stations:
        earth = forceenv.body("earth")
        frame = TopocentricFrame(
            earth, geog._geodetic_point(station, earth), station.name
        )
        detector = (
            ElevationExtremumDetector(frame)
            .withMaxCheck(util._MAX_ELEVATION_MAX_CHECK)
            .withThreshold(util._ORBIT_EVENT_THRESHOLD)
        )
        detlogs.append((detector, util._make_evdet(propagator, detector)))
    return detlogs


def _add_max(events, propagator, forceenv, log_altitude, backward):
    return _max_detlogs(events[_max_key] or [], propagator, forceenv)


def _post_max(detlogs, events, generator, reftime, output):
    if events[_max_key] is None:
        return
    results = {}
    for station, (detector, logger) in zip(events[_max_key], detlogs, strict=True):
        table = util._event_transition_table(
            [logger],
            f"{station.name} {_max_key}",
            None,
            reftime,
            generator.get("event output frame"),
            generator.get("event frame descriptor"),
            fixed_label="max",
            event_filter=lambda ev: (
                not ev.isIncreasing()
                and detector.getElevation(ev.getState())
                >= station.minimum_elevation.radian
            ),
        )
        results[station.name] = (
            table if output == "pvt" or table is None else table.ephemeris()
        )
    generator[_max_key] = results


_max_event_type = util._EventType(
    _max_key,
    None,
    lambda value: (
        None if value is None or value is False else _validate(value, _max_key)
    ),
    bool,
    _add_max,
    lambda *args: None,
    _post_max,
    lambda *args: None,
    result_key=_max_key,
)
