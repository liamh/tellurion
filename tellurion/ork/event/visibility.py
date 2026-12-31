"""The `'visibility'` dictionary entry in the `events` argument to
`prepare()` is a sequence of `tell.Station` objects with unique names.
A transitions dictionary will be created by `prepare()` in
`['visibility']`, with the station names serving as
indices and the start of the pass indicated by 'ny' (no visibility to
yes visibility) and end by 'yn' (yes visibility to no visibility).

See example `demod` in `demos/obsdemo.py`.
"""

from tellurion.core.geog import Station
from tellurion.ork import ensure_orekit_initialized, geog

from . import util

ensure_orekit_initialized()

from org.orekit.frames import TopocentricFrame
from org.orekit.propagation.events import ElevationDetector, ElevationExtremumDetector

############################################
### Required by the propagator (prop.py) ###
############################################


def _mkdetlog(events, propagator, forceenv):
    """Add detectors and loggers to the propagator giving visibility
    for an observer at the requested locations.

    `events["visibility"]`: A sequence of `~tellurion.Station` objects with
    unique names.

    """
    locations = events[_column_label]
    if any(not isinstance(station, Station) for station in locations):
        raise ValueError("visibility entries must be tell.Station objects")
    names = [station.name for station in locations]
    if len(set(names)) != len(names):
        raise ValueError("visibility observer names must be unique")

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

    locations = events[_column_label]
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


def _add(events, propagator, forceenv, log_altitude, backward):
    return _mkdetlog(events, propagator, forceenv)


def _register(detlogs, events, generator):
    generator["event detectors"][_column_label] = {
        station.name: detector
        for station, (detector, _) in zip(events[_column_label], detlogs, strict=True)
    }


_event_type = util._EventType(
    "visibility",
    [],
    _validate,
    bool,
    _add,
    _register,
    _gentrans,
    _statechar,
    result_key="visibility",
)


_max_key = "max elevation"


def _add_max(events, propagator, forceenv, log_altitude, backward):
    detlogs = []
    for station in events[_max_key] or []:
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
