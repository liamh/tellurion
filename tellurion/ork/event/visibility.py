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
from org.orekit.propagation.events import ElevationDetector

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


def _validate(value):
    if value is None or value is False:
        value = []
    if not isinstance(value, (list, tuple)):
        raise ValueError(
            "visibility must be a sequence of tell.Station objects; "
            "use events={'visibility': [station]}"
        )
    if any(not isinstance(station, Station) for station in value):
        raise ValueError(
            "visibility entries must be tell.Station objects; "
            "use events={'visibility': [station]}"
        )
    names = [station.name for station in value]
    if len(set(names)) != len(names):
        raise ValueError(
            "visibility observer names must be unique; "
            "give each station a different name"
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
