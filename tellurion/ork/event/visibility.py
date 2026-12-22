"""The `'visibility'` dictionary entry in the `events` argument to
`prepare()` is a list of locations as produced by observer_location().
A transitions dictionary will be created by `prepare()` in
`['visibility']`, with the names of the observer locations serving as
indices and the start of the pass indicated by 'ny' (no visibility to
yes visibility) and end by 'yn' (yes visibility to no visibility).

See example `demod` in `demos/obsdemo.py`.
"""

from tellurion.ork import ensure_orekit_initialized

ensure_orekit_initialized()

from org.orekit.frames import TopocentricFrame
from org.orekit.propagation.events import ElevationDetector

from tellurion.ork import geog
from tellurion.core.geog import is_station

from . import util

############################################
### Required by the propagator (prop.py) ###
############################################

def _mkdetlog(events, propagator, forceenv):
    """Add detectors and loggers to the propagator giving visibility
    for an observer at the requested locations.

    `locations`: A list of dicts with the following keys
        `'location'`: An LLA, Earth-fixed Cartesian position or legacy location
        `'minelev'` : The minimum elevation (a u.Angle)
        `'name'`    : The name of the observing location (a string)

    """
    locations = events[_column_label]
    if any(not is_station(location) for location in locations):
        raise ValueError("visibility entries must be valid observer_location stations")
    names = [location["name"] for location in locations]
    if len(set(names)) != len(names):
        raise ValueError("visibility observer names must be unique")

    def single(obsloc, observer_body="earth"):
        """Make a visibility detector and logger for a single location
        and add it to the `propagator`."""
        if not is_station(obsloc):
            raise ValueError("visibility entries must be valid observer_location stations")
        earth = forceenv.body(observer_body)
        tf = TopocentricFrame(earth, geog.geodpt(obsloc["location"], earth), obsloc["name"])
        detector = ElevationDetector(tf).withConstantElevation(obsloc["minelev"].radian)
        return (detector, util._make_evdet(propagator, detector, True))

    return [single(ol) for ol in locations] # Add detectors and loggers for all locations

def _gentrans(detlogs, events, generator, reftime, output="et"):
    """Generate visibility transitions for an observer at the requested locations.
    """

    def transtable(obsloc, logger):
        """Add a column with the visibility transitions for a single observer location."""
        colname = " ".join([obsloc["name"],_column_label])
        if logger:
            pvt = util._event_transition_table(
                [logger], colname, _states, reftime,
                generator.get("event output frame"), generator.get("event frame descriptor"))
            if pvt:
                if output=="pvt":
                    return pvt
                else:
                    return pvt.ephemeris()

    locations = events[_column_label]
    names = [ol["name"] for ol in locations]
    generator["event detectors"][_column_label] = dict(zip(names, [dl[0] for dl in detlogs]))
    # Make a dict of the visibility transition ephemerides for all the locations
    generator[_column_label] \
        = dict(zip(names, [transtable(ol, dl[1]) for (ol, dl) in zip(locations, detlogs)]))
    return generator

def _statechar(detectors, spacecraft_state):
    """A single character, one of 'n' or 'y', for each location at each time step."""
    if detectors:
        dvis = []
        for name, det in detectors.items():
            visst = det.g(spacecraft_state)
            colname = " ".join([name, _column_label])
            dvis.append((colname, util._label_positive_count([visst], _states)))
        return dvis
    return None

############################################
### Internal definitions                 ###
############################################

_column_label = "visibility"
_states = "ny" # no/yes
