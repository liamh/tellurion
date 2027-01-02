"""Tracking files that Orekit parses, for `tellurion.od.Measurements`.

Tracking Data Messages (TDM), from CCSDS, and the Consolidated Laser Ranging Data
format (CRD), from the ILRS. The readers give the arguments of `Measurements` for
each group of sightings.
"""

import warnings

import astropy.units as u
import numpy as np
from astropy import constants
from astropy.time import Time
from jpype import JArray, JClass, JImplements, JInt, JOverride

from tellurion.core.space_observer import SpaceObserver
from tellurion.ork import convert, ensure_orekit_initialized

ensure_orekit_initialized()

from java.io import ByteArrayInputStream
from java.lang import StringBuilder, Throwable
from java.util import ArrayList
from org.orekit.data import DataContext, DataSource
from org.orekit.files.ccsds.definitions import FrameFacade, TimeSystem
from org.orekit.files.ccsds.ndm import ParserBuilder, WriterBuilder
from org.orekit.files.ccsds.ndm.tdm import (
    AngleType,
    IntegrationReference,
    ObservationsBlock,
    ObservationType,
    RangeUnits,
    Tdm,
    TdmHeader,
    TdmMetadata,
    TimetagReference,
    TrackingMode,
)
from org.orekit.files.ccsds.section import Segment
from org.orekit.files.ccsds.utils.generation import KvnGenerator
from org.orekit.files.ilrs import CRDParser
from org.orekit.utils import IERSConventions

_C = constants.c.to_value(u.m / u.s)

# What the files have, in Orekit's units, and the unit for each of our quantities
_UNITS = {
    "azim": u.rad,
    "elev": u.rad,
    "rtasc": u.rad,
    "decl": u.rad,
    "range": u.m,
    "twoway_range": u.m,
    "turnaround_range": u.m,
    "fourway_range": u.m,
    "bistatic_range": u.m,
    "rangerate": u.m / u.s,
    "twoway_rangerate": u.m / u.s,
    "bistatic_rangerate": u.m / u.s,
    "tdoa": u.s,
}
_PAIRS = (
    "turnaround_range",
    "fourway_range",
    "bistatic_range",
    "bistatic_rangerate",
    "tdoa",
)
# These are for half of the signal's path, which a TDM usually has the whole of
_HALF_OF_PATH = (
    "twoway_range",
    "twoway_rangerate",
    "turnaround_range",
    "fourway_range",
)
_ANGLES = {"AZEL": ("azim", "elev"), "RADEC": ("rtasc", "decl")}


@JImplements("org.orekit.data.DataSource$StreamOpener")
class _Opener:
    def __init__(self, text):
        self.text = text

    @JOverride
    def openOnce(self):
        return ByteArrayInputStream(self.text.encode("utf-8"))


@JImplements("org.orekit.utils.Formatter")
class _Formatter:
    """Writes times to a nanosecond, and values with every digit."""

    @JOverride
    def toString(self, *args):
        if len(args) == 1 and isinstance(args[0], float):
            return repr(float(args[0]))
        if len(args) == 1:
            day, time = args[0].getDate(), args[0].getTime()
            args = (day.getYear(), day.getMonth(), day.getDay())
            args += (time.getHour(), time.getMinute(), time.getSecond())
        *fields, second = args
        nanoseconds = round(float(second) * 1e9)
        if nanoseconds >= 60 * 10**9 > float(second) * 1e9:
            nanoseconds -= 1  # don't round up into the next minute
        year, month, day, hour, minute = map(int, fields)
        whole, rest = divmod(nanoseconds, 10**9)
        return (
            f"{year:04d}-{month:02d}-{day:02d}T{hour:02d}:{minute:02d}:"
            f"{whole:02d}.{rest:09d}"
        )


def _parse(parse, text, kind):
    try:
        return parse(DataSource(f"measurements.{kind}", _Opener(text)))
    except Throwable as exc:
        raise ValueError(f"this isn't a valid {kind.upper()} file: {exc}") from exc


class _Sightings:
    """Collects values into sightings: one station, or a pair of them, at one time."""

    def __init__(self):
        self.rows = []
        self.latest = {}
        self.epoch = None
        self.frame = None

    def add(self, date, station, values, *, second="", delay=0.0):
        """Add values that were received ``delay`` seconds after this date."""
        self.epoch = self.epoch or date
        time = date.durationFrom(self.epoch) + delay
        # To a nanosecond, as dates are rounded elsewhere
        key = (round(time, 9), station)
        row = self.latest.get(key)
        if (
            row is None
            or row["values"].keys() & values.keys()
            or (second and row["second"] not in ("", second))
        ):
            row = {"time": time, "station": station, "second": "", "values": {}}
            self.rows.append(row)
            self.latest[key] = row
        row["second"] = second or row["second"]
        row["values"] |= values

    def set_frame(self, name):
        """Note the frame of right ascension and declination."""
        if name is None:
            raise ValueError("the file has right ascension without its REFERENCE_FRAME")
        if self.frame not in (None, name):
            raise ValueError(
                f"the file has directions in two frames, {self.frame} and {name}"
            )
        self.frame = name

    def arguments(self, stations, sigma):
        """The arguments of `Measurements`, for rows with a second station or not."""
        measured = {name for row in self.rows for name in row["values"]}
        sigma = {} if sigma is None else dict(sigma)
        for key in sigma:
            if _QUANTITY_OF.get(key, key) not in measured:
                raise ValueError(
                    f"sigma is given for {key}, which the file doesn't have"
                )
        start = convert._abstime_from_okad(self.epoch)
        for paired in (False, True):
            rows = [row for row in self.rows if bool(row["second"]) == paired]
            if not rows:
                continue
            names = {name for row in rows for name in row["values"]}
            result = {
                name: [row["values"].get(name, np.nan) for row in rows] * unit
                for name, unit in _UNITS.items()
                if name in names
            }
            result["time"] = start + [row["time"] for row in rows] * u.s
            result["station"] = [stations[row["station"]] for row in rows]
            if paired:
                result["second_station"] = [stations[row["second"]] for row in rows]
            if "rtasc" in names:
                result["frame"] = self.frame
            result["sigma"] = {
                key: value
                for key, value in sigma.items()
                if _QUANTITY_OF.get(key, key) in names
            } or None
            yield result


# The keys of ``sigma`` that aren't the name of a quantity
_QUANTITY_OF = {"angles": "azim", "radec": "rtasc"}


def _warn_skipped(skipped):
    if skipped:
        warnings.warn(
            "not read from the file: " + "; ".join(sorted(skipped)),
            stacklevel=4,
        )


def read_tdm(text, *, target=None, stations=None, sigma=None, halved=False):
    """Read a Tracking Data Message, in its text (KVN) or XML form."""
    message = _parse(ParserBuilder().buildTdmParser().parseMessage, text, "tdm")
    segments = [
        (segment.getMetadata(), segment.getData()) for segment in message.getSegments()
    ]
    found = [
        str(name)
        for metadata, _ in segments
        for name in metadata.getParticipants().values()
    ]
    stations = _by_name(stations, dict.fromkeys(found))
    target = _satellite([metadata for metadata, _ in segments], target, stations)
    sightings = _Sightings()
    skipped = set()
    for metadata, data in segments:
        names = [str(name) for name in metadata.getParticipants().values()]
        if target in names:
            _read_segment(metadata, data, target, stations, halved, sightings, skipped)
    if not sightings.rows:
        raise ValueError(
            f"the file has no measurements of {target} that can be read"
            + (f" ({'; '.join(sorted(skipped))})" if skipped else "")
        )
    _warn_skipped(skipped)
    return list(sightings.arguments(stations, sigma))


def _by_name(stations, found):
    """The stations by name, from one or several."""
    if stations is None:
        raise ValueError(
            "stations is needed: the file names the stations but doesn't say where "
            "they are. Give a tell.Station for each, with the name that the file "
            f"has. It has {', '.join(found)}"
        )
    try:
        stations = list(stations)
    except TypeError:
        stations = [stations]
    return {station.name: station for station in stations}


def _satellite(segments, target, stations):
    """The name of the satellite, among the participants."""
    found = {
        str(name): None for each in segments for name in each.getParticipants().values()
    }
    if target is not None:
        if str(target) not in found:
            raise ValueError(
                f"the file has no target {target}. It has {', '.join(found)}"
            )
        return str(target)
    others = [name for name in found if name not in stations]
    if len(others) != 1:
        raise ValueError(
            "can't tell which participant is the satellite; choose it with target, "
            "and give a station for each that is one. The file has " + ", ".join(found)
        )
    return others[0]


def _read_segment(metadata, data, target, stations, halved, sightings, skipped):
    names = {
        int(number): str(name) for number, name in metadata.getParticipants().items()
    }
    kinds = _kinds(metadata, names, target, stations)
    warned = _not_allowed_for(metadata)
    interval = metadata.getIntegrationInterval()
    at = metadata.getIntegrationRef()
    to_middle = {
        IntegrationReference.START: interval / 2,
        IntegrationReference.END: -interval / 2,
    }.get(at, 0.0)
    sent = metadata.getTimetagRef() == TimetagReference.TRANSMIT
    angles = {}
    angle_type = str(metadata.getAngleType())
    frame = metadata.getReferenceFrame()
    for observation in data.getObservations():
        keyword = str(observation.getType())
        date, value = observation.getEpoch(), observation.getMeasurement()
        delay = 0.0
        if keyword in ("ANGLE_1", "ANGLE_2"):
            if kinds.get("receiver") is None:
                skipped.add(f"{keyword}, as no station receives it")
            elif angle_type not in _ANGLES:
                skipped.add(f"angles of type {angle_type}")
            elif sent:
                skipped.add("angles with the time of transmission")
            else:
                angles.setdefault(date, {})[keyword] = value
            continue
        if keyword == "DOPPLER_INTEGRATED":
            # The mean over an interval is about the rate in the middle of it
            name = kinds.get("DOPPLER_INSTANTANEOUS")
            delay = to_middle
        else:
            name = kinds.get(keyword)
        if name is None:
            skipped.add(keyword)
            continue
        if keyword.startswith("DOPPLER") and abs(value) >= _C:
            # JAXA's files of IKAROS have mm/s
            raise ValueError(
                f"{keyword} at {date} is faster than light. A TDM has it in km/s, "
                "so this file seems to have another unit"
            )
        if keyword == "RANGE":
            if metadata.getRangeUnits() == RangeUnits.RU:
                skipped.add("RANGE in range units (RU)")
                continue
            if metadata.getRawRangeModulus():
                skipped.add("RANGE that is ambiguous (RANGE_MODULUS)")
                continue
        whole = value * 2 if halved and name in _HALF_OF_PATH else value
        if sent:
            if keyword != "RANGE":
                skipped.add(f"{keyword} with the time of transmission")
                continue
            delay = whole / _C
        if name in _HALF_OF_PATH:
            value = whole / 2
        if name == "tdoa":
            # A TDM has the second path minus the first
            value = -value
        skipped |= warned
        sightings.add(
            date,
            kinds["receiver"],
            {name: value},
            second=kinds["second"] if name in _PAIRS else "",
            delay=delay,
        )
    for date, pair in angles.items():
        if len(pair) < 2:
            skipped.add("angles without their other half")
            continue
        around, up = _ANGLES[angle_type]
        if angle_type == "RADEC":
            sightings.set_frame(None if frame is None else str(frame.getName()))
        sightings.add(
            date,
            kinds["receiver"],
            {around: pair["ANGLE_1"], up: pair["ANGLE_2"]},
        )


def _not_allowed_for(metadata):
    """Corrections that a segment gives but its values don't include."""
    found = set()
    if str(metadata.getCorrectionsApplied()) == "NO":
        found.add("corrections that the file gives but didn't apply")
    delays = [
        *metadata.getTransmitDelays().values(),
        *metadata.getReceiveDelays().values(),
    ]
    if any(float(delay) for delay in delays):
        found.add("the stations' transmit and receive delays")
    return found


def _kinds(metadata, names, target, stations):
    """What each keyword means for the path of the signal in a segment.

    The keys are keywords, with our name for each, and ``"receiver"`` and
    ``"second"``, the names of the stations.
    """

    def path(numbers):
        return [names[int(number)] for number in numbers or ()]

    def check(observers):
        for name in observers:
            if name not in stations:
                raise ValueError(
                    f"{name} isn't among the stations, and the satellite is {target}; "
                    f"give a tell.Station with the name {name!r}"
                )

    if metadata.getMode() == TrackingMode.SINGLE_DIFF:
        first, second = path(metadata.getPath1()), path(metadata.getPath2())
        if not (len(first) == len(second) == 2 and first[0] == second[0] == target):
            return {}
        check([first[1], second[1]])
        kinds = dict.fromkeys(("VLBI_DELAY", "DOR"), "tdoa")
        return kinds | {"receiver": first[1], "second": second[1]}

    steps = path(metadata.getPath())
    if target not in steps or steps[-1] == target:
        return {}
    check(name for name in steps if name != target)
    receiver, other = steps[-1], steps[0]
    kinds = {"receiver": receiver, "second": other}
    if len(steps) == 2:
        kinds |= {"RANGE": "range", "DOPPLER_INSTANTANEOUS": "rangerate"}
    elif len(steps) == 3 and steps[1] == target:
        way = "twoway" if receiver == other else "bistatic"
        kinds |= {
            "RANGE": f"{way}_range",
            "DOPPLER_INSTANTANEOUS": f"{way}_rangerate",
        }
    elif len(steps) == 5 and steps == steps[::-1]:
        if steps[1] == target:
            kinds |= {"RANGE": "turnaround_range", "second": steps[2]}
        elif steps[2] == target:
            if not isinstance(stations[steps[1]], SpaceObserver):
                raise ValueError(
                    f"{steps[1]} relays the signal, so give it as an od.SpaceObserver"
                )
            kinds |= {"RANGE": "fourway_range", "second": steps[1]}
    return kinds


def write_tdm(measurements, *, target, halved=False):
    """The text of a Tracking Data Message, in its KVN form."""
    lost = {"position", "velocity", "fdoa"} & set(measurements.obs.dtype.names)
    if lost:
        raise ValueError(
            f"a TDM has no place for {' or '.join(sorted(lost))}; select the "
            "sightings without it"
        )
    target = str(target).strip()
    if not target or target in measurements.stations:
        raise ValueError("target must be a name for the satellite, not a station's")
    dates = convert._abstime_to_okad(measurements.time)
    segments = ArrayList()
    for metadata, rows, columns in _segments(measurements, target, halved):
        metadata.setTimeSystem(TimeSystem.UTC)
        metadata.setStartTime(dates[rows[0]])
        metadata.setStopTime(dates[rows[-1]])
        block = ObservationsBlock()
        for row in rows:
            for keyword, values in columns.items():
                if np.isfinite(values[row]):
                    block.addObservation(
                        ObservationType.valueOf(keyword), dates[row], float(values[row])
                    )
        segments.add(Segment(metadata, block))

    header = TdmHeader()
    header.setFormatVersion(2.0)
    header.setCreationDate(convert._abstime_to_okad(Time.now()))
    header.setOriginator("TELLURION")
    message = Tdm(header, segments, IERSConventions.IERS_2010, DataContext.getDefault())
    text = StringBuilder()
    WriterBuilder().buildTdmWriter().writeMessage(
        KvnGenerator(text, 25, "tdm", 0.0, 0, _Formatter()), message
    )
    return str(text.toString())


# What a segment can have: the keywords for our quantities, and the signal's path,
# in which 1 is the station, 2 the satellite and 3 the second station
_SEGMENTS = (
    ({"ANGLE_1": "azim", "ANGLE_2": "elev"}, (2, 1)),
    ({"ANGLE_1": "rtasc", "ANGLE_2": "decl"}, (2, 1)),
    ({"RANGE": "range", "DOPPLER_INSTANTANEOUS": "rangerate"}, (2, 1)),
    (
        {"RANGE": "twoway_range", "DOPPLER_INSTANTANEOUS": "twoway_rangerate"},
        (1, 2, 1),
    ),
    (
        {"RANGE": "bistatic_range", "DOPPLER_INSTANTANEOUS": "bistatic_rangerate"},
        (3, 2, 1),
    ),
    ({"RANGE": "turnaround_range"}, (1, 2, 3, 2, 1)),
    ({"RANGE": "fourway_range"}, (1, 3, 2, 3, 1)),
    ({"VLBI_DELAY": "tdoa"}, None),
)


def _segments(measurements, target, halved):
    """The metadata, rows and values of each segment of a TDM."""
    obs = measurements.obs
    values = {name: _file_values(name, obs[name], halved) for name in obs.dtype.names}
    pairs = list(
        zip(
            measurements.station.tolist(),
            measurements.second_station.tolist(),
            strict=True,
        )
    )
    for station, second in dict.fromkeys(pairs):
        here = np.array([pair == (station, second) for pair in pairs])
        for keywords, path in _SEGMENTS:
            columns = {
                keyword: values[name]
                for keyword, name in keywords.items()
                if name in values
            }
            if not columns:
                continue
            known = np.any([np.isfinite(column) for column in columns.values()], axis=0)
            rows = np.flatnonzero(here & known)
            if not len(rows):
                continue
            metadata = TdmMetadata()
            metadata.addParticipant(1, station)
            metadata.addParticipant(2, target)
            if path is None or 3 in path:
                metadata.addParticipant(3, second)
            if path is None:
                metadata.setMode(TrackingMode.SINGLE_DIFF)
                metadata.setPath1(JArray(JInt)([2, 1]))
                metadata.setPath2(JArray(JInt)([2, 3]))
            else:
                metadata.setMode(TrackingMode.SEQUENTIAL)
                metadata.setPath(JArray(JInt)(path))
            metadata.setTimetagRef(TimetagReference.RECEIVE)
            if "RANGE" in columns:
                metadata.setRangeUnits(RangeUnits.km)
                metadata.setRawRangeModulus(0.0)
            if "ANGLE_1" in columns:
                fixed = "azim" in keywords.values()
                metadata.setAngleType(AngleType.AZEL if fixed else AngleType.RADEC)
                if not fixed:
                    metadata.setReferenceFrame(_frame_facade(measurements.frame.axes))
            yield metadata, rows.tolist(), columns


def _file_values(name, column, halved):
    """A column as a file has it, in Orekit's units, with NaN where it is missing."""
    mask = np.broadcast_to(getattr(column, "mask", False), column.shape)
    values = getattr(column, "unmasked", column).to_value(_UNITS[name])
    if name in _HALF_OF_PATH and not halved:
        values = values * 2
    if name == "tdoa":
        # A TDM has the second path minus the first
        values = -values
    return np.where(mask, np.nan, values)


def _frame_facade(axes):
    """A frame by the name that CCSDS gives it."""
    return FrameFacade.parse(
        {"GCRF": "ICRF"}.get(axes, axes),
        IERSConventions.IERS_2010,
        False,
        DataContext.getDefault(),
        True,
        False,
        False,
    )


def read_crd(text, *, target=None, stations=None, sigma=None):
    """Read laser ranging in the ILRS's CRD format, version 1 or 2."""
    passes = list(_parse(CRDParser().parse, text, "crd").getDataBlocks())
    passes = _passes_of(passes, target)
    found = dict.fromkeys(_crd_names(each.getHeader()) for each in passes)
    found = [f"{name} ({number})" for name, number in found]
    stations = _by_name(stations, found)
    ranges = [(each.getHeader(), list(each.getRangeData())) for each in passes]
    # A file can have normal points and the single ranges that they are made from
    if any(isinstance(row, _NormalPoint) for _, rows in ranges for row in rows):
        ranges = [
            (header, [row for row in rows if isinstance(row, _NormalPoint)])
            for header, rows in ranges
        ]
    sightings = _Sightings()
    skipped = set()
    used = {}
    corrected = False
    for header, rows in ranges:
        if not rows:
            continue
        way = _WAYS.get(str(header.getRangeType()))
        if way is None:
            skipped.add(f"ranges of type {header.getRangeType()}")
            continue
        names = _crd_names(header)
        station = next((stations[name] for name in names if name in stations), None)
        if station is None:
            skipped.add(f"station {names[0]} ({names[1]}), which wasn't given")
            continue
        used[station.name] = station
        corrected |= header.isTroposphericRefractionApplied()
        for row in rows:
            flight = row.getTimeOfFlight()
            # The fraction of the flight that is left at the time in the file
            left = _EVENTS.get(int(row.getEpochEvent()))
            if left is None:
                skipped.add(f"ranges with epoch event {row.getEpochEvent()}")
                continue
            sightings.add(
                row.getDate(),
                station.name,
                {f"{way}range": flight * _C / (2 if way else 1)},
                delay=left * flight,
            )
    if not sightings.rows:
        raise ValueError(
            "the file has no ranges that can be read"
            + (f" ({'; '.join(sorted(skipped))})" if skipped else "")
        )
    _warn_skipped(skipped)
    if corrected:
        warnings.warn(
            "ranges in the file are already corrected for the troposphere, so leave "
            "it out of the corrections of a fit",
            stacklevel=3,
        )
    return list(sightings.arguments(used, sigma))


_NormalPoint = JClass("org.orekit.files.ilrs.CRD$NptRangeMeasurement")
_WAYS = {"ONE_WAY": "", "TWO_WAY": "twoway_"}
# A time in the file is when the station received the light, when the satellite
# reflected it, or when the station sent it
_EVENTS = {0: 0.0, 1: 0.5, 2: 1.0}


def _passes_of(passes, target):
    """The passes of one satellite, which must be given if there are several."""
    found = {}
    for each in passes:
        header = each.getHeader()
        found.setdefault(str(header.getName()).lower(), []).append(each)
    if target is not None:
        wanted = str(target).strip().lower().lstrip("0")
        chosen = [
            each
            for each in passes
            if wanted
            in {
                str(name).strip().lower().lstrip("0")
                for name in (
                    each.getHeader().getName(),
                    each.getHeader().getIlrsSatelliteId(),
                    each.getHeader().getNoradId(),
                )
            }
        ]
        if chosen:
            return chosen
        raise ValueError(f"the file has no target {target}. It has {', '.join(found)}")
    if len(found) > 1:
        raise ValueError(
            f"the file has {len(found)} targets; choose one with target. It has "
            + ", ".join(found)
        )
    return passes


def _crd_names(header):
    """The name of a pass's station, and its number."""
    return str(header.getStationName()), str(header.getSystemIdentifier())
