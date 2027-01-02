"""Readers of tracking files, for `tellurion.od.Measurements.read`."""

import os
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import EarthLocation
from astropy.time import Time

from tellurion.core.geog import Station

# The columns of ExoAnalytic's files that are read, counted from zero. Azimuth,
# elevation and the Earth-fixed columns are left out: an EOD file has zeros there
_SENSOR, _TARGET, _DATE, _LATITUDE, _LONGITUDE, _HEIGHT = range(6)
_RTASC, _DECL, _UNCERTAINTY = 8, 9, 16


def read(file, format, options):
    """The arguments of `Measurements` for what a file has, as a list.

    There is one set for the sightings with a second station, and one for the
    others. ``options`` are those that were given, without the None.
    """
    reader, known = _reader(file, format)
    unknown = set(options) - known
    if unknown:
        raise ValueError(f"{min(unknown)} isn't for files in this format")
    return reader(_text(file), **options)


def write(measurements, file, format, options):
    """Write measurements to a file, given by its path or open."""
    name = _format_of(file) if format is None else format
    if not isinstance(name, str) or name.strip().lower() != "tdm":
        raise ValueError(f"format must be 'tdm', the only one to write, not {name!r}")
    from tellurion.ork import tracking_files  # noqa: PLC0415

    text = tracking_files.write_tdm(measurements, **options)
    if hasattr(file, "write"):
        file.write(text)
    else:
        Path(file).write_text(text, encoding="utf-8")


def _reader(file, format):
    """The reader of a format, and the options it takes."""
    if format is None:
        format = _format_of(file)
    found = _READERS.get(format.strip().lower()) if isinstance(format, str) else None
    if found is None:
        raise ValueError(f"format must be {_known_formats()}, not {format!r}")
    return found


def _known_formats():
    *names, last = map(repr, _READERS)
    return f"{', '.join(names)} or {last}"


def _format_of(file):
    """The format that a file's extension says it has."""
    name = file if isinstance(file, (str, os.PathLike)) else getattr(file, "name", "")
    extension = Path(name).suffix[1:].lower() if isinstance(name, (str, Path)) else ""
    extension = _EXTENSIONS.get(extension, extension)
    if extension not in _READERS:
        raise ValueError(
            f"can't tell the format of {str(name) or 'the file'!r} from its name; "
            f"give format, which can be {_known_formats()}"
        )
    return extension


def _text(file):
    """The text of a file, given by its path or open."""
    text = (
        file.read() if hasattr(file, "read") else Path(file).read_text(encoding="utf-8")
    )
    return text.decode("utf-8") if isinstance(text, bytes) else text


def _read_tdm(text, **options):
    from tellurion.ork import tracking_files  # noqa: PLC0415

    return tracking_files.read_tdm(text, **options)


def _read_crd(text, **options):
    from tellurion.ork import tracking_files  # noqa: PLC0415

    return tracking_files.read_crd(text, **options)


def _read_exoanalytic(text, target=None, sigma=None):
    """Read an EOD or EODC file, of the ExoAnalytic Solutions telescopes."""
    rows = []
    for number, line in enumerate(text.splitlines(), start=1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) <= _UNCERTAINTY:
            raise ValueError(
                f"line {number} has {len(fields)} columns; an EOD or EODC file has "
                f"at least {_UNCERTAINTY + 1}"
            )
        rows.append((number, fields))
    if not rows:
        raise ValueError("the file has no observations")
    rows = _only_target(rows, target)

    wanted = (_LATITUDE, _LONGITUDE, _HEIGHT, _RTASC, _DECL, _UNCERTAINTY)
    values = np.empty((len(rows), len(wanted)))
    days = np.empty((len(rows), 2))
    for row, (number, fields) in enumerate(rows):
        try:
            values[row] = [float(fields[column]) for column in wanted]
            days[row] = _julian_date(fields[_DATE])
        except ValueError as exc:
            raise ValueError(f"line {number} has a value that isn't a number") from exc
    latitude, longitude, height, rtasc, decl, uncertainty = values.T

    sites = {}
    stations = []
    for (_, fields), *site in zip(rows, latitude, longitude, height, strict=True):
        key = (fields[_SENSOR], *site)
        if key not in sites:
            sites[key] = _wgs84_station(*key)
        stations.append(sites[key])
    if sigma is None:
        sigma = {"radec": (uncertainty * u.urad).to(u.arcsec)}
    arguments = {
        "time": Time(*days.T, format="jd", scale="utc"),
        "station": stations,
        "rtasc": rtasc * u.deg,
        "decl": decl * u.deg,
        "sigma": sigma,
    }
    return [arguments]


def _only_target(rows, target):
    """The rows of one target, which must be given if there are several."""
    found = list(dict.fromkeys(fields[_TARGET] for _, fields in rows))
    if target is None:
        if len(found) == 1:
            return rows
        problem = f"the file has {len(found)} targets; choose one with target"
    else:
        chosen = [row for row in rows if row[1][_TARGET] == str(target).strip()]
        if chosen:
            return chosen
        problem = f"the file has no target {target}"
    shown = ", ".join(found[:10]) + (", ..." if len(found) > 10 else "")
    raise ValueError(f"{problem}. It has {shown}")


def _julian_date(text):
    """A Julian date as whole days and the rest, to keep all of its digits.

    One number would be rounded to 40 microseconds, in which a low satellite
    moves 30 cm.
    """
    whole, _, rest = text.partition(".")
    return float(whole), float(f"0.{rest or 0}")


def _wgs84_station(name, latitude, longitude, height):
    """A station at a height above the WGS84 ellipsoid, in meters.

    An EarthLocation stays at this point on any Earth model.
    """
    return Station(
        EarthLocation.from_geodetic(
            longitude * u.deg, latitude * u.deg, height * u.m, ellipsoid="WGS84"
        ),
        name,
    )


# Each format's reader, and the options it takes
_READERS = {
    "eod": (_read_exoanalytic, {"target", "sigma"}),
    "eodc": (_read_exoanalytic, {"target", "sigma"}),
    "tdm": (_read_tdm, {"target", "sigma", "stations", "halved"}),
    "crd": (_read_crd, {"target", "sigma", "stations"}),
}

# Other extensions: the ILRS's normal points and full-rate data
_EXTENSIONS = {"npt": "crd", "frd": "crd"}
