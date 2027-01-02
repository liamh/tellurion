from __future__ import annotations

import datetime
import hashlib
import importlib
import re
import sys
import warnings
from collections.abc import Sequence
from typing import Any

import astropy.units as u
import numpy as np
from astropy.time import Time

import tellurion.astro.time as atime
from tellurion.astro.units import rev as _rev
from tellurion.core import _credentials

# Example with Sentinel 3A
# isssent = tell.spacetrack_latest([25544, 41335])
# sentst = isssent[41335]

# NOT AN ACCURATE COMPUTATION OF CARTESIAN POSITION, IT ASSUMES KEPLER ELEMENTS ARE
# OSCULATING:
# sent_badpvt = tell.kepler(sentst.els, sentst.time).pvt() # This no longer works
# A better choice would be to use Orekit to propagate/convert;
# sentpvt = tell.propagate(sentst, 0*u.s, output='pvt').final_state
# np.linalg.norm(sentpvt.position_vector - sent_badpvt.position_vector, axis=-1)


def _spacetrack(module="spacetrack"):
    """Import the optional spacetrack package, or one of its modules."""
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] != "spacetrack":
            raise
        raise ImportError(
            "space-track.org queries require the optional 'spacetrack' package; "
            'install it with `pip install "tellurion[spacetrack]"`'
        ) from exc


class MeanElementSetT:
    """Mean elements, from a TLE or from space-track.org.

    Give a TLE by itself, and the rest is read from it::

        satellite = tell.MeanElementSetT(tle=text)

    `~tellurion.spacetrack_latest`, `~tellurion.spacetrack_history` and
    `~tellurion.spacetrack_query` fetch element sets from space-track.org.

    The object is either a single element set or a time series for one
    object.  For a time series, ``time`` is a vector `~astropy.time.Time`,
    each value in ``els`` is a vector `~astropy.units.Quantity`, and
    ``tle`` is ``[line1s, line2s]`` where each is a list of strings.
    For a single set, ``tle`` is ``[line1, line2]``.

    Parameters
    ----------
    els : dict, optional
        The elements by name, as quantities. Without it, the elements, time
        and catalog data are read from ``tle``.
    time : `~astropy.time.Time`, optional
        The epoch, if ``els`` is given.
    tle : str or sequence of str
        The TLE: a string, or a list of its lines. A name line before the two
        lines is optional. Several TLEs of one object give a time series, in
        order of epoch.
    model : str, optional
        The theory the elements belong to, by default ``"SGP4"``.
    scdata : dict, optional
        Catalog data about the object. A TLE gives ``catid``, its catalog
        number; ``intldes``, its international designator; and ``name``, if
        there is a name line. Give others here, such as
        ``{"name": "SENTINEL 3A", "type": "PAYLOAD"}``: they are added to the
        TLE's, and used instead of them where both have a value.

    Raises
    ------
    ValueError
        If ``tle`` can't be read: a line is missing, has the wrong length or
        checksum, or has a field that isn't a number, or the lines are of
        different objects.
    TypeError
        If ``tle`` is missing or isn't text, or ``time`` is given without
        ``els``.

    See Also
    --------
    propagate : Propagates the element set, with SGP4.
    spacetrack_latest : Fetches the latest element sets by catalog number.

    Notes
    -----
    The elements are for SGP4. Don't give them to `~tellurion.kepler`, which
    takes osculating elements.

    A TLE has no semimajor axis, period or altitudes. ``sma``, ``period``,
    ``peralt`` and ``apoalt`` are computed from its mean motion and
    eccentricity by two-body formulas, with the WGS 72 constants of SGP4, as
    Orekit's ``TLE`` does: mu = 398600.8 km³/s² and a radius of 6378.135 km.
    Space-track.org's own values can differ from them by a few meters.

    ``els["memod"]`` and ``els["memodd"]`` are the TLE fields as
    space-track gives them: ṅ/2 and n̈/6, not the derivatives of mean
    motion themselves.

    Examples
    --------
    >>> import astropy.units as u
    >>> import tellurion as tell
    >>> satellite = tell.MeanElementSetT(
    ...     tle='''SENTINEL 3A
    ... 1 41335U 16011A   26075.29441245  .00000119  00000-0  67121-4 0  9998
    ... 2 41335  98.6216 143.9843 0001241  96.1282 264.0040 14.26736471524815'''
    ... )
    >>> print(satellite.time.iso, satellite.els["inc"])
    2026-03-16 07:03:57.236 98.6216 deg
    >>> result = tell.propagate(satellite, 90 * u.min)
    >>> print(result.propagator)
    sgp4
    """

    def __init__(
        self,
        els: dict[str, u.Quantity] | None = None,
        time: Time | None = None,
        tle: str | Sequence[Any] | None = None,
        model: str = "SGP4",
        scdata: dict[str, Any] | None = None,
    ) -> None:
        if els is None:
            if time is not None:
                raise TypeError(
                    "time was given without els. To read a TLE, give it alone, as "
                    "MeanElementSetT(tle=...): the epoch comes from the TLE."
                )
            parsed = _meanelset(_tle_records(tle), scalar=True)
            els, time, tle = parsed.els, parsed.time, parsed.tle
            scdata = {**parsed.scdata, **(scdata or {})}
        self.els = els
        self.time = time
        self.tle = tle
        self.model = model
        self.scdata = {} if scdata is None else scdata

    def __repr__(self):
        n = "" if self.time.isscalar else ", n=" + str(self.time.size)
        return (
            f"MeanElementSetT(name={self.scdata.get('name')!r}, "
            f"time={self.time!r}, model={self.model!r}{n})"
        )

    def __len__(self):
        if self.time.isscalar:
            raise TypeError("a scalar MeanElementSetT has no len()")
        return len(self.time)

    def __getitem__(self, key):
        """Index a series like a numpy array: an integer gives a scalar
        element set, a slice, index list or boolean mask gives a series.
        """
        if self.time.isscalar:
            raise TypeError("a scalar MeanElementSetT is not subscriptable")
        idx = np.arange(len(self.time))[key]
        if np.ndim(idx) == 0:
            i = int(idx)
            tle = [self.tle[0][i], self.tle[1][i]]
        else:
            tle = [[lines[i] for i in idx] for lines in self.tle]
        els = {k: v[idx] for k, v in self.els.items()}
        return MeanElementSetT(els, self.time[idx], tle, self.model, self.scdata)

    # Equal by value and mutable, so unhashable (as Python would make it
    # anyway for a class defining __eq__ alone)
    __hash__ = None

    def __eq__(self, other):
        if not isinstance(other, MeanElementSetT):
            return NotImplemented
        # A TLE may be held as a list or a tuple of its two lines
        return (
            [
                list(lines) if isinstance(lines, (list, tuple)) else lines
                for lines in self.tle
            ]
            == [
                list(lines) if isinstance(lines, (list, tuple)) else lines
                for lines in other.tle
            ]
            and self.model == other.model
            and self.scdata == other.scdata
        )


def _num(stdict, key, unit, scale=1.0):
    val = stdict.get(key)
    return (np.nan if val in (None, "") else scale * float(val)) * unit


def satdata(stdict):
    # gp endpoint: EPOCH is a full ISO 8601 string with sub-second precision,
    # e.g. "2026-03-01T12:34:56.789012". No separate EPOCH_MICROSECONDS field.
    # Missing or null numeric fields become NaN.
    epoch = atime.abstime(stdict["EPOCH"])
    orbels = {
        "sma": _num(stdict, "SEMIMAJOR_AXIS", u.km),
        "ecc": _num(stdict, "ECCENTRICITY", u.dimensionless_unscaled),
        "inc": _num(stdict, "INCLINATION", u.deg),
        "raan": _num(stdict, "RA_OF_ASC_NODE", u.deg),
        "argper": _num(stdict, "ARG_OF_PERICENTER", u.deg),
        "ma": _num(stdict, "MEAN_ANOMALY", u.deg),
        "memo": _num(stdict, "MEAN_MOTION", _rev / u.day),
        # The TLE fields: ṅ/2 and n̈/6, not the derivatives themselves
        "memod": _num(stdict, "MEAN_MOTION_DOT", _rev / (u.day * u.day)),
        "memodd": _num(stdict, "MEAN_MOTION_DDOT", _rev / (u.day * u.day * u.day)),
        "period": _num(stdict, "PERIOD", u.min),
        "peralt": _num(stdict, "PERIAPSIS", u.km),  # was PERIGEE in tle_latest
        "apoalt": _num(stdict, "APOAPSIS", u.km),  # was APOGEE in tle_latest
        "B": _num(stdict, "BSTAR", u.m * u.m / u.kg, 12.7416),
    }
    return (orbels, epoch)


def stscdata(stdata):
    data = {
        "name": stdata["OBJECT_NAME"],
        "type": stdata["OBJECT_TYPE"],
        "catid": int(stdata["NORAD_CAT_ID"]),  # was OBJECT_NUMBER in tle_latest
        "intldes": stdata["OBJECT_ID"],
    }
    # Records made from a TLE leave out what it doesn't give
    return {k: v for k, v in data.items() if v is not _ABSENT}


_ABSENT = object()

# SGP4's constants, from WGS 72, as in Orekit's TLEConstants (MU, EARTH_RADIUS),
# with which its TLE class also computes a semimajor axis from the mean motion.
_SGP4_MU = 398600.8  # km3/s2
_SGP4_RADIUS = 6378.135  # km

_TLE_EXAMPLE = (
    "Give the two lines of the TLE, with or without its name line before them, as "
    "one string or a list of lines."
)
# Letters that stand for the first two digits of catalog numbers over 99999
_ALPHA5 = "ABCDEFGHJKLMNPQRSTUVWXYZ"


def _tle_lines(tle):
    """The lines of a TLE, or of several, as a flat list without blanks."""
    if isinstance(tle, str):
        tle = [tle]
    elif (
        isinstance(tle, (list, tuple))
        and len(tle) == 2
        and all(isinstance(part, (list, tuple)) for part in tle)
        and len(tle[0]) == len(tle[1])
    ):
        # As a series holds them: all the first lines, then all the second
        tle = [line for pair in zip(*tle, strict=True) for line in pair]
    if not isinstance(tle, (list, tuple)) or not all(isinstance(x, str) for x in tle):
        raise TypeError(
            f"tle must be a string or a list of lines, not {type(tle).__name__}. "
            f"{_TLE_EXAMPLE}"
        )
    lines = [line.strip() for text in tle for line in text.splitlines()]
    return [line for line in lines if line]


def _is_tle_line(line, number):
    return re.match(rf"{number} [ \dA-Z][ \d]{{3}}\d", line) is not None


def _check_tle_line(line):
    if len(line) != 69:
        raise ValueError(
            f"a TLE line has 69 characters, but this has {len(line)}: {line!r}"
        )
    total = sum(int(c) if c.isdecimal() else c == "-" for c in line[:68]) % 10
    if line[68] != str(total):
        raise ValueError(
            f"wrong checksum in a TLE line: the digits add up to {total}, but it ends "
            f"with {line[68]!r}. Check that the line was copied exactly: {line!r}"
        )


def _tle_year(digits):
    """The year of two digits in a TLE: 1957 to 2056."""
    year = int(digits)
    return year + (1900 if year >= 57 else 2000)


def _tle_exponential(field):
    """A TLE number such as `` 67121-4``, for 0.67121e-4."""
    mantissa, exponent = field[:6].strip(), field[6:].strip()
    if not mantissa:
        return 0.0
    sign = "-" if mantissa[0] == "-" else ""
    return float(f"{sign}0.{mantissa.lstrip('+-')}e{exponent or 0}")


def _tle_catid(field):
    if field[0] in _ALPHA5:
        return (10 + _ALPHA5.index(field[0])) * 10000 + int(field[1:])
    return int(field)


def _tle_record(name, line1, line2):
    """The gp record, as space-track gives it, of one TLE."""
    for line in (line1, line2):
        _check_tle_line(line)
    if line1[2:7] != line2[2:7]:
        raise ValueError(
            "the two lines of a TLE are of different objects: catalog numbers "
            f"{line1[2:7].strip()} and {line2[2:7].strip()}"
        )
    try:
        # Days of the year are UTC days, which Time counts right across a leap
        # second; adding a duration wouldn't
        year = _tle_year(line1[18:20])
        start = Time(f"{year}-01-01", scale="utc")
        day = int(line1[20:23]) - 1
        epoch = Time(
            start.jd1 + day, start.jd2 + float(line1[23:32]), format="jd", scale="utc"
        )
        epoch.precision = 6  # exact, as 1e-8 day is 864 microseconds
        ecc = float("0." + line2[26:33].replace(" ", "0"))
        motion = float(line2[52:63])  # rev/day
        sma = (_SGP4_MU * (86400 / (2 * np.pi * motion)) ** 2) ** (1 / 3)
        launch = line1[9:17].strip()
        return {
            "EPOCH": epoch.isot,
            "SEMIMAJOR_AXIS": sma,
            "ECCENTRICITY": ecc,
            "INCLINATION": float(line2[8:16]),
            "RA_OF_ASC_NODE": float(line2[17:25]),
            "ARG_OF_PERICENTER": float(line2[34:42]),
            "MEAN_ANOMALY": float(line2[43:51]),
            "MEAN_MOTION": motion,
            "MEAN_MOTION_DOT": float(line1[33:43].replace(" ", "") or 0),
            "MEAN_MOTION_DDOT": _tle_exponential(line1[44:52]),
            "BSTAR": _tle_exponential(line1[53:61]),
            "PERIOD": 1440 / motion,
            "PERIAPSIS": sma * (1 - ecc) - _SGP4_RADIUS,
            "APOAPSIS": sma * (1 + ecc) - _SGP4_RADIUS,
            "OBJECT_NAME": _ABSENT if name is None else name,
            "OBJECT_TYPE": _ABSENT,
            "NORAD_CAT_ID": _tle_catid(line1[2:7]),
            # 16011A in a TLE is 2016-011A at space-track
            "OBJECT_ID": f"{_tle_year(launch[:2])}-{launch[2:]}" if launch else _ABSENT,
            "TLE_LINE1": line1,
            "TLE_LINE2": line2,
        }
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(
            f"a field of this TLE isn't a valid number ({exc}):\n{line1}\n{line2}"
        ) from exc


def _tle_records(tle):
    """The gp records of the TLEs in ``tle``, which must be of one object."""
    if tle is None:
        raise TypeError(f"MeanElementSetT needs a TLE. {_TLE_EXAMPLE}")
    records, name, line1 = [], None, None
    for line in _tle_lines(tle):
        if line1 is not None:
            if not _is_tle_line(line, 2):
                raise ValueError(f"line 2 of a TLE must follow {line1!r}, not {line!r}")
            records.append(_tle_record(name, line1, line))
            name = line1 = None
        elif _is_tle_line(line, 1):
            line1 = line
        elif _is_tle_line(line, 2) and len(line) == 69:
            raise ValueError(f"line 1 of a TLE is missing before {line!r}")
        elif name is not None:
            raise ValueError(f"line 1 of a TLE must follow its name, not {line!r}")
        else:
            name = line.removeprefix("0 ").strip()
    if line1 is not None:
        raise ValueError(f"line 2 of a TLE is missing after {line1!r}")
    if name is not None or not records:
        found = "nothing" if name is None else repr(name)
        raise ValueError(f"no TLE lines found in {found}. {_TLE_EXAMPLE}")
    numbers = sorted({record["NORAD_CAT_ID"] for record in records})
    if len(numbers) > 1:
        raise ValueError(
            f"these TLEs are of different objects: catalog numbers {numbers}. "
            "Make a MeanElementSetT for each."
        )
    return records


def _meanelset(records, scalar=False):
    """Combine the gp records of one object into a `MeanElementSetT`,
    sorted by increasing epoch.  A single record gives a scalar set if
    ``scalar`` is true, else a length-1 series.
    """
    records = sorted(records, key=lambda r: r["EPOCH"])
    sats = [satdata(r) for r in records]
    last = records[-1]
    if scalar and len(records) == 1:
        els, time = sats[0]
        tle = [last["TLE_LINE1"], last["TLE_LINE2"]]
    else:
        els = {
            k: u.Quantity([s[0][k].to(sats[0][0][k].unit) for s in sats])
            for k in sats[0][0]
        }
        time = Time([s[1] for s in sats])
        tle = [[r["TLE_LINE1"] for r in records], [r["TLE_LINE2"] for r in records]]
    model = last.get("MEAN_ELEMENT_THEORY") or "SGP4"
    return MeanElementSetT(els, time, tle, model, stscdata(last))


def _by_catid(records, scalar=False):
    groups = {}
    for r in records:
        groups.setdefault(int(r["NORAD_CAT_ID"]), []).append(r)
    return {cid: _meanelset(g, scalar) for cid, g in groups.items()}


def spacetrack_query(class_="gp", stclient=None, recent=30, **predicates):
    """Query space-track.org with any predicates `spacetrack.py` accepts.

    Parameters
    ----------
    class_ : str, optional
        Request class: ``"gp"`` (default, latest element set per
        object), ``"gp_history"`` (all historical element sets),
        or any other class known to `spacetrack.SpaceTrackClient`
        (e.g. ``"satcat"``, ``"decay"``, ``"cdm_public"``).
    stclient : `spacetrack.SpaceTrackClient`, optional
        Client to use; default prompts via `get_stclient`.
    recent : float or None, optional
        For class ``"gp"`` only: keep only element sets whose epoch is
        within this many days of now (default 30).  ``gp`` holds every
        object not marked decayed, including lost or deep-space objects
        whose last elements are decades old; this restricts the result
        to objects that are actively tracked.  ``None`` applies no
        restriction.  Ignored for other classes, and when an explicit
        ``epoch`` predicate is given.
    **predicates
        Passed straight to the client: field names such as
        ``norad_cat_id``, ``object_name``, ``epoch``, ``inclination``,
        plus ``orderby``, ``limit``, etc.  Values may use
        `spacetrack.operators`, e.g. ``epoch=op.inclusive_range(a, b)``,
        ``object_name=op.like("STARLINK")``, ``inclination=op.greater_than(98)``.

    Returns
    -------
    dict of {int: `MeanElementSetT`} keyed by NORAD ID for ``gp`` and
    ``gp_history`` (``gp`` gives single sets; ``gp_history`` gives a
    time series per object, ascending in time); otherwise the list of
    raw record dictionaries from space-track.

    Examples
    --------
    >>> import spacetrack.operators as op  # doctest: +SKIP
    >>> tell.spacetrack_query(
    ...     object_name=op.like("SENTINEL"), limit=5
    ... )  # doctest: +SKIP
    >>> tell.spacetrack_query(
    ...     periapsis=op.less_than(500), apoapsis=op.greater_than(35000), recent=7
    ... )  # doctest: +SKIP
    >>> tell.spacetrack_query(norad_cat_id=15875, recent=None)  # doctest: +SKIP
    >>> tell.spacetrack_query(
    ...     "gp_history", norad_cat_id=25544, epoch=op.inclusive_range(t0, t1)
    ... )  # doctest: +SKIP
    """
    op = _spacetrack("spacetrack.operators")
    if stclient is None:
        stclient = get_stclient()
    if class_ == "gp" and recent is not None and "epoch" not in predicates:
        cutoff = datetime.datetime.now(datetime.UTC).replace(
            tzinfo=None
        ) - datetime.timedelta(days=recent)
        predicates["epoch"] = op.greater_than(cutoff)
    records = getattr(stclient, class_)(**predicates)
    if isinstance(records, str):
        raise ValueError(f"space-track class {class_!r} returned non-JSON data")
    if class_ in ("gp", "gp_history"):
        return _by_catid(records, scalar=(class_ == "gp"))
    return list(records)


def spacetrack_latest(satnums, stclient=None, recent=None):
    """Latest element set for each NORAD ID in ``satnums`` (an int or a
    list of ints).

    Parameters
    ----------
    satnums : int or list of int
        NORAD catalog IDs.
    stclient : `spacetrack.SpaceTrackClient`, optional
    recent : float or None, optional
        Only accept element sets with epoch within this many days of
        now; objects without one are absent from the result.  Default
        ``None``: no restriction, so lost or deep-space objects return
        their last (possibly very old) element set.

    Returns
    -------
    dict of {int: `MeanElementSetT`}
        Keyed by NORAD ID, each a single (scalar-time) element set.
    """
    return spacetrack_query(
        "gp", stclient, recent, norad_cat_id=satnums, orderby="epoch desc"
    )


def spacetrack_history(satnums, start, end, stclient=None, in_orbit=False):
    """Element sets with epochs between ``start`` and ``end`` (inclusive).

    Parameters
    ----------
    satnums : int or list of int
        NORAD catalog IDs.
    start, end : anything accepted by `tellurion.abstime`
        Absolute times bounding the epochs.
    stclient : `spacetrack.SpaceTrackClient`, optional
    in_orbit : bool, optional
        If true, first look up ``satnums`` in ``satcat`` and keep only
        objects with no decay date (still in orbit now), regardless of
        the requested time range.

    Returns
    -------
    dict of {int: `MeanElementSetT`}
        Keyed by NORAD ID, each a time series ascending in epoch
        (``time`` is a vector `~astropy.time.Time`, ``els`` values are
        vector quantities).  IDs with no data in the range are absent.
    """
    if in_orbit:
        if stclient is None:
            stclient = get_stclient()
        cat = spacetrack_query(
            "satcat", stclient, norad_cat_id=satnums, current="Y", decay=None
        )
        satnums = [int(r["NORAD_CAT_ID"]) for r in cat]
        if not satnums:
            return {}
    op = _spacetrack("spacetrack.operators")
    rng = op.inclusive_range(
        *[atime.abstime(t).utc.to_datetime() for t in (start, end)]
    )
    return spacetrack_query(
        "gp_history", stclient, norad_cat_id=satnums, epoch=rng, orderby="epoch asc"
    )


# One client per account, so users of one process never share a login (#79)
_clients = {}


def get_stclient():
    """The `space-track.org` client used when none is passed.

    Its username and password come from a `~tellurion.credentials` context,
    `~tellurion.set_credentials`, the ``SPACETRACK_IDENTITY`` and
    ``SPACETRACK_PASSWORD`` environment variables, or a prompt in an
    interactive session, in that order; otherwise
    `~tellurion.CredentialsError` is raised. One client is kept per account.

    An ``stclient`` defined in the ``__main__`` module, such as in a Python
    startup file, is still used, but is deprecated: use the environment
    variables or `~tellurion.set_credentials` instead.
    """
    stclient = getattr(sys.modules.get("__main__"), "stclient", None)
    if stclient:
        warnings.warn(
            "an stclient defined in __main__ is deprecated: set "
            "SPACETRACK_IDENTITY and SPACETRACK_PASSWORD, or call "
            'tell.set_credentials("spacetrack", identity=..., password=...)',
            DeprecationWarning,
            stacklevel=3,
        )
        return stclient
    found = _credentials.lookup("spacetrack")
    key = (found["identity"], hashlib.sha256(found["password"].encode()).hexdigest())
    if key not in _clients:
        _clients[key] = _spacetrack().SpaceTrackClient(
            identity=found["identity"], password=found["password"]
        )
    return _clients[key]
