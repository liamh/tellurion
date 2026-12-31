import datetime
import hashlib
import importlib
import sys
import warnings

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
    """Mean elements, usually defined by fetching from space-track.org.

    The object is either a single element set or a time series for one
    object.  For a time series, ``time`` is a vector `~astropy.time.Time`,
    each value in ``els`` is a vector `~astropy.units.Quantity`, and
    ``tle`` is ``[line1s, line2s]`` where each is a list of strings.
    For a single set, ``tle`` is ``[line1, line2]``.

    ``els["memod"]`` and ``els["memodd"]`` are the TLE fields as
    space-track gives them: ṅ/2 and n̈/6, not the derivatives of mean
    motion themselves.
    """

    def __init__(self, els, time, tle, model, scdata):
        self.els = els
        self.time = time
        self.tle = tle
        self.model = model
        self.scdata = scdata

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
    return {
        "name": stdata["OBJECT_NAME"],
        "type": stdata["OBJECT_TYPE"],
        "catid": int(stdata["NORAD_CAT_ID"]),  # was OBJECT_NUMBER in tle_latest
        "intldes": stdata["OBJECT_ID"],
    }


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
