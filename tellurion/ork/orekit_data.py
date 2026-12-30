"""Locate Orekit data: bundled snapshot first, cached download as fallback."""

import os
import re
import shlex
import shutil
import tempfile
import urllib.request
import zipfile
from datetime import UTC, date as calendar_date, datetime
from importlib import resources
from pathlib import Path

DATA_URLS = tuple(
    f"https://gitlab.orekit.org/orekit/orekit-data/-/archive/{b}/orekit-data-{b}.zip"
    for b in ("main", "master")
)
DATA_URL = DATA_URLS[0]
ENV_VAR = "TELLURION_OREKIT_DATA"
_MARKERS = ("tai-utc.dat", "UTC-TAI.history")


class OrekitDataError(RuntimeError):
    """The Orekit data could not be found, downloaded or used."""


def _valid(path):
    return path.is_dir() and any(any(path.rglob(m)) for m in _MARKERS)


def bundled_data_path():
    """Return the bundled data directory, or None if it is not present."""
    try:
        path = Path(str(resources.files("tellurion.ork") / "_orekit_data"))
    except (ModuleNotFoundError, TypeError):
        return None
    return path if _valid(path) else None


def cache_dir():
    """Directory where downloaded data is cached."""
    env = os.environ.get("TELLURION_CACHE")
    if env:
        return Path(env)
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "tellurion"


def _check_members(archive, root):
    """Refuse an archive with a member that would land outside ``root``.

    `zipfile` already strips such paths on extraction; refusing makes a
    malformed or hostile archive an error rather than a silent rewrite.
    """
    root = root.resolve()
    for name in archive.namelist():
        target = (root / name).resolve()
        if not target.is_relative_to(root):
            raise OrekitDataError(f"Orekit data archive has an unsafe path: {name!r}")


def download_orekit_data(dest=None, url=None):
    """Download and extract Orekit data into ``dest``; return its path."""
    dest = Path(dest) if dest else cache_dir() / "orekit-data"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        zpath = Path(tmp) / "orekit-data.zip"
        last_exc = None
        for candidate in (url,) if url else DATA_URLS:
            try:
                with urllib.request.urlopen(candidate, timeout=60) as resp:
                    with open(zpath, "wb") as f:
                        shutil.copyfileobj(resp, f)
                break
            except OSError as exc:
                # URLError, HTTPError and timeouts are all OSErrors: try the
                # next URL whichever way this one failed
                last_exc = exc
        else:
            raise OrekitDataError(
                f"Could not download Orekit data from {DATA_URLS}"
            ) from last_exc
        with zipfile.ZipFile(zpath) as z:
            _check_members(z, Path(tmp))
            z.extractall(tmp)
        roots = [p for p in Path(tmp).iterdir() if p.is_dir()]
        if len(roots) != 1 or not _valid(roots[0]):
            raise OrekitDataError("Downloaded archive does not contain Orekit data")
        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(roots[0]), str(dest))
    return dest


def orekit_data_path():
    """Return a directory with Orekit data.

    Order: ``TELLURION_OREKIT_DATA`` env var, bundled snapshot, cached
    download (fetched if missing).
    """
    env = os.environ.get(ENV_VAR)
    if env:
        path = Path(env).expanduser()
        if not _valid(path):
            raise OrekitDataError(
                f"{ENV_VAR}={env!r} is not an Orekit data directory: it must be "
                f"a directory containing {' or '.join(_MARKERS)}"
            )
        return path
    bundled = bundled_data_path()
    if bundled is not None:
        return bundled
    cached = cache_dir() / "orekit-data"
    if _valid(cached):
        return cached
    return download_orekit_data(cached)


def _data_selection():
    path = orekit_data_path().resolve()
    if os.environ.get(ENV_VAR):
        source = ENV_VAR
    elif (bundled := bundled_data_path()) is not None and path == bundled.resolve():
        source = "installed snapshot"
    else:
        source = "cache"
    commit = path / "SNAPSHOT_COMMIT"
    return path, source, commit.read_text().strip() if commit.is_file() else None


def _observed_weather_end(path):
    # This is the filename used by Tellurion's drag models in force.py.
    files = sorted(path.rglob("SpaceWeather-All-v1.2.txt"))
    if not files:
        return None
    observed = False
    last = None
    with files[0].open(encoding="utf-8") as data:
        for line in data:
            if line.strip() == "BEGIN OBSERVED":
                observed = True
            elif line.strip() == "END OBSERVED":
                return last
            elif observed and re.match(r"^\d{4}\s+\d{1,2}\s+\d{1,2}\s", line):
                last = calendar_date(*map(int, line.split()[:3]))
    return None


def _data_info(date):
    from astropy.time import Time  # noqa: PLC0415

    import tellurion.ork as ork  # noqa: PLC0415

    ork.ensure_orekit_initialized()
    from org.orekit.frames import FramesFactory  # noqa: PLC0415
    from org.orekit.time import TimeScalesFactory  # noqa: PLC0415
    from org.orekit.utils import IERSConventions  # noqa: PLC0415

    if date is None:
        day = datetime.now(UTC).date()
    elif isinstance(date, calendar_date) and not isinstance(date, datetime):
        day = date
    else:
        time = Time(date).utc
        if not time.isscalar:
            raise ValueError("date must be a scalar")
        day = calendar_date.fromisoformat(time.isot[:10])

    utc = TimeScalesFactory.getUTC()

    def day_of(absolute):
        if absolute.isInfinite():
            return None
        fields = absolute.getComponents(utc).getDate()
        return calendar_date(fields.getYear(), fields.getMonth(), fields.getDay())

    eop = FramesFactory.getEOPHistory(IERSConventions.IERS_2010, True)
    # getEndDate includes blank rows that Orekit loads as zero corrections.
    eop_end = next(
        (
            day_of(entry.getDate())
            for entry in reversed(eop.getEntries())
            if entry.getUT1MinusUTC() or entry.getX() or entry.getY()
        ),
        None,
    )
    ends = {
        "eop": eop_end,
        "space_weather": _observed_weather_end(ork._DATA_PATH),
        "leap_seconds": day_of(utc.getLastKnownLeapSecond()),
    }
    actions = {
        "eop": "Update the Orekit data and start a new session.",
        "space_weather": (
            "Drag with 'msis' or 'dtm' uses predicted solar activity after this date. "
            "Newer Orekit data may have later observed values; the observations "
            "always end before the data is published."
        ),
        "leap_seconds": (
            "Nothing to do unless a leap second has been announced since this data "
            "was published; the last leap date is not an expiration date."
        ),
    }
    missing_actions = {
        "eop": (
            "No Earth orientation data found; update the Orekit data "
            "and start a new session."
        ),
        "space_weather": (
            "No observed space-weather data found; update the Orekit data "
            "and start a new session."
        ),
        "leap_seconds": (
            "No leap-second date found; update the Orekit data and start a new session."
        ),
    }
    return {
        "source": ork._DATA_SOURCE,
        "path": ork._DATA_PATH,
        "snapshot_commit": ork._DATA_SNAPSHOT,
        "date": day,
        **{
            name: {
                "end": end,
                "past_end": day > end if end is not None else None,
                "action": (
                    missing_actions[name]
                    if end is None
                    else actions[name]
                    if day > end
                    else None
                ),
            }
            for name, end in ends.items()
        },
    }


def _update_data(path):
    import tellurion.ork as ork  # noqa: PLC0415

    dest = Path(path).expanduser() if path is not None else cache_dir() / "orekit-data"
    dest = dest.resolve()
    if ork._DATA_PATH is not None and (
        dest.is_relative_to(ork._DATA_PATH) or ork._DATA_PATH.is_relative_to(dest)
    ):
        raise OrekitDataError(
            "Cannot overwrite the Orekit data in use; choose another destination "
            "and start a new Python session."
        )
    result = download_orekit_data(dest)
    print(f"Set {ENV_VAR}={shlex.quote(str(result))} and start a new Python session.")
    return result
