"""Tests for Orekit data location helper."""

import json
import os
import shutil
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta

import pytest

import tellurion as tell
from tellurion.ork import orekit_data as od


def _make_data(path):
    path.mkdir(parents=True)
    (path / "tai-utc.dat").write_text("x")
    return path


def test_env_override(monkeypatch, tmp_path):
    data = _make_data(tmp_path / "d")
    monkeypatch.setenv(od.ENV_VAR, str(data))
    assert od.orekit_data_path() == data


def test_bundled_preferred(monkeypatch, tmp_path):
    monkeypatch.delenv(od.ENV_VAR, raising=False)
    bundled = _make_data(tmp_path / "b")
    monkeypatch.setattr(od, "bundled_data_path", lambda: bundled)
    assert od.orekit_data_path() == bundled


def test_cache_fallback(monkeypatch, tmp_path):
    monkeypatch.delenv(od.ENV_VAR, raising=False)
    monkeypatch.setenv("TELLURION_CACHE", str(tmp_path))
    monkeypatch.setattr(od, "bundled_data_path", lambda: None)
    cached = _make_data(tmp_path / "orekit-data")
    assert od.orekit_data_path() == cached


def test_download_fallback(monkeypatch, tmp_path):
    monkeypatch.delenv(od.ENV_VAR, raising=False)
    monkeypatch.setenv("TELLURION_CACHE", str(tmp_path))
    monkeypatch.setattr(od, "bundled_data_path", lambda: None)
    called = []
    monkeypatch.setattr(od, "download_orekit_data", lambda d: called.append(d) or d)
    assert od.orekit_data_path() == tmp_path / "orekit-data"
    assert called


def test_invalid_env_raises_orekit_data_error(monkeypatch, tmp_path):
    monkeypatch.setenv(od.ENV_VAR, str(tmp_path))
    with pytest.raises(od.OrekitDataError, match="is not an Orekit data directory"):
        od.orekit_data_path()
    # Still a RuntimeError, as before OrekitDataError existed
    assert issubclass(od.OrekitDataError, RuntimeError)


def test_other_orekit_errors_keep_java_advice():
    """A failure not caused by the data still suggests Java, with its reason."""
    with pytest.raises(RuntimeError, match="no JVM here") as info:
        tell._raise_orekit_runtime_error(RuntimeError("no JVM here"))
    assert "Java" in str(info.value)


_INVALID_DATA_SCRIPT = """
import astropy.units as u
import tellurion as tell

for attempt in range(2):
    try:
        tell.propagate(tell.sample_orbit("leo1"), [1] * u.min,
                       propagator="keplerian", output="pvt")
    except RuntimeError as error:
        print(error)
"""


def test_invalid_data_directory_message(tmp_path):
    """The error names the data problem, not Java, on first and later use (#48).

    Orekit starts once per process, so this runs in a fresh interpreter.
    """
    env = {**os.environ, od.ENV_VAR: str(tmp_path)}
    result = subprocess.run(
        [sys.executable, "-c", _INVALID_DATA_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    messages = [line for line in result.stdout.splitlines() if line.strip()]
    assert len(messages) == 2, result.stdout + result.stderr
    for message in messages:
        assert "is not an Orekit data directory" in message
        assert str(tmp_path) in message
        assert "Java" not in message


_INFO_SCRIPT = """
import json
import os
import sys
import tellurion as tell

dates = json.loads(sys.argv[1])
first = tell.orekit_data_info(dates[0])
os.environ["TELLURION_OREKIT_DATA"] = "/not/the/loaded/data"
reports = [first] + [tell.orekit_data_info(day) for day in dates[1:]]
print(json.dumps(reports, default=str))
"""


def _snapshot_ends(bundled):
    eop = bundled / "Earth-Orientation-Parameters/IAU-2000/finals2000A.all"
    last_row = next(
        line for line in reversed(eop.read_text().splitlines()) if line[58:68].strip()
    )
    last_mjd = int(float(last_row[7:15]))
    weather = bundled / "CSSI-Space-Weather-Data/SpaceWeather-All-v1.2.txt"
    observed = (
        weather.read_text()
        .split("BEGIN OBSERVED\n", 1)[1]
        .split("\nEND OBSERVED", 1)[0]
    )
    weather_end = date(*map(int, observed.splitlines()[-1].split()[:3]))
    leap = (bundled / "tai-utc.dat").read_text().splitlines()[-1]
    leap_effective = (
        datetime.strptime(" ".join(leap.split()[:3]), "%Y %b %d")
        .replace(tzinfo=UTC)
        .date()
    )
    return {
        "eop": date(1858, 11, 17) + timedelta(days=last_mjd),
        "space_weather": weather_end,
        "leap_seconds": leap_effective - timedelta(days=1),
    }


@pytest.mark.parametrize("override", [False, True])
def test_data_info_snapshot_and_loaded_path(override, tmp_path):
    bundled = od.bundled_data_path()
    assert bundled is not None
    ends = _snapshot_ends(bundled)
    dates = [
        day.isoformat()
        for end in ends.values()
        for day in (end, end + timedelta(days=1))
    ]
    env = os.environ.copy()
    env.pop(od.ENV_VAR, None)
    if override:
        selected = tmp_path / "custom data"
        selected.mkdir()
        shutil.copy(bundled / "tai-utc.dat", selected)
        for directory in ("Earth-Orientation-Parameters", "CSSI-Space-Weather-Data"):
            shutil.copytree(bundled / directory, selected / directory)
        env[od.ENV_VAR] = str(selected)
    else:
        selected = bundled
    result = subprocess.run(
        [sys.executable, "-c", _INFO_SCRIPT, json.dumps(dates)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    reports = json.loads(result.stdout)
    first = reports[0]
    assert first["source"] == (od.ENV_VAR if override else "installed snapshot")
    assert all(report["path"] == str(selected.resolve()) for report in reports)
    assert all(report["source"] == first["source"] for report in reports)
    expected_commit = (
        None if override else (bundled / "SNAPSHOT_COMMIT").read_text().strip()
    )
    assert first["snapshot_commit"] == expected_commit
    for index, (name, end) in enumerate(ends.items()):
        on_end = reports[2 * index][name]
        after = reports[2 * index + 1][name]
        assert on_end["end"] == after["end"] == end.isoformat()
        assert on_end["past_end"] is False
        assert on_end["action"] is None
        assert after["past_end"] is True
        assert after["action"]
    assert reports[3]["space_weather"]["action"] == (
        "Drag with 'msis' or 'dtm' uses predicted solar activity after this date. "
        "Newer Orekit data may have later observed values; the observations "
        "always end before the data is published."
    )
    assert reports[-1]["leap_seconds"]["action"] == (
        "Nothing to do unless a leap second has been announced since this data "
        "was published; the last leap date is not an expiration date."
    )


def test_missing_data_keeps_advice(tmp_path):
    bundled = od.bundled_data_path()
    assert bundled is not None
    shutil.copy(bundled / "tai-utc.dat", tmp_path)
    env = {**os.environ, od.ENV_VAR: str(tmp_path)}
    result = subprocess.run(
        [sys.executable, "-c", _INFO_SCRIPT, json.dumps(["2020-01-01"])],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    report = json.loads(result.stdout)[0]
    for name in ("eop", "space_weather"):
        assert report[name]["end"] is None
        assert report[name]["past_end"] is None
        assert "update" in report[name]["action"].lower()
    assert "Earth orientation data" in report["eop"]["action"]
    assert "observed space-weather data" in report["space_weather"]["action"]


def test_missing_leap_second_date_keeps_advice(monkeypatch):
    import tellurion.ork as ork

    ork.ensure_orekit_initialized()
    import org.orekit.frames as frames
    import org.orekit.time as time

    class EmptyHistory:
        def getEntries(self):
            return []

    class Frames:
        @staticmethod
        def getEOPHistory(*_args):
            return EmptyHistory()

    class UTC:
        def getLastKnownLeapSecond(self):
            return time.AbsoluteDate.PAST_INFINITY

    class TimeScales:
        @staticmethod
        def getUTC():
            return UTC()

    monkeypatch.setattr(frames, "FramesFactory", Frames)
    monkeypatch.setattr(time, "TimeScalesFactory", TimeScales)
    entry = tell.orekit_data_info("2020-01-01")["leap_seconds"]
    assert entry["end"] is None
    assert entry["past_end"] is None
    assert "update" in entry["action"].lower()
    assert "leap-second date" in entry["action"]


def test_blank_eop_rows_are_not_coverage(tmp_path):
    bundled = od.bundled_data_path()
    assert bundled is not None
    shutil.copy(bundled / "tai-utc.dat", tmp_path)
    eop = bundled / "Earth-Orientation-Parameters/IAU-2000/finals2000A.all"
    row = eop.read_text().splitlines()[0]
    blank = row[:15].ljust(len(row))
    (tmp_path / eop.name).write_text(blank + "\n")
    env = {**os.environ, od.ENV_VAR: str(tmp_path)}
    result = subprocess.run(
        [sys.executable, "-c", _INFO_SCRIPT, json.dumps(["2020-01-01"])],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    report = json.loads(result.stdout)[0]["eop"]
    assert report["end"] is None
    assert report["past_end"] is None
    assert report["action"]


def test_weather_missing_or_incomplete(tmp_path):
    assert od._observed_weather_end(tmp_path) is None
    weather = tmp_path / "SpaceWeather-All-v1.2.txt"
    weather.write_text("BEGIN OBSERVED\n2026 12 01 1\n")
    assert od._observed_weather_end(tmp_path) is None
    weather.write_text("BEGIN OBSERVED\n2026 12 01 1\nEND OBSERVED\n")
    assert od._observed_weather_end(tmp_path) == date(2026, 12, 1)


@pytest.mark.parametrize("custom", [False, True])
def test_update_downloads_without_network(monkeypatch, tmp_path, capsys, custom):
    monkeypatch.setenv("TELLURION_CACHE", str(tmp_path / "cache"))
    calls = []
    monkeypatch.setattr(
        od, "download_orekit_data", lambda dest: calls.append(dest) or dest
    )
    dest = tmp_path / "new data" if custom else tmp_path / "cache" / "orekit-data"
    result = tell.update_orekit_data(dest if custom else None)
    assert result == dest
    assert calls == [dest]
    output = capsys.readouterr().out
    assert od.ENV_VAR in output
    assert str(dest) in output
    assert "new Python session" in output


def test_update_refuses_to_replace_active_data(monkeypatch, tmp_path):
    import tellurion.ork as ork

    active = tmp_path / "active"
    monkeypatch.setattr(ork, "_DATA_PATH", active)
    for dest in (active, tmp_path, active / "nested"):
        with pytest.raises(od.OrekitDataError, match="data in use"):
            tell.update_orekit_data(dest)


def test_update_does_not_start_java(tmp_path):
    script = f"""
import jpype
import tellurion as tell
from pathlib import Path
from tellurion.ork import orekit_data as od
od.download_orekit_data = lambda dest: dest
tell.update_orekit_data(Path({str(tmp_path)!r}))
assert not jpype.isJVMStarted()
"""
    subprocess.run(
        [sys.executable, "-c", script], cwd=tmp_path, check=True, timeout=300
    )
