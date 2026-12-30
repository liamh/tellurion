"""Tests for Orekit data location helper."""

import json
import os
import shutil
import subprocess
import sys
from datetime import date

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
import tellurion as tell

first = tell.orekit_data_info("2026-12-01")
os.environ["TELLURION_OREKIT_DATA"] = "/not/the/loaded/data"
later = tell.orekit_data_info("2028-01-23")
print(json.dumps([first, later], default=str))
"""


@pytest.mark.parametrize("override", [False, True])
def test_data_info_snapshot_and_loaded_path(override, tmp_path):
    bundled = od.bundled_data_path()
    assert bundled is not None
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
        [sys.executable, "-c", _INFO_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    first, later = json.loads(result.stdout)
    assert first["source"] == (od.ENV_VAR if override else "installed snapshot")
    assert first["path"] == str(selected.resolve()) == later["path"]
    assert first["source"] == later["source"]
    expected_commit = (
        None if override else (bundled / "SNAPSHOT_COMMIT").read_text().strip()
    )
    assert first["snapshot_commit"] == expected_commit
    assert first["eop"]["end"] == "2028-01-22"
    assert first["space_weather"]["end"] == "2026-12-01"
    assert first["leap_seconds"]["end"] == "2016-12-31"
    assert first["space_weather"]["past_end"] is False
    assert first["eop"]["past_end"] is False
    assert first["leap_seconds"]["past_end"] is True
    assert later["eop"]["past_end"] is True
    assert later["space_weather"]["past_end"] is True
    assert "not an expiration" in later["leap_seconds"]["action"]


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
    subprocess.run([sys.executable, "-c", script], check=True, timeout=300)
