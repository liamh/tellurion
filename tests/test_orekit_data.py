"""Tests for Orekit data location helper."""

import os
import subprocess
import sys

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
