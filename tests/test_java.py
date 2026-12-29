"""Which Java Tellurion starts for Orekit."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import jdk4py
import jpype

from tellurion.ork import _use_bundled_java_if_none

# A computer with no Java installed, as JPype sees it: none unless
# JAVA_HOME names one
NO_SYSTEM_JAVA = """
import os
import jpype

_find = jpype.getDefaultJVMPath


def no_system_java():
    if "JAVA_HOME" not in os.environ:
        raise jpype.JVMNotFoundException("no Java", "test", "")
    return _find()


jpype.getDefaultJVMPath = no_system_java
"""


def _without_system_java(monkeypatch):
    namespace = {}
    exec(NO_SYSTEM_JAVA, namespace)  # noqa: S102
    # Set first, so that the change is undone after the test
    monkeypatch.setenv("JAVA_HOME", "unset")
    monkeypatch.delenv("JAVA_HOME")
    monkeypatch.setattr(jpype, "getDefaultJVMPath", namespace["no_system_java"])


def test_a_found_java_is_used(monkeypatch):
    # Installed or named by JAVA_HOME: JPype's own choice stands
    monkeypatch.setenv("JAVA_HOME", "/their/java")
    monkeypatch.setattr(jpype, "getDefaultJVMPath", lambda: "/their/java/libjvm.so")
    # With no JVM options: it may be a Java too old to accept them
    assert _use_bundled_java_if_none() is None
    assert os.environ["JAVA_HOME"] == "/their/java"


def test_without_java_the_bundled_one(monkeypatch):
    _without_system_java(monkeypatch)
    vmargs = _use_bundled_java_if_none()
    assert os.environ["JAVA_HOME"] == str(jdk4py.JAVA_HOME)
    assert vmargs == "--enable-native-access=ALL-UNNAMED"
    path = Path(jpype.getDefaultJVMPath())
    assert path.is_file()
    assert Path(jdk4py.JAVA_HOME).resolve() in path.resolve().parents


def test_without_java_the_bundled_one_runs_orekit(tmp_path):
    # A fresh process on a computer with no Java installed still propagates,
    # on the bundled Java
    script = NO_SYSTEM_JAVA + textwrap.dedent(
        """
        os.environ.pop("JAVA_HOME", None)
        import astropy.units as u
        import tellurion as tell

        tell.propagate(tell.pvt(tell.sample_orbit("leo2")), 1 * u.min)
        print(jpype.java.lang.System.getProperty("java.home"))
        """
    )
    run = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=tmp_path,
        check=False,
    )
    assert run.returncode == 0, run.stderr[-2000:]
    home = run.stdout.strip().splitlines()[-1]
    assert Path(home).resolve() == Path(jdk4py.JAVA_HOME).resolve()
    # Without Java 24's warning that native access will be blocked (#146)
    assert "restricted method" not in run.stderr
    assert "enable-native-access" not in run.stderr
