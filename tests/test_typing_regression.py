"""Static typing regressions for the documented public API."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

import tellurion

ROOT = Path(__file__).resolve().parents[1]


def test_state_protocol_is_unchanged_at_runtime():
    assert "__iter__" not in vars(tellurion.PositionBase)
    assert "velocity_vector" not in vars(tellurion.PositionVelocityT)


@pytest.mark.skipif(
    importlib.util.find_spec("mypy") is None, reason="mypy is not installed"
)
@pytest.mark.slow
def test_public_types_accept_documented_calls(tmp_path):
    astropy = tmp_path / "astropy"
    astropy.mkdir()
    (astropy / "__init__.pyi").write_text("")
    (astropy / "time.pyi").write_text("class Time: ...\n")
    (astropy / "units.pyi").write_text("class Quantity: ...\n")
    (astropy / "timeseries.pyi").write_text("class TimeSeries: ...\n")
    script = tmp_path / "calls.py"
    script.write_text(
        """\
from typing import Any, assert_type
from astropy.time import Time
from astropy.timeseries import TimeSeries
from astropy.units import Quantity
import tellurion as tell

epoch: Time
orbit = tell.sample_orbit("leo1")
state = orbit.pvt()
assert_type(tell.propagate(orbit, [0, 60]), tell.PropagationResult)
assert_type(tell.propagate(generator=state, times=[0, 60]), tell.PropagationResult)
assert_type(tell.propagate(initial=orbit, times=[0, 60]), tell.PropagationResult)
generator = tell.prepare(orbit, 60)
assert_type(tell.propagate(generator, [0, 60]), tell.PositionVelocityT | TimeSeries)
assert_type(
    tell.propagate(initial=generator, times=[0, 60]),
    tell.PositionVelocityT | TimeSeries,
)
assert_type(tell.kepler({}, epoch), tell.ElementSetT)
assert_type(tell.equinoctial({}, epoch), tell.ElementSetT)
assert_type(tell.circular({}, epoch), tell.ElementSetT)
assert_type(tell.kepler({}), Quantity)
assert_type(tell.equinoctial({}, None), Quantity)
assert_type(tell.circular({}, time=None), Quantity)
assert_type(tell.pvtcart([1, 2, 3], epoch), tell.PositionVelocityT | Any)
assert_type(state.velocity_vector, Quantity)
leave, arrive = state
assert_type(leave, tell.PositionVelocityT)
assert_type(state[0], tell.PositionVelocityT)
"""
    )
    env = os.environ.copy()
    env["MYPYPATH"] = os.pathsep.join((str(tmp_path), str(ROOT)))
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy",
            "--ignore-missing-imports",
            "--follow-imports=silent",
            "--cache-dir",
            str(tmp_path / "cache"),
            str(script),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    with script.open("a") as out:
        out.write(
            "\ntell.propagate(orbit, [0, 60], output=5)\n"
            "tell.propagate(orbit, [0, 60]).derivatives.stm\n"
        )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy",
            "--ignore-missing-imports",
            "--follow-imports=silent",
            "--cache-dir",
            str(tmp_path / "cache"),
            str(script),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert 'No overload variant of "propagate" matches' in result.stdout
    assert 'Item "None"' in result.stdout
