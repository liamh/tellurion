"""DSST direct and callback modes sample one run, not one run per time.

Restarted at each requested time, the osculating DSST propagator converted
its state to mean elements again each time, which was slow and, with
one-day steps and the 1 µm tolerance, failed to converge (#119).
"""

import subprocess
import sys

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell


def _zonal():
    return tell.setgravity(5, 0)


def _positions(result):
    return result.pvt().position_vector.to_value(u.m)


def _run(times, **kwargs):
    kwargs.setdefault("forceenv", _zonal())
    return tell.propagate(
        tell.sample_orbit("leo2"), times, propagator="dsst", output="pvt", **kwargs
    )


@pytest.mark.parametrize("sign", [1, -1])
def test_direct_matches_ephemeris(sign):
    times = sign * np.linspace(0, 2, 25) * u.day
    direct = _run(times, state_type="osculating")
    ephemeris = _run(times, state_type="osculating", mode="ephemeris")
    assert direct.termination_reason == "completed"
    assert len(direct.pvt()) == 25
    assert np.max(np.abs(_positions(direct) - _positions(ephemeris))) < 0.1


_AFTER_EARTH_FIXED_TRANSFORM = """
import astropy.units as u
import numpy as np

import tellurion as tell
from tellurion.ork import ensure_orekit_initialized

ensure_orekit_initialized()
from org.orekit.frames import FramesFactory
from org.orekit.time import AbsoluteDate, TimeScalesFactory
from org.orekit.utils import IERSConventions

date = AbsoluteDate(2026, 1, 1, 5, 55, 0.0, TimeScalesFactory.getUTC())
itrf = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
itrf.getTransformTo(FramesFactory.getEME2000(), date)

result = tell.propagate(
    tell.sample_orbit("leo2"),
    np.linspace(0, 60, 241) * u.day,
    propagator="dsst",
    forceenv=tell.setgravity(5, 0),
    state_type="mean",
    output="pvt",
)
assert len(result.pvt()) == 241
"""


def test_propagates_after_an_earth_fixed_transform():
    """An Earth-fixed transform at leo1's epoch, made first, left Orekit's
    Earth orientation cache in a state where this propagation failed to
    convert to mean elements (#169). The cache depends on everything the
    process did before, so this runs in a fresh one."""
    subprocess.run([sys.executable, "-c", _AFTER_EARTH_FIXED_TRANSFORM], check=True)


def test_callback_receives_every_sample():
    times = np.linspace(0, 1, 13) * u.day
    received = []
    _run(times, mode="callback", callback=lambda sample, _: received.append(sample))
    direct = _run(times)
    assert len(received) == 13
    together = np.vstack([s.position_vector.to_value(u.m) for s in received])
    assert np.max(np.abs(together - _positions(direct))) < 0.1


def test_callback_error_is_raised():
    def fail(sample, derivatives):
        raise KeyError("from the callback")

    with pytest.raises(KeyError, match="from the callback"):
        _run(np.linspace(0, 1, 5) * u.day, mode="callback", callback=fail)


def test_times_at_the_start():
    alone = _run(0 * u.s)
    assert alone.final_state.time == alone.initial_state.time
    repeated = _run([0, 0, 600] * u.s, state_type="osculating")
    assert len(repeated.pvt()) == 3
    assert repeated.pvt().time[0] == repeated.pvt().time[1]


def test_stops_at_altitude_between_samples():
    initial = tell.kepler(
        {
            "altper": 160 * u.km,
            "altapo": 20250 * u.km,
            "inc": 28.5 * u.deg,
            "argper": 0 * u.deg,
            "raan": 0 * u.deg,
            "ma": 180 * u.deg,
        },
        tell.abstime("2026-01-01 08:05:00"),
    ).pvt()
    result = tell.propagate(
        initial,
        [1, 4, 5] * u.hour,
        include_init=False,
        events={"altitude": 5000 * u.km, "eclipse": [], "visibility": []},
        forceenv=_zonal(),
        propagator="dsst",
        state_type="osculating",
        output="pvt",
    )
    assert result.termination_reason == "altitude"
    assert result.states.time.size == 1
    assert result.unreached_times.size == 2
    assert result.states.time < result.final_state.time < result.unreached_times[0]


@pytest.mark.slow
def test_month_with_drag_in_direct_mode():
    """The case that failed with one-day steps and the 1 µm tolerance."""
    result = _run(
        np.linspace(0, 30, 121) * u.day,
        forceenv=tell.dragforce(tell.setgravity(8, 0), "hp"),
    )
    assert result.termination_reason == "completed"
    assert len(result.pvt()) == 121
