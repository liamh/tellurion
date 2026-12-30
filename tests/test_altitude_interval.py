"""The altitude limit's check interval adapts to the perigee (#119).

Checking every 60 s made up 90 to 95% of a 30-day DSST run, which computes
its short-period terms at each check. Far from the limit it is checked about
once an orbit; near it, every 60 s as before.
"""

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell


def _interval(sma_km, ecc, limit_km=125.0):
    from org.orekit.frames import FramesFactory
    from org.orekit.orbits import KeplerianOrbit, PositionAngleType
    from org.orekit.propagation import SpacecraftState
    from org.orekit.time import AbsoluteDate

    from tellurion.ork.event.prop import _AltitudeInterval

    orbit = KeplerianOrbit(
        sma_km * 1e3,
        ecc,
        0.5,
        0.0,
        0.0,
        0.0,
        PositionAngleType.TRUE,
        FramesFactory.getEME2000(),
        AbsoluteDate.J2000_EPOCH,
        3.986004415e14,
    )
    interval = _AltitudeInterval(limit_km * 1e3, 6378137.0)
    return interval.currentInterval(SpacecraftState(orbit), True), orbit


def test_far_from_the_limit_checks_once_an_orbit():
    from tellurion.ork import ensure_orekit_initialized

    ensure_orekit_initialized()
    seconds, orbit = _interval(6918.0, 0.002)
    assert seconds == pytest.approx(orbit.getKeplerianPeriod())


@pytest.mark.parametrize(
    ("sma_km", "ecc"),
    [
        (6378.137 + 200, 0.0),  # perigee 75 km above the limit
        (16000.0, 0.59),  # high apogee, perigee 182 km: 57 km above it
        (-20000.0, 1.5),  # open orbit
    ],
)
def test_near_the_limit_checks_every_minute(sma_km, ecc):
    from tellurion.ork import ensure_orekit_initialized

    ensure_orekit_initialized()
    seconds, _ = _interval(sma_km, ecc)
    assert seconds == 60.0


@pytest.mark.slow
def test_decay_stops_when_it_did_with_a_fixed_interval(monkeypatch):
    """leo3, about 220 km, decays below 125 km within days. The interval does
    not depend on the propagator; numerical propagation keeps this quick.
    """
    from tellurion.ork.event import util

    def stop_time():
        result = tell.propagate(
            tell.sample_orbit("leo3"),
            np.linspace(0, 10, 41) * u.day,
            propagator="numerical",
            forceenv=tell.dragforce(tell.setgravity(8, 0), "hp"),
            output="pvt",
        )
        assert result.termination_reason == "altitude"
        return result.final_state.time

    adaptive = stop_time()
    monkeypatch.setattr(util, "_ALTITUDE_NEAR_MARGIN", np.inf)
    fixed = stop_time()
    assert abs((adaptive - fixed).to_value(u.s)) < 1.0
