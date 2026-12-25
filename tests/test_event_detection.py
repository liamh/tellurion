"""Regression tests for event detection in Earth propagation (issue #57)."""

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell
from tellurion.ork import force

T0 = tell.abstime("2025-01-01T00:00:00")
LEO = tell.kepler(
    {
        "altper": 350 * u.km,
        "altapo": 352 * u.km,
        "inc": 51.6 * u.deg,
        "raan": 0 * u.deg,
        "argper": 0 * u.deg,
        "ma": 0 * u.deg,
    },
    T0,
)
# Perigee at 100 km, below the default 125 km limit; perigee is about 6 min
# before T0 and about 97 min after it.
ECCENTRIC = tell.kepler(
    {
        "altper": 100 * u.km,
        "altapo": 2000 * u.km,
        "inc": 51.6 * u.deg,
        "raan": 0 * u.deg,
        "argper": 0 * u.deg,
        "ma": 20 * u.deg,
    },
    T0,
)
NO_EVENTS = {"altitude": 125 * u.km, "eclipse": [], "visibility": []}


def _station(minimum_elevation):
    return tell.Station(
        tell.lla(33.55 * u.deg, -98.76 * u.deg, 0 * u.m),
        f"K{minimum_elevation}",
        minimum_elevation * u.deg,
    )


def _altitude(state):
    earth = force._resolve_environment(force.deffe).earth
    point = earth.transform(
        state.getPVCoordinates().getPosition(), state.getFrame(), state.getDate()
    )
    return point.getAltitude() * u.m


@pytest.mark.parametrize("minimum_elevation, expected", [(10, 20), (60, 2)])
def test_visibility_finds_short_passes(minimum_elevation, expected):
    """Counts from a brute-force elevation scan at 2 s steps over the 3 days.

    With Orekit's default 600 s check interval, 10 and 0 transitions were found.
    """
    generator = tell.prepare(
        LEO,
        3 * u.day,
        NO_EVENTS | {"visibility": [_station(minimum_elevation)]},
        propagator="keplerian",
    )
    table = generator["visibility"][f"K{minimum_elevation}"]
    assert table is not None and len(table) == expected


def test_penumbra_only_eclipse_is_logged():
    both = tell.prepare(
        LEO, 1 * u.day, NO_EVENTS | {"eclipse": [True, True]}, propagator="keplerian"
    )["sun transition"]
    penumbra = tell.prepare(
        LEO, 1 * u.day, NO_EVENTS | {"eclipse": [False, True]}, propagator="keplerian"
    )["sun transition"]
    assert penumbra is not None
    labels = list(penumbra["eclipse"])
    assert set(labels) == {"ps", "sp"}
    assert len(labels) == sum(label in ("ps", "sp") for label in both["eclipse"])


def test_backward_prepared_run_stops_at_the_altitude_limit():
    generator = tell.prepare(ECCENTRIC, -10 * u.min, propagator="keplerian")
    final = generator["final"]["state"]
    elapsed = final.getDate().durationFrom(generator["epoch"]) * u.s
    assert -10 * u.min < elapsed < 0 * u.s
    assert _altitude(final).to_value(u.km) == pytest.approx(125.0, abs=1e-3)


@pytest.mark.parametrize("propagator", ["keplerian", "brouwer-lyddane"])
def test_prepared_queries_respect_the_altitude_stop(propagator):
    forceenv = (
        tell.ForceEnvironment(gravity_degree=5, gravity_order=0)
        if propagator == "brouwer-lyddane"
        else force.deffe
    )
    generator = tell.prepare(
        ECCENTRIC, 3 * u.hour, propagator=propagator, forceenv=forceenv
    )
    stop = generator["final"]["state"].getDate().durationFrom(generator["epoch"]) * u.s
    assert 90 * u.min < stop < 100 * u.min
    states = tell.propagate(
        generator, [10, 60] * u.min, include_init=False, output="pvt"
    )
    assert np.allclose((states.time - T0).to_value(u.min), [10, 60])
    with pytest.raises(ValueError, match="altitude limit"):
        tell.propagate(generator, 150 * u.min, include_init=False, output="pvt")


def test_prepared_queries_beyond_proptime_without_a_stop_still_work():
    generator = tell.prepare(LEO, 10 * u.min, propagator="keplerian")
    state = tell.propagate(generator, 30 * u.min, include_init=False, output="pvt")
    assert (state.time - T0).to_value(u.min) == pytest.approx(30)


@pytest.mark.parametrize(
    "events",
    [
        {"stm": True},
        {"altitude": 125 * u.km},
        {"altitude": None, "eclipse": [], "visibility": []},
        {"altitude": False},
        {"eclipse": [True, True]},
        {},
    ],
)
def test_partial_events_dicts(events):
    generator = tell.prepare(LEO, 10 * u.min, events, propagator="keplerian")
    assert "final" in generator
    result = tell.propagate(LEO, [5, 10] * u.min, propagator="keplerian", events=events)
    assert result.termination_reason == "completed"


def test_missing_altitude_uses_the_default_limit():
    generator = tell.prepare(
        ECCENTRIC, 3 * u.hour, {"eclipse": []}, propagator="keplerian"
    )
    stop = generator["final"]["state"].getDate().durationFrom(generator["epoch"]) * u.s
    assert stop < 100 * u.min


def test_altitude_none_turns_the_limit_off():
    for events in ({"altitude": None}, {"altitude": False}):
        generator = tell.prepare(ECCENTRIC, 3 * u.hour, events, propagator="keplerian")
        end = generator["final"]["state"].getDate().durationFrom(generator["epoch"])
        assert end == pytest.approx(3 * 3600.0)
        result = tell.propagate(
            ECCENTRIC, [1, 3] * u.hour, propagator="keplerian", events=events
        )
        assert result.termination_reason == "completed"


@pytest.mark.parametrize(
    "events, error",
    [
        ({"eclipses": [True, True]}, "unsupported event option"),
        ({"altitude": 125}, "altitude"),
        ({"eclipse": [True]}, "eclipse"),
        ({"visibility": ["Kickapoo"]}, "visibility"),
        ([], "dictionary"),
    ],
)
def test_invalid_events_are_rejected(events, error):
    exception = TypeError if error == "dictionary" else ValueError
    with pytest.raises(exception, match=error):
        tell.prepare(LEO, 10 * u.min, events, propagator="keplerian")
    with pytest.raises(exception, match=error):
        tell.propagate(LEO, [5, 10] * u.min, propagator="keplerian", events=events)


BELOW_LIMIT = tell.kepler(
    {
        "altper": 100 * u.km,
        "altapo": 2000 * u.km,
        "inc": 51.6 * u.deg,
        "raan": 0 * u.deg,
        "argper": 0 * u.deg,
        "ma": 0 * u.deg,
    },
    T0,
)  # at perigee, 100 km


@pytest.mark.parametrize(
    "propagator, forceenv",
    [
        ("keplerian", None),
        ("brouwer-lyddane", tell.ForceEnvironment(gravity_degree=5, gravity_order=0)),
        ("numerical", tell.setgravity(4, 4)),
        ("dsst", tell.setgravity(4, 4)),
    ],
)
def test_initial_state_below_the_altitude_limit_is_rejected(propagator, forceenv):
    """As for multibody runs: a run starting below the limit would never stop."""
    options = {} if forceenv is None else {"forceenv": forceenv}
    with pytest.raises(ValueError, match="below the altitude threshold"):
        tell.prepare(BELOW_LIMIT, 10 * u.min, propagator=propagator, **options)
    with pytest.raises(ValueError, match="below the altitude threshold"):
        tell.propagate(BELOW_LIMIT, [5, 10] * u.min, propagator=propagator, **options)
    tell.prepare(
        BELOW_LIMIT, 10 * u.min, {"altitude": None}, propagator=propagator, **options
    )
    result = tell.propagate(
        BELOW_LIMIT,
        [5, 10] * u.min,
        propagator=propagator,
        events={"altitude": None},
        **options,
    )
    assert result.termination_reason == "completed"
