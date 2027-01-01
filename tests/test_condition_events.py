"""Events from a user's own Python function."""

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell

KEY = "condition"


def high(state):
    """Above 5000 km: the same crossings as the built-in altitude event."""
    return tell.earth_fixed_to_geodetic(state)["altitude"] > 5000 * u.km


def northern(state):
    return state.position_vector[2] > 0 * u.km


def _run(conditions, time=1 * u.day, orbit="ell1", **kwargs):
    options = {"propagator": "keplerian", "output": "pvt"} | kwargs
    events = {KEY: conditions} | options.pop("more", {})
    return tell.propagate(tell.sample_orbit(orbit), time, events=events, **options)


def _seconds(a, b):
    return (a.time - b.time).to_value(u.s)


def test_matches_the_altitude_event():
    result = _run({"high": high}, more={"altitude": {"at": 5000 * u.km}})
    ours, builtin = result.events[KEY]["high"], result.events["altitude"]
    assert len(ours) == len(builtin) >= 4
    np.testing.assert_allclose(_seconds(ours, builtin), 0, atol=1e-3)
    same = {"ab": "yn", "ba": "ny"}
    assert list(ours.aux["high condition"]) == [
        same[label] for label in builtin.aux["altitude"]
    ]
    assert result.termination_reason == "completed"


def test_return_values_agree():
    result = _run(
        {
            "bool": northern,
            "numpy": lambda s: np.array(northern(s)),
            "number": lambda s: s.position_vector[2].to_value(u.m),
            "quantity": lambda s: s.position_vector[2],
            "opposite": lambda s: -s.position_vector[2],
        },
        orbit="leo2",
    )
    tables = result.events[KEY]
    assert len(tables["bool"]) > 10
    for name in ("numpy", "number", "quantity", "opposite"):
        np.testing.assert_allclose(_seconds(tables[name], tables["bool"]), 0, atol=1e-4)
    first = {name: table.aux[f"{name} condition"][0] for name, table in tables.items()}
    assert first["bool"] == first["numpy"] == first["number"] == first["quantity"]
    assert first["opposite"] == first["bool"][::-1]


def test_function_gets_a_state():
    seen = []

    def look(state):
        seen.append(state)
        return True

    result = _run({"look": look}, 10 * u.min)
    assert result.events[KEY]["look"] is None
    initial = tell.sample_orbit("ell1").pvt()
    for state in seen:
        assert isinstance(state, tell.PositionVelocityT)
        assert state.isscalar
        assert state.frame == result.states.frame
    first = min(seen, key=lambda s: abs((s.time - initial.time).to_value(u.s)))
    assert abs((first.time - initial.time).to_value(u.s)) < 1e-6
    np.testing.assert_allclose(
        first.position_vector.to_value(u.m),
        initial.position_vector.to_value(u.m),
        atol=1e-3,
    )


def test_sample_labels():
    result = _run({"north": northern}, np.arange(0, 86400, 300) * u.s, "leo2")
    z = result.states.position_vector[:, 2].to_value(u.km)
    labels = np.asarray(result.states.aux["north condition"])
    np.testing.assert_array_equal(labels == "y", z > 0)
    assert set(labels) == {"y", "n"}


@pytest.mark.parametrize("direction,label", [("up", "ny"), ("down", "yn")])
@pytest.mark.parametrize("backward", [False, True])
def test_direction_and_stop(direction, label, backward):
    span = (-1 if backward else 1) * u.day
    options = {"when": high, "direction": direction}
    recorded = _run({"high": options}, span)
    table = recorded.events[KEY]["high"]
    assert len(table) >= 2
    assert set(table.aux["high condition"]) == {label}
    assert recorded.termination_reason == "completed"

    stopped = _run({"high": options | {"stop": True}}, span)
    assert stopped.termination_reason == "condition"
    nearest = table.time[-1 if backward else 0]
    for time in (stopped.events[KEY]["high"].time[0], stopped.final_state.time):
        assert abs((time - nearest).to_value(u.s)) < 1e-3


def test_only_the_selected_direction_stops():
    conditions = {
        "never": {"when": lambda state: False, "stop": True},
        "high": {"when": high, "direction": "down", "stop": True},
    }
    result = _run(conditions)
    assert result.termination_reason == "condition"
    assert result.events[KEY]["never"] is None
    assert list(result.events[KEY]["high"].aux["high condition"]) == ["yn"]


def test_check_every():
    """A condition that is true for 20 s needs checks closer than that."""
    start = tell.sample_orbit("leo2").time

    def brief(state):
        return abs((state.time - start).to_value(u.s) - 1000) < 10

    close = {"when": brief, "check every": 0.1 * u.min}
    table = _run({"brief": close}, 1 * u.hour, "leo2").events[KEY]["brief"]
    np.testing.assert_allclose(
        (table.time - start).to_value(u.s), [990, 1010], atol=1e-3
    )
    sparse = {"when": brief, "check every": 15 * u.min}
    assert _run({"brief": sparse}, 1 * u.hour, "leo2").events[KEY]["brief"] is None


@pytest.mark.parametrize("mode", ["direct", "ephemeris", "callback"])
def test_modes_and_prepare(mode):
    times = [0.5, 1, 2, 3] * u.hour
    samples = []
    callback = (lambda state, _: samples.append(state)) if mode == "callback" else None
    result = _run(
        {"north": northern},
        times,
        "leo2",
        mode=mode,
        callback=callback,
        include_init=False,
    )
    prepared = tell.prepare(
        tell.sample_orbit("leo2"),
        3 * u.hour,
        events={KEY: {"north": northern}},
        propagator="keplerian",
        output="pvt",
    )
    a, b = result.events[KEY]["north"], prepared[KEY]["north"]
    assert len(a) == len(b) >= 3
    np.testing.assert_allclose(_seconds(a, b), 0, atol=1e-4)
    if mode != "callback":
        samples = list(result.states)
    for sample in samples:
        label = str(np.ravel(sample.aux["north condition"])[0])
        assert label == ("y" if northern(sample) else "n")


def _propagator(name):
    if name == "multibody":
        bodies = ("Sun", "Earth", "Moon")
        return {
            "propagator": "auto",
            "forceenv": tell.ForceEnvironment(point_mass_bodies=bodies),
        }
    if name == "keplerian":
        return {"propagator": name}
    return {"propagator": name, "forceenv": tell.setgravity(5, 5)}


@pytest.mark.parametrize(
    "propagator", ["keplerian", "brouwer-lyddane", "numerical", "dsst", "multibody"]
)
def test_propagators(propagator):
    result = tell.propagate(
        tell.sample_orbit("ell1").pvt(),
        12 * u.hour,
        events={KEY: {"high": high}, "altitude": {"at": 5000 * u.km}},
        output="pvt",
        **_propagator(propagator),
    )
    ours, builtin = result.events[KEY]["high"], result.events["altitude"]
    assert len(ours) == len(builtin) >= 2
    np.testing.assert_allclose(_seconds(ours, builtin), 0, atol=1e-3)


class _Counted:
    """A condition that fails the test, instead of running on, if called too often."""

    def __init__(self, function, limit=5000):
        self.function = function
        self.calls = 0
        self.limit = limit

    def __call__(self, state):
        self.calls += 1
        assert self.calls < self.limit, "the condition is called without end"
        return self.function(state)


@pytest.mark.parametrize("propagator", ["keplerian", "numerical", "dsst", "multibody"])
@pytest.mark.parametrize("span", [1, -1])
def test_always_zero_is_always_false(propagator, span):
    zero = _Counted(lambda state: 0 * u.km)
    result = tell.propagate(
        tell.sample_orbit("leo2").pvt(),
        [0, span] * u.hour,
        events={KEY: {"zero": {"when": zero, "stop": True}}},
        output="pvt",
        **_propagator(propagator),
    )
    assert result.events[KEY]["zero"] is None
    assert list(result.states.aux["zero condition"]) == ["n", "n"]
    assert result.termination_reason == "completed"


def test_equatorial_orbit_never_goes_north():
    position, velocity = [7000, 0, 0] * u.km, [0, 7.5, 0] * u.km / u.s
    orbit = tell.pvtcart((position, velocity), tell.abstime("2026-01-01"))
    z = _Counted(lambda state: state.position_vector[2])
    result = tell.propagate(
        orbit,
        [0, 3] * u.hour,
        events={KEY: {"north": z}},
        propagator="keplerian",
        output="pvt",
    )
    assert result.events[KEY]["north"] is None


@pytest.mark.parametrize("span", [1, -1])
def test_zero_for_part_of_the_run(span):
    """A value that is zero for a while, then positive, then zero again."""
    start = tell.sample_orbit("leo2").time

    def ramp(state):
        elapsed = abs((state.time - start).to_value(u.s))
        return max(0.0, 500 - abs(elapsed - 1500))

    result = _run({"ramp": _Counted(ramp)}, span * u.hour, "leo2")
    times = (result.events[KEY]["ramp"].time - start).to_value(u.s)
    np.testing.assert_allclose(np.sort(np.abs(times)), [1000, 2000], atol=1e-3)


@pytest.mark.parametrize("direction", [1, -1])
def test_zero_at_the_start_only(direction):
    """Starting just at a crossing isn't a transition, in either direction."""
    start = tell.sample_orbit("leo2").time

    def through(state):
        return direction * (state.time - start).to_value(u.s)

    result = _run({"through": _Counted(through)}, 1 * u.hour, "leo2")
    assert result.events[KEY]["through"] is None
    assert result.final_state.aux["through condition"] == (
        "y" if direction > 0 else "n"
    )


@pytest.mark.parametrize("propagator", ["keplerian", "numerical", "dsst", "multibody"])
def test_errors_reach_the_user(propagator):
    def broken(state):
        raise KeyError("my mistake")

    with pytest.raises(KeyError, match="my mistake"):
        tell.propagate(
            tell.sample_orbit("ell1").pvt(),
            1 * u.hour,
            events={KEY: {"broken": broken}},
            **_propagator(propagator),
        )


@pytest.mark.parametrize(
    "value", [None, "yes", [True, False], [1, 2] * u.km, 1j, object()]
)
def test_invalid_return_values(value):
    with pytest.raises(TypeError, match="'odd' must return True or False"):
        _run({"odd": lambda state: value}, 1 * u.hour)


def test_nan_is_an_error():
    with pytest.raises(ValueError, match="'odd' returned NaN"):
        _run({"odd": lambda state: np.nan * u.km}, 1 * u.hour)


@pytest.mark.parametrize(
    "value",
    [
        True,
        northern,
        {1: northern},
        {"": northern},
        {"x": None},
        {"x": {}},
        {"x": {"when": 3}},
        {"x": {"when": northern, "every": 1 * u.s}},
        {"x": {"when": northern, "direction": "north"}},
        {"x": {"when": northern, "stop": 1}},
        {"x": {"when": northern, "check every": 60}},
        {"x": {"when": northern, "check every": 1 * u.km}},
        {"x": {"when": northern, "check every": 0 * u.s}},
        {"x": {"when": northern, "check every": [1, 2] * u.s}},
    ],
)
def test_invalid_options(value):
    with pytest.raises(ValueError, match=KEY):
        _run(value, 1 * u.min)


def test_off_and_table_output():
    for off in (None, False):
        assert KEY not in _run(off, 1 * u.min).events
    assert _run({}, 1 * u.min).events[KEY] == {}
    table = _run({"north": northern}, 3 * u.hour, "leo2", output="et").events[KEY]
    assert set(table["north"]["north condition"]) == {"ny", "yn"}
