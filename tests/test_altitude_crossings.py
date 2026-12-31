"""Altitude crossings and the independent reentry stop (#305)."""

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell


@pytest.fixture(scope="module", params=[24, -24])
def roots(request):
    initial = tell.sample_orbit("ell1")
    generator = tell.prepare(
        initial,
        request.param * u.hour,
        events={"reentry": None},
        propagator="keplerian",
    )
    earth_fixed = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)

    def altitude(seconds):
        state = tell.propagate(
            generator, seconds * u.s, include_init=False, output="pvt"
        )
        return (
            tell.earth_fixed_to_geodetic(state.transform_to(earth_fixed))[
                "altitude"
            ].to_value(u.km)
            - 5000
        )

    times = np.arange(
        min(0, request.param) * 3600, max(0, request.param) * 3600 + 1, 600
    )
    values = [altitude(t) for t in times]

    def root(a, b, x):
        while b - a > 0.001:
            middle = (a + b) / 2
            if altitude(middle) * x > 0:
                a = middle
            else:
                b = middle
        return (a + b) / 2

    return request.param, [
        (root(a, b, x), "ba" if y > x else "ab")
        for a, b, x, y in zip(
            times[:-1], times[1:], values[:-1], values[1:], strict=True
        )
        if x * y < 0
    ]


def test_crossing_times_match_independent_geodetic_roots(roots):
    span, roots = roots
    initial = tell.sample_orbit("ell1")
    result = tell.propagate(
        initial,
        [0, span] * u.hour,
        propagator="keplerian",
        events={"altitude": {"at": 5000 * u.km}},
        output="pvt",
    )
    transitions = result.events["altitude"]
    assert len(roots) >= 2
    np.testing.assert_allclose(
        (transitions.time - initial.time).to_value(u.s),
        [root[0] for root in roots],
        atol=0.01,
        rtol=0,
    )
    assert list(transitions.aux["altitude"]) == [root[1] for root in roots]
    assert set(result.states.aux["altitude"]) <= {"a", "b"}


@pytest.mark.parametrize("span", [24, -24])
@pytest.mark.parametrize("direction", ["up", "down", "both"])
@pytest.mark.parametrize("stop", [False, True])
def test_direction_and_stop_forward_and_backward(span, direction, stop):
    initial = tell.sample_orbit("ell1")
    result = tell.propagate(
        initial,
        [0, span] * u.hour,
        propagator="keplerian",
        events={"altitude": {"at": 5000 * u.km, "direction": direction, "stop": stop}},
        output="pvt",
    )
    transitions = result.events["altitude"]
    assert transitions is not None
    labels = list(transitions.aux["altitude"])
    assert set(labels) <= (
        {"ba"} if direction == "up" else {"ab"} if direction == "down" else {"ab", "ba"}
    )
    assert result.termination_reason == ("altitude" if stop else "completed")
    if stop:
        assert len(labels) == 1
        assert abs((transitions.time[0] - result.final_state.time).to_value(u.s)) < 0.01
    else:
        assert len(labels) >= 1


@pytest.mark.parametrize(
    ("propagator", "mode"),
    [
        ("keplerian", "direct"),
        ("keplerian", "ephemeris"),
        ("keplerian", "callback"),
        ("numerical", "direct"),
        ("brouwer-lyddane", "ephemeris"),
        ("dsst", "direct"),
        ("sgp4", "callback"),
        ("multibody", "ephemeris"),
    ],
)
def test_propagator_modes_and_prepare(propagator, mode):
    initial = tell.sample_orbit("ell1")
    altitude = 5000 * u.km
    forceenv = tell.setgravity(5, 0)
    if propagator == "sgp4":
        initial = tell.MeanElementSetT(
            tle=[
                "1 41335U 16011A   26075.29441245  .00000119  00000-0  67121-4 0  9998",
                "2 41335  98.6216 143.9843 0001241  96.1282 264.0040 14.26736471524815",
            ]
        )
        altitude = 815 * u.km
    if propagator == "multibody":
        initial = initial.pvt()
        forceenv = tell.ForceEnvironment(point_mass_bodies=("Sun", "Earth", "Moon"))
    events = {"altitude": {"at": altitude}}
    duration = 3 * u.hour if propagator == "sgp4" else 24 * u.hour
    samples = []
    callback = (lambda state, _: samples.append(state)) if mode == "callback" else None
    result = tell.propagate(
        initial,
        [0, duration.to_value(u.hour)] * u.hour,
        propagator=propagator,
        forceenv=forceenv,
        events=events,
        mode=mode,
        callback=callback,
        output="pvt",
    )
    assert result.termination_reason == "completed"
    assert result.events["altitude"] is not None
    assert "altitude" in (samples[0].aux if samples else result.states.aux)
    prepared = tell.prepare(
        initial,
        duration,
        events=events,
        propagator=propagator,
        forceenv=forceenv,
        output="pvt",
    )
    assert prepared["altitude"] is not None
    state = tell.propagate(prepared, 0 * u.s, include_init=False, output="pvt")
    assert state.aux["altitude"] in ("a", "b")


@pytest.fixture
def low_orbit():
    return tell.kepler(
        {
            "altper": 100 * u.km,
            "altapo": 2000 * u.km,
            "inc": 51.6 * u.deg,
            "raan": 0 * u.deg,
            "argper": 0 * u.deg,
            "ma": 20 * u.deg,
        },
        tell.abstime("2025-01-01"),
    )


def test_crossing_and_default_reentry(low_orbit):
    result = tell.propagate(
        low_orbit,
        [0, 3] * u.hour,
        propagator="keplerian",
        events={"altitude": {"at": 500 * u.km}},
        output="pvt",
    )
    assert result.termination_reason == "reentry"
    assert result.events["altitude"] is not None
    assert list(result.events["reentry"].aux["reentry"]) == ["ab"]
    assert "reentry" not in result.states.aux
    assert "altitude" in result.states.aux


@pytest.mark.parametrize("span", [3 * u.hour, -10 * u.min])
def test_coincident_stop_prefers_reentry(low_orbit, span):
    result = tell.propagate(
        low_orbit,
        [0, span.to_value(u.s)] * u.s,
        propagator="keplerian",
        events={"altitude": {"at": 125 * u.km, "stop": True}},
        output="pvt",
    )
    assert result.termination_reason == "reentry"
    assert list(result.events["reentry"].aux["reentry"]) == [
        "ab" if span > 0 * u.s else "ba"
    ]


@pytest.mark.parametrize("value", [None, False, 120 * u.km])
def test_crossing_with_explicit_reentry(low_orbit, value):
    result = tell.propagate(
        low_orbit,
        [0, 3] * u.hour,
        propagator="keplerian",
        events={"altitude": {"at": 500 * u.km}, "reentry": value},
        output="pvt",
    )
    assert result.events["altitude"] is not None
    assert result.termination_reason == (
        "reentry" if value is not None and value is not False else "completed"
    )


def test_below_reentry_error_suggests_lower_limit(low_orbit):
    with pytest.raises(ValueError, match=r"reentry.*lower limit.*'reentry': None"):
        tell.propagate(low_orbit, 1 * u.min, events={"reentry": 500 * u.km})


def test_unknown_event_error_lists_registered_types():
    with pytest.raises(ValueError, match="reentry.*altitude.*eclipse.*visibility.*stm"):
        tell.propagate(tell.sample_orbit("ell1"), 1 * u.min, events={"unknown": True})


@pytest.mark.parametrize("legacy", [None, False, 125 * u.km])
def test_legacy_reentry_forms(low_orbit, legacy):
    kwargs = dict(propagator="keplerian", output="pvt")
    old = tell.propagate(
        low_orbit, [0, 3] * u.hour, events={"altitude": legacy}, **kwargs
    )
    new = tell.propagate(
        low_orbit, [0, 3] * u.hour, events={"reentry": legacy}, **kwargs
    )
    assert old.termination_reason == new.termination_reason
    assert abs((old.final_state.time - new.final_state.time).to_value(u.s)) < 1e-6
    assert "altitude" not in old.events
    with pytest.raises(ValueError, match="only 'reentry'"):
        tell.propagate(
            low_orbit,
            1 * u.hour,
            events={"altitude": legacy, "reentry": None},
            **kwargs,
        )


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"at": 1 * u.km, "unknown": 1},
        {"at": 4},
        {"at": [1, 2] * u.km},
        {"at": np.nan * u.km},
        {"at": 1j * u.km},
        {"at": 2 * u.s},
        {"at": 1 * u.km, "direction": "bad"},
        {"at": 1 * u.km, "stop": 1},
    ],
)
def test_invalid_crossing(options):
    with pytest.raises(ValueError, match="altitude"):
        tell.propagate(
            tell.sample_orbit("ell1"), 1 * u.min, events={"altitude": options}
        )


@pytest.mark.parametrize(
    "value", [True, -1 * u.km, np.inf * u.km, 1j * u.km, [1, 2] * u.km, 1 * u.s]
)
def test_invalid_reentry(value):
    with pytest.raises(ValueError, match="reentry"):
        tell.propagate(tell.sample_orbit("ell1"), 1 * u.min, events={"reentry": value})


def test_numpy_boolean_and_no_crossings():
    result = tell.propagate(
        tell.sample_orbit("ell1"),
        1 * u.min,
        output="pvt",
        events={"altitude": {"at": 100000 * u.km, "stop": np.bool_(True)}},
    )
    assert result.events["altitude"] is None
    assert result.termination_reason == "completed"


def test_sample_labels_include_both_sides_even_with_direction_filter():
    result = tell.propagate(
        tell.sample_orbit("ell1"),
        np.arange(0, 25, 2) * u.hour,
        propagator="keplerian",
        output="pvt",
        events={"altitude": {"at": 5000 * u.km, "direction": "up"}},
    )
    earth_fixed = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)
    height = tell.earth_fixed_to_geodetic(result.states.transform_to(earth_fixed))[
        "altitude"
    ]
    expected = np.where(height > 5000 * u.km, "a", "b")
    np.testing.assert_array_equal(result.states.aux["altitude"], expected)
    assert set(expected) == {"a", "b"}


def test_prepared_stop_names_crossing():
    generator = tell.prepare(
        tell.sample_orbit("ell1"),
        24 * u.hour,
        propagator="keplerian",
        events={"altitude": {"at": 5000 * u.km, "stop": True}},
    )
    with pytest.raises(ValueError, match="altitude"):
        tell.propagate(generator, 24 * u.hour)


@pytest.mark.parametrize(
    "propagator", ["keplerian", "brouwer-lyddane", "numerical", "dsst", "multibody"]
)
@pytest.mark.parametrize("span", [24, -24])
def test_prepared_stopping_crossing_bounds(propagator, span):
    initial = tell.sample_orbit("ell1")
    forceenv = tell.setgravity(5, 0)
    if propagator == "multibody":
        initial = initial.pvt()
        forceenv = tell.ForceEnvironment(point_mass_bodies=("Sun", "Earth", "Moon"))
    generator = tell.prepare(
        initial,
        span * u.hour,
        propagator=propagator,
        forceenv=forceenv,
        events={"altitude": {"at": 5000 * u.km, "stop": True}},
        output="pvt",
    )
    assert generator["altitude"] is not None
    with pytest.raises(ValueError, match="altitude"):
        tell.propagate(generator, span * u.hour, include_init=False)
