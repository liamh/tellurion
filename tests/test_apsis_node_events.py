"""Apsides and Earth-fixed node crossings."""

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell
from tellurion.ork import force
from tellurion.ork.prop import _convert_to_orbit


@pytest.mark.parametrize("span", [24, -24])
def test_apsides_match_mean_anomaly(span):
    initial = tell.sample_orbit("ell1")
    orbit = _convert_to_orbit(initial, force.deffe)
    period = orbit.getKeplerianPeriod()
    mean = orbit.getMeanAnomaly()
    expected = []
    for k in range(-10, 11):
        seconds = (k * np.pi - mean) * period / (2 * np.pi)
        if min(0, span * 3600) < seconds < max(0, span * 3600):
            expected.append((seconds, "perigee" if k % 2 == 0 else "apogee"))
    result = tell.propagate(
        initial,
        span * u.hour,
        propagator="keplerian",
        events={"apsis": True},
        output="pvt",
    )
    table = result.events["apsis"]
    np.testing.assert_allclose(
        (table.time - initial.time).to_value(u.s),
        [t for t, _ in expected],
        atol=0.01,
        rtol=0,
    )
    assert list(table.aux["apsis"]) == [label for _, label in expected]


@pytest.mark.parametrize("span", [24, -24])
def test_nodes_match_earth_fixed_roots_and_sample_latitudes(span):
    initial = tell.sample_orbit("ell1")
    generator = tell.prepare(initial, span * u.hour, propagator="keplerian")
    frame = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)

    def z(seconds):
        state = tell.propagate(
            generator, seconds * u.s, include_init=False, output="pvt"
        )
        return state.transform_to(frame).position_vector[2].to_value(u.m)

    times = np.arange(min(0, span) * 3600, max(0, span) * 3600 + 1, 600)
    values = [z(t) for t in times]
    roots = []
    for a, b, x, y in zip(times[:-1], times[1:], values[:-1], values[1:], strict=True):
        if x * y >= 0:
            continue
        label = "sn" if y > x else "ns"
        while b - a > 0.001:
            mid = (a + b) / 2
            if z(mid) * x > 0:
                a = mid
            else:
                b = mid
        roots.append(((a + b) / 2, label))
    result = tell.propagate(
        initial,
        np.linspace(0, span, 25) * u.hour,
        propagator="keplerian",
        events={"node": {"direction": "up"}},
        output="pvt",
    )
    roots = [r for r in roots if r[1] == "sn"]
    np.testing.assert_allclose(
        (result.events["node"].time - initial.time).to_value(u.s),
        [r[0] for r in roots],
        atol=0.01,
        rtol=0,
    )
    latitude = tell.earth_fixed_to_geodetic(result.states.transform_to(frame))[
        "latitude"
    ]
    np.testing.assert_array_equal(
        result.states.aux["node"], np.where(latitude > 0, "n", "s")
    )


@pytest.mark.parametrize("span", [24, -24])
@pytest.mark.parametrize("stop", [False, True])
@pytest.mark.parametrize(
    ("key", "option", "choice", "labels"),
    [
        ("apsis", "which", "perigee", {"perigee"}),
        ("apsis", "which", "apogee", {"apogee"}),
        ("apsis", "which", "both", {"perigee", "apogee"}),
        ("node", "direction", "up", {"sn"}),
        ("node", "direction", "down", {"ns"}),
        ("node", "direction", "both", {"sn", "ns"}),
    ],
)
def test_selection_and_stop(span, stop, key, option, choice, labels):
    initial = tell.sample_orbit("ell1")
    options = {key: {option: choice, "stop": stop}}
    result = tell.propagate(
        initial,
        [0, span] * u.hour,
        propagator="keplerian",
        events=options,
        output="pvt",
    )
    table = result.events[key]
    assert table is not None
    assert set(table.aux[key]) <= labels
    assert result.termination_reason == (key if stop else "completed")
    if stop:
        assert len(table.time) == 1
        assert abs((table.time[0] - result.final_state.time).to_value(u.s)) < 0.01
        continuing = tell.propagate(
            initial,
            span * u.hour,
            propagator="keplerian",
            events={key: {option: choice}},
            output="pvt",
        ).events[key]
        first = 0 if span > 0 else -1
        assert abs((table.time[0] - continuing.time[first]).to_value(u.s)) < 0.01
        prepared = tell.prepare(initial, span * u.hour, options, propagator="keplerian")
        with pytest.raises(ValueError, match=key):
            tell.propagate(prepared, span * u.hour)


@pytest.mark.parametrize(
    ("propagator", "mode"),
    [
        ("keplerian", "direct"),
        ("keplerian", "ephemeris"),
        ("keplerian", "callback"),
        ("brouwer-lyddane", "ephemeris"),
        ("dsst", "direct"),
        ("numerical", "direct"),
        ("sgp4", "callback"),
        ("multibody", "ephemeris"),
    ],
)
def test_models_modes_and_prepare(propagator, mode):
    initial = tell.sample_orbit("ell1")
    duration = 24 * u.hour
    env = tell.setgravity(5, 0)
    events = {"node": True, "apsis": True}
    if propagator == "sgp4":
        initial = tell.MeanElementSetT(
            tle=[
                "1 41335U 16011A   26075.29441245  .00000119  00000-0  67121-4 0  9998",
                "2 41335  98.6216 143.9843 0001241  96.1282 264.0040 14.26736471524815",
            ]
        )
        duration = 3 * u.hour
    if propagator == "multibody":
        initial = initial.pvt()
        env = tell.ForceEnvironment(point_mass_bodies=("Sun", "Earth", "Moon"))
        events = {"node": True}
    samples = []
    kwargs = dict(propagator=propagator, forceenv=env, events=events, output="pvt")
    result = tell.propagate(
        initial,
        [0, duration.to_value(u.hour)] * u.hour,
        mode=mode,
        callback=(lambda state, _: samples.append(state))
        if mode == "callback"
        else None,
        **kwargs,
    )
    assert result.termination_reason == "completed"
    assert all(result.events[key] is not None for key in events)
    assert "node" in (samples[0].aux if samples else result.states.aux)
    prepared = tell.prepare(initial, duration, **kwargs)
    assert all(prepared[key] is not None for key in events)
    assert "node" in tell.propagate(prepared, 0 * u.s, output="pvt").aux


def test_circular_and_perturbed_apsides():
    initial = tell.sample_orbit("leo1")
    result = tell.propagate(
        initial,
        1 * u.day,
        propagator="keplerian",
        events={"apsis": {"stop": True}},
        output="pvt",
    )
    assert result.events["apsis"] is None
    assert result.termination_reason == "completed"
    result = tell.propagate(
        initial,
        1 * u.day,
        propagator="numerical",
        forceenv=tell.setgravity(2, 0),
        events={"apsis": True},
        output="pvt",
    )
    assert result.events["apsis"] is not None


def test_open_orbit_records_and_stops_at_perigee():
    epoch = tell.abstime("2025-01-01")
    initial = tell.pvtcart(
        (
            [6926.979603, -25779.885491, -21631.892407] * u.km,
            [1.27335, 4.935542, 4.141411] * u.km / u.s,
        ),
        epoch,
    )
    times = np.arange(0, 12 * 3600 + 1, 10) * u.s
    reference = tell.propagate(
        initial, times, propagator="keplerian", events={"reentry": None}, output="pvt"
    )
    radii = np.linalg.norm(reference.states.position_vector.to_value(u.km), axis=1)
    index = int(np.argmin(radii))
    assert 0 < index < len(times) - 1
    before, at, after = radii[index - 1 : index + 2]
    expected = times[index].to_value(u.s) + 5 * (before - after) / (
        before - 2 * at + after
    )
    assert expected == pytest.approx(4691.42, abs=0.01)

    continuing = tell.propagate(
        initial,
        12 * u.hour,
        propagator="keplerian",
        events={"apsis": True},
        output="pvt",
    )
    table = continuing.events["apsis"]
    assert table is not None
    assert list(table.aux["apsis"]) == ["perigee"]
    assert (table.time[0] - initial.time).to_value(u.s) == pytest.approx(
        expected, abs=0.01
    )

    stopping = tell.propagate(
        initial,
        12 * u.hour,
        propagator="keplerian",
        events={"apsis": {"stop": True}},
        output="pvt",
    )
    assert stopping.termination_reason == "apsis"
    assert list(stopping.events["apsis"].aux["apsis"]) == ["perigee"]
    assert (stopping.final_state.time - initial.time).to_value(u.s) == pytest.approx(
        expected, abs=0.01
    )


@pytest.mark.parametrize("key", ["apsis", "node"])
@pytest.mark.parametrize("value", [None, False])
def test_disabled_and_absent(key, value):
    for events in ({}, {key: value}):
        result = tell.propagate(tell.sample_orbit("ell1"), 1 * u.min, events=events)
        assert key not in result.events


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("apsis", 1, "which.*stop"),
        ("apsis", {"bad": 1}, "which.*stop"),
        ("apsis", {"which": "up"}, "perigee.*apogee.*both"),
        ("apsis", {"which": []}, "perigee.*apogee.*both"),
        ("apsis", {"stop": 1}, "True or False"),
        ("node", [], "direction.*stop"),
        ("node", {"bad": 1}, "direction.*stop"),
        ("node", {"direction": "north"}, "up.*down.*both"),
        ("node", {"direction": []}, "up.*down.*both"),
        ("node", {"stop": None}, "True or False"),
    ],
)
def test_invalid_options(key, value, message):
    with pytest.raises(ValueError, match=message):
        tell.propagate(tell.sample_orbit("ell1"), 1 * u.min, events={key: value})


def test_multibody_rejects_apsis():
    initial = tell.sample_orbit("ell1").pvt()
    env = tell.ForceEnvironment(point_mass_bodies=("Earth", "Sun"))
    for prepare in (False, True):
        with pytest.raises(ValueError, match="apsis.*not supported.*multibody"):
            if prepare:
                tell.prepare(initial, 1 * u.hour, {"apsis": True}, forceenv=env)
            else:
                tell.propagate(
                    initial, 1 * u.hour, events={"apsis": True}, forceenv=env
                )


def test_events_together_and_reentry_default():
    initial = tell.kepler(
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
    result = tell.propagate(
        initial,
        [0, 3] * u.hour,
        propagator="keplerian",
        output="pvt",
        events={
            "apsis": True,
            "node": True,
            "altitude": {"at": 500 * u.km},
            "eclipse": [True, True],
        },
    )
    assert result.termination_reason == "reentry"
    assert all(
        key in result.events for key in ("apsis", "node", "altitude", "sun transition")
    )
    assert result.events["reentry"] is not None


def test_near_equatorial_nodes_use_earth_fixed_plane():
    initial = tell.kepler(
        {
            "altper": 600 * u.km,
            "altapo": 800 * u.km,
            "inc": 0.05 * u.deg,
            "raan": 0 * u.deg,
            "argper": 40 * u.deg,
            "ma": 120 * u.deg,
        },
        tell.abstime("2025-01-01"),
    )
    result = tell.propagate(
        initial,
        3 * u.hour,
        propagator="keplerian",
        events={"node": True},
        output="pvt",
    )
    nodes = result.events["node"]
    frame = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)
    assert np.max(np.abs(nodes.transform_to(frame).position_vector[:, 2])) < 1 * u.m
    assert np.min(np.abs(nodes.position_vector[:, 2])) > 1 * u.km


@pytest.mark.parametrize("key", ["apsis", "node"])
def test_requested_event_without_crossings_is_none(key):
    result = tell.propagate(
        tell.sample_orbit("ell1"),
        1 * u.s,
        propagator="keplerian",
        events={key: True},
    )
    assert result.events[key] is None


@pytest.mark.parametrize("span", [24, -24])
@pytest.mark.parametrize("mode", ["direct", "ephemeris", "callback"])
@pytest.mark.parametrize("multibody", [False, True])
def test_stopping_node_modes_and_multibody_prepare(span, mode, multibody):
    initial = tell.sample_orbit("ell1")
    kwargs = {"propagator": "keplerian"}
    if multibody:
        initial = initial.pvt()
        kwargs = {
            "forceenv": tell.ForceEnvironment(
                point_mass_bodies=("Sun", "Earth", "Moon")
            )
        }
    options = {"node": {"direction": "down", "stop": True}}
    times = np.linspace(0, span, 13) * u.hour
    samples = []
    result = tell.propagate(
        initial,
        times,
        events=options,
        mode=mode,
        output="pvt",
        callback=(lambda state, _: samples.append(state))
        if mode == "callback"
        else None,
        **kwargs,
    )
    assert result.termination_reason == "node"
    assert list(result.events["node"].aux["node"]) == ["ns"]
    assert len(result.unreached_times) > 0
    prepared = tell.prepare(initial, span * u.hour, options, output="pvt", **kwargs)
    with pytest.raises(ValueError, match="node"):
        tell.propagate(prepared, span * u.hour)
