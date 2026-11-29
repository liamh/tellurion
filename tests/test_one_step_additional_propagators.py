"""One-step propagation for DSST, Brouwer-Lyddane, and SGP4."""

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import EarthLocation
from astropy.time import Time
from astropy.timeseries import TimeSeries

import tellurion as tell


@pytest.fixture
def sgp4_state():
    tle = [
        "1 25544U 98067A   24306.50000000  .00001234  00000-0  23456-4 0  9991",
        "2 25544  51.6436 150.1234 0001234  90.1234 270.0123 15.49567890123456",
    ]
    return tell.MeanElementSetT(
        {}, tell.abstime("2024-11-01T12:00:00"), tle, "SGP4", {}
    )


@pytest.mark.parametrize(
    "kind,state_type",
    [
        ("sgp4", "osculating"),
        ("brouwer-lyddane", "osculating"),
        ("brouwer-lyddane", "mean"),
        ("dsst", "osculating"),
        ("dsst", "mean"),
    ],
)
@pytest.mark.parametrize("mode", ["direct", "callback", "ephemeris"])
def test_one_step_matches_prepared(ell2, sgp4_state, kind, state_type, mode):
    initial = sgp4_state if kind == "sgp4" else ell2["pvt"]
    forceenv = (
        tell.setgravity(5, 0) if kind == "brouwer-lyddane" else tell.setgravity(2, 0)
    )
    options = dict(forceenv=forceenv, propagator=kind, state_type=state_type)
    times = [1, 3, 5] * u.min
    gen = tell.prepare(initial, 5 * u.min, **options)
    expected = tell.propagate(gen, times, include_init=False, output="pvt")
    received = []
    callback = (
        (lambda state, deriv: received.append(state)) if mode == "callback" else None
    )
    result = tell.propagate(
        initial,
        times,
        mode=mode,
        callback=callback,
        include_init=False,
        output="pvt",
        **options,
    )
    actual = received if mode == "callback" else list(result.pvt())
    for i, sample in enumerate(actual):
        assert (
            np.linalg.norm(
                (sample.position_vector - expected[i].position_vector).to_value(u.m)
            )
            < 0.1
        )
        assert (
            np.linalg.norm(
                (sample.velocity_vector - expected[i].velocity_vector).to_value(
                    u.m / u.s
                )
            )
            < 1e-3
        )
    assert result.propagator == kind
    assert result.state_type == state_type
    assert result.termination_reason == "completed"
    expected_initial = tell.propagate(gen, 0 * u.s, include_init=False, output="pvt")
    assert (
        np.linalg.norm(
            (
                result.initial_state.position_vector - expected_initial.position_vector
            ).to_value(u.m)
        )
        < 0.1
    )
    if mode == "ephemeris":
        query = result.trajectory.at([4, 2] * u.min)
        reference = tell.propagate(
            gen, [2, 4] * u.min, include_init=False, output="pvt"
        )
        assert (
            np.max(
                np.abs(
                    (
                        query.states.position_vector - reference.position_vector[::-1]
                    ).to_value(u.m)
                )
            )
            < 0.1
        )


@pytest.mark.parametrize("mode", ["direct", "callback", "ephemeris"])
def test_sampled_stm(ell2, mode):
    kind = "brouwer-lyddane"
    initial = ell2["pvt"]
    forceenv = (
        tell.setgravity(5, 0) if kind == "brouwer-lyddane" else tell.setgravity(2, 0)
    )
    events = {"altitude": 125 * u.km, "eclipse": [], "visibility": [], "stm": True}
    received = []
    callback = (
        (lambda state, deriv: received.append(deriv)) if mode == "callback" else None
    )
    result = tell.propagate(
        initial,
        [1, 2] * u.min,
        propagator=kind,
        state_type="osculating",
        forceenv=forceenv,
        events=events,
        mode=mode,
        callback=callback,
        include_init=False,
        output="pvt",
    )
    matrices = (
        np.stack([d.stm for d in received])
        if mode == "callback"
        else result.derivatives.stm
    )
    assert matrices.shape == (2, 6, 6)
    assert np.isfinite(matrices).all()
    np.testing.assert_allclose(matrices[-1], result.final_derivatives.stm)
    if mode == "ephemeris":
        np.testing.assert_allclose(
            result.trajectory.at(1 * u.min).derivatives.stm, matrices[0]
        )


@pytest.mark.parametrize("kind", ["sgp4", "dsst"])
@pytest.mark.parametrize("mode", ["direct", "callback", "ephemeris"])
def test_unsupported_derivative_rejection(sgp4_state, ell2, kind, mode):
    events = {"altitude": 125 * u.km, "eclipse": [], "visibility": [], "stm": True}
    initial = sgp4_state if kind == "sgp4" else ell2["pvt"]
    callback = (lambda state, deriv: None) if mode == "callback" else None
    with pytest.raises(ValueError, match=f"derivatives.*{kind}"):
        tell.propagate(
            initial,
            1 * u.min,
            propagator=kind,
            events=events,
            mode=mode,
            callback=callback,
        )


def test_stm_predicts_cartesian_perturbation(ell2):
    kind = "brouwer-lyddane"
    initial = ell2["pvt"]
    perturbed = tell.pvtcart(
        (initial.position_vector + [1, 0, 0] * u.m, initial.velocity_vector),
        initial.time,
    )
    forceenv = (
        tell.setgravity(5, 0) if kind == "brouwer-lyddane" else tell.setgravity(2, 0)
    )
    events = {"altitude": 125 * u.km, "eclipse": [], "visibility": [], "stm": True}
    kwargs = dict(
        propagator=kind, state_type="osculating", forceenv=forceenv, output="pvt"
    )
    nominal = tell.propagate(initial, 2 * u.min, events=events, **kwargs)
    shifted = tell.propagate(perturbed, 2 * u.min, **kwargs)
    delta = np.concatenate(
        [
            (
                shifted.final_state.position_vector
                - nominal.final_state.position_vector
            ).to_value(u.m),
            (
                shifted.final_state.velocity_vector
                - nominal.final_state.velocity_vector
            ).to_value(u.m / u.s),
        ]
    )
    np.testing.assert_allclose(
        delta, nominal.final_derivatives.stm[:, 0], rtol=2e-3, atol=2e-4
    )


@pytest.mark.parametrize("mode", ["direct", "callback", "ephemeris"])
def test_brouwer_lyddane_mean_output_stm_uses_physical_states(ell2, mode):
    initial = ell2["pvt"]
    perturbed = tell.pvtcart(
        (initial.position_vector + [1, 0, 0] * u.m, initial.velocity_vector),
        initial.time,
    )
    forceenv = tell.setgravity(5, 0)
    events = {"altitude": 125 * u.km, "eclipse": [], "visibility": [], "stm": True}
    received = []
    callback = (
        (lambda state, deriv: received.append(deriv)) if mode == "callback" else None
    )
    result = tell.propagate(
        initial,
        [1, 2] * u.min,
        propagator="brouwer-lyddane",
        state_type="mean",
        forceenv=forceenv,
        events=events,
        mode=mode,
        callback=callback,
        include_init=False,
        output="pvt",
    )
    nominal = tell.propagate(
        initial,
        [1, 2] * u.min,
        propagator="brouwer-lyddane",
        state_type="osculating",
        forceenv=forceenv,
        include_init=False,
        output="pvt",
    )
    shifted = tell.propagate(
        perturbed,
        [1, 2] * u.min,
        propagator="brouwer-lyddane",
        state_type="osculating",
        forceenv=forceenv,
        include_init=False,
        output="pvt",
    )
    delta = np.concatenate(
        [
            (shifted.pvt().position_vector - nominal.pvt().position_vector).to_value(
                u.m
            ),
            (shifted.pvt().velocity_vector - nominal.pvt().velocity_vector).to_value(
                u.m / u.s
            ),
        ],
        axis=1,
    )
    stm = (
        np.stack([d.stm for d in received])
        if mode == "callback"
        else result.derivatives.stm
    )
    np.testing.assert_allclose(delta, stm[:, :, 0], rtol=2e-3, atol=2e-4)


@pytest.mark.parametrize("kind", ["dsst", "brouwer-lyddane", "sgp4", "keplerian"])
def test_unsupported_drag_jacobian(leo1, sgp4_state, kind):
    forceenv = tell.dragforce(tell.setgravity(2, 0), "hp", [1.0, True])
    initial = sgp4_state if kind == "sgp4" else leo1["pvt"]
    with pytest.raises(ValueError, match="derivatives"):
        tell.propagate(initial, 1 * u.min, propagator=kind, forceenv=forceenv)


@pytest.mark.parametrize("kind", ["dsst", "brouwer-lyddane", "sgp4"])
@pytest.mark.parametrize("mode", ["direct", "callback", "ephemeris"])
def test_event_labels_match_osculating(ell2, sgp4_state, kind, mode):
    initial = sgp4_state if kind == "sgp4" else ell2["pvt"]
    forceenv = (
        tell.setgravity(5, 0) if kind == "brouwer-lyddane" else tell.setgravity(2, 0)
    )
    events = {"altitude": 125 * u.km, "eclipse": [True, True], "visibility": []}
    received = []
    callback = (
        (lambda state, deriv: received.append(state.aux["eclipse"]))
        if mode == "callback"
        else None
    )
    kwargs = dict(
        propagator=kind,
        forceenv=forceenv,
        events=events,
        include_init=False,
        output="pvt",
    )
    osc = tell.propagate(
        initial, [30, 60, 90] * u.min, state_type="osculating", **kwargs
    )
    result = tell.propagate(
        initial,
        [30, 60, 90] * u.min,
        mode=mode,
        state_type="mean" if kind != "sgp4" else "osculating",
        callback=callback,
        **kwargs,
    )
    labels = received if mode == "callback" else result.pvt().aux["eclipse"].split()
    assert labels == osc.pvt().aux["eclipse"].split()
    assert (
        result.events["sun transition"].time.size
        == osc.events["sun transition"].time.size
    )
    if mode == "ephemeris":
        assert result.trajectory.at([90, 30] * u.min).states.aux["eclipse"].split() == [
            labels[2],
            labels[0],
        ]


@pytest.mark.parametrize("kind", ["dsst", "brouwer-lyddane"])
@pytest.mark.parametrize("mode", ["direct", "callback", "ephemeris"])
def test_mean_output_stops_at_physical_altitude(kind, mode):
    initial = tell.kepler(
        tell.allplane(
            {
                "altper": 160 * u.km,
                "altapo": 20250 * u.km,
                "inc": 28.5 * u.deg,
                "argper": 0 * u.deg,
                "raan": 0 * u.deg,
                "ma": 180 * u.deg,
            }
        ),
        tell.abstime("2026-01-01 08:05:00"),
    ).pvt()
    events = {"altitude": 5000 * u.km, "eclipse": [], "visibility": []}
    forceenv = (
        tell.setgravity(5, 0) if kind == "brouwer-lyddane" else tell.setgravity(2, 0)
    )
    received = []
    callback = (
        (lambda state, deriv: received.append(state)) if mode == "callback" else None
    )
    result = tell.propagate(
        initial,
        [1, 4, 5] * u.hour,
        mode=mode,
        callback=callback,
        propagator=kind,
        state_type="mean",
        events=events,
        forceenv=forceenv,
        include_init=False,
        output="pvt",
    )
    assert result.termination_reason == "altitude"
    assert result.unreached_times.size == 2
    assert result.final_state.time < result.unreached_times[0]
    assert (len(received) if mode == "callback" else result.pvt().time.size) == 1
    if mode == "ephemeris":
        assert (
            abs((result.trajectory.end_time - result.final_state.time).to_value(u.s))
            < 1e-6
        )
        with pytest.raises(ValueError, match="bounds"):
            result.trajectory.at(4 * u.hour)


@pytest.mark.parametrize("kind", ["dsst", "brouwer-lyddane", "sgp4"])
def test_zero_length_ephemeris(ell2, sgp4_state, kind):
    initial = sgp4_state if kind == "sgp4" else ell2["pvt"]
    forceenv = (
        tell.setgravity(5, 0) if kind == "brouwer-lyddane" else tell.setgravity(2, 0)
    )
    result = tell.propagate(
        initial,
        0 * u.s,
        propagator=kind,
        forceenv=forceenv,
        mode="ephemeris",
        output="pvt",
    )
    assert (
        abs(
            (
                result.trajectory.at(0 * u.s).states.time - result.final_state.time
            ).to_value(u.s)
        )
        < 1e-6
    )


def test_dsst_defaults_to_mean(ell2):
    result = tell.propagate(
        ell2["pvt"],
        2 * u.min,
        propagator="dsst",
        forceenv=tell.setgravity(2, 0),
        output="pvt",
    )
    assert result.state_type == "mean"


def test_sgp4_rejects_element_series(sgp4_state):
    series = tell.MeanElementSetT(
        {},
        Time([sgp4_state.time, sgp4_state.time]),
        [[sgp4_state.tle[0]] * 2, [sgp4_state.tle[1]] * 2],
        "SGP4",
        {},
    )
    with pytest.raises(ValueError, match="scalar mean element"):
        tell.propagate(series, 1 * u.min)


@pytest.mark.parametrize("kind", ["dsst", "brouwer-lyddane", "sgp4"])
@pytest.mark.parametrize("mode", ["direct", "callback", "ephemeris"])
def test_table_output(ell2, sgp4_state, kind, mode):
    initial = sgp4_state if kind == "sgp4" else ell2["pvt"]
    forceenv = (
        tell.setgravity(5, 0) if kind == "brouwer-lyddane" else tell.setgravity(2, 0)
    )
    received = []
    callback = (
        (lambda state, deriv: received.append(state)) if mode == "callback" else None
    )
    result = tell.propagate(
        initial,
        2 * u.min,
        mode=mode,
        callback=callback,
        propagator=kind,
        forceenv=forceenv,
        output="et",
    )
    table = received[0] if mode == "callback" else result.states
    assert isinstance(table, TimeSeries)
    assert len(table) == 1
    if mode == "ephemeris":
        query = result.trajectory.at(1 * u.min, output="et")
        assert isinstance(query.states, TimeSeries)
        assert len(query.states) == 1


@pytest.mark.parametrize("kind", ["dsst", "brouwer-lyddane", "sgp4"])
@pytest.mark.parametrize("mode", ["direct", "callback", "ephemeris"])
def test_initial_sample_matches_initial_state(ell2, sgp4_state, kind, mode):
    initial = sgp4_state if kind == "sgp4" else ell2["pvt"]
    forceenv = (
        tell.setgravity(5, 0) if kind == "brouwer-lyddane" else tell.setgravity(2, 0)
    )
    received = []
    callback = (
        (lambda state, deriv: received.append(state)) if mode == "callback" else None
    )
    result = tell.propagate(
        initial,
        [1, 2] * u.min,
        propagator=kind,
        state_type="mean" if kind != "sgp4" else "osculating",
        forceenv=forceenv,
        mode=mode,
        callback=callback,
        output="pvt",
    )
    first = received[0] if mode == "callback" else result.pvt()[0]
    np.testing.assert_allclose(
        first.position_vector.to_value(u.m),
        result.initial_state.position_vector.to_value(u.m),
        rtol=0,
        atol=0.1,
    )
    if mode == "ephemeris":
        np.testing.assert_allclose(
            result.trajectory.at(0 * u.s).states.position_vector.to_value(u.m),
            result.initial_state.position_vector.to_value(u.m),
            rtol=0,
            atol=0.1,
        )


@pytest.mark.parametrize("output", ["pvt", "et"])
def test_sgp4_event_positions_are_in_output_frame(sgp4_state, output):
    station = tell.observer_location(
        EarthLocation.from_geodetic(-104 * u.deg, 30 * u.deg), "Station"
    )
    events = {"altitude": 125 * u.km, "eclipse": [True, True], "visibility": [station]}
    result = tell.propagate(
        sgp4_state, 1 * u.day, mode="ephemeris", events=events, output=output
    )
    for transitions in (
        result.events["sun transition"],
        result.events["visibility"]["Station"],
    ):
        assert transitions is not None
        pvt = transitions if output == "pvt" else transitions.pvt()
        assert pvt.time.size > 0
        query = result.trajectory.at(pvt.time)
        assert (
            np.max(
                np.abs(
                    (pvt.position_vector - query.states.position_vector).to_value(u.m)
                )
            )
            < 5
        )
        if output == "pvt":
            assert pvt.frame == result.frame


@pytest.mark.parametrize("kind", ["dsst", "brouwer-lyddane", "sgp4"])
def test_direct_and_ephemeris_longer_arc_agree(ell2, sgp4_state, kind):
    initial = sgp4_state if kind == "sgp4" else ell2["pvt"]
    forceenv = (
        tell.setgravity(5, 0) if kind == "brouwer-lyddane" else tell.setgravity(2, 0)
    )
    kwargs = dict(propagator=kind, forceenv=forceenv, output="pvt", include_init=False)
    times = [10, 30, 60, 100] * u.min
    direct = tell.propagate(initial, times, mode="direct", **kwargs)
    ephemeris = tell.propagate(initial, times, mode="ephemeris", **kwargs)
    np.testing.assert_allclose(
        direct.pvt().position_vector.to_value(u.m),
        ephemeris.pvt().position_vector.to_value(u.m),
        rtol=0,
        atol=0.1,
    )
