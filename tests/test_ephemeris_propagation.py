"""Short-arc tests for reusable one-step ephemerides."""

import astropy.units as u
import numpy as np
import pytest
from astropy.timeseries import TimeSeries

import tellurion as tell


@pytest.mark.parametrize("kind", ["keplerian", "numerical"])
@pytest.mark.parametrize("output", ["pvt", "et"])
def test_ephemeris_samples_and_queries_match_direct(leo1, kind, output):
    events = {
        "altitude": 125 * u.km,
        "eclipse": [True, True],
        "visibility": [],
        "stm": True,
    }
    kwargs = dict(
        propagator=kind,
        forceenv=tell.setgravity(2, 0),
        events=events,
        output=output,
        include_init=False,
    )
    times = [2, 5, 10] * u.min
    expected = tell.propagate(leo1["pvt"], times, **kwargs)
    result = tell.propagate(leo1["pvt"], times, mode="ephemeris", **kwargs)
    assert result.mode == "ephemeris"
    assert isinstance(result.trajectory, tell.PropagationEphemeris)
    assert result.termination_reason == "completed"
    assert result.unreached_times.size == 0
    actual = result.states if output == "pvt" else result.states.pvt()
    direct = expected.states if output == "pvt" else expected.states.pvt()
    assert np.allclose(
        actual.position_vector.to_value(u.m),
        direct.position_vector.to_value(u.m),
        rtol=0,
        atol=0.02,
    )
    assert np.allclose(
        result.derivatives.stm, expected.derivatives.stm, rtol=2e-7, atol=2e-7
    )
    assert np.allclose(result.final_derivatives.stm, result.derivatives.stm[-1])

    sample = result.trajectory.at([9, 0, 3, 9] * u.min, output=output)
    assert isinstance(sample, tell.PropagationSample)
    assert isinstance(
        sample.states, tell.PositionVelocityT if output == "pvt" else TimeSeries
    )
    pvt = sample.states if output == "pvt" else sample.states.pvt()
    compare = tell.propagate(leo1["pvt"], [0, 3, 9] * u.min, **kwargs)
    expected_pvt = compare.states if output == "pvt" else compare.states.pvt()
    for i, index in enumerate([2, 0, 1, 2]):
        assert np.allclose(
            pvt.position_vector[i].to_value(u.m),
            expected_pvt.position_vector[index].to_value(u.m),
            rtol=0,
            atol=0.02,
        )
        assert np.allclose(
            sample.derivatives.stm[i],
            compare.derivatives.stm[index],
            rtol=2e-6,
            atol=2e-6,
        )
    scalar = result.trajectory.at(leo1["pvt"].time + 3 * u.min, output=output)
    assert scalar.derivatives.time.isscalar
    assert scalar.derivatives.stm.shape == (6, 6)
    assert scalar.states.isscalar if output == "pvt" else len(scalar.states) == 1
    if output == "et":
        assert "from epoch" in sample.states.colnames


def test_ephemeris_drag_jacobians_at_requested_and_query_times(leo1):
    forceenv = tell.dragforce(tell.setgravity(2, 0), "hp", [1.0, True])
    events = {"altitude": 125 * u.km, "eclipse": [], "visibility": [], "stm": True}
    kwargs = dict(
        propagator="numerical",
        forceenv=forceenv,
        events=events,
        output="pvt",
        include_init=False,
    )
    result = tell.propagate(leo1["pvt"], [0, 1, 2] * u.min, mode="ephemeris", **kwargs)
    direct = tell.propagate(leo1["pvt"], [0, 1, 2] * u.min, **kwargs)
    assert result.derivatives.parameter_jacobian.shape == (3, 6, 1)
    assert result.derivatives.parameter_names == direct.derivatives.parameter_names
    assert np.allclose(
        result.derivatives.parameter_jacobian,
        direct.derivatives.parameter_jacobian,
        rtol=1e-5,
        atol=1e-9,
    )
    query = result.trajectory.at(90 * u.s)
    expected = tell.propagate(leo1["pvt"], 90 * u.s, **kwargs)
    assert query.derivatives.parameter_jacobian.shape == (6, 1)
    assert np.allclose(
        query.derivatives.parameter_jacobian,
        expected.derivatives.parameter_jacobian,
        rtol=1e-5,
        atol=1e-9,
    )


def test_ephemeris_drag_jacobian_finite_difference():
    initial = tell.pvtcart([6800, 0, 0, 0, 7.65, 0], tell.abstime("2026-01-01"))
    gravity = tell.setgravity(2, 0)
    options = dict(propagator="numerical", output="pvt", include_init=False)
    selected = tell.dragforce(gravity, "hp", [1.0, True], 1.0)
    nominal = tell.propagate(
        initial, [30, 60] * u.min, forceenv=selected, mode="ephemeris", **options
    )
    query = nominal.trajectory.at([30, 45, 60] * u.min)
    assert query.derivatives.stm is None
    assert "drag coefficient" in query.derivatives.parameter_names[0]
    h = 0.01
    plus = tell.propagate(
        initial,
        [30, 45, 60] * u.min,
        forceenv=tell.dragforce(gravity, "hp", 1 + h, 1.0),
        **options,
    ).states
    minus = tell.propagate(
        initial,
        [30, 45, 60] * u.min,
        forceenv=tell.dragforce(gravity, "hp", 1 - h, 1.0),
        **options,
    ).states
    finite_diff = np.concatenate(
        [
            (plus.position_vector - minus.position_vector).to_value(u.m),
            (plus.velocity_vector - minus.velocity_vector).to_value(u.m / u.s),
        ],
        axis=1,
    ) / (2 * h)
    assert np.allclose(
        query.derivatives.parameter_jacobian[:, :, 0], finite_diff, rtol=5e-3, atol=3e-4
    )


@pytest.mark.parametrize("kind", ["keplerian", "numerical"])
def test_ephemeris_stm_matches_finite_differences(leo1, kind):
    initial = leo1["pvt"]
    forceenv = tell.setgravity(2, 0)
    events = {"altitude": 125 * u.km, "eclipse": [], "visibility": [], "stm": True}
    kwargs = dict(propagator=kind, forceenv=forceenv, output="pvt", include_init=False)
    nominal = tell.propagate(
        initial, [2, 4] * u.min, events=events, mode="ephemeris", **kwargs
    )
    for i in range(6):
        pos = np.zeros(3) * u.m
        vel = np.zeros(3) * u.m / u.s
        step = 1.0 if i < 3 else 0.001
        if i < 3:
            pos[i] = step * u.m
        else:
            vel[i - 3] = step * u.m / u.s
        plus = tell.pvtcart(
            (initial.position_vector + pos, initial.velocity_vector + vel), initial.time
        )
        minus = tell.pvtcart(
            (initial.position_vector - pos, initial.velocity_vector - vel), initial.time
        )
        a = tell.propagate(plus, [1, 3] * u.min, **kwargs).states
        b = tell.propagate(minus, [1, 3] * u.min, **kwargs).states
        finite_diff = np.concatenate(
            [
                (a.position_vector - b.position_vector).to_value(u.m),
                (a.velocity_vector - b.velocity_vector).to_value(u.m / u.s),
            ],
            axis=1,
        ) / (2 * step)
        query = nominal.trajectory.at([1, 3] * u.min)
        assert np.allclose(
            query.derivatives.stm[:, :, i], finite_diff, rtol=1e-4, atol=2e-5
        )


@pytest.mark.parametrize("kind", ["keplerian", "numerical"])
def test_ephemeris_early_stop_and_bounds(kind):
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
    events = {"altitude": 5000 * u.km, "eclipse": [], "visibility": [], "stm": True}
    result = tell.propagate(
        initial,
        [4, 5] * u.hour,
        include_init=False,
        output="pvt",
        mode="ephemeris",
        propagator=kind,
        events=events,
        forceenv=tell.setgravity(2, 0),
    )
    assert result.termination_reason == "altitude"
    assert result.states is None and result.derivatives is None
    assert result.unreached_times.size == 2
    assert result.final_derivatives.stm.shape == (6, 6)
    assert abs((result.initial_state.time - initial.time).to_value(u.s)) < 1e-6
    with pytest.raises(ValueError, match="no sampled states"):
        result.pvt()
    assert (
        abs((result.trajectory.end_time - result.final_state.time).to_value(u.s)) < 1e-6
    )
    end = result.trajectory.at(result.trajectory.end_time)
    assert np.allclose(end.derivatives.stm, result.final_derivatives.stm)
    with pytest.raises(ValueError, match="bounds"):
        result.trajectory.at(4 * u.hour)
    with pytest.raises(ValueError, match="bounds"):
        result.trajectory.at(-1 * u.s)
    with_samples = tell.propagate(
        initial,
        [1, 4, 5] * u.hour,
        include_init=False,
        output="pvt",
        mode="ephemeris",
        propagator=kind,
        events=events,
        forceenv=tell.setgravity(2, 0),
    )
    assert with_samples.states.time.size == 1
    assert with_samples.derivatives.stm.shape == (1, 6, 6)
    assert with_samples.unreached_times.size == 2
    assert np.allclose(
        with_samples.trajectory.at(1 * u.hour).derivatives.stm,
        with_samples.derivatives.stm[0],
    )


@pytest.mark.parametrize("kind", ["keplerian", "numerical"])
def test_ephemeris_initial_epoch_only_and_invalid_queries(leo1, kind):
    events = {"altitude": 125 * u.km, "eclipse": [], "visibility": [], "stm": True}
    result = tell.propagate(
        leo1["pvt"],
        0 * u.s,
        include_init=False,
        output="pvt",
        mode="ephemeris",
        propagator=kind,
        forceenv=tell.setgravity(2, 0),
        events=events,
    )
    sample = result.trajectory.at(0 * u.s)
    assert sample.states.isscalar
    assert np.allclose(sample.derivatives.stm, np.eye(6), atol=1e-10)
    with pytest.raises(ValueError, match="bounds"):
        result.trajectory.at(1 * u.s)
    with pytest.raises(ValueError, match="empty"):
        result.trajectory.at([])
    with pytest.raises(ValueError, match="one-dimensional"):
        result.trajectory.at([[0, 0]] * u.s)
    with pytest.raises(ValueError, match="output"):
        result.trajectory.at(0 * u.s, output="bad")


@pytest.mark.parametrize("kind", ["keplerian", "numerical"])
def test_ephemeris_event_labels_and_transitions(leo1, kind):
    events = {"altitude": 125 * u.km, "eclipse": [True, True], "visibility": []}
    kwargs = dict(
        propagator=kind,
        forceenv=tell.setgravity(2, 0),
        events=events,
        output="pvt",
        include_init=False,
    )
    result = tell.propagate(leo1["pvt"], 100 * u.min, mode="ephemeris", **kwargs)
    direct = tell.propagate(leo1["pvt"], [20, 40, 60, 80, 100] * u.min, **kwargs)
    transitions = result.events["sun transition"]
    assert transitions is not None
    count = transitions.time.size
    query = result.trajectory.at([100, 60, 20, 60] * u.min)
    expected_labels = list(direct.states.aux["eclipse"])
    assert list(query.states.aux["eclipse"]) == [
        expected_labels[4],
        expected_labels[2],
        expected_labels[0],
        expected_labels[2],
    ]
    assert result.events["sun transition"].time.size == count
