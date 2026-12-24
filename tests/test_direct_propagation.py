"""Short-arc tests for direct one-step propagation."""

# Existing expected failures in test_prop.py are unrelated to these tests:
# Brouwer-Lyddane convergence on leo2 is tracked at
# https://forum.orekit.org/t/unable-to-compute-brouwer-lyddane-mean-parameters/5375/5?u=liamh
# and an Orekit fix is in progress. Numerical propagation from circular
# Keplerian elements has a singular Jacobian; circular elements also cannot
# represent an equatorial orbit.

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import EarthLocation
from astropy.timeseries import TimeSeries

import tellurion as tell


@pytest.mark.parametrize("kind", ["keplerian", "numerical"])
@pytest.mark.parametrize("output", ["pvt", "et"])
def test_direct_matches_prepared_samples(leo1, kind, output):
    initial = leo1["pvt"]
    forceenv = tell.setgravity(2, 0)
    times = [2, 5, 10] * u.min
    expected_gen = tell.prepare(initial, 10 * u.min, forceenv=forceenv, propagator=kind)
    expected = tell.propagate(expected_gen, times, include_init=False, output="pvt")
    result = tell.propagate(
        initial,
        times,
        include_init=False,
        output=output,
        forceenv=forceenv,
        propagator=kind,
        mode="direct",
    )
    actual = result.states if output == "pvt" else result.states.pvt()
    assert isinstance(result, tell.PropagationResult)
    assert isinstance(
        result.states, tell.PositionVelocityT if output == "pvt" else TimeSeries
    )
    assert (
        np.max(
            np.abs((actual.position_vector - expected.position_vector).to_value(u.m))
        )
        < 0.02
    )
    assert (
        np.max(
            np.abs(
                (actual.velocity_vector - expected.velocity_vector).to_value(u.m / u.s)
            )
        )
        < 1e-4
    )
    assert result.termination_reason == "completed"
    assert result.unreached_times.size == 0
    assert result.trajectory is None
    assert result.propagator == kind
    assert abs((result.final_state.time - expected.time[-1]).to_value(u.s)) < 1e-6


def test_scalar_absolute_and_initial_samples(leo1):
    initial = leo1["pvt"]
    when = initial.time + 5 * u.min
    result = tell.propagate(initial, when, include_init=False, output="pvt")
    assert result.states.isscalar
    assert abs((result.states.time - when).to_value(u.s)) < 1e-6
    with_init = tell.propagate(initial, [0, 5] * u.min, output="pvt")
    assert len(with_init.states.time) == 2
    assert abs((with_init.states.time[0] - initial.time).to_value(u.s)) < 1e-6
    table = tell.propagate(initial, when, include_init=False, output="et").states
    assert len(table) == 1
    mixed = tell.propagate(
        initial, [1 * u.min, 120 * u.s], include_init=False, output="pvt"
    )
    assert mixed.states.time.size == 2


@pytest.mark.parametrize("times", [[], [-1, 1] * u.s, [2, 1] * u.s, [[1, 2]] * u.s])
def test_invalid_times_rejected(leo1, times):
    with pytest.raises(ValueError):
        tell.propagate(leo1["pvt"], times)


def test_unsupported_direct_options_rejected(leo1):
    initial = leo1["pvt"]
    with pytest.raises(ValueError, match="only mode"):
        tell.propagate(initial, 1 * u.min, mode="invalid")
    with pytest.raises(ValueError, match="not supported"):
        tell.propagate(initial, 1 * u.min, state_type="mean")
    with pytest.raises(ValueError, match="not supported"):
        tell.propagate(
            initial,
            1 * u.min,
            propagator="keplerian",
            integrator_options=tell.IntegratorOptions(),
        )
    with pytest.raises(ValueError, match="output"):
        tell.propagate(initial, 1 * u.min, output="invalid")


def test_direct_numerical_does_not_generate_ephemeris(leo1, monkeypatch):
    from tellurion.ork import prop

    original = prop._build_numerical

    class NoEphemeris:
        def __init__(self, wrapped):
            self.wrapped = wrapped

        def __getattr__(self, name):
            if name == "getEphemerisGenerator":
                raise AssertionError("direct mode must not generate an ephemeris")
            return getattr(self.wrapped, name)

    def build(*args):
        orbit, engine = original(*args)
        return orbit, NoEphemeris(engine)

    monkeypatch.setattr(prop, "_build_numerical", build)
    options = tell.IntegratorOptions(max_step=300 * u.s)
    result = tell.propagate(
        leo1["pvt"],
        [1, 2] * u.min,
        propagator="numerical",
        forceenv=tell.setgravity(2, 0),
        integrator_options=options,
        output="pvt",
    )
    assert result.termination_reason == "completed"


def test_direct_numerical_stm_matches_prepared(leo1):
    initial = leo1["pvt"]
    forceenv = tell.setgravity(2, 0)
    events = {"altitude": 125 * u.km, "eclipse": [], "visibility": [], "stm": True}
    result = tell.propagate(
        initial,
        [0, 1, 2] * u.min,
        include_init=False,
        propagator="numerical",
        forceenv=forceenv,
        events=events,
        output="pvt",
    )
    assert result.derivatives.stm.shape == (3, 6, 6)
    assert np.allclose(result.derivatives.stm[0], np.eye(6), atol=1e-10)
    for i, t in enumerate([1, 2]):
        gen = tell.prepare(
            initial, t * u.min, forceenv=forceenv, propagator="numerical", events=events
        )
        assert np.allclose(
            result.derivatives.stm[i + 1], gen["final"]["stm"], rtol=1e-7, atol=1e-7
        )
    assert np.allclose(result.final_derivatives.stm, result.derivatives.stm[-1])
    scalar = tell.propagate(
        initial,
        2 * u.min,
        include_init=False,
        output="et",
        propagator="numerical",
        forceenv=forceenv,
        events=events,
    )
    assert scalar.derivatives.time.isscalar
    assert scalar.derivatives.stm.shape == (6, 6)


def test_direct_drag_parameter_jacobian_matches_prepared(leo1):
    forceenv = tell.dragforce(tell.setgravity(2, 0), "hp", [1.0, True])
    events = {"altitude": 125 * u.km, "eclipse": [], "visibility": [], "stm": True}
    result = tell.propagate(
        leo1["pvt"],
        [0, 1, 2] * u.min,
        include_init=False,
        propagator="numerical",
        forceenv=forceenv,
        events=events,
        output="pvt",
    )
    assert result.derivatives.parameter_jacobian.shape == (3, 6, 1)
    assert len(result.derivatives.parameter_names) == 1
    for i, t in enumerate([1, 2]):
        gen = tell.prepare(
            leo1["pvt"],
            t * u.min,
            forceenv=forceenv,
            propagator="numerical",
            events=events,
        )
        assert np.allclose(
            result.derivatives.parameter_jacobian[i + 1],
            gen["final"]["parameters jacobian"],
            rtol=1e-6,
            atol=1e-9,
        )


def test_direct_keplerian_stm(leo1):
    events = {"altitude": 125 * u.km, "eclipse": [], "visibility": [], "stm": True}
    result = tell.propagate(
        leo1["pvt"],
        [0, 1, 2] * u.min,
        include_init=False,
        propagator="keplerian",
        events=events,
        output="pvt",
    )
    gen = tell.prepare(leo1["pvt"], 2 * u.min, propagator="keplerian", events=events)
    assert np.allclose(result.derivatives.stm[0], np.eye(6), atol=1e-10)
    assert np.allclose(
        result.derivatives.stm[-1], gen["final"]["stm"], rtol=1e-7, atol=1e-7
    )


@pytest.mark.parametrize("kind", ["keplerian", "numerical"])
def test_direct_stm_predicts_cartesian_perturbation(leo1, kind):
    initial = leo1["pvt"]
    perturbed = tell.pvtcart(
        (initial.position_vector + [1, 0, 0] * u.m, initial.velocity_vector),
        initial.time,
    )
    options = dict(
        include_init=False,
        output="pvt",
        propagator=kind,
        forceenv=tell.setgravity(2, 0),
    )
    events = {"altitude": 125 * u.km, "eclipse": [], "visibility": [], "stm": True}
    nominal = tell.propagate(initial, 2 * u.min, events=events, **options)
    shifted = tell.propagate(perturbed, 2 * u.min, **options)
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
    assert np.allclose(delta, nominal.derivatives.stm[:, 0], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("kind", ["keplerian", "numerical"])
def test_direct_stops_at_altitude_between_samples(kind):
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
    events = {"altitude": 5000 * u.km, "eclipse": [], "visibility": []}
    result = tell.propagate(
        initial,
        [1, 4, 5] * u.hour,
        include_init=False,
        events=events,
        forceenv=tell.setgravity(2, 0),
        propagator=kind,
        output="pvt",
    )
    assert result.termination_reason == "altitude"
    assert result.states.time.size == 1
    assert result.unreached_times.size == 2
    assert result.states.time < result.final_state.time < result.unreached_times[0]
    if kind == "numerical":
        events["stm"] = True
        early = tell.propagate(
            initial,
            [4, 5] * u.hour,
            include_init=False,
            events=events,
            forceenv=tell.setgravity(2, 0),
            propagator=kind,
            output="pvt",
        )
        assert early.states is None
        assert early.derivatives is None
        assert early.unreached_times.size == 2
        assert early.final_derivatives.stm.shape == (6, 6)
        assert abs((early.initial_state.time - initial.time).to_value(u.s)) < 1e-6
        with pytest.raises(ValueError, match="no sampled states"):
            early.pvt()
        with pytest.raises(ValueError, match="no sampled states"):
            early.ephemeris()


def test_direct_eclipse_events_match_prepared(leo1):
    events = {"altitude": 125 * u.km, "eclipse": [True, True], "visibility": []}
    times = [20, 40, 60, 80, 100] * u.min
    gen = tell.prepare(
        leo1["pvt"], 100 * u.min, events=events, propagator="keplerian", output="pvt"
    )
    expected = tell.propagate(gen, times, include_init=False, output="pvt")
    result = tell.propagate(
        leo1["pvt"],
        times,
        include_init=False,
        output="pvt",
        events=events,
        propagator="keplerian",
    )
    assert result.states.aux == expected.aux
    assert result.events["sun transition"].time.size == gen["sun transition"].time.size


def test_direct_numerical_eclipse_events_match_prepared(leo1):
    events = {"altitude": 125 * u.km, "eclipse": [True, True], "visibility": []}
    forceenv = tell.setgravity(2, 0)
    times = [20, 40, 60, 80, 100] * u.min
    gen = tell.prepare(
        leo1["pvt"],
        100 * u.min,
        events=events,
        forceenv=forceenv,
        propagator="numerical",
        output="pvt",
    )
    expected = tell.propagate(gen, times, include_init=False, output="pvt")
    result = tell.propagate(
        leo1["pvt"],
        times,
        include_init=False,
        output="pvt",
        events=events,
        forceenv=forceenv,
        propagator="numerical",
    )
    assert result.states.aux == expected.aux
    difference = result.events["sun transition"].time - gen["sun transition"].time
    assert np.max(np.abs(difference.to_value(u.s))) < 0.1


def test_direct_keyword_aliases(leo1):
    result = tell.propagate(initial=leo1["pvt"], times=1 * u.min, include_init=False)
    assert result.termination_reason == "completed"
    with pytest.raises(TypeError, match="either initial or generator"):
        tell.propagate(leo1["pvt"], 1 * u.min, initial=leo1["pvt"])
    with pytest.raises(TypeError, match="either times or reltimes"):
        tell.propagate(leo1["pvt"], 1 * u.min, times=2 * u.min)


def test_direct_reference_time_and_duplicate_samples(leo1):
    initial = leo1["pvt"]
    reference = initial.time + 1 * u.min
    result = tell.propagate(
        initial,
        [1, 1, 2] * u.min,
        reftime=reference,
        include_init=False,
        output="pvt",
        propagator="numerical",
        forceenv=tell.setgravity(2, 0),
    )
    assert np.allclose(
        (result.states.time - initial.time).to_value(u.s), [120, 120, 180], atol=1e-6
    )
    assert np.allclose(
        result.states.position_vector[0].to_value(u.m),
        result.states.position_vector[1].to_value(u.m),
        atol=1e-8,
    )


def test_direct_frames(leo1):
    initial = leo1["pvt"].copy()
    initial.frame = tell.FrameDescriptor("Earth", "EME2000")
    result = tell.propagate(initial, 1 * u.min, output="pvt", include_init=False)
    assert result.frame == initial.frame
    assert result.states.frame == initial.frame
    assert result.final_state.frame == initial.frame
    initial.frame = tell.FrameDescriptor("Solar System Barycenter", "ICRF")
    with pytest.raises(ValueError, match="frame does not match"):
        tell.propagate(initial, 1 * u.min)


def test_prepared_api_remains_unchanged(leo1):
    gen = tell.prepare(leo1["pvt"], 2 * u.min, propagator="keplerian")
    old = tell.propagate(gen, 1 * u.min, False, output="pvt")
    assert isinstance(old, tell.PositionVelocityT)
    with pytest.raises(ValueError, match="construction options"):
        tell.propagate(gen, 1 * u.min, mode="direct")


@pytest.mark.parametrize("kind", ["keplerian", "numerical"])
@pytest.mark.parametrize("output", ["pvt", "et"])
def test_callback_samples_match_direct(leo1, kind, output):
    events = {
        "altitude": 125 * u.km,
        "eclipse": [True, True],
        "visibility": [],
        "stm": True,
    }
    kwargs = dict(
        propagator=kind, forceenv=tell.setgravity(2, 0), events=events, output=output
    )
    times = [20, 40, 40, 60, 80, 100] * u.min
    expected = tell.propagate(leo1["pvt"], times, **kwargs)
    received = []
    result = tell.propagate(
        leo1["pvt"],
        times,
        mode="callback",
        callback=lambda state, deriv: received.append((state, deriv)),
        **kwargs,
    )
    expected_states = expected.states if output == "pvt" else expected.states.pvt()
    assert len(received) == len(expected_states.time)
    for i, (state, deriv) in enumerate(received):
        assert isinstance(
            state, tell.PositionVelocityT if output == "pvt" else TimeSeries
        )
        pvt = state if output == "pvt" else state.pvt()[0]
        assert pvt.isscalar
        assert abs((pvt.time - expected_states.time[i]).to_value(u.s)) < 1e-6
        assert np.allclose(
            pvt.position_vector.to_value(u.m),
            expected_states.position_vector[i].to_value(u.m),
            atol=1e-5,
        )
        assert deriv.time.isscalar
        assert np.allclose(deriv.stm, expected.derivatives.stm[i], rtol=1e-9, atol=1e-9)
        if output == "pvt":
            assert state.aux["eclipse"] == expected.states.aux["eclipse"][i]
        else:
            assert state["eclipse"][0] == expected.states["eclipse"][i]
    assert result.mode == "callback"
    assert result.states is None and result.derivatives is None
    assert result.trajectory is None
    assert result.termination_reason == "completed" and result.unreached_times.size == 0
    assert np.allclose(result.final_derivatives.stm, expected.final_derivatives.stm)
    assert (
        result.events["sun transition"].time.size
        == expected.events["sun transition"].time.size
    )


def test_callback_jacobian_and_scalar_request(leo1):
    forceenv = tell.dragforce(tell.setgravity(2, 0), "hp", [1.0, True])
    events = {"altitude": 125 * u.km, "eclipse": [], "visibility": [], "stm": True}
    options = dict(
        include_init=False,
        forceenv=forceenv,
        events=events,
        propagator="numerical",
        output="pvt",
    )
    expected = tell.propagate(leo1["pvt"], 2 * u.min, **options)
    received = []
    result = tell.propagate(
        leo1["pvt"],
        2 * u.min,
        mode="callback",
        callback=lambda state, deriv: received.append((state, deriv)),
        **options,
    )
    assert len(received) == 1
    state, deriv = received[0]
    assert state.isscalar and deriv.time.isscalar
    assert deriv.parameter_jacobian.shape == (6, 1)
    assert deriv.parameter_names == expected.derivatives.parameter_names
    assert np.allclose(
        deriv.parameter_jacobian, expected.derivatives.parameter_jacobian
    )
    assert np.allclose(
        result.final_derivatives.parameter_jacobian, deriv.parameter_jacobian
    )


def test_callback_visibility_labels_and_transitions(leo1):
    station = tell.Station(
        EarthLocation.from_geodetic(0 * u.deg, 45 * u.deg), "Station"
    )
    events = {"altitude": 125 * u.km, "eclipse": [], "visibility": [station]}
    times = np.arange(1, 49) * 30 * u.min
    expected = tell.propagate(
        leo1["pvt"], times, include_init=False, output="pvt", events=events
    )
    labels = []
    result = tell.propagate(
        leo1["pvt"],
        times,
        include_init=False,
        output="pvt",
        events=events,
        mode="callback",
        callback=lambda state, deriv: labels.append(state.aux["Station visibility"]),
    )
    assert labels == list(expected.states.aux["Station visibility"])
    actual_transition = result.events["visibility"]["Station"]
    expected_transition = expected.events["visibility"]["Station"]
    assert actual_transition is not None
    assert np.allclose(
        (actual_transition.time - expected_transition.time).to_value(u.s), 0, atol=1e-6
    )


@pytest.mark.parametrize("kind", ["keplerian", "numerical"])
def test_callback_early_altitude_termination(kind):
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
    options = dict(
        events={"altitude": 5000 * u.km, "eclipse": [], "visibility": []},
        forceenv=tell.setgravity(2, 0),
        propagator=kind,
        include_init=False,
        output="pvt",
    )
    direct = tell.propagate(initial, [1, 4, 5] * u.hour, **options)
    received = []
    result = tell.propagate(
        initial,
        [1, 4, 5] * u.hour,
        mode="callback",
        callback=lambda state, deriv: received.append((state, deriv)),
        **options,
    )
    assert len(received) == 1 and received[0][1] is None
    assert result.termination_reason == "altitude"
    assert result.unreached_times.size == 2
    assert abs((result.final_state.time - direct.final_state.time).to_value(u.s)) < 1e-6
    received.clear()
    result = tell.propagate(
        initial,
        [4, 5] * u.hour,
        mode="callback",
        callback=lambda state, deriv: received.append(state),
        **options,
    )
    assert not received and result.unreached_times.size == 2


def test_callback_argument_validation_and_errors(leo1):
    initial = leo1["pvt"]
    with pytest.raises(TypeError, match="callable callback"):
        tell.propagate(initial, 1 * u.min, mode="callback")
    with pytest.raises(TypeError, match="callable callback"):
        tell.propagate(initial, 1 * u.min, mode="callback", callback=123)
    with pytest.raises(ValueError, match="only supported"):
        tell.propagate(initial, 1 * u.min, callback=lambda *_: None)
    gen = tell.prepare(initial, 2 * u.min, propagator="keplerian")
    with pytest.raises(ValueError, match="construction options"):
        tell.propagate(gen, 1 * u.min, callback=lambda *_: None)
    calls = []

    def fail(state, derivatives):
        calls.append(state.time)
        raise RuntimeError("callback failed")

    with pytest.raises(RuntimeError, match="callback failed"):
        tell.propagate(
            initial,
            [1, 2] * u.min,
            include_init=False,
            output="pvt",
            mode="callback",
            callback=fail,
        )
    assert len(calls) == 1


def test_callback_does_not_accumulate_samples_or_generate_ephemeris(leo1, monkeypatch):
    from tellurion.ork import prop

    build = prop._build_numerical
    original_convert = prop.convert._pvt

    class NoEphemeris:
        def __init__(self, wrapped):
            self.wrapped = wrapped

        def __getattr__(self, name):
            if name == "getEphemerisGenerator":
                raise AssertionError("callback mode must not generate an ephemeris")
            return getattr(self.wrapped, name)

    def build_without_ephemeris(*args):
        orbit, engine = build(*args)
        return orbit, NoEphemeris(engine)

    def no_batch_conversion(states, *args, **kwargs):
        if isinstance(states, list) and len(states) > 1:
            raise AssertionError("callback mode must not batch sample states")
        return original_convert(states, *args, **kwargs)

    monkeypatch.setattr(prop, "_build_numerical", build_without_ephemeris)
    monkeypatch.setattr(prop.convert, "_pvt", no_batch_conversion)
    count = 0

    def consume(state, deriv):
        nonlocal count
        count += 1
        assert deriv is not None

    result = tell.propagate(
        leo1["pvt"],
        np.arange(30) * u.s,
        include_init=False,
        output="et",
        mode="callback",
        callback=consume,
        propagator="numerical",
        forceenv=tell.setgravity(2, 0),
        events={"altitude": 125 * u.km, "eclipse": [], "visibility": [], "stm": True},
    )
    assert count == 30
    assert result.states is None and result.derivatives is None


def test_callback_runs_before_next_propagation(leo1, monkeypatch):
    from tellurion.ork import prop

    original = prop._build_keplerian
    counts = {"propagated": 0, "delivered": 0}

    class ObservedEngine:
        def __init__(self, wrapped):
            self.wrapped = wrapped

        def __getattr__(self, name):
            return getattr(self.wrapped, name)

        def propagate(self, target):
            assert counts["propagated"] == counts["delivered"]
            counts["propagated"] += 1
            return self.wrapped.propagate(target)

    def build(*args):
        orbit, engine = original(*args)
        return orbit, ObservedEngine(engine)

    def consume(state, deriv):
        assert counts["propagated"] == counts["delivered"] + 1
        counts["delivered"] += 1

    monkeypatch.setattr(prop, "_build_keplerian", build)
    tell.propagate(
        leo1["pvt"],
        [1, 2, 3] * u.min,
        include_init=False,
        propagator="keplerian",
        mode="callback",
        callback=consume,
    )
    assert counts == {"propagated": 3, "delivered": 3}


@pytest.mark.parametrize("mode", ["direct", "callback", "ephemeris"])
def test_include_initial_default_and_overrides(leo1, mode):
    kwargs = {"mode": mode, "propagator": "keplerian", "output": "pvt"}
    received = []
    if mode == "callback":
        kwargs["callback"] = lambda state, deriv: received.append(state.time)

    def run(times, **extra):
        received.clear()
        result = tell.propagate(leo1["pvt"], times, **kwargs, **extra)
        actual = (
            received.copy()
            if mode == "callback"
            else (
                [result.pvt().time]
                if result.pvt().isscalar
                else list(result.pvt().time)
            )
        )
        return result, np.array([(t - leo1["pvt"].time).to_value(u.s) for t in actual])

    scalar, times = run(5 * u.min)
    assert np.allclose(times, [300], atol=1e-6)
    assert scalar.initial_state.isscalar
    assert abs((scalar.initial_state.time - leo1["pvt"].time).to_value(u.s)) < 1e-6
    assert np.allclose(
        scalar.initial_state.position_vector.to_value(u.m),
        leo1["pvt"].position_vector.to_value(u.m),
        atol=1e-6,
    )
    _, times = run([5, 10] * u.min)
    assert np.allclose(times, [0, 300, 600], atol=1e-6)
    _, times = run([5 * u.min])
    assert np.allclose(times, [0, 300], atol=1e-6)
    _, times = run([5 * u.min], include_init=False)
    assert np.allclose(times, [300], atol=1e-6)
    _, times = run([0, 5] * u.min)
    assert np.allclose(times, [0, 300], atol=1e-6)
    _, times = run(5 * u.min, include_init=True)
    assert np.allclose(times, [0, 300], atol=1e-6)
    _, times = run([5, 10] * u.min, include_init=False)
    assert np.allclose(times, [300, 600], atol=1e-6)


@pytest.mark.parametrize("mode", ["direct", "ephemeris"])
@pytest.mark.parametrize("output", ["pvt", "et"])
def test_result_pvt_and_lazy_ephemeris(leo1, mode, output, monkeypatch):
    events = {
        "altitude": 125 * u.km,
        "eclipse": [True, True],
        "visibility": [],
        "stm": True,
    }
    result = tell.propagate(
        leo1["pvt"],
        [5, 10] * u.min,
        mode=mode,
        propagator="keplerian",
        events=events,
        output=output,
    )
    pvt = result.pvt()
    assert pvt.time.size == 3
    assert pvt.frame == result.frame
    assert len(pvt.aux["eclipse"]) == 3
    assert result.derivatives.stm.shape == (3, 6, 6)
    original = tell.PositionVelocityT.ephemeris
    calls = []

    def observed(self, *args, **kwargs):
        calls.append(kwargs)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(tell.PositionVelocityT, "ephemeris", observed)
    table = result.ephemeris(
        elapsed=False,
        reftime=None,
        columnnames=["pos", "vel"],
        components=True,
        pvformats=("%.3f", "%.4f"),
    )
    assert len(calls) == 1
    assert "elapsed" not in table.colnames
    assert "pos_x" in table.colnames and "vel_z" in table.colnames
    assert table["pos_x"].info.format == "%.3f"
    assert table["eclipse"].tolist() == list(pvt.aux["eclipse"])
    assert np.allclose((table.time - pvt.time).to_value(u.s), 0, atol=1e-6)
    spherical = result.ephemeris(coordinate_type="spherical", reftime=None)
    assert "rtasc" in spherical.colnames
    assert len(calls) == 2


@pytest.mark.parametrize("mode", ["direct", "ephemeris"])
@pytest.mark.parametrize("output", ["pvt", "et"])
def test_result_scalar_pvt_and_table(leo1, mode, output):
    result = tell.propagate(
        leo1["pvt"], 5 * u.min, mode=mode, propagator="keplerian", output=output
    )
    assert result.pvt().isscalar
    table = result.ephemeris()
    assert len(table) == 1
    assert abs((table.time[0] - result.pvt().time).to_value(u.s)) < 1e-6


def test_callback_has_initial_but_no_retained_samples(leo1):
    result = tell.propagate(
        leo1["pvt"], 5 * u.min, mode="callback", callback=lambda state, deriv: None
    )
    assert result.initial_state.isscalar
    with pytest.raises(ValueError, match="no sampled states"):
        result.pvt()
    with pytest.raises(ValueError, match="no sampled states"):
        result.ephemeris()


def test_initial_state_from_elements(leo1):
    result = tell.propagate(
        leo1["kep"], 5 * u.min, propagator="keplerian", output="pvt"
    )
    assert result.initial_state.isscalar
    assert abs((result.initial_state.time - leo1["pvt"].time).to_value(u.s)) < 1e-6
    assert np.allclose(
        result.initial_state.position_vector.to_value(u.m),
        leo1["pvt"].position_vector.to_value(u.m),
        atol=1e-6,
    )


def test_prepared_include_initial_default_unchanged(leo1):
    gen = tell.prepare(leo1["pvt"], 5 * u.min, propagator="keplerian")
    states = tell.propagate(gen, 5 * u.min, output="pvt")
    assert states.time.size == 2
    assert abs((states.time[0] - leo1["pvt"].time).to_value(u.s)) < 1e-6


def test_result_tables_keep_frame(leo1):
    """Propagation tables carry the frame, and rows restore it (#102)."""
    times = [10, 20] * u.min
    result = tell.propagate(leo1["kep"], times, propagator="keplerian", output="pvt")
    table = result.ephemeris()
    assert table.meta["frame"] == result.frame
    assert table[1].pvt().frame == result.frame
    table_result = tell.propagate(leo1["kep"], times, propagator="keplerian")
    assert table_result.states[1].pvt().frame == table_result.frame


def test_earth_fixed_table_row_is_not_propagated_as_inertial(leo1):
    """An Earth-fixed state taken from a table keeps its frame, so propagate
    rejects it instead of treating its coordinates as inertial (#102).
    """
    itrf = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)
    states = tell.propagate(
        leo1["kep"], [10, 20] * u.min, propagator="keplerian", output="pvt"
    ).pvt()
    row = states.transform_to(itrf).ephemeris()[1].pvt()
    assert row.frame == itrf
    with pytest.raises(ValueError, match="frame"):
        tell.propagate(row, 1 * u.min, propagator="keplerian")
    geodetic = tell.earth_fixed_to_geodetic(row)
    assert np.isfinite(geodetic["altitude"].to_value(u.km))
