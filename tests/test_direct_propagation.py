"""Short-arc tests for direct one-step propagation."""

import astropy.units as u
from astropy.timeseries import TimeSeries
import numpy as np
import pytest

import tellurion as tell


@pytest.mark.parametrize("kind", ["keplerian", "numerical"])
@pytest.mark.parametrize("output", ["pvt", "et"])
def test_direct_matches_prepared_samples(leo1, kind, output):
    initial = leo1["pvt"]
    forceenv = tell.setgravity(2, 0)
    times = [2, 5, 10] * u.min
    expected_gen = tell.prepare(initial, 10*u.min, forceenv=forceenv,
                                propagator=kind)
    expected = tell.propagate(expected_gen, times, include_init=False, output="pvt")
    result = tell.propagate(initial, times, include_init=False, output=output,
                            forceenv=forceenv, propagator=kind, mode="direct")
    actual = result.states if output == "pvt" else result.states.pvt()
    assert isinstance(result, tell.PropagationResult)
    assert isinstance(result.states, tell.PositionVelocityT if output == "pvt" else TimeSeries)
    assert np.max(np.abs((actual.position_vector - expected.position_vector).to_value(u.m))) < 0.02
    assert np.max(np.abs((actual.velocity_vector - expected.velocity_vector).to_value(u.m/u.s))) < 1e-4
    assert result.termination_reason == "completed"
    assert result.unreached_times.size == 0
    assert result.ephemeris is None
    assert result.propagator == kind
    assert abs((result.final_state.time - expected.time[-1]).to_value(u.s)) < 1e-6


def test_scalar_absolute_and_initial_samples(leo1):
    initial = leo1["pvt"]
    when = initial.time + 5*u.min
    result = tell.propagate(initial, when, include_init=False, output="pvt")
    assert result.states.isscalar
    assert abs((result.states.time - when).to_value(u.s)) < 1e-6
    with_init = tell.propagate(initial, [0, 5]*u.min, output="pvt")
    assert len(with_init.states.time) == 2
    assert abs((with_init.states.time[0] - initial.time).to_value(u.s)) < 1e-6
    table = tell.propagate(initial, when, include_init=False, output="et").states
    assert len(table) == 1
    mixed = tell.propagate(initial, [1*u.min, 120*u.s], include_init=False,
                           output="pvt")
    assert mixed.states.time.size == 2


@pytest.mark.parametrize("times", [[], [-1, 1]*u.s, [2, 1]*u.s,
                                   [[1, 2]]*u.s])
def test_invalid_times_rejected(leo1, times):
    with pytest.raises(ValueError):
        tell.propagate(leo1["pvt"], times)


def test_unsupported_direct_options_rejected(leo1):
    initial = leo1["pvt"]
    with pytest.raises(ValueError, match="only mode"):
        tell.propagate(initial, 1*u.min, mode="ephemeris")
    with pytest.raises(ValueError, match="does not yet support"):
        tell.propagate(initial, 1*u.min, propagator="dsst")
    with pytest.raises(ValueError, match="osculating"):
        tell.propagate(initial, 1*u.min, state_type="mean")
    with pytest.raises(ValueError, match="not supported"):
        tell.propagate(initial, 1*u.min, propagator="keplerian",
                       integrator_options=tell.IntegratorOptions())
    with pytest.raises(ValueError, match="output"):
        tell.propagate(initial, 1*u.min, output="invalid")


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
    options = tell.IntegratorOptions(max_step=300*u.s)
    result = tell.propagate(leo1["pvt"], [1, 2]*u.min, propagator="numerical",
                            forceenv=tell.setgravity(2, 0),
                            integrator_options=options, output="pvt")
    assert result.termination_reason == "completed"


def test_direct_numerical_stm_matches_prepared(leo1):
    initial = leo1["pvt"]
    forceenv = tell.setgravity(2, 0)
    events = {"altitude": 125*u.km, "eclipse": [], "visibility": [], "stm": True}
    result = tell.propagate(initial, [0, 1, 2]*u.min, include_init=False,
                            propagator="numerical", forceenv=forceenv,
                            events=events, output="pvt")
    assert result.derivatives.stm.shape == (3, 6, 6)
    assert np.allclose(result.derivatives.stm[0], np.eye(6), atol=1e-10)
    for i, t in enumerate([1, 2]):
        gen = tell.prepare(initial, t*u.min, forceenv=forceenv,
                           propagator="numerical", events=events)
        assert np.allclose(result.derivatives.stm[i+1], gen["final"]["stm"],
                           rtol=1e-7, atol=1e-7)
    assert np.allclose(result.final_derivatives.stm, result.derivatives.stm[-1])
    scalar = tell.propagate(initial, 2*u.min, include_init=False, output="et",
                            propagator="numerical", forceenv=forceenv, events=events)
    assert scalar.derivatives.time.isscalar
    assert scalar.derivatives.stm.shape == (6, 6)


def test_direct_drag_parameter_jacobian_matches_prepared(leo1):
    forceenv = tell.dragforce(tell.setgravity(2, 0), "hp", [1.0, True])
    events = {"altitude": 125*u.km, "eclipse": [], "visibility": [], "stm": True}
    result = tell.propagate(leo1["pvt"], [0, 1, 2]*u.min, include_init=False,
                            propagator="numerical", forceenv=forceenv,
                            events=events, output="pvt")
    assert result.derivatives.parameter_jacobian.shape == (3, 6, 1)
    assert len(result.derivatives.parameter_names) == 1
    for i, t in enumerate([1, 2]):
        gen = tell.prepare(leo1["pvt"], t*u.min, forceenv=forceenv,
                           propagator="numerical", events=events)
        assert np.allclose(result.derivatives.parameter_jacobian[i+1],
                           gen["final"]["parameters jacobian"], rtol=1e-6, atol=1e-9)


def test_direct_keplerian_stm(leo1):
    events = {"altitude": 125*u.km, "eclipse": [], "visibility": [], "stm": True}
    result = tell.propagate(leo1["pvt"], [0, 1, 2]*u.min, include_init=False,
                            propagator="keplerian", events=events, output="pvt")
    gen = tell.prepare(leo1["pvt"], 2*u.min, propagator="keplerian", events=events)
    assert np.allclose(result.derivatives.stm[0], np.eye(6), atol=1e-10)
    assert np.allclose(result.derivatives.stm[-1], gen["final"]["stm"],
                       rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("kind", ["keplerian", "numerical"])
def test_direct_stm_predicts_cartesian_perturbation(leo1, kind):
    initial = leo1["pvt"]
    perturbed = tell.pvtcart((initial.position_vector + [1, 0, 0]*u.m,
                              initial.velocity_vector), initial.time)
    options = dict(include_init=False, output="pvt", propagator=kind,
                   forceenv=tell.setgravity(2, 0))
    events = {"altitude": 125*u.km, "eclipse": [], "visibility": [], "stm": True}
    nominal = tell.propagate(initial, 2*u.min, events=events, **options)
    shifted = tell.propagate(perturbed, 2*u.min, **options)
    delta = np.concatenate([
        (shifted.final_state.position_vector - nominal.final_state.position_vector).to_value(u.m),
        (shifted.final_state.velocity_vector - nominal.final_state.velocity_vector).to_value(u.m/u.s),
    ])
    assert np.allclose(delta, nominal.derivatives.stm[:, 0], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("kind", ["keplerian", "numerical"])
def test_direct_stops_at_altitude_between_samples(kind):
    initial = tell.kepler(
        tell.allplane({"altper": 160*u.km, "altapo": 20250*u.km,
                       "inc": 28.5*u.deg, "argper": 0*u.deg,
                       "raan": 0*u.deg, "ma": 180*u.deg}),
        tell.abstime("2026-01-01 08:05:00"),
    ).pvt()
    events = {"altitude": 5000*u.km, "eclipse": [], "visibility": []}
    result = tell.propagate(initial, [1, 4, 5]*u.hour, include_init=False,
                            events=events, forceenv=tell.setgravity(2, 0),
                            propagator=kind, output="pvt")
    assert result.termination_reason == "altitude"
    assert result.states.time.size == 1
    assert result.unreached_times.size == 2
    assert result.states.time < result.final_state.time < result.unreached_times[0]
    if kind == "numerical":
        events["stm"] = True
        early = tell.propagate(initial, [4, 5]*u.hour, include_init=False,
                               events=events, forceenv=tell.setgravity(2, 0),
                               propagator=kind, output="pvt")
        assert early.states is None
        assert early.derivatives is None
        assert early.unreached_times.size == 2
        assert early.final_derivatives.stm.shape == (6, 6)


def test_direct_eclipse_events_match_prepared(leo1):
    events = {"altitude": 125*u.km, "eclipse": [True, True], "visibility": []}
    times = [20, 40, 60, 80, 100]*u.min
    gen = tell.prepare(leo1["pvt"], 100*u.min, events=events, propagator="keplerian",
                       output="pvt")
    expected = tell.propagate(gen, times, include_init=False, output="pvt")
    result = tell.propagate(leo1["pvt"], times, include_init=False, output="pvt",
                            events=events, propagator="keplerian")
    assert result.states.aux == expected.aux
    assert result.events["sun transition"].time.size == gen["sun transition"].time.size


def test_direct_numerical_eclipse_events_match_prepared(leo1):
    events = {"altitude": 125*u.km, "eclipse": [True, True], "visibility": []}
    forceenv = tell.setgravity(2, 0)
    times = [20, 40, 60, 80, 100]*u.min
    gen = tell.prepare(leo1["pvt"], 100*u.min, events=events,
                       forceenv=forceenv, propagator="numerical", output="pvt")
    expected = tell.propagate(gen, times, include_init=False, output="pvt")
    result = tell.propagate(leo1["pvt"], times, include_init=False, output="pvt",
                            events=events, forceenv=forceenv, propagator="numerical")
    assert result.states.aux == expected.aux
    difference = result.events["sun transition"].time - gen["sun transition"].time
    assert np.max(np.abs(difference.to_value(u.s))) < 0.1


def test_direct_keyword_aliases(leo1):
    result = tell.propagate(initial=leo1["pvt"], times=1*u.min, include_init=False)
    assert result.termination_reason == "completed"
    with pytest.raises(TypeError, match="either initial or generator"):
        tell.propagate(leo1["pvt"], 1*u.min, initial=leo1["pvt"])
    with pytest.raises(TypeError, match="either times or reltimes"):
        tell.propagate(leo1["pvt"], 1*u.min, times=2*u.min)


def test_direct_reference_time_and_duplicate_samples(leo1):
    initial = leo1["pvt"]
    reference = initial.time + 1*u.min
    result = tell.propagate(initial, [1, 1, 2]*u.min, reftime=reference,
                            include_init=False, output="pvt",
                            propagator="numerical", forceenv=tell.setgravity(2, 0))
    assert np.allclose((result.states.time - initial.time).to_value(u.s), [120, 120, 180],
                       atol=1e-6)
    assert np.allclose(result.states.position_vector[0].to_value(u.m),
                       result.states.position_vector[1].to_value(u.m), atol=1e-8)


def test_direct_frames(leo1):
    initial = leo1["pvt"].copy()
    initial.frame = tell.FrameDescriptor("Earth", "EME2000")
    result = tell.propagate(initial, 1*u.min, output="pvt", include_init=False)
    assert result.frame == initial.frame
    assert result.states.frame == initial.frame
    assert result.final_state.frame == initial.frame
    initial.frame = tell.FrameDescriptor("Solar System Barycenter", "ICRF")
    with pytest.raises(ValueError, match="frame does not match"):
        tell.propagate(initial, 1*u.min)


def test_prepared_api_remains_unchanged(leo1):
    gen = tell.prepare(leo1["pvt"], 2*u.min, propagator="keplerian")
    old = tell.propagate(gen, 1*u.min, False, output="pvt")
    assert isinstance(old, tell.PositionVelocityT)
    with pytest.raises(ValueError, match="construction options"):
        tell.propagate(gen, 1*u.min, mode="direct")
