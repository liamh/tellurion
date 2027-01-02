import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import EarthLocation

import tellurion as tell

pytestmark = pytest.mark.requires_orekit_data


EARTH_EME2000 = tell.FrameDescriptor("Earth", "EME2000")
SSB_ICRF = tell.FrameDescriptor("Solar System Barycenter", "ICRF")
EPOCH = tell.abstime("2025-01-01T00:00:00")
ENV = tell.ForceEnvironment(point_mass_bodies=("Sun", "Earth", "Moon"))
LEO = [5740.13268349, 3314.06715, 0.0, -2.75082684, 4.76457184, 5.50165367]


@pytest.fixture
def leo_eci():
    return tell.pvtcart(LEO, EPOCH, frame=EARTH_EME2000)


def test_generator_contents(leo_eci):
    gen = tell.prepare(leo_eci, 1 * u.hour, forceenv=ENV)
    assert gen["frame"] == SSB_ICRF
    assert len(gen["bodies"]) == 3
    assert gen["pvt0"].frame == SSB_ICRF
    assert gen["final"]["pvt"].frame == SSB_ICRF
    assert tell.timerange(gen).to_value(u.s) == pytest.approx(3600)


def test_output_frame_tags(leo_eci):
    gen = tell.prepare(leo_eci, 1 * u.hour, forceenv=ENV)
    steps = np.linspace(10 * u.minute, 60 * u.minute, 6)
    bary = tell.propagate(gen, steps, include_init=False, output="pvt")
    eci = tell.propagate(
        gen, steps, frame=EARTH_EME2000, include_init=False, output="pvt"
    )
    assert bary.frame == SSB_ICRF
    assert eci.frame == EARTH_EME2000
    assert len(bary) == len(eci) == 6


def test_gcrf_input_and_output(leo_eci):
    frame = tell.FrameDescriptor("Earth", "GCRF")
    initial = leo_eci.transform_to(frame)
    gen = tell.prepare(initial, 1 * u.hour, forceenv=ENV)
    out = tell.propagate(
        gen, [30 * u.minute], include_init=True, frame=frame, output="pvt"
    )
    assert out.frame == frame
    np.testing.assert_allclose(
        out[0].position_vector.to_value(u.m),
        initial.position_vector.to_value(u.m),
        rtol=0,
        atol=1e-2,
    )
    np.testing.assert_allclose(
        out[0].velocity_vector.to_value(u.m / u.s),
        initial.velocity_vector.to_value(u.m / u.s),
        rtol=0,
        atol=1e-5,
    )


def test_include_init_round_trips_to_input(leo_eci):
    gen = tell.prepare(leo_eci, 1 * u.hour, forceenv=ENV)
    out = tell.propagate(
        gen, [30 * u.minute], include_init=True, frame=EARTH_EME2000, output="pvt"
    )
    np.testing.assert_allclose(
        out[0].position_vector.to_value(u.km), LEO[:3], atol=1e-6
    )
    np.testing.assert_allclose(
        out[0].velocity_vector.to_value(u.km / u.s), LEO[3:], atol=1e-9
    )


def test_cislunar_matches_two_body_over_short_arc(leo_eci):
    gen = tell.prepare(leo_eci, 1 * u.hour, forceenv=ENV)
    mb = tell.propagate(
        gen, [1 * u.hour], frame=EARTH_EME2000, include_init=False, output="pvt"
    )
    kgen = tell.prepare(leo_eci, 1 * u.hour, propagator="keplerian")
    kep = tell.propagate(kgen, [1 * u.hour], output="pvt")
    final = lambda x: np.ravel(x.position_vector.to_value(u.km))[-3:]
    diff = np.linalg.norm(final(mb) - final(kep))
    assert diff < 1.0


def test_backward_propagation_returns_to_start(leo_eci):
    fwd = tell.prepare(leo_eci, 2 * u.hour, forceenv=ENV)
    end = tell.propagate(
        fwd, 2 * u.hour, frame=EARTH_EME2000, include_init=False, output="pvt"
    )
    back = tell.prepare(end, -2 * u.hour, forceenv=ENV)
    start = tell.propagate(
        back, -2 * u.hour, frame=EARTH_EME2000, include_init=False, output="pvt"
    )
    np.testing.assert_allclose(
        np.ravel(start.position_vector.to_value(u.km)), LEO[:3], atol=1e-3
    )


def test_interplanetary_heliocentric_arc():
    au = 149597870.7
    vcirc = 29.78
    pvt = tell.pvtcart([au, 0.0, 0.0, 0.0, vcirc, 0.0], EPOCH, frame=SSB_ICRF)
    gen = tell.prepare(
        pvt,
        30 * u.day,
        forceenv=tell.ForceEnvironment(point_mass_bodies=("Sun", "Jupiter")),
    )
    out = tell.propagate(gen, [30 * u.day], include_init=False, output="pvt")
    r = np.linalg.norm(out.position_vector.to_value(u.km))
    assert abs(r - au) / au < 0.05
    assert out.frame == SSB_ICRF


def test_errors(leo_eci):
    with pytest.raises(ValueError, match="Unknown celestial body"):
        tell.prepare(
            leo_eci,
            1 * u.hour,
            forceenv=tell.ForceEnvironment(point_mass_bodies=("Vulcan",)),
        )
    with pytest.raises(ValueError, match="nonempty"):
        tell.ForceEnvironment(point_mass_bodies=())
    noframe = tell.pvtcart(LEO, EPOCH)
    with pytest.raises(ValueError, match="frame descriptor"):
        tell.prepare(noframe, 1 * u.hour, forceenv=ENV)


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("output", ["pvt", "et"])
def test_one_step_modes_agree_with_prepared(leo_eci, direction, output):
    times = direction * np.array([10, 20, 30]) * u.min
    expected = tell.propagate(
        tell.prepare(leo_eci, direction * 30 * u.min, forceenv=ENV),
        times,
        include_init=False,
        output="pvt",
        frame=EARTH_EME2000,
    )
    samples = []
    for mode in ("direct", "callback", "ephemeris"):
        kwargs = (
            {
                "callback": lambda state, derivatives: samples.append(
                    (state, derivatives)
                )
            }
            if mode == "callback"
            else {}
        )
        result = tell.propagate(
            leo_eci,
            times,
            forceenv=ENV,
            mode=mode,
            output=output,
            include_init=False,
            frame=EARTH_EME2000,
            **kwargs,
        )
        assert result.propagator == "multibody"
        assert result.frame == EARTH_EME2000
        assert result.termination_reason == "completed"
        assert len(result.unreached_times) == 0
        assert result.derivatives is result.final_derivatives is None
        if mode == "callback":
            assert result.states is None
            assert len(samples) == 3
            assert all(d is None for _, d in samples)
            actual = np.array(
                [
                    (
                        s.position_vector if output == "pvt" else s["position"][0]
                    ).to_value(u.m)
                    for s, _ in samples
                ]
            )
        else:
            actual = result.pvt().position_vector.to_value(u.m)
            assert len(result.ephemeris()) == len(times)
            if output == "et":
                assert len(result.states) == len(times)
            np.testing.assert_allclose(
                result.pvt().velocity_vector.to_value(u.m / u.s),
                expected.velocity_vector.to_value(u.m / u.s),
                rtol=0,
                atol=1e-4,
            )
        np.testing.assert_allclose(
            actual, expected.position_vector.to_value(u.m), rtol=0, atol=0.1
        )
        if mode == "ephemeris":
            queried = result.trajectory.at(times[[2, 0, 2]]).states
            np.testing.assert_allclose(
                queried.position_vector.to_value(u.m),
                expected.position_vector.to_value(u.m)[[2, 0, 2]],
                rtol=0,
                atol=0.1,
            )
            table = result.trajectory.at(times[[2, 0, 2]], output="et").states
            assert len(table) == 3
            np.testing.assert_allclose(
                table["position"].to_value(u.m),
                queried.position_vector.to_value(u.m),
                atol=1e-6,
            )
            with pytest.raises(ValueError, match="bounds"):
                result.trajectory.at(direction * 31 * u.min)


def test_one_step_initial_scalar_and_zero_ephemeris(leo_eci):
    for mode in ("direct", "ephemeris"):
        result = tell.propagate(leo_eci, 0 * u.s, forceenv=ENV, mode=mode, output="pvt")
        assert result.pvt().isscalar
        assert result.initial_state.frame == SSB_ICRF
        if mode == "ephemeris":
            assert result.trajectory.at(0 * u.s).states.isscalar
            with pytest.raises(ValueError, match="bounds"):
                result.trajectory.at(1 * u.s)
    result = tell.propagate(leo_eci, [1, 2] * u.min, forceenv=ENV, output="pvt")
    assert len(result.pvt()) == 3
    with_frame = tell.propagate(
        leo_eci, 0 * u.s, forceenv=ENV, output="pvt", frame=EARTH_EME2000
    )
    np.testing.assert_allclose(
        with_frame.initial_state.velocity_vector.to_value(u.m / u.s),
        leo_eci.velocity_vector.to_value(u.m / u.s),
        rtol=0,
        atol=1e-5,
    )


@pytest.mark.parametrize(
    "events",
    [
        {"other": True},
    ],
)
def test_unsupported_multibody_events_are_rejected(leo_eci, events):
    with pytest.raises(ValueError, match="unsupported event option"):
        tell.prepare(leo_eci, 1 * u.min, forceenv=ENV, events=events)
    with pytest.raises(ValueError, match="unsupported event option"):
        tell.propagate(leo_eci, 1 * u.min, forceenv=ENV, events=events)


@pytest.mark.parametrize(
    "target",
    [
        EARTH_EME2000,
        SSB_ICRF,
        tell.FrameDescriptor("Earth", "GCRF"),
        tell.FrameDescriptor("Moon", "ICRF"),
        tell.FrameDescriptor("Moon", "OREKIT_MOON_EQUATOR", tell.FrameKind.CUSTOM),
        tell.FrameDescriptor("Moon", "IAU_MOON", tell.FrameKind.BODY_FIXED),
    ],
)
@pytest.mark.parametrize("direction", [1, -1])
def test_multibody_stm_matches_finite_differences(leo_eci, target, direction):
    base = leo_eci.transform_to(target)
    state = np.r_[
        base.position_vector.to_value(u.m), base.velocity_vector.to_value(u.m / u.s)
    ]
    steps = np.array([100.0, 100.0, 100.0, 0.1, 0.1, 0.1])
    options = tell.MultibodyIntegratorOptions(
        max_step=30 * u.s, absolute_tolerance=1e-5, relative_tolerance=1e-14
    )
    kwargs = dict(
        forceenv=ENV,
        integrator_options=options,
        output="pvt",
        frame=target,
        include_init=False,
    )
    time = direction * 15 * u.min
    nominal = tell.propagate(leo_eci, time, events={"stm": True}, **kwargs)
    numerical = np.empty((6, 6))
    for column, step in enumerate(steps):
        samples = []
        for sign in (1, -1):
            perturbed = state.copy()
            perturbed[column] += sign * step
            initial = tell.pvtcart(
                (perturbed[:3] * u.m, perturbed[3:] * u.m / u.s),
                base.time,
                frame=target,
            )
            sample = tell.propagate(initial, time, **kwargs).pvt()
            samples.append(
                np.r_[
                    sample.position_vector.to_value(u.m),
                    sample.velocity_vector.to_value(u.m / u.s),
                ]
            )
        numerical[:, column] = (samples[0] - samples[1]) / (2 * step)
    actual = nominal.derivatives.stm
    np.testing.assert_allclose(actual[:3, :3], numerical[:3, :3], rtol=0, atol=3e-6)
    np.testing.assert_allclose(actual[:3, 3:], numerical[:3, 3:], rtol=0, atol=3e-3)
    np.testing.assert_allclose(actual[3:, :3], numerical[3:, :3], rtol=0, atol=3e-9)
    np.testing.assert_allclose(actual[3:, 3:], numerical[3:, 3:], rtol=0, atol=3e-6)
    assert nominal.derivatives.frame == target
    assert nominal.derivatives.parameter_jacobian is None


def test_multibody_stm_transforms_both_endpoints(leo_eci):
    from jpype import JArray, JDouble
    from org.orekit.utils import CartesianDerivativesFilter

    from tellurion.ork import convert

    time = 20 * u.min
    options = dict(forceenv=ENV, events={"stm": True}, output="pvt")
    bary = tell.propagate(leo_eci, time, frame=SSB_ICRF, **options)
    earth = tell.propagate(leo_eci, time, frame=EARTH_EME2000, **options)
    source = tell.resolve_orekit_frame(SSB_ICRF)
    target = tell.resolve_orekit_frame(EARTH_EME2000)

    def transform_jacobian(source, target, when):
        matrix = JArray(JDouble, 2)([[0.0] * 6 for _ in range(6)])
        source.getTransformTo(target, convert._abstime_to_okad(when)).getJacobian(
            CartesianDerivativesFilter.USE_PV, matrix
        )
        return np.array(matrix)

    output_jacobian = transform_jacobian(source, target, earth.final_state.time)
    input_jacobian = transform_jacobian(target, source, leo_eci.time)
    expected = output_jacobian @ bary.derivatives.stm @ input_jacobian
    np.testing.assert_allclose(earth.derivatives.stm, expected, rtol=0, atol=1e-10)
    assert np.max(np.abs(expected - bary.derivatives.stm @ input_jacobian)) > 1e-5
    assert np.max(np.abs(expected - output_jacobian @ bary.derivatives.stm)) > 1e-5


@pytest.mark.parametrize("stm", [None, False, 0])
def test_multibody_stm_disabled(leo_eci, stm):
    result = tell.propagate(leo_eci, 1 * u.min, forceenv=ENV, events={"stm": stm})
    assert result.derivatives is result.final_derivatives is None


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("output", ["pvt", "et"])
def test_multibody_stm_modes_and_prepared(leo_eci, direction, output):
    times = direction * np.array([0, 3, 7, 7, 15]) * u.min
    kwargs = dict(
        forceenv=ENV,
        events={"stm": True},
        frame=EARTH_EME2000,
        output=output,
        include_init=False,
        integrator_options=tell.MultibodyIntegratorOptions(max_step=30 * u.s),
    )
    direct = tell.propagate(leo_eci, times, mode="direct", **kwargs)
    assert direct.derivatives.stm.shape == (5, 6, 6)
    np.testing.assert_allclose(direct.derivatives.stm[0], np.eye(6), atol=1e-12)
    assert np.all(direct.derivatives.time == direct.pvt().time)
    assert direct.derivatives.reference_time == leo_eci.time
    ephemeris = tell.propagate(leo_eci, times, mode="ephemeris", **kwargs)
    np.testing.assert_allclose(
        ephemeris.derivatives.stm, direct.derivatives.stm, rtol=1e-8, atol=1e-5
    )
    query = ephemeris.trajectory.at(times[[4, 0, 2, 4]], output=output)
    np.testing.assert_allclose(
        query.derivatives.stm,
        direct.derivatives.stm[[4, 0, 2, 4]],
        rtol=1e-8,
        atol=1e-5,
    )
    callbacks = []
    callback = tell.propagate(
        leo_eci,
        times,
        mode="callback",
        callback=lambda state, deriv: callbacks.append(deriv),
        **kwargs,
    )
    assert callback.derivatives is None
    np.testing.assert_allclose(
        np.stack([d.stm for d in callbacks]),
        direct.derivatives.stm,
        rtol=1e-8,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        callback.final_derivatives.stm, direct.derivatives.stm[-1]
    )
    prepared = tell.prepare(
        leo_eci, direction * 15 * u.min, forceenv=ENV, events={"stm": True}
    )
    bary = tell.propagate(
        leo_eci,
        direction * 15 * u.min,
        forceenv=ENV,
        events={"stm": True},
        output="pvt",
    )
    np.testing.assert_allclose(
        prepared["final"]["stm"], bary.derivatives.stm, rtol=1e-8, atol=1e-5
    )


@pytest.mark.parametrize("mode", ["direct", "callback", "ephemeris"])
def test_multibody_stm_altitude_stop(mode):
    initial = tell.pvtcart([6878, 0, 0, -1.0, 7.6, 0], EPOCH, frame=EARTH_EME2000)
    kwargs = (
        {"callback": lambda state, derivatives: pytest.fail("unexpected sample")}
        if mode == "callback"
        else {}
    )
    result = tell.propagate(
        initial,
        [5, 10] * u.min,
        forceenv=ENV,
        events={"altitude": 400 * u.km, "stm": True},
        include_init=False,
        mode=mode,
        output="pvt",
        frame=EARTH_EME2000,
        **kwargs,
    )
    assert result.termination_reason == "reentry"
    assert result.states is result.derivatives is None
    assert result.final_derivatives.time == result.final_state.time
    fixed_time = tell.propagate(
        initial,
        result.final_state.time,
        forceenv=ENV,
        events={"stm": True},
        output="pvt",
        frame=EARTH_EME2000,
    )
    np.testing.assert_allclose(
        result.final_derivatives.stm, fixed_time.derivatives.stm, rtol=1e-7, atol=1e-5
    )
    if mode == "ephemeris":
        np.testing.assert_allclose(
            result.trajectory.at(result.final_state.time).derivatives.stm,
            result.final_derivatives.stm,
            rtol=1e-9,
            atol=1e-6,
        )


def test_multibody_stm_zero_duration(leo_eci):
    for mode in ("direct", "ephemeris"):
        result = tell.propagate(
            leo_eci,
            0 * u.s,
            forceenv=ENV,
            events={"stm": True},
            mode=mode,
            output="pvt",
            frame=EARTH_EME2000,
        )
        np.testing.assert_allclose(result.derivatives.stm, np.eye(6), atol=1e-12)
        np.testing.assert_allclose(result.final_derivatives.stm, np.eye(6), atol=1e-12)
        if mode == "ephemeris":
            np.testing.assert_allclose(
                result.trajectory.at(0 * u.s).derivatives.stm, np.eye(6), atol=1e-12
            )
    prepared = tell.prepare(leo_eci, 0 * u.s, forceenv=ENV, events={"stm": True})
    np.testing.assert_array_equal(prepared["final"]["stm"], np.eye(6))


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("mode", ["direct", "callback", "ephemeris"])
def test_multibody_events_match_prepared_and_sample_labels(leo_eci, direction, mode):
    station = tell.Station(
        EarthLocation.from_geodetic((-60 if direction == 1 else 0) * u.deg, 30 * u.deg),
        "Station",
    )
    events = {"eclipse": [True, True], "visibility": [station]}
    times = direction * np.arange(1, 13) * 10 * u.min
    gen = tell.prepare(
        leo_eci, direction * 2 * u.hour, forceenv=ENV, events=events, output="pvt"
    )
    prepared = tell.propagate(
        gen, times, include_init=False, output="pvt", frame=EARTH_EME2000
    )
    callbacks = []
    kwargs = (
        {"callback": lambda state, deriv: callbacks.append(state)}
        if mode == "callback"
        else {}
    )
    result = tell.propagate(
        leo_eci,
        times,
        forceenv=ENV,
        events=events,
        mode=mode,
        include_init=False,
        output="pvt",
        frame=EARTH_EME2000,
        **kwargs,
    )
    assert result.termination_reason == "completed"
    assert "eclipse" in prepared.aux and "Station visibility" in prepared.aux
    samples = callbacks if mode == "callback" else list(result.pvt())
    assert [s.aux["eclipse"] for s in samples] == list(prepared.aux["eclipse"])
    assert [s.aux["Station visibility"] for s in samples] == list(
        prepared.aux["Station visibility"]
    )
    for key in ("sun transition",):
        assert gen[key] is not None
        assert result.events[key].frame == EARTH_EME2000
        assert gen[key].frame == SSB_ICRF
        assert result.events[key].aux == gen[key].aux
        np.testing.assert_allclose(
            (result.events[key].time - gen[key].time).to_value(u.s), 0, atol=0.01
        )
        converted = gen[key].transform_to(EARTH_EME2000)
        np.testing.assert_allclose(
            result.events[key].position_vector.to_value(u.m),
            converted.position_vector.to_value(u.m),
            rtol=0,
            atol=20,
        )
    assert result.events["visibility"]["Station"] is not None
    assert (
        result.events["visibility"]["Station"].aux == gen["visibility"]["Station"].aux
    )
    np.testing.assert_allclose(
        (
            result.events["visibility"]["Station"].time
            - gen["visibility"]["Station"].time
        ).to_value(u.s),
        0,
        atol=0.01,
    )
    if mode == "ephemeris":
        query = result.trajectory.at(times[[3, 0, 3]]).states
        assert list(query.aux["eclipse"]) == [
            samples[i].aux["eclipse"] for i in [3, 0, 3]
        ]
        for transition, label in (
            (result.events["sun transition"], "eclipse"),
            (result.events["visibility"]["Station"], "Station visibility"),
        ):
            for time, expected in zip(
                transition.time, transition.aux[label], strict=True
            ):
                before = result.trajectory.at(time - 3 * u.s).states.aux[label]
                after = result.trajectory.at(time + 3 * u.s).states.aux[label]
                assert before + after == expected


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("mode", ["direct", "callback", "ephemeris"])
def test_multibody_altitude_stop_and_bounds(direction, mode):
    initial = tell.pvtcart(
        [6878, 0, 0, -direction * 1.0, 7.6, 0], EPOCH, frame=EARTH_EME2000
    )
    events = {"altitude": 400 * u.km}
    times = direction * np.array([0, 1, 4, 8]) * u.min
    callbacks = []
    kwargs = (
        {"callback": lambda state, deriv: callbacks.append(state)}
        if mode == "callback"
        else {}
    )
    result = tell.propagate(
        initial,
        times,
        forceenv=ENV,
        events=events,
        mode=mode,
        output="pvt",
        frame=EARTH_EME2000,
        **kwargs,
    )
    assert result.termination_reason == "reentry"
    assert len(result.unreached_times) > 0
    stop_time = (result.final_state.time - EPOCH).to_value(u.s)
    assert 0 < direction * stop_time < 8 * 60
    from tellurion.ork import force

    radius = force._resolve_environment(force.deffe).earth_radius.to_value(u.m)
    assert np.linalg.norm(
        result.final_state.position_vector.to_value(u.m)
    ) - radius == pytest.approx(400000, abs=20)
    gen = tell.prepare(
        initial, direction * 8 * u.min, forceenv=ENV, events=events, output="pvt"
    )
    assert (gen["final"]["pvt"].time - result.final_state.time).to_value(
        u.s
    ) == pytest.approx(0, abs=0.01)
    with pytest.raises(ValueError, match="bounds"):
        tell.propagate(gen, direction * 8 * u.min, include_init=False, output="pvt")
    if mode == "callback":
        assert len(callbacks) == len(times) - len(result.unreached_times)
    else:
        assert len(result.pvt()) == len(times) - len(result.unreached_times)
    if mode == "ephemeris":
        np.testing.assert_allclose(
            result.trajectory.at(
                result.final_state.time
            ).states.position_vector.to_value(u.m),
            result.final_state.position_vector.to_value(u.m),
            atol=0.1,
        )
        with pytest.raises(ValueError, match="bounds"):
            result.trajectory.at(direction * 8 * u.min)


@pytest.mark.parametrize("model", ["iers2010", "wgs84"])
@pytest.mark.parametrize("propagator", ["keplerian", "multibody"])
def test_altitude_stop_uses_selected_ellipsoid(model, propagator):
    from org.hipparchus.geometry.euclidean.threed import Vector3D
    from org.orekit.bodies import GeodeticPoint
    from org.orekit.frames import FramesFactory
    from org.orekit.utils import TimeStampedPVCoordinates

    from tellurion.ork import convert, force

    earth_env = tell.ForceEnvironment(earth_model=model)
    env = (
        tell.ForceEnvironment(
            point_mass_bodies=("Sun", "Earth", "Moon"), earth_model=model
        )
        if propagator == "multibody"
        else earth_env
    )
    earth = force._resolve_environment(earth_env).earth
    date = convert._abstime_to_okad(EPOCH)
    start = earth.transform(GeodeticPoint(np.deg2rad(70), 0.0, 500000.0))
    velocity = Vector3D(
        -1000 * np.cos(np.deg2rad(70)), 0, -1000 * np.sin(np.deg2rad(70))
    )
    body_pv = TimeStampedPVCoordinates(date, start, velocity)
    inertial = earth.getBodyFrame().getTransformTo(FramesFactory.getEME2000(), date)
    initial = convert._pvt(inertial.transformPVCoordinates(body_pv))
    initial.frame = EARTH_EME2000
    events = {"altitude": 400 * u.km, "eclipse": [], "visibility": []}
    kwargs = {"frame": EARTH_EME2000} if propagator == "multibody" else {}
    result = tell.propagate(
        initial,
        10 * u.min,
        propagator=propagator,
        forceenv=env,
        events=events,
        output="pvt",
        **kwargs,
    )
    assert result.termination_reason == "reentry"
    stop = convert._tspvc(result.final_state)
    position = stop.getPosition()
    point = earth.transform(position, FramesFactory.getEME2000(), stop.getDate())
    assert point.getAltitude() == pytest.approx(400000, abs=0.1)
    # A spherical detector differs by kilometers at this latitude.
    assert abs(position.getNorm() - earth.getEquatorialRadius() - 400000) > 10000


@pytest.mark.parametrize("model", ["iers2010", "wgs84"])
def test_geodetic_location_visibility_on_both_propagators(leo_eci, model):
    station = tell.Station(tell.lla(30 * u.deg, -60 * u.deg, 300 * u.m), "Station")
    events = {"altitude": 125 * u.km, "eclipse": [], "visibility": [station]}
    results = []
    for kind in ("keplerian", "multibody"):
        env = tell.ForceEnvironment(
            point_mass_bodies=("Sun", "Earth", "Moon") if kind == "multibody" else None,
            earth_model=model,
        )
        results.append(
            tell.propagate(
                leo_eci,
                2 * u.hour,
                propagator=kind,
                forceenv=env,
                events=events,
                output="pvt",
            )
        )
    earth, mb = (result.events["visibility"]["Station"] for result in results)
    assert earth.aux == mb.aux
    np.testing.assert_allclose((earth.time - mb.time).to_value(u.s), 0, atol=0.2)


def test_multibody_event_validation(leo_eci):
    for events in (
        {"eclipse": [True]},
        {"altitude": 1 * u.s},
        {"altitude": -1 * u.km},
        {"visibility": [{"name": "missing"}]},
    ):
        with pytest.raises(ValueError):
            tell.propagate(leo_eci, 1 * u.min, forceenv=ENV, events=events)
    with pytest.raises(ValueError, match="below"):
        tell.propagate(
            leo_eci, 1 * u.min, forceenv=ENV, events={"altitude": 1000 * u.km}
        )


def test_multibody_events_match_keplerian_short_arc(leo_eci):
    station = tell.Station(
        EarthLocation.from_geodetic(-60 * u.deg, 30 * u.deg), "Station"
    )
    events = {"altitude": 125 * u.km, "eclipse": [True, True], "visibility": [station]}
    multibody = tell.propagate(
        leo_eci, 2 * u.hour, forceenv=ENV, events=events, mode="ephemeris", output="pvt"
    )
    keplerian = tell.propagate(
        leo_eci,
        2 * u.hour,
        propagator="keplerian",
        events=events,
        mode="ephemeris",
        output="pvt",
    )
    for key in ("sun transition", "visibility"):
        actual = multibody.events[key]
        expected = keplerian.events[key]
        if key == "visibility":
            actual, expected = actual["Station"], expected["Station"]
        assert actual.aux == expected.aux
        np.testing.assert_allclose(
            (actual.time - expected.time).to_value(u.s), 0, rtol=0, atol=0.2
        )


def test_multibody_disabled_events_and_no_reached_samples(leo_eci):
    disabled = {"altitude": False, "eclipse": None, "visibility": None, "stm": False}
    result = tell.propagate(leo_eci, 1 * u.min, forceenv=ENV, events=disabled)
    assert result.events == {}
    initial = tell.pvtcart([6878, 0, 0, -1.0, 7.6, 0], EPOCH, frame=EARTH_EME2000)
    for mode in ("direct", "callback", "ephemeris"):
        samples = []
        kwargs = (
            {"callback": lambda s, d: samples.append(s)} if mode == "callback" else {}
        )
        result = tell.propagate(
            initial,
            [5, 10] * u.min,
            forceenv=ENV,
            events={"altitude": 400 * u.km},
            mode=mode,
            include_init=False,
            output="et",
            **kwargs,
        )
        assert result.states is None
        assert len(result.unreached_times) == 2
        assert result.termination_reason == "reentry"
        assert samples == []
        if mode == "ephemeris":
            assert (
                result.trajectory.at(result.final_state.time, output="et").states
                is not None
            )


@pytest.mark.parametrize("direction", [1, -1])
def test_multibody_event_table_output(leo_eci, direction):
    result = tell.propagate(
        leo_eci,
        direction * np.array([30, 60, 90, 120]) * u.min,
        forceenv=ENV,
        events={"eclipse": [True, True]},
        mode="ephemeris",
        output="et",
        frame=EARTH_EME2000,
    )
    assert "eclipse" in result.states.colnames
    assert len(result.events["sun transition"]) > 0
    assert "eclipse" in result.events["sun transition"].colnames
    assert (
        "eclipse"
        in result.trajectory.at(direction * 30 * u.min, output="et").states.colnames
    )


def test_multibody_callback_event_table_labels(leo_eci):
    events = {"eclipse": [True, True]}
    times = np.array([10, 30, 60]) * u.min
    expected = tell.propagate(
        leo_eci, times, forceenv=ENV, events=events, output="et", include_init=False
    )
    samples = []
    result = tell.propagate(
        leo_eci,
        times,
        forceenv=ENV,
        events=events,
        mode="callback",
        output="et",
        include_init=False,
        callback=lambda state, derivatives: samples.append(state),
    )
    assert result.states is None
    assert [sample["eclipse"][0] for sample in samples] == list(
        expected.states["eclipse"]
    )


@pytest.mark.parametrize("output", ["pvt", "et"])
def test_multibody_single_transition(leo_eci, output):
    station = tell.Station(
        EarthLocation.from_geodetic(-60 * u.deg, 30 * u.deg), "Station"
    )
    for events, duration, key in (
        ({"eclipse": [True, False]}, 36 * u.min, "sun transition"),
        ({"visibility": [station]}, 101 * u.min, "visibility"),
    ):
        result = tell.propagate(
            leo_eci, duration, forceenv=ENV, events=events, output=output
        )
        gen = tell.prepare(
            leo_eci, duration, forceenv=ENV, events=events, output=output
        )
        one_step, two_step = result.events[key], gen[key]
        if key == "visibility":
            one_step, two_step = one_step["Station"], two_step["Station"]
        assert len(one_step) == len(two_step) == 1


@pytest.mark.parametrize("output", ["pvt", "et"])
def test_single_transition_for_earth_propagator(leo_eci, output):
    events = {"altitude": 125 * u.km, "eclipse": [True, False], "visibility": []}
    result = tell.propagate(
        leo_eci, 36 * u.min, propagator="keplerian", events=events, output=output
    )
    assert len(result.events["sun transition"]) == 1


def test_multibody_configuration_validation(leo_eci):
    with pytest.raises(ValueError, match="duplicates"):
        tell.ForceEnvironment(point_mass_bodies=("Moon", "moon"))
    with (
        pytest.warns(DeprecationWarning, match="reading a ForceEnvironment"),
        pytest.raises(ValueError, match="legacy dictionaries"),
    ):
        dict(ENV)
    with pytest.raises(ValueError, match="harmonics or drag"):
        tell.ForceEnvironment(gravity_degree=2, point_mass_bodies=("Earth",))
    with pytest.raises(ValueError, match="harmonics or drag"):
        tell.ForceEnvironment(drag=tell.DragOptions(), point_mass_bodies=("Earth",))
    with pytest.raises(ValueError, match="require the multibody"):
        tell.propagate(leo_eci, 1 * u.min, forceenv=ENV, propagator="keplerian")
    with pytest.raises(ValueError, match="point_mass_bodies"):
        tell.propagate(leo_eci, 1 * u.min, propagator="multibody")
    with pytest.raises(ValueError, match="monotonic"):
        tell.propagate(leo_eci, [-1, 1] * u.min, forceenv=ENV)
    with pytest.raises(TypeError, match="MultibodyIntegratorOptions"):
        tell.prepare(
            leo_eci,
            1 * u.min,
            forceenv=ENV,
            integrator_options=tell.IntegratorOptions(),
        )
    with pytest.raises(ValueError, match="osculating"):
        tell.propagate(leo_eci, 1 * u.min, forceenv=ENV, state_type="mean")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_step": 0 * u.s},
        {"min_step": 2 * u.s, "max_step": 1 * u.s},
        {"max_step": 1 * u.m},
        {"absolute_tolerance": np.inf},
        {"relative_tolerance": 0},
    ],
)
def test_invalid_multibody_integrator_options(kwargs):
    with pytest.raises(ValueError):
        tell.MultibodyIntegratorOptions(**kwargs)


def test_multibody_options_and_time_validation(leo_eci):
    options = tell.MultibodyIntegratorOptions(max_step=30 * u.s)
    gen = tell.prepare(leo_eci, 2 * u.min, forceenv=ENV, integrator_options=options)
    assert gen["integrator_options"] == options
    with pytest.raises(ValueError, match="bounds"):
        tell.propagate(gen, 3 * u.min, include_init=False)
    result = tell.propagate(
        leo_eci, 2 * u.min, forceenv=ENV, mode="ephemeris", integrator_options=options
    )
    for bad in ([], [[0, 1]] * u.min):
        with pytest.raises(ValueError):
            result.trajectory.at(bad)
    with pytest.raises(ValueError, match="output"):
        result.trajectory.at(1 * u.min, output="invalid")


def test_direct_and_callback_do_not_generate_ephemeris(leo_eci, monkeypatch):
    from tellurion.ork import multibody

    build = multibody._build

    class NoEphemeris:
        def __init__(self, engine):
            self.engine = engine

        def getEphemerisGenerator(self):
            raise AssertionError("direct and callback must not create an ephemeris")

        def __getattr__(self, name):
            return getattr(self.engine, name)

    def wrapped(*args):
        engine, state = build(*args)
        return NoEphemeris(engine), state

    monkeypatch.setattr(multibody, "_build", wrapped)
    tell.propagate(leo_eci, [1, 2] * u.min, forceenv=ENV, mode="direct")
    tell.propagate(
        leo_eci,
        [1, 2] * u.min,
        forceenv=ENV,
        mode="callback",
        callback=lambda state, derivatives: None,
    )


def test_multibody_prepared_legacy_defaults_and_no_old_api(leo_eci):
    gen = tell.prepare(leo_eci, 60, forceenv=ENV, propagator="multibody")
    assert len(tell.propagate(gen, 30 * u.s)) == 2
    assert not hasattr(tell, "mbprepare")
    assert not hasattr(tell, "mbpropagate")
