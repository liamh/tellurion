# test_prop.py
"""Propagation tests using shared orbit fixtures."""

import contextlib
import warnings

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell

# test_prop.py
"""Propagation tests using shared orbit fixtures."""


@pytest.mark.propagation_fast
@pytest.mark.parametrize(
    "propagator,state_type",
    [
        ("sgp4", "mean"),
        ("numerical", "mean"),
        ("keplerian", "mean"),
        ("dsst", "invalid"),
    ],
)
def test_unsupported_state_type(propagator, state_type):
    with pytest.raises(ValueError, match="state"):
        tell.prepare(None, 1 * u.hour, propagator=propagator, state_type=state_type)


@pytest.mark.propagation_fast
def test_sgp4_explicit_osculating():
    tle = (
        "1 25544U 98067A   24306.50000000  .00001234  00000-0  23456-4 0  9991",
        "2 25544  51.6436 150.1234 0001234  90.1234 270.0123 15.49567890123456",
    )
    initial = tell.MeanElementSetT(
        {}, tell.abstime("2024-11-01T12:00:00"), tle, "SGP4", {}
    )
    default = tell.prepare(initial, 10 * u.min)
    explicit = tell.prepare(initial, 10 * u.min, state_type="osculating")
    assert default["state_type"] == explicit["state_type"] == "osculating"
    assert (
        np.linalg.norm(
            (
                default["final"]["pvt"].position_vector
                - explicit["final"]["pvt"].position_vector
            ).to_value(u.m)
        )
        < 1e-6
    )


@pytest.mark.propagation_fast
@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_step": 0 * u.s},
        {"max_step": np.inf * u.s},
        {"initial_step": 2 * u.km},
        {"position_tolerance": -1 * u.m},
        {"position_tolerance": [1, 2] * u.m},
        {"min_step": 70 * u.s, "initial_step": 60 * u.s},
        {"min_step": 2 * u.hour, "max_step": 1 * u.hour},
        {"mean_conversion_tolerance": np.nan},
        {"mean_conversion_max_iterations": 0},
        {"mean_conversion_max_iterations": True},
        {"mean_conversion_damping": 0},
        {"mean_conversion_damping": 1.5},
        {"mean_conversion_damping": np.nan},
        {"mean_conversion_damping": True},
    ],
)
def test_invalid_integrator_options(kwargs):
    with pytest.raises(ValueError):
        tell.IntegratorOptions(**kwargs)


@pytest.mark.propagation_fast
def test_integrator_options_copy_and_convert_units():
    step = 0.5 * u.min
    options = tell.IntegratorOptions(initial_step=step)
    step[...] = 1 * u.min
    assert options.initial_step.to_value(u.s) == 30
    with pytest.raises(ValueError, match="read-only"):
        options.initial_step[...] = 1 * u.s


@pytest.mark.propagation_fast
@pytest.mark.parametrize(
    "propagator,kwargs",
    [
        ("keplerian", {}),
        ("numerical", {"mean_conversion_tolerance": 1e-4}),
        ("dsst", {"mean_conversion_max_iterations": 20}),
        ("numerical", {"mean_conversion_damping": 0.5}),
        ("brouwer-lyddane", {"max_step": 500 * u.s}),
    ],
)
def test_integrator_options_reject_unused_controls(propagator, kwargs):
    with pytest.raises(ValueError, match="not supported"):
        tell.prepare(
            None,
            1 * u.hour,
            propagator=propagator,
            integrator_options=tell.IntegratorOptions(**kwargs),
        )


@pytest.mark.propagation_fast
@pytest.mark.parametrize(
    "kind", ["numerical", "dsst", "brouwer-lyddane", "keplerian", "sgp4"]
)
def test_propagator_construction_does_not_run(kind, leo1, ell2, monkeypatch):
    from org.orekit.propagation import PropagationType

    from tellurion.ork import dsst, prop

    def forbidden(*args, **kwargs):
        raise AssertionError("construction must not propagate")

    class NoPropagation:
        def __init__(self, wrapped):
            self.wrapped = wrapped

        def __getattr__(self, name):
            if name in ("propagate", "getPVCoordinates"):
                return forbidden
            return getattr(self.wrapped, name)

    forceenv = tell.setgravity(2, 0)
    options = tell.IntegratorOptions()
    initial = leo1["pvt"]
    if kind == "numerical":
        real = prop.NumericalPropagator

        class NumericalSpy:
            tolerances = staticmethod(real.tolerances)

            def __new__(cls, integrator):
                return NoPropagation(real(integrator))

        monkeypatch.setattr(prop, "NumericalPropagator", NumericalSpy)
        orbit, propagator = prop._build_numerical(initial, forceenv, options)
    elif kind == "dsst":
        real = dsst.DSSTPropagator
        monkeypatch.setattr(
            dsst, "DSSTPropagator", lambda *args: NoPropagation(real(*args))
        )
        orbit, propagator = dsst._build_dsst(
            initial, forceenv, options, PropagationType.OSCULATING
        )
    elif kind == "brouwer-lyddane":
        real = prop.BrouwerLyddanePropagator

        class BLSpy:
            computeMeanOrbit = staticmethod(real.computeMeanOrbit)

            def __new__(cls, *args):
                return NoPropagation(real(*args))

        monkeypatch.setattr(prop, "BrouwerLyddanePropagator", BLSpy)
        orbit, propagator = prop._build_brouwer_lyddane(
            ell2["pvt"], tell.setgravity(5, 0), options
        )
    elif kind == "keplerian":
        real = prop.KeplerianPropagator
        monkeypatch.setattr(
            prop, "KeplerianPropagator", lambda *args: NoPropagation(real(*args))
        )
        orbit, propagator = prop._build_keplerian(initial, forceenv)
    else:
        real = prop.TLEPropagator

        class SGP4Spy:
            @staticmethod
            def selectExtrapolator(tle):
                return NoPropagation(real.selectExtrapolator(tle))

        monkeypatch.setattr(prop, "TLEPropagator", SGP4Spy)
        tle = [
            "1 25544U 98067A   24306.50000000  .00001234  00000-0  23456-4 0  9991",
            "2 25544  51.6436 150.1234 0001234  90.1234 270.0123 15.49567890123456",
        ]
        mean = tell.MeanElementSetT(
            {}, tell.abstime("2024-11-01T12:00:00"), tle, "SGP4", {}
        )
        orbit, propagator = prop._build_sgp4(mean)
    assert orbit.getDate().equals(propagator.getInitialState().getDate())


@pytest.mark.propagation_fast
@pytest.mark.parametrize("kind", ["numerical", "dsst"])
def test_custom_integrator_controls_are_used(kind, leo1, monkeypatch):
    from org.orekit.orbits import OrbitType

    from tellurion.ork import prop

    real_integrator = prop.DormandPrince853Integrator
    real_numerical = prop.NumericalPropagator
    real_dsst = prop.DSSTPropagator
    seen = []

    def make_integrator(min_step, max_step, abs_tol, rel_tol):
        seen.append((min_step, max_step))
        return real_integrator(min_step, max_step, abs_tol, rel_tol)

    class NumericalSpy:
        def __new__(cls, *args):
            return real_numerical(*args)

        @staticmethod
        def tolerances(position, orbit, orbit_type):
            # Tolerances for the Cartesian state that is integrated, not
            # for the type of the initial orbit (#59)
            assert orbit_type == OrbitType.CARTESIAN
            seen.append(position)
            return real_numerical.tolerances(position, orbit, orbit_type)

    class DSSTSpy:
        @staticmethod
        def tolerances(position, orbit):
            seen.append(position)
            return real_dsst.tolerances(position, orbit)

    monkeypatch.setattr(prop, "DormandPrince853Integrator", make_integrator)
    monkeypatch.setattr(prop, "NumericalPropagator", NumericalSpy)
    monkeypatch.setattr(prop, "DSSTPropagator", DSSTSpy)
    options = tell.IntegratorOptions(
        min_step=2 * u.s,
        max_step=120 * u.s,
        initial_step=30 * u.s,
        position_tolerance=2 * u.m,
    )
    gen = tell.prepare(
        leo1["pvt"],
        2 * u.min,
        forceenv=tell.setgravity(2, 0),
        propagator=kind,
        integrator_options=options,
    )
    assert gen["integrator_options"] is options
    # DSST mean output creates both an osculating and a mean integrator.
    assert seen == [2.0, (2.0, 120.0)] * (2 if kind == "dsst" else 1)


@pytest.mark.propagation_fast
def test_initial_step_is_configured(leo1, monkeypatch):
    from tellurion.ork import prop

    class IntegratorSpy:
        def setInitialStepSize(self, step):
            self.initial_step = step

    integrator = IntegratorSpy()
    monkeypatch.setattr(prop, "DormandPrince853Integrator", lambda *args: integrator)
    orbit = prop._convert_to_orbit(leo1["pvt"], tell.setgravity(2, 0))
    result = prop._build_integrator(
        orbit, tell.IntegratorOptions(initial_step=25 * u.s)
    )
    assert result.initial_step == 25


@pytest.mark.propagation_fast
@pytest.mark.parametrize(
    ("kind", "kwargs", "expected"),
    [
        # Each propagator's defaults (#119)
        ("numerical", {}, (0.001, 1000.0, 60.0)),
        ("dsst", {}, (0.001, 86400.0, 3600.0)),
        # A set step is kept; an unset initial step is brought within the
        # minimum and maximum
        ("dsst", {"max_step": 300 * u.s}, (0.001, 300.0, 300.0)),
        ("numerical", {"min_step": 70 * u.s}, (70.0, 1000.0, 70.0)),
        ("dsst", {"initial_step": 10 * u.min}, (0.001, 86400.0, 600.0)),
    ],
)
def test_step_defaults_depend_on_the_propagator(
    leo1, monkeypatch, kind, kwargs, expected
):
    from tellurion.ork import prop

    seen = []

    class IntegratorSpy:
        def __init__(self, min_step, max_step, *tolerances):
            seen.extend([min_step, max_step])

        def setInitialStepSize(self, step):
            seen.append(step)

    monkeypatch.setattr(prop, "DormandPrince853Integrator", IntegratorSpy)
    orbit = prop._convert_to_orbit(leo1["pvt"], tell.setgravity(2, 0))
    prop._build_integrator(orbit, tell.IntegratorOptions(**kwargs), kind)
    assert tuple(seen) == pytest.approx(expected)


def test_min_step_above_a_default_max_step_is_rejected():
    options = tell.IntegratorOptions(min_step=2 * u.day)
    with pytest.raises(ValueError, match="min_step must not exceed max_step, 1000 s"):
        options._steps_for("numerical")


@pytest.mark.propagation_fast
def test_configure_events_and_stm_without_propagating(leo1):
    from tellurion.ork import prop

    forceenv = tell.setgravity(2, 0)
    _, propagator = prop._build_numerical(
        leo1["pvt"], forceenv, tell.IntegratorOptions()
    )

    detectors = []

    class NoPropagation:
        def __getattr__(self, name):
            if name == "propagate":
                raise AssertionError("configuration must not propagate")
            return getattr(propagator, name)

        def addEventDetector(self, detector):
            detectors.append(detector)
            propagator.addEventDetector(detector)

    events = {"altitude": 125 * u.km, "eclipse": [], "visibility": [], "stm": True}
    _, harvester, _ = prop._configure_propagation(events, NoPropagation(), forceenv)
    assert harvester is not None
    assert len(detectors) == 1


@pytest.mark.propagation_fast
def test_numerical_final_stm_and_parameter_jacobian(leo1):
    forceenv = tell.dragforce(tell.setgravity(2, 0), "hp", [1.0, True])
    events = {"altitude": 125 * u.km, "eclipse": [], "visibility": [], "stm": True}
    gen = tell.prepare(
        leo1["pvt"], 2 * u.min, events=events, forceenv=forceenv, propagator="numerical"
    )
    stm = gen["final"]["stm"]
    jacobian = gen["final"]["parameters jacobian"]
    assert stm.shape == (6, 6)
    assert jacobian.shape == (6, 1)
    assert np.isfinite(stm).all()
    assert np.isfinite(jacobian).all()


@pytest.mark.propagation_fast
def test_custom_brouwer_lyddane_mean_conversion_controls(ell2, monkeypatch):
    from tellurion.ork import prop

    real = prop.BrouwerLyddanePropagator
    seen, built = [], []

    def controls(converter):
        return (
            converter.getThreshold(),
            converter.getMaxIterations(),
            converter.getDamping(),
        )

    class BLSpy:
        def __new__(cls, *args):
            built.append(controls(args[-1]))
            return real(*args)

        @staticmethod
        def computeMeanOrbit(*args):
            seen.append(controls(args[-1]))
            return real.computeMeanOrbit(*args)

    monkeypatch.setattr(prop, "BrouwerLyddanePropagator", BLSpy)
    options = tell.IntegratorOptions(
        mean_conversion_tolerance=1e-6,
        mean_conversion_max_iterations=400,
        mean_conversion_damping=0.75,
    )
    gen = tell.prepare(
        ell2["pvt"],
        10 * u.min,
        forceenv=tell.setgravity(5, 0),
        propagator="brouwer-lyddane",
        state_type="mean",
        integrator_options=options,
    )
    tell.propagate(gen, 5 * u.min, include_init=False, output="pvt")
    # The initial osculating-to-mean conversion happens in the constructor
    assert built == [(1e-6, 400, 0.75)]
    assert len(seen) >= 2
    assert all(values == (1e-6, 400, 0.75) for values in seen)


@pytest.mark.propagation_fast
@pytest.mark.parametrize("kind", ["numerical", "dsst", "brouwer-lyddane"])
def test_default_options_preserve_results(kind, leo1, ell2):
    initial = ell2["pvt"] if kind == "brouwer-lyddane" else leo1["pvt"]
    forceenv = tell.setgravity(5 if kind == "brouwer-lyddane" else 2, 0)
    args = {"forceenv": forceenv, "propagator": kind}
    implicit = tell.prepare(initial, 10 * u.min, **args)
    explicit = tell.prepare(
        initial, 10 * u.min, integrator_options=tell.IntegratorOptions(), **args
    )
    a = tell.propagate(implicit, 5 * u.min, include_init=False, output="pvt")
    b = tell.propagate(explicit, 5 * u.min, include_init=False, output="pvt")
    assert np.linalg.norm((a.position_vector - b.position_vector).to_value(u.m)) < 1e-6
    assert (
        np.linalg.norm((a.velocity_vector - b.velocity_vector).to_value(u.m / u.s))
        < 1e-9
    )


class TestKeplerianPropagator:
    """Test Keplerian (two-body) propagator on various orbits."""

    def test_keplerian_leo1_pvt(self, leo1):
        """Propagate LEO circular orbit (PVT)."""
        initstate = leo1["pvt"]
        proptime = 1.0 * u.day

        gen = tell.prepare(initstate, proptime, propagator="keplerian")
        result = tell.propagate(gen, [0.5 * u.day])
        assert result is not None

    def test_keplerian_leo1_kep(self, leo1):
        """Propagate LEO circular orbit (Keplerian elements)."""
        initstate = leo1["kep"]
        proptime = 1.0 * u.day

        gen = tell.prepare(initstate, proptime, propagator="keplerian")
        result = tell.propagate(gen, [0.5 * u.day])
        assert result is not None

    def test_keplerian_all_orbits_pvt(self, all_orbits):
        """Keplerian propagator should work on all orbit types (PVT)."""
        proptime = 2.0 * u.day

        for orbit in all_orbits:
            initstate = orbit["pvt"]
            gen = tell.prepare(initstate, proptime, propagator="keplerian")
            result = tell.propagate(gen, [1.0 * u.day])
            assert result is not None

    def test_keplerian_all_orbits_kep(self, all_orbits):
        """Keplerian propagator should work on all orbit types (Keplerian elements)."""
        proptime = 2.0 * u.day

        for orbit in all_orbits:
            initstate = orbit["kep"]
            gen = tell.prepare(initstate, proptime, propagator="keplerian")
            result = tell.propagate(gen, [1.0 * u.day])
            assert result is not None


class TestBrouwerLyddanePropagator:
    """Test Brouwer-Lyddane (J2-J5 perturbations) propagator."""

    @pytest.mark.propagation_fast
    def test_state_type_and_initial_state(self, ell2):
        from org.orekit.propagation.analytical import BrouwerLyddanePropagator

        from tellurion.ork import convert, force

        forceenv = tell.setgravity(5, 0)
        assert isinstance(forceenv, tell.ForceEnvironment)
        assert (forceenv.gravity_degree, forceenv.gravity_order) == (5, 0)
        gens = {
            kind: tell.prepare(
                ell2["pvt"],
                30 * u.min,
                forceenv=forceenv,
                propagator="brouwer-lyddane",
                state_type=kind,
            )
            for kind in ("osculating", "mean")
        }
        initial = tell.propagate(
            gens["osculating"], 0 * u.s, include_init=False, output="pvt"
        )
        # The default conversion tolerance, 1e-10, reproduces the initial
        # state to about a millimeter (#72)
        assert (
            np.linalg.norm(
                (initial.position_vector - ell2["pvt"].position_vector).to_value(u.m)
            )
            < 0.01
        )

        date = gens["mean"]["epoch"].shiftedBy(600.0)
        physical = gens["mean"]["osculating propfn"](date)
        provider = force._resolve_environment(forceenv).gravity_unnormalized
        expected = BrouwerLyddanePropagator.computeMeanOrbit(
            physical.getOrbit(), provider, provider.onDate(date), 0.0, 1e-10, 500
        )
        actual = gens["mean"]["propfn"](date)
        assert (
            actual.getPVCoordinates()
            .getPosition()
            .distance(expected.getPVCoordinates().getPosition())
            < 1e-6
        )
        assert (
            actual.getPVCoordinates()
            .getPosition()
            .distance(physical.getPVCoordinates().getPosition())
            > 1.0
        )
        assert (
            np.linalg.norm(
                (
                    gens["mean"]["final"]["pvt"].position_vector
                    - convert._pvt(gens["mean"]["final"]["state"]).position_vector
                ).to_value(u.m)
            )
            < 1e-6
        )

    def test_mean_output_uses_osculating_event_states(self, ell2, monkeypatch):
        from tellurion.ork.event import prop as event

        gen = tell.prepare(
            ell2["pvt"],
            30 * u.min,
            forceenv=tell.setgravity(5, 0),
            propagator="brouwer-lyddane",
            state_type="mean",
        )
        captured = []
        original = event._evstates

        def capture(generator, states):
            captured.extend(states if isinstance(states, list) else [states])
            return original(generator, states)

        monkeypatch.setattr(event, "_evstates", capture)
        tell.propagate(gen, 10 * u.min, include_init=False, output="pvt")
        date = gen["epoch"].shiftedBy(600)
        assert (
            captured[0]
            .getPosition()
            .distance(gen["osculating propfn"](date).getPosition())
            < 1e-6
        )
        assert captured[0].getPosition().distance(gen["propfn"](date).getPosition()) > 1

    def test_bl_ell2_from_kep(self, ell2):
        """Propagate moderately elliptical orbit (Keplerian elements)."""
        initstate = ell2["kep"]
        proptime = 7.0 * u.day
        forceenv = tell.setgravity(5, 0)

        gen = tell.prepare(
            initstate, proptime, forceenv=forceenv, propagator="brouwer-lyddane"
        )
        result = tell.propagate(gen, [3.0 * u.day])
        assert result is not None

    def test_bl_ell2_from_pvt(self, ell2):
        """Propagate moderately elliptical orbit (PVT)."""
        initstate = ell2["pvt"]
        proptime = 7.0 * u.day
        forceenv = tell.setgravity(5, 0)

        gen = tell.prepare(
            initstate, proptime, forceenv=forceenv, propagator="brouwer-lyddane"
        )
        result = tell.propagate(gen, [3.0 * u.day])
        assert result is not None

    def test_bl_leo1_from_kep(self, leo1):
        """Propagate circular orbit (Keplerian elements)."""
        initstate = leo1["kep"]
        proptime = 7.0 * u.day
        forceenv = tell.setgravity(5, 0)

        gen = tell.prepare(
            initstate, proptime, forceenv=forceenv, propagator="brouwer-lyddane"
        )
        result = tell.propagate(gen, [3.0 * u.day])
        assert result is not None

    def test_bl_leo1_from_pvt(self, leo1):
        """Propagate circular orbit (PVT)."""
        initstate = leo1["pvt"]
        proptime = 7.0 * u.day
        forceenv = tell.setgravity(5, 0)

        gen = tell.prepare(
            initstate, proptime, forceenv=forceenv, propagator="brouwer-lyddane"
        )
        result = tell.propagate(gen, [3.0 * u.day])
        assert result is not None

    # Converges only with damping; see the near-circular orbit notes in
    # tests/test_bl_mean_conversion.py.
    def test_bl_leo2_from_kep(self, leo2):
        """Propagate moderately elliptical orbit (Keplerian elements)."""
        initstate = leo2["kep"]
        proptime = 7.0 * u.day
        forceenv = tell.setgravity(5, 0)

        gen = tell.prepare(
            initstate, proptime, forceenv=forceenv, propagator="brouwer-lyddane"
        )
        result = tell.propagate(gen, [3.0 * u.day])
        assert result is not None

    def test_bl_leo2_from_pvt(self, leo2):
        """Propagate moderately elliptical orbit (PVT)."""
        initstate = leo2["pvt"]
        proptime = 7.0 * u.day
        forceenv = tell.setgravity(5, 0)

        gen = tell.prepare(
            initstate, proptime, forceenv=forceenv, propagator="brouwer-lyddane"
        )
        result = tell.propagate(gen, [3.0 * u.day])
        assert result is not None

    def test_bl_ell1_from_kep(self, ell1):
        """Propagate highly elliptical orbit (Keplerian elements)."""
        initstate = ell1["kep"]
        proptime = 5.0 * u.day
        forceenv = tell.setgravity(5, 0)

        gen = tell.prepare(
            initstate, proptime, forceenv=forceenv, propagator="brouwer-lyddane"
        )
        result = tell.propagate(gen, [2.0 * u.day])
        assert result is not None

    def test_bl_ell1_from_pvt(self, ell1):
        """Propagate highly elliptical orbit (PVT)."""
        initstate = ell1["pvt"]
        proptime = 5.0 * u.day
        forceenv = tell.setgravity(5, 0)

        gen = tell.prepare(
            initstate, proptime, forceenv=forceenv, propagator="brouwer-lyddane"
        )
        result = tell.propagate(gen, [2.0 * u.day])
        assert result is not None

    def test_bl_vang1_from_kep(self, vang1):
        """Propagate Vanguard orbit (Keplerian elements)."""
        initstate = vang1["kep"]
        proptime = 5.0 * u.day
        forceenv = tell.setgravity(5, 0)

        gen = tell.prepare(
            initstate, proptime, forceenv=forceenv, propagator="brouwer-lyddane"
        )
        result = tell.propagate(gen, [2.0 * u.day])
        assert result is not None

    def test_bl_vang1_from_pvt(self, vang1):
        """Propagate Vanguard orbit (PVT)."""
        initstate = vang1["pvt"]
        proptime = 5.0 * u.day
        forceenv = tell.setgravity(5, 0)

        gen = tell.prepare(
            initstate, proptime, forceenv=forceenv, propagator="brouwer-lyddane"
        )
        result = tell.propagate(gen, [2.0 * u.day])
        assert result is not None

    def test_bl_vs_keplerian_ell2_kep(self, ell2):
        """Brouwer-Lyddane differs from Keplerian (Keplerian elements)."""
        initstate = ell2["kep"]
        proptime = 10.0 * u.day
        forceenv = tell.setgravity(5, 0)

        gen_kep = tell.prepare(initstate, proptime, propagator="keplerian")
        gen_bl = tell.prepare(
            initstate, proptime, forceenv=forceenv, propagator="brouwer-lyddane"
        )

        times = [5.0 * u.day]
        result_kep = tell.propagate(gen_kep, times, output="pvt")
        result_bl = tell.propagate(gen_bl, times, output="pvt")

        # Results should differ due to J2-J5 perturbations
        assert not np.allclose(
            result_kep.cartesian["position"].value,
            result_bl.cartesian["position"].value,
        )

    def test_bl_vs_keplerian_ell2_pvt(self, ell2):
        """Brouwer-Lyddane differs from Keplerian (PVT)."""
        initstate = ell2["pvt"]
        proptime = 10.0 * u.day
        forceenv = tell.setgravity(5, 0)

        gen_kep = tell.prepare(initstate, proptime, propagator="keplerian")
        gen_bl = tell.prepare(
            initstate, proptime, forceenv=forceenv, propagator="brouwer-lyddane"
        )

        times = [5.0 * u.day]
        result_kep = tell.propagate(gen_kep, times, output="pvt")
        result_bl = tell.propagate(gen_bl, times, output="pvt")

        # Results should differ due to J2-J5 perturbations
        assert not np.allclose(
            result_kep.cartesian["position"].value,
            result_bl.cartesian["position"].value,
        )


class TestNumericalPropagator:
    """Test numerical integration propagator."""

    def test_numerical_leo1_pvt(self, leo1):
        """Propagate LEO orbit with full gravity model (PVT)."""
        initstate = leo1["pvt"]
        proptime = 5.0 * u.day
        forceenv = tell.setgravity(20, 20)

        gen = tell.prepare(
            initstate, proptime, forceenv=forceenv, propagator="numerical"
        )
        result = tell.propagate(gen, [2.0 * u.day])
        assert result is not None

    def test_numerical_leo1_kep(self, leo1):
        """Propagate LEO orbit with full gravity model (Keplerian elements)."""
        initstate = leo1["kep"]
        proptime = 5.0 * u.day
        forceenv = tell.setgravity(20, 20)

        gen = tell.prepare(
            initstate, proptime, forceenv=forceenv, propagator="numerical"
        )
        result = tell.propagate(gen, [2.0 * u.day])
        assert result is not None

    def test_numerical_leo1_circular(self, leo1):
        """Propagate LEO orbit with circular elements (non-singular)."""
        initstate = leo1["pvt"].circular()
        proptime = 5.0 * u.day
        forceenv = tell.setgravity(20, 20)

        gen = tell.prepare(
            initstate, proptime, forceenv=forceenv, propagator="numerical"
        )
        result = tell.propagate(gen, [2.0 * u.day])
        assert result is not None

    def test_numerical_leo2_kep(self, leo2):
        """Propagate moderately elliptical orbit (Keplerian elements)."""
        initstate = leo2["kep"]
        proptime = 7.0 * u.day
        forceenv = tell.setgravity(5, 0)

        gen = tell.prepare(
            initstate, proptime, forceenv=forceenv, propagator="numerical"
        )
        result = tell.propagate(gen, [3.0 * u.day])
        assert result is not None

    def test_numerical_leo2_pvt(self, leo2):
        """Propagate moderately elliptical orbit (PVT)."""
        initstate = leo2["pvt"]
        proptime = 7.0 * u.day
        forceenv = tell.setgravity(5, 0)

        gen = tell.prepare(
            initstate, proptime, forceenv=forceenv, propagator="numerical"
        )
        result = tell.propagate(gen, [3.0 * u.day])
        assert result is not None

    def test_numerical_ell2_pvt(self, ell2):
        """Propagate elliptical orbit with full gravity model (PVT)."""
        initstate = ell2["pvt"]
        proptime = 7.0 * u.day
        forceenv = tell.setgravity(20, 20)

        gen = tell.prepare(
            initstate, proptime, forceenv=forceenv, propagator="numerical"
        )
        result = tell.propagate(gen, [3.0 * u.day])
        assert result is not None

    def test_numerical_ell2_kep(self, ell2):
        """Propagate elliptical orbit with full gravity model (Keplerian elements)."""
        initstate = ell2["kep"]
        proptime = 7.0 * u.day
        forceenv = tell.setgravity(20, 20)

        gen = tell.prepare(
            initstate, proptime, forceenv=forceenv, propagator="numerical"
        )
        result = tell.propagate(gen, [3.0 * u.day])
        assert result is not None

    def test_numerical_geo1_pvt(self, geo1):
        """Propagate GEO orbit with full gravity model (PVT)."""
        initstate = geo1["pvt"]
        proptime = 7.0 * u.day
        forceenv = tell.setgravity(20, 20)

        gen = tell.prepare(
            initstate, proptime, forceenv=forceenv, propagator="numerical"
        )
        result = tell.propagate(gen, [3.0 * u.day])
        assert result is not None

    def test_numerical_geo1_kep(self, geo1):
        """Propagate GEO orbit with full gravity model (Keplerian elements)."""
        initstate = geo1["kep"]
        proptime = 7.0 * u.day
        forceenv = tell.setgravity(20, 20)

        gen = tell.prepare(
            initstate, proptime, forceenv=forceenv, propagator="numerical"
        )
        result = tell.propagate(gen, [3.0 * u.day])
        assert result is not None

    def test_numerical_geo1_circular(self, geo1):
        """Propagate GEO orbit with circular elements."""
        initstate = geo1["pvt"].circular()
        proptime = 7.0 * u.day
        forceenv = tell.setgravity(20, 20)

        gen = tell.prepare(
            initstate, proptime, forceenv=forceenv, propagator="numerical"
        )
        result = tell.propagate(gen, [3.0 * u.day])
        assert result is not None

    def test_numerical_geo1_equinoctial(self, geo1):
        """Propagate GEO orbit with equinoctial elements (handles equatorial)."""
        initstate = geo1["pvt"].equinoctial()
        proptime = 7.0 * u.day
        forceenv = tell.setgravity(20, 20)

        gen = tell.prepare(
            initstate, proptime, forceenv=forceenv, propagator="numerical"
        )
        result = tell.propagate(gen, [3.0 * u.day])
        assert result is not None

    def test_numerical_vs_keplerian(self, leo1):
        """Numerical should differ from Keplerian due to higher-order gravity."""
        initstate = leo1["pvt"]
        proptime = 5.0 * u.day

        gen_kep = tell.prepare(initstate, proptime, propagator="keplerian")
        gen_num = tell.prepare(
            initstate,
            proptime,
            forceenv=tell.setgravity(20, 20),
            propagator="numerical",
        )

        times = [2.0 * u.day]
        result_kep = tell.propagate(gen_kep, times, output="pvt")
        result_num = tell.propagate(gen_num, times, output="pvt")

        # Results should differ due to higher-order gravity terms
        assert not np.allclose(
            result_kep.cartesian["position"].value,
            result_num.cartesian["position"].value,
        )


class TestEclipseDetection:
    """Test eclipse detection with various propagators."""

    def test_keplerian_leo1_eclipse(self, leo1):
        """Keplerian propagator with eclipse detection (LEO)."""
        initstate = leo1["pvt"]
        proptime = 8.0 * u.hour
        events = {"altitude": 125.0 * u.km, "eclipse": [True, True], "visibility": []}

        gen = tell.prepare(initstate, proptime, events=events, propagator="keplerian")

        # Check that sun transitions were recorded
        assert "sun transition" in gen
        sun_trans = gen["sun transition"]
        assert len(sun_trans) > 0, "Should detect eclipse transitions in LEO"

        # Propagate and verify ephemeris has sunlight status
        result = tell.propagate(
            gen, np.linspace(1.0 * u.hour, 6.0 * u.hour, 16), output="pvt"
        )
        assert result is not None
        assert (
            "eclipse" in result.aux
            and isinstance(result.aux["eclipse"], np.ndarray)
            and len(result.aux["eclipse"]) == 17
        )

    def test_keplerian_vang1_eclipse(self, vang1):
        """Keplerian propagator with eclipse detection (Vanguard)."""
        initstate = vang1["pvt"]
        proptime = 24.0 * u.hour
        events = {"altitude": 125.0 * u.km, "eclipse": [True, True], "visibility": []}

        gen = tell.prepare(initstate, proptime, events=events, propagator="keplerian")

        # Vanguard has high eccentricity, may have fewer eclipse events
        assert "sun transition" in gen
        result = tell.propagate(
            gen, np.linspace(4.0 * u.hour, 20.0 * u.hour, 16), output="pvt"
        )
        assert result is not None
        assert (
            "eclipse" in result.aux
            and isinstance(result.aux["eclipse"], np.ndarray)
            and len(result.aux["eclipse"]) == 17
        )

    def test_bl_leo1_eclipse(self, leo1):
        """Brouwer-Lyddane propagator with eclipse detection (LEO)."""
        initstate = leo1["pvt"]
        proptime = 8.0 * u.hour
        events = {"altitude": 125.0 * u.km, "eclipse": [True, True], "visibility": []}
        forceenv = tell.setgravity(5, 0)

        gen = tell.prepare(
            initstate,
            proptime,
            events=events,
            forceenv=forceenv,
            propagator="brouwer-lyddane",
        )

        assert "sun transition" in gen
        sun_trans = gen["sun transition"]
        assert len(sun_trans) > 0, "Should detect eclipse transitions in LEO"

        result = tell.propagate(
            gen, np.linspace(1.0 * u.hour, 6.0 * u.hour, 16), output="pvt"
        )
        assert result is not None
        assert (
            "eclipse" in result.aux
            and isinstance(result.aux["eclipse"], np.ndarray)
            and len(result.aux["eclipse"]) == 17
        )

    def test_bl_vang1_eclipse(self, vang1):
        """Brouwer-Lyddane propagator with eclipse detection (Vanguard)."""
        initstate = vang1["pvt"]
        proptime = 24.0 * u.hour
        events = {"altitude": 125.0 * u.km, "eclipse": [True, True], "visibility": []}
        forceenv = tell.setgravity(5, 0)

        gen = tell.prepare(
            initstate,
            proptime,
            events=events,
            forceenv=forceenv,
            propagator="brouwer-lyddane",
        )

        assert "sun transition" in gen
        result = tell.propagate(
            gen, np.linspace(4.0 * u.hour, 20.0 * u.hour, 16), output="pvt"
        )
        assert result is not None
        assert (
            "eclipse" in result.aux
            and isinstance(result.aux["eclipse"], np.ndarray)
            and len(result.aux["eclipse"]) == 17
        )

    def test_numerical_leo1_eclipse(self, leo1):
        """Numerical propagator with eclipse detection (LEO)."""
        initstate = leo1["pvt"]
        proptime = 8.0 * u.hour
        events = {"altitude": 125.0 * u.km, "eclipse": [True, True], "visibility": []}
        forceenv = tell.setgravity(20, 20)

        gen = tell.prepare(
            initstate,
            proptime,
            events=events,
            forceenv=forceenv,
            propagator="numerical",
        )

        assert "sun transition" in gen
        sun_trans = gen["sun transition"]
        assert len(sun_trans) > 0, "Should detect eclipse transitions in LEO"

        result = tell.propagate(
            gen, np.linspace(1.0 * u.hour, 6.0 * u.hour, 16), output="pvt"
        )
        assert result is not None
        assert (
            "eclipse" in result.aux
            and isinstance(result.aux["eclipse"], np.ndarray)
            and len(result.aux["eclipse"]) == 17
        )

    def test_numerical_ell2_eclipse(self, ell2):
        """Numerical propagator with eclipse detection (elliptical)."""
        initstate = ell2["pvt"]
        proptime = 24.0 * u.hour
        events = {"altitude": 125.0 * u.km, "eclipse": [True, True], "visibility": []}
        forceenv = tell.setgravity(20, 20)

        gen = tell.prepare(
            initstate,
            proptime,
            events=events,
            forceenv=forceenv,
            propagator="numerical",
        )

        assert "sun transition" in gen
        result = tell.propagate(
            gen, np.linspace(4.0 * u.hour, 20.0 * u.hour, 16), output="pvt"
        )
        assert result is not None
        assert (
            "eclipse" in result.aux
            and isinstance(result.aux["eclipse"], np.ndarray)
            and len(result.aux["eclipse"]) == 17
        )

    def test_eclipse_sunlight_values(self, leo1):
        """Verify eclipse events produce expected sunlight status values."""
        initstate = leo1["pvt"]
        proptime = 8.0 * u.hour
        events = {"altitude": 125.0 * u.km, "eclipse": [True, True], "visibility": []}

        gen = tell.prepare(initstate, proptime, events=events, propagator="keplerian")
        result = tell.propagate(
            gen, np.linspace(1.0 * u.hour, 6.0 * u.hour, 16), output="pvt"
        )

        # Sunlight status should be one of: 'u' (umbra), 'p' (penumbra), 's' (full sun)
        assert "eclipse" in result.aux and isinstance(result.aux["eclipse"], np.ndarray)

        # Extract distinct non-space characters
        sunlight_statuses = set(result.aux["eclipse"])
        valid_statuses = {"u", "p", "s"}

        assert sunlight_statuses.issubset(valid_statuses), (
            f"Unexpected sunlight statuses: {sunlight_statuses - valid_statuses}"
        )


class TestDSSTPropagator:
    """Test DSST (Draper Semi-analytical Satellite Theory) propagator."""

    @pytest.mark.propagation_fast
    def test_mean_early_stop_matches_osculating(self):
        from tellurion.ork import convert

        descending = tell.kepler(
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
        proptime = 4 * u.hour
        events = {"altitude": 5000 * u.km, "eclipse": [], "visibility": []}
        gens = {
            kind: tell.prepare(
                descending,
                proptime,
                events=events,
                forceenv=tell.setgravity(2, 0),
                propagator="dsst",
                state_type=kind,
            )
            for kind in ("mean", "osculating")
        }

        mean_final = gens["mean"]["final"]["state"]
        osculating_final = gens["osculating"]["final"]["state"]
        assert mean_final.getDate().equals(osculating_final.getDate())
        assert gens["mean"]["mindate"].equals(gens["mean"]["epoch"])
        assert gens["mean"]["maxdate"].equals(mean_final.getDate())
        assert gens["osculating"]["maxdate"].equals(osculating_final.getDate())

        mean_pvt = gens["mean"]["final"]["pvt"]
        assert (
            np.linalg.norm(
                (
                    mean_pvt.position_vector - convert._pvt(mean_final).position_vector
                ).to_value(u.m)
            )
            < 1e-6
        )
        assert mean_final.getDate().durationFrom(gens["mean"]["epoch"]) < (
            proptime.to_value(u.s)
        )

    @pytest.mark.propagation_fast
    def test_state_types_and_physical_events(self, leo1, monkeypatch):
        from tellurion.ork.event import prop as event

        forceenv = tell.setgravity(2, 0)
        events = {"altitude": 125 * u.km, "eclipse": [True, True], "visibility": []}
        mean = tell.prepare(
            leo1["pvt"],
            100 * u.min,
            events=events,
            forceenv=forceenv,
            propagator="dsst",
            state_type="mean",
        )
        osc = tell.prepare(
            leo1["pvt"],
            100 * u.min,
            events=events,
            forceenv=forceenv,
            propagator="dsst",
            state_type="osculating",
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", FutureWarning)
            default = tell.prepare(
                leo1["pvt"],
                100 * u.min,
                events=events,
                forceenv=forceenv,
                propagator="dsst",
            )
        assert not any(
            isinstance(w.message, FutureWarning) and "state_type" in str(w.message)
            for w in caught
        )
        assert mean["state_type"] == "mean"
        assert osc["state_type"] == "osculating"
        assert default["state_type"] == "mean"
        date = mean["epoch"].shiftedBy(600)
        mean_state = mean["propfn"](date)
        physical = mean["osculating propfn"](date)
        assert mean_state.getPosition().distance(physical.getPosition()) > 1
        assert (
            mean_state.getPosition().distance(default["propfn"](date).getPosition())
            < 1e-4
        )
        assert physical.getPosition().distance(osc["propfn"](date).getPosition()) < 1e-4
        initial = tell.propagate(osc, 0 * u.s, include_init=False, output="pvt")
        assert (
            np.linalg.norm(
                (initial.position_vector - leo1["pvt"].position_vector).to_value(u.m)
            )
            < 0.1
        )

        captured = []
        original = event._evstates

        def capture(generator, states):
            captured.extend(states if isinstance(states, list) else [states])
            return original(generator, states)

        monkeypatch.setattr(event, "_evstates", capture)
        mean_pvt = tell.propagate(
            mean, [10 * u.min, 40 * u.min], include_init=False, output="pvt"
        )
        osc_pvt = tell.propagate(
            osc, [10 * u.min, 40 * u.min], include_init=False, output="pvt"
        )
        assert captured[0].getPosition().distance(physical.getPosition()) < 1e-6
        assert mean_pvt.aux == osc_pvt.aux
        assert mean["sun transition"].time.size == osc["sun transition"].time.size

    @pytest.mark.parametrize("state_type", ["mean", "osculating"])
    def test_dsst_zero_degree(self, leo1, state_type):
        gen = tell.prepare(
            leo1["pvt"],
            20 * u.min,
            forceenv=tell.setgravity(0, 0),
            propagator="dsst",
            state_type=state_type,
        )
        assert (
            tell.propagate(gen, 10 * u.min, include_init=False, output="pvt")
            is not None
        )

    def test_dsst_osculating_against_numerical(self, leo1):
        forceenv = tell.setgravity(2, 0)
        dsst = tell.prepare(
            leo1["pvt"],
            1 * u.hour,
            forceenv=forceenv,
            propagator="dsst",
            state_type="osculating",
        )
        numerical = tell.prepare(
            leo1["pvt"], 1 * u.hour, forceenv=forceenv, propagator="numerical"
        )
        actual = tell.propagate(dsst, 1 * u.hour, include_init=False, output="pvt")
        reference = tell.propagate(
            numerical, 1 * u.hour, include_init=False, output="pvt"
        )
        assert (
            np.linalg.norm(
                (actual.position_vector - reference.position_vector).to_value(u.m)
            )
            < 1000
        )

    @pytest.mark.propagation_fast
    @pytest.mark.parametrize("degree,order", [(2, 0), (4, 0), (4, 4)])
    @pytest.mark.parametrize("state_type", ["mean", "osculating"])
    def test_dsst_drag_force(self, leo1, degree, order, state_type):
        gravity = tell.setgravity(degree, order)
        with_drag = tell.dragforce(gravity, "hp", dragcoef=2.2, dragarea=20.0)
        duration = 1 * u.hour

        def propagate(forceenv, propagator, state_type):
            gen = tell.prepare(
                leo1["pvt"],
                duration,
                forceenv=forceenv,
                propagator=propagator,
                state_type=state_type,
            )
            return tell.propagate(gen, duration, include_init=False, output="pvt")

        actual = propagate(with_drag, "dsst", state_type)
        no_drag = propagate(gravity, "dsst", state_type)
        assert abs((actual.time - leo1["pvt"].time - duration).to_value(u.s)) < 1e-6
        assert np.isfinite(actual.position_vector.to_value(u.m)).all()
        assert np.isfinite(actual.velocity_vector.to_value(u.m / u.s)).all()
        drag_effect = np.linalg.norm(
            (actual.position_vector - no_drag.position_vector).to_value(u.m)
        )
        assert drag_effect > 100

        if state_type == "osculating":
            reference = propagate(with_drag, "numerical", "osculating")
            position_error = np.linalg.norm(
                (actual.position_vector - reference.position_vector).to_value(u.m)
            )
            assert position_error < 200

    @pytest.mark.propagation_fast
    def test_dsst_drag_legacy_environment(self, leo1):
        from tellurion.ork import force

        typed = tell.dragforce(tell.setgravity(2, 0), "hp", 2.2, 20.0)
        legacy = force._resolve_environment(typed).to_legacy()
        results = []
        for environment, warns in (
            (typed, contextlib.nullcontext()),
            (legacy, pytest.warns(DeprecationWarning, match="a dictionary as")),
        ):
            with warns:
                gen = tell.prepare(
                    leo1["pvt"],
                    10 * u.min,
                    forceenv=environment,
                    propagator="dsst",
                    state_type="osculating",
                )
            results.append(
                tell.propagate(gen, 10 * u.min, include_init=False, output="pvt")
            )
        np.testing.assert_allclose(
            results[0].position_vector.to_value(u.m),
            results[1].position_vector.to_value(u.m),
            rtol=0,
            atol=1e-3,
        )

    @pytest.mark.slow  # over 5 s
    def test_dsst_leo1_pvt(self, leo1):
        """Propagate LEO orbit with DSST (PVT)."""
        initstate = leo1["pvt"]
        proptime = 5.0 * u.day
        forceenv = tell.setgravity(20, 20)

        gen = tell.prepare(initstate, proptime, forceenv=forceenv, propagator="dsst")
        result = tell.propagate(gen, [2.0 * u.day])
        assert result is not None

    @pytest.mark.slow  # over 5 s
    def test_dsst_leo1_kep(self, leo1):
        """Propagate LEO orbit with DSST (Keplerian elements)."""
        initstate = leo1["kep"]
        proptime = 5.0 * u.day
        forceenv = tell.setgravity(20, 20)

        gen = tell.prepare(initstate, proptime, forceenv=forceenv, propagator="dsst")
        result = tell.propagate(gen, [2.0 * u.day])
        assert result is not None

    @pytest.mark.slow  # over 5 s
    def test_dsst_leo1_circular(self, leo1):
        """Propagate LEO orbit with DSST and circular elements (non-singular)."""
        initstate = leo1["pvt"].circular()
        proptime = 5.0 * u.day
        forceenv = tell.setgravity(20, 20)

        gen = tell.prepare(initstate, proptime, forceenv=forceenv, propagator="dsst")
        result = tell.propagate(gen, [2.0 * u.day])
        assert result is not None

    @pytest.mark.slow  # over 5 s
    def test_dsst_ell2_pvt(self, ell2):
        """Propagate elliptical orbit with DSST (PVT)."""
        initstate = ell2["pvt"]
        proptime = 7.0 * u.day
        forceenv = tell.setgravity(20, 20)

        gen = tell.prepare(initstate, proptime, forceenv=forceenv, propagator="dsst")
        result = tell.propagate(gen, [3.0 * u.day])
        assert result is not None

    @pytest.mark.slow  # over 5 s
    def test_dsst_ell2_kep(self, ell2):
        """Propagate elliptical orbit with DSST (Keplerian elements)."""
        initstate = ell2["kep"]
        proptime = 7.0 * u.day
        forceenv = tell.setgravity(20, 20)

        gen = tell.prepare(initstate, proptime, forceenv=forceenv, propagator="dsst")
        result = tell.propagate(gen, [3.0 * u.day])
        assert result is not None

    @pytest.mark.slow  # over 5 s
    def test_dsst_geo1_pvt(self, geo1):
        """Propagate GEO orbit with DSST (PVT)."""
        initstate = geo1["pvt"]
        proptime = 7.0 * u.day
        forceenv = tell.setgravity(20, 20)

        gen = tell.prepare(initstate, proptime, forceenv=forceenv, propagator="dsst")
        result = tell.propagate(gen, [3.0 * u.day])
        assert result is not None

    @pytest.mark.slow  # over 5 s
    def test_dsst_geo1_kep(self, geo1):
        """Propagate GEO orbit with DSST (Keplerian elements)."""
        initstate = geo1["kep"]
        proptime = 7.0 * u.day
        forceenv = tell.setgravity(20, 20)

        gen = tell.prepare(initstate, proptime, forceenv=forceenv, propagator="dsst")
        result = tell.propagate(gen, [3.0 * u.day])
        assert result is not None

    @pytest.mark.slow  # over 5 s
    def test_dsst_geo1_circular(self, geo1):
        """Propagate GEO orbit with DSST and circular elements
        (fails for equatorial)."""
        initstate = geo1["pvt"].circular()
        proptime = 7.0 * u.day
        forceenv = tell.setgravity(20, 20)

        gen = tell.prepare(initstate, proptime, forceenv=forceenv, propagator="dsst")
        result = tell.propagate(gen, [3.0 * u.day])
        assert result is not None

    @pytest.mark.slow  # over 5 s
    def test_dsst_geo1_equinoctial(self, geo1):
        """Propagate GEO orbit with DSST and equinoctial elements
        (handles equatorial)."""
        initstate = geo1["pvt"].equinoctial()
        proptime = 7.0 * u.day
        forceenv = tell.setgravity(20, 20)

        gen = tell.prepare(initstate, proptime, forceenv=forceenv, propagator="dsst")
        result = tell.propagate(gen, [3.0 * u.day])
        assert result is not None

    @pytest.mark.slow  # over 5 s
    def test_dsst_vang1_pvt(self, vang1):
        """Propagate Vanguard orbit with DSST (PVT)."""
        initstate = vang1["pvt"]
        proptime = 10.0 * u.day
        forceenv = tell.setgravity(20, 20)

        gen = tell.prepare(initstate, proptime, forceenv=forceenv, propagator="dsst")
        result = tell.propagate(gen, [5.0 * u.day])
        assert result is not None

    @pytest.mark.slow  # over 5 s
    def test_dsst_vang1_kep(self, vang1):
        """Propagate Vanguard orbit with DSST (Keplerian elements)."""
        initstate = vang1["kep"]
        proptime = 10.0 * u.day
        forceenv = tell.setgravity(20, 20)

        gen = tell.prepare(initstate, proptime, forceenv=forceenv, propagator="dsst")
        result = tell.propagate(gen, [5.0 * u.day])
        assert result is not None

    @pytest.mark.slow  # over 5 s
    def test_dsst_vs_numerical(self, leo1):
        """DSST and numerical propagators should give similar results (LEO)."""
        initstate = leo1["pvt"]
        proptime = 5.0 * u.day
        forceenv = tell.setgravity(20, 20)

        gen_num = tell.prepare(
            initstate, proptime, forceenv=forceenv, propagator="numerical"
        )
        gen_dsst = tell.prepare(
            initstate, proptime, forceenv=forceenv, propagator="dsst"
        )

        times = [2.0 * u.day]
        result_num = tell.propagate(gen_num, times, output="pvt")
        result_dsst = tell.propagate(gen_dsst, times, output="pvt")

        # Results should be reasonably close (within a few km for LEO)
        # DSST is semi-analytical so not exact match, but much closer than Keplerian
        position_diff = np.linalg.norm(
            result_num.cartesian["position"].value
            - result_dsst.cartesian["position"].value
        )
        assert position_diff < 1000.0, (
            f"DSST vs numerical position diff: {position_diff} m"
        )

    @pytest.mark.slow  # over 5 s
    def test_dsst_vs_numerical_ell2(self, ell2):
        """DSST and numerical propagators should give similar results (elliptical)."""
        initstate = ell2["pvt"]
        proptime = 10.0 * u.day
        forceenv = tell.setgravity(20, 20)

        gen_num = tell.prepare(
            initstate, proptime, forceenv=forceenv, propagator="numerical"
        )
        gen_dsst = tell.prepare(
            initstate, proptime, forceenv=forceenv, propagator="dsst"
        )

        times = [5.0 * u.day]
        result_num = tell.propagate(gen_num, times, output="pvt")
        result_dsst = tell.propagate(gen_dsst, times, output="pvt")

        position_diff = np.linalg.norm(
            result_num.cartesian["position"].value
            - result_dsst.cartesian["position"].value
        )
        assert position_diff < 5000.0, (
            f"DSST vs numerical position diff: {position_diff} m"
        )

    def test_dsst_leo1_eclipse(self, leo1):
        """DSST propagator with eclipse detection (LEO)."""
        initstate = leo1["pvt"]
        proptime = 8.0 * u.hour
        events = {"altitude": 125.0 * u.km, "eclipse": [True, True], "visibility": []}
        forceenv = tell.setgravity(20, 20)

        gen = tell.prepare(
            initstate,
            proptime,
            events=events,
            forceenv=forceenv,
            propagator="dsst",
        )

        assert "sun transition" in gen
        sun_trans = gen["sun transition"]
        assert len(sun_trans) > 0, "Should detect eclipse transitions in LEO"

        result = tell.propagate(
            gen, np.linspace(1.0 * u.hour, 6.0 * u.hour, 16), output="pvt"
        )
        assert result is not None
        assert (
            "eclipse" in result.aux
            and isinstance(result.aux["eclipse"], np.ndarray)
            and len(result.aux["eclipse"]) == 17
        )

    def test_dsst_vang1_eclipse(self, vang1):
        """DSST propagator with eclipse detection (Vanguard)."""
        initstate = vang1["pvt"]
        proptime = 24.0 * u.hour
        events = {"altitude": 125.0 * u.km, "eclipse": [True, True], "visibility": []}
        forceenv = tell.setgravity(20, 20)

        gen = tell.prepare(
            initstate,
            proptime,
            events=events,
            forceenv=forceenv,
            propagator="dsst",
        )

        assert "sun transition" in gen
        result = tell.propagate(
            gen, np.linspace(4.0 * u.hour, 20.0 * u.hour, 16), output="pvt"
        )
        assert result is not None
        assert (
            "eclipse" in result.aux
            and isinstance(result.aux["eclipse"], np.ndarray)
            and len(result.aux["eclipse"]) == 17
        )

    @pytest.mark.slow  # over 5 s
    def test_dsst_ell2_eclipse(self, ell2):
        """DSST propagator with eclipse detection (elliptical)."""
        initstate = ell2["pvt"]
        proptime = 24.0 * u.hour
        events = {"altitude": 125.0 * u.km, "eclipse": [True, True], "visibility": []}
        forceenv = tell.setgravity(20, 20)

        gen = tell.prepare(
            initstate,
            proptime,
            events=events,
            forceenv=forceenv,
            propagator="dsst",
        )

        assert "sun transition" in gen
        result = tell.propagate(
            gen, np.linspace(4.0 * u.hour, 20.0 * u.hour, 16), output="pvt"
        )
        assert result is not None
        assert (
            "eclipse" in result.aux
            and isinstance(result.aux["eclipse"], np.ndarray)
            and len(result.aux["eclipse"]) == 17
        )

    @pytest.mark.slow  # over 5 s
    def test_dsst_no_eclipse_events(self, leo1):
        """DSST propagator without eclipse detection."""
        initstate = leo1["pvt"]
        proptime = 5.0 * u.day
        forceenv = tell.setgravity(20, 20)

        gen = tell.prepare(initstate, proptime, forceenv=forceenv, propagator="dsst")
        result = tell.propagate(gen, [2.0 * u.day], output="pvt")

        assert result is not None
        # Without eclipse events, aux should not have eclipse key
        assert "eclipse" not in result.aux


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_default_position_tolerance_converges():
    """The default position tolerance, 1 µm, leaves well under a millimeter
    after a day in low Earth orbit; the old default, 1 mm, left centimeters
    (#72).
    """
    assert tell.IntegratorOptions().position_tolerance == 1 * u.um
    state = tell.sample_orbit("leo2")
    forceenv = tell.setgravity(8, 8)

    def final(options=None):
        return tell.propagate(
            state,
            1 * u.day,
            propagator="numerical",
            forceenv=forceenv,
            integrator_options=options,
            output="pvt",
        ).final_state.position_vector

    reference = final(tell.IntegratorOptions(position_tolerance=1 * u.nm))
    gap = np.linalg.norm((final() - reference).to_value(u.m))
    old = tell.IntegratorOptions(position_tolerance=1 * u.mm)
    old_gap = np.linalg.norm((final(old) - reference).to_value(u.m))
    assert gap < 1e-4
    assert old_gap > 1e-2
