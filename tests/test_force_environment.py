import pickle
import warnings
from dataclasses import FrozenInstanceError, replace

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell

READ = "reading a ForceEnvironment as a dictionary is deprecated"
DICTIONARY = "a dictionary as a force environment is deprecated"


def test_force_environment_validation_and_copy():
    env = tell.ForceEnvironment(
        2, 0, mass=1 * u.tonne, drag=tell.DragOptions(area=2 * u.m**2)
    )
    assert env.mass == 1000
    assert env.drag.area == 2
    with pytest.raises(FrozenInstanceError):
        env.mass = 200
    changed = replace(env, mass=500 * u.kg)
    assert changed.mass == 500
    assert env.mass == 1000


def test_central_body_configuration():
    earth = tell.ForceEnvironment()
    assert earth.central_body == "Earth"
    assert earth.gravity_model is None

    moon = tell.ForceEnvironment(
        4, 4, central_body=" moon ", gravity_model=" lunar-model "
    )
    assert moon.central_body == "Moon"
    assert moon.gravity_model == "lunar-model"
    assert replace(moon, gravity_order=2).central_body == "Moon"
    with pytest.raises(FrozenInstanceError):
        moon.central_body = "Earth"


def test_default_and_explicit_earth_propagation_match(leo1):
    states = [
        tell.propagate(leo1["pvt"], 2 * u.min, forceenv=env, output="pvt").pvt()
        for env in (None, tell.ForceEnvironment(central_body="Earth"))
    ]
    np.testing.assert_allclose(
        states[0].position_vector.to_value(u.m),
        states[1].position_vector.to_value(u.m),
        rtol=0,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        states[0].velocity_vector.to_value(u.m / u.s),
        states[1].velocity_vector.to_value(u.m / u.s),
        rtol=0,
        atol=1e-9,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"gravity_degree": -1},
        {"gravity_degree": 2, "gravity_order": 3},
        {"gravity_degree": True},
        {"gravity_degree": None, "gravity_order": 0},
        {"mass": 0},
        {"mass": np.nan},
        {"mass": 1 * u.m},
        {"drag": {}},
        {"gravity_degree": None, "gravity_order": None, "drag": tell.DragOptions()},
        {"earth_model": "invalid"},
        {"central_body": "Mars"},
        {"central_body": None},
        {"gravity_model": ""},
        {"gravity_model": 42},
        {"central_body": "Moon", "drag": tell.DragOptions()},
        {"central_body": "Moon", "point_mass_bodies": ("Moon",)},
        {"gravity_model": "model", "point_mass_bodies": ("Earth",)},
    ],
)
def test_invalid_environment(kwargs):
    with pytest.raises((TypeError, ValueError)):
        tell.ForceEnvironment(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model": "invalid"},
        {"area": -1},
        {"coefficient": np.inf},
        {"area_selected": 1},
    ],
)
def test_invalid_drag_options(kwargs):
    with pytest.raises(ValueError):
        tell.DragOptions(**kwargs)


def test_force_constructors_and_legacy_access():
    env = tell.setgravity(2, 0, mass=500)
    drag = tell.dragforce(env, "hp", [2.2, True], [3, False])
    assert isinstance(env, tell.ForceEnvironment)
    assert env.drag is None
    assert drag.drag == tell.DragOptions("hp", 2.2, 3, True, False)
    with pytest.warns(DeprecationWarning, match=READ):
        assert env["gravity-degree-order"] == [2, 0]
    with pytest.raises(TypeError):
        env["mass"] = 20
    assert tell.ForceEnvironment(None, None).gravity_degree is None
    assert tell.setgravity(0, 0, earth_model="wgs84").earth_model == "wgs84"
    assert tell.ForceEnvironment(None, None, earth_model="wgs84").earth_model == "wgs84"


def test_independent_orekit_force_models():
    from tellurion.ork import force

    env = tell.dragforce(tell.setgravity(2, 0), dragcoef=[1.0, True])
    first = force._resolve_environment(env)
    second = force._resolve_environment(env)
    first_driver = first.drag_force.getParametersDrivers()[1]
    second_driver = second.drag_force.getParametersDrivers()[1]
    first_driver.setSelected(False)
    assert second_driver.isSelected()
    assert env.drag.coefficient_selected


@pytest.mark.parametrize(
    "env, message",
    [
        (tell.ForceEnvironment(central_body="Moon"), "Moon-centered"),
        (tell.ForceEnvironment(gravity_model="model"), "explicit gravity models"),
    ],
)
def test_unimplemented_environment_cannot_resolve_or_propagate(leo1, env, message):
    from tellurion.ork import force

    with pytest.raises(ValueError, match=message):
        force._resolve_environment(env)
    with (
        pytest.warns(DeprecationWarning, match=READ),
        pytest.raises(ValueError, match=message),
    ):
        dict(env)
    with pytest.raises(ValueError, match=message):
        tell.prepare(leo1["pvt"], 2 * u.min, forceenv=env)
    for mode in ("direct", "callback", "ephemeris"):
        kwargs = (
            {"callback": lambda state, derivatives: None} if mode == "callback" else {}
        )
        with pytest.raises(ValueError, match=message):
            tell.propagate(leo1["pvt"], 2 * u.min, forceenv=env, mode=mode, **kwargs)


@pytest.mark.parametrize(
    "read",
    [
        lambda env: env["gravity-degree-order"],
        lambda env: env.get("gravity-degree-order"),
        lambda env: "earthmu" in env,
        dict,
        len,
        lambda env: list(env.items()),
    ],
    ids=["item", "get", "in", "dict", "len", "items"],
)
def test_reading_as_a_dictionary_warns_at_the_callers_line(read):
    with pytest.warns(DeprecationWarning, match=READ) as record:
        assert read(tell.setgravity(2, 0))
    assert {w.filename for w in record} == {__file__}


def test_dictionary_environments_warn_at_the_callers_line(leo1):
    from tellurion.ork import force

    env = tell.setgravity(2, 0)
    legacy = force._resolve_environment(env).to_legacy()
    for use in (
        lambda: tell.propagate(leo1["pvt"], 1 * u.min, forceenv=legacy),
        lambda: tell.prepare(leo1["pvt"], 1 * u.min, forceenv=legacy),
        lambda: tell.dragforce(legacy),
        lambda: tell.sma(700 * u.km, forceenv=legacy),
    ):
        with pytest.warns(DeprecationWarning, match=DICTIONARY) as record:
            use()
        assert {w.filename for w in record} == {__file__}


def test_force_environments_do_not_warn(leo1):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        env = tell.dragforce(tell.setgravity(2, 0))
        tell.propagate(leo1["pvt"], 1 * u.min, forceenv=env)
        assert pickle.loads(pickle.dumps(env)) == env
        assert replace(env, mass=200) != env
        assert "gravity_degree=2" in repr(env)


@pytest.mark.filterwarnings("ignore:.*dictionary:DeprecationWarning")
def test_legacy_resolution_preserves_overrides_and_extras():
    from tellurion.ork import force

    original = dict(tell.setgravity(2, 0))
    original["earthmu"] = 42 * u.m**3 / u.s**2
    original["custom_body"] = object()
    resolved = force._resolve_environment(original)
    assert resolved.earth_mu == original["earthmu"]
    assert resolved.body("custom_body") is original["custom_body"]
    assert resolved.to_legacy()["custom_body"] is original["custom_body"]
    assert tell.sma(2 * u.m, forceenv=original) == 2 * u.m + original["earthrad"]
    original["custom_setting"] = None
    with_drag = tell.dragforce(original, dragcoef=[2.0, True])
    assert with_drag["custom_setting"] is None
    assert with_drag["dragforce"].getParametersDrivers()[1].isSelected()
    assert "dragforce" not in original


@pytest.mark.parametrize("prepared", [False, True])
def test_typed_propagation_does_not_convert_to_legacy_dict(leo1, monkeypatch, prepared):
    from tellurion.ork import force

    def forbidden(_self):
        raise AssertionError("typed propagation should use resolved attributes")

    monkeypatch.setattr(force._ResolvedEnvironment, "to_legacy", forbidden)
    env = tell.setgravity(2, 0)
    if prepared:
        gen = tell.prepare(leo1["pvt"], 2 * u.min, forceenv=env)
        pvt = tell.propagate(gen, 2 * u.min, include_init=False, output="pvt")
    else:
        pvt = tell.propagate(leo1["pvt"], 2 * u.min, forceenv=env, output="pvt").pvt()
    assert np.isfinite(pvt.position_vector.value).all()


@pytest.mark.filterwarnings("ignore:a dictionary as:DeprecationWarning")
@pytest.mark.parametrize("mode", ["prepared", "direct", "callback", "ephemeris"])
def test_typed_and_legacy_environments_produce_same_states(leo1, mode):
    from tellurion.ork import force

    env = tell.dragforce(tell.setgravity(2, 0), "hp", [1.0, True])
    legacy = force._resolve_environment(env).to_legacy()
    events = {"altitude": 125 * u.km, "eclipse": [], "visibility": [], "stm": True}
    initial = leo1["pvt"]

    def run(environment):
        if mode == "prepared":
            gen = tell.prepare(
                initial,
                2 * u.min,
                events=events,
                forceenv=environment,
                propagator="numerical",
            )
            return tell.propagate(gen, 2 * u.min, include_init=False, output="pvt")
        samples = []
        kwargs = (
            {"callback": lambda state, derivatives: samples.append(state)}
            if mode == "callback"
            else {}
        )
        result = tell.propagate(
            initial,
            2 * u.min,
            events=events,
            forceenv=environment,
            propagator="numerical",
            mode=mode,
            output="pvt",
            **kwargs,
        )
        if mode == "callback":
            return samples[0]
        if mode == "ephemeris":
            return result.trajectory.at(2 * u.min).states
        return result.pvt()

    typed, old = run(env), run(legacy)
    np.testing.assert_allclose(
        typed.position_vector.to_value(u.m),
        old.position_vector.to_value(u.m),
        rtol=0,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        typed.velocity_vector.to_value(u.m / u.s),
        old.velocity_vector.to_value(u.m / u.s),
        rtol=0,
        atol=1e-9,
    )


@pytest.mark.filterwarnings("ignore:reading a ForceEnvironment:DeprecationWarning")
@pytest.mark.parametrize("legacy_first", [False, True], ids=["fresh", "after legacy"])
def test_force_environment_pickles(leo1, legacy_first):
    """A force environment pickles, also once a legacy lookup has cached
    Orekit objects on it, and the copy resolves and propagates the same (#28)."""
    env = tell.dragforce(tell.setgravity(4, 4, mass=500), "hp", [2.2, True], [3, False])
    if legacy_first:
        assert env["gravity-degree-order"] == [4, 4]
        assert "_resolved_view" in env.__dict__
    copy = pickle.loads(pickle.dumps(env))
    assert copy == env
    assert "_resolved_view" not in copy.__dict__
    assert copy["gravity-degree-order"] == [4, 4]
    assert dict(copy).keys() == dict(env).keys()
    states = [
        tell.propagate(leo1["pvt"], 2 * u.min, forceenv=e, output="pvt").pvt()
        for e in (env, copy)
    ]
    np.testing.assert_array_equal(
        states[0].position_vector.to_value(u.m),
        states[1].position_vector.to_value(u.m),
    )
