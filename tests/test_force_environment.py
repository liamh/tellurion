from dataclasses import FrozenInstanceError, replace

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell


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
    assert env["gravity-degree-order"] == [2, 0]
    with pytest.raises(TypeError):
        env["mass"] = 20
    assert tell.kepleranalytic().gravity_degree is None
    assert tell.setgravity(0, 0, earth_model="wgs84").earth_model == "wgs84"
    assert tell.kepleranalytic(earth_model="wgs84").earth_model == "wgs84"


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
