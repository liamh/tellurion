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


def test_independent_orekit_force_models():
    from tellurion.ork import force

    env = tell.dragforce(tell.setgravity(2, 0), dragcoef=[1.0, True])
    first = force._resolve_environment(env)
    second = force._resolve_environment(env)
    first_driver = first["dragforce"].getParametersDrivers()[1]
    second_driver = second["dragforce"].getParametersDrivers()[1]
    first_driver.setSelected(False)
    assert second_driver.isSelected()
    assert env.drag.coefficient_selected


@pytest.mark.parametrize("mode", ["prepared", "direct", "callback", "ephemeris"])
def test_typed_and_legacy_environments_produce_same_states(leo1, mode):
    from tellurion.ork import force

    env = tell.dragforce(tell.setgravity(2, 0), "hp", [1.0, True])
    legacy = force._resolve_environment(env)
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
