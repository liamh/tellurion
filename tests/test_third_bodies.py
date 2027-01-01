"""The gravity of the Sun, Moon and planets on an Earth orbit (#319)."""

import pickle
from dataclasses import replace

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell

SUN_MOON = ("Sun", "Moon")
PLANETS = ("Mercury", "Venus", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune")
EME2000 = tell.FrameDescriptor("Earth", "EME2000")
SPEED = u.m / u.s


def forces(degree=0, order=0, **kwargs):
    return tell.ForceEnvironment(degree, order, **{"third_bodies": SUN_MOON} | kwargs)


def run(forceenv, times, propagator="numerical", orbit="geo1", **kwargs):
    state = tell.sample_orbit(orbit).pvt() if isinstance(orbit, str) else orbit
    return tell.propagate(
        state, times, propagator=propagator, forceenv=forceenv, output="pvt", **kwargs
    )


def gap(a, b):
    """The distance between the last states of two runs, in meters."""
    difference = a.final_state.position_vector - b.final_state.position_vector
    return np.linalg.norm(difference.to_value(u.m))


def inclination(result):
    """The angle between the orbit's plane and the equator, in degrees."""
    state = result.final_state
    h = np.cross(
        np.ravel(state.position_vector.to_value(u.km)),
        np.ravel(state.velocity_vector.to_value(u.km / u.s)),
    )
    return np.degrees(np.arccos(h[2] / np.linalg.norm(h)))


# --- configuration


def test_names_are_normalized():
    assert tell.ForceEnvironment().third_bodies is None
    assert forces(third_bodies=()).third_bodies is None
    assert forces(third_bodies=[" sun", "MOON"]).third_bodies == SUN_MOON


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"third_bodies": "Sun"}, "sequence of names"),
        ({"third_bodies": ("Sun", "Vulcan")}, "unknown third body 'Vulcan'"),
        ({"third_bodies": ("Sun", 3)}, "unknown third body 3"),
        ({"third_bodies": ("Sun", "sun")}, "duplicates: Sun"),
        ({"third_bodies": ("Earth", "Moon")}, "must not include the Earth"),
        ({"point_mass_bodies": ("Sun", "Earth")}, "cannot be combined"),
        ({"degree": None, "order": None}, "need a gravity field"),
        ({"central_body": "Moon"}, "Earth-centered"),
    ],
)
def test_invalid_requests(kwargs, message):
    with pytest.raises(ValueError, match=message):
        forces(**kwargs)


@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("propagator", ["keplerian", "brouwer-lyddane", "sgp4"])
def test_other_propagators_refuse_them(propagator, prepared):
    call = tell.prepare if prepared else tell.propagate
    with pytest.raises(ValueError, match="third_bodies are not supported"):
        call(
            tell.sample_orbit("geo1").pvt(),
            1 * u.hour,
            propagator=propagator,
            forceenv=forces(5, 0),
        )


def test_drag_pickling_and_copies_keep_them():
    with_drag = tell.dragforce(forces(2, 0))
    assert with_drag.third_bodies == SUN_MOON
    assert pickle.loads(pickle.dumps(with_drag)) == with_drag
    assert replace(with_drag, mass=5).third_bodies == SUN_MOON


def test_drag_and_third_bodies_act_together():
    """The two changes to the orbit add up, to first order."""
    drag = tell.DragOptions(coefficient=2.2, area=10 * u.m**2)
    base = forces(2, 0, third_bodies=None)

    def end(**changes):
        state = run(replace(base, **changes), 1 * u.day, orbit="leo2").final_state
        return np.ravel(state.position_vector.to_value(u.m))

    start = end()
    by_drag = end(drag=drag) - start
    by_bodies = end(third_bodies=SUN_MOON) - start
    both = end(drag=drag, third_bodies=SUN_MOON) - start
    assert np.linalg.norm(by_drag) > 10
    assert np.linalg.norm(by_bodies) > 10
    size = np.linalg.norm(by_drag) + np.linalg.norm(by_bodies)
    np.testing.assert_allclose(both, by_drag + by_bodies, rtol=0, atol=0.01 * size)


# --- physics


def test_numerical_agrees_with_multibody():
    """An Earth-centered run and a barycentric one give the same orbit.

    The barycentric run needs the planets: the Earth's ephemeris includes their
    pull, so the spacecraft has to feel it too. What is left, 33 m, is from the
    Earth's GM, which differs by 1.5e-8 of its value between the gravity field
    and the planetary ephemeris: that alone gives about 40 m in 5 days.
    """
    times = 5 * u.day
    barycentric = run(
        tell.ForceEnvironment(point_mass_bodies=("Earth", *SUN_MOON, *PLANETS)),
        times,
        "multibody",
        frame=EME2000,
    )
    assert gap(run(forces(), times), barycentric) < 60
    assert gap(run(forces(third_bodies=None), times), barycentric) > 4000


def test_numerical_and_dsst_agree_on_the_inclination_drift():
    times = 60 * u.day
    environment = forces(8, 8)
    numerical = inclination(run(environment, times))
    mean_based = inclination(run(environment, times, "dsst", state_type="osculating"))
    assert numerical == pytest.approx(0.173, abs=0.002)
    assert mean_based == pytest.approx(numerical, abs=0.001)
    assert inclination(run(replace(environment, third_bodies=None), times)) < 0.003


def test_state_transition_matrix_matches_finite_differences():
    environment, span = forces(), 2 * u.day
    state = tell.sample_orbit("geo1").pvt()
    start = np.concatenate(
        [
            np.ravel(state.position_vector.to_value(u.m)),
            np.ravel(state.velocity_vector.to_value(SPEED)),
        ]
    )

    def end(vector):
        initial = tell.pvtcart(
            (vector[:3] * u.m, vector[3:] * SPEED), state.time, frame=EME2000
        )
        final = run(environment, span, orbit=initial).final_state
        return np.concatenate(
            [
                np.ravel(final.position_vector.to_value(u.m)),
                np.ravel(final.velocity_vector.to_value(SPEED)),
            ]
        )

    columns = []
    for i in range(6):
        step = np.zeros(6)
        step[i] = 100.0 if i < 3 else 0.01
        columns.append((end(start + step) - end(start - step)) / (2 * step[i]))
    expected = np.column_stack(columns)

    # velocities in units of a position over the time to turn a radian
    scale = np.array([1.0] * 3 + [1 / 7.292e-5] * 3)

    def error(env):
        stm = run(env, span, events={"stm": True}).derivatives.stm
        scaled = (stm - expected) * scale[:, None] / scale
        return np.linalg.norm(scaled) / np.linalg.norm(
            expected * scale[:, None] / scale
        )

    assert error(environment) < 1e-7
    # the bodies' own part of the matrix is far above that
    assert error(forces(third_bodies=None)) > 1e-5


@pytest.mark.parametrize("propagator", ["numerical", "dsst"])
def test_one_step_modes_and_prepare_agree(propagator):
    times = [0, 1, 2] * u.day
    options = {"propagator": propagator, "state_type": "osculating"}
    direct = run(forces(2, 0), times, **options)
    ephemeris = run(forces(2, 0), times, mode="ephemeris", **options)
    generator = tell.prepare(
        tell.sample_orbit("geo1").pvt(), 2 * u.day, forceenv=forces(2, 0), **options
    )
    prepared = tell.propagate(generator, times, output="pvt")
    legacy = run(dict(forces(2, 0)), times, **options)
    assert gap(direct, ephemeris) < 1
    assert gap(direct, legacy) < 1e-3
    final = prepared.pvt()[-1].position_vector - direct.final_state.position_vector
    assert np.linalg.norm(final.to_value(u.m)) < 1


def test_a_burn_can_be_combined_with_them():
    burn = tell.Maneuver(at=1 * u.day, dv=[0, 0, 10] * SPEED)
    result = run(forces(), 2 * u.day, maneuvers=[burn])
    assert result.events["maneuver"].aux["delta-v"][0].to_value(SPEED) == (
        pytest.approx(10)
    )
