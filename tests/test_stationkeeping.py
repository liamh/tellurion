"""Burns worked out from the state during a run (#348)."""

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell

MS = u.m / u.s
NODE = {"node": {"direction": "up"}}
DV = [1, 8, -3] * MS
TOD = tell.FrameDescriptor("Earth", "TOD")
EME2000 = tell.FrameDescriptor("Earth", "EME2000")
NEAR_EARTH = tell.ForceEnvironment(point_mass_bodies=("Sun", "Earth", "Moon"))
SETUPS = {
    "keplerian": {},
    "numerical": {"forceenv": tell.setgravity(4, 4)},
    "brouwer-lyddane": {"forceenv": tell.setgravity(5, 0)},
    "multibody": {"forceenv": NEAR_EARTH, "frame": EME2000},
}


def run(maneuvers, duration=6 * u.hour, propagator="numerical", **options):
    options = {"output": "pvt"} | SETUPS[propagator] | options
    return tell.propagate(
        tell.sample_orbit("ell1" if propagator != "brouwer-lyddane" else "gps1").pvt(),
        duration,
        propagator=propagator,
        maneuvers=maneuvers,
        **options,
    )


def vector(pvt):
    return np.concatenate(
        [pvt.position_vector.to_value(u.m), pvt.velocity_vector.to_value(MS)], axis=-1
    )


def burns(result):
    return 0 if (done := result.events["maneuver"]) is None else len(done)


# --- the function


@pytest.mark.parametrize("propagator", SETUPS)
@pytest.mark.parametrize("at", [0 * u.s, 1 * u.hour, 6 * u.hour, NODE])
def test_constant_function_is_a_fixed_burn(propagator, at):
    options = {"at": at, "isp": 300 * u.s, "frame": "LVLH"}
    duration = 6 * u.hour if at is not NODE else 1 * u.day
    fixed = run([tell.Maneuver(dv=DV, **options)], duration, propagator)
    worked_out = run(
        [tell.Maneuver(dv=lambda state: DV, **options)], duration, propagator
    )
    assert burns(fixed) == burns(worked_out) == 1
    np.testing.assert_allclose(
        vector(worked_out.final_state), vector(fixed.final_state), rtol=1e-12
    )
    for name in ("delta-v", "mass before", "mass after", "duration"):
        np.testing.assert_allclose(
            worked_out.events["maneuver"].aux[name].value,
            fixed.events["maneuver"].aux[name].value,
        )


@pytest.mark.parametrize("delay", [0 * u.s, 20 * u.min])
def test_state_is_the_one_just_before_the_burn(delay):
    seen = []

    def function(state):
        seen.append(state)
        return DV

    burned = run([tell.Maneuver(at=NODE, dv=function, delay=delay)], 1 * u.day)
    assert len(seen) == 1
    when = burned.events["maneuver"].time[0]
    assert abs((seen[0].time - when).to_value(u.s)) < 1e-6
    assert seen[0].frame == burned.frame
    coasting = run(None, (when - burned.start_time).to(u.s)).final_state
    np.testing.assert_allclose(vector(seen[0])[:3], vector(coasting)[:3], atol=1e-2)
    np.testing.assert_allclose(vector(seen[0])[3:], vector(coasting)[3:], atol=1e-5)


def test_burns_at_one_time_see_each_other():
    speeds = []

    def function(state):
        speeds.append(np.linalg.norm(state.velocity_vector.to_value(MS)))
        return [0, 10, 0] * MS

    run([tell.Maneuver(at=1 * u.hour, dv=function)] * 2)
    np.testing.assert_allclose(speeds[1] - speeds[0], 10, atol=1e-6)


# --- no burn


@pytest.mark.parametrize("at", [0 * u.s, 1 * u.hour, 6 * u.hour, NODE])
@pytest.mark.parametrize("mode", ["direct", "ephemeris"])
def test_none_is_no_burn(at, mode):
    times = [0, 1, 6, 24] * u.hour if at is NODE else [0, 1, 6] * u.hour
    idle = tell.Maneuver(at=at, dv=lambda state: None, isp=300 * u.s)
    result = run([idle], times, mode=mode)
    assert result.events["maneuver"] is None
    np.testing.assert_allclose(
        vector(result.pvt()), vector(run(None, times).pvt()), atol=1e-2
    )


@pytest.mark.parametrize("delay", [0 * u.s, 10 * u.min])
def test_none_does_not_count(delay):
    calls = []

    def second_time(state):
        calls.append(state.time)
        return None if len(calls) == 1 else [0, 1, 0] * MS

    maneuver = tell.Maneuver(at=NODE, dv=second_time, delay=delay)
    result = run([maneuver], 3 * u.day)
    assert len(calls) == 2
    assert burns(result) == 1
    assert result.events["maneuver"].time[0] == calls[1]


def test_none_does_not_release_the_next_maneuver():
    idle = tell.Maneuver(at=NODE, dv=lambda state: None, count=None)
    after = tell.Maneuver(at={"apsis": {"which": "apogee"}}, dv=DV)
    assert burns(run([idle, after], 1 * u.day)) == 0


def test_none_during_a_burn_with_thrust():
    engine = tell.Maneuver(
        at=0 * u.s, dv=[0, 100, 0] * MS, isp=300 * u.s, thrust=0.2 * u.N
    )
    for answer, count in ((None, 1), (DV, 0)):
        check = tell.Maneuver(at=1 * u.hour, dv=lambda state, dv=answer: dv)
        if count:
            assert burns(run([engine, check])) == count
        else:
            with pytest.raises(ValueError, match="overlap"):
                run([engine, check])


# --- orbits held


def circular(sma, inc):
    return tell.kepler(
        {
            "sma": sma,
            "ecc": 1e-4,
            "inc": inc * u.deg,
            "raan": 0 * u.deg,
            "argper": 0 * u.deg,
            "ma": 0 * u.deg,
        },
        tell.abstime("2025-01-01"),
    )


@pytest.mark.slow
def test_altitude_is_held_against_drag():
    target = 6778 * u.km
    env = tell.dragforce(
        tell.setgravity(4, 4, mass=500 * u.kg), dragcoef=2.2, dragarea=4 * u.m**2
    )

    def raise_orbit(state):
        sma = state.kepler().elements["sma"]
        if sma > target - 0.5 * u.km:
            return None
        speed = np.linalg.norm(state.velocity_vector)
        return [0, 1, 0] * speed * (target - sma) / (2 * sma)

    def go(maneuvers):
        result = tell.propagate(
            circular(target, 51.6),
            10 * u.day,
            propagator="numerical",
            forceenv=env,
            maneuvers=maneuvers,
            events=NODE,
            output="pvt",
        )
        nodes = result.events["node"].kepler().elements["sma"]
        return result, nodes.to_value(u.km)

    _, falling = go(None)
    held, level = go([tell.Maneuver(at=NODE, dv=raise_orbit, count=None)])
    assert falling[0] - falling[-1] > 2.5
    assert np.ptp(level) < 1
    # What was made up is what was lost, apart from the last, smaller, loss
    speed = np.sqrt(398600.4415 / 6778) * 1e3
    lost = falling[0] - falling[-1] - (level[0] - level[-1])
    used = held.events["maneuver"].aux["delta-v"].sum().to_value(MS)
    np.testing.assert_allclose(used, speed * lost / (2 * 6778), rtol=0.05)


@pytest.mark.slow
def test_geostationary_inclination_is_held():
    """About 50 m/s a year, for the Sun and the Moon."""
    start = tell.pvtcart(
        ([42164.17, 0, 0] * u.km, [0, 3.07466, 0] * u.km / u.s),
        tell.abstime("2025-01-01"),
        frame=TOD,
    ).transform_to(EME2000)

    def flatten(state):
        velocity = state.transform_to(TOD).velocity_vector.to_value(MS)
        if velocity[2] < 3074.66 * np.sin(np.radians(0.1)):
            return None
        return [0, 0, -velocity[2]] * MS

    def inclination(maneuvers):
        result = tell.propagate(
            start,
            365 * u.day,
            propagator="numerical",
            forceenv=tell.ForceEnvironment(2, 0, third_bodies=("Sun", "Moon")),
            maneuvers=maneuvers,
            output="pvt",
        )
        final = result.final_state.transform_to(TOD)
        normal = np.cross(final.position_vector.value, final.velocity_vector.value)
        return result, np.degrees(np.arccos(normal[2] / np.linalg.norm(normal)))

    _, free = inclination(None)
    held, kept = inclination([tell.Maneuver(at=NODE, dv=flatten, count=None)])
    assert 0.75 < free < 1  # degrees a year
    assert kept < 0.12
    used = held.events["maneuver"].aux["delta-v"].sum().to_value(MS)
    np.testing.assert_allclose(used, 3074.66 * np.radians(free), rtol=0.15)


# --- mistakes


@pytest.mark.parametrize(
    "answer, error, match",
    [
        ([0, 1, 0], TypeError, "units of speed"),
        ([0, 1, 0] * u.m, u.UnitConversionError, "speed"),
        (5 * MS, ValueError, "three components"),
        ([0, np.nan, 0] * MS, ValueError, "finite"),
        (False, TypeError, "returned False"),
    ],
)
def test_wrong_answers_are_explained(answer, error, match):
    with pytest.raises(error, match=match) as caught:
        run([tell.Maneuver(at=1 * u.hour, dv=lambda state: answer)])
    assert "function for dv" in str(caught.value)


def test_error_in_the_function_is_raised():
    def broken(state):
        raise KeyError("mine")

    for at in (0 * u.s, 1 * u.hour, NODE):
        with pytest.raises(KeyError, match="mine"):
            run([tell.Maneuver(at=at, dv=broken)], 1 * u.day)


def test_thrust_is_refused():
    with pytest.raises(ValueError, match="can't be a function"):
        tell.Maneuver(
            at=1 * u.hour, dv=lambda state: DV, isp=300 * u.s, thrust=10 * u.N
        )


def test_backward_run_is_refused():
    with pytest.raises(ValueError, match="function isn't supported in a backward"):
        run([tell.Maneuver(at=-1 * u.hour, dv=lambda state: DV)], -2 * u.hour)


def test_derivatives_are_refused():
    with pytest.raises(ValueError, match="dv is a function"):
        run(
            [tell.Maneuver(at=1 * u.hour, dv=lambda state: DV, frame="inertial")],
            events={"stm": True},
        )
