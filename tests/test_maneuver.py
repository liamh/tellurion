"""Impulsive burns in propagation (#317)."""

import pickle

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell
from tellurion import teach

EME2000 = tell.FrameDescriptor("Earth", "EME2000")
ISP = 300 * u.s
SETUPS = {
    "keplerian": {},
    "numerical": {"forceenv": tell.setgravity(4, 4)},
    "brouwer-lyddane": {"forceenv": tell.setgravity(5, 0)},
    "multibody": {
        "forceenv": tell.ForceEnvironment(point_mass_bodies=("Sun", "Earth", "Moon")),
        "frame": EME2000,
    },
}
PROPAGATORS = tuple(SETUPS)
# Orekit's mean conversion after a burn fails for some low or eccentric orbits
ORBITS = dict.fromkeys(PROPAGATORS, "ell1") | {"brouwer-lyddane": "gps1"}


def burn(at, along=10.0, **options):
    """A burn along the velocity; ``at`` in seconds, ``along`` in m/s."""
    options.setdefault("isp", ISP)
    return tell.Maneuver(at=at * u.s, dv=[0, along, 0] * u.m / u.s, **options)


def run(propagator, times, maneuvers=None, orbit="leo2", **options):
    return tell.propagate(
        tell.sample_orbit(orbit).pvt(),
        np.asarray(times, dtype=float) * u.s,
        propagator=propagator,
        maneuvers=maneuvers,
        output="pvt",
        **SETUPS[propagator],
        **options,
    )


def position(pvt):
    return pvt.position_vector.to_value(u.m)


def velocity(pvt):
    return pvt.velocity_vector.to_value(u.m / u.s)


def jump(with_burn, without):
    return np.linalg.norm(velocity(with_burn) - velocity(without), axis=-1)


# --- the burn itself


@pytest.mark.parametrize("propagator", PROPAGATORS)
@pytest.mark.parametrize("direction", [1, -1])
def test_state_at_the_burn_is_the_one_after_it(propagator, direction):
    times = direction * np.array([0, 1000, 2999.999, 3000, 3000.001])
    coasting = run(propagator, times).pvt()
    burned = run(propagator, times, [burn(direction * 3000)]).pvt()
    # Backward, the state after the burn (in time) is the one propagated to it
    expected = [0, 0, 0, 10, 10] if direction > 0 else [0, 0, 0, 0, 10]
    np.testing.assert_allclose(jump(burned, coasting), expected, atol=1e-4)
    np.testing.assert_allclose(position(burned)[3], position(coasting)[3], atol=1e-5)


@pytest.mark.parametrize("propagator", PROPAGATORS)
@pytest.mark.parametrize("direction", [1, -1])
def test_modes_agree(propagator, direction):
    times = direction * np.array([0, 1000, 3000, 3600, 6000])
    burns = [burn(direction * at) for at in (0, 3000, 3600)]
    orbit = ORBITS[propagator]
    direct = run(propagator, times, burns, orbit=orbit)
    ephemeris = run(propagator, times, burns, orbit=orbit, mode="ephemeris")
    seen = []
    called = run(
        propagator,
        times,
        burns,
        orbit=orbit,
        mode="callback",
        callback=lambda state, _: seen.append(state),
    )
    assert len(seen) == len(times)
    again = ephemeris.trajectory.at(times[::-1] * u.s).states[::-1]
    for other in (ephemeris.pvt(), again):
        np.testing.assert_allclose(position(other), position(direct.pvt()), atol=1e-3)
        np.testing.assert_allclose(velocity(other), velocity(direct.pvt()), atol=1e-6)
    for state, expected in zip(seen, direct.pvt(), strict=True):
        np.testing.assert_allclose(position(state), position(expected), atol=1e-3)
        np.testing.assert_allclose(velocity(state), velocity(expected), atol=1e-6)
    for other in (ephemeris, called):
        np.testing.assert_allclose(
            velocity(other.final_state), velocity(direct.final_state), atol=1e-6
        )
        np.testing.assert_allclose(
            other.events["maneuver"].aux["mass after"],
            direct.events["maneuver"].aux["mass after"],
        )


@pytest.mark.parametrize("propagator", PROPAGATORS)
@pytest.mark.parametrize("mode", ["direct", "ephemeris"])
def test_burn_at_the_initial_epoch(propagator, mode):
    """Orekit ignores this one."""
    result = run(propagator, [0, 60], [burn(0)], mode=mode)
    given = tell.sample_orbit("leo2").pvt()
    np.testing.assert_allclose(jump(result.initial_state, given), 0, atol=1e-5)
    np.testing.assert_allclose(jump(result.pvt()[0], given), 10, atol=1e-5)
    assert len(result.events["maneuver"]) == 1


@pytest.mark.parametrize("propagator", PROPAGATORS)
@pytest.mark.parametrize("mode", ["direct", "ephemeris"])
def test_burn_at_the_last_time(propagator, mode):
    """Once only, and in both the sample and the final state."""
    coasting = run(propagator, [60])
    result = run(propagator, [60], [burn(60)], mode=mode)
    for state in (result.pvt()[-1], result.final_state):
        np.testing.assert_allclose(jump(state, coasting.final_state), 10, atol=1e-5)
    assert len(result.events["maneuver"]) == 1


@pytest.mark.parametrize("propagator", PROPAGATORS)
def test_backward_undoes_forward(propagator):
    """To the initial state, with burns that turn with the orbit."""
    burns = [
        tell.Maneuver(at=at * u.s, dv=dv * u.m / u.s, frame=frame, isp=ISP)
        for at, dv, frame in (
            (600, [30, 20, -10], "NTW"),
            (600, [-5, 10, 40], "LVLH"),
            (2000, [10, -20, 5], "inertial"),
        )
    ]
    orbit = ORBITS[propagator]
    start = tell.sample_orbit(orbit).pvt()
    out = run(propagator, [3000], burns, orbit=orbit).final_state
    shifted = [
        tell.Maneuver(at=b.at - 3000 * u.s, dv=b.dv, frame=b.frame, isp=b.isp)
        for b in burns
    ]
    setup = SETUPS[propagator]
    back = tell.propagate(
        out, -3000 * u.s, propagator=propagator, maneuvers=shifted, **setup
    )
    np.testing.assert_allclose(position(back.final_state), position(start), atol=0.01)
    np.testing.assert_allclose(velocity(back.final_state), velocity(start), atol=1e-5)
    table = back.events["maneuver"]
    assert np.all(np.diff(table["time"].jd) >= 0)
    np.testing.assert_allclose(table["mass after"][-1].to_value(u.kg), 100)
    assert table["mass before"][0] > table["mass after"][0]


@pytest.mark.parametrize("propagator", PROPAGATORS)
def test_two_burns_at_one_time_are_in_order(propagator):
    """The second is along the velocity that the first leaves."""
    dv = [[1000, 0, 0], [0, 1000, 0]] * u.m / u.s
    burns = [tell.Maneuver(at=60 * u.s, dv=row) for row in dv]
    together = run(propagator, [60], burns, orbit="ell1").final_state
    first = run(propagator, [60], burns[:1], orbit="ell1").final_state
    change = velocity(together) - velocity(first)
    along = velocity(first) / np.linalg.norm(velocity(first))
    np.testing.assert_allclose(change, 1000 * along, atol=1e-3)
    swapped = run(propagator, [60], burns[::-1], orbit="ell1").final_state
    assert jump(swapped, together) > 100


@pytest.mark.parametrize(("frame", "undo"), [("NTW", "inv_ntw"), ("LVLH", "inv_lvlh")])
@pytest.mark.parametrize("propagator", PROPAGATORS)
def test_axes_are_those_of_the_relative_frames(propagator, frame, undo):
    """NTW follows the velocity exactly; LVLH's axes are those of `lvlh`."""
    before = run(propagator, [700], orbit="ell1").final_state
    dv = [3, 20, -7] * u.m / u.s
    after = run(
        propagator,
        [700],
        [tell.Maneuver(at=700 * u.s, dv=dv, frame=frame)],
        orbit="ell1",
    ).final_state
    local = tell.FrameDescriptor(
        "reference spacecraft", frame, tell.FrameKind.LOCAL_ORBITAL
    )
    # A displacement has no rotation rate to allow for
    offset = tell.pvtcart(
        (dv.value * u.m, [0, 0, 0] * u.m / u.s), before.time, frame=local
    )
    moved = getattr(tell, undo)(offset, before)
    np.testing.assert_allclose(
        velocity(after) - velocity(before),
        position(moved) - position(before),
        atol=1e-5,
    )


@pytest.mark.parametrize("propagator", PROPAGATORS)
def test_inertial_axes(propagator):
    dv = [3, 20, -7] * u.m / u.s
    before = run(propagator, [700]).final_state
    after = run(
        propagator, [700], [tell.Maneuver(at=700 * u.s, dv=dv, frame="inertial")]
    ).final_state
    # ICRF and EME2000 axes differ by about 1e-7 rad
    np.testing.assert_allclose(velocity(after) - velocity(before), dv.value, atol=1e-5)


# --- mass


@pytest.mark.parametrize("propagator", PROPAGATORS)
def test_mass_is_the_force_environments(propagator):
    environment = {
        "keplerian": tell.setgravity(0, 0, mass=500 * u.kg),
        "numerical": tell.setgravity(4, 4, mass=500 * u.kg),
        "brouwer-lyddane": tell.setgravity(5, 0, mass=500 * u.kg),
        "multibody": tell.ForceEnvironment(
            point_mass_bodies=("Earth", "Moon"), mass=500 * u.kg
        ),
    }[propagator]
    result = tell.propagate(
        tell.sample_orbit("ell1").pvt(),
        2 * u.hour,
        propagator=propagator,
        forceenv=environment,
        maneuvers=[burn(600, 100), burn(1200, 200)],
        output="pvt",
    )
    table = result.events["maneuver"]
    used = teach.propellant(300 * u.m / u.s, 500 * u.kg, ISP)
    assert u.isclose(table.aux["mass before"][0], 500 * u.kg)
    assert u.isclose(table.aux["mass before"][1], table.aux["mass after"][0])
    assert u.isclose(table.aux["mass after"][-1], 500 * u.kg - used)
    assert u.allclose(table.aux["delta-v"], [100, 200] * u.m / u.s)


def test_mass_without_isp_is_unchanged():
    table = run("keplerian", [60], [burn(30, isp=None)]).events["maneuver"]
    assert np.all(table.aux["mass before"] == 100 * u.kg)
    assert np.all(table.aux["mass after"] == 100 * u.kg)


def test_lighter_spacecraft_has_more_drag():
    """The mass after a burn is the one that drag uses."""
    environment = tell.dragforce(
        tell.setgravity(2, 0), "hp", dragcoef=2.2, dragarea=10.0
    )
    low = tell.sample_orbit("leo3").pvt()
    finals = [
        tell.propagate(
            low,
            6 * u.hour,
            propagator="numerical",
            forceenv=environment,
            maneuvers=[
                # A tiny burn, with an isp so low that it uses most of the mass
                tell.Maneuver(at=0 * u.s, dv=[0, 1e-3, 0] * u.m / u.s, isp=isp)
            ],
            output="pvt",
        ).final_state
        for isp in (None, 1e-4 * u.s)
    ]
    energy = [
        np.linalg.norm(velocity(final)) ** 2 / 2
        - tell.DEFAULT_EARTH_MU.to_value(u.m**3 / u.s**2)
        / np.linalg.norm(position(final))
        for final in finals
    ]
    assert energy[1] < energy[0]


# --- a transfer


@pytest.mark.parametrize("propagator", ["keplerian", "numerical"])
def test_hohmann_transfer(propagator):
    """From a circular orbit to the one the two-body formulas give."""
    r1, r2 = 7000 * u.km, 42164 * u.km
    speed = np.sqrt(tell.DEFAULT_EARTH_MU / r1).to(u.km / u.s)
    start = tell.pvtcart(
        ([7000, 0, 0] * u.km, [0, speed.value, 0] * u.km / u.s),
        tell.abstime("2025-01-01"),
        frame=EME2000,
    )
    plan = teach.hohmann(r1, r2)
    result = tell.propagate(
        start,
        [0, plan.time.to_value(u.s), 86400] * u.s,
        propagator=propagator,
        forceenv=tell.setgravity(0, 0),
        maneuvers=[
            burn(0, plan.burns[0].to_value(u.m / u.s)),
            burn(plan.time.to_value(u.s), plan.burns[1].to_value(u.m / u.s)),
        ],
        output="pvt",
    )
    final = result.pvt()[1:]
    radius = np.linalg.norm(position(final), axis=1)
    np.testing.assert_allclose(radius, r2.to_value(u.m), rtol=1e-8)
    np.testing.assert_allclose(
        np.linalg.norm(velocity(final), axis=1),
        np.sqrt(tell.DEFAULT_EARTH_MU / r2).to_value(u.m / u.s),
        rtol=1e-8,
    )
    table = result.events["maneuver"]
    assert u.isclose(table.aux["delta-v"].sum(), plan.total)
    used = table.aux["mass before"][0] - table.aux["mass after"][-1]
    assert u.isclose(used, teach.propellant(plan.total, 100 * u.kg, ISP))


# --- with events and derivatives


def test_reentry_after_a_deorbit_burn_and_no_burn_after_it():
    result = tell.propagate(
        tell.sample_orbit("leo2"),
        [1, 2, 3] * u.hour,
        maneuvers=[burn(600, -300), burn(2.9 * 3600)],
        output="pvt",
    )
    assert result.termination_reason == "reentry"
    assert len(result.events["maneuver"]) == 1


def test_apsides_after_a_burn():
    """The orbit events see the new orbit."""
    result = run("numerical", [9000], [burn(100, 200)], events={"apsis": True})
    radii = np.linalg.norm(position(result.events["apsis"]), axis=1)
    assert np.ptp(radii) > 500e3


@pytest.mark.parametrize("propagator", ["numerical", "multibody"])
@pytest.mark.parametrize("mode", ["direct", "ephemeris"])
def test_stm_across_an_inertial_burn(propagator, mode):
    burns = [
        tell.Maneuver(at=at * u.s, dv=[200, -100, 50] * u.m / u.s, frame="inertial")
        for at in (0, 1000, 2000)
    ]
    start = tell.sample_orbit("ell1").pvt()
    times = [1000, 2000] * u.s
    options = {**SETUPS[propagator], "propagator": propagator, "output": "pvt"}

    def final(offset):
        moved = tell.pvtcart(
            (
                start.position_vector + offset[:3] * u.m,
                start.velocity_vector + offset[3:] * u.m / u.s,
            ),
            start.time,
            frame=start.frame,
        )
        states = tell.propagate(
            moved, times, maneuvers=burns, include_init=False, **options
        ).pvt()
        return np.hstack([position(states), velocity(states)])

    result = tell.propagate(
        start,
        times,
        maneuvers=burns,
        events={"stm": True},
        include_init=False,
        mode=mode,
        **options,
    )
    for column, step in ((0, 10.0), (4, 0.01)):
        offset = np.zeros(6)
        offset[column] = step
        expected = (final(offset) - final(-offset)) / (2 * step)
        for row in (0, 1):
            np.testing.assert_allclose(
                result.derivatives.stm[row][:, column],
                expected[row],
                rtol=1e-4,
                atol=1e-4 * np.abs(expected[row]).max(),
            )


@pytest.mark.parametrize("propagator", ["keplerian", "brouwer-lyddane"])
def test_analytic_derivatives_are_refused(propagator):
    with pytest.raises(ValueError, match="derivatives aren't supported"):
        run(propagator, [60], [burn(30, frame="inertial")], events={"stm": True})


@pytest.mark.parametrize("propagator", ["numerical", "multibody"])
def test_derivatives_with_a_turning_burn_are_refused(propagator):
    with pytest.raises(ValueError, match="inertial"):
        run(propagator, [60], [burn(30)], events={"stm": True})


def test_failed_mean_conversion_is_explained():
    with pytest.raises(ValueError, match="use propagator='numerical'"):
        run("brouwer-lyddane", [3000, 6000], [burn(0), burn(3000), burn(3600)])


# --- requests


def test_absolute_times_and_a_single_maneuver():
    epoch = tell.sample_orbit("leo2").time
    at = epoch + 60 * u.s
    for when in (at, at.utc.isot, 60 * u.s, 1 * u.min):
        result = run(
            "keplerian", [120], tell.Maneuver(at=when, dv=[0, 1, 0] * u.m / u.s)
        )
        when = result.events["maneuver"].time[0]
        assert abs((when - at).to_value(u.s)) < 1e-3


def test_burns_past_the_end_are_not_applied():
    result = run("keplerian", [60], [burn(61)])
    assert result.events["maneuver"] is None
    np.testing.assert_allclose(
        velocity(result.final_state), velocity(run("keplerian", [60]).final_state)
    )


@pytest.mark.parametrize("propagator", PROPAGATORS)
@pytest.mark.parametrize("direction", [1, -1])
def test_burn_on_the_wrong_side_of_the_epoch(propagator, direction):
    with pytest.raises(ValueError, match="initial epoch"):
        run(propagator, [direction * 60], [burn(-direction * 30)])


def test_no_maneuvers_changes_nothing():
    assert "maneuver" not in run("keplerian", [60]).events
    assert "maneuver" not in run("keplerian", [60], []).events


def test_table_output():
    result = tell.propagate(
        tell.sample_orbit("leo2"), 1 * u.hour, maneuvers=[burn(600), burn(1200)]
    )
    table = result.events["maneuver"]
    assert len(table) == 2
    assert table["delta-v"].unit == u.m / u.s
    assert table["mass after"].unit == u.kg


@pytest.mark.parametrize("propagator", ["dsst", "sgp4"])
def test_unsupported_propagators(propagator):
    with pytest.raises(ValueError, match="maneuvers aren't supported"):
        tell.propagate(
            tell.sample_orbit("leo2"),
            1 * u.hour,
            propagator=propagator,
            forceenv=tell.setgravity(2, 0),
            maneuvers=[burn(60)],
        )


def test_prepared_generator_is_refused():
    generator = tell.prepare(tell.sample_orbit("leo2"), 1 * u.hour)
    with pytest.raises(ValueError, match="prepared generator"):
        tell.propagate(generator, 1 * u.min, maneuvers=[burn(30)])


@pytest.mark.parametrize("wrong", [5, "burn", [{"at": 60 * u.s}]])
def test_maneuvers_must_be_maneuvers(wrong):
    with pytest.raises(TypeError, match="tell.Maneuver"):
        run("keplerian", [60], wrong)


DV = [0, 1, 0] * u.m / u.s


@pytest.mark.parametrize(
    ("options", "error", "match"),
    [
        ({"at": 60, "dv": DV}, TypeError, "duration"),
        ({"at": 60 * u.m, "dv": DV}, u.UnitConversionError, "time"),
        ({"at": [1, 2] * u.s, "dv": DV}, ValueError, "single"),
        ({"at": np.nan * u.s, "dv": DV}, ValueError, "finite"),
        ({"at": 1 * u.s, "dv": [0, 1, 0]}, TypeError, "speed"),
        ({"at": 1 * u.s, "dv": [0, 1, 0] * u.m}, u.UnitConversionError, "speed"),
        ({"at": 1 * u.s, "dv": 5 * u.m / u.s}, ValueError, "three"),
        ({"at": 1 * u.s, "dv": [0, np.inf, 0] * u.m / u.s}, ValueError, "finite"),
        ({"at": 1 * u.s, "dv": DV, "frame": "TNW"}, ValueError, "'NTW'"),
        ({"at": 1 * u.s, "dv": DV, "isp": 300}, TypeError, "isp"),
        ({"at": 1 * u.s, "dv": DV, "isp": 0 * u.s}, ValueError, "positive"),
    ],
)
def test_maneuver_checks_its_arguments(options, error, match):
    with pytest.raises(error, match=match):
        tell.Maneuver(**options)


def test_maneuver_is_independent_of_its_arguments_and_pickles():
    dv = [0, 1, 0] * u.m / u.s
    one = tell.Maneuver(at=1 * u.min, dv=dv, isp=ISP)
    dv[1] = 5 * u.m / u.s
    assert one.dv[1] == 1 * u.m / u.s
    with pytest.raises(ValueError, match="read-only"):
        one.dv[1] = 5 * u.m / u.s
    copy = pickle.loads(pickle.dumps(one))
    assert copy.at == one.at and copy.frame == one.frame and copy.isp == one.isp
    assert np.all(copy.dv == one.dv)
