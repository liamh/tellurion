"""Burns with thrust, of finite length, in propagation (#336)."""

import itertools
import pickle

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell
from tellurion import teach

G0 = 9.80665  # m/s²
MU = teach.gravity_coefficients(2).meta["mu"].to_value(u.m**3 / u.s**2)
ISP = 300 * u.s
MASS = 1000.0  # kg
POINT_MASS = tell.setgravity(0, 0, mass=MASS * u.kg)
PIECES = [
    (30 * u.s, [0, 800, -400] * u.N),
    (100 * u.s, [400] * u.N),
    (60 * u.s, [400, -400] * u.N),
]


def burn(at=1000.0, along=100.0, thrust=400.0, **options):
    """A burn along the velocity; ``at`` in s, ``along`` in m/s, ``thrust`` in N."""
    options.setdefault("isp", ISP)
    return tell.Maneuver(
        at=at * u.s, dv=[0, along, 0] * u.m / u.s, thrust=thrust * u.N, **options
    )


def profile(at=1000.0, pieces=PIECES, **options):
    options = {"isp": ISP, "direction": [0, 1, 0]} | options
    return tell.Maneuver(at=at * u.s, thrust=pieces, **options)


def start():
    return tell.sample_orbit("leo2").pvt()


def run(times, maneuvers, initial=None, forceenv=POINT_MASS, **options):
    return tell.propagate(
        start() if initial is None else initial,
        np.asarray(times, dtype=float) * u.s,
        propagator="numerical",
        maneuvers=maneuvers,
        output="pvt",
        forceenv=forceenv,
        include_init=False,
        **options,
    )


def vector(pvt):
    """Position (m) and velocity (m/s), six numbers per state."""
    return np.concatenate(
        [pvt.position_vector.to_value(u.m), pvt.velocity_vector.to_value(u.m / u.s)],
        axis=-1,
    )


def assert_same_state(one, other, meters=1e-3):
    difference = np.abs(vector(one) - vector(other))
    assert difference[..., :3].max() < meters
    assert difference[..., 3:].max() < meters * 1e-3


def done(result, name):
    column = result.events["maneuver"].aux[name]
    return column.value


def burnout_mass(dv, mass=MASS, isp=300.0):
    return mass * np.exp(-dv / (G0 * isp))


def duration(dv, thrust=400.0, mass=MASS, isp=300.0):
    return (mass - burnout_mass(dv, mass, isp)) * G0 * isp / thrust


# --- how long it lasts, and what it uses


@pytest.mark.parametrize("thrust", [10.0, 400.0, 1e5])
def test_rocket_equation(thrust):
    result = run([8000], [burn(thrust=thrust, along=40)])
    np.testing.assert_allclose(done(result, "mass before"), MASS, rtol=1e-12)
    np.testing.assert_allclose(done(result, "mass after"), burnout_mass(40), rtol=1e-11)
    np.testing.assert_allclose(done(result, "delta-v"), 40, rtol=1e-8)
    np.testing.assert_allclose(
        done(result, "duration"), duration(40, thrust), rtol=1e-9
    )
    ended = result.events["maneuver"].time[0] - result.start_time
    np.testing.assert_allclose(
        ended.to_value(u.s), 1000 + duration(40, thrust), atol=1e-6
    )


def test_duration_of_an_impulsive_burn_is_zero():
    impulsive = tell.Maneuver(at=10 * u.s, dv=[0, 10, 0] * u.m / u.s)
    result = run([5000], [impulsive, burn()])
    np.testing.assert_allclose(done(result, "duration"), [0, duration(100)], rtol=1e-9)


@pytest.mark.parametrize(
    "frame, dv",
    # As the burn turns the velocity, NTW axes turn with it, and a part along
    # the angular momentum turns LVLH ones. So those don't have this limit.
    [("NTW", [0, 90, 0]), ("LVLH", [30, 90, 0]), ("inertial", [30, 90, -40])],
)
def test_approaches_the_impulsive_burn(frame, dv):
    dv = dv * u.m / u.s
    options = {"at": 1000 * u.s, "dv": dv, "isp": ISP, "frame": frame}
    impulsive = vector(run([4000], [tell.Maneuver(**options)]).final_state)
    misses = [
        np.linalg.norm(
            vector(run([4000], [tell.Maneuver(thrust=f * u.N, **options)]).final_state)
            - impulsive
        )
        for f in (1e4, 1e5, 1e6)
    ]
    # In proportion to how long the burn lasts
    np.testing.assert_allclose(np.divide(misses[:-1], misses[1:]), 10, rtol=0.05)


# --- the motion, against an independent integration


def integrate(force, seconds, frame, direction, at=1000.0):
    """Two-body motion with thrust ``force(t)`` (N), by Runge-Kutta.

    ``seconds`` has how long each smooth piece of the burn lasts.
    """
    direction = np.asarray(direction) / np.linalg.norm(direction)

    def rates(time, y, thrusting):
        r, v, mass = y[:3], y[3:6], y[6]
        axes = np.eye(3)
        if frame != "inertial":
            w = np.cross(r, v)
            w /= np.linalg.norm(w)
            if frame == "NTW":
                t = v / np.linalg.norm(v)
                axes = np.array([np.cross(t, w), t, w])
            else:
                n = r / np.linalg.norm(r)
                axes = np.array([n, np.cross(w, n), w])
        f = force(time - at) if thrusting else 0.0
        gravity = -MU * r / np.linalg.norm(r) ** 3
        acceleration = gravity + f / mass * (direction @ axes)
        return np.array([*v, *acceleration, -f / (G0 * 300)])

    y = np.append(vector(start()), MASS)
    ends = [0, at, *(at + end for end in np.cumsum(seconds)), 4000]
    for index, (begin, end) in enumerate(itertools.pairwise(ends)):
        thrusting = 0 < index <= len(seconds)
        count = int(np.ceil((end - begin) / 5))
        h = (end - begin) / count
        for time in begin + h * np.arange(count):
            # Just inside the piece, where the thrust at its ends is its own
            k1 = rates(time + 1e-9, y, thrusting)
            k2 = rates(time + h / 2, y + h / 2 * k1, thrusting)
            k3 = rates(time + h / 2, y + h / 2 * k2, thrusting)
            k4 = rates(time + h - 1e-9, y + h * k3, thrusting)
            y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return y


@pytest.mark.parametrize("frame", ["NTW", "LVLH", "inertial"])
def test_motion_matches_an_independent_integration(frame):
    dv = np.array([30.0, 90.0, -40.0])
    maneuver = tell.Maneuver(
        at=1000 * u.s, dv=dv * u.m / u.s, isp=ISP, frame=frame, thrust=400 * u.N
    )
    result = run([4000], [maneuver])
    seconds = duration(np.linalg.norm(dv))
    expected = integrate(lambda t: 400.0, [seconds], frame, dv)
    np.testing.assert_allclose(vector(result.final_state), expected[:6], atol=2e-3)
    np.testing.assert_allclose(done(result, "mass after"), expected[6], rtol=1e-9)


def test_profile_matches_an_independent_integration():
    def force(t):
        if t < 30:
            return 800 * (t / 30) - 400 * (t / 30) ** 2
        return 400.0 if t < 130 else 400 - 400 * (t - 130) / 60

    result = run([4000], [profile(frame="LVLH", direction=[1, 2, 3])])
    expected = integrate(force, [30, 100, 60], "LVLH", [1, 2, 3])
    np.testing.assert_allclose(vector(result.final_state), expected[:6], atol=2e-3)


@pytest.mark.slow
def test_low_thrust_spiral():
    """The delta-v of a slow spiral is the difference of the circular speeds."""
    days = 20
    initial = tell.kepler(
        {
            "sma": 7000 * u.km,
            "ecc": 0,
            "inc": 0 * u.deg,
            "raan": 0 * u.deg,
            "argper": 0 * u.deg,
            "ma": 0 * u.deg,
        },
        tell.abstime("2025-01-01"),
    )
    env = tell.setgravity(0, 0, mass=100 * u.kg)
    spiral = profile(0, [(days * u.day, [0.05] * u.N)], isp=1600 * u.s)
    result = run([days * 86400], [spiral], initial, env)
    used = 0.05 * days * 86400 / (1600 * G0)
    expected = 1600 * G0 * np.log(100 / (100 - used))
    np.testing.assert_allclose(done(result, "delta-v"), expected, rtol=1e-8)
    r = np.linalg.norm(vector(result.final_state)[:3])
    change = np.sqrt(MU / 7e6) - np.sqrt(MU / r)
    np.testing.assert_allclose(change, expected, rtol=2e-3)


# --- ramps and profiles


def test_ramps_are_the_same_burn_as_a_profile():
    ramped = run([4000], [burn(ramp=[20, 40] * u.s)])
    flat = duration(100) - 30
    np.testing.assert_allclose(done(ramped, "duration"), flat + 60, rtol=1e-9)
    np.testing.assert_allclose(
        done(ramped, "mass after"), burnout_mass(100), rtol=1e-11
    )
    pieces = [
        (20 * u.s, [0, 400] * u.N),
        (flat * u.s, [400] * u.N),
        (40 * u.s, [400, -400] * u.N),
    ]
    assert_same_state(
        run([4000], [profile(pieces=pieces)]).final_state, ramped.final_state
    )


def test_one_ramp_is_for_both_ends():
    one = run([4000], [burn(ramp=0.5 * u.min)]).final_state
    two = run([4000], [burn(ramp=[30, 30] * u.s)]).final_state
    np.testing.assert_array_equal(vector(one), vector(two))


def test_a_ramp_can_be_zero():
    plain = run([4000], [burn()]).final_state
    assert_same_state(run([4000], [burn(ramp=0 * u.s)]).final_state, plain)
    result = run([4000], [burn(ramp=[0, 40] * u.s)])
    np.testing.assert_allclose(done(result, "duration"), duration(100) + 20, rtol=1e-9)


def test_profile_uses_its_impulse():
    result = run([4000], [profile()])
    used = 60000 / (300 * G0)  # 8,000 + 40,000 + 12,000 N s
    np.testing.assert_allclose(MASS - done(result, "mass after"), used, rtol=1e-9)
    np.testing.assert_allclose(
        done(result, "delta-v"), 300 * G0 * np.log(MASS / (MASS - used)), rtol=1e-9
    )
    np.testing.assert_allclose(done(result, "duration"), 190, rtol=1e-9)


def test_profile_with_a_pause_is_two_burns():
    pieces = [(50 * u.s, [400] * u.N), (500 * u.s, [0] * u.N), (1 * u.min, [200] * u.N)]
    once = run([4000], [profile(pieces=pieces)])
    twice = run([4000], [profile(pieces=pieces[:1]), profile(1550, pieces=pieces[2:])])
    assert_same_state(once.final_state, twice.final_state)


def test_length_of_direction_does_not_matter():
    one = run([4000], [profile()]).final_state
    assert_same_state(run([4000], [profile(direction=(0, 7, 0))]).final_state, one)


# --- when it starts and ends


@pytest.mark.parametrize("thrust", [400.0, 1e5])
def test_burn_at_the_initial_epoch(thrust):
    result = run([0, 4000], [burn(0, thrust=thrust)])
    assert_same_state(result.pvt()[0], start())
    np.testing.assert_allclose(
        done(result, "mass after"), burnout_mass(100), rtol=1e-10
    )


def test_modes_agree_during_a_burn():
    times = [0, 900, 1000, 1010, 1100, 1200, 1250, 2000, 4000]
    burns = [burn(0), burn(1000, ramp=30 * u.s), profile(1900)]
    direct = run(times, burns)
    ephemeris = run(times, burns, mode="ephemeris")
    seen = []
    run(times, burns, mode="callback", callback=lambda state, _: seen.append(state))
    assert_same_state(ephemeris.pvt(), direct.pvt())
    again = ephemeris.trajectory.at(times[::-1] * u.s).states[::-1]
    assert_same_state(again, direct.pvt())
    for state, expected in zip(seen, direct.pvt(), strict=True):
        assert_same_state(state, expected)
    # Sampling doesn't change the burns
    assert_same_state(run(times[-1:], burns).final_state, direct.final_state)


def test_run_that_ends_during_a_burn():
    whole = run([1000, 1100, 4000], [burn()])
    cut = run([1100], [burn()])
    assert_same_state(cut.final_state, whole.pvt()[1])
    assert_same_state(cut.events["maneuver"][0], cut.final_state)
    np.testing.assert_allclose(done(cut, "duration"), 100, rtol=1e-9)
    after = MASS - 400 * 100 / (300 * G0)
    np.testing.assert_allclose(done(cut, "mass after"), after, rtol=1e-10)
    np.testing.assert_allclose(
        done(cut, "delta-v"), 300 * G0 * np.log(MASS / after), rtol=1e-9
    )


def test_run_that_ends_with_the_burn():
    end = 1000 + duration(100)
    result = run([end], [burn()])
    np.testing.assert_allclose(done(result, "delta-v"), 100, rtol=1e-8)
    assert_same_state(result.final_state, run([end, 4000], [burn()]).pvt()[0])


def test_event_that_stops_the_run_during_a_burn():
    result = run(
        [50000],
        [burn(10, along=-3000, thrust=2000)],
        events={"altitude": {"at": 300 * u.km, "direction": "down", "stop": True}},
    )
    assert result.termination_reason != "completed"
    assert 0 < done(result, "delta-v")[0] < 3000
    assert_same_state(result.events["maneuver"][0], result.final_state)


@pytest.mark.parametrize("at", [4000, 5000])
def test_burn_past_the_end_does_not_start(at):
    assert run([4000], [burn(at)]).events["maneuver"] is None


@pytest.mark.parametrize(
    "burns",
    [
        [burn(frame="LVLH", ramp=30 * u.s)],
        [profile()],
        [
            burn(0),
            tell.Maneuver(at=700 * u.s, dv=[5, 9, 2] * u.m / u.s, isp=ISP),
            profile(2000),
            burn(3000),
        ],
    ],
    ids=["ramped", "profile", "several"],
)
def test_backward_undoes_forward(burns):
    forward = run([500, 1100, 2100, 5000], burns)
    final = done(forward, "mass after")[-1]
    shifted = [
        tell.Maneuver(
            at=b.at - 5000 * u.s,
            **{
                name: getattr(b, name)
                for name in ("dv", "frame", "isp", "thrust", "ramp", "direction")
            },
        )
        for b in burns
    ]
    back = run(
        [-2900, -3900, -4500, -5000],
        shifted,
        forward.final_state,
        tell.setgravity(0, 0, mass=final * u.kg),
    )
    assert_same_state(back.pvt()[:3], forward.pvt()[2::-1], meters=0.01)
    for name in ("delta-v", "mass before", "mass after", "duration"):
        np.testing.assert_allclose(done(back, name), done(forward, name), rtol=1e-7)
    assert_same_state(back.events["maneuver"], forward.events["maneuver"], meters=0.01)
    if burns[0].at > 0 * u.s:
        assert_same_state(back.final_state, start(), meters=0.01)


def test_backward_run_that_ends_during_a_burn():
    forward = run([1100, 4000], [burn()])
    back = run(
        [-2900],
        [burn(-3000)],
        forward.final_state,
        tell.setgravity(0, 0, mass=burnout_mass(100) * u.kg),
    )
    assert_same_state(back.final_state, forward.pvt()[0], meters=0.01)
    np.testing.assert_allclose(done(back, "duration"), duration(100) - 100, rtol=1e-7)


def test_backward_run_must_start_after_the_burn():
    with pytest.raises(ValueError, match="still going on at the initial epoch"):
        run([-1000], [burn(-50)])


# --- with other burns


def test_mass_carries_over():
    result = run([6000], [burn(1000), burn(3000)])
    np.testing.assert_allclose(
        done(result, "mass after"), [burnout_mass(100), burnout_mass(200)], rtol=1e-10
    )
    second = duration(100, mass=burnout_mass(100))
    np.testing.assert_allclose(
        done(result, "duration"), [duration(100), second], rtol=1e-9
    )


MIDDLE = start().time.unix + 1100  # of a burn at 1000 s


def impulse(at):
    return tell.Maneuver(at=at, dv=[0, 10, 0] * u.m / u.s)


def test_burn_just_as_another_ends():
    result = run([4000], [profile(), profile(1190), impulse(1380 * u.s)])
    np.testing.assert_allclose(done(result, "duration"), [190, 190, 0], rtol=1e-9)


@pytest.mark.parametrize(
    "other",
    [
        burn(1000),
        burn(1100),
        impulse(1000 * u.s),
        impulse(1100 * u.s),
        impulse({"condition": lambda state: state.time.unix - MIDDLE}),
    ],
    ids=["same start", "overlap", "impulse at start", "impulse", "event"],
)
def test_overlapping_burns_are_refused(other):
    with pytest.raises(ValueError, match="overlap"):
        run([4000], [other, burn()])


@pytest.mark.parametrize("other", [burn(-3100), impulse(-2900 * u.s)])
def test_overlapping_burns_are_refused_backward(other):
    with pytest.raises(ValueError, match="overlap"):
        run([-4000], [burn(-3000), other])


def test_burn_at_an_event_waits_for_the_end_of_this_one():
    initial = tell.sample_orbit("ell1").pvt()
    apogee = impulse({"apsis": {"which": "both"}})
    result = run([86400], [burn(1000), apogee], initial)
    assert len(result.events["maneuver"]) == 2
    np.testing.assert_allclose(done(result, "delta-v"), [100, 10], rtol=1e-8)


# --- derivatives


@pytest.mark.parametrize("mode", ["direct", "ephemeris"])
@pytest.mark.parametrize("maneuver", [burn, profile])
def test_stm_across_an_inertial_burn(maneuver, mode):
    options = {"frame": "inertial"}
    if maneuver is burn:
        options["ramp"] = 30 * u.s
    times = [900, 1100, 2000]
    initial = start()
    base = vector(initial)
    result = run(times, [maneuver(**options)], events={"stm": True}, mode=mode)

    def moved(column, step):
        y = base.copy()
        y[column] += step
        pvt = tell.pvtcart(
            [*(y[:3] * 1e-3), *(y[3:] * 1e-3)], initial.time, frame=initial.frame
        )
        return vector(run(times, [maneuver(**options)], pvt).pvt())

    for column in range(6):
        step = 10.0 if column < 3 else 0.01
        expected = (moved(column, step) - moved(column, -step)) / (2 * step)
        for row in range(len(times)):
            np.testing.assert_allclose(
                result.derivatives.stm[row][:, column],
                expected[row],
                atol=2e-5 * np.abs(expected[row]).max(),
            )


def test_derivatives_with_a_turning_burn_are_refused():
    with pytest.raises(ValueError, match="inertial"):
        run([60], [burn(30)], events={"stm": True})


# --- arguments


@pytest.mark.parametrize(
    "propagator, forceenv",
    [
        ("keplerian", None),
        ("brouwer-lyddane", tell.setgravity(5, 0)),
        (
            "multibody",
            tell.ForceEnvironment(point_mass_bodies=("Sun", "Earth", "Moon")),
        ),
    ],
)
def test_only_numerical(propagator, forceenv):
    with pytest.raises(ValueError, match="thrust isn't supported"):
        tell.propagate(
            start(),
            1 * u.hour,
            propagator=propagator,
            maneuvers=[burn()],
            forceenv=forceenv,
        )


def test_ramps_that_deliver_too_much():
    with pytest.raises(ValueError, match="ramps of a maneuver deliver more"):
        run([4000], [burn(along=1, ramp=30 * u.s)])


def test_profile_that_needs_too_much_propellant():
    with pytest.raises(ValueError, match="whole mass"):
        run([40000], [profile(pieces=[(8000 * u.s, [400] * u.N)])])


def test_burn_that_is_too_short():
    with pytest.raises(ValueError, match="less than 1 ms"):
        run([4000], [burn(thrust=1e12)])


DV = [0, 10, 0] * u.m / u.s
FORCE = 400 * u.N
ALONG = [0, 1, 0]


@pytest.mark.parametrize(
    "options, error, match",
    [
        ({}, ValueError, "needs dv"),
        ({"dv": DV, "thrust": FORCE, "isp": None}, ValueError, "needs isp"),
        ({"thrust": FORCE}, ValueError, "needs dv"),
        ({"dv": 0 * DV, "thrust": FORCE}, ValueError, "isn't zero"),
        ({"dv": DV, "thrust": 400}, TypeError, "units of force"),
        ({"dv": DV, "thrust": 400 * u.kg}, u.UnitConversionError, "force"),
        ({"dv": DV, "thrust": -FORCE}, ValueError, "positive"),
        ({"dv": DV, "thrust": [1, 2] * u.N}, ValueError, "single positive force"),
        ({"dv": DV, "ramp": 3 * u.s}, ValueError, "ramp needs thrust"),
        ({"dv": DV, "thrust": FORCE, "ramp": 3}, TypeError, "ramp"),
        ({"dv": DV, "thrust": FORCE, "ramp": -3 * u.s}, ValueError, "negative"),
        ({"dv": DV, "thrust": FORCE, "ramp": [1, 2, 3] * u.s}, ValueError, "two"),
        ({"dv": DV, "direction": ALONG}, ValueError, "only for a thrust profile"),
        (
            {"dv": DV, "thrust": FORCE, "at": {"apsis": {"which": "apogee"}}},
            ValueError,
            "can't start at an event",
        ),
        ({"thrust": PIECES}, ValueError, "needs a direction"),
        ({"thrust": PIECES, "isp": None, "direction": ALONG}, ValueError, "needs isp"),
        ({"thrust": PIECES, "dv": DV}, ValueError, "in place of dv"),
        (
            {"thrust": PIECES, "dv": DV, "direction": ALONG},
            ValueError,
            "in place of dv",
        ),
        (
            {"thrust": PIECES, "direction": ALONG, "ramp": 3 * u.s},
            ValueError,
            "ramp can't be used",
        ),
        ({"thrust": PIECES, "direction": [0, 0, 0]}, ValueError, "not all zero"),
        ({"thrust": PIECES, "direction": [0, 1]}, ValueError, "three numbers"),
        ({"thrust": PIECES, "direction": "up"}, TypeError, "three numbers"),
        ({"thrust": PIECES, "direction": DV}, TypeError, "without units"),
        ({"thrust": [], "direction": ALONG}, ValueError, "for each piece"),
        ({"thrust": [30 * u.s], "direction": ALONG}, (TypeError, ValueError), "piece"),
        (
            {"thrust": [(0 * u.s, [1] * u.N)], "direction": ALONG},
            ValueError,
            "at least 1 ms",
        ),
        ({"thrust": [(1 * u.s, [1])], "direction": ALONG}, TypeError, "force"),
        ({"thrust": [(1 * u.s, 1 * u.N)], "direction": ALONG}, ValueError, "a list"),
        ({"thrust": [(1 * u.s, [0] * u.N)], "direction": ALONG}, ValueError, "some"),
        (
            {"thrust": [(1 * u.s, [1, -2] * u.N)], "direction": ALONG},
            ValueError,
            "piece 1 goes below zero",
        ),
        (  # zero at both ends, and negative between them
            {"thrust": [(1 * u.s, [0, -1, 1] * u.N)], "direction": ALONG},
            ValueError,
            "below zero",
        ),
    ],
)
def test_maneuver_checks_its_arguments(options, error, match):
    with pytest.raises(error, match=match):
        tell.Maneuver(**({"at": 1 * u.min, "isp": ISP} | options))


def test_maneuver_is_independent_of_its_arguments_and_pickles():
    force, direction = [0, 400] * u.N, np.array([0.0, 1.0, 0.0])
    maneuver = profile(pieces=[(30 * u.s, force)], direction=direction)
    force[1] = 0 * u.N
    direction[1] = 0
    for copy in (maneuver, pickle.loads(pickle.dumps(maneuver))):
        assert copy.thrust[0][1][1] == 400 * u.N
        assert copy.direction[1] == 1
    again = pickle.loads(pickle.dumps(burn(ramp=30 * u.s)))
    assert list(again.ramp) == [30 * u.s, 30 * u.s]
