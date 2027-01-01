"""Burns that run only while ``when`` says so (#354)."""

import pickle

import astropy.units as u
import numpy as np
import pytest
from test_finite_burn import (
    G0,
    MASS,
    MU,
    PIECES,
    assert_same_state,
    burn,
    burnout_mass,
    done,
    duration,
    profile,
    run,
    start,
)

import tellurion as tell

ELECTRIC = tell.setgravity(0, 0, mass=100 * u.kg)


def always(state):
    return True


def never(state):
    return False


def between(*windows):
    """True in each of these windows, in seconds since the start."""
    begin = start().time

    def when(state):
        t = (state.time - begin).to_value(u.s)
        # A value that crosses zero at the ends of the windows
        return max(min(t - first, last - t) for first, last in windows)

    return {"when": when, "check every": 5 * u.s}


def circular(sma, inc):
    return tell.kepler(
        {
            "sma": sma * u.km,
            "ecc": 1e-5,
            "inc": inc * u.deg,
            "raan": 0 * u.deg,
            "argper": 0 * u.deg,
            "ma": 0 * u.deg,
        },
        tell.abstime("2025-01-01T00:00:00"),
    )


def electric(days, thrust=0.05, direction=(0, 1, 0), **options):
    return tell.Maneuver(
        at=0 * u.s,
        direction=list(direction),
        isp=1600 * u.s,
        thrust=[(days * u.day, [thrust] * u.N)],
        **options,
    )


def electric_dv(days, thrust=0.05):
    exhaust = G0 * 1600
    return -exhaust * np.log(1 - thrust * days * 86400 / exhaust / 100)


# --- always and never


@pytest.mark.parametrize("make", [burn, profile])
def test_always_true_changes_nothing(make):
    plain, conditional = (run([1100, 5000], [make(when=w)]) for w in (None, always))
    assert_same_state(plain.pvt(), conditional.pvt())
    for name in ("mass after", "duration", "delta-v"):
        np.testing.assert_allclose(
            done(plain, name), done(conditional, name), rtol=1e-9
        )


def test_never_true_is_no_burn():
    result = run([5000], [burn(when=never)])
    assert_same_state(result.final_state, run([5000], None).final_state)
    assert result.events["maneuver"] is None


# --- the clock stops


def test_dv_is_delivered_across_pauses():
    windows = [(1100, 1200), (1500, 1550), (2000, 9000)]
    result = run([8000], [burn(when=between(*windows))])
    np.testing.assert_allclose(done(result, "delta-v"), 100, rtol=1e-8)
    np.testing.assert_allclose(done(result, "mass after"), burnout_mass(100), rtol=1e-9)
    np.testing.assert_allclose(done(result, "duration"), duration(100), rtol=1e-8)
    ended = (result.events["maneuver"].time[0] - result.start_time).to_value(u.s)
    np.testing.assert_allclose(ended, 2000 + duration(100) - 150, atol=1e-5)


def test_pauses_are_the_same_as_separate_burns():
    """The pieces of a profile, each paused partway, and the thrust in each."""
    windows = [(1000, 1010), (1100, 1180), (1300, 9000)]
    paused = run([1600], [profile(when=between(*windows))])
    # The same thrust written out by hand, with the parts cut at 10 and 90 s
    rise = np.polynomial.Polynomial(PIECES[0][1].value)
    first = [float(c) for c in rise(np.polynomial.Polynomial([0, 1 / 3])).coef]
    second = [float(c) for c in rise(np.polynomial.Polynomial([1 / 3, 2 / 3])).coef]
    parts = [
        profile(1000, [(10 * u.s, first * u.N)]),
        profile(1100, [(20 * u.s, second * u.N), (60 * u.s, [400] * u.N)]),
        profile(1300, [(40 * u.s, [400] * u.N), PIECES[2]]),
    ]
    by_hand = run([1600], parts)
    assert_same_state(paused.final_state, by_hand.final_state)
    np.testing.assert_allclose(done(paused, "duration"), [190], atol=1e-5)
    np.testing.assert_allclose(
        done(paused, "mass after"), done(by_hand, "mass after")[-1:], rtol=1e-10
    )


def test_pause_exactly_between_two_pieces():
    result = run([3000], [profile(when=between((900, 1030), (1200, 9000)))])
    ended = (result.events["maneuver"].time[0] - result.start_time).to_value(u.s)
    np.testing.assert_allclose(ended, 1200 + 160, atol=1e-5)
    np.testing.assert_allclose(done(result, "duration"), [190], atol=1e-5)


def test_switch_off_exactly_at_the_end():
    result = run([3000], [profile(when=between((900, 1190), (2000, 9000)))])
    np.testing.assert_allclose(done(result, "duration"), [190], atol=1e-5)
    np.testing.assert_allclose(
        done(result, "mass after"), MASS - 60000 / (G0 * 300), rtol=1e-9
    )


@pytest.mark.parametrize("at", [0.0, 1000.0])
def test_starts_while_off(at):
    waited = run([5000], [burn(at, when=between((1400, 9000)))])
    assert_same_state(waited.final_state, run([5000], [burn(1400)]).final_state)
    np.testing.assert_allclose(done(waited, "duration"), duration(100), rtol=1e-8)


@pytest.mark.parametrize("at", [0, 1400])
def test_starts_exactly_when_it_may(at):
    """Also at the start of the run, where the function is exactly zero."""
    result = run([5000], [burn(at, when=between((at, 9000)))])
    assert_same_state(result.final_state, run([5000], [burn(at)]).final_state)


@pytest.mark.parametrize("at", [0, 1400])
def test_starts_exactly_when_it_no_longer_may(at):
    result = run([5000], [burn(at, when=between((-100, at), (2000, 9000)))])
    assert_same_state(result.final_state, run([5000], [burn(2000)]).final_state)


@pytest.mark.parametrize("end", [1150, 1400])
def test_run_ends_during_the_burn(end):
    """While the engine is on, or while it is paused."""
    result = run([end], [burn(when=between((900, 1200), (2000, 9000)))])
    ran = min(end, 1200) - 1000
    np.testing.assert_allclose(done(result, "duration"), ran, rtol=1e-7)
    used = 400 * ran / (G0 * 300)
    np.testing.assert_allclose(done(result, "mass after"), MASS - used, rtol=1e-9)
    ended = result.events["maneuver"].time[0] - result.start_time
    np.testing.assert_allclose(ended.to_value(u.s), end, atol=1e-5)


# --- the physics


def sma(pvt):
    r = np.linalg.norm(pvt.position_vector.to_value(u.m), axis=-1)
    v = np.linalg.norm(pvt.velocity_vector.to_value(u.m / u.s), axis=-1)
    return 1 / (2 / r - v**2 / MU)


def test_off_in_every_eclipse():
    """With point-mass gravity, only thrust changes the semimajor axis."""
    result = run(
        [86400],
        [electric(0.5, when="sunlight")],
        circular(7000, 30),
        ELECTRIC,
        events={"eclipse": [True, True]},
    )
    table = result.events["sun transition"]
    labels = np.array(table.aux["eclipse"])
    sizes, times = sma(table), (table.time - result.start_time).to_value(u.s)
    enter, leave = np.flatnonzero(labels == "sp"), np.flatnonzero(labels == "ps")
    assert len(enter) == len(leave) > 10
    np.testing.assert_allclose(sizes[leave], sizes[enter], atol=0.01)  # m
    ended = (result.events["maneuver"].time[0] - result.start_time).to_value(u.s)
    lit = times[enter[1:]] < ended
    raised = sizes[enter[1:]] - sizes[leave[:-1]]
    assert lit.sum() > 5
    assert raised[lit].min() > 500  # m
    np.testing.assert_allclose(done(result, "duration"), 43200, atol=1e-4)


def test_plane_change():
    """Thrust across the orbit turns it, by the average of cos u over the arc."""
    half = np.radians(60)

    def near_node(state):
        r = state.position_vector.to_value(u.m)
        return r[0] / np.linalg.norm(r) - np.cos(half)

    orbit = circular(7000, 30)
    result = run(
        [86400],
        [electric(0.25, direction=(0, 0, 1), when=near_node)],
        orbit,
        ELECTRIC,
    )
    np.testing.assert_allclose(done(result, "duration"), 21600, atol=1e-4)
    turned = result.final_state.kepler().elements["inc"].to_value(u.deg) - 30
    speed = np.sqrt(MU / 7000e3)
    expected = np.degrees(electric_dv(0.25) / speed * np.sin(half) / half)
    # Within a part in 200: a quarter of a day isn't a whole number of arcs
    np.testing.assert_allclose(turned, expected, rtol=5e-3)


@pytest.mark.slow
def test_spiral_in_sunlight():
    """The velocity of a slow spiral falls by the delta-v."""
    result = run(
        [17 * 86400],
        [electric(10, when="sunlight")],
        circular(7000, 30),
        ELECTRIC,
    )
    dv = electric_dv(10)
    np.testing.assert_allclose(done(result, "delta-v"), dv, rtol=1e-8)
    expected = MU / (np.sqrt(MU / 7000e3) - dv) ** 2
    np.testing.assert_allclose(sma(result.final_state), expected, rtol=2e-3)
    days = result.events["maneuver"].time[0] - result.start_time
    assert 14 < days.to_value(u.day) < 16


# --- what is refused


def test_needs_thrust():
    with pytest.raises(ValueError, match="when needs thrust"):
        tell.Maneuver(at=0 * u.s, dv=[0, 1, 0] * u.m / u.s, when="sunlight")


@pytest.mark.parametrize("when", ["eclipse", True, 3, {"when": "sunlight"}])
def test_bad_when(when):
    with pytest.raises(ValueError, match="'sunlight' or a function"):
        burn(when=when)


@pytest.mark.parametrize(
    "when", [{}, {"check every": 5 * u.s}, {"when": always, "stop": True}]
)
def test_bad_dictionary(when):
    with pytest.raises(ValueError, match="under 'when'"):
        burn(when=when)


def test_bad_interval():
    with pytest.raises(ValueError, match="check every"):
        run([5000], [burn(when={"when": always, "check every": -5 * u.s})])


def test_backward_run():
    with pytest.raises(ValueError, match="backward run"):
        run([-5000], [burn(-3000, when=always)])


def test_derivatives():
    with pytest.raises(ValueError, match="a maneuver that has when"):
        run([5000], [burn(when=always, frame="inertial")], events={"stm": True})


@pytest.mark.parametrize("at", [1100, 1400])
def test_no_other_burn_until_it_is_over(at):
    """While the engine is on, or while it is paused."""
    paused = burn(when=between((900, 1200), (2000, 9000)))
    with pytest.raises(ValueError, match="overlap"):
        run([8000], [paused, burn(at)])


def test_other_burns_before_and_after():
    paused = burn(when=between((900, 1200), (2000, 9000)))
    result = run([8000], [burn(100, along=20), paused, burn(5000, along=30)])
    np.testing.assert_allclose(done(result, "delta-v"), [20, 100, 30], rtol=1e-7)


def test_two_that_pause():
    """Each has its own clock, and its own condition."""
    first = burn(when=between((900, 1100), (1500, 9000)))
    second = burn(3000, when=between((3050, 3150), (3500, 9000)))
    result = run([8000], [first, second])
    lasted = [duration(100), duration(100, mass=burnout_mass(100))]
    np.testing.assert_allclose(done(result, "duration"), lasted, rtol=1e-7)
    ended = (result.events["maneuver"].time - result.start_time).to_value(u.s)
    expected = [1500 + lasted[0] - 100, 3500 + lasted[1] - 100]
    np.testing.assert_allclose(ended, expected, atol=1e-5)


def test_starts_in_shadow():
    """The run begins in the shadow, so the engine waits for the sunlight."""
    orbit = circular(7000, 30)
    table = tell.propagate(
        orbit,
        2 * u.hour,
        propagator="numerical",
        forceenv=ELECTRIC,
        events={"eclipse": [True, True]},
        output="pvt",
    ).events["sun transition"]
    labels = list(table.aux["eclipse"])
    middle = labels.index("pu"), labels.index("ps")
    begin = table.time[middle[0]] + 60 * u.s
    sunrise = (table.time[middle[1]] - begin).to_value(u.s)
    shadow = tell.propagate(
        orbit, [begin], propagator="numerical", forceenv=ELECTRIC, output="pvt"
    ).final_state
    after = [sunrise - 1, sunrise + 600]
    result = run(after, [electric(1, when="sunlight")], shadow, ELECTRIC)
    sizes = sma(result.pvt())
    np.testing.assert_allclose(sizes[0], sma(shadow), atol=0.01)
    assert sizes[1] - sizes[0] > 300  # m
    np.testing.assert_allclose(done(result, "duration"), 600, atol=1e-3)


def test_error_in_the_function():
    def wrong(state):
        raise KeyError("no such thing")

    with pytest.raises(Exception, match="no such thing"):
        run([5000], [burn(when=wrong)])


def test_pickle_and_copy():
    original = burn(when="sunlight")
    assert pickle.loads(pickle.dumps(original)).when == "sunlight"
    options = {"when": always}
    made = burn(when=options)
    options["when"] = never
    assert made.when["when"] is always
