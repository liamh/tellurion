"""Impulsive burns at events (#335)."""

import pickle

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell
from tellurion import teach

SPEED = u.m / u.s
EME2000 = tell.FrameDescriptor("Earth", "EME2000")
SETUPS = {
    "keplerian": {},
    "numerical": {"forceenv": tell.setgravity(4, 4)},
    "brouwer-lyddane": {"forceenv": tell.setgravity(5, 0)},
    "multibody": {
        "forceenv": tell.ForceEnvironment(point_mass_bodies=("Sun", "Earth", "Moon")),
        "frame": EME2000,
    },
}
APOGEE = {"apsis": {"which": "apogee"}}
PERIGEE = {"apsis": {"which": "perigee"}}


def eccentric(**changes):
    """An inclined orbit of 7.8 h, starting between perigee and apogee."""
    elements = {
        "sma": 20000 * u.km,
        "ecc": 0.3,
        "inc": 50 * u.deg,
        "raan": 20 * u.deg,
        "argper": 40 * u.deg,
        "ma": 30 * u.deg,
    }
    return tell.kepler(elements | changes, tell.abstime("2027-01-01T00:00:00"))


def farther_north(state):
    """A distance from the plane 1000 km north of the equator's."""
    return state.position_vector[2] - 1000 * u.km


EVENTS = {
    "apogee": APOGEE,
    "node": {"node": {"direction": "up"}},
    "altitude": {"altitude": {"at": 12000 * u.km, "direction": "down"}},
    "condition": {"condition": {"when": farther_north, "direction": "down"}},
}


def burn(at, along=5.0, **options):
    return tell.Maneuver(at=at, dv=[0, along, 0] * SPEED, **options)


def run(propagator, times, maneuvers=None, orbit=None, **options):
    return tell.propagate(
        (orbit or eccentric()).pvt(),
        times,
        propagator=propagator,
        maneuvers=maneuvers,
        output="pvt",
        **SETUPS[propagator],
        **options,
    )


def seconds(table):
    """The times of a table of events, in seconds from the epoch."""
    epoch = tell.abstime("2027-01-01T00:00:00")
    return np.atleast_1d((table.time - epoch).to_value(u.s))


def position(pvt):
    return pvt.position_vector.to_value(u.m)


# --- when


CASES = [
    (propagator, name)
    for propagator in SETUPS
    for name in EVENTS
    if (propagator, name) != ("multibody", "apogee")
]


@pytest.mark.parametrize(("propagator", "name"), CASES)
def test_burns_are_at_the_event(propagator, name):
    """At each event `events` reports, in the run with the burns."""
    at = EVENTS[name]
    ((key, options),) = at.items()
    if (propagator, name) == ("multibody", "condition"):
        # the state is barycentric there; any function of it will do
        start = tell.abstime("2027-01-01T05:00:00")
        options = {"when": lambda state: (state.time - start).to(u.s)}
        at = {key: options}
    wanted = {"mine": options} if key == "condition" else options
    events = {"reentry": None, key: wanted}
    result = run(propagator, 20 * u.hour, [burn(at, count=None)], events=events)
    found = result.events[key]
    if key == "condition":
        found = found["mine"]
    assert len(seconds(found)) >= 1
    np.testing.assert_allclose(
        seconds(result.events["maneuver"]), seconds(found), atol=1e-4
    )


@pytest.mark.parametrize(("propagator", "name"), CASES[:3] + CASES[-3:-1])
@pytest.mark.parametrize("delay", [0, 1000] * u.s)
def test_burn_at_an_event_equals_one_at_its_time(propagator, name, delay):
    times = np.arange(0, 21, 4) * u.hour
    options = {}
    if propagator == "multibody":
        # the default, also for velocity in m/s, allows errors of a few meters
        options["integrator_options"] = tell.MultibodyIntegratorOptions(
            absolute_tolerance=1e-6
        )
    at_event = run(propagator, times, [burn(EVENTS[name], delay=delay)], **options)
    when = at_event.events["maneuver"].time
    at_time = run(propagator, times, [burn(when[0])], **options)
    np.testing.assert_allclose(
        position(at_event.pvt()), position(at_time.pvt()), atol=0.5
    )


@pytest.mark.parametrize("propagator", SETUPS)
def test_modes_agree(propagator):
    times = np.arange(0, 21, 4) * u.hour
    burns = [
        burn(EVENTS["node"], count=None, isp=300 * u.s),
        burn(EVENTS["altitude"], delay=10 * u.min),
    ]
    direct = run(propagator, times, burns)
    ephemeris = run(propagator, times, burns, mode="ephemeris")
    seen = []
    run(
        propagator,
        times,
        burns,
        mode="callback",
        callback=lambda state, _: seen.append(position(state)),
    )
    assert len(direct.events["maneuver"]) >= 2
    np.testing.assert_allclose(
        position(ephemeris.pvt()), position(direct.pvt()), atol=1e-2
    )
    np.testing.assert_allclose(
        np.reshape(seen, (-1, 3)), position(direct.pvt()), atol=1e-2
    )


@pytest.mark.parametrize("propagator", ["keplerian", "multibody"])
@pytest.mark.parametrize("mode", ["direct", "ephemeris"])
def test_sample_at_the_burn_is_the_state_after_it(propagator, mode):
    maneuver = burn(EVENTS["node"], along=100.0)
    when = run(propagator, 20 * u.hour, [maneuver]).events["maneuver"].time[0]
    coasting = run(propagator, [when]).final_state
    burned = run(propagator, [when, when + 1 * u.hour], [maneuver], mode=mode)
    jump = burned.pvt()[1].velocity_vector - coasting.velocity_vector
    assert np.linalg.norm(jump.to_value(SPEED)) == pytest.approx(100, abs=1e-3)


# --- how often


@pytest.mark.parametrize("delay", [0, 1, 12] * u.hour)
def test_count_and_delay(delay):
    """The burns are small enough that the apogees stay one period apart."""
    period = eccentric().elements["period"].to_value(u.s)
    first = (150 / 360) * period + delay.to_value(u.s)
    for count, expected in ((1, 1), (3, 3), (None, 5)):
        result = run(
            "keplerian",
            first * u.s + 4.5 * period * u.s,
            [burn(APOGEE, along=1e-6, delay=delay, count=count)],
        )
        times = seconds(result.events["maneuver"])
        np.testing.assert_allclose(
            times, first + period * np.arange(expected), atol=1e-2
        )


@pytest.mark.parametrize("propagator", SETUPS)
def test_event_that_never_happens(propagator):
    never = {"altitude": {"at": 90000 * u.km}}
    result = run(propagator, 20 * u.hour, [burn(never)])
    assert result.events["maneuver"] is None
    np.testing.assert_allclose(
        position(result.final_state),
        position(run(propagator, 20 * u.hour).final_state),
        atol=1e-3,
    )


def test_delay_past_the_end_is_not_applied():
    result = run("keplerian", 5 * u.hour, [burn(APOGEE, delay=5 * u.hour)])
    assert result.events["maneuver"] is None


def test_delay_does_not_repeat_events():
    """Orekit can find the event again when the delayed burn is scheduled."""
    for propagator in SETUPS:
        result = run(
            propagator,
            20 * u.hour,
            [burn(EVENTS["node"], delay=1 * u.hour, count=None)],
            events={"node": {"direction": "up"}},
        )
        assert np.all(np.diff(seconds(result.events["node"])) > 3600)


# --- orbits


@pytest.mark.parametrize("propagator", ["keplerian", "numerical"])
def test_hohmann_transfer_by_events(propagator):
    """The burn at apogee waits for the first burn.

    The J2 term makes apogees on the circular orbit before it, which don't
    count.
    """
    r1, r2 = 7000 * u.km, 20000 * u.km
    start = eccentric(sma=r1, ecc=0)
    plan = teach.hohmann(r1, r2)
    first = burn(50 * u.min, plan.burns[0].to_value(SPEED))
    second = burn(APOGEE, plan.burns[1].to_value(SPEED))
    result = run(propagator, 10 * u.hour, [first, second], orbit=start)
    times = seconds(result.events["maneuver"])
    assert times[0] == pytest.approx(3000)
    assert times[1] - times[0] == pytest.approx(plan.time.to_value(u.s), rel=0.01)
    final = result.final_state.kepler().elements
    eccentricity = 1e-6 if propagator == "keplerian" else 0.01
    assert final["ecc"] < eccentricity
    assert final["sma"].to_value(u.km) == pytest.approx(
        20000, abs=0.01 if propagator == "keplerian" else 200
    )


def test_burn_that_swaps_the_apsides_counts_once():
    """Braking hard at perigee makes it the apogee of the new orbit."""
    brake = burn({"apsis": {"which": "both"}}, along=-1500.0, count=None)
    result = run(
        "keplerian",
        30 * u.min,
        [brake],
        orbit=eccentric(ma=350 * u.deg),
        events={"reentry": None},
    )
    assert len(result.events["maneuver"]) == 1
    final = result.final_state.kepler().elements
    apogee = final["sma"] * (1 + final["ecc"])
    assert apogee.to_value(u.km) == pytest.approx(14000, abs=1e-3)


# --- requests


def test_backward_runs_are_refused():
    with pytest.raises(ValueError, match="isn't supported in a backward run"):
        run("keplerian", -1 * u.hour, [burn(APOGEE)])


@pytest.mark.parametrize("propagator", SETUPS)
def test_derivatives_are_refused(propagator):
    maneuver = burn(EVENTS["node"], frame="inertial")
    with pytest.raises(ValueError, match="derivatives aren't supported"):
        run(propagator, 1 * u.hour, [maneuver], events={"stm": True})


def test_apsis_is_refused_in_multibody_runs():
    with pytest.raises(ValueError, match="apsis events are not supported"):
        run("multibody", 1 * u.hour, [burn(APOGEE)])


@pytest.mark.parametrize("propagator", ["dsst", "sgp4"])
def test_unsupported_propagators(propagator):
    with pytest.raises(ValueError, match="maneuvers aren't supported"):
        tell.propagate(
            eccentric(),
            1 * u.hour,
            propagator=propagator,
            maneuvers=[burn(APOGEE)],
            forceenv=tell.setgravity(2, 0),
        )


@pytest.mark.parametrize(
    ("options", "error", "match"),
    [
        ({"at": {}}, ValueError, "one event"),
        ({"at": {"eclipse": [True, True]}}, ValueError, "one event"),
        ({"at": APOGEE | {"node": True}}, ValueError, "one event"),
        ({"at": {"node": None}}, ValueError, "doesn't say when"),
        ({"at": {"node": {"stop": True}}}, ValueError, "can't have 'stop'"),
        ({"at": APOGEE, "delay": -1 * u.s}, ValueError, "zero or positive"),
        ({"at": APOGEE, "delay": [1, 2] * u.s}, ValueError, "single time"),
        ({"at": APOGEE, "delay": 5}, TypeError, "delay must have units"),
        ({"at": APOGEE, "delay": 5 * u.m}, u.UnitConversionError, "delay must"),
        ({"at": APOGEE, "count": 0}, ValueError, "count must be 1 or more"),
        ({"at": APOGEE, "count": 1.5}, TypeError, "whole number"),
        ({"at": APOGEE, "count": True}, TypeError, "whole number"),
        ({"at": 1 * u.hour, "count": 2}, ValueError, "need an event"),
        ({"at": 1 * u.hour, "delay": 2 * u.s}, ValueError, "need an event"),
    ],
)
def test_maneuver_checks_its_arguments(options, error, match):
    with pytest.raises(error, match=match):
        tell.Maneuver(dv=[0, 1, 0] * SPEED, **options)


@pytest.mark.parametrize(
    ("at", "match"),
    [
        ({"apsis": {"which": "top"}}, "apsis which must be"),
        ({"node": {"direction": "left"}}, "node direction must be"),
        ({"altitude": 500 * u.km}, "needs a dictionary with 'at'"),
        ({"altitude": {"direction": "up"}}, "requires 'at'"),
        ({"condition": 3}, "must be a function"),
    ],
)
def test_propagate_checks_the_event(at, match):
    with pytest.raises(ValueError, match=match):
        run("keplerian", 1 * u.hour, [burn(at)])


def test_maneuver_is_independent_of_its_arguments_and_pickles():
    options = {"which": "apogee"}
    maneuver = burn({"apsis": options}, delay=1 * u.min, count=None)
    options["which"] = "perigee"
    copy = pickle.loads(pickle.dumps(maneuver))
    for one in (maneuver, copy):
        assert one.at == APOGEE
        assert one.delay == 60 * u.s
        assert one.count is None
