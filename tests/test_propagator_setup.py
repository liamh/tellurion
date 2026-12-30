"""Propagator setup: integrator tolerances, environments and proptime (#59)."""

import datetime

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell


def _no_gravity():
    """An environment with no gravity field, only the Earth's GM."""
    return tell.ForceEnvironment(None, None)


def _final_position(initial, propagator, forceenv, duration=1 * u.day):
    result = tell.propagate(
        initial,
        duration,
        forceenv=forceenv,
        propagator=propagator,
        include_init=False,
        output="pvt",
    )
    return result.final_state.position_vector.to_value(u.m)


@pytest.mark.parametrize("propagator", ["numerical", "dsst"])
@pytest.mark.parametrize("orbit", ["leo1", "geo1", "ell2"])
@pytest.mark.parametrize("form", ["kep", "circular", "equinoctial"])
def test_element_sets_propagate_like_the_state_vector(request, orbit, form, propagator):
    """Integrator tolerances depend on what is integrated, not on the input.

    Keplerian tolerances were singular for circular orbits (leo1, geo1), and
    gave different results for the same state given as elements.
    """
    fixture = request.getfixturevalue(orbit)
    initial = fixture["kep"] if form == "kep" else getattr(fixture["pvt"], form)()
    forceenv = tell.setgravity(4, 4)
    expected = _final_position(fixture["pvt"], propagator, forceenv)
    actual = _final_position(initial, propagator, forceenv)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-4)


@pytest.mark.parametrize("propagator", ["numerical", "dsst"])
def test_prepared_circular_keplerian_input(leo1, propagator):
    generator = tell.prepare(
        leo1["kep"], 10 * u.min, forceenv=tell.setgravity(2, 0), propagator=propagator
    )
    assert "final" in generator


def _request(workflow, initial, duration, **options):
    if workflow == "prepare":
        return tell.prepare(initial, duration, **options)
    return tell.propagate(initial, duration, include_init=False, **options)


@pytest.mark.parametrize("workflow", ["prepare", "one-step"])
@pytest.mark.parametrize(
    "propagator,forceenv,message",
    [
        ("numerical", _no_gravity, "needs a gravity field"),
        ("dsst", _no_gravity, "needs a gravity field"),
        ("brouwer-lyddane", _no_gravity, "degree 5 or more.*has none"),
        (
            "brouwer-lyddane",
            lambda: tell.setgravity(2, 0),
            "degree 5 or more.*has degree 2",
        ),
        (
            "brouwer-lyddane",
            lambda: tell.setgravity(4, 4),
            "degree 5 or more.*has degree 4",
        ),
    ],
)
def test_incompatible_environments_are_rejected(
    ell2, workflow, propagator, forceenv, message
):
    with pytest.raises(ValueError, match=message):
        _request(
            workflow,
            ell2["pvt"],
            10 * u.min,
            forceenv=forceenv(),
            propagator=propagator,
        )


@pytest.mark.parametrize("workflow", ["prepare", "one-step"])
@pytest.mark.parametrize(
    "propagator,forceenv",
    [
        ("keplerian", _no_gravity),
        ("keplerian", lambda: tell.setgravity(5, 0)),
        ("numerical", lambda: tell.setgravity(0, 0)),
        ("brouwer-lyddane", lambda: tell.setgravity(5, 5)),
    ],
)
def test_compatible_environments_are_accepted(ell2, workflow, propagator, forceenv):
    _request(
        workflow, ell2["pvt"], 10 * u.min, forceenv=forceenv(), propagator=propagator
    )


def _prepared_end(initial, proptime, **options):
    generator = tell.prepare(initial, proptime, **options)
    return tell.ork.convert._abstime_from_okad(generator["final"]["state"].getDate())


@pytest.mark.parametrize(
    "proptime",
    [
        30 * u.min,
        1800,
        1800.0,
        "30min",
        "2026-01-01T08:35:00",
        datetime.datetime(2026, 1, 1, 8, 35),
    ],
    ids=[
        "quantity",
        "int-seconds",
        "float-seconds",
        "duration-string",
        "iso-string",
        "datetime",
    ],
)
@pytest.mark.parametrize("propagator", ["numerical", "keplerian", "multibody"])
def test_proptime_forms(ell2, proptime, propagator):
    """``proptime`` is read by abstime, as ``propagate``'s times are."""
    initial = ell2["pvt"]
    epoch = initial.time
    assert epoch.isot == "2026-01-01T08:05:00.000"
    options = {"propagator": propagator}
    if propagator == "multibody":
        initial = tell.pvtcart(
            (initial.position_vector, initial.velocity_vector),
            epoch,
            frame=tell.FrameDescriptor("Earth", "EME2000"),
        )
        options["forceenv"] = tell.ForceEnvironment(
            None, None, point_mass_bodies=("Earth", "Moon")
        )
    elif propagator == "numerical":
        options["forceenv"] = tell.setgravity(2, 0)
    end = _prepared_end(initial, proptime, **options)
    assert abs((end - epoch).to_value(u.s) - 1800) < 1e-6


def test_proptime_absolute_time_and_backward(ell2):
    epoch = ell2["pvt"].time
    end = _prepared_end(
        ell2["pvt"],
        epoch - 30 * u.min,
        forceenv=tell.setgravity(2, 0),
        propagator="numerical",
    )
    assert abs((end - epoch).to_value(u.s) + 1800) < 1e-6


@pytest.mark.parametrize(
    "proptime,error,message",
    [
        (5 * u.m, ValueError, "time units"),
        (np.nan * u.s, ValueError, "finite"),
        (np.inf, ValueError, "finite"),
        ([1, 2] * u.min, ValueError, "single time"),
        ("nonsense", ValueError, "Cannot interpret"),
        (True, TypeError, "bool"),
        (None, TypeError, "required"),
    ],
)
def test_invalid_proptime(ell2, proptime, error, message):
    with pytest.raises(error, match=message):
        tell.prepare(
            ell2["pvt"],
            proptime,
            forceenv=tell.setgravity(2, 0),
            propagator="numerical",
        )


@pytest.mark.parametrize("propagator", ["numerical", "dsst"])
def test_zero_span_is_rejected_for_integrated_prepare(ell2, propagator):
    with pytest.raises(ValueError, match="nonzero"):
        tell.prepare(
            ell2["pvt"], 0 * u.s, forceenv=tell.setgravity(2, 0), propagator=propagator
        )


@pytest.mark.parametrize("propagator", ["keplerian", "brouwer-lyddane"])
def test_zero_span_is_accepted_for_analytical_prepare(ell2, propagator):
    tell.prepare(
        ell2["pvt"], 0 * u.s, forceenv=tell.setgravity(5, 0), propagator=propagator
    )


# --- Backward one-step propagation -----------------------------------------

SGP4_TLE = [
    "1 25544U 98067A   24306.50000000  .00001234  00000-0  23456-4 0  9991",
    "2 25544  51.6436 150.1234 0001234  90.1234 270.0123 15.49567890123456",
]
BACKWARD = [-10, -30, -60] * u.min


def _backward_case(propagator, ell2):
    if propagator == "sgp4":
        initial = tell.MeanElementSetT(
            {}, tell.abstime("2024-11-01T12:00:00"), SGP4_TLE, "SGP4", {}
        )
        return initial, {"propagator": "sgp4"}
    degree = 5 if propagator == "brouwer-lyddane" else 4
    return ell2["pvt"], {
        "propagator": propagator,
        "forceenv": tell.setgravity(degree, 0),
    }


def _by_time(states):
    return {state.time.isot: state.position_vector.to_value(u.m) for state in states}


@pytest.mark.parametrize("mode", ["direct", "callback", "ephemeris"])
@pytest.mark.parametrize(
    "propagator", ["keplerian", "numerical", "dsst", "brouwer-lyddane", "sgp4"]
)
def test_one_step_propagates_backward_like_prepare(ell2, propagator, mode):
    initial, options = _backward_case(propagator, ell2)
    generator = tell.prepare(initial, -60 * u.min, **options)
    expected = _by_time(
        tell.propagate(generator, BACKWARD, include_init=False, output="pvt")
    )
    received = []
    callback = (
        (lambda state, derivatives: received.append(state))
        if mode == "callback"
        else None
    )
    result = tell.propagate(
        initial,
        BACKWARD,
        mode=mode,
        callback=callback,
        include_init=False,
        output="pvt",
        **options,
    )
    states = received if mode == "callback" else list(result.states)
    # States come in the requested order
    offsets = [(state.time - result.start_time).to(u.min).value for state in states]
    np.testing.assert_allclose(offsets, BACKWARD.value, atol=1e-6)
    for state in states:
        # Direct numerical stops at each time instead of interpolating: mm
        np.testing.assert_allclose(
            state.position_vector.to_value(u.m),
            expected[state.time.isot],
            rtol=0,
            atol=0.01,
        )
    assert result.termination_reason == "completed"


def test_backward_ephemeris_bounds_and_queries(ell2):
    result = tell.propagate(
        ell2["pvt"],
        BACKWARD,
        mode="ephemeris",
        forceenv=tell.setgravity(4, 0),
        propagator="numerical",
        include_init=False,
        output="pvt",
    )
    trajectory = result.trajectory
    assert trajectory.start_time < trajectory.end_time
    assert abs((trajectory.end_time - result.start_time).to_value(u.s)) < 1e-6
    assert abs((trajectory.start_time - result.start_time).to_value(u.min) + 60) < 1e-6
    sample = trajectory.at([-45, -5, -60] * u.min).states
    assert len(sample) == 3
    with pytest.raises(ValueError, match="outside the ephemeris bounds"):
        trajectory.at(5 * u.min)
    with pytest.raises(ValueError, match="outside the ephemeris bounds"):
        trajectory.at(-61 * u.min)


def test_backward_include_init(ell2):
    result = tell.propagate(
        ell2["pvt"], BACKWARD, propagator="keplerian", include_init=True, output="pvt"
    )
    offsets = (result.states.time - result.start_time).to_value(u.min)
    np.testing.assert_allclose(offsets, [0, -10, -30, -60], atol=1e-6)


@pytest.mark.parametrize(
    "times", [[-10, 10] * u.min, [-30, -10] * u.min, [10, -10] * u.min]
)
def test_times_on_both_sides_or_unordered_are_rejected(ell2, times):
    with pytest.raises(ValueError, match="monotonic and on one side"):
        tell.propagate(ell2["pvt"], times, propagator="keplerian")


@pytest.mark.parametrize("propagator", ["keplerian", "numerical"])
def test_backward_eclipse_events_match_prepare(leo1, propagator):
    events = {"altitude": 125 * u.km, "eclipse": [True, True], "visibility": []}
    options = {
        "propagator": propagator,
        "forceenv": tell.setgravity(2, 0),
        "events": events,
    }
    times = [-20, -40, -60, -80, -100] * u.min
    generator = tell.prepare(leo1["pvt"], -100 * u.min, output="pvt", **options)
    expected = tell.propagate(generator, times, include_init=False, output="pvt")
    result = tell.propagate(
        leo1["pvt"], times, include_init=False, output="pvt", **options
    )
    # aux holds one space-separated label per row
    labels = dict(zip(expected.time.isot, expected.aux["eclipse"], strict=True))
    actual = dict(
        zip(result.states.time.isot, result.states.aux["eclipse"], strict=True)
    )
    assert actual == labels
    one_step = result.events["sun transition"].time
    prepared = generator["sun transition"].time
    assert one_step.size == prepared.size > 0
    difference = np.sort(one_step.jd) - np.sort(prepared.jd)
    assert np.max(np.abs(difference)) * 86400 < 0.1
