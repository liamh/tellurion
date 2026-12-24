"""Propagator setup: integrator tolerances, environments and proptime (#59)."""

import datetime

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell


def _final_position(initial, propagator, forceenv, duration=1 * u.day):
    result = tell.propagate(initial, duration, forceenv=forceenv, propagator=propagator,
                            include_init=False, output="pvt")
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
    generator = tell.prepare(leo1["kep"], 10 * u.min, forceenv=tell.setgravity(2, 0),
                             propagator=propagator)
    assert "final" in generator


def _request(workflow, initial, duration, **options):
    if workflow == "prepare":
        return tell.prepare(initial, duration, **options)
    return tell.propagate(initial, duration, include_init=False, **options)


@pytest.mark.parametrize("workflow", ["prepare", "one-step"])
@pytest.mark.parametrize("propagator,forceenv,message", [
    ("numerical", tell.kepleranalytic, "needs a gravity field"),
    ("dsst", tell.kepleranalytic, "needs a gravity field"),
    ("brouwer-lyddane", tell.kepleranalytic, "degree 5 or more.*has none"),
    ("brouwer-lyddane", lambda: tell.setgravity(2, 0),
     "degree 5 or more.*has degree 2"),
    ("brouwer-lyddane", lambda: tell.setgravity(4, 4),
     "degree 5 or more.*has degree 4"),
])
def test_incompatible_environments_are_rejected(ell2, workflow, propagator, forceenv,
                                                message):
    with pytest.raises(ValueError, match=message):
        _request(workflow, ell2["pvt"], 10 * u.min, forceenv=forceenv(),
                 propagator=propagator)


@pytest.mark.parametrize("workflow", ["prepare", "one-step"])
@pytest.mark.parametrize("propagator,forceenv", [
    ("keplerian", tell.kepleranalytic),
    ("keplerian", lambda: tell.setgravity(5, 0)),
    ("numerical", lambda: tell.setgravity(0, 0)),
    ("brouwer-lyddane", lambda: tell.setgravity(5, 5)),
])
def test_compatible_environments_are_accepted(ell2, workflow, propagator, forceenv):
    _request(workflow, ell2["pvt"], 10 * u.min, forceenv=forceenv(),
             propagator=propagator)


def _prepared_end(initial, proptime, **options):
    generator = tell.prepare(initial, proptime, **options)
    return tell.ork.convert._abstime_from_okad(generator["final"]["state"].getDate())


@pytest.mark.parametrize("proptime", [
    30 * u.min,
    1800,
    1800.0,
    "30min",
    "2026-01-01T08:35:00",
    datetime.datetime(2026, 1, 1, 8, 35),
], ids=["quantity", "int-seconds", "float-seconds", "duration-string",
        "iso-string", "datetime"])
@pytest.mark.parametrize("propagator", ["numerical", "keplerian", "multibody"])
def test_proptime_forms(ell2, proptime, propagator):
    """``proptime`` is read by abstime, as ``propagate``'s times are."""
    initial = ell2["pvt"]
    epoch = initial.time
    assert epoch.isot == "2026-01-01T08:05:00.000"
    options = {"propagator": propagator}
    if propagator == "multibody":
        initial = tell.pvtcart((initial.position_vector, initial.velocity_vector),
                               epoch, frame=tell.FrameDescriptor("Earth", "EME2000"))
        options["forceenv"] = tell.ForceEnvironment(
            None, None, point_mass_bodies=("Earth", "Moon"))
    elif propagator == "numerical":
        options["forceenv"] = tell.setgravity(2, 0)
    end = _prepared_end(initial, proptime, **options)
    assert abs((end - epoch).to_value(u.s) - 1800) < 1e-6


def test_proptime_absolute_time_and_backward(ell2):
    epoch = ell2["pvt"].time
    end = _prepared_end(ell2["pvt"], epoch - 30 * u.min,
                        forceenv=tell.setgravity(2, 0), propagator="numerical")
    assert abs((end - epoch).to_value(u.s) + 1800) < 1e-6


@pytest.mark.parametrize("proptime,error,message", [
    (5 * u.m, ValueError, "time units"),
    (np.nan * u.s, ValueError, "finite"),
    (np.inf, ValueError, "finite"),
    ([1, 2] * u.min, ValueError, "single time"),
    ("nonsense", ValueError, "Cannot interpret"),
    (True, TypeError, "bool"),
    (None, TypeError, "required"),
])
def test_invalid_proptime(ell2, proptime, error, message):
    with pytest.raises(error, match=message):
        tell.prepare(ell2["pvt"], proptime, forceenv=tell.setgravity(2, 0),
                     propagator="numerical")


@pytest.mark.parametrize("propagator", ["numerical", "dsst"])
def test_zero_span_is_rejected_for_integrated_prepare(ell2, propagator):
    with pytest.raises(ValueError, match="nonzero"):
        tell.prepare(ell2["pvt"], 0 * u.s, forceenv=tell.setgravity(2, 0),
                     propagator=propagator)


@pytest.mark.parametrize("propagator", ["keplerian", "brouwer-lyddane"])
def test_zero_span_is_accepted_for_analytical_prepare(ell2, propagator):
    tell.prepare(ell2["pvt"], 0 * u.s, forceenv=tell.setgravity(5, 0),
                 propagator=propagator)
