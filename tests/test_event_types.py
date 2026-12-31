"""Regression tests for the shared event-type path."""

from dataclasses import replace

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell
from tellurion.ork import ensure_orekit_initialized, force
from tellurion.ork.event import prop as event, util
from tellurion.ork.prop import _convert_to_orbit

ensure_orekit_initialized()

from org.orekit.propagation.analytical import KeplerianPropagator  # noqa: E402
from org.orekit.propagation.events import (  # noqa: E402
    ApsideDetector,
    EventEnablingPredicateFilter,
    EventShifter,
    EventSlopeFilter,
    FilterType,
    NodeDetector,
)


def _apside_run(*, stop=False, wrap=None, hours=30):
    orbit = _convert_to_orbit(tell.sample_orbit("ell1"), force.deffe)
    propagator = KeplerianPropagator(orbit)
    detector = ApsideDetector(orbit).withMaxCheck(60.0)
    logger = util._make_evdet(propagator, detector, not stop, wrap)
    final = propagator.propagate(orbit.getDate().shiftedBy(hours * 3600.0))
    return orbit, final, logger


def test_make_evdet_stops():
    orbit, final, logger = _apside_run(stop=True)
    assert 0 < final.getDate().durationFrom(orbit.getDate()) < 30 * 3600
    assert len(logger.getLoggedEvents()) == 1


def test_filtered_events_have_fixed_labels():
    wrap = lambda det: EventSlopeFilter(det, FilterType.TRIGGER_ONLY_INCREASING_EVENTS)
    orbit, final, logger = _apside_run(wrap=wrap, hours=80)
    assert final.getDate().durationFrom(orbit.getDate()) == pytest.approx(80 * 3600)
    assert len(logger.getLoggedEvents()) >= 3
    table = util._event_transition_table(
        [logger], "apside", None, fixed_label="perigee"
    )
    assert set(table.aux["apside"]) == {"perigee"}


def test_shifted_events_are_delayed():
    _, _, original = _apside_run()
    _, _, shifted = _apside_run(wrap=lambda det: EventShifter(det, False, 120.0, 120.0))
    assert len(original.getLoggedEvents()) >= 2
    assert len(original.getLoggedEvents()) == len(shifted.getLoggedEvents())
    for before, after in zip(
        original.getLoggedEvents(), shifted.getLoggedEvents(), strict=True
    ):
        assert after.getState().getDate().durationFrom(before.getState().getDate()) == (
            pytest.approx(120.0, abs=1e-3)
        )


def test_enabled_detector_wrapper():
    _, _, logger = _apside_run(
        wrap=lambda det: EventEnablingPredicateFilter(det, lambda state, inner, g: True)
    )
    assert len(logger.getLoggedEvents()) >= 2


@pytest.fixture
def node_type(monkeypatch):
    def validate(value):
        if value not in (False, True, "stop"):
            raise ValueError("invalid test node option")
        return value

    def add(events, propagator, env, log_altitude, backward):
        if not events["test node"]:
            return None
        detector = NodeDetector(env.earth.getBodyFrame()).withMaxCheck(60.0)
        logger = util._make_evdet(propagator, detector, events["test node"] != "stop")
        return detector, logger, events["test node"] == "stop"

    def register(detlogs, events, generator):
        if detlogs:
            generator["event detectors"]["test node"] = detlogs[0]

    def post(detlogs, events, generator, reftime, output):
        if detlogs:
            table = util._event_transition_table(
                [detlogs[1]],
                "test node",
                "sn",
                reftime,
                generator.get("event output frame"),
                generator.get("event frame descriptor"),
            )
            generator["test node transition"] = (
                table if output == "pvt" or table is None else table.ephemeris()
            )

    def label(detector, state):
        if detector:
            return ("test node", "n" if detector.g(state) > 0 else "s")
        return None

    node = util._EventType(
        "test node",
        False,
        validate,
        bool,
        add,
        register,
        post,
        label,
        result_key="test node transition",
        stopped=lambda logs: bool(logs and logs[2] and logs[1].getLoggedEvents()),
        termination_reason="test node",
    )
    monkeypatch.setattr(event, "_EVENT_TYPES", (*event._EVENT_TYPES, node))


@pytest.mark.parametrize("multibody", [False, True])
@pytest.mark.parametrize("stop", [False, True])
@pytest.mark.parametrize("mode", ["direct", "ephemeris", "callback"])
def test_custom_event_modes_and_prepare(node_type, multibody, stop, mode):
    initial = tell.sample_orbit("leo2").pvt()
    kwargs = (
        {"forceenv": tell.ForceEnvironment(point_mass_bodies=("Sun", "Earth", "Moon"))}
        if multibody
        else {"propagator": "keplerian"}
    )
    options = {"altitude": None, "test node": "stop" if stop else True}
    times = np.arange(10, 121, 10) * u.min
    samples = []
    result = tell.propagate(
        initial,
        times,
        events=options,
        mode=mode,
        callback=(
            (lambda state, _: samples.append(state)) if mode == "callback" else None
        ),
        include_init=False,
        output="pvt",
        **kwargs,
    )
    assert result.termination_reason == ("test node" if stop else "completed")
    assert result.events["test node transition"] is not None
    assert (len(result.unreached_times) > 0) == stop
    reached = len(times) - len(result.unreached_times)
    np.testing.assert_array_equal(
        result.unreached_times, (initial.time + times)[reached:]
    )
    states = samples if mode == "callback" else [result.states]
    assert all("test node" in state.aux for state in states)
    assert (
        sum(len(np.atleast_1d(state.aux["test node"])) for state in states) == reached
    )
    prepared = tell.prepare(
        initial, 120 * u.min, events=options, output="pvt", **kwargs
    )
    assert prepared["test node transition"] is not None
    prepared_states = tell.propagate(
        prepared, times[:reached], include_init=False, output="pvt"
    )
    assert "test node" in prepared_states.aux
    assert list(prepared_states.aux["test node"]) == [
        label for state in states for label in np.atleast_1d(state.aux["test node"])
    ]


@pytest.mark.parametrize("multibody", [False, True])
@pytest.mark.parametrize("mode", ["direct", "ephemeris", "callback", "prepare"])
def test_unexplained_stop_raises(node_type, monkeypatch, multibody, mode):
    kind = replace(event._EVENT_TYPES[-1], stopped=None)
    monkeypatch.setattr(event, "_EVENT_TYPES", (*event._EVENT_TYPES[:-1], kind))
    initial = tell.sample_orbit("leo2").pvt()
    kwargs = (
        {"forceenv": tell.ForceEnvironment(point_mass_bodies=("Sun", "Earth", "Moon"))}
        if multibody
        else {"propagator": "keplerian"}
    )
    kwargs["events"] = {"altitude": None, "test node": "stop"}
    with pytest.raises(RuntimeError, match="stopped before the requested time"):
        if mode == "prepare":
            tell.prepare(initial, 120 * u.min, **kwargs)
        else:
            tell.propagate(
                initial,
                [30, 60, 120] * u.min,
                mode=mode,
                callback=(lambda state, derivative: None)
                if mode == "callback"
                else None,
                **kwargs,
            )
