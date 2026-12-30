import re

import astropy.units as u
import pytest

import tellurion as tell


def test_force_environment_messages_and_examples(leo1):
    with pytest.raises(TypeError, match=re.escape("forceenv=tell.setgravity(2, 0)")):
        tell.propagate(leo1["kep"], 10 * u.min, forceenv="drag")
    with pytest.raises(
        TypeError, match=re.escape("tell.dragforce(tell.setgravity(2, 0))")
    ):
        tell.dragforce("drag")
    with pytest.raises(ValueError, match=r"mass.*kg.*m"):
        tell.ForceEnvironment(mass=1 * u.m)
    with pytest.raises(ValueError, match=r"0 <= order <= degree.*degree=2, order=3"):
        tell.setgravity(2, 3)
    assert isinstance(tell.setgravity(2, 0), tell.ForceEnvironment)
    assert isinstance(tell.setgravity(5, 0), tell.ForceEnvironment)
    assert isinstance(tell.dragforce(tell.setgravity(2, 0)), tell.ForceEnvironment)
    assert tell.DragOptions().area == 1


def test_event_messages_and_examples(leo1):
    orbit = leo1["kep"]
    for altitude in (125, 125 * u.s):
        with pytest.raises(ValueError, match=re.escape("125 * u.km")):
            tell.propagate(orbit, 10 * u.min, events={"altitude": altitude})
    with pytest.raises(
        ValueError, match=r"unsupported event option 'eclipses'.*eclipse"
    ):
        tell.propagate(orbit, 10 * u.min, events={"eclipses": True})
    with pytest.raises(ValueError, match=re.escape("[True, True]")):
        tell.prepare(orbit, 10 * u.min, events={"eclipse": [True]})
    station = tell.Station(tell.lla(0 * u.deg, 0 * u.deg, 0 * u.m), "Station")
    for events in (
        {"altitude": 125 * u.km},
        {"altitude": None},
        {"eclipse": [True, True]},
        {"visibility": [station]},
    ):
        tell.propagate(orbit, 10 * u.min, propagator="keplerian", events=events)


def test_element_messages():
    elements = {
        "altper": 410 * u.km,
        "altapo": 420 * u.km,
        "inc": 51 * u.deg,
        "raan": 0 * u.deg,
        "argper": 0 * u.deg,
        "ma": 0 * u.deg,
    }
    with pytest.raises(ValueError, match=r"altper.*length.*s.*km"):
        tell.kepler(elements | {"altper": 410 * u.s})
    with pytest.raises(ValueError, match=r"missing Keplerian.*add them"):
        tell.kepler({k: v for k, v in elements.items() if k != "inc"})
    with pytest.raises(TypeError, match=r"dict of element names and values"):
        tell.kepler("bad")
    assert tell.kepler(elements).shape == ()


def test_propagation_and_frame_messages(leo1):
    orbit = leo1["kep"]
    with pytest.raises(ValueError, match=r"proptime.*time units.*10 \* u.min"):
        tell.prepare(orbit, 10 * u.km)
    with pytest.raises(TypeError, match=r"initial state or generator and times"):
        tell.propagate()
    with pytest.raises(ValueError, match=r"Unknown propagator.*keplerian"):
        tell.propagate(orbit, 10 * u.min, propagator="bad")
    with pytest.raises(TypeError, match=re.escape("tell.IntegratorOptions()")):
        tell.propagate(orbit, 10 * u.min, integrator_options="bad")
    with pytest.raises(ValueError, match=r"Unknown frame kind.*inertial"):
        tell.FrameDescriptor("Earth", "EME2000", kind="bad")
    with pytest.raises(
        TypeError, match=re.escape("tell.FrameDescriptor('Earth', 'EME2000')")
    ):
        tell.pvtcart([7000, 0, 0], tell.abstime("2025-01-01"), frame="bad")
    frame = tell.FrameDescriptor("Earth", "EME2000")
    time = tell.abstime("2025-01-01")
    state = tell.pvtcart([7000, 0, 0, 0, 7.5, 0], time, frame=frame)
    assert state.transform_to(frame).frame == frame
    assert isinstance(tell.IntegratorOptions(), tell.IntegratorOptions)


def test_station_messages():
    location = tell.lla(0 * u.deg, 0 * u.deg, 0 * u.m)
    with pytest.raises(ValueError, match=r"minimum_elevation.*10 \* u.deg"):
        tell.Station(location, "Station", minimum_elevation=1 * u.km)
    with pytest.raises(ValueError, match=r"latitude.*-90 and 90 degrees"):
        tell.lla(100 * u.deg, 0 * u.deg, 0 * u.m)


def test_itrf_frame_suggestion(leo1):
    wrong = tell.FrameDescriptor("Earth", "ITRF")
    example = "tell.FrameDescriptor('Earth', 'ITRF', tell.FrameKind.BODY_FIXED)"
    with pytest.raises(ValueError, match=re.escape(example)):
        leo1["pvt"].transform_to(wrong)
    target = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)
    assert leo1["pvt"].transform_to(target).frame == target


def test_frame_messages_describe_source_and_target(leo1):
    state = leo1["pvt"]
    target = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)
    with pytest.raises(TypeError, match="frame the coordinates are in"):
        tell.pvtcart([7000, 0, 0], state.time, frame="bad")
    untagged = tell.pvtcart([7000, 0, 0], state.time)
    with pytest.raises(ValueError, match="frame the coordinates are in"):
        untagged.transform_to(target)
    with pytest.raises(TypeError, match="frame to convert to.*ITRF.*BODY_FIXED"):
        state.transform_to("ITRF")


def test_events_safe_example_and_altitude_limit(leo1):
    orbit = leo1["kep"]
    with pytest.raises(TypeError, match=re.escape("events={'eclipse': [True, True]}")):
        tell.propagate(orbit, 1 * u.min, events=[])
    for altitude in (125, 125 * u.s, -1 * u.m):
        with pytest.raises(ValueError, match="None to turn off the limit"):
            tell.propagate(orbit, 1 * u.min, events={"altitude": altitude})
    tell.propagate(orbit, 1 * u.min, events={"eclipse": [True, True]})


def test_times_on_both_sides_need_separate_calls(leo1):
    orbit = leo1["kep"]
    with pytest.raises(ValueError, match="forward and backward in separate calls"):
        tell.propagate(orbit, [-1, 1] * u.min)
    tell.propagate(orbit, -1 * u.min)
    tell.propagate(orbit, 1 * u.min)


@pytest.mark.parametrize(
    "values, name, example",
    [
        ((38, -77, 10), "latitude", "38 * u.deg"),
        ((38 * u.deg, -77, 10 * u.m), "longitude", "-77 * u.deg"),
        ((38 * u.deg, -77 * u.deg, 10), "altitude", "10 * u.m"),
        ((38 * u.m, -77 * u.deg, 10 * u.m), "latitude", "38 * u.deg"),
        ((38 * u.deg, -77 * u.m, 10 * u.m), "longitude", "-77 * u.deg"),
        ((38 * u.deg, -77 * u.deg, 10 * u.s), "altitude", "10 * u.m"),
    ],
)
def test_lla_unit_message(values, name, example):
    with pytest.raises(u.UnitConversionError, match=rf"{name}.*{re.escape(example)}"):
        tell.lla(*values)
    tell.lla(38 * u.deg, -77 * u.deg, 10 * u.m)


@pytest.mark.parametrize("times", [[1, 2] * u.km, [1 * u.km, 2 * u.km]])
def test_propagation_time_units(leo1, times):
    orbit = leo1["kep"]
    prepared = tell.prepare(orbit, 10 * u.min, propagator="keplerian")
    for initial in (orbit, prepared):
        with pytest.raises(TypeError, match=r"times must have time units.*u.min"):
            tell.propagate(initial, times)
    tell.propagate(orbit, [1, 2] * u.min)


def test_unrelated_time_type_error_is_unchanged(leo1):
    with pytest.raises(TypeError, match="Cannot interpret object as a relative"):
        tell.propagate(leo1["kep"], [object(), 1 * u.km])


def test_multibody_and_derivative_suggestions(leo1):
    state = leo1["pvt"]
    example = (
        "forceenv=tell.ForceEnvironment(point_mass_bodies=('Sun', 'Earth', 'Moon'))"
    )
    with pytest.raises(ValueError, match=re.escape(example)):
        tell.propagate(state, 1 * u.min, propagator="multibody")
    env = tell.ForceEnvironment(point_mass_bodies=("Sun", "Earth", "Moon"))
    tell.propagate(state, 1 * u.min, forceenv=env)
    prepared = tell.prepare(state, 10 * u.min, forceenv=env)
    for initial, options in ((state, {"forceenv": env}), (prepared, {})):
        with pytest.raises(TypeError, match=r"times must have time units.*u.min"):
            tell.propagate(initial, [1, 2] * u.km, **options)
    with pytest.raises(ValueError, match=r"STM.*keplerian.*numerical.*multibody"):
        tell.propagate(state, 1 * u.min, propagator="dsst", events={"stm": True})
