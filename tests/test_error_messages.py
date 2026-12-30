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
