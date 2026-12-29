"""Tests of tellurion.viz, the CZML export."""

import json
import subprocess
import sys
import warnings

import astropy.units as u
import numpy as np
import pytest
from astropy.time import Time

import tellurion as tell

czml3 = pytest.importorskip("czml3")

import tellurion.viz as viz  # noqa: E402
from tellurion.viz.czml import _iso, _rgba  # noqa: E402

GCRF = tell.FrameDescriptor("Earth", "GCRF")
EME2000 = tell.FrameDescriptor("Earth", "EME2000")
MU = 398600.4418  # km^3/s^2


@pytest.fixture(scope="module")
def leo_states():
    """One and a half revolutions of leo1, every minute, in EME2000."""
    initial = tell.pvt(tell.sample_orbit("leo1"))
    result = tell.propagate(
        initial, np.arange(0, 136) * u.min, propagator="keplerian", output="pvt"
    )
    return result.pvt()


def _circular(times, radius=7000.0):
    """A circular equatorial orbit in EME2000, km and km/s, at ``times``."""
    rate = np.sqrt(MU / radius**3)
    angle = rate * (times - times[0]).to_value(u.s)
    speed = radius * rate
    pv = np.column_stack(
        [
            radius * np.cos(angle),
            radius * np.sin(angle),
            np.zeros_like(angle),
            -speed * np.sin(angle),
            speed * np.cos(angle),
            np.zeros_like(angle),
        ]
    )
    return tell.pvtcart(pv, times, frame=EME2000)


def _samples(packet, width=4):
    position = packet.position
    values = (
        position.cartesian
        if position.cartesian is not None
        else position.cartesianVelocity
    )
    values = getattr(values, "values", values)
    return np.reshape(values, (-1, width))


def test_import_tellurion_does_not_import_czml3_or_anywidget():
    code = (
        "import sys, tellurion\n"
        "print(any(m in sys.modules for m in ('czml3', 'anywidget', 'ipywidgets')))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip().splitlines()[-1] == "False"


@pytest.mark.parametrize("module", ["czml3", "anywidget"])
def test_missing_dependency_names_the_extra(module):
    code = (
        f"import sys; sys.modules[{module!r}] = None\n"
        "try:\n"
        "    import tellurion.viz\n"
        "except ImportError as e:\n"
        "    print(e)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert f'needs {module}: python -m pip install "tellurion[viz]"' in out.stdout


def test_czml_positions_are_gcrf(leo_states):
    (packet,) = viz.czml(leo_states, name="leo1")
    assert packet.position.referenceFrame == "INERTIAL"
    samples = _samples(packet)
    gcrf = tell.transform_state(leo_states, GCRF).position_vector.to_value(u.m)
    # The states are in EME2000, whose frame bias puts low orbits about
    # half a meter from GCRF
    eme = leo_states.position_vector.to_value(u.m)
    assert np.max(np.abs(eme - gcrf)) > 0.1
    np.testing.assert_allclose(samples[:, 1:], gcrf, rtol=0, atol=1e-3)
    np.testing.assert_allclose(samples[:, 0], np.arange(136) * 60.0, rtol=0, atol=0)
    assert packet.position.epoch == _iso(leo_states.time[0])
    assert packet.position.interpolationAlgorithm == "LAGRANGE"
    assert packet.position.interpolationDegree == 5
    assert packet.id == "leo1"
    assert packet.label.text == "leo1"
    assert packet.availability.start == packet.position.epoch
    assert packet.availability.end == _iso(leo_states.time[-1])


def test_czml_epoch_and_offsets_in_any_time_scale(leo_states):
    expected = viz.czml(leo_states)[0]
    for scale in ("tt", "tai", "utc", "tdb"):
        states = leo_states.copy()
        states.time = getattr(leo_states.time, scale)
        (packet,) = viz.czml(states)
        assert packet.position.epoch == expected.position.epoch
        assert packet.position.epoch.endswith(":00.000000Z")
        np.testing.assert_allclose(
            _samples(packet)[:, 0], _samples(expected)[:, 0], rtol=0, atol=1e-9
        )


def test_czml_across_a_leap_second():
    # 2016-12-31T23:59:60 UTC: samples every 30 s straddle it
    times = Time("2016-12-31T23:55:00", scale="utc") + np.arange(21) * 30 * u.s
    assert any(t.endswith(":60.000") for t in times.isot)
    (packet,) = viz.czml(_circular(times))
    offsets = _samples(packet)[:, 0]
    # Elapsed seconds, with no jump at the leap second
    np.testing.assert_allclose(offsets, np.arange(21) * 30.0, rtol=0, atol=1e-9)
    assert packet.position.epoch == "2016-12-31T23:55:00.000000Z"
    # The last sample is at 00:04:59 UTC: 600 s after 23:55:00, less the
    # leap second
    assert packet.availability.end == "2017-01-01T00:04:59.000000Z"


def test_czml_starting_in_a_leap_second():
    times = Time("2016-12-31T23:59:60.5", scale="utc") + np.arange(30) * 10 * u.s
    (packet,) = viz.czml(_circular(times))
    # The epoch moves back to the whole second before; the offsets count
    # from it
    assert packet.position.epoch == "2016-12-31T23:59:59.000000Z"
    np.testing.assert_allclose(
        _samples(packet)[:, 0], 1.5 + np.arange(30) * 10.0, rtol=0, atol=1e-9
    )
    assert _iso(Time("2016-12-31T23:59:60.5", scale="utc"), "end") == (
        "2017-01-01T00:00:00.000000Z"
    )


def test_czml_velocity(leo_states):
    (packet,) = viz.czml(leo_states, use_velocity=True)
    assert packet.position.interpolationAlgorithm == "HERMITE"
    samples = _samples(packet, 7)
    gcrf = tell.transform_state(leo_states, GCRF)
    np.testing.assert_allclose(
        samples[:, 4:], gcrf.velocity_vector.to_value(u.m / u.s), rtol=0, atol=1e-6
    )


def test_czml_style(leo_states):
    (packet,) = viz.czml(
        leo_states,
        name="Space Station",
        color=(1, 0, 0),
        lead_time=10 * u.min,
        trail_time=1 * u.h,
        description="<b>hi</b>",
    )
    assert packet.id == "space-station"
    assert packet.point.color.rgba.values == [255, 0, 0, 255]
    assert packet.path.leadTime == 600
    assert packet.path.trailTime == 3600
    assert packet.description == "<b>hi</b>"
    (hidden,) = viz.czml(leo_states, id="x", path=False)
    assert hidden.id == "x"
    assert hidden.path.show is False
    assert _rgba("#7b3294") == [123, 50, 148, 255]
    assert _rgba("#7b329480") == [123, 50, 148, 128]
    assert _rgba((10, 20, 30)) == [10, 20, 30, 255]
    with pytest.raises(ValueError, match="rrggbb"):
        _rgba("purple")


def test_czml_warns_when_sampled_coarsely(leo_states):
    with pytest.warns(UserWarning, match="1/20 of the"):
        viz.czml(leo_states[::6])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        viz.czml(leo_states[::4])


def test_czml_checks_its_input(leo_states):
    with pytest.raises(ValueError, match="propagate"):
        viz.czml(leo_states[0])
    with pytest.raises(TypeError, match="propagation result"):
        viz.czml(object())
    frameless = leo_states.copy()
    frameless.frame = None
    with pytest.raises(ValueError, match="assume_frame"):
        viz.czml(frameless)
    (packet,) = viz.czml(frameless, assume_frame=EME2000)
    np.testing.assert_allclose(
        _samples(packet), _samples(viz.czml(leo_states)[0]), rtol=0, atol=0
    )


def test_czml_document_and_file(leo_states, tmp_path):
    leo = viz.czml(leo_states, name="leo1")
    times = leo_states.time[0] + np.arange(0, 200, 2) * u.min
    high = viz.czml(_circular(times, radius=12000.0), name="high")
    document = viz.czml_document(leo, high, name="two orbits")
    preamble = document.packets[0]
    assert preamble.id == "document"
    assert preamble.name == "two orbits"
    clock = preamble.clock
    # From the earliest start to the latest end, the shortest orbit in 30 s
    assert clock.interval.start == _iso(times[0])
    assert clock.interval.end == _iso(times[-1])
    period = tell.elementval(leo_states[0], "period").to_value(u.s)
    assert clock.multiplier == pytest.approx(period / 30)
    assert clock.range == "LOOP_STOP"

    path = tmp_path / "orbits.czml"
    viz.write_czml(document, path)
    text = path.read_text()
    assert [p["id"] for p in json.loads(text)] == ["document", "leo1", "high"]
    again = czml3.Document.model_validate_json(text)
    assert [p.id for p in again.packets] == ["document", "leo1", "high"]
    # Packets alone are written with a document around them
    viz.write_czml(leo, tmp_path / "leo.czml")
    assert json.loads((tmp_path / "leo.czml").read_text())[0]["id"] == "document"

    with pytest.raises(ValueError, match="unique"):
        viz.czml_document(leo, viz.czml(leo_states, name="leo1"))


# --- The CesiumViewer widget ---------------------------------------------------


def _ids(viewer):
    return [packet["id"] for packet in viewer.czml]


def test_viewer_shows_packets_and_states(leo_states):
    viewer = viz.CesiumViewer(viz.czml(leo_states, name="leo1"), title="demo")
    assert _ids(viewer) == ["document", "leo1"]
    assert viewer.czml[0]["name"] == "demo"
    assert viewer.czml[0]["clock"]["range"] == "LOOP_STOP"
    assert viewer.imagery == "offline"
    assert viewer.height == 500
    # What the browser gets is the JSON of the document
    expected = json.loads(viz.czml_document(viz.czml(leo_states, name="leo1")).dumps())
    assert viewer.czml[1] == expected[1]
    # A series of states is turned into packets
    assert _ids(viz.CesiumViewer(leo_states)) == ["document", "orbit"]


def test_viewer_add_and_clear(leo_states):
    viewer = viz.CesiumViewer(viz.czml(leo_states, name="leo1"))
    changes = []
    viewer.observe(lambda change: changes.append(change["new"]), names="czml")
    times = leo_states.time[0] + np.arange(0, 400, 2) * u.min
    viewer.add(viz.czml(_circular(times, radius=12000.0), name="high"))
    assert _ids(viewer) == ["document", "leo1", "high"]
    # The clock now spans both
    assert viewer.czml[0]["clock"]["interval"].endswith(_iso(times[-1]))
    viewer.clear()
    assert viewer.czml == []
    assert [len(c) for c in changes] == [3, 0]
    viewer.add(viz.czml(leo_states, name="again"))
    assert _ids(viewer) == ["document", "again"]
    with pytest.raises(ValueError, match="unique"):
        viewer.add(viz.czml(leo_states, name="again"))
    with pytest.raises(TypeError, match="czml3.Document"):
        viewer.add("leo1")


def test_viewer_keeps_a_documents_clock(leo_states):
    clock = {"multiplier": 10, "currentTime": _iso(leo_states.time[5])}
    document = viz.czml_document(viz.czml(leo_states), clock=clock)
    viewer = viz.CesiumViewer(document)
    assert viewer.czml[0]["clock"]["multiplier"] == 10
    # With more objects, a new document spans them all
    viewer.add(viz.czml(leo_states, name="second"))
    assert _ids(viewer) == ["document", "orbit", "second"]
    assert viewer.czml[0]["clock"]["multiplier"] != 10


def test_viewer_ion_token_is_not_saved(leo_states, monkeypatch):
    monkeypatch.delenv("CESIUM_ION_TOKEN", raising=False)
    with pytest.raises(ValueError, match="CESIUM_ION_TOKEN"):
        viz.CesiumViewer(leo_states, imagery="ion")
    with pytest.raises(ValueError, match="imagery"):
        viz.CesiumViewer(leo_states, imagery="bing")
    token = "secret-token"  # noqa: S105 - a stand-in, not a real token
    viewer = viz.CesiumViewer(leo_states, imagery="ion", ion_token=token)
    # Not in the widget's state, which the notebook saves
    assert "secret-token" not in json.dumps(viewer.get_state(), default=str)
    # Sent when the browser says it's ready
    sent = []
    monkeypatch.setattr(viewer, "send", sent.append)
    viewer._on_message(viewer, {"type": "ready"}, [])
    assert sent == [{"type": "ion_token", "token": "secret-token"}]
    monkeypatch.setenv("CESIUM_ION_TOKEN", "from-env")
    viewer = viz.CesiumViewer(leo_states, imagery="ion")
    sent = []
    monkeypatch.setattr(viewer, "send", sent.append)
    viewer._on_message(viewer, {"type": "ready"}, [])
    assert sent == [{"type": "ion_token", "token": "from-env"}]
    # Without ion, nothing is sent
    viewer = viz.CesiumViewer(leo_states)
    sent = []
    monkeypatch.setattr(viewer, "send", sent.append)
    viewer._on_message(viewer, {"type": "ready"}, [])
    assert sent == []


def test_show(leo_states):
    viewer = viz.show(leo_states, color="#7b3294", height=300, name="leo 1")
    assert isinstance(viewer, viz.CesiumViewer)
    assert viewer.height == 300
    # name= names the orbit, as for czml; title= names the document
    assert _ids(viewer) == ["document", "leo-1"]
    assert viewer.czml[1]["label"]["text"] == "leo 1"
    viewer.track("leo-1")
    titled = viz.show(leo_states, name="leo1", title="demo")
    assert titled.czml[0]["name"] == "demo"
    assert _ids(titled) == ["document", "leo1"]
    assert viewer.czml[1]["point"]["color"]["rgba"] == [123, 50, 148, 255]
    # Several series get numbered names
    two = viz.show(leo_states, leo_states[::2])
    assert _ids(two) == ["document", "orbit-1", "orbit-2"]
    mixed = viz.show(viz.czml(leo_states, name="given"), leo_states)
    assert _ids(mixed) == ["document", "given", "orbit"]
    # Defaults that differ stay as they are; repeats are numbered,
    # descriptions too
    result = tell.propagate(
        tell.pvt(tell.sample_orbit("leo1")),
        np.arange(0, 20) * u.min,
        propagator="keplerian",
        output="pvt",
    )
    assert _ids(viz.show(result, leo_states)) == ["document", "keplerian", "orbit"]
    both = viz.show(result, result)
    assert _ids(both) == ["document", "keplerian-1", "keplerian-2"]
    assert both.czml[2]["label"]["text"] == "keplerian 2"
    assert both.czml[2]["description"].startswith("<p><b>keplerian 2</b></p>")


# --- Results, ephemerides and element sets (I5) ---------------------------------

ISS_TLE = (
    "1 25544U 98067A   24306.50000000  .00001234  00000-0  23456-4 0  9991",
    "2 25544  51.6436 150.1234 0001234  90.1234 270.0123 15.49567890123456",
)


def _gcrf_xyz(states):
    return tell.transform_state(states, GCRF).position_vector.to_value(u.m)


@pytest.mark.parametrize("propagator", ["keplerian", "numerical"])
def test_czml_of_a_result(propagator):
    initial = tell.pvt(tell.sample_orbit("leo1"))
    result = tell.propagate(
        initial, np.arange(0, 30) * u.min, propagator=propagator, output="pvt"
    )
    (packet,) = viz.czml(result)
    assert packet.name == packet.id == propagator
    np.testing.assert_allclose(
        _samples(packet)[:, 1:], _gcrf_xyz(result.pvt()), rtol=0, atol=1e-3
    )
    # The default description: the frame, the propagator and the elements
    assert f"<td>{propagator}</td>" in packet.description
    assert "Earth EME2000" in packet.description
    assert "inclination" in packet.description
    assert viz.czml(result, description="mine")[0].description == "mine"
    document = viz.czml_document([packet])
    czml3.Document.model_validate_json(document.dumps())


def test_czml_of_a_multibody_result():
    environment = tell.ForceEnvironment(point_mass_bodies=("Sun", "Earth", "Moon"))
    initial = tell.pvt(tell.sample_orbit("leo1"))
    result = tell.propagate(
        initial, np.arange(0, 30) * u.min, forceenv=environment, output="pvt"
    )
    assert result.pvt().frame.origin != "Earth"
    (packet,) = viz.czml(result)
    np.testing.assert_allclose(
        _samples(packet)[:, 1:], _gcrf_xyz(result.pvt()), rtol=0, atol=1e-3
    )
    # Elements about the Earth, not the barycentre
    assert "<th>period</th><td>9" in packet.description


def test_czml_of_a_result_that_stopped_early():
    initial = tell.kepler(
        {
            "altper": 160 * u.km,
            "altapo": 20250 * u.km,
            "inc": 28.5 * u.deg,
            "argper": 0 * u.deg,
            "raan": 0 * u.deg,
            "ma": 180 * u.deg,
        },
        tell.abstime("2026-01-01 08:05:00"),
    ).pvt()
    result = tell.propagate(
        initial,
        np.arange(0, 300, 2) * u.min,
        events={"altitude": 5000 * u.km, "eclipse": [], "visibility": []},
        forceenv=tell.setgravity(2, 0),
        propagator="keplerian",
        output="pvt",
    )
    assert result.termination_reason == "altitude"
    (packet,) = viz.czml(result)
    stop = result.final_state.time
    assert packet.availability.end == viz.czml.__globals__["_iso"](stop, "end")
    samples = _samples(packet)
    zero = tell.abstime(packet.position.epoch.rstrip("Z"))
    assert samples[-1, 0] == pytest.approx((stop - zero).to_value(u.s), abs=1e-6)
    np.testing.assert_allclose(
        samples[-1, 1:], _gcrf_xyz(result.final_state), rtol=0, atol=1e-3
    )


def test_czml_of_a_callback_result():
    result = tell.propagate(
        tell.pvt(tell.sample_orbit("leo1")),
        np.arange(0, 3) * u.min,
        propagator="keplerian",
        mode="callback",
        callback=lambda *args: None,
    )
    with pytest.raises(ValueError, match="callback"):
        viz.czml(result)


def test_czml_of_an_ephemeris():
    initial = tell.pvt(tell.sample_orbit("leo1"))
    result = tell.propagate(initial, 90 * u.min, mode="ephemeris")
    trajectory = result.trajectory
    (packet,) = viz.czml(trajectory)
    samples = _samples(packet)
    # Evenly spaced, about 1/120 of the period, from the start to the end
    steps = np.diff(samples[:, 0])
    np.testing.assert_allclose(steps, steps[0], rtol=0, atol=1e-6)
    period = tell.elementval(initial, "period").to_value(u.s)
    assert period / 120 * 0.99 < steps[0] <= period / 120
    span = (trajectory.end_time - trajectory.start_time).to_value(u.s)
    assert samples[-1, 0] - samples[0, 0] == pytest.approx(span, abs=1e-6)
    times = trajectory.start_time + samples[:, 0] * u.s
    np.testing.assert_allclose(
        samples[:, 1:], _gcrf_xyz(trajectory.at(times).states), rtol=0, atol=1e-3
    )
    with pytest.warns(UserWarning, match="1/20 of the"):
        (coarse,) = viz.czml(trajectory, step=10 * u.min)
    assert len(_samples(coarse)) == 10


def test_czml_of_an_element_set():
    elset = tell.MeanElementSetT(
        {}, tell.abstime("2024-11-01T12:00:00"), ISS_TLE, "SGP4", {}
    )
    (packet,) = viz.czml(elset)
    assert packet.name == "NORAD 25544"
    assert packet.id == "norad-25544"
    assert "<td>sgp4</td>" in packet.description
    samples = _samples(packet)
    # One period, from the mean motion in the TLE
    period = 86400 / 15.49567890123456
    assert samples[-1, 0] - samples[0, 0] == pytest.approx(period, abs=1e-6)
    assert len(samples) == 121
    reference = tell.propagate(elset, samples[:, 0] * u.s, output="pvt")
    np.testing.assert_allclose(
        samples[:, 1:], _gcrf_xyz(reference.pvt()), rtol=0, atol=1e-3
    )
    named = tell.MeanElementSetT(
        {}, elset.time, ISS_TLE, "SGP4", {"name": "ISS (ZARYA)"}
    )
    (short,) = viz.czml(named, duration=10 * u.min, step=1 * u.min)
    assert short.name == "ISS (ZARYA)"
    assert len(_samples(short)) == 11
    series = tell.MeanElementSetT(
        {},
        elset.time + [0, 1] * u.day,
        [list(ISS_TLE[:1]) * 2, list(ISS_TLE[1:]) * 2],
        "SGP4",
        {},
    )
    with pytest.raises(ValueError, match="one"):
        viz.czml(series)


def test_plot_cesium(leo_states):
    viewer = leo_states.plot.cesium(name="leo 1", height=200)
    assert _ids(viewer) == ["document", "leo-1"]
    assert viewer.height == 200
    assert "cesium" in dir(leo_states.plot)
    # The same CZML as viz.show, for states and for a result
    assert viewer.czml == viz.show(leo_states, name="leo 1").czml


def test_plot_cesium_of_a_result(event_result):
    style = {"name": "leo2", "stations": [KOKEE], "frame": "fixed"}
    assert "cesium" in dir(event_result.plot)
    assert (
        event_result.plot.cesium(**style).czml == viz.show(event_result, **style).czml
    )


def test_viewer_front_end_is_packaged():
    from importlib.resources import files

    static = files("tellurion.viz") / "static"
    script = (static / "viewer.js").read_text()
    assert "export default { render }" in script
    assert "preloadIcrfFixed" in script
    assert (static / "viewer.css").is_file()
    from tellurion.viz.widget import CESIUM_VERSION

    assert viz.CesiumViewer().cesium_version == CESIUM_VERSION


def test_viewer_camera(leo_states):
    viewer = viz.CesiumViewer(leo_states)
    assert viewer.camera == "inertial"
    viewer.camera = "fixed"
    assert viz.CesiumViewer(leo_states, camera="fixed").camera == "fixed"
    assert viz.show(leo_states, camera="fixed").camera == "fixed"
    with pytest.raises(Exception, match="camera must be one of"):
        viewer.camera = "orbit"


VIEW = {
    "position": [-9.5e6, -4.2e6, 3.6e6],
    "direction": [0.88, 0.39, -0.27],
    "up": [0.25, 0.11, 0.96],
}


def test_viewer_view_speed_playing(leo_states):
    viewer = viz.CesiumViewer(leo_states)
    # Until the browser reports: the overview, the document's speed, paused
    assert viewer.view == {}
    assert viewer.speed is None
    assert viewer.playing is False
    started = viz.show(leo_states, view=VIEW, speed=12.5, playing=True)
    assert started.view == VIEW
    assert started.speed == 12.5
    assert started.playing is True
    # Arrays do, and are kept as lists of floats, as they're sent
    viewer.view = {key: np.array(value) for key, value in VIEW.items()}
    assert viewer.view == VIEW
    assert all(type(x) is float for x in viewer.view["up"])
    viewer.view = {}
    assert viewer.view == {}
    viewer.speed = -60
    assert viewer.speed == -60
    with pytest.raises(Exception, match="view must have position, direction, up"):
        viewer.view = {"position": VIEW["position"]}
    with pytest.raises(Exception, match="'up' must be three finite numbers"):
        viewer.view = {**VIEW, "up": [0, 1]}
    with pytest.raises(Exception, match="'direction' can't be zero"):
        viewer.view = {**VIEW, "direction": [0, 0, 0]}
    for speed in (0, float("nan")):
        with pytest.raises(Exception, match="speed must be a finite number"):
            viewer.speed = speed


def test_viewer_track(leo_states):
    viewer = viz.show(leo_states, leo_states[::2])
    viewer.track("orbit-2")
    assert viewer.tracked == "orbit-2"
    viewer.track()
    assert viewer.tracked == ""
    with pytest.raises(ValueError, match="orbit-1, orbit-2"):
        viewer.track("orbit")
    # An object that goes away is no longer followed
    viewer.track("orbit-1")
    viewer.clear()
    assert viewer.tracked == ""
    viewer.add(viz.czml(leo_states, name="other"))
    assert viewer.tracked == ""


def test_viewer_goto_and_current_time(leo_states):
    viewer = viz.CesiumViewer(viz.czml(leo_states))
    # Before the browser reports, the view is at the clock's start
    assert abs(viewer.current_time - leo_states.time[0]) < 1 * u.ms
    target = leo_states.time[0] + 1234.5678 * u.s
    viewer.goto(target)
    assert viewer.current_time.scale == "utc"
    assert abs(viewer.current_time - target) <= 0.5 * u.ms
    # A time in any scale
    viewer.goto(target.tt)
    assert abs(viewer.current_time - target) <= 0.5 * u.ms
    with pytest.raises(ValueError, match="outside the view's span"):
        viewer.goto(leo_states.time[-1] + 1 * u.h)
    with pytest.raises(ValueError, match="single time"):
        viewer.goto(leo_states.time[:2])
    # The browser's report sets it too
    viewer.time = "2026-01-01T07:00:00.250Z"
    assert viewer.current_time.utc.isot == "2026-01-01T07:00:00.250"
    viewer.clear()
    assert viewer.current_time is None
    with pytest.raises(ValueError, match="nothing is shown"):
        viewer.goto(target)


def test_viewer_goto_a_leap_second():
    times = Time("2016-12-31T23:55:00", scale="utc") + np.arange(21) * 30 * u.s
    viewer = viz.CesiumViewer(_circular(times))
    viewer.goto("2016-12-31T23:59:60.5")
    assert viewer.time == "2016-12-31T23:59:60.500Z"
    assert viewer.current_time.utc.isot == "2016-12-31T23:59:60.500"


def _saved_state(page):
    start = page.index("const state = ") + len("const state = ")
    end = page.index(";\nconst handlers")
    return json.loads(page[start:end].replace("<\\/", "</"))


def test_save_html(leo_states, tmp_path):
    viewer = viz.show(leo_states, name="leo1", title="One orbit")
    viewer.goto(leo_states.time[30])
    viewer.camera = "fixed"
    viewer.track("leo1")
    viewer.view = VIEW
    viewer.speed = 30.0
    viewer.playing = True
    path = tmp_path / "leo1.html"
    viewer.save_html(path)
    page = path.read_text()
    assert page.startswith("<!DOCTYPE html>")
    assert "<title>One orbit</title>" in page
    # The viewer's script, as a module of the page, started on the state
    assert "export default" not in page
    assert "async function render(" in page
    assert 'render({ model, el: document.getElementById("tellurion-viewer") });' in page
    state = _saved_state(page)
    assert state["czml"] == viewer.czml
    # It opens where the view is, filling the window
    assert state["time"] == viewer.time
    assert state["camera"] == "fixed"
    assert state["tracked"] == "leo1"
    assert state["view"] == VIEW
    assert state["speed"] == 30.0
    assert state["playing"] is True
    assert state["height"] == 0
    assert state["imagery"] == "offline"
    viewer.save_html(tmp_path / "titled.html", title="A <b>title</b>")
    assert (
        "<title>A &lt;b&gt;title&lt;/b&gt;</title>"
        in (tmp_path / "titled.html").read_text()
    )


def test_save_html_keeps_scripts_closed(leo_states, tmp_path):
    # A description with "</script>" can't end the page's script early
    viewer = viz.CesiumViewer(
        viz.czml(leo_states, description="<p>a</p></script><script>alert(1)</script>")
    )
    viewer.save_html(tmp_path / "page.html")
    page = (tmp_path / "page.html").read_text()
    assert page.count("</script>") == 1
    assert _saved_state(page)["czml"][1]["description"].endswith("alert(1)</script>")


def test_viewer_ion_token_from_credentials(leo_states, monkeypatch):
    """The token can come from tell.set_credentials or tell.credentials,
    as for the other data providers (#79)."""
    monkeypatch.delenv("CESIUM_ION_TOKEN", raising=False)

    def sent_token():
        viewer = viz.CesiumViewer(leo_states, imagery="ion")
        sent = []
        monkeypatch.setattr(viewer, "send", sent.append)
        viewer._on_message(viewer, {"type": "ready"}, [])
        return sent

    with tell.credentials("cesium_ion", token="from-context"):  # noqa: S106 - a stand-in
        assert sent_token() == [{"type": "ion_token", "token": "from-context"}]
    tell.set_credentials("cesium_ion", token="from-process")  # noqa: S106 - a stand-in
    try:
        assert sent_token() == [{"type": "ion_token", "token": "from-process"}]
    finally:
        tell.set_credentials("cesium_ion")
    with pytest.raises(tell.CredentialsError, match="ion_token="):
        sent_token()


def test_save_html_never_writes_the_ion_token(leo_states, tmp_path):
    token = "secret-token"  # noqa: S105 - a stand-in, not a real token
    viewer = viz.CesiumViewer(leo_states, imagery="ion", ion_token=token)
    with pytest.warns(UserWarning, match="offline imagery"):
        viewer.save_html(tmp_path / "page.html")
    page = (tmp_path / "page.html").read_text()
    assert token not in page
    assert _saved_state(page)["imagery"] == "offline"
    viz.CesiumViewer(leo_states, imagery="osm").save_html(tmp_path / "osm.html")
    assert _saved_state((tmp_path / "osm.html").read_text())["imagery"] == "osm"
    with pytest.raises(ValueError, match="nothing is shown"):
        viz.CesiumViewer().save_html(tmp_path / "empty.html")


def test_front_end_handles_file_pages():
    from importlib.resources import files

    script = (files("tellurion.viz") / "static" / "viewer.js").read_text()
    # Workers from a file:// page start from data: URLs, not blob: URLs
    assert 'location.protocol === "file:"' in script
    assert "data:text/javascript" in script


# --- Earth-fixed frame and ground track (I4) --------------------------------------

ITRF = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)


def test_czml_in_the_fixed_frame(leo_states):
    (packet,) = viz.czml(leo_states, frame="fixed")
    assert packet.position.referenceFrame == czml3.enums.ReferenceFrames.FIXED
    expected = tell.transform_pvt(leo_states, ITRF).position_vector.to_value(u.m)
    np.testing.assert_allclose(_samples(packet)[:, 1:], expected, rtol=0, atol=1e-3)
    (inertial,) = viz.czml(leo_states)
    assert inertial.position.referenceFrame == czml3.enums.ReferenceFrames.INERTIAL
    np.testing.assert_array_equal(_samples(packet)[:, 0], _samples(inertial)[:, 0])
    (velocity,) = viz.czml(leo_states, frame="fixed", use_velocity=True)
    expected = tell.transform_pvt(leo_states, ITRF).velocity_vector.to_value(u.m / u.s)
    np.testing.assert_allclose(
        _samples(velocity, 7)[:, 4:], expected, rtol=0, atol=1e-6
    )
    with pytest.raises(ValueError, match="inertial, fixed"):
        viz.czml(leo_states, frame="ITRF")


def _orekit_geodetic(states):
    """Geodetic latitude and longitude on WGS84, from Orekit called directly."""
    from org.hipparchus.geometry.euclidean.threed import Vector3D
    from org.orekit.bodies import OneAxisEllipsoid
    from org.orekit.frames import FramesFactory
    from org.orekit.utils import Constants, IERSConventions

    from tellurion.ork.convert import _abstime_to_okad

    itrf = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
    earth = OneAxisEllipsoid(
        Constants.WGS84_EARTH_EQUATORIAL_RADIUS, Constants.WGS84_EARTH_FLATTENING, itrf
    )
    eme2000 = FramesFactory.getEME2000()
    result = []
    for state in states:
        x, y, z = map(float, state.position_vector.to_value(u.m))
        point = earth.transform(
            Vector3D(x, y, z), eme2000, _abstime_to_okad(state.time)
        )
        result.append(
            [np.degrees(point.getLatitude()), np.degrees(point.getLongitude())]
        )
    return np.array(result)


@pytest.mark.parametrize("frame", ["inertial", "fixed"])
def test_czml_ground_track(leo_states, frame):
    states = leo_states[::4]
    satellite, track = viz.czml(states, name="leo1", frame=frame, ground_track=True)
    assert track.id == "leo1-ground-track"
    assert track.name == "leo1 ground track"
    assert track.position.referenceFrame == czml3.enums.ReferenceFrames.FIXED
    assert track.availability == satellite.availability
    assert track.position.epoch == satellite.position.epoch
    samples = np.reshape(track.position.cartographicDegrees.values, (-1, 4))
    np.testing.assert_array_equal(samples[:, 0], _samples(satellite)[:, 0])
    np.testing.assert_array_equal(samples[:, 3], 0)
    expected = _orekit_geodetic(states)
    np.testing.assert_allclose(samples[:, 2], expected[:, 0], rtol=0, atol=1e-9)
    np.testing.assert_allclose(samples[:, 1], expected[:, 1], rtol=0, atol=1e-9)
    document = viz.czml_document(viz.czml(states, ground_track=True))
    czml3.Document.model_validate_json(document.dumps())


def test_ground_track_of_a_result_that_stopped_early():
    initial = tell.kepler(
        {
            "altper": 160 * u.km,
            "altapo": 20250 * u.km,
            "inc": 28.5 * u.deg,
            "argper": 0 * u.deg,
            "raan": 0 * u.deg,
            "ma": 180 * u.deg,
        },
        tell.abstime("2026-01-01 08:05:00"),
    ).pvt()
    result = tell.propagate(
        initial,
        np.arange(0, 300, 2) * u.min,
        events={"altitude": 5000 * u.km, "eclipse": [], "visibility": []},
        forceenv=tell.setgravity(2, 0),
        propagator="keplerian",
        output="pvt",
    )
    satellite, track = viz.czml(result, frame="fixed", ground_track=True)
    samples = np.reshape(track.position.cartographicDegrees.values, (-1, 4))
    assert len(samples) == len(_samples(satellite)) == len(result.pvt()) + 1
    last = _orekit_geodetic([tell.transform_pvt(result.final_state, EME2000)])
    np.testing.assert_allclose(samples[-1, 2:0:-1], last[0], rtol=0, atol=1e-9)


def test_show_numbers_ground_tracks_with_their_orbits(leo_states):
    viewer = viz.show(leo_states, leo_states[::2], ground_track=True)
    assert _ids(viewer) == [
        "document",
        "orbit-1",
        "orbit-1-ground-track",
        "orbit-2",
        "orbit-2-ground-track",
    ]
    assert viewer.czml[2]["name"] == "orbit 1 ground track"


# --- Eclipses, stations and lines of sight (I6) -----------------------------------

KOKEE = tell.Station(tell.lla(22.13 * u.deg, -159.67 * u.deg, 1170 * u.m), "Kokee Park")
COLLEGE_PARK = tell.Station(
    tell.lla(38.99 * u.deg, -76.94 * u.deg, 50 * u.m), "College Park"
)


@pytest.fixture(scope="module")
def event_result():
    """Three revolutions of leo2, with eclipse and visibility events."""
    initial = tell.pvt(tell.sample_orbit("leo2"))
    return tell.propagate(
        initial,
        np.arange(0, 290) * u.min,
        events={"eclipse": [True, True], "visibility": [KOKEE, COLLEGE_PARK]},
        output="pvt",
    )


def _spans(collection):
    """(start, end, value) of an interval collection, from its CZML."""
    spans = []
    for interval in json.loads(json.dumps(collection.to_dict())):
        start, end = interval.pop("interval").split("/")
        spans.append((start, end, next(iter(interval.values()))))
    return spans


def test_eclipse_colors(event_result):
    from tellurion.viz.czml import ECLIPSE_COLORS, _iso, _rgba

    (packet,) = viz.czml(event_result, name="leo2")
    spans = _spans(packet.point.color)
    transitions = event_result.events["sun transition"]
    kinds = transitions.aux["eclipse"]
    # The boundaries are the event times, exactly, between the availability's
    start, end = str(packet.availability.start), str(packet.availability.end)
    assert [a for a, _, _ in spans] == [start, *[_iso(t) for t in transitions.time]]
    assert [b for _, b, _ in spans] == [*[_iso(t) for t in transitions.time], end]
    names = {"s": "sunlit", "p": "penumbra", "u": "umbra"}
    expected = [names[kinds[0][0]], *[names[k[1]] for k in kinds]]
    assert [c for _, _, c in spans] == [_rgba(ECLIPSE_COLORS[n]) for n in expected]
    # The label and path keep the orbit's color
    assert packet.label.fillColor.rgba.values == _rgba(
        viz.czml.__globals__["DEFAULT_COLOR"]
    )

    (mine,) = viz.czml(event_result, eclipse_colors={"umbra": "#000000"})
    assert [0, 0, 0, 255] in [c for _, _, c in _spans(mine.point.color)]
    (plain,) = viz.czml(event_result, eclipse=False)
    assert plain.point.color.rgba.values == _rgba(viz.czml.__globals__["DEFAULT_COLOR"])
    with pytest.raises(ValueError, match="eclipse_colors takes"):
        viz.czml(event_result, eclipse_colors={"night": "#000000"})


def test_no_events_one_color_and_no_lines(leo_states):
    result = tell.propagate(
        tell.pvt(tell.sample_orbit("leo1")),
        np.arange(0, 30) * u.min,
        propagator="keplerian",
        output="pvt",
    )
    packets = viz.czml(result, stations=[KOKEE])
    assert [p.id for p in packets] == ["keplerian", "kokee-park"]
    assert packets[0].point.color.rgba is not None
    with pytest.raises(ValueError, match="eclipse events"):
        viz.czml(result, eclipse=True)
    with pytest.raises(ValueError, match="eclipse events"):
        viz.czml(leo_states, eclipse=True)


def test_station_position():
    (packet,) = viz.czml(KOKEE)
    assert packet.id == "kokee-park"
    assert packet.label.text == "Kokee Park"
    assert packet.position.referenceFrame == czml3.enums.ReferenceFrames.FIXED
    xyz = np.array(packet.position.cartesian.values)
    # Where Orekit puts the station for visibility, to 1 mm
    time = tell.abstime("2026-01-01T09:30:00")
    site = tell.transform_pvt(tell.site_state(KOKEE, time), ITRF)
    np.testing.assert_allclose(
        xyz, site.position_vector.to_value(u.m), rtol=0, atol=1e-3
    )
    # and back to the station's latitude and longitude
    geodetic = tell.earth_fixed_to_geodetic(xyz * u.m)
    assert geodetic["latitude"].to_value(u.deg) == pytest.approx(22.13, abs=1e-9)
    assert geodetic["longitude"].to_value(u.deg) == pytest.approx(-159.67, abs=1e-9)
    (styled,) = viz.czml(KOKEE, name="Kokee", color="#00ff00")
    assert styled.id == "kokee"
    assert styled.point.color.rgba.values == [0, 255, 0, 255]


def test_lines_of_sight(event_result):
    from tellurion.viz.czml import _iso

    packets = viz.czml(event_result, name="leo2", stations=[KOKEE, COLLEGE_PARK])
    assert [p.id for p in packets] == [
        "leo2",
        "kokee-park",
        "leo2-kokee-park-line-of-sight",
        "college-park",
    ]
    line = packets[2]
    assert line.polyline.positions.references.values == [
        "kokee-park#position",
        "leo2#position",
    ]
    spans = _spans(line.polyline.show)
    transitions = event_result.events["visibility"]["Kokee Park"]
    kinds = transitions.aux["Kokee Park visibility"]
    # Shown exactly between each rise and set
    shown = [(a, b) for a, b, seen in spans if seen]
    rises = [_iso(t) for t, k in zip(transitions.time, kinds, strict=True) if k == "ny"]
    sets = [_iso(t) for t, k in zip(transitions.time, kinds, strict=True) if k == "yn"]
    assert shown == list(zip(rises, sets, strict=True))
    assert spans[0][0] == str(packets[0].availability.start)
    assert spans[-1][1] == str(packets[0].availability.end)
    document = viz.czml_document(packets)
    czml3.Document.model_validate_json(document.dumps())


def test_show_with_stations(event_result):
    viewer = viz.show(
        event_result, event_result, KOKEE, stations=[KOKEE], color="#00ff00"
    )
    # One station packet, in its own color; each orbit's line refers to it
    assert _ids(viewer) == [
        "document",
        "numerical-1",
        "kokee-park",
        "numerical-1-kokee-park-line-of-sight",
        "numerical-2",
        "numerical-2-kokee-park-line-of-sight",
    ]
    station = viewer.czml[2]
    assert station["point"]["color"]["rgba"] == [228, 26, 28, 255]
    line = viewer.czml[5]
    assert line["polyline"]["positions"]["references"] == [
        "kokee-park#position",
        "numerical-2#position",
    ]
    assert line["name"] == "Kokee Park to numerical 2"


def test_static_view_for_where_no_kernel_runs(leo_states):
    import html

    data, _ = viz.show(
        leo_states,
        name="leo1",
        ion_token="secret-token",  # noqa: S106 - a stand-in
    )._repr_mimebundle_()
    assert "application/vnd.jupyter.widget-view+json" in data
    frame = data["text/html"]
    assert frame.startswith('<iframe srcdoc="')
    assert "height: 500px" in frame
    assert 'loading="lazy"' in frame
    page = html.unescape(frame.split('srcdoc="', 1)[1].split('" title=', 1)[0])
    assert _saved_state(page)["czml"][1]["id"] == "leo1"
    assert "secret-token" not in frame
    # ion imagery: the page uses the offline imagery, without a warning
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ion = viz.show(
            leo_states,
            imagery="ion",
            ion_token="secret-token",  # noqa: S106 - a stand-in
            height=0,
        )
        data, _ = ion._repr_mimebundle_()
    assert "secret-token" not in data["text/html"]
    assert "height: 500px" in data["text/html"]
    # Nothing shown, no page
    data, _ = viz.CesiumViewer()._repr_mimebundle_()
    assert "text/html" not in data


def test_czml_of_an_ephemeris_mode_result():
    station = KOKEE
    result = tell.propagate(
        tell.pvt(tell.sample_orbit("leo2")),
        3 * u.hour,
        events={"visibility": [station]},
        mode="ephemeris",
    )
    satellite, _, line = viz.czml(result, stations=[station])
    assert satellite.name == result.propagator
    samples = _samples(satellite)
    period = tell.elementval(tell.pvt(tell.sample_orbit("leo2")), "period")
    assert len(samples) > 3 * u.hour / period * 120
    assert samples[-1, 0] == pytest.approx(3 * 3600, abs=1e-6)
    assert any(seen for _, _, seen in _spans(line.polyline.show))


# --- Elevation masks -----------------------------------------------------------


def test_elevation_mask():
    station, mask = viz.czml(KOKEE, elevation_mask=True)
    assert mask.id == "kokee-park-elevation-mask"
    assert mask.position.referenceFrame == czml3.enums.ReferenceFrames.FIXED
    cylinder = mask.cylinder
    height = cylinder.length
    assert height == pytest.approx(1000e3)
    assert cylinder.bottomRadius == 0
    assert cylinder.topRadius == pytest.approx(height / np.tan(np.radians(10)))
    assert cylinder.material.solidColor.color.rgba.values[3] < 255

    # CesiumJS stands the cylinder on the ellipsoid's normal through its
    # center: the apex is at the station, and a point on the rim is at the
    # station's minimum elevation, as Orekit observes it
    xyz = np.array(station.position.cartesian.values)
    center = np.array(mask.position.cartesian.values)
    up = (center - xyz) / np.linalg.norm(center - xyz)
    assert np.linalg.norm(center - xyz) == pytest.approx(height / 2, abs=1e-6)
    geodetic = tell.earth_fixed_to_geodetic(center * u.m, earth_model="wgs84")
    latitude = geodetic["latitude"].to_value(u.rad)
    longitude = geodetic["longitude"].to_value(u.rad)
    normal = [
        np.cos(latitude) * np.cos(longitude),
        np.cos(latitude) * np.sin(longitude),
        np.sin(latitude),
    ]
    np.testing.assert_allclose(up, normal, rtol=0, atol=1e-12)
    east = np.cross([0, 0, 1], up)
    rim = center + up * height / 2 + east / np.linalg.norm(east) * cylinder.topRadius
    time = tell.abstime("2026-01-01")
    seen = tell.state_to_observation(
        tell.PositionT(time=time, cartesian=rim * u.m, frame=ITRF), KOKEE
    ).obs
    assert seen["elev"].to_value(u.deg) == pytest.approx(10, abs=1e-6)

    (_, tall) = viz.czml(KOKEE, elevation_mask=True, mask_height=2000 * u.km)
    assert tall.cylinder.length == pytest.approx(2000e3)
    with pytest.raises(ValueError, match="positive"):
        viz.czml(KOKEE, elevation_mask=True, mask_height=0 * u.km)
    flat = tell.Station(KOKEE.location, "Flat", minimum_elevation=0 * u.deg)
    with pytest.raises(ValueError, match="above the horizon"):
        viz.czml(flat, elevation_mask=True)


def test_elevation_masks_in_show(event_result):
    viewer = viz.show(event_result, stations=[KOKEE], elevation_mask=True)
    assert "kokee-park-elevation-mask" in _ids(viewer)
    alone = viz.show(event_result, KOKEE, elevation_mask=True)
    assert _ids(alone)[-2:] == ["kokee-park", "kokee-park-elevation-mask"]
    assert "kokee-park-elevation-mask" not in _ids(viz.show(event_result, KOKEE))


def test_viewer_knows_colab(monkeypatch):
    # In Colab the browser runs CesiumJS's workers in frames
    import sys
    import types

    assert not viz.CesiumViewer()._colab
    monkeypatch.setitem(sys.modules, "google.colab", types.ModuleType("google.colab"))
    assert viz.CesiumViewer()._colab
