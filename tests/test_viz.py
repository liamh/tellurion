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


def test_import_tellurion_does_not_import_czml3():
    code = "import sys, tellurion; print('czml3' in sys.modules)"
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip().splitlines()[-1] == "False"


def test_missing_czml3_names_the_extra():
    code = (
        "import sys; sys.modules['czml3'] = None\n"
        "try:\n"
        "    import tellurion.viz\n"
        "except ImportError as e:\n"
        "    print(e)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert 'pip install "tellurion[viz]"' in out.stdout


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
    with pytest.raises(TypeError, match=r"result\.pvt\(\)"):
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
