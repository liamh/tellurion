"""Simulated tracking, and what Orekit computes for a measurement (#265)."""

import doctest
import inspect
import subprocess
import sys

import astropy.constants as const
import astropy.units as u
import numpy as np
import pytest

import tellurion as tell
from tellurion import od

pytestmark = pytest.mark.requires_orekit_data

STATIONS = [
    tell.Station(tell.lla(20.7 * u.deg, -156.3 * u.deg, 3 * u.km), "Maui"),
    tell.Station(tell.lla(-7.3 * u.deg, 72.4 * u.deg, 0 * u.km), "Diego Garcia"),
]
ORBIT = tell.sample_orbit("leo2")
SIGMA = {"angles": 20 * u.arcsec, "range": 10 * u.m, "rangerate": 5 * u.cm / u.s}
# So small that a value is what it would be without noise
TINY = {"angles": 1e-7 * u.arcsec, "range": 1 * u.nm, "rangerate": 1 * u.nm / u.s}


def _wrapped(angle):
    return (angle + 180 * u.deg) % (360 * u.deg) - 180 * u.deg


def _states(times, **kwargs):
    return tell.propagate(
        ORBIT, times, include_init=False, output="pvt", **kwargs
    ).pvt()


@pytest.fixture(scope="module")
def exact():
    return od.simulate(ORBIT, STATIONS, 12 * u.hour, sigma=TINY)


@pytest.fixture(scope="module")
def noisy():
    return od.simulate(ORBIT, STATIONS, 12 * u.hour, sigma=SIGMA, seed=1)


def test_values_are_geometric_apart_from_light_time(exact):
    """Against Tellurion's own geometry, with the satellite where it was when
    the signal left it, and the station where it is when the signal arrives."""
    assert len(exact) > 100
    c = const.c
    for name, station in exact.stations.items():
        mine = exact[exact.station == name]
        light_time = (mine.obs["range"] / c).to(u.s)
        assert np.max(light_time) > 4 * u.ms
        left = _states(mine.time - light_time)
        arrived = tell.PositionT(
            time=mine.time, cartesian=left.position_vector, frame=left.frame
        )
        seen = tell.state_to_observation(arrived, station).obs
        cos = np.cos(seen["elev"])
        assert np.all(
            np.abs(_wrapped(mine.obs["azim"] - seen["azim"]) * cos) < 1e-4 * u.arcsec
        )
        assert np.all(np.abs(mine.obs["elev"] - seen["elev"]) < 1e-4 * u.arcsec)
        assert np.all(np.abs(mine.obs["range"] - seen["range"]) < 1 * u.mm)

        # Range rate is the relative velocity along that same line of sight
        site = tell.site_state(station, mine.time)
        sight = left.position_vector - site.position_vector
        sight = sight / np.linalg.norm(sight, axis=1, keepdims=True)
        relative = left.velocity_vector - site.velocity_vector
        expected = np.sum(sight * relative, axis=1)
        assert np.all(np.abs(mine.obs["rangerate"] - expected) < 0.01 * u.mm / u.s)


def test_light_time_is_the_difference_from_state_to_observation(exact):
    mine = exact[exact.station == "Maui"]
    seen = tell.state_to_observation(_states(mine.time), STATIONS[0]).obs
    apart = np.abs(mine.obs["elev"] - seen["elev"]).max()
    assert 1 * u.arcsec < apart < 6 * u.arcsec


def test_sightings_are_every_step_above_the_minimum_elevation():
    station = tell.Station(STATIONS[0].location, "Maui", minimum_elevation=25 * u.deg)
    step = 20 * u.s
    tracking = od.simulate(ORBIT, station, 6 * u.hour, step=step, sigma=TINY)
    times = ORBIT.time + np.arange(6 * 3600 / 20 + 1) * step
    elev = tell.state_to_observation(_states(times), station).obs["elev"]
    expected = times[elev >= 25 * u.deg]
    assert len(tracking) == len(expected) > 20
    assert np.all(np.abs((tracking.time - expected).to(u.us)) < 1 * u.us)


def test_the_last_step_is_included():
    """A whole number of steps ends exactly at the duration."""
    low = tell.Station(STATIONS[0].location, "Maui", minimum_elevation=-90 * u.deg)
    tracking = od.simulate(ORBIT, low, 0.9 * u.s, step=0.3 * u.s, sigma=TINY)
    np.testing.assert_allclose(
        (tracking.time - ORBIT.time).to_value(u.s), [0, 0.3, 0.6, 0.9], atol=1e-6
    )


def test_errors_have_the_given_uncertainties(exact, noisy):
    assert np.all(exact.time == noisy.time)
    assert list(exact.station) == list(noisy.station)
    for name in noisy.obs.dtype.names:
        error = noisy.obs[name] - exact.obs[name]
        if name == "azim":
            error = _wrapped(error)
        scaled = (error / noisy.sigma[name]).to_value(u.one)
        # Within about 4 standard errors, for this seed
        assert abs(np.mean(scaled)) < 4 / np.sqrt(len(scaled))
        assert abs(np.std(scaled) - 1) < 4 / np.sqrt(2 * len(scaled))


def test_seed_repeats_the_errors(noisy):
    assert od.simulate(ORBIT, STATIONS, 12 * u.hour, sigma=SIGMA, seed=1) == noisy
    assert od.simulate(ORBIT, STATIONS, 12 * u.hour, sigma=SIGMA, seed=2) != noisy
    assert od.simulate(ORBIT, STATIONS, 12 * u.hour, sigma=SIGMA) != noisy


def test_only_what_sigma_names_is_measured():
    tracking = od.simulate(
        ORBIT, STATIONS[0], 1 * u.hour, sigma={"rangerate": 5 * u.cm / u.s}
    )
    assert tracking.obs.dtype.names == ("rangerate",)
    assert tracking.sigma["rangerate"][0] == 5 * u.cm / u.s


def test_an_error_can_carry_the_direction_past_the_zenith():
    from tellurion.ork.measurements import _add_noise

    class Up:
        """Errors of one standard deviation upward."""

        def standard_normal(self, size):
            return np.ones(size)

    straight_up = od.Measurements(
        ORBIT.time,
        STATIONS[0],
        azim=30 * u.deg,
        elev=89 * u.deg,
        sigma={"azim": 1e-9 * u.deg, "elev": 3 * u.deg},
    )
    noisy = _add_noise(straight_up, Up())
    assert u.isclose(noisy["elev"][0], 88 * u.deg)
    assert u.isclose(noisy["azim"][0], 210 * u.deg)


def test_forces_change_what_is_measured(exact):
    gravity = od.simulate(
        ORBIT, STATIONS, 12 * u.hour, sigma=TINY, forceenv=tell.setgravity(4, 4)
    )
    # The same states as tell.propagate gives with those forces
    states = _states(gravity.time[-1:], forceenv=tell.setgravity(4, 4))
    station = gravity.stations[gravity.station[-1]]
    seen = tell.state_to_observation(states, station).obs
    assert abs(gravity.obs["range"][-1] - seen["range"][0]) < 0.1 * u.km
    assert exact.time[-1] != gravity.time[-1] or (
        abs(gravity.obs["range"][-1] - exact.obs["range"][-1]) > 1 * u.km
    )


def test_a_state_and_an_sgp4_element_set_can_be_tracked():
    one, other = (
        od.simulate(orbit, STATIONS[0], 1 * u.hour, sigma=TINY)
        for orbit in (ORBIT, ORBIT.pvt())
    )
    assert len(one) == len(other) > 5
    assert np.all(np.abs(one.obs["range"] - other.obs["range"]) < 1 * u.cm)

    els = tell.MeanElementSetT(
        els={},
        time=tell.abstime("2024-11-01T12:00:00"),
        tle=(
            "1 41335U 16011A   24306.50000000  .00000072  00000-0  45678-4 0  9993",
            "2 41335  98.5693 312.3456 0001234  90.1234 270.0123 14.26734567456789",
        ),
        model="SGP4",
        scdata={},
    )
    assert len(od.simulate(els, STATIONS, 12 * u.hour, sigma=SIGMA)) > 20


def test_missing_measurements_are_skipped_in_the_conversion():
    from tellurion.ork import force
    from tellurion.ork.measurements import _to_orekit

    tracking = od.Measurements(
        ORBIT.time + [0, 1] * u.min,
        STATIONS[0],
        azim=[10, np.nan] * u.deg,
        elev=[20, np.nan] * u.deg,
        rangerate=[1, 2] * u.km / u.s,
        sigma={"angles": 1 * u.arcsec, "rangerate": 5 * u.cm / u.s},
    )
    converted = _to_orekit(tracking, force.deffe)
    assert [(row, kind[0]) for row, kind, _ in converted] == [
        (0, "azim"),
        (0, "rangerate"),
        (1, "rangerate"),
    ]
    angles, _, rate = (measurement for *_, measurement in converted)
    np.testing.assert_allclose(np.degrees(list(angles.getObservedValue())), [10, 20])
    np.testing.assert_allclose(
        list(angles.getTheoreticalStandardDeviation()),
        [tracking.sigma[name][0].to_value(u.rad) for name in ("azim", "elev")],
    )
    assert list(rate.getObservedValue()) == [2000.0]
    np.testing.assert_allclose(list(rate.getTheoreticalStandardDeviation()), [0.05])


ANGLES = {"angles": 20 * u.arcsec}


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"duration": 5 * u.min}, "never above a station's minimum elevation"),
        ({"duration": 5 * u.km}, "duration must be a length of time"),
        ({"duration": -5 * u.min}, "duration must be a single positive time"),
        ({"step": 0 * u.s}, "step must be a single positive time"),
        ({"step": 2 * u.day}, "step must not be longer than duration"),
        ({"stations": []}, "at least one station"),
        ({"stations": [STATIONS[0]] * 2}, "given twice"),
        ({"sigma": {}}, "what the stations measure"),
        ({"sigma": None}, "what the stations measure"),
        ({"sigma": {"range": [1, 2] * u.m}}, "a single value"),
        ({"sigma": {"range": 0 * u.m}}, "positive and finite"),
        ({"sigma": {"azim": 1 * u.arcsec}}, "given together"),
        ({"sigma": {"angle": 1 * u.arcsec}}, "no key 'angle'"),
        (
            {"forceenv": tell.ForceEnvironment(point_mass_bodies=("Earth", "Moon"))},
            "doesn't support point_mass_bodies",
        ),
    ],
)
def test_bad_arguments_say_what_to_fix(changes, message):
    kwargs = {
        "stations": STATIONS[0],
        "duration": 1 * u.hour,
        "sigma": ANGLES,
        **changes,
    }
    with pytest.raises(ValueError, match=message):
        od.simulate(ORBIT, **kwargs)


def test_importing_the_module_does_not_start_the_jvm(tmp_path):
    code = "import jpype\nfrom tellurion import od\nassert not jpype.isJVMStarted()\n"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=tmp_path)


@pytest.mark.parametrize("name", od.__all__)
def test_docstring_examples_run(name):
    test = doctest.DocTestParser().get_doctest(
        inspect.getdoc(getattr(od, name)), {}, name, None, None
    )
    assert test.examples
    failures = []
    doctest.DocTestRunner().run(test, out=failures.append)
    assert not failures, "".join(failures)
