"""The measurement table for orbit determination (#264)."""

import pickle
import subprocess
import sys

import astropy.units as u
import numpy as np
import pytest
from astropy.time import Time
from astropy.timeseries import TimeSeries
from astropy.utils.masked import Masked

import tellurion as tell
from tellurion import od

MAUI = tell.Station(tell.lla(20.7 * u.deg, -156.3 * u.deg, 3 * u.km), "Maui")
DIEGO = tell.Station(tell.lla(-7.3 * u.deg, 72.4 * u.deg, 0 * u.km), "Diego Garcia")
EPOCH = Time("2026-01-01T09:30:00", scale="utc")


def _times(*minutes):
    return EPOCH + np.array(minutes, dtype=float) * u.min


@pytest.fixture
def radar():
    return od.Measurements(
        _times(0, 1, 2),
        MAUI,
        azim=[10, 20, 30] * u.deg,
        elev=[15, 60, 40] * u.deg,
        range=[1500, 700, 900] * u.km,
        sigma={"angles": 20 * u.arcsec, "range": 10 * u.m},
    )


@pytest.fixture
def doppler():
    return od.Measurements(
        _times(0.5, 50),
        DIEGO,
        rangerate=[-5, 3] * u.km / u.s,
        sigma={"rangerate": 5 * u.cm / u.s},
    )


def test_import_does_not_start_the_jvm(tmp_path):
    code = (
        "import sys, jpype\n"
        "import tellurion\n"
        "assert 'tellurion.od' not in sys.modules\n"
        "import pickle, astropy.units as u, tellurion as tell\n"
        "from tellurion import od\n"
        "s = tell.Station(tell.lla(0*u.deg, 0*u.deg, 0*u.m), 'S')\n"
        "obs = od.Measurements(tell.abstime('2026-01-01'), s, range=1000*u.km)\n"
        "assert pickle.loads(pickle.dumps(obs + obs)) == obs + obs\n"
        "assert not jpype.isJVMStarted()\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=tmp_path)


def test_the_values_are_a_structured_quantity(radar):
    assert isinstance(radar.obs, u.Quantity)
    assert radar.obs.dtype.names == ("azim", "elev", "range")
    assert radar.obs.unit == u.StructuredUnit("deg, deg, km")
    assert radar.obs[1]["range"] == 700 * u.km
    assert radar.sigma.dtype.names == ("azim", "elev", "range")
    assert radar.sigma.unit == u.StructuredUnit("arcsec, arcsec, m")
    assert len(radar) == len(radar.obs) == len(radar.sigma) == 3
    assert list(radar.station) == ["Maui"] * 3
    assert radar.stations == {"Maui": MAUI}
    assert np.all(radar.time == _times(0, 1, 2))
    assert od.Measurements(EPOCH, MAUI, range=1 * u.km).sigma is None


def test_the_values_match_an_earth_observation():
    state = tell.sample_orbit("leo2").pvt()
    seen = tell.state_to_observation(state, MAUI)
    values = {name: seen.obs[name] for name in seen.obs.dtype.names}
    obs = od.Measurements(seen.time, MAUI, **values).obs
    assert obs.dtype.names == seen.obs.dtype.names
    for name in obs.dtype.names:
        assert u.isclose(obs[name][0], seen.obs[name])


def test_structured_quantity_functions_work_with_gaps(radar, doppler):
    both = radar + doppler
    si = tell.change_units(both.obs, tell.siunits)
    assert si["range"][0] == 1.5e6 * u.m
    np.testing.assert_array_equal(si["range"].mask, both.obs["range"].mask)


def test_the_values_are_copies(radar):
    radar.obs["range"][0] = 1 * u.km
    radar.sigma["range"][0] = 1 * u.km
    radar.station[0] = "Elsewhere"
    radar.stations.clear()
    assert radar.obs["range"][0] == 1500 * u.km
    assert radar.sigma["range"][0] == 10 * u.m
    assert radar.station[0] == "Maui"
    assert radar.stations


def test_ephemeris(radar, doppler):
    ts = radar.ephemeris()
    assert isinstance(ts, TimeSeries)
    assert ts.colnames == [
        "time",
        "from epoch",
        "elapsed",
        "station",
        "azim",
        "azim_sigma",
        "elev",
        "elev_sigma",
        "range",
        "range_sigma",
    ]
    assert ts.meta["stations"] == {"Maui": MAUI}
    assert np.all(ts.time == radar.time)
    np.testing.assert_array_equal(ts["range"], radar.obs["range"])
    # The time columns are those of a state's ephemeris
    states = tell.propagate(
        tell.sample_orbit("leo2"), radar.time, include_init=False, output="pvt"
    ).pvt()
    expected = states.ephemeris()
    for name in ("from epoch", "elapsed"):
        assert list(ts[name]) == list(expected[name])
    plain = radar.ephemeris(elapsed=False, reftime=None)
    assert plain.colnames == [*ts.colnames[:1], *ts.colnames[3:]]
    joined = (radar + doppler).ephemeris()
    np.testing.assert_array_equal(joined["range"].mask, [0, 1, 0, 0, 1])


def test_ephemeris_of_one_sighting_and_of_none(radar):
    assert list(radar[0].ephemeris()["elapsed"]) == [""]
    assert len(radar[:0].ephemeris()) == 0


def test_pointing_error_widens_azimuth_toward_the_zenith(radar):
    # cos(60 deg) = 1/2, so 20 arcsec on the sky is 40 arcsec of azimuth
    assert u.isclose(radar.sigma["azim"][1], 40 * u.arcsec)
    np.testing.assert_allclose(radar.sigma["elev"].to_value(u.arcsec), 20)


def test_separate_angle_sigmas_are_kept_as_given():
    obs = od.Measurements(
        EPOCH,
        MAUI,
        azim=10 * u.deg,
        elev=60 * u.deg,
        sigma={"azim": 1 * u.arcmin, "elev": 2 * u.arcmin},
    )
    assert obs.sigma["azim"][0] == 1 * u.arcmin
    assert obs.sigma["elev"][0] == 2 * u.arcmin


def test_numbers_are_in_preferred_units_and_azimuth_wraps():
    obs = od.Measurements(EPOCH, MAUI, azim=-10, elev=20, range=1500, rangerate=-5)
    assert u.isclose(obs.obs["azim"][0], 350 * u.deg)
    assert obs.obs["elev"][0] == 20 * u.deg
    assert obs.obs["range"][0] == 1500 * u.km
    assert obs.obs["rangerate"][0] == -5 * u.km / u.s


@pytest.mark.parametrize(
    "gap",
    [
        [1500, np.nan] * u.km,
        Masked([1500, 0] * u.km, mask=[False, True]),
        np.ma.MaskedArray([1500, 0], mask=[False, True]),
    ],
    ids=["nan", "masked", "numpy masked"],
)
def test_a_gap_is_masked_with_its_sigma(gap):
    obs = od.Measurements(
        _times(0, 1),
        MAUI,
        range=gap,
        rangerate=[1, 2] * u.km / u.s,
        sigma={"range": 10 * u.m},
    )
    for column in (obs.obs["range"], obs.sigma["range"]):
        np.testing.assert_array_equal(column.mask, [False, True])
    np.testing.assert_array_equal(obs.obs["rangerate"].mask, [False, False])
    # With only the complete sighting, there is no gap left to mask
    assert not isinstance(obs[0].obs, Masked)
    # With only the other, range was never measured
    assert obs[1].obs.dtype.names == ("rangerate",)
    assert obs[1].sigma is None


def test_rows_are_put_in_time_order():
    obs = od.Measurements(
        _times(2, 0, 1), [MAUI, DIEGO, MAUI], range=[2, 0.5, 1] * u.km
    )
    assert np.all(np.diff(obs.time.mjd) > 0)
    np.testing.assert_array_equal(obs.obs["range"].to_value(u.km), [0.5, 1, 2])
    assert list(obs.station) == ["Diego Garcia", "Maui", "Maui"]


def test_selection(radar):
    for item, expected in [
        (0, [1500]),
        (-1, [900]),
        (slice(1, None), [700, 900]),
        ([0, 2], [1500, 900]),
    ]:
        chosen = radar[item]
        assert isinstance(chosen, od.Measurements)
        np.testing.assert_array_equal(chosen.obs["range"].to_value(u.km), expected)
    assert len(radar[radar.obs["elev"] > 30 * u.deg]) == 2
    assert [len(each) for each in radar] == [1, 1, 1]


def test_selection_leaves_out_stations_and_unanswered_comparisons(radar, doppler):
    both = radar + doppler
    assert set(both[both.station == "Maui"].stations) == {"Maui"}
    assert len(both[both.obs["elev"] > 0 * u.deg]) == 3


def test_an_empty_selection(radar):
    for none in (radar[radar.obs["elev"] > 80 * u.deg], radar[[]], radar[:0]):
        assert len(none) == 0
        assert none.stations == {}
        assert none.passes() == []
        assert none + radar == radar


@pytest.mark.parametrize("item", [3, -4, [True, False]])
def test_selection_out_of_range(radar, item):
    with pytest.raises(IndexError):
        radar[item]


@pytest.mark.parametrize("item", [1.0, [[0, 1]], None, [0.5], "elev"])
def test_selection_of_the_wrong_kind(radar, item):
    with pytest.raises(TypeError, match="select sightings with"):
        radar[item]


def test_addition_joins_in_time_order_and_masks(radar, doppler):
    both = radar + doppler
    assert both == doppler + radar
    assert list(both.station) == [
        "Maui",
        "Diego Garcia",
        "Maui",
        "Maui",
        "Diego Garcia",
    ]
    np.testing.assert_array_equal(both.obs["range"].mask, [0, 1, 0, 0, 1])
    np.testing.assert_array_equal(both.obs["rangerate"].mask, [1, 0, 1, 1, 0])
    assert both[both.station == "Maui"] == radar
    assert both[both.station == "Diego Garcia"] == doppler


def test_addition_converts_time_scale_and_sigma_units(radar):
    later = od.Measurements(
        _times(3).tai, MAUI, range=800 * u.km, sigma={"range": 0.02 * u.km}
    )
    both = radar + later
    assert both.time.scale == "utc"
    assert abs(both.time[-1] - _times(3)[0]) < 1 * u.ns
    assert u.isclose(both.sigma["range"][-1], 20 * u.m)
    with pytest.raises(TypeError):
        radar + 1


def test_equality(radar, doppler):
    assert radar == radar[:]
    assert radar != doppler
    assert radar != radar[:2]
    assert radar != "radar"
    moved = tell.Station(tell.lla(21 * u.deg, -156.3 * u.deg, 3 * u.km), "Maui")
    one, other = (
        od.Measurements(EPOCH, station, range=1 * u.km) for station in (MAUI, moved)
    )
    assert one != other


def test_passes(radar, doppler):
    obs = radar + doppler
    passes = obs.passes()
    assert [(len(p), *p.stations) for p in passes] == [
        (3, "Maui"),
        (1, "Diego Garcia"),
        (1, "Diego Garcia"),
    ]
    assert passes[0] == radar
    assert [len(p) for p in obs.passes(gap=1 * u.hour)] == [3, 2]
    for gap in (0 * u.s, [1, 2] * u.min):
        with pytest.raises(ValueError, match="gap"):
            obs.passes(gap=gap)


def test_passes_of_a_low_orbit_match_the_visibility_events():
    station = tell.Station(MAUI.location, "Maui")
    result = tell.propagate(
        tell.sample_orbit("leo2"),
        np.arange(0, 12 * 60, 0.5) * u.min,
        events={"visibility": [station]},
        output="pvt",
    )
    states = result.pvt()
    seen = tell.state_to_observation(states, station).obs
    obs = od.Measurements(states.time, station, azim=seen["azim"], elev=seen["elev"])
    passes = obs[obs.obs["elev"] >= station.minimum_elevation].passes()
    transitions = result.events["visibility"]["Maui"].time
    assert len(passes) > 3
    assert len(transitions) == 2 * len(passes)
    for one, rise, fall in zip(
        passes, transitions[::2], transitions[1::2], strict=True
    ):
        assert 0 * u.s <= one.time[0] - rise <= 30 * u.s
        assert 0 * u.s <= fall - one.time[-1] <= 30 * u.s


def test_pickle(radar, doppler):
    obs = radar + doppler
    copy = pickle.loads(pickle.dumps(obs))
    assert copy == obs
    assert copy.passes() == obs.passes()


def test_display(radar):
    assert repr(radar).startswith("Measurements: 3 sightings from 1 station\n")
    assert "azim_sigma" in repr(radar)
    # 20 arcsec / cos(15 deg) = 20.7055..., shown to four digits
    assert "20.71 " in repr(radar)
    assert "1 sighting " in radar[0]._repr_html_()


ANGLES = {"azim": 1 * u.deg, "elev": 1 * u.deg}


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({}, "at least one measurement"),
        ({"azim": 1 * u.deg}, "given together"),
        ({**ANGLES, "elev": [1, np.nan] * u.deg}, "given together"),
        ({"azim": 1 * u.deg, "elev": 91 * u.deg}, "between -90 and 90"),
        ({"range": 0 * u.km}, "range must be positive"),
        ({"range": np.inf * u.km}, "range must be finite"),
        ({"range": 5 * u.s}, "range must be in units of length"),
        ({"range": [1, 2, 3] * u.km}, "one for each time"),
        ({"range": [1, np.nan] * u.km}, "sighting 1 has no measurement"),
        ({"range": 1 * u.km, "sigma": {"range": 0 * u.m}}, "positive and finite"),
        ({"range": 1 * u.km, "sigma": {"range": 1 * u.s}}, "sigma for range must"),
        ({"range": 1 * u.km, "sigma": {"angles": 1}}, "which was not measured"),
        ({"range": 1 * u.km, "sigma": {"rnge": 1}}, "no key 'rnge'"),
        ({**ANGLES, "sigma": {"angles": 1, "elev": 1}}, "'angles', or for"),
    ],
)
def test_bad_values_say_what_to_fix(kwargs, message):
    with pytest.raises(ValueError, match=message):
        od.Measurements(_times(0, 1), MAUI, **kwargs)


def test_bad_types_say_what_to_fix():
    with pytest.raises(TypeError, match="Astropy Time"):
        od.Measurements("2026-01-01", MAUI, range=1 * u.km)
    with pytest.raises(TypeError, match="sigma must be a dictionary"):
        od.Measurements(EPOCH, MAUI, range=1 * u.km, sigma=1 * u.m)
    with pytest.raises((TypeError, ValueError), match="Station"):
        od.Measurements(EPOCH, "Maui", range=1 * u.km)


def test_stations_are_one_for_all_or_one_each_with_unique_names():
    with pytest.raises(ValueError, match="one for each time"):
        od.Measurements(_times(0, 1, 2), [MAUI, DIEGO], range=1 * u.km)
    twin = tell.Station(DIEGO.location, "Maui")
    with pytest.raises(ValueError, match="two different stations are named 'Maui'"):
        od.Measurements(_times(0, 1), [MAUI, twin], range=1 * u.km)
    one, other = (
        od.Measurements(EPOCH, station, range=1 * u.km) for station in (MAUI, twin)
    )
    with pytest.raises(ValueError, match="two different stations"):
        one + other
