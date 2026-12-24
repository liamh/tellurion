"""Time scales and precision across Astropy and Orekit (issue #55)."""

import datetime

import astropy.time
import astropy.units as u
import numpy as np
import pytest

import tellurion as tell
from tellurion.astro import time as atime
from tellurion.ork import convert

INSTANT = astropy.time.Time(60310.123456789, format="mjd", scale="utc")
SCALES = ["utc", "tt", "tdb", "tai", "tcg", "tcb", "ut1"]
STATE = [7000.0, 0.0, 0.0, 0.0, 7.5, 0.0]  # km, km/s
EME2000 = tell.FrameDescriptor("Earth", "EME2000")
ITRF = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)


@pytest.mark.parametrize("scale", SCALES)
def test_orekit_date_is_the_same_instant_in_every_scale(scale):
    """The same instant reached Orekit 69.184 s apart in UTC and TT."""
    reference = convert._abstime_to_okad(INSTANT)
    date = convert._abstime_to_okad(getattr(INSTANT, scale))
    assert abs(date.durationFrom(reference)) < 1e-9


@pytest.mark.parametrize("scale", SCALES)
def test_orekit_round_trip_is_exact(scale):
    time = getattr(INSTANT, scale)
    back = convert._abstime_from_okad(convert._abstime_to_okad(time))
    assert abs((back - time).to_value(u.ns)) <= 0.5


def test_orekit_round_trip_of_an_array():
    times = (INSTANT + np.arange(5) * 17.123456789 * u.s).tt
    back = convert._abstime_from_okad(convert._abstime_to_okad(times))
    assert back.shape == times.shape
    assert np.max(np.abs((back - times).to_value(u.ns))) <= 0.5


def test_times_from_orekit_equal_the_same_written_time():
    """Exact equality lets a TimeSeries be indexed by time (``ephem.loc[...]``)."""
    epoch = convert._abstime_to_okad(astropy.time.Time("2025-01-01T00:00:00"))
    for offset, text in [
        (2100.0, "2025-01-01T00:35:00"),
        (2100.123456789, "2025-01-01T00:35:00.123456789"),
    ]:
        back = convert._abstime_from_okad(epoch.shiftedBy(offset))
        written = astropy.time.Time(text, scale="utc")
        assert back.jd1 == written.jd1 and back.jd2 == written.jd2


def test_orekit_round_trip_inside_a_leap_second():
    time = astropy.time.Time("2016-12-31T23:59:60.25", scale="utc")
    date = convert._abstime_to_okad(time)
    assert date.toString().startswith("2016-12-31T23:59:60.25")
    back = convert._abstime_from_okad(date)
    assert abs((back - time).to_value(u.ns)) <= 0.5


def test_orekit_date_from_datetime_types():
    expected = convert._abstime_to_okad(astropy.time.Time("2025-01-01T17:00:00"))
    aware = datetime.datetime(
        2025, 1, 1, 12, tzinfo=datetime.timezone(datetime.timedelta(hours=-5))
    )
    for value in (
        aware,
        datetime.datetime(2025, 1, 1, 17),
        np.datetime64("2025-01-01T17:00:00"),
    ):
        assert convert._abstime_to_okad(value).durationFrom(expected) == 0.0
    with pytest.raises(TypeError):
        convert._abstime_to_okad("2025-01-01")


def test_earth_fixed_transform_ignores_the_scale_label():
    """A TDB-labelled copy of a GCRF state was transformed at the wrong instant."""
    gcrf = tell.FrameDescriptor("Earth", "GCRF")
    utc = tell.transform_state(tell.pvtcart(STATE, INSTANT, frame=gcrf), ITRF)
    tdb = tell.transform_state(tell.pvtcart(STATE, INSTANT.tdb, frame=gcrf), ITRF)
    np.testing.assert_allclose(
        tdb.position_vector.to_value(u.m), utc.position_vector.to_value(u.m), atol=1e-6
    )


def test_transform_state_keeps_the_input_time():
    state = tell.pvtcart(STATE, INSTANT.tt, frame=EME2000)
    result = tell.transform_state(state, ITRF)
    assert result.time.scale == "tt"
    assert result.time == state.time


@pytest.mark.parametrize("propagator", ["keplerian", "numerical"])
def test_propagation_from_a_tt_epoch(propagator):
    options = {"forceenv": tell.setgravity(4, 4)} if propagator == "numerical" else {}
    utc = tell.propagate(
        tell.pvtcart(STATE, INSTANT, frame=EME2000),
        10 * u.min,
        propagator=propagator,
        output="pvt",
        **options,
    )
    tt = tell.propagate(
        tell.pvtcart(STATE, INSTANT.tt, frame=EME2000),
        10 * u.min,
        propagator=propagator,
        output="pvt",
        **options,
    )
    assert abs((tt.final_state.time - utc.final_state.time).to_value(u.ns)) < 1
    np.testing.assert_allclose(
        tt.final_state.position_vector.to_value(u.m),
        utc.final_state.position_vector.to_value(u.m),
        atol=1e-6,
    )


class TestAbstime:
    def test_numpy_numbers_are_seconds(self):
        for value in (np.int64(5), np.float32(5.0), np.int32(5), 5, 5.0):
            assert (atime.abstime(value, INSTANT) - INSTANT).to_value(
                u.s
            ) == pytest.approx(5.0)

    def test_mixed_scales_keep_full_precision(self):
        times = atime.abstime([INSTANT, INSTANT.tt + 1 * u.s])
        assert times.scale == "utc"
        assert abs((times[0] - INSTANT).to_value(u.ns)) <= 0.5
        assert (times[1] - INSTANT).to_value(u.s) == pytest.approx(1.0, abs=1e-9)

    def test_time_concat_keeps_full_precision(self):
        result = atime.time_concat(INSTANT, INSTANT.tdb + [1, 2] * u.s)
        assert len(result) == 3 and result.scale == "utc"
        assert abs((result[0] - INSTANT).to_value(u.ns)) <= 0.5
        # The TDB times were relabelled UTC, 69.18 s off
        np.testing.assert_allclose(
            (result[1:] - INSTANT).to_value(u.s), [1, 2], atol=1e-9
        )

    def test_aware_datetime_is_converted_to_utc(self):
        aware = datetime.datetime(
            2025, 1, 1, 12, tzinfo=datetime.timezone(datetime.timedelta(hours=-5))
        )
        assert atime.abstime(aware).isot == "2025-01-01T17:00:00.000"

    def test_datetime_keeps_microseconds(self):
        value = datetime.datetime(2025, 4, 17, 22, 54, 8, 684006)
        result = atime.abstime(value)
        assert (result - astropy.time.Time("2025-04-17T22:54:08.684006")).to_value(
            u.us
        ) == pytest.approx(0, abs=1e-3)

    def test_none_is_no_time(self):
        assert atime.abstime(None) is None

    @pytest.mark.parametrize(
        "value, error",
        [
            (object(), TypeError),
            (True, TypeError),
            ([], ValueError),
            ("not a time", ValueError),
        ],
    )
    def test_unrecognised_input_raises(self, value, error):
        with pytest.raises(error):
            atime.abstime(value, INSTANT)
