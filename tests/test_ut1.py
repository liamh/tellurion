"""UT1 from the Earth orientation data Tellurion uses (#99)."""

import warnings

import astropy.units as u
import erfa
import numpy as np
import pytest
from astropy.time import Time
from astropy.utils import iers

import tellurion as tell

pytestmark = pytest.mark.requires_orekit_data

INSIDE = tell.abstime("2026-12-23T00:00:00") + np.array([0, 30, 200]) * u.day
with warnings.catch_warnings():
    # ERFA calls UTC years past its leap-second table "dubious"
    warnings.simplefilter("ignore", erfa.ErfaWarning)
    OUTSIDE = tell.abstime("2040-01-01T00:00:00")


@pytest.fixture(autouse=True)
def no_iers_download(monkeypatch):
    """Astropy mustn't need its downloaded tables once with_ut1 is used."""
    monkeypatch.setattr(iers.conf, "auto_download", False)


def _orekit_ut1_utc(time):
    from org.orekit.time import TimeScalesFactory  # starts the JVM
    from org.orekit.utils import IERSConventions

    from tellurion.ork import convert

    history = TimeScalesFactory.getUT1(IERSConventions.IERS_2010, True).getEOPHistory()
    return history.getUT1MinusUTC(convert._abstime_to_okad(time))


def test_ut1_utc_is_orekits():
    values = tell.ut1_utc(INSIDE)
    assert values.unit == u.s
    assert values.shape == (3,)
    expected = [_orekit_ut1_utc(time) for time in INSIDE]
    np.testing.assert_array_equal(values.to_value(u.s), expected)
    assert np.all(np.abs(values) < 0.9 * u.s)
    scalar = tell.ut1_utc(INSIDE[0])
    assert scalar.isscalar
    assert scalar == values[0]


def test_ut1_utc_takes_any_scale():
    np.testing.assert_array_equal(tell.ut1_utc(INSIDE.tt), tell.ut1_utc(INSIDE))


@pytest.mark.parametrize("scale", ["utc", "tt"])
def test_with_ut1_makes_astropy_agree(scale):
    """Astropy's sidereal time, given Orekit's UT1, agrees with
    tell.siderealtime; measured within 1e-8 arcsec."""
    times = getattr(INSIDE, scale)
    bridged = tell.with_ut1(times)
    assert bridged.scale == scale
    astropy = bridged.sidereal_time("mean", "greenwich")
    difference = (astropy - tell.siderealtime(INSIDE)).wrap_at(180 * u.deg)
    assert np.all(np.abs(difference) < 1e-6 * u.arcsec)
    # The difference between the two clock readings, not the interval
    ut1, utc = bridged.ut1, bridged.utc
    readings = ((ut1.jd1 - utc.jd1) + (ut1.jd2 - utc.jd2)) * 86400
    np.testing.assert_allclose(readings, tell.ut1_utc(INSIDE).to_value(u.s), atol=1e-9)


def test_with_ut1_leaves_the_time_alone():
    time = Time("2026-12-23T00:00:00", scale="utc")
    bridged = tell.with_ut1(time)
    assert bridged is not time
    assert getattr(time, "_delta_ut1_utc", None) is None


def _ours(caught):
    """Tellurion's warning, among others such as ERFA's "dubious year" for
    future UTC dates."""
    (warning,) = [w for w in caught if "Earth orientation data" in str(w.message)]
    return warning


@pytest.mark.filterwarnings("ignore:.*dubious year:erfa.ErfaWarning")
def test_outside_the_tables_warns_where_called():
    with pytest.warns(
        UserWarning, match=r"outside Orekit's Earth orientation data"
    ) as caught:
        value = tell.ut1_utc(OUTSIDE)
    assert value == 0 * u.s
    assert _ours(caught).filename == __file__
    times = tell.abstime([INSIDE[0], OUTSIDE])
    with pytest.warns(UserWarning, match="1 of the times") as caught:
        tell.with_ut1(times)
    assert _ours(caught).filename == __file__


def test_inside_the_tables_doesnt_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tell.ut1_utc(INSIDE)
        tell.with_ut1(INSIDE)
