"""`tell.MeanElementSetT` from a TLE (#295)."""

import subprocess
import sys
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.time import Time

import tellurion as tell

NAME = "SENTINEL 3A"
LINE1 = "1 41335U 16011A   26075.29441245  .00000119  00000-0  67121-4 0  9998"
LINE2 = "2 41335  98.6216 143.9843 0001241  96.1282 264.0040 14.26736471524815"
RECORDING = Path(__file__).parents[1] / "docs/source/tutorials/data/sentinel3a.h5"


def _sum(line):
    """A TLE line with its checksum, from its first 68 characters."""
    assert len(line) == 68
    return line + str(sum(int(c) if c.isdigit() else c == "-" for c in line) % 10)


def _tle(
    catid="41335",
    launch="16011A  ",
    epoch="26075.29441245",
    ndot=" .00000119",
    nddot=" 00000-0",
    bstar=" 67121-4",
    ecc="0001241",
    motion="14.26736471",
):
    return [
        _sum(f"1 {catid}U {launch} {epoch} {ndot} {nddot} {bstar} 0  999"),
        _sum(f"2 {catid}  98.6216 143.9843 {ecc}  96.1282 264.0040 {motion}52481"),
    ]


@pytest.mark.parametrize(
    "tle",
    [
        f"{LINE1}\n{LINE2}",
        f"\n    {LINE1}  \r\n\n    {LINE2}\n",
        [LINE1, LINE2],
        (LINE1, LINE2),
        [f"{LINE1}\n{LINE2}"],
    ],
)
def test_two_lines(tle):
    satellite = tell.MeanElementSetT(tle=tle)
    assert satellite.time.isscalar
    assert satellite.time.scale == "utc"
    assert satellite.time.isot == "2026-03-16T07:03:57.236"
    assert satellite.tle == [LINE1, LINE2]
    assert satellite.model == "SGP4"
    assert satellite.scdata == {"catid": 41335, "intldes": "2016-011A"}
    assert satellite.els["inc"] == 98.6216 * u.deg
    assert "MeanElementSetT(name=None" in repr(satellite)


@pytest.mark.parametrize("name", [NAME, f"0 {NAME}", f"  {NAME}   "])
def test_name_line(name):
    satellite = tell.MeanElementSetT(tle=f"{name}\n{LINE1}\n{LINE2}")
    assert satellite.scdata["name"] == NAME
    assert tell.MeanElementSetT(tle=[name, LINE1, LINE2]) == satellite


def test_same_as_space_track():
    """The TLE of a recorded element set gives that set."""
    pytest.importorskip("astropy_hdf5io")
    load = pytest.importorskip("fsc.hdf5_io").load
    recorded = load(RECORDING)
    satellite = tell.MeanElementSetT(tle=recorded.tle)
    assert abs(satellite.time - recorded.time) < 1 * u.us
    assert set(satellite.els) == set(recorded.els)
    # Space-Track rounds these, gives one more digit of the eccentricity than a
    # TLE has, and seems to use a mu other than SGP4's, which moves the
    # semimajor axis by 2 m
    tolerance = {
        "sma": 0.003 * u.km,
        "peralt": 0.003 * u.km,
        "apoalt": 0.003 * u.km,
        "period": 0.0005 * u.min,
        "ecc": 0.5e-7,
        "B": 1e-8 * u.m**2 / u.kg,
    }
    for name, value in recorded.els.items():
        assert satellite.els[name].unit == value.unit
        assert abs(satellite.els[name] - value) <= tolerance.get(name, 0 * value.unit)
    for name in ("catid", "intldes"):
        assert satellite.scdata[name] == recorded.scdata[name]


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"ndot": "-.00012345", "nddot": " 12345-5", "bstar": "-11606-4"},
        {"ndot": "+.00012345", "nddot": "-12345-5", "bstar": "+11606-2"},
        {"bstar": " 12345+0"},
        {"epoch": "99364.99999999", "launch": "98067A  "},
        {"epoch": "24366.50000000"},
        {"epoch": "15200.12345678"},  # after that year's leap second
        {"epoch": "57001.00000000"},
        {"catid": "A0001", "launch": "23001ABC"},
        {"catid": "Z9999"},
        {"catid": "    5", "ecc": "1845686", "motion": "10.82419157"},
        {"ecc": "7306001", "motion": " 2.00567890"},
        {"motion": " 1.00271798"},
    ],
)
def test_agrees_with_orekit(fields):
    lines = _tle(**fields)
    satellite = tell.MeanElementSetT(tle=lines)
    tell.init_orekit()
    from org.orekit.propagation.analytical.tle import TLE

    from tellurion.ork.convert import _abstime_from_okad

    orekit = TLE(*lines)
    assert abs(satellite.time - _abstime_from_okad(orekit.getDate())) < 1 * u.us
    assert satellite.scdata["catid"] == orekit.getSatelliteNumber()
    launch = f"{orekit.getLaunchYear()}-{orekit.getLaunchNumber():03d}"
    assert satellite.scdata["intldes"] == launch + str(orekit.getLaunchPiece())
    # Orekit gives n and its derivatives, a TLE n, n'/2 and n''/6
    expected = {
        "ecc": orekit.getE() * u.one,
        "inc": orekit.getI() * u.rad,
        "raan": orekit.getRaan() * u.rad,
        "argper": orekit.getPerigeeArgument() * u.rad,
        "ma": orekit.getMeanAnomaly() * u.rad,
        "memo": orekit.getMeanMotion() * u.rad / u.s,
        "memod": orekit.getMeanMotionFirstDerivative() / 2 * u.rad / u.s**2,
        "memodd": orekit.getMeanMotionSecondDerivative() / 6 * u.rad / u.s**3,
        "B": 12.7416 * orekit.getBStar() * u.m**2 / u.kg,
    }
    for name, value in expected.items():
        unit = satellite.els[name].unit
        np.testing.assert_allclose(
            satellite.els[name].value, value.to_value(unit), rtol=1e-9, err_msg=name
        )


def test_computed_elements_use_the_constants_of_sgp4():
    els = tell.MeanElementSetT(tle=[LINE1, LINE2]).els
    tell.init_orekit()
    from org.orekit.propagation.analytical.tle import TLEConstants

    radius = TLEConstants.EARTH_RADIUS * u.km
    motion = els["memo"].to_value(u.rad / u.s, u.dimensionless_angles())
    sma = np.cbrt(TLEConstants.MU / motion**2) * u.m
    assert abs(els["sma"] - sma) < 1 * u.mm
    assert abs(els["peralt"] - (sma * (1 - els["ecc"]) - radius)) < 1 * u.mm
    assert abs(els["apoalt"] - (sma * (1 + els["ecc"]) - radius)) < 1 * u.mm
    assert abs(els["period"] * els["memo"] - 1 * u.cycle) < 1e-12 * u.cycle


def test_propagates_like_the_full_form():
    satellite = tell.MeanElementSetT(tle=[LINE1, LINE2])
    full = tell.MeanElementSetT(
        els={}, time=satellite.time, tle=[LINE1, LINE2], model="SGP4", scdata={}
    )
    times = [0, 45, 90] * u.min
    results = [tell.propagate(s, times, output="pvt") for s in (satellite, full)]
    assert results[0].propagator == "sgp4"
    np.testing.assert_array_equal(
        results[0].pvt().position_vector, results[1].pvt().position_vector
    )


def test_several_tles_give_a_series_in_order():
    first, second = _tle(epoch="26074.50000000"), [LINE1, LINE2]
    series = tell.MeanElementSetT(tle="\n".join([NAME, *second, NAME, *first]))
    assert len(series) == 2
    assert series.tle == [[first[0], second[0]], [first[1], second[1]]]
    assert series.time[0].iso == "2026-03-15 12:00:00.000"
    assert series.scdata["name"] == NAME
    assert series[1] == tell.MeanElementSetT(tle=[NAME, *second])
    # The form that a series holds its lines in
    assert tell.MeanElementSetT(tle=series.tle).tle == series.tle


def test_model_and_scdata_can_be_given():
    satellite = tell.MeanElementSetT(
        tle=[NAME, LINE1, LINE2],
        model="SGP4-XP",
        scdata={"name": "mine", "type": "PAYLOAD"},
    )
    assert satellite.model == "SGP4-XP"
    # Added to what the TLE gives, and used instead of its name
    assert satellite.scdata == {
        "catid": 41335,
        "intldes": "2016-011A",
        "name": "mine",
        "type": "PAYLOAD",
    }


def test_full_form_is_kept_as_given():
    epoch = Time("2026-01-01")
    satellite = tell.MeanElementSetT({}, epoch, ["1", "2"], "SGP4", {})
    assert satellite.els == {}
    assert satellite.time is epoch
    assert satellite.tle == ["1", "2"]


@pytest.mark.parametrize(
    ("tle", "message"),
    [
        ("", "no TLE lines found"),
        ("satellite.tle", "no TLE lines found in 'satellite.tle'"),
        (LINE1, "line 2 of a TLE is missing"),
        (LINE2, "line 1 of a TLE is missing"),
        ([LINE2, LINE1], "line 1 of a TLE is missing"),
        ([LINE1, LINE1], "line 2 of a TLE must follow"),
        ([NAME, "another name", LINE1, LINE2], "must follow its name"),
        ([LINE1, LINE2, NAME], "no TLE lines found in 'SENTINEL 3A'"),
        ([LINE1[:-1], LINE2], "has 69 characters, but this has 68"),
        ([LINE1.replace("67121", "67122"), LINE2], "wrong checksum"),
        ([LINE1, LINE2[:-1] + "x"], "wrong checksum"),
        ([LINE1, _tle(catid="25544")[1]], "different objects"),
        ([LINE1, LINE2, *_tle(catid="25544")], "Make a MeanElementSetT for each"),
        (_tle(motion="14.2673x471"), "isn't a valid number"),
        (_tle(motion=" 0.00000000"), "isn't a valid number"),
    ],
)
def test_unreadable_tle_says_what_is_wrong(tle, message):
    with pytest.raises(ValueError, match=message):
        tell.MeanElementSetT(tle=tle)


@pytest.mark.parametrize("tle", [None, 41335, [41335], b"1", {}])
def test_not_text(tle):
    with pytest.raises(TypeError, match="Give the two lines of the TLE"):
        tell.MeanElementSetT(tle=tle)


def test_time_without_elements():
    with pytest.raises(TypeError, match="the epoch comes from the TLE"):
        tell.MeanElementSetT(time=Time("2026-01-01"), tle=[LINE1, LINE2])


def test_reading_does_not_start_the_jvm():
    code = (
        "import jpype, tellurion as tell\n"
        f"tell.MeanElementSetT(tle=[{LINE1!r}, {LINE2!r}])\n"
        "assert not jpype.isJVMStarted()\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_hdf5_round_trip(tmp_path):
    pytest.importorskip("astropy_hdf5io")
    hdf5_io = pytest.importorskip("fsc.hdf5_io")
    satellite = tell.MeanElementSetT(tle=[LINE1, LINE2])
    hdf5_io.save(satellite, str(tmp_path / "tle.h5"))
    assert hdf5_io.load(str(tmp_path / "tle.h5")) == satellite
