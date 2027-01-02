"""Reading tracking files into od.Measurements (#371).

The files here are made up. Real ones may not be distributed.
"""

import io

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import EarthLocation

import tellurion as tell
from tellurion import od

SITE = (20.7, -156.3, 3050.0)
START = tell.abstime("2026-01-01T09:38:30")


def eod_line(
    date="2461041.9017361111",
    *,
    sensor=101,
    target=99999,
    site=SITE,
    rtasc=52.3,
    decl=-8.2,
    uncertainty=5.0,
):
    """One line of a file, with zeros where an EOD file has them."""
    columns = [sensor, target, date, *site, 0, 0, rtasc, decl, *[0] * 6, uncertainty]
    return "  ".join(map(str, [*columns, 12.5, 0.2]))


def read(*lines, **options):
    return od.Measurements.read(
        io.StringIO("\n".join(lines)), **{"format": "eodc", **options}
    )


def test_values():
    tracking = read(
        eod_line(),
        "",
        eod_line("2461041.9020833333", rtasc=54.8, decl=60, uncertainty=10),
    )
    assert tracking.obs.dtype.names == ("rtasc", "decl")
    np.testing.assert_allclose(tracking.obs["rtasc"].to_value(u.deg), [52.3, 54.8])
    np.testing.assert_allclose(tracking.obs["decl"].to_value(u.deg), [-8.2, 60])
    assert tracking.frame == tell.FrameDescriptor("Earth", "GCRF")
    # The file's uncertainty is on the sky, so right ascension has 1/cos(decl) more
    np.testing.assert_allclose(tracking.sigma["decl"].to_value(u.urad), [5, 10])
    np.testing.assert_allclose(
        tracking.sigma["rtasc"].to_value(u.urad), [5 / np.cos(np.radians(8.2)), 20]
    )


def test_station_is_on_wgs84():
    (station,) = read(eod_line()).stations.values()
    assert station.name == "101"
    expected = EarthLocation.from_geodetic(-156.3, 20.7, 3050 * u.m, ellipsoid="WGS84")
    for ours, theirs in zip(
        station.location.to_geocentric(), expected.to_geocentric(), strict=True
    ):
        assert abs(ours - theirs) < 1 * u.um


def test_several_sensors():
    tracking = read(eod_line(), eod_line(sensor=202, site=(-30.1, -70.7, 1500.0)))
    assert list(tracking.station) == ["101", "202"]
    assert set(tracking.stations) == {"101", "202"}


def test_time_keeps_every_digit():
    """A Julian date in one double would be rounded to 40 microseconds."""
    first, second = read(
        eod_line("2461041.9017361111"), eod_line("2461041.9017361112")
    ).time
    assert first.scale == "utc"
    # The digits are 8.64 microseconds apart
    assert abs((second - first).to(u.us) - 8.64 * u.us) < 0.01 * u.us
    assert abs(first - START) < 10 * u.us


def test_choosing_a_target():
    lines = [eod_line(), eod_line(target=1000001, decl=5), eod_line(decl=7)]
    with pytest.raises(ValueError, match=r"2 targets.*has 99999, 1000001"):
        read(*lines)
    with pytest.raises(ValueError, match="no target 5"):
        read(*lines, target=5)
    assert len(read(*lines, target=99999)) == 2
    assert read(*lines, target="1000001").obs["decl"] == 5 * u.deg


@pytest.mark.parametrize("extension", ["eod", "eodc", "EODC"])
def test_format_from_the_extension(tmp_path, extension):
    path = tmp_path / f"night.{extension}"
    path.write_text(eod_line())
    expected = read(eod_line())
    assert od.Measurements.read(path) == expected
    assert od.Measurements.read(str(path)) == expected
    with path.open("rb") as file:
        assert od.Measurements.read(file) == expected


def test_unknown_format(tmp_path):
    with pytest.raises(
        ValueError, match=r"'night.txt'.*give format.*'eod', 'eodc', 'tdm' or 'crd'"
    ):
        od.Measurements.read("night.txt")
    with pytest.raises(ValueError, match="give format"):
        od.Measurements.read(io.StringIO(eod_line()))
    with pytest.raises(ValueError, match="format must be 'eod', .*, not 'csv'"):
        read(eod_line(), format="csv")


@pytest.mark.parametrize(
    ("lines", "message"),
    [
        ([""], "no observations"),
        ([eod_line(), "101 99999 2461041.9"], "line 2 has 3 columns"),
        ([eod_line(), "", eod_line(decl="x")], "line 3 has a value"),
        ([eod_line("yesterday")], "line 1 has a value"),
        ([eod_line(uncertainty=0)], "must be positive"),
    ],
)
def test_bad_files(lines, message):
    with pytest.raises(ValueError, match=message):
        read(*lines)


@pytest.mark.requires_orekit_data
@pytest.mark.parametrize("format", ["eod", "eodc"])
def test_fit_from_a_file(format):
    """An EOD file needs the correction for aberration, and an EODC file doesn't."""
    orbit = tell.sample_orbit("geo1").pvt()
    corrections = "aberration" if format == "eod" else None
    site = EarthLocation.from_geodetic(
        SITE[1], SITE[0], SITE[2] * u.m, ellipsoid="WGS84"
    )
    made = od.simulate(
        orbit,
        tell.Station(site, "101", minimum_elevation=-90 * u.deg),
        6 * u.hour,
        step=10 * u.min,
        sigma={"radec": 1 * u.arcsec},
        corrections=corrections,
        seed=1,
    )
    lines = [
        eod_line(
            # Ten digits after the point, as real files have
            f"{int(time.jd1 + np.floor(time.jd2))}"
            + f"{time.jd2 - np.floor(time.jd2):.10f}"[1:],
            rtasc=rtasc,
            decl=decl,
            uncertainty=(1 * u.arcsec).to_value(u.urad),
        )
        for time, rtasc, decl in zip(
            made.time.utc,
            made.obs["rtasc"].to_value(u.deg),
            made.obs["decl"].to_value(u.deg),
            strict=True,
        )
    ]
    tracking = read(*lines, format=format)
    right = od.fit(tracking, orbit, corrections=corrections)
    wrong = od.fit(tracking, orbit, corrections=None if corrections else "aberration")
    assert 0.7 < right.rms < 1.3

    def error(fit):
        return np.linalg.norm(fit.state.position_vector - orbit.position_vector)

    # The wrong choice moves the orbit by km, though from one station the residuals
    # hardly show it
    assert error(right) < 1 * u.km
    assert error(wrong) > 2 * u.km
