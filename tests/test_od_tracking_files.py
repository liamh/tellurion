"""Tracking Data Messages and laser ranging files (#47).

The files here are made up, and the values in them are from the definitions in the
formats, not from Tellurion's own writer, except where the two are compared.
"""

import io
import warnings

import astropy.units as u
import numpy as np
import pytest
from astropy import constants

import tellurion as tell
from tellurion import od

pytestmark = pytest.mark.requires_orekit_data

MAUI = tell.Station(tell.lla(20.7 * u.deg, -156.3 * u.deg, 3 * u.km), "Maui")
DIEGO = tell.Station(tell.lla(-7.3 * u.deg, 72.4 * u.deg, 0 * u.km), "Diego Garcia")
START = tell.abstime("2026-01-01T09:38:30")
TIMES = START + [0, 30] * u.s


def tdm(data, *metadata, path="PATH = 1,2,1", others=()):
    """A file with one segment: Maui is 1, the satellite 2, and Diego Garcia 3."""
    return "\n".join(
        [
            "CCSDS_TDM_VERS = 2.0",
            "CREATION_DATE = 2026-01-02T00:00:00",
            "ORIGINATOR = TEST",
            "META_START",
            "TIME_SYSTEM = UTC",
            "PARTICIPANT_1 = Maui",
            "PARTICIPANT_2 = SAT",
            *others,
            f"MODE = {'SINGLE_DIFF' if 'PATH_1' in path else 'SEQUENTIAL'}",
            *path.split(";"),
            *metadata,
            "META_STOP",
            "DATA_START",
            *(f"{key} = 2026-01-01T{time} {value}" for key, time, value in data),
            "DATA_STOP",
            "",
        ]
    )


THIRD = ("PARTICIPANT_3 = Diego Garcia",)


def read(text, format="tdm", **options):
    options = {"stations": [MAUI, DIEGO]} | options
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return od.Measurements.read(io.StringIO(text), format, **options)


def test_two_way_values_are_for_the_whole_path():
    text = tdm(
        [
            ("RANGE", "09:38:30", 3000),
            ("DOPPLER_INSTANTANEOUS", "09:38:30", -4),
            ("ANGLE_1", "09:38:30", 200),
            ("ANGLE_2", "09:38:30", 30),
        ],
        "RANGE_UNITS = km",
        "ANGLE_TYPE = AZEL",
    )
    tracking = read(text, sigma={"angles": 1 * u.arcsec, "twoway_range": 5 * u.m})
    assert len(tracking) == 1
    assert list(tracking.station) == ["Maui"]
    assert abs(tracking.time[0] - START) < 1 * u.ns
    for name, value in {
        "twoway_range": 1500 * u.km,
        "twoway_rangerate": -2 * u.km / u.s,
        "azim": 200 * u.deg,
        "elev": 30 * u.deg,
    }.items():
        assert u.isclose(tracking.obs[name][0], value, rtol=1e-12)
    assert u.isclose(tracking.sigma["twoway_range"][0], 5 * u.m)

    halved = read(text, halved=True)
    assert u.isclose(halved.obs["twoway_range"][0], 3000 * u.km)
    assert u.isclose(halved.obs["twoway_rangerate"][0], -4 * u.km / u.s)


@pytest.mark.parametrize(
    ("path", "name", "value"),
    [
        ("PATH = 2,1", "range", 3000),
        ("PATH = 3,2,1", "bistatic_range", 3000),
        ("PATH = 1,2,3,2,1", "turnaround_range", 1500),
    ],
)
def test_the_path_says_what_a_range_is(path, name, value):
    text = tdm(
        [("RANGE", "09:38:30", 3000)], "RANGE_UNITS = km", path=path, others=THIRD
    )
    tracking = read(text)
    assert tracking.obs.dtype.names == (name,)
    assert u.isclose(tracking.obs[name][0], value * u.km)
    assert tracking.station[0] == "Maui"
    assert tracking.second_station[0] == ("" if name == "range" else "Diego Garcia")


def test_range_in_seconds():
    text = tdm([("RANGE", "09:38:30", 0.01)], "RANGE_UNITS = s")
    expected = (constants.c * 0.005 * u.s).to(u.km)
    assert u.isclose(read(text).obs["twoway_range"][0], expected, rtol=1e-12)


def test_four_way_range_needs_a_satellite_as_relay():
    relay = od.SpaceObserver(tell.sample_orbit("geo1").pvt(), "Diego Garcia")
    text = tdm(
        [("RANGE", "09:38:30", 160000)],
        "RANGE_UNITS = km",
        path="PATH = 1,3,2,3,1",
        others=THIRD,
    )
    tracking = read(text, stations=[MAUI, relay])
    assert u.isclose(tracking.obs["fourway_range"][0], 80000 * u.km)
    with pytest.raises(ValueError, match="give it as an od.SpaceObserver"):
        read(text)


@pytest.mark.parametrize("keyword", ["VLBI_DELAY", "DOR"])
def test_time_difference_has_the_other_sign(keyword):
    """It is the second path minus the first in a TDM."""
    text = tdm(
        [(keyword, "09:38:30", 0.002)], path="PATH_1 = 2,1;PATH_2 = 2,3", others=THIRD
    )
    tracking = read(text)
    assert u.isclose(tracking.obs["tdoa"][0], -0.002 * u.s)
    assert tracking.station[0] == "Maui"
    assert tracking.second_station[0] == "Diego Garcia"


@pytest.mark.parametrize(
    ("reference", "shift"), [("START", 0.5), ("MIDDLE", 0), ("END", -0.5)]
)
def test_integrated_doppler_is_at_the_middle(reference, shift):
    text = tdm(
        [("DOPPLER_INTEGRATED", "09:38:30", 3)],
        "INTEGRATION_INTERVAL = 1.0",
        f"INTEGRATION_REF = {reference}",
    )
    tracking = read(text)
    assert u.isclose(tracking.obs["twoway_rangerate"][0], 1.5 * u.km / u.s)
    assert abs(tracking.time[0] - START - shift * u.s) < 1 * u.ns


def test_range_with_the_time_of_transmission():
    text = tdm(
        [("RANGE", "09:38:30", 0.25)], "RANGE_UNITS = s", "TIMETAG_REF = TRANSMIT"
    )
    assert abs(read(text).time[0] - START - 0.25 * u.s) < 1 * u.ns


@pytest.mark.parametrize(
    ("frame", "axes"), [("ICRF", "GCRF"), ("EME2000", "EME2000"), ("TOD", "TOD")]
)
def test_right_ascension(frame, axes):
    text = tdm(
        [("ANGLE_1", "09:38:30", 300), ("ANGLE_2", "09:38:30", -20)],
        "ANGLE_TYPE = RADEC",
        f"REFERENCE_FRAME = {frame}",
        path="PATH = 2,1",
    )
    tracking = read(text)
    assert tracking.frame.axes == axes
    assert u.isclose(tracking.obs["rtasc"][0], 300 * u.deg)
    assert u.isclose(tracking.obs["decl"][0], -20 * u.deg)


def test_what_is_not_read_is_said():
    good = ("RANGE", "09:38:30", 3000)
    text = tdm([good, ("TEMPERATURE", "09:38:30", 290)], "RANGE_UNITS = km")
    with pytest.warns(UserWarning, match="not read from the file: TEMPERATURE"):
        tracking = od.Measurements.read(io.StringIO(text), "tdm", stations=MAUI)
    assert len(tracking) == 1

    for metadata, message in [
        (["RANGE_UNITS = RU"], r"range units \(RU\)"),
        (["RANGE_UNITS = km", "RANGE_MODULUS = 1000"], "ambiguous"),
    ]:
        with pytest.raises(ValueError, match=message):
            read(tdm([good], *metadata))


def test_corrections_that_were_not_applied():
    text = tdm(
        [("RANGE", "09:38:30", 3000)],
        "RANGE_UNITS = km",
        "CORRECTION_RANGE = 2.0",
        "CORRECTIONS_APPLIED = NO",
    )
    with pytest.warns(UserWarning, match="corrections that the file gives"):
        od.Measurements.read(io.StringIO(text), "tdm", stations=MAUI)


def test_stations_and_target():
    text = tdm([("RANGE", "09:38:30", 3000)], "RANGE_UNITS = km", others=THIRD)
    with pytest.raises(ValueError, match="stations is needed.*Maui, SAT, Diego"):
        read(text, stations=None)
    # Diego Garcia might be the satellite
    with pytest.raises(ValueError, match="choose it with target"):
        read(text, stations=MAUI)
    assert len(read(text, stations=MAUI, target="SAT")) == 1
    with pytest.raises(ValueError, match="no target X"):
        read(text, target="X")
    with pytest.raises(ValueError, match="Maui isn't among the stations"):
        read(text, stations=DIEGO, target="SAT")
    with pytest.raises(ValueError, match="sigma is given for range"):
        read(text, sigma={"range": 1 * u.m})


@pytest.mark.parametrize("keyword", ["DOPPLER_INTEGRATED", "DOPPLER_INSTANTANEOUS"])
def test_range_rate_in_another_unit(keyword):
    # As in JAXA's files of IKAROS, which have mm/s
    with pytest.raises(ValueError, match="faster than light"):
        read(tdm([(keyword, "09:38:30", 9.05e6)], "INTEGRATION_INTERVAL = 10"))


def test_invalid_tdm():
    with pytest.raises(ValueError, match="isn't a valid TDM file"):
        read("nonsense")


def everything():
    """Measurements of every kind that a TDM can have."""
    single = od.Measurements(
        TIMES,
        MAUI,
        azim=[231, 228] * u.deg,
        elev=[15, 20] * u.deg,
        rtasc=[10, 11] * u.deg,
        decl=[-5, 5] * u.deg,
        range=[1500, np.nan] * u.km,
        rangerate=[-6, -5] * u.km / u.s,
        twoway_range=[1501, 1400] * u.km,
        twoway_rangerate=[np.nan, -5] * u.km / u.s,
        frame="EME2000",
    )
    double = od.Measurements(
        TIMES + 1 * u.min,
        [MAUI, DIEGO],
        second_station=[DIEGO, MAUI],
        turnaround_range=[7000, 7001] * u.km,
        bistatic_range=[3000, 3001] * u.km,
        bistatic_rangerate=[2, 3] * u.km / u.s,
        tdoa=[1, -2] * u.ms,
    )
    return single + double


@pytest.mark.parametrize("halved", [False, True])
def test_write_and_read_back(tmp_path, halved):
    made = everything()
    path = tmp_path / "pass.tdm"
    made.write(path, target="SAT", halved=halved)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        back = od.Measurements.read(path, stations=[MAUI, DIEGO], halved=halved)
    assert len(back) == len(made)
    assert np.all(np.abs((back.time - made.time).to(u.ns)) < 1 * u.ns)
    assert list(back.station) == list(made.station)
    assert list(back.second_station) == list(made.second_station)
    assert back.frame == made.frame
    assert back.obs.dtype.names == made.obs.dtype.names
    for name in made.obs.dtype.names:
        ours, theirs = made.obs[name], back.obs[name]
        np.testing.assert_array_equal(ours.mask, theirs.mask)
        good = ~ours.mask
        np.testing.assert_allclose(
            theirs.unmasked[good].value, ours.unmasked[good].value, rtol=1e-13
        )


def test_what_is_written():
    """Two-way values are written for the whole path, and TDOA with its sign changed."""
    file = io.StringIO()
    everything().write(file, "tdm", target="SAT")
    lines = [" ".join(line.split()) for line in file.getvalue().splitlines()]
    assert "RANGE = 2026-01-01T09:38:30.000000000 3002.0" in lines
    assert "VLBI_DELAY = 2026-01-01T09:39:30.000000000 -0.001" in lines
    assert "REFERENCE_FRAME = EME2000" in lines


def test_what_cannot_be_written(tmp_path):
    receiver = od.Measurements(START, position=[7000, 0, 0] * u.km)
    with pytest.raises(ValueError, match="no place for position"):
        receiver.write(tmp_path / "a.tdm", target="SAT")
    with pytest.raises(ValueError, match="not a station's"):
        everything().write(tmp_path / "a.tdm", target="Maui")
    with pytest.raises(ValueError, match="format must be 'tdm'"):
        everything().write(tmp_path / "a.npt", target="SAT")
    assert not list(tmp_path.iterdir())


def crd(flights, *, station="MAUI 7119", event=2, way=2, refraction=0, name="toysat"):
    """A pass of normal points, from seconds of the day and times of flight."""
    return "\n".join(
        [
            "H1 CRD 1 2026 1 1 12",
            f"H2 {station} 1 1 4",
            f"H3 {name} 1234567 1234 08820 0 1",
            f"H4 1 2026 1 1 9 0 0 2026 1 1 10 0 0 0 {refraction} 0 0 1 0 {way} 0",
            "C0 0 532.0 std",
            *(
                f"11 {second:.12f} {flight:.12f} std {event} 120.0 10 50.0 "
                "-1.0 -1.0 -1.0 0.0 0"
                for second, flight in flights
            ),
            "H8",
            "H9",
            "",
        ]
    )


LASER = tell.Station(MAUI.location, "7119")


@pytest.mark.parametrize(("event", "later"), [(0, 0), (1, 0.02), (2, 0.04)])
def test_laser_ranging(event, later):
    tracking = read(crd([(34710.0, 0.04)], event=event), "crd", stations=LASER)
    expected = (constants.c * 0.02 * u.s).to(u.km)
    assert u.isclose(tracking.obs["twoway_range"][0], expected, rtol=1e-12)
    # The time is when the light arrives
    assert abs(tracking.time[0] - START - later * u.s) < 1 * u.ns


def test_one_way_laser_ranging():
    tracking = read(crd([(34710.0, 0.04)], event=0, way=1), "crd", stations=LASER)
    assert u.isclose(tracking.obs["range"][0], (constants.c * 0.04 * u.s).to(u.km))


def test_laser_ranging_targets_and_stations(tmp_path):
    both = crd([(34710.0, 0.04)]).replace("H9\n", "") + crd(
        [(34770.0, 0.05), (34780.0, 0.05)], name="other", station="DIEG 7000"
    )
    path = tmp_path / "day.npt"
    path.write_text(both)
    named = tell.Station(MAUI.location, "MAUI")
    with pytest.raises(ValueError, match="2 targets.*toysat, other"):
        od.Measurements.read(path, stations=named)
    assert len(od.Measurements.read(path, stations=named, target="ToySat")) == 1
    with pytest.raises(ValueError, match="no target 5"):
        od.Measurements.read(path, stations=named, target=5)

    same = both.replace("other", "toysat")
    # The catalog number, without the zero that the file has
    with pytest.warns(UserWarning, match=r"station DIEG \(7000\), which wasn't given"):
        one = od.Measurements.read(
            io.StringIO(same), "crd", stations=named, target=8820
        )
    assert len(one) == 1
    with pytest.raises(ValueError, match=r"stations is needed.*MAUI \(7119\), DIEG"):
        read(same, "crd", stations=None)


def test_laser_ranging_already_corrected():
    with pytest.warns(UserWarning, match="already corrected for the troposphere"):
        od.Measurements.read(
            io.StringIO(crd([(34710.0, 0.04)], refraction=1)), "crd", stations=LASER
        )


def test_fit_laser_ranging_from_a_file():
    """The times in the file are of transmission, as real ones are."""
    orbit = tell.sample_orbit("leo1").pvt()
    made = od.simulate(
        orbit,
        [MAUI, DIEGO],
        1 * u.day,
        step=20 * u.s,
        sigma={"twoway_range": 1 * u.cm},
        seed=1,
    )
    text = ""
    for station in (MAUI, DIEGO):
        rows = made[made.station == station.name]
        flights = (2 * rows.obs["twoway_range"] / constants.c).to(u.s)
        sent = rows.time - flights
        for day in np.unique(sent.utc.strftime("%Y %m %d")):
            year, month, number = day.split()
            here = sent.utc.strftime("%Y %m %d") == day
            seconds = (sent[here] - tell.abstime(f"{year}-{month}-{number}")).to(u.s)
            text += (
                crd(
                    zip(seconds.value, flights[here].value, strict=True),
                    station=f"{station.name.split()[0]} 1",
                )
                .replace("2026 1 1", day)
                .replace("H9\n", "")
            )
    stations = [MAUI, tell.Station(DIEGO.location, "Diego")]
    text += "H9\n"
    tracking = read(text, "crd", stations=stations, sigma={"twoway_range": 1 * u.cm})
    assert len(tracking) == len(made)
    fit = od.fit(tracking, orbit)
    assert 0.8 < fit.rms < 1.2
    error = np.linalg.norm(fit.state.position_vector - orbit.position_vector)
    assert error < 1 * u.m
