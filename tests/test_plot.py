"""Tests for tellurion.plot (#32), with Matplotlib's Agg backend (conftest.py)."""

import gc
import importlib.util
import itertools
import subprocess
import sys
import warnings

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell

matplotlib = pytest.importorskip("matplotlib")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

import tellurion.plot as tplot  # noqa: E402
from tellurion.plot._states import elapsed  # noqa: E402

# Some tests check animations without playing them. Matplotlib warns when
# such an animation is garbage-collected, which can be during a later test.
pytestmark = pytest.mark.filterwarnings(
    "ignore:Animation was deleted without rendering anything:UserWarning"
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")
    # Collect unplayed test animations now, under this module's warning
    # filter, rather than during a later module's tests
    gc.collect()


@pytest.fixture(autouse=True)
def _natural_earth_data(monkeypatch):
    """Use deterministic local shapes instead of Cartopy's downloaded data."""
    if importlib.util.find_spec("cartopy") is None:
        return

    from cartopy.io import shapereader
    from shapely.geometry import LineString, box

    land = [
        box(-17, -35, 52, 37),
        box(-10, 35, 180, 70),
        box(-125, 20, -65, 60),
        box(-75, -55, -35, 5),
        box(115, -40, 150, -12),
    ]
    coastlines = []
    for polygon in land:
        coordinates = np.asarray(polygon.exterior.coords)
        coast = np.concatenate(
            [
                np.column_stack(
                    (
                        np.linspace(start[0], stop[0], 80, endpoint=False),
                        np.linspace(start[1], stop[1], 80, endpoint=False),
                    )
                )
                for start, stop in itertools.pairwise(coordinates)
            ]
        )
        coastlines.append(LineString(coast))

    def natural_earth(*, resolution, category, name):
        assert (resolution, category) == ("110m", "physical")
        assert name in {"land", "coastline"}
        return name

    class Reader:
        def __init__(self, name):
            self.name = name

        def geometries(self):
            return iter(land if self.name == "land" else coastlines)

    monkeypatch.setattr(shapereader, "natural_earth", natural_earth)
    monkeypatch.setattr(shapereader, "Reader", Reader)


@pytest.fixture(scope="module")
def leo_result():
    """Three revolutions of an inclined circular orbit, sampled every minute."""
    initial = tell.sample_orbit("leo1").pvt()
    return tell.propagate(
        initial,
        np.arange(0, 271) * u.min,
        propagator="keplerian",
        output="pvt",
    )


def test_import_tellurion_does_not_import_matplotlib():
    code = "import sys, tellurion; print('matplotlib' in sys.modules)"
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "False"


def test_plotly_is_imported_only_for_3d():
    # Neither import tellurion nor import tellurion.plot imports Plotly; and
    # without it, plot_orbit3d says how to install it
    code = (
        "import sys, tellurion, tellurion.plot\n"
        "print('plotly' in sys.modules)\n"
        "sys.modules['plotly'] = None\n"
        "try:\n    tellurion.plot.plot_orbit3d(None)\n"
        "except ImportError as exc:\n    print(exc)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    first, hint = out.stdout.strip().splitlines()
    assert first == "False"
    assert 'pip install "tellurion[plot]"' in hint


def test_missing_matplotlib_gives_install_hint():
    code = (
        "import sys; sys.modules['matplotlib'] = None\n"
        "try:\n    import tellurion.plot\n"
        "except ImportError as exc:\n    print(exc)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert 'pip install "tellurion[plot]"' in out.stdout


# --- plot_elements -------------------------------------------------------------


def test_plot_elements_one_panel_per_element(leo_result):
    axes = tplot.plot_elements(leo_result, ["sma", "inc", "raan"])
    assert len(axes) == 3
    assert [ax.get_ylabel() for ax in axes] == ["sma (km)", "inc (deg)", "raan (deg)"]
    assert axes[-1].get_xlabel().endswith("(h)")
    x, y = axes[0].lines[0].get_data()
    np.testing.assert_allclose(x[[0, -1]], [0, 4.5])
    expected = tell.elementval(leo_result.pvt()[10], "sma").to_value(u.km)
    np.testing.assert_allclose(y[10], expected)


def test_plot_elements_single_name_returns_one_axes(leo_result):
    ax = tplot.plot_elements(leo_result, "ecc")
    assert isinstance(ax, matplotlib.axes.Axes)
    assert ax.get_ylabel() == "ecc"


def test_plot_elements_breaks_wrapping_angles(leo_result):
    ax = tplot.plot_elements(leo_result, "ta")
    _, y = ax.lines[0].get_data()
    assert np.isnan(y).sum() >= 2  # wraps after each of the three revolutions
    # No line joins neighbors more than 180° apart (NaN differences are gaps)
    assert np.nanmax(np.abs(np.diff(y))) <= 180


def test_plot_elements_accepts_states_tables_and_axes(leo_result):
    _, (ax1, ax2) = plt.subplots(2)
    out = tplot.plot_elements(leo_result.ephemeris(), ["ex", "ey"], ax=[ax1, ax2])
    assert list(out) == [ax1, ax2]
    tplot.plot_elements(leo_result.pvt(), "sma", ax=ax1, label="again")
    assert len(ax1.lines) == 2


def test_plot_elements_absolute_time(leo_result):
    ax = tplot.plot_elements(leo_result, "sma", time="absolute")
    assert ax.get_xlabel() == "Time (UTC)"


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"elements": []}, "at least one"),
        ({"elements": "sma", "time": "utc"}, "time must be"),
        ({"elements": ["sma", "ecc"], "ax": "one"}, "2 elements"),
    ],
)
def test_plot_elements_rejects_bad_arguments(leo_result, kwargs, error):
    if kwargs.get("ax") == "one":
        _, kwargs["ax"] = plt.subplots()
    with pytest.raises(ValueError, match=error):
        tplot.plot_elements(leo_result, **kwargs)


def test_plot_rejects_a_single_state():
    state = tell.sample_orbit("leo1").pvt()
    with pytest.raises(ValueError, match="single state"):
        tplot.plot_elements(state, "sma")


def test_plot_rejects_callback_results():
    initial = tell.sample_orbit("leo1").pvt()
    result = tell.propagate(
        initial, [1, 2] * u.min, mode="callback", callback=lambda s, d: None
    )
    with pytest.raises(ValueError, match="callback"):
        tplot.plot_groundtrack(result)


def test_plot_rejects_other_types():
    with pytest.raises(TypeError, match="PropagationResult"):
        tplot.plot_elements([1, 2, 3], "sma")


# --- split_at_antimeridian -----------------------------------------------------


def test_split_at_antimeridian_east():
    lon, lat = tplot.split_at_antimeridian([170, 178, -176, -170], [0, 8, 14, 20])
    np.testing.assert_allclose(lon[:2], [170, 178])
    # 178° to 184° (= -176°) crosses 180° a third of the way, at latitude 10°
    np.testing.assert_allclose(lon[2], 180)
    np.testing.assert_allclose(lat[2], 10)
    assert np.isnan(lon[3]) and np.isnan(lat[3])
    np.testing.assert_allclose([lon[4], lat[4]], [-180, 10])
    np.testing.assert_allclose(lon[5:], [-176, -170])


def test_split_at_antimeridian_west_and_quantities():
    lon, lat = tplot.split_at_antimeridian([-179, 179] * u.deg, [0, 2] * u.deg)
    np.testing.assert_allclose(lon[[0, 1, 3, 4]], [-179, -180, 180, 179])
    np.testing.assert_allclose(lat[[1, 3]], [1, 1])


def test_split_at_antimeridian_no_crossing():
    lon, lat = tplot.split_at_antimeridian([0, 10, 20], [0, 1, 2])
    np.testing.assert_allclose(lon, [0, 10, 20])
    assert not np.isnan(lat).any()


# --- plot_groundtrack ----------------------------------------------------------


def test_plot_groundtrack_matches_geodetic_conversion(leo_result):
    ax = tplot.plot_groundtrack(leo_result, map=False)
    lon, lat = ax.lines[0].get_data()
    track = tell.earth_fixed_to_geodetic(leo_result.pvt())
    finite = np.isfinite(lon)
    assert np.isin(track["longitude"].to_value(u.deg), lon[finite]).all()
    assert np.isin(track["latitude"].to_value(u.deg), lat[finite]).all()
    # Three revolutions cross the antimeridian, each splitting the line
    assert np.isnan(lon).sum() >= 2
    assert ax.get_xlim() == (-180, 180)
    # The track, the start marker (a circle) and the end marker (a square)
    assert len(ax.lines) == 3
    start, end = ax.lines[1:]
    assert (start.get_marker(), end.get_marker()) == ("o", "s")
    np.testing.assert_allclose(start.get_data(), [lon[:1], lat[:1]])
    np.testing.assert_allclose(end.get_data(), [lon[-1:], lat[-1:]])


def test_plot_groundtrack_stations_and_earth_model(leo_result):
    stations = [
        tell.Station(tell.lla(38.99 * u.deg, -76.94 * u.deg, 50 * u.m), "College Park"),
    ]
    ax = tplot.plot_groundtrack(
        leo_result,
        map=False,
        stations=stations,
        start_marker=False,
        end_marker=False,
        earth_model="wgs84",
        color="red",
    )
    assert len(ax.lines) == 2  # the track and the station
    np.testing.assert_allclose(ax.lines[1].get_data(), [[-76.94], [38.99]])
    assert [text.get_text() for text in ax.texts] == ["College Park"]


def test_plot_groundtrack_on_given_axes(leo_result):
    # Empty axes are set up as a map; a second track leaves them as they are
    _, ax = plt.subplots()
    assert tplot.plot_groundtrack(leo_result, ax=ax) is ax
    assert ax.get_xlim() == (-180, 180)
    assert ax.get_xlabel() == "Longitude (°)"
    ax.set_xlim(-100, 0)
    tplot.plot_groundtrack(leo_result, ax=ax, start_marker=False, label="again")
    assert ax.get_xlim() == (-100, 0)
    # Track, start and end markers, then a track and end marker
    assert len(ax.lines) == 5


def test_plot_groundtrack_with_cartopy(leo_result):
    ccrs = pytest.importorskip("cartopy.crs")
    _, ax = plt.subplots(subplot_kw={"projection": ccrs.Robinson()})
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no Shapely warning about NaN gaps
        assert tplot.plot_groundtrack(leo_result, ax=ax, label="leo1") is ax
        ax.figure.canvas.draw()
    # One line per piece between antimeridian crossings, then the markers
    *track, start, end = ax.lines
    assert len(track) >= 3
    assert {line.get_color() for line in track} == {track[0].get_color()}
    assert [line.get_label() for line in track].count("leo1") == 1


# --- visibility_circle ---------------------------------------------------------


def _central_angle(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    cos = np.sin(lat1) * np.sin(lat2) + np.cos(lat1) * np.cos(lat2) * np.cos(
        lon2 - lon1
    )
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


COLLEGE_PARK = tell.Station(
    tell.lla(38.99 * u.deg, -76.94 * u.deg, 50 * u.m), "College Park"
)


def test_visibility_circle_radius():
    # With no elevation mask, the circle is where the satellite is on the horizon
    station = tell.Station(
        tell.lla(0 * u.deg, 10 * u.deg, 0 * u.m), "Equator", minimum_elevation=0 * u.deg
    )
    lon, lat = tplot.visibility_circle(station, 500 * u.km)
    radius = 6378.1366
    expected = np.degrees(np.arccos(radius / (radius + 500)))
    np.testing.assert_allclose(_central_angle(10, 0, lon, lat), expected, rtol=1e-9)
    np.testing.assert_allclose([lon[0], lat[0]], [lon[-1], lat[-1]])
    assert np.all((lon >= -180) & (lon < 180))


def test_visibility_circle_matches_visibility_events():
    # Where the track is inside the circle, the station sees the satellite,
    # apart from samples very near the circle (spherical-Earth approximation)
    result = tell.propagate(
        tell.sample_orbit("leo2").pvt(),
        np.arange(0, 1440, 0.5) * u.min,
        propagator="keplerian",
        events={"visibility": [COLLEGE_PARK]},
        output="pvt",
    )
    states = result.pvt()
    visible = states.aux["College Park visibility"] == "y"
    track = tell.earth_fixed_to_geodetic(states)
    lon, lat = tplot.visibility_circle(COLLEGE_PARK, np.mean(track["altitude"]))
    radius = _central_angle(-76.94, 38.99, lon[0], lat[0])
    distance = _central_angle(
        -76.94,
        38.99,
        track["longitude"].to_value(u.deg),
        track["latitude"].to_value(u.deg),
    )
    assert visible.sum() > 10
    disagree = (distance < radius) != visible
    assert np.all(np.abs(distance[disagree] - radius) < 0.3)


def test_visibility_circle_around_a_pole():
    station = tell.Station(tell.lla(78.2 * u.deg, 15.4 * u.deg, 0 * u.m), "Svalbard")
    lon, lat = tplot.visibility_circle(station, 800 * u.km)
    # The circle encloses the North Pole, so it crosses every meridian
    assert lon.min() < -170 and lon.max() > 170
    assert lat.min() > 50


def test_visibility_circle_rejects_nonpositive_altitude():
    with pytest.raises(ValueError, match="positive"):
        tplot.visibility_circle(COLLEGE_PARK, 0 * u.km)


def test_plot_groundtrack_draws_visibility_circles(leo_result):
    svalbard = tell.Station(tell.lla(78.2 * u.deg, 15.4 * u.deg, 0 * u.m), "Svalbard")
    ax = tplot.plot_groundtrack(
        leo_result, map=False, stations=[COLLEGE_PARK, svalbard], visibility=True
    )
    # Track, start and end markers, then a marker and a dashed circle for
    # each station
    assert len(ax.lines) == 7
    circles = [line for line in ax.lines if line.get_linestyle() == "--"]
    assert len(circles) == 2
    lon, lat = circles[0].get_data()
    altitude = np.mean(tell.earth_fixed_to_geodetic(leo_result.pvt())["altitude"])
    expected = tplot.split_at_antimeridian(
        *tplot.visibility_circle(COLLEGE_PARK, altitude)
    )
    np.testing.assert_allclose(lon, expected[0])
    np.testing.assert_allclose(lat, expected[1])


def test_plot_groundtrack_cartopy_hint_without_cartopy(leo_result, monkeypatch):
    # A missing Cartopy names the extra that installs it
    import builtins

    real_import = builtins.__import__

    def no_cartopy(name, *args, **kwargs):
        if name.split(".")[0] == "cartopy":
            raise ModuleNotFoundError(f"No module named {name!r}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_cartopy)
    with pytest.raises(ImportError, match=r"tellurion\[maps\]"):
        tplot.plot_groundtrack(leo_result, map=True)


# --- time ticks and revolutions ----------------------------------------------


def _track_lines(ax):
    return [line for line in ax.lines if line.get_marker() in ("None", "", None)]


def test_plot_groundtrack_time_ticks_elapsed(leo_result):
    ax = tplot.plot_groundtrack(leo_result, map=False, time_ticks=30 * u.min)
    ticks = ax.lines[-1]
    assert ticks.get_marker() == "o"
    lon, lat = ticks.get_data()
    # Every 30 minutes from the first state, to the last at 270 minutes; the
    # states are a minute apart, so the ticks fall on states
    track = tell.earth_fixed_to_geodetic(leo_result.pvt()[30::30])
    np.testing.assert_allclose(lon, track["longitude"].to_value(u.deg), atol=1e-9)
    np.testing.assert_allclose(lat, track["latitude"].to_value(u.deg), atol=1e-9)
    labels = [text.get_text() for text in ax.texts]
    assert labels == [f"{m} min" for m in range(30, 271, 30)]


def test_plot_groundtrack_time_ticks_in_hours_and_absolute(leo_result):
    ax = tplot.plot_groundtrack(leo_result, map=False, time_ticks=1 * u.hour)
    assert [text.get_text() for text in ax.texts] == ["1 h", "2 h", "3 h", "4 h"]

    ax = tplot.plot_groundtrack(
        leo_result, map=False, time_ticks=1 * u.hour, time_labels="absolute"
    )
    times = leo_result.pvt().time[60::60].utc
    expected = [times[0].strftime("%Y-%m-%d %H:%M UTC")]
    expected += [t.strftime("%H:%M") for t in times[1:]]
    assert [text.get_text() for text in ax.texts] == expected

    ax = tplot.plot_groundtrack(
        leo_result, map=False, time_ticks=1 * u.hour, time_labels=None
    )
    assert len(ax.texts) == 0
    assert len(ax.lines[-1].get_data()[0]) == 4


def test_interpolate_track_across_the_antimeridian():
    from tellurion.plot.groundtrack import _interpolate_track

    lon, lat = _interpolate_track(
        np.array([0.0, 10.0]),
        np.array([179.0, -179.0]),
        np.array([0.0, 2.0]),
        [2.5, 7.5],
    )
    np.testing.assert_allclose(lon, [179.5, -179.5])
    np.testing.assert_allclose(lat, [0.5, 1.5])


def test_plot_groundtrack_revolutions(leo_result):
    ax = tplot.plot_groundtrack(
        leo_result, map=False, revolutions=True, color="red", label="leo1"
    )
    lines = _track_lines(ax)
    # 270 minutes is a little under three periods of leo1
    period = tell.elementval(leo_result.pvt()[0], "period").to(u.min)
    assert 2 < (270 * u.min / period) < 3
    assert len(lines) == 3
    colors = [np.array(line.get_color()) for line in lines]
    # Shades of red, lightest first, and the last is the full color
    np.testing.assert_allclose(colors[-1], [1, 0, 0])
    assert all(c[0] == 1 for c in colors)
    assert colors[0][1] > colors[1][1] > colors[2][1]
    assert [line.get_label() for line in lines].count("leo1") == 1
    assert lines[-1].get_label() == "leo1"
    # The markers are in the full color
    assert ax.lines[-1].get_color() == "red"


def test_plot_groundtrack_revolutions_join(leo_result):
    ax = tplot.plot_groundtrack(leo_result, map=False, revolutions=True)
    lines = _track_lines(ax)
    for before, after in itertools.pairwise(lines):
        end = [v[np.isfinite(v)][-1] for v in before.get_data()]
        start = [v[np.isfinite(v)][0] for v in after.get_data()]
        np.testing.assert_allclose(end, start)
    # Without revolutions, the track is one line in one color
    ax = tplot.plot_groundtrack(leo_result, map=False)
    assert len(_track_lines(ax)) == 1


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("time_labels", "utc"),
        ("time_ticks", -10 * u.min),
        ("time_ticks", 10 * u.km),
    ],
)
def test_plot_groundtrack_rejects_bad_time_options(leo_result, option, value):
    kwargs = {"time_ticks": 10 * u.min} | {option: value}
    with pytest.raises(ValueError, match=option):
        tplot.plot_groundtrack(leo_result, map=False, **kwargs)


def test_plot_groundtrack_revolutions_and_ticks_with_cartopy(leo_result):
    ccrs = pytest.importorskip("cartopy.crs")
    _, ax = plt.subplots(subplot_kw={"projection": ccrs.PlateCarree()})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tplot.plot_groundtrack(
            leo_result,
            ax=ax,
            revolutions=True,
            time_ticks=30 * u.min,
            time_labels="absolute",
        )
        ax.figure.canvas.draw()
    # Each revolution is several lines on Cartopy axes, all in its shade
    colors = {line.get_color() for line in _track_lines(ax)}
    assert len(colors) == 3
    assert len(ax.texts) == 9


@pytest.fixture(scope="module")
def eccentric_result():
    """Three revolutions of leo2, eccentric enough to have a perigee."""
    return tell.propagate(
        tell.sample_orbit("leo2").pvt(),
        np.arange(0, 290) * u.min,
        propagator="keplerian",
        output="pvt",
    )


def _marker_angle(tick):
    """The angle in degrees by which a tick's marker is turned."""
    matrix = tick._marker.get_user_transform().get_matrix()
    return np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0]))


def test_plot_parametric_draws_the_elements_against_each_other(eccentric_result):
    ax = tplot.plot_parametric(eccentric_result, "ma", "ta")
    curve, start, end = ax.lines
    x, y = curve.get_data()
    rows = [tell.elementval(s, ["ma", "ta"]) for s in eccentric_result.pvt()]
    ma, ta = (u.Quantity(column) for column in zip(*rows, strict=True))
    # Each wrap from 360° to 0°, of both together here, leaves one gap,
    # where a point is NaN
    gaps = np.isnan(x) | np.isnan(y)
    wraps = np.count_nonzero(np.abs(np.diff(ma.to_value(u.deg))) > 180)
    assert wraps == 3
    assert np.count_nonzero(gaps) == wraps
    np.testing.assert_allclose(x[~gaps], ma.to_value(u.deg))
    np.testing.assert_allclose(y[~gaps], ta.to_value(u.deg))
    assert start.get_marker() == "o" and end.get_marker() == "s"
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("ma (deg)", "ta (deg)")


def test_plot_parametric_ticks_cross_the_curve(eccentric_result):
    fig, ax = plt.subplots()
    tplot.plot_parametric(
        eccentric_result,
        "ma",
        "radper",
        ax=ax,
        time_ticks=30 * u.min,
        start_marker=False,
        end_marker=False,
    )
    ticks = ax.lines[1:]
    assert len(ticks) == 9
    # The states are a minute apart, so the ticks fall on states
    states = eccentric_result.pvt()[30::30]
    ma = u.Quantity([tell.elementval(s, "ma") for s in states]).to_value(u.deg)
    tx = np.array([tick.get_xdata()[0] for tick in ticks])
    np.testing.assert_allclose(tx, ma, atol=1e-6)
    assert [text.get_text() for text in ax.texts] == [
        f"{m} min" for m in range(30, 271, 30)
    ]

    # radper is constant, to rounding, so the curve is horizontal on screen
    # and each tick, a "|" marker, is turned by about 0° or 180° and stays
    # vertical
    for tick in ticks:
        turn = _marker_angle(tick) % 180
        assert min(turn, 180 - turn) < 1


def test_plot_parametric_tick_on_a_sloping_curve_is_perpendicular():
    from tellurion.plot.parametric import _draw_ticks

    fig, ax = plt.subplots(figsize=(4, 4))
    seconds = np.array([0.0, 100.0])
    xvalues = np.array([0.0, 1.0]) * u.km
    yvalues = np.array([0.0, 3.0]) * u.km
    ax.plot(xvalues.value, yvalues.value)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 3)
    states = tell.sample_orbit("leo1").pvt()
    _draw_ticks(ax, states, seconds, xvalues, yvalues, 50 * u.s, None, "C0")
    middle, last = ax.lines[1:]
    np.testing.assert_allclose(middle.get_data(), ([0.5], [1.5]))
    np.testing.assert_allclose(last.get_data(), ([1.0], [3.0]))
    # The line goes corner to corner of square axes, at 45° on screen; the
    # "|" marker turned by 45° crosses it at a right angle
    np.testing.assert_allclose(_marker_angle(middle), 45, atol=0.5)
    np.testing.assert_allclose(_marker_angle(last), 45, atol=0.5)


def test_parametric_interpolation_across_a_wrap():
    from tellurion.plot.parametric import _interpolate

    seconds = np.array([0.0, 10.0])
    np.testing.assert_allclose(
        _interpolate(
            seconds, np.array([350.0, 10.0]) * u.deg, np.array([2.5, 5.0, 7.5])
        ),
        [355.0, 0.0, 5.0],
    )
    np.testing.assert_allclose(
        _interpolate(seconds, np.array([170.0, -170.0]) * u.deg, np.array([5.0, 7.5])),
        [-180.0, -175.0],
    )
    np.testing.assert_allclose(
        _interpolate(seconds, np.array([1.0, 3.0]) * u.km, np.array([5.0])), [2.0]
    )


def test_absolute_tick_labels_a_day_apart_give_dates(leo_result):
    from tellurion.plot._states import tick_label

    states = leo_result.pvt()
    start = states.time[0].utc
    first = tick_label(states, 86400.0, 1 * u.day, "absolute", True)
    later = tick_label(states, 2 * 86400.0, 1 * u.day, "absolute", False)
    assert first == (start + 1 * u.day).strftime("%Y-%m-%d %H:%M UTC")
    assert later == (start + 2 * u.day).strftime("%b %d")


@pytest.mark.parametrize(
    ("args", "kwargs", "error"),
    [
        (("ma", ["ta"]), {}, TypeError),
        (("ma", "ta"), {"time_ticks": -1 * u.min}, ValueError),
        (("ma", "ta"), {"time_ticks": 1 * u.km}, ValueError),
        (("ma", "ta"), {"time_labels": "utc"}, ValueError),
    ],
)
def test_plot_parametric_rejects_bad_arguments(leo_result, args, kwargs, error):
    with pytest.raises(error):
        tplot.plot_parametric(leo_result, *args, **kwargs)


# --- filled maps -----------------------------------------------------------------


def _land_fills(ax):
    """The Cartopy land features on ``ax``; the coastlines are another feature."""
    from cartopy.mpl.feature_artist import FeatureArtist

    return [
        child
        for child in ax.get_children()
        if isinstance(child, FeatureArtist) and child._feature.name == "land"
    ]


def test_new_map_is_filled_with_a_purple_track(leo_result):
    pytest.importorskip("cartopy")
    from tellurion.plot.groundtrack import LAND_COLOR, MAP_TRACK_COLOR, WATER_COLOR

    # The canvas isn't drawn, so Cartopy downloads nothing
    ax = tplot.plot_groundtrack(leo_result, revolutions=True)
    np.testing.assert_allclose(ax.get_facecolor()[:3], mcolors.to_rgb(WATER_COLOR))
    (land,) = _land_fills(ax)
    assert land._kwargs["facecolor"] == LAND_COLOR
    lines = _track_lines(ax)
    np.testing.assert_allclose(lines[-1].get_color(), mcolors.to_rgb(MAP_TRACK_COLOR))
    # The first revolution is a quarter of the way to white
    purple = np.array(mcolors.to_rgb(MAP_TRACK_COLOR))
    np.testing.assert_allclose(lines[0].get_color(), purple + (1 - purple) * 0.25)


def test_map_fills_can_be_left_out_and_a_color_given(leo_result):
    pytest.importorskip("cartopy")
    ax = tplot.plot_groundtrack(leo_result, land=None, water=None, revolutions=True)
    assert _land_fills(ax) == []
    np.testing.assert_allclose(ax.get_facecolor()[:3], [1, 1, 1])
    # Unfilled, the track takes the color cycle's next color, shaded as on
    # plain axes
    lines = _track_lines(ax)
    blue = np.array(mcolors.to_rgb("C0"))
    np.testing.assert_allclose(lines[-1].get_color(), blue)
    np.testing.assert_allclose(lines[0].get_color(), blue + (1 - blue) * 0.6)

    ax = tplot.plot_groundtrack(leo_result, color="red")
    np.testing.assert_allclose(_track_lines(ax)[0].get_color(), [1, 0, 0])
    assert len(_land_fills(ax)) == 1


def test_given_and_plain_axes_are_not_filled(leo_result):
    ax = tplot.plot_groundtrack(leo_result, map=False, revolutions=True)
    np.testing.assert_allclose(ax.get_facecolor()[:3], [1, 1, 1])
    blue = np.array(mcolors.to_rgb("C0"))
    np.testing.assert_allclose(_track_lines(ax)[-1].get_color(), blue)
    np.testing.assert_allclose(_track_lines(ax)[0].get_color(), blue + (1 - blue) * 0.6)


# Machado, Oliveira & Fernandes (2009) at full severity, for linear RGB
_COLOR_VISION = {
    "normal": np.eye(3),
    "protanopia": [
        [0.152286, 1.052583, -0.204868],
        [0.114503, 0.786281, 0.099216],
        [-0.003882, -0.048116, 1.051998],
    ],
    "deuteranopia": [
        [0.367322, 0.860646, -0.227968],
        [0.280085, 0.672501, 0.047413],
        [-0.011820, 0.042940, 0.968881],
    ],
    "tritanopia": [
        [1.255528, -0.076749, -0.178779],
        [-0.078411, 0.930809, 0.147602],
        [0.004733, 0.691367, 0.303900],
    ],
}


def _seen_luminance(color, vision):
    """Relative luminance (WCAG) of ``color`` as seen with ``vision``."""
    c = np.array(mcolors.to_rgb(color))
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    seen = np.clip(np.array(_COLOR_VISION[vision]) @ linear, 0, 1)
    return seen @ [0.2126, 0.7152, 0.0722]


def test_map_track_colors_contrast_with_the_fills():
    """Every shade of the map track keeps 3:1 against both fills (#32).

    For normal vision and for each common color-vision deficiency, as the
    plot_groundtrack docstring says.
    """
    from tellurion.plot.groundtrack import (
        LAND_COLOR,
        MAP_TRACK_COLOR,
        WATER_COLOR,
        _shades,
    )

    for vision in _COLOR_VISION:
        for shade in _shades(MAP_TRACK_COLOR, 3, 0.25):
            for fill in (LAND_COLOR, WATER_COLOR):
                light, dark = sorted(
                    [_seen_luminance(fill, vision), _seen_luminance(shade, vision)],
                    reverse=True,
                )
                assert (light + 0.05) / (dark + 0.05) >= 3, (vision, shade, fill)


# --- animate_groundtrack and player -----------------------------------------------


def test_animate_groundtrack_frames_and_timing(leo_result):
    from matplotlib.animation import FuncAnimation

    anim = tplot.animate_groundtrack(leo_result, frames=10, duration=5 * u.s, map=False)
    assert isinstance(anim, FuncAnimation)
    assert list(anim.new_frame_seq()) == list(range(10))
    assert anim.event_source.interval == pytest.approx(500)


def test_animate_groundtrack_moves_the_satellite_along_the_track(leo_result):
    anim = tplot.animate_groundtrack(leo_result, frames=10, map=False)
    ax = anim._fig.axes[0]
    track = tell.earth_fixed_to_geodetic(leo_result.pvt())
    lon = track["longitude"].to_value(u.deg)
    lat = track["latitude"].to_value(u.deg)
    # The whole track is drawn faintly underneath, without an end marker
    faint = ax.lines[0]
    assert faint.get_alpha() == pytest.approx(0.3)
    assert "s" not in [line.get_marker() for line in ax.lines]

    # Frame times are evenly spaced over the 270 minutes, 30 minutes apart,
    # so with states a minute apart each frame falls on a state
    for k in (0, 4, 9):
        artists = anim._func(k)
        *trail, marker, clock = artists
        x, y = marker.get_data()
        np.testing.assert_allclose([x[0], y[0]], [lon[30 * k], lat[30 * k]], atol=1e-9)
        assert clock.get_text() == f"{30 * k / 60:.1f} h"
        if k:
            # The trail ends at the satellite
            tx, ty = trail[-1].get_data()
            np.testing.assert_allclose([tx[-1], ty[-1]], [x[0], y[0]], atol=1e-9)
        else:
            assert trail == []
    # The trail drawn for one frame is removed for the next
    before = len(ax.lines)
    anim._func(5)
    anim._func(9)
    assert len(ax.lines) == before


def test_animate_groundtrack_clock(leo_result):
    anim = tplot.animate_groundtrack(
        leo_result, frames=3, time_labels="absolute", map=False
    )
    *_, clock = anim._func(2)
    last = leo_result.pvt().time[-1].utc
    assert clock.get_text() == last.strftime("%Y-%m-%d %H:%M:%S UTC")

    anim = tplot.animate_groundtrack(leo_result, frames=3, time_labels=None, map=False)
    anim._func(1)
    assert len(anim._fig.axes[0].texts) == 0


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"frames": 1}, ValueError),
        ({"frames": 2.5}, ValueError),
        ({"duration": -1 * u.s}, ValueError),
        ({"duration": 1 * u.m}, ValueError),
        ({"time_labels": "utc"}, ValueError),
    ],
)
def test_animate_groundtrack_rejects_bad_arguments(leo_result, kwargs, error):
    with pytest.raises(error):
        tplot.animate_groundtrack(leo_result, map=False, **kwargs)


def _player_frames(html):
    """The frames of a player, as Pillow images."""
    import base64
    import io

    from PIL import Image

    from tellurion.plot.animation import _PNG_FRAME

    text = html if isinstance(html, str) else html.data
    return [
        Image.open(io.BytesIO(base64.b64decode(m.replace("\\", "").replace("\n", ""))))
        for m in _PNG_FRAME.findall(text)
    ]


def test_player_stores_palette_frames_and_closes_the_figure(leo_result):
    anim = tplot.animate_groundtrack(leo_result, frames=4, map=False)
    number = anim._fig.number
    frames = _player_frames(tplot.player(anim, colors=32))
    assert len(frames) == 4
    assert all(frame.mode == "P" for frame in frames)
    assert all(len(frame.getcolors()) <= 32 for frame in frames)
    assert not plt.fignum_exists(number)


def test_player_in_full_color(leo_result):
    anim = tplot.animate_groundtrack(leo_result, frames=3, map=False)
    frames = _player_frames(tplot.player(anim, colors=None, loop=False))
    assert len(frames) == 3
    assert all(frame.mode in ("RGB", "RGBA") for frame in frames)


@pytest.mark.parametrize("colors", [1, 300, 64.0])
def test_player_rejects_bad_colors(leo_result, colors):
    anim = tplot.animate_groundtrack(leo_result, frames=2, map=False)
    with pytest.raises(ValueError, match="colors"):
        tplot.player(anim, colors=colors)


# --- plot_skytrack ---------------------------------------------------------------


KOKEE_PARK = tell.Station(
    tell.lla(22.13 * u.deg, -159.67 * u.deg, 1170 * u.m), "Kokee Park"
)


@pytest.fixture(scope="module")
def kokee_passes():
    """Three revolutions of leo2 every 30 s, with three passes over Kokee Park."""
    return tell.propagate(
        tell.sample_orbit("leo2").pvt(),
        np.arange(0, 290 * 60, 30) * u.s,
        propagator="brouwer-lyddane",
        forceenv=tell.setgravity(5, 0),
        events={"visibility": [KOKEE_PARK]},
        output="pvt",
    )


def _pass_lines(ax):
    """The pass lines on a sky track: solid lines with more than one point."""
    return [
        line
        for line in ax.lines
        if line.get_linestyle() == "-"
        and line.get_marker() in ("None", "")
        and len(line.get_xdata()) > 1
        and line.get_color() != "k"
    ]


def test_passes_split_at_the_minimum_elevation():
    from tellurion.plot.skytrack import _passes

    seconds = np.arange(8.0)
    elevation = np.array([0, 5, 15, 20, 15, 5, 12, 0.0])
    # Azimuth crosses north in the first pass, from 350° to 10°
    azimuth = np.array([340, 345, 350, 10, 20, 30, 40, 50.0])
    first, second = _passes(seconds, azimuth, elevation, 10.0)
    # The first rises between states 1 and 2 and sets between 4 and 5,
    # half-way in elevation, so half-way in time
    np.testing.assert_allclose(first[0], [1.5, 2, 3, 4, 4.5])
    np.testing.assert_allclose(first[2], [10, 15, 20, 15, 10])
    np.testing.assert_allclose(first[1], [347.5, 350, 370, 380, 385])
    # The second is one state, between two crossings
    np.testing.assert_allclose(second[0], [5 + 5 / 7, 6, 6 + 2 / 12])
    assert _passes(seconds, azimuth, elevation, 30.0) == []


def test_plot_skytrack_passes_match_visibility_events(kokee_passes):
    ax = tplot.plot_skytrack(kokee_passes, KOKEE_PARK)
    assert ax.name == "polar"
    lines = _pass_lines(ax)
    assert len(lines) == 3
    # Each pass begins and ends on the 10° minimum elevation, r = 80°
    for line in lines:
        r = line.get_ydata()
        np.testing.assert_allclose([r[0], r[-1]], [80, 80], atol=1e-9)
        assert np.all(r <= 80 + 1e-9)
    # The visibility events say when each pass rises and sets
    transitions = kokee_passes.events["visibility"]["Kokee Park"]
    times = transitions.time  # the states at each rise and set
    from tellurion.plot.skytrack import _passes

    seen = tell.state_to_observation(kokee_passes.pvt(), KOKEE_PARK).obs
    seconds = (kokee_passes.pvt().time - kokee_passes.pvt().time[0]).to_value(u.s)
    passes = _passes(
        seconds, seen["azim"].to_value(u.deg), seen["elev"].to_value(u.deg), 10.0
    )
    edges = np.ravel([[p[0][0], p[0][-1]] for p in passes])
    events = (times - kokee_passes.pvt().time[0]).to_value(u.s)
    np.testing.assert_allclose(edges, events, atol=1.0)


def test_plot_skytrack_follows_the_observations(kokee_passes):
    ax = tplot.plot_skytrack(
        kokee_passes, KOKEE_PARK, start_marker=False, end_marker=False
    )
    seen = tell.state_to_observation(kokee_passes.pvt(), KOKEE_PARK).obs
    elevation = seen["elev"].to_value(u.deg)
    azimuth = seen["azim"].to_value(u.deg)
    above = elevation >= 10
    theta = np.concatenate([line.get_xdata()[1:-1] for line in _pass_lines(ax)])
    r = np.concatenate([line.get_ydata()[1:-1] for line in _pass_lines(ax)])
    np.testing.assert_allclose(r, 90 - elevation[above], atol=1e-9)
    np.testing.assert_allclose(np.degrees(theta) % 360, azimuth[above], atol=1e-9)
    # Seen looking up, as on a star chart: north is up and east is on the
    # left, so azimuth runs counterclockwise
    assert ax.get_theta_offset() == pytest.approx(np.pi / 2)
    assert ax.get_theta_direction() == 1
    center = ax.transData.transform((0, 0))
    north, east, west = (
        ax.transData.transform((np.radians(az), 45)) for az in (0, 90, 270)
    )
    assert north[1] > center[1]
    assert east[0] < center[0] < west[0]


def test_plot_skytrack_shades_markers_and_label(kokee_passes):
    ax = tplot.plot_skytrack(kokee_passes, KOKEE_PARK, color="red", label="leo2")
    lines = _pass_lines(ax)
    colors = [np.array(mcolors.to_rgb(line.get_color())) for line in lines]
    np.testing.assert_allclose(colors[-1], [1, 0, 0])
    assert colors[0][1] > colors[1][1] > colors[2][1]
    assert [line.get_label() for line in lines].count("leo2") == 1
    assert lines[-1].get_label() == "leo2"
    markers = [line.get_marker() for line in ax.lines]
    assert markers.count("o") == 3 and markers.count("s") == 3


def test_plot_skytrack_time_ticks(kokee_passes):
    ax = tplot.plot_skytrack(kokee_passes, KOKEE_PARK, time_ticks=1 * u.min)
    labels = [text.get_text() for text in ax.texts]
    minutes = [int(label.split()[0]) for label in labels]
    # Only times within the passes, every minute
    assert minutes == sorted(minutes)
    assert all(label.endswith(" min") for label in labels)
    seen = tell.state_to_observation(kokee_passes.pvt()[::2], KOKEE_PARK).obs
    above = np.flatnonzero(seen["elev"].to_value(u.deg) >= 10)
    assert set(above) <= set(minutes)


def test_plot_skytrack_radec_grid_puts_the_pole_north(kokee_passes):
    ax = tplot.plot_skytrack(kokee_passes, KOKEE_PARK, radec_grid=True)
    grid = [line for line in ax.lines if line.get_gid() == "radec-grid"]
    assert len(grid) == 12 + 5
    # Ochre and dashed, apart from the grey sky grid and the blue track
    for line in grid:
        assert mcolors.to_hex(line.get_color()) == "#b8860b"
        assert line.get_linestyle() == "--"
    # The RA lines end at the celestial pole, due north at an elevation of
    # about the latitude; GCRF's pole is a few tenths of a degree from
    # today's, by precession
    for line in grid[:12]:
        theta, r = line.get_xdata()[-1], line.get_ydata()[-1]
        assert abs(r - (90 - 22.13)) < 0.6
        assert abs((np.degrees(theta) + 180) % 360 - 180) < 1.5
    hours = [text.get_text() for text in ax.texts]
    assert set(hours) <= {f"{h}h" for h in range(0, 24, 2)}
    assert len(hours) > 0


def test_plot_skytrack_rejects_bad_input(kokee_passes):
    with pytest.raises(ValueError, match="never above"):
        tplot.plot_skytrack(
            kokee_passes,
            tell.Station(tell.lla(-80 * u.deg, 0 * u.deg, 0 * u.m), "Antarctica"),
        )
    _, ax = plt.subplots()
    with pytest.raises(ValueError, match="polar"):
        tplot.plot_skytrack(kokee_passes, KOKEE_PARK, ax=ax)


# --- plot_observations and plot_access -------------------------------------------


COLLEGE_PARK = tell.Station(
    tell.lla(38.99 * u.deg, -76.94 * u.deg, 50 * u.m), "College Park"
)
MCDONALD = tell.Station(
    tell.lla(30.6717 * u.deg, -104.0217 * u.deg, 2075 * u.m),
    "McDonald",
    minimum_elevation=20 * u.deg,
)


@pytest.fixture(scope="module")
def day_of_passes():
    """A day of leo1 every 30 s, with visibility events at three stations."""
    return tell.propagate(
        tell.sample_orbit("leo1").pvt(),
        np.arange(0, 86400, 30) * u.s,
        propagator="brouwer-lyddane",
        forceenv=tell.setgravity(5, 0),
        events={"visibility": [KOKEE_PARK, COLLEGE_PARK, MCDONALD]},
        output="pvt",
    )


def _access_of(source, station):
    from tellurion.plot.passes import _access, _observe

    states = source.pvt() if hasattr(source, "pvt") else source
    seconds = (states.time - states.time[0]).to_value(u.s)
    return np.array(
        _access(source, states, station, seconds, _observe(states, station, None))
    )


def test_access_from_events_matches_interpolation(day_of_passes):
    for station in (KOKEE_PARK, COLLEGE_PARK, MCDONALD):
        from_events = _access_of(day_of_passes, station)
        interpolated = _access_of(day_of_passes.pvt(), station)
        assert len(from_events) == len(interpolated) > 0
        np.testing.assert_allclose(from_events, interpolated, atol=3.0)
    # The events are the propagator's rise and set times
    events = day_of_passes.events["visibility"]["College Park"]
    start = day_of_passes.pvt().time[0]
    np.testing.assert_allclose(
        _access_of(day_of_passes, COLLEGE_PARK).ravel(),
        (events.time - start).to_value(u.s),
    )


def test_access_from_an_ephemeris_table_result(kokee_passes):
    table = tell.propagate(
        tell.sample_orbit("leo2").pvt(),
        np.arange(0, 290 * 60, 30) * u.s,
        propagator="brouwer-lyddane",
        forceenv=tell.setgravity(5, 0),
        events={"visibility": [KOKEE_PARK]},
    )
    assert hasattr(table.events["visibility"]["Kokee Park"], "colnames")
    np.testing.assert_allclose(
        _access_of(table, KOKEE_PARK), _access_of(kokee_passes, KOKEE_PARK)
    )


def test_access_cuts_a_pass_under_way_at_the_first_state(day_of_passes):
    states = day_of_passes.pvt()
    whole = _access_of(states, COLLEGE_PARK)
    rise, sets = whole[0]
    middle = int(
        np.searchsorted((states.time - states.time[0]).to_value(u.s), (rise + sets) / 2)
    )
    cut = _access_of(states[middle:], COLLEGE_PARK)
    assert cut[0][0] == 0
    offset = (states.time[middle] - states.time[0]).to_value(u.s)
    assert cut[0][1] == pytest.approx(sets - offset)


def test_plot_observations_follows_the_observations(day_of_passes):
    names = ("azim", "elev", "range", "rangerate")
    axes = tplot.plot_observations(day_of_passes, COLLEGE_PARK, names)
    assert len(axes) == 4
    seen = tell.state_to_observation(day_of_passes.pvt(), COLLEGE_PARK).obs
    for axis, name, unit in zip(
        axes[1:], names[1:], (u.deg, u.km, u.km / u.s), strict=True
    ):
        np.testing.assert_allclose(axis.lines[0].get_ydata(), seen[name].to_value(unit))
    # Azimuth breaks where it wraps from 360° to 0°, instead of joining them
    azimuth = axes[0].lines[0].get_ydata()
    assert np.isnan(azimuth).any()
    assert np.nanmax(np.abs(np.diff(azimuth))) < 180
    # Each pass is shaded on each axes
    passes = len(day_of_passes.events["visibility"]["College Park"]) // 2
    for axis in axes:
        assert len(axis.patches) == passes
    # The elevation axes marks the horizon and the minimum elevation
    levels = sorted(line.get_ydata()[0] for line in axes[1].lines[1:])
    assert levels == [0, 10]


def test_plot_observations_zooms_to_a_pass(day_of_passes):
    passes = _access_of(day_of_passes, COLLEGE_PARK)
    axes = tplot.plot_observations(day_of_passes, COLLEGE_PARK, pass_index=-1)
    rise, sets = passes[-1]
    margin = (sets - rise) / 5
    # A pass of minutes is labeled in minutes, not the day's hours
    assert axes[-1].get_xlabel().endswith("(min)")
    scale = 60
    np.testing.assert_allclose(
        axes[-1].get_xlim(), [(rise - margin) / scale, (sets + margin) / scale]
    )
    # Range is scaled to the pass: within a few thousand km, not the day's
    low, high = axes[1].get_ylim()
    assert high - low < 3000
    with pytest.raises(ValueError, match="out of range"):
        tplot.plot_observations(day_of_passes, COLLEGE_PARK, pass_index=len(passes))


def test_plot_observations_absolute_time_and_one_quantity(day_of_passes):
    ax = tplot.plot_observations(day_of_passes, KOKEE_PARK, "elev", time="absolute")
    assert not isinstance(ax, np.ndarray)
    assert ax.get_xlabel() == "Time (UTC)"
    start = mdates.date2num(day_of_passes.pvt().time[0].utc.datetime)
    assert ax.lines[0].get_xdata()[0] == pytest.approx(start)


def test_plot_observations_rejects_bad_input(day_of_passes):
    with pytest.raises(ValueError, match="unknown quantity 'doppler'"):
        tplot.plot_observations(day_of_passes, KOKEE_PARK, ("elev", "doppler"))
    with pytest.raises(ValueError, match="time must be"):
        tplot.plot_observations(day_of_passes, KOKEE_PARK, time="local")
    _, ax = plt.subplots()
    with pytest.raises(ValueError, match="1 axes for 2 quantities"):
        tplot.plot_observations(day_of_passes, KOKEE_PARK, ax=ax)


def test_plot_access_rows_bars_and_summary(day_of_passes):
    stations = [KOKEE_PARK, COLLEGE_PARK, MCDONALD]
    ax = tplot.plot_access(day_of_passes, stations)
    labels = [tick.get_text() for tick in ax.get_yticklabels()]
    # The first station is the top row
    assert [label.split("\n")[0] for label in labels] == [
        "McDonald",
        "College Park",
        "Kokee Park",
    ]
    bars = ax.collections  # in the stations' order
    _, unit = elapsed(day_of_passes.pvt().time)
    scale = (1 * unit).to_value(u.s)
    for station, bar, label in zip(stations, bars, labels[::-1], strict=True):
        passes = _access_of(day_of_passes, station)
        starts = [path.vertices[:, 0].min() for path in bar.get_paths()]
        np.testing.assert_allclose(starts, passes[:, 0] / scale)
        total = (passes[:, 1] - passes[:, 0]).sum() / 60
        count = len(passes)
        assert label.endswith(
            f"{count} pass{'' if count == 1 else 'es'}, {total:.1f} min"
        )
    # McDonald's 20° minimum gives it the fewest passes
    assert len(bars[2].get_paths()) < len(bars[1].get_paths())
    # Each station takes the next color
    colors = {mcolors.to_hex(bar.get_facecolor()[0]) for bar in bars}
    assert len(colors) == 3


def test_plot_access_options_and_errors(day_of_passes):
    ax = tplot.plot_access(
        day_of_passes.pvt(), KOKEE_PARK, time="absolute", summary=False, color="purple"
    )
    assert [t.get_text() for t in ax.get_yticklabels()] == ["Kokee Park"]
    assert mcolors.to_hex(ax.collections[0].get_facecolor()[0]) == "#800080"
    twin = tell.Station(tell.lla(0 * u.deg, 0 * u.deg, 0 * u.m), "Kokee Park")
    with pytest.raises(ValueError, match="unique"):
        tplot.plot_access(day_of_passes, [KOKEE_PARK, twin])
    with pytest.raises(ValueError, match="at least one station"):
        tplot.plot_access(day_of_passes, [])


# --- passes visible by eye -------------------------------------------------------


@pytest.fixture(scope="module")
def night_passes():
    """Ten hours of leo2: two of Kokee Park's passes are partly visible by eye."""
    never = tell.Station(
        tell.lla(38.99 * u.deg, -76.94 * u.deg, 50 * u.m), "Never", 89 * u.deg
    )
    result = tell.propagate(
        tell.sample_orbit("leo2").pvt(),
        np.arange(0, 601) * u.min,
        propagator="brouwer-lyddane",
        forceenv=tell.setgravity(5, 0),
        events={
            "visibility": {"stations": [KOKEE_PARK, never], "sample every": 10 * u.s},
            "visible by eye": [KOKEE_PARK, never],
        },
        output="pvt",
    )
    return result, never


def _by_eye_seconds(result):
    table = result.events["visible by eye"]["Kokee Park"]
    times = (table.time - result.pvt().time[0]).to_value(u.s)
    assert list(table.aux["Kokee Park visible by eye"]) == ["ny", "yn"] * 2
    return times.reshape(-1, 2)


def test_plot_skytrack_by_eye(night_passes):
    result, _ = night_passes
    plain = tplot.plot_skytrack(result, KOKEE_PARK)
    assert plain.get_legend() is None
    ax = tplot.plot_skytrack(result, KOKEE_PARK, by_eye=True)
    wide = [line for line in ax.lines if line.get_gid() == "by-eye"]
    thin = [line for line in _pass_lines(ax) if line.get_gid() != "by-eye"]
    assert len(wide) == 2
    assert len(thin) == len(_pass_lines(plain))
    assert wide[0].get_linewidth() == pytest.approx(3 * thin[0].get_linewidth())
    # Each in its own pass's shade
    assert [line.get_color() for line in wide] == [
        line.get_color() for line in thin[-2:]
    ]
    # Each begins and ends where the event does
    edges = result.events["visible by eye"]["Kokee Park"]
    seen = tell.state_to_observation(edges.position, KOKEE_PARK).obs
    ends = np.array([[line.get_ydata()[0], line.get_ydata()[-1]] for line in wide])
    np.testing.assert_allclose(
        ends.ravel(), 90 - seen["elev"].to_value(u.deg), atol=0.05
    )
    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert labels == ["Visible by eye", "In view only"]


def test_plot_access_by_eye(night_passes):
    result, never = night_passes
    ax = tplot.plot_access(result, [KOKEE_PARK, never], by_eye=True)
    pale, full, none_pale, none_full = ax.collections
    _, unit = elapsed(result.pvt().time)
    spans = _by_eye_seconds(result) / (1 * unit).to_value(u.s)
    starts = [path.vertices[:, 0].min() for path in full.get_paths()]
    stops = [path.vertices[:, 0].max() for path in full.get_paths()]
    np.testing.assert_allclose(starts, spans[:, 0])
    np.testing.assert_allclose(stops, spans[:, 1])
    assert pale.get_facecolor()[0][3] == pytest.approx(0.3)
    assert full.get_facecolor()[0][3] == 1
    np.testing.assert_allclose(pale.get_facecolor()[0][:3], full.get_facecolor()[0][:3])
    assert not none_pale.get_paths() and not none_full.get_paths()
    labels = [tick.get_text() for tick in ax.get_yticklabels()]
    total = np.diff(_by_eye_seconds(result)).sum() / 60
    assert labels[1].endswith(f"\n{total:.1f} min by eye")
    assert labels[0].endswith("\n0 s by eye")
    legend = [text.get_text() for text in ax.get_legend().get_texts()]
    assert legend == ["Visible by eye", "In view only"]


def test_by_eye_within_part_of_a_pass(night_passes):
    """Without a transition, the samples say whether it is visible."""
    from tellurion.plot._states import by_eye_intervals

    start, stop = _by_eye_seconds(night_passes[0])[1]
    for first, last, expected in (
        (start + 30, stop - 30, [(0, stop - start - 60)]),
        (start + 30, stop + 30, [(0, stop - start - 30)]),
        (stop + 5, stop + 60, []),
    ):
        part = tell.propagate(
            tell.sample_orbit("leo2").pvt(),
            [first, last] * u.s,
            include_init=False,
            propagator="brouwer-lyddane",
            forceenv=tell.setgravity(5, 0),
            events={"visible by eye": [KOKEE_PARK]},
        )
        states = part.pvt()
        seconds = (states.time - states.time[0]).to_value(u.s)
        spans = by_eye_intervals(part, states, KOKEE_PARK, seconds)
        assert len(spans) == len(expected)
        np.testing.assert_allclose(spans, expected, atol=1e-3)
    # In view by eye throughout, with no transition at all
    whole = tell.propagate(
        tell.propagate(
            tell.sample_orbit("leo2").pvt(),
            (start + 30) * u.s,
            propagator="brouwer-lyddane",
            forceenv=tell.setgravity(5, 0),
        ).final_state,
        [0, 60] * u.s,
        propagator="keplerian",
        events={"visible by eye": [KOKEE_PARK]},
    )
    assert whole.events["visible by eye"]["Kokee Park"] is None
    assert by_eye_intervals(whole, whole.pvt(), KOKEE_PARK, np.array([0.0, 60.0])) == [
        (0, 60)
    ]


def test_by_eye_needs_the_event(night_passes, kokee_passes):
    result, _ = night_passes
    for source in (kokee_passes, result.pvt()):
        with pytest.raises(ValueError, match="by_eye needs.*Kokee Park"):
            tplot.plot_skytrack(source, KOKEE_PARK, by_eye=True)
        with pytest.raises(ValueError, match="by_eye needs.*Kokee Park"):
            tplot.plot_access(source, KOKEE_PARK, by_eye=True)
    with pytest.raises(ValueError, match="by_eye needs.*McDonald"):
        tplot.plot_access(result, [KOKEE_PARK, MCDONALD], by_eye=True)


# --- animate_skytrack, animate_tracks and pass slowdown --------------------------


def test_frame_times_slow_down_in_passes():
    from tellurion.plot.animation import _frame_times

    seconds = np.arange(0, 1001.0)
    np.testing.assert_allclose(
        _frame_times(seconds, 11, [(400, 500)], 1), np.linspace(0, 1000, 11)
    )
    times = _frame_times(seconds, 101, [(400, 500)], 10)
    assert times[0] == 0 and times[-1] == 1000
    assert np.all(np.diff(times) > 0)
    # Play time: 900 s outside the pass and 10 times 100 s in it, so the pass
    # gets about 1000 / 1900 of the frames, ten times as densely
    inside = (times >= 400) & (times <= 500)
    assert inside.sum() == pytest.approx(100 * 1000 / 1900, abs=1.5)
    np.testing.assert_allclose(np.diff(times[inside]), 1900 / 100 / 10, rtol=1e-9)


def _sky_parts(ax):
    """A sky animation panel's marker and status text."""
    marker = [line for line in ax.lines if line.get_marker() == "o"][-1]
    status = [text for text in ax.texts if text.get_position() == (0.5, -0.1)][0]
    return marker, status


def test_animate_skytrack_follows_the_passes(kokee_passes):
    from tellurion.plot.animation import _frame_times
    from tellurion.plot.skytrack import _passes

    anim = tplot.animate_skytrack(kokee_passes, KOKEE_PARK, frames=200)
    ax = anim._fig.axes[0]
    assert ax.name == "polar"
    states = kokee_passes.pvt()
    seconds = (states.time - states.time[0]).to_value(u.s)
    seen = tell.state_to_observation(states, KOKEE_PARK).obs
    passes = _passes(
        seconds, seen["azim"].to_value(u.deg), seen["elev"].to_value(u.deg), 10.0
    )
    times = _frame_times(seconds, 200, [], 1)
    marker, status = _sky_parts(ax)
    for k, t in enumerate(times):
        anim._func(k)
        current = [p for p in passes if p[0][0] <= t <= p[0][-1]]
        x, y = marker.get_data()
        if current:
            s, a, e = current[0]
            np.testing.assert_allclose(
                [np.degrees(x[0]), y[0]],
                [np.interp(t, s, a), 90 - np.interp(t, s, e)],
                atol=1e-9,
            )
            assert status.get_text().startswith("In view: elevation")
        else:
            assert len(x) == 0
            later = [p for p in passes if p[0][0] > t]
            expected = "Rises in" if later else "No more passes"
            assert status.get_text().startswith(expected)


def test_animate_skytrack_slows_down_in_passes(kokee_passes):
    plain = tplot.animate_skytrack(kokee_passes, KOKEE_PARK, frames=120)
    slow = tplot.animate_skytrack(
        kokee_passes, KOKEE_PARK, frames=120, pass_slowdown=10
    )

    def in_view(anim):
        count = 0
        for k in range(120):
            artists = anim._func(k)
            if artists[-1].get_text().endswith("slowed 10×"):  # noqa: RUF001
                assert artists[-2].get_text().startswith("In view")
            count += _sky_parts(anim._fig.axes[0])[1].get_text().startswith("In view")
        return count

    assert in_view(slow) > 4 * in_view(plain)


def test_animate_tracks_panels_share_one_clock(day_of_passes):
    states = day_of_passes.pvt()
    evening = states[states.time >= states.time[0] + 18.75 * u.hour]
    anim = tplot.animate_tracks(
        evening,
        [COLLEGE_PARK, KOKEE_PARK],
        frames=60,
        pass_slowdown=10,
        map=False,
    )
    map_ax, *skies = anim._fig.axes
    assert [ax.name for ax in skies] == ["polar", "polar"]
    assert [ax.get_title() for ax in skies] == ["College Park", "Kokee Park"]
    track = tell.earth_fixed_to_geodetic(evening)
    seconds = (evening.time - evening.time[0]).to_value(u.s)
    from tellurion.plot.animation import _all_passes, _frame_times

    passes = _all_passes(evening, evening, seconds, [COLLEGE_PARK, KOKEE_PARK], None)
    times = _frame_times(
        seconds, 60, [p for found in passes.values() for p in found], 10
    )
    for k in range(60):
        *_, clock = anim._func(k)
        # The map's satellite is where the track is at the frame's time
        x, y = [line for line in map_ax.lines if line.get_marker() == "o"][
            -1
        ].get_data()
        assert y[0] == pytest.approx(
            np.interp(times[k], seconds, track["latitude"].to_value(u.deg))
        )
        # Each sky shows the satellite exactly when that station sees it
        for sky, station in zip(skies, (COLLEGE_PARK, KOKEE_PARK), strict=True):
            visible = any(a <= times[k] <= b for a, b in passes[station.name])
            assert len(_sky_parts(sky)[0].get_data()[0]) == int(visible)
        in_pass = any(a <= times[k] <= b for found in passes.values() for a, b in found)
        assert clock.get_text().endswith("slowed 10×") == in_pass  # noqa: RUF001
    # The track has the map's color in every panel
    color = map_ax.lines[0].get_color()
    for sky in skies:
        assert _sky_parts(sky)[0].get_color() == color


def test_animate_tracks_one_station_beside_the_map(kokee_passes):
    anim = tplot.animate_tracks(kokee_passes, KOKEE_PARK, frames=4, map=False)
    map_ax, sky = anim._fig.axes
    # Side by side: the sky is to the right of the map
    assert sky.get_position().x0 > map_ax.get_position().x0
    anim._func(3)
    html = tplot.player(anim)
    assert len(_player_frames(html)) == 4


def test_animate_tracks_station_without_passes(kokee_passes):
    anim = tplot.animate_tracks(
        kokee_passes,
        [KOKEE_PARK, COLLEGE_PARK],
        frames=3,
        radec_grid=True,
        map=False,
    )
    anim._func(1)
    assert _sky_parts(anim._fig.axes[2])[1].get_text() == "No pass in this span"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"pass_slowdown": 0.5}, "pass_slowdown"),
        ({"stations": []}, "at least one station"),
        ({"frames": 1}, "frames"),
    ],
)
def test_animate_tracks_rejects_bad_arguments(kokee_passes, kwargs, match):
    stations = kwargs.pop("stations", KOKEE_PARK)
    with pytest.raises(ValueError, match=match):
        tplot.animate_tracks(kokee_passes, stations, map=False, **kwargs)
    twin = tell.Station(tell.lla(0 * u.deg, 0 * u.deg, 0 * u.m), "Kokee Park")
    with pytest.raises(ValueError, match="unique"):
        tplot.animate_tracks(kokee_passes, [KOKEE_PARK, twin], map=False)


def test_animate_groundtrack_slows_down_for_stations(kokee_passes):
    anim = tplot.animate_groundtrack(
        kokee_passes,
        frames=60,
        stations=[KOKEE_PARK],
        pass_slowdown=10,
        map=False,
    )
    texts = [anim._func(k)[-1].get_text() for k in range(60)]
    assert sum(text.endswith("slowed 10×") for text in texts) > 15  # noqa: RUF001


def test_frame_times_skip_gaps():
    from tellurion.plot.animation import _frame_times, _gaps

    # States at 0, then every 10 s from 1000 s to 1100 s: a 1000 s gap
    seconds = np.r_[0.0, np.arange(1000, 1101, 10.0)]
    assert _gaps(seconds, None) == []
    assert _gaps(seconds, 1 * u.min) == [(0.0, 1000.0)]
    times = _frame_times(seconds, 11, [], 1, _gaps(seconds, 1 * u.min))
    # The gap gets no frames: after the first state, time jumps across it
    np.testing.assert_allclose(times, [0, *np.arange(1010, 1101, 10.0)])
    with pytest.raises(ValueError, match="no time to animate"):
        _frame_times(np.array([0.0, 1000.0]), 5, [], 1, [(0.0, 1000.0)])


def test_animate_skip_gaps_after_the_initial_state():
    late = tell.propagate(
        tell.sample_orbit("leo2").pvt(),
        np.arange(18.75 * 3600, 20 * 3600, 30) * u.s,
        propagator="brouwer-lyddane",
        forceenv=tell.setgravity(5, 0),
        output="pvt",
    )
    # The result begins with the initial state, 18.75 hours before the rest
    seconds = (late.pvt().time - late.pvt().time[0]).to_value(u.s)
    assert seconds[1] == pytest.approx(18.75 * 3600)
    anim = tplot.animate_tracks(
        late, COLLEGE_PARK, frames=20, skip_gaps=1 * u.hour, map=False
    )
    clocks = [anim._func(k)[-1].get_text() for k in range(20)]
    # Only the first frame is before the gap
    hours = [float(text.split()[0]) for text in clocks]
    assert hours[0] == 0 and all(h >= 18.75 for h in hours[1:])
    with pytest.raises(ValueError, match="skip_gaps"):
        tplot.animate_skytrack(late, COLLEGE_PARK, skip_gaps=-1 * u.s)


def _grid_hours(ax):
    """Where each RA hour label of a sky panel is, as (label, azimuth°)."""
    return {
        text.get_text(): round(np.degrees(text.get_position()[0]) % 360, 3)
        for text in ax.texts
        if text.get_text().endswith("h") and text.get_text()[:-1].isdigit()
    }


def test_animate_skytrack_redraws_a_stale_grid(day_of_passes):
    states = day_of_passes.pvt()
    evening = states[states.time >= states.time[0] + 18.75 * u.hour]
    anim = tplot.animate_skytrack(
        evening, KOKEE_PARK, frames=64, radec_grid=True
    )  # 315 minutes, 5 minutes a frame: a grid lasts two frames, then is stale
    ax = anim._fig.axes[0]

    def grid_lines():
        return [line for line in ax.lines if line.get_gid() == "radec-grid"]

    count = len(grid_lines())
    assert count == 17
    seen, redraws = None, 0
    for k in range(64):
        anim._func(k)
        # One grid at a time: the old one is removed when it is redrawn
        assert len(grid_lines()) == count
        hours = _grid_hours(ax)
        if seen is not None and hours != seen:
            redraws += 1
        seen = hours
    # A redraw every 10 minutes or so of the 315, not every frame
    assert 20 <= redraws <= 32

    # The hours turn with the sky: an hour later, a label is 15° on along
    # the equator, westward; compare one that is up at both times
    fixed = tplot.animate_skytrack(
        evening, KOKEE_PARK, frames=64, radec_grid=True, grid_refresh=None
    )
    first = _grid_hours(fixed._fig.axes[0])
    for k in range(64):
        fixed._func(k)
    assert _grid_hours(fixed._fig.axes[0]) == first


def test_animate_tracks_grid_refresh_option(kokee_passes):
    with pytest.raises(ValueError, match="grid_refresh"):
        tplot.animate_tracks(
            kokee_passes,
            KOKEE_PARK,
            radec_grid=True,
            grid_refresh=0 * u.s,
            map=False,
        )
    anim = tplot.animate_tracks(
        kokee_passes,
        KOKEE_PARK,
        frames=5,
        radec_grid=True,
        grid_refresh=1 * u.min,
        map=False,
    )
    sky = anim._fig.axes[1]
    before = _grid_hours(sky)
    anim._func(4)
    assert _grid_hours(sky) != before


def _body_markers(ax):
    """The Sun and Moon markers on a sky, by name."""
    names = [t.get_text() for t in ax.texts if t.get_gid() == "sky-bodies"]
    lines = [line for line in ax.lines if line.get_gid() == "sky-bodies"]
    assert len(names) == len(lines)
    return dict(zip(names, lines, strict=True))


def test_plot_skytrack_sun_and_moon(day_of_passes):
    from astropy.coordinates import AltAz, EarthLocation, get_body
    from astropy.time import Time
    from astropy.utils import iers

    # At 15:55 local time on New Year's Day, the Sun is low in the southwest
    # and the nearly full Moon is rising in the east
    when = day_of_passes.pvt().time[0] + 15 * u.hour
    ax = tplot.plot_skytrack(
        day_of_passes, COLLEGE_PARK, sun=True, moon=True, grid_time=when
    )
    markers = _body_markers(ax)
    assert set(markers) == {"Sun", "Moon"}
    # The markers leave the track its usual first color
    assert mcolors.to_hex(_pass_lines(ax)[-1].get_color()) == mcolors.to_hex("C0")
    assert mcolors.to_hex(markers["Sun"].get_markerfacecolor()) == "#f6c343"
    # Agree with Astropy's own ephemerides and Earth orientation to a few
    # hundredths of a degree, far finer than the markers
    location = EarthLocation(lat=38.99 * u.deg, lon=-76.94 * u.deg, height=50 * u.m)
    t = Time(when.utc.isot, scale="utc")
    with iers.conf.set_temp("auto_download", False):
        for name, line in markers.items():
            expected = get_body(name.lower(), t, location).transform_to(
                AltAz(obstime=t, location=location)
            )
            theta, r = line.get_xdata()[0], line.get_ydata()[0]
            assert 90 - r == pytest.approx(expected.alt.deg, abs=0.05)
            difference = (np.degrees(theta) - expected.az.deg + 180) % 360 - 180
            assert abs(difference) < 0.05
            assert 0 < expected.alt.deg < 30

    # In the small hours the Sun is down, so only the Moon is marked; and
    # neither is unless asked for
    night = tell.abstime("2026-01-01T07:00:00")
    ax = tplot.plot_skytrack(
        day_of_passes, COLLEGE_PARK, moon=True, sun=True, grid_time=night
    )
    assert set(_body_markers(ax)) == {"Moon"}
    ax = tplot.plot_skytrack(day_of_passes, COLLEGE_PARK, grid_time=night)
    assert _body_markers(ax) == {}


def test_animate_skytrack_moves_the_moon(day_of_passes):
    states = day_of_passes.pvt()
    evening = states[states.time >= states.time[0] + 18.75 * u.hour]
    anim = tplot.animate_skytrack(evening, COLLEGE_PARK, frames=64, sun=True, moon=True)
    ax = anim._fig.axes[0]
    positions = []
    for k in range(64):
        anim._func(k)
        markers = _body_markers(ax)
        # After sunset only the Moon is up, redrawn in place of the last
        assert set(markers) == {"Moon"}
        positions.append(
            (markers["Moon"].get_xdata()[0], markers["Moon"].get_ydata()[0])
        )
    # Redrawn every 10 minutes or so, not every frame, as the RA/Dec grid is
    moves = sum(a != b for a, b in itertools.pairwise(positions))
    assert 20 <= moves <= 32
    # Climbing the eastern sky through the evening
    assert positions[-1][1] < positions[0][1]


def _stars(ax):
    """The star dots on a sky, one collection, and the names drawn."""
    dots = [c for c in ax.collections if c.get_gid() == "sky-stars"]
    names = [t.get_text() for t in ax.texts if t.get_gid() == "sky-stars"]
    return dots, names


def test_bright_star_table():
    from tellurion.plot.skytrack import _bright_stars

    ra, dec, magnitude, names = _bright_stars()
    assert len(ra) == 517
    assert np.all(magnitude <= 4.0)
    assert np.all((ra >= 0) & (ra < 360)) and np.all(np.abs(dec) <= 90)
    assert names[np.argmin(magnitude)] == "Sirius"
    # Names with spaces are read whole
    assert "Rigil Kentaurus" in names
    # T CrB, a nova listed at its 1946 peak, is left out
    assert "T CrB" not in names and np.sum(magnitude <= 2) == 49


def test_plot_skytrack_stars(kokee_passes):
    from astropy.coordinates import AltAz, EarthLocation, SkyCoord
    from astropy.time import Time
    from astropy.utils import iers

    from tellurion.plot.skytrack import _bright_stars

    when = kokee_passes.pvt().time[0] + 10 * u.min
    ax = tplot.plot_skytrack(kokee_passes, KOKEE_PARK, stars=True, grid_time=when)
    (dots,), names = _stars(ax)
    # A January midnight in Hawaii: Orion is up, and the brightest stars up
    # are named
    assert {"Sirius", "Betelgeuse", "Rigel", "Procyon", "Canopus"} <= set(names)
    assert "Vega" not in names  # below the northern horizon
    # The dots agree with Astropy's altitude and azimuth for the stars'
    # ICRS directions, without refraction, to within aberration, about 20″
    ra, dec, magnitude, _ = _bright_stars()
    location = EarthLocation(lat=22.13 * u.deg, lon=-159.67 * u.deg, height=1170 * u.m)
    t = Time(when.utc.isot, scale="utc")
    with iers.conf.set_temp("auto_download", False):
        seen = SkyCoord(ra * u.deg, dec * u.deg).transform_to(
            AltAz(obstime=t, location=location, pressure=0)
        )
    expected = (magnitude <= 3) & (seen.alt.deg >= 0)
    theta, r = dots.get_offsets().T
    assert len(theta) == np.sum(expected)
    np.testing.assert_allclose(90 - r, seen.alt.deg[expected], atol=0.02)
    difference = (np.degrees(theta) - seen.az.deg[expected] + 180) % 360 - 180
    # Azimuth is ill-defined near the zenith: compare across the sky
    np.testing.assert_allclose(difference * np.cos(np.radians(90 - r)), 0, atol=0.02)
    # Brighter stars are bigger
    sizes = dots.get_sizes()
    assert sizes[np.argmin(magnitude[expected])] == sizes.max()

    # A magnitude limit draws fewer; the table goes to magnitude 4
    ax = tplot.plot_skytrack(kokee_passes, KOKEE_PARK, stars=2, grid_time=when)
    (fewer,), _ = _stars(ax)
    assert 0 < len(fewer.get_offsets()) < len(theta)
    with pytest.raises(ValueError, match="magnitude 4"):
        tplot.plot_skytrack(kokee_passes, KOKEE_PARK, stars=5)
    with pytest.raises(TypeError, match="stars"):
        tplot.plot_skytrack(kokee_passes, KOKEE_PARK, stars="bright")
    ax = tplot.plot_skytrack(kokee_passes, KOKEE_PARK)
    assert _stars(ax) == ([], [])


def test_animate_skytrack_turns_the_stars(day_of_passes):
    states = day_of_passes.pvt()
    evening = states[states.time >= states.time[0] + 18.75 * u.hour]
    anim = tplot.animate_skytrack(evening, KOKEE_PARK, frames=64, stars=True)
    ax = anim._fig.axes[0]
    anim._func(0)
    (dots,), _ = _stars(ax)
    first = np.array(dots.get_offsets())
    for k in range(1, 64):
        anim._func(k)
        # One set of stars at a time, replaced when redrawn
        assert len(_stars(ax)[0]) == 1
    # The sky turns: five hours on, the stars have moved
    (dots,), _ = _stars(ax)
    last = np.array(dots.get_offsets())
    assert first.shape != last.shape or not np.allclose(first, last)


def _constellation_line(ax):
    """The constellation figures on a sky: one line, gaps between figures."""
    return [line for line in ax.lines if line.get_gid() == "sky-constellations"]


def test_constellation_table():
    from tellurion.plot.skytrack import (
        _bright_stars,
        _constellation_lines,
        _great_circle,
    )

    lines = _constellation_lines()
    assert len(lines) == 150
    # The figures join stars: Betelgeuse and Rigel are corners of Orion's
    ra, dec, _, names = _bright_stars()
    corners = np.radians(np.concatenate([np.column_stack(line) for line in lines]))

    def unit(ra, dec):
        return np.column_stack(
            [np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]
        )

    figure_points = unit(corners[:, 0], corners[:, 1])
    for name in ("Betelgeuse", "Rigel", "Sirius", "Polaris"):
        star = unit(np.radians(ra[names == name]), np.radians(dec[names == name]))
        separation = np.degrees(np.arccos(np.clip(figure_points @ star[0], -1, 1)))
        assert separation.min() < 0.01

    # Filled in along the great circle, at most 2° apart: from the equator
    # over the pole, the path keeps to one meridian plane
    fill_ra, fill_dec = _great_circle(np.array([10.0, 190.0]), np.array([0.0, 60.0]))
    assert fill_ra[0] == pytest.approx(10) and fill_dec[0] == pytest.approx(0)
    assert fill_ra[-1] == pytest.approx(190) and fill_dec[-1] == pytest.approx(60)
    assert set(np.round(fill_ra[fill_dec < 89.9]) % 180) == {10}
    assert len(fill_ra) - 1 == int(np.ceil(120 / 2))


def test_plot_skytrack_constellations(kokee_passes):
    when = kokee_passes.pvt().time[0] + 10 * u.min
    ax = tplot.plot_skytrack(
        kokee_passes, KOKEE_PARK, stars=True, constellations=True, grid_time=when
    )
    (figures,) = _constellation_line(ax)
    assert mcolors.to_hex(figures.get_color()) == "#8796b0"
    theta, r = figures.get_xdata(), figures.get_ydata()
    shown = ~np.isnan(r)
    # Only the sky above the horizon, and there is plenty of it
    assert np.all(r[shown] <= 90) and shown.sum() > 1000
    assert np.isnan(r).sum() > 150  # gaps between figures, and below the horizon
    # Under the stars, and lined up with them: Betelgeuse's dot is on Orion
    (dots,), names = _stars(ax)
    assert figures.get_zorder() < dots.get_zorder()
    labels = {t.get_text(): t.xy for t in ax.texts if t.get_gid() == "sky-stars"}
    star = np.array(labels["Betelgeuse"])
    x = np.column_stack([r * np.cos(theta), r * np.sin(theta)])[shown]
    at = np.array([star[1] * np.cos(star[0]), star[1] * np.sin(star[0])])
    assert np.min(np.hypot(*(x - at).T)) < 0.01

    ax = tplot.plot_skytrack(kokee_passes, KOKEE_PARK, stars=True, grid_time=when)
    assert _constellation_line(ax) == []


def test_animate_tracks_turns_the_constellations(kokee_passes):
    anim = tplot.animate_tracks(
        kokee_passes,
        KOKEE_PARK,
        frames=5,
        constellations=True,
        grid_refresh=1 * u.min,
        map=False,
    )
    sky = anim._fig.axes[1]
    (before,) = _constellation_line(sky)
    first = np.array(before.get_ydata())
    anim._func(4)
    (after,) = _constellation_line(sky)
    assert after is not before
    assert not np.array_equal(first, after.get_ydata(), equal_nan=True)


def test_plot_groundtrack_cartopy_keyword_is_deprecated(leo_result):
    # cartopy= was map='s name in 0.2.1, and still works, with a warning
    with pytest.warns(DeprecationWarning, match="use map= instead"):
        ax = tplot.plot_groundtrack(leo_result, cartopy=False)
    assert ax.name == "rectilinear"
    with (
        pytest.warns(DeprecationWarning, match="use map= instead"),
        pytest.raises(TypeError, match="map= only"),
    ):
        tplot.plot_groundtrack(leo_result, map=True, cartopy=False)


def _trace(fig, name):
    (trace,) = [t for t in fig.data if t.name == name]
    return trace


def _xyz(trace):
    return np.column_stack([trace.x, trace.y, trace.z]).astype(float)


def test_plot_orbit3d_inertial(leo_result):
    pytest.importorskip("plotly")
    fig = tplot.plot_orbit3d(leo_result, coastlines=False, name="leo1")
    assert [t.name for t in fig.data] == [
        "Earth",
        "Earth grid",
        "leo1",
        "leo1 start",
        "leo1 end",
    ]
    # The orbit is the states in their own frame, EME2000, in kilometers
    states = leo_result.pvt()
    assert states.frame.axes == "EME2000"
    own = states.position_vector.to_value(u.km)
    np.testing.assert_allclose(_xyz(_trace(fig, "leo1")), own, atol=1e-9)
    np.testing.assert_allclose(_xyz(_trace(fig, "leo1 end"))[0], own[-1])
    assert fig.layout.scene.aspectmode == "data"
    assert fig.layout.scene.xaxis.title.text == f"x, {states.frame.axes} (km)"

    # The Earth is turned as it stands at the first state: the prime
    # meridian's equator crossing is at the Earth rotation angle from the
    # GCRF's x axis, as Astropy computes it, to within the equinox and CIO
    # offsets and polar motion, well under a tenth of a degree
    from astropy.time import Time

    # The grid is five parallels of 181 points, then twelve meridians of 91
    # from 180° W, each followed by a gap; the seventh meridian is the
    # prime meridian, and its middle point is on the equator
    grid = _xyz(_trace(fig, "Earth grid"))
    prime = grid[5 * 182 + 6 * 92 + 45]
    assert np.linalg.norm(prime) == pytest.approx(6378.1366 * 1.002, rel=1e-6)
    t0 = Time(leo_result.pvt().time[0].utc.isot, scale="utc")
    era = t0.earth_rotation_angle("tio").deg
    angle = np.degrees(np.arctan2(prime[1], prime[0]))
    assert abs((angle - era + 180) % 360 - 180) < 0.1


def test_plot_orbit3d_earth_fixed_and_combined(leo_result):
    pytest.importorskip("plotly")
    fig = tplot.plot_orbit3d(leo_result, frame="earth-fixed", coastlines=False)
    itrf = leo_result.pvt().transform_to(
        tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)
    )
    np.testing.assert_allclose(
        _xyz(_trace(fig, "orbit")), itrf.position_vector.to_value(u.km), atol=1e-6
    )
    assert fig.layout.scene.xaxis.title.text == f"x, {itrf.frame.axes} (km)"
    # Earth-fixed, the grid isn't turned: the prime meridian is on +x
    grid = _xyz(_trace(fig, "Earth grid"))
    assert np.nanmax(grid[:, 0]) == pytest.approx(6378.1366 * 1.002, rel=1e-6)
    # Blue on a plain Earth, and the filled maps' purple on a filled one
    expected = "#7b3294" if importlib.util.find_spec("cartopy") else "#1f77b4"
    assert _trace(fig, "orbit").line.color == expected

    # A second orbit joins the figure, in its own color, under one Earth
    states = leo_result.pvt()
    later = states[states.time >= states.time[0] + 1 * u.hour]
    same = tplot.plot_orbit3d(
        later, fig=fig, frame="earth-fixed", name="later", end_marker=False
    )
    assert same is fig
    assert [t.name for t in fig.data].count("Earth") == 1
    assert _trace(fig, "later").line.color != _trace(fig, "orbit").line.color
    assert "later end" not in [t.name for t in fig.data]


def test_plot_orbit3d_options(leo_result):
    pytest.importorskip("plotly")
    fig = tplot.plot_orbit3d(
        leo_result, earth=False, start_marker=False, end_marker=False
    )
    assert [t.name for t in fig.data] == ["orbit"]
    with pytest.raises(ValueError, match="earth-fixed"):
        tplot.plot_orbit3d(leo_result, frame="ITRF")


def test_plot_orbit3d_coastlines(leo_result):
    pytest.importorskip("plotly")
    pytest.importorskip("cartopy")
    fig = tplot.plot_orbit3d(leo_result, frame="earth-fixed", coastlines=True)
    coast = _xyz(_trace(fig, "coastlines"))
    shown = coast[np.all(np.isfinite(coast), axis=1)]
    # On the Earth's surface, between the polar and equatorial radii
    radius = np.linalg.norm(shown, axis=1) / 1.002
    assert np.all((radius > 6356.7) & (radius < 6378.2))
    assert len(shown) > 1000


def test_plot_orbit3d_frames(leo_result):
    pytest.importorskip("plotly")
    states = leo_result.pvt()
    gcrf = tell.FrameDescriptor("Earth", "GCRF")
    in_gcrf = states.transform_to(gcrf)
    # States in the GCRF are drawn in it; the Earth turns with the frame,
    # so the drawing differs from EME2000's by the frame bias, a few
    # thousandths of a degree
    fig = tplot.plot_orbit3d(in_gcrf, coastlines=False)
    assert fig.layout.scene.xaxis.title.text == f"x, {in_gcrf.frame.axes} (km)"
    eme = tplot.plot_orbit3d(states, coastlines=False)
    a, b = _xyz(_trace(fig, "Earth grid")), _xyz(_trace(eme, "Earth grid"))
    shown = np.all(np.isfinite(a), axis=1)
    cos = np.sum(a[shown] * b[shown], axis=1) / (
        np.linalg.norm(a[shown], axis=1) * np.linalg.norm(b[shown], axis=1)
    )
    bias = np.degrees(np.arccos(np.clip(cos, -1, 1))).max()
    assert 0 < bias < 0.01

    # An orbit added to the EME2000 figure is drawn in EME2000, whatever its
    # own frame; and an Earth-fixed orbit can't join an inertial figure
    tplot.plot_orbit3d(in_gcrf, fig=eme, name="from GCRF")
    np.testing.assert_allclose(
        _xyz(_trace(eme, "from GCRF")), states.position_vector.to_value(u.km), atol=1e-6
    )
    with pytest.raises(ValueError, match="frame='inertial'"):
        tplot.plot_orbit3d(states, fig=eme, frame="earth-fixed")

    # States in a frame not centered on the Earth are drawn in the GCRF
    moon = states.transform_to(tell.FrameDescriptor("Moon", "ICRF"))
    fig = tplot.plot_orbit3d(moon, coastlines=False)
    assert fig.layout.scene.xaxis.title.text == f"x, {in_gcrf.frame.axes} (km)"
    np.testing.assert_allclose(
        _xyz(_trace(fig, "orbit")), in_gcrf.position_vector.to_value(u.km), atol=1e-3
    )


def test_plot_orbit3d_land_and_water(leo_result):
    pytest.importorskip("plotly")
    pytest.importorskip("cartopy")
    fig = tplot.plot_orbit3d(leo_result, frame="earth-fixed", coastlines=False)
    earth = _trace(fig, "Earth")
    # The filled ground-track maps' colors, tan land and pale blue water,
    # and their purple track
    assert [c[1] for c in earth.colorscale] == ["#e3eef7"] * 2 + ["#efe6d2"] * 2
    assert _trace(fig, "orbit").line.color == "#7b3294"
    # The grid has a point every degree, longitude by latitude
    on_land = np.asarray(earth.surfacecolor)
    assert on_land.shape == (361, 181)

    def at(lat, lon):
        return on_land[lon + 180, lat + 90]

    assert at(0, 20) == 1  # central Africa
    assert at(40, -100) == 1  # Kansas
    assert at(0, -150) == 0  # the Pacific
    assert at(-40, 80) == 0  # the Indian Ocean
    # Land is about 29% of the Earth's surface; weight the points by area
    weight = np.cos(np.radians(np.arange(-90, 91)))[None, :]
    share = np.sum(on_land * weight) / np.sum(np.ones_like(on_land) * weight)
    assert 0.26 < share < 0.32

    # Unfilled, the Earth is all water blue, and the orbit is blue
    plain = tplot.plot_orbit3d(leo_result, land=None, coastlines=False)
    assert not np.any(plain.data[0].surfacecolor)
    assert _trace(plain, "orbit").line.color == "#1f77b4"


def test_plot_orbit3d_turns_the_earth_by_one_rotation(leo_result):
    # Turning the Earth by one rotation, from three axes, places points as
    # the full frame transformation does
    from tellurion.plot.orbit3d import _ITRF, _rotation, _to_frame

    states = leo_result.pvt()
    time = states.time[0]
    points = np.array([[6378.0, 0, 0], [0, 6378.0, 0], [1000.0, -4000, 4500]])
    rotation = _rotation(time, states.frame)
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    direct = (
        (tell.pvtcart(points * u.km, time + np.zeros(3) * u.s, frame=_ITRF))
        .transform_to(states.frame)
        .position_vector.to_value(u.km)
    )
    np.testing.assert_allclose(_to_frame(points, rotation), direct, atol=1e-6)


def _frames(fig):
    return {f.name: f for f in fig.frames}


def test_animate_orbit3d_flies_the_orbit(leo_result):
    pytest.importorskip("plotly")
    states = leo_result.pvt()
    fig = tplot.animate_orbit3d(
        leo_result, frame="earth-fixed", frames=10, coastlines=False, name="leo1"
    )
    frames = _frames(fig)
    # Earth-fixed, the Earth stands still: no key frames to turn it
    assert sorted(frames, key=int) == [str(k) for k in range(10)]
    assert all(f.baseframe is None for f in fig.frames)
    # Play and Pause, and a slider step for each frame
    (menu,) = fig.layout.updatemenus
    assert [b.label for b in menu.buttons] == ["Play", "Pause"]
    assert len(fig.layout.sliders[0].steps) == 10
    # The marker is where the satellite is at each frame, here on a state,
    # and the flown orbit ends there
    itrf = states.transform_to(
        tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)
    ).position_vector.to_value(u.km)
    seconds = (states.time - states.time[0]).to_value(u.s)
    times = np.linspace(seconds[0], seconds[-1], 10)
    for k in (0, 4, 9):
        trail, marker = frames[str(k)].data
        expected = [np.interp(times[k], seconds, itrf[:, j]) for j in range(3)]
        np.testing.assert_allclose([marker.x[0], marker.y[0], marker.z[0]], expected)
        np.testing.assert_allclose([trail.x[-1], trail.y[-1], trail.z[-1]], expected)
    # The clock, elapsed by default
    assert frames["9"].layout.annotations[0].text == "4.5 h"
    assert fig.layout.annotations[0].text == "0.0 h"


def test_animate_orbit3d_turns_the_earth(leo_result):
    pytest.importorskip("plotly")
    from tellurion.plot.orbit3d import _rotation

    states = leo_result.pvt()
    fig = tplot.animate_orbit3d(leo_result, frames=28, coastlines=False)
    frames = _frames(fig)
    keys = [f for f in fig.frames if f.name.startswith("earth")]
    # 270 minutes, 10 minutes a frame: the Earth turns about every other
    # frame, once it is more than 10 minutes out of date
    assert 12 <= len(keys) <= 15
    seconds = (states.time - states.time[0]).to_value(u.s)
    times = np.linspace(seconds[0], seconds[-1], 28)
    for k in range(28):
        frame = frames[str(k)]
        base = frames[frame.baseframe]
        # The key frame's Earth is turned as it stands within 10 minutes of
        # this frame: within 2.5° of the right place
        surface = base.data[0]
        equator = np.shape(surface.x)[1] // 2
        point = np.array(
            [surface.x[0][equator], surface.y[0][equator], surface.z[0][equator]]
        )
        turned = _rotation(states.time[0] + times[k] * u.s, states.frame)
        # Undo the frame's own turn: the point goes back to where it is on
        # the Earth if the key frame is up to date
        back = turned.T @ point
        angle = np.degrees(np.arctan2(back[1], back[0]))
        start = _rotation(states.time[0], states.frame).T @ np.array(
            [
                fig.data[0].x[0][equator],
                fig.data[0].y[0][equator],
                fig.data[0].z[0][equator],
            ]
        )
        expected = np.degrees(np.arctan2(start[1], start[0]))
        assert abs((angle - expected + 180) % 360 - 180) <= 2.6

    fixed = tplot.animate_orbit3d(
        leo_result, frames=10, coastlines=False, earth_refresh=None
    )
    assert not [f for f in fixed.frames if f.name.startswith("earth")]
    with pytest.raises(ValueError, match="grid_refresh"):
        tplot.animate_orbit3d(leo_result, earth_refresh=0 * u.s)


# --- The .plot accessor ----------------------------------------------------------


def test_plot_accessor_covers_every_plot(leo_result, monkeypatch):
    from tellurion.core.plotaccess import _PLOTS, PlotAccessor

    # Every plot in tellurion.plot has a method, named without plot_
    plots = {
        name.removeprefix("plot_")
        for name in tplot.__all__
        if name.startswith(("plot_", "animate_"))
    }
    assert plots == set(_PLOTS)
    assert all(callable(getattr(PlotAccessor, name)) for name in _PLOTS)

    # Each method passes the states first, then every argument unchanged,
    # and returns what the function returns
    for name in _PLOTS:
        function = name if name.startswith("animate_") else f"plot_{name}"
        calls = []
        monkeypatch.setattr(
            tplot, function, lambda *a, **k: calls.append((a, k)) or "drawn"
        )
        for source in (leo_result, leo_result.pvt()):
            assert getattr(source.plot, name)("x", key=1) == "drawn"
            assert calls[-1] == ((source, "x"), {"key": 1})


def test_plot_accessor_draws(leo_result):
    ax = leo_result.plot.groundtrack(map=False)
    assert len(ax.lines) > 0
    axes = leo_result.pvt().plot.elements(["sma", "ecc"])
    assert len(axes) == 2
    assert "groundtrack" in dir(leo_result.plot)
    assert repr(leo_result.plot).startswith("<plots of PropagationResult: elements,")


def test_plot_accessor_imports_matplotlib_only_to_plot():
    code = (
        "import sys, numpy as np, astropy.units as u, tellurion as tell\n"
        "states = tell.pvtcart(np.ones((3, 6)) * [7000, 0, 0, 0, 7.5, 0],\n"
        "    tell.abstime('2026-01-01') + np.arange(3) * u.min,\n"
        "    frame=tell.FrameDescriptor('Earth', 'GCRF'))\n"
        "states.plot\n"
        "print('matplotlib' in sys.modules)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip().splitlines()[-1] == "False"
