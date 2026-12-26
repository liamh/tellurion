"""Tests for tellurion.plot (#32), with Matplotlib's Agg backend (conftest.py)."""

import itertools
import subprocess
import sys
import warnings

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell

matplotlib = pytest.importorskip("matplotlib")
import matplotlib.pyplot as plt  # noqa: E402

import tellurion.plot as tplot  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def leo_result():
    """Three revolutions of an inclined circular orbit, sampled every minute."""
    initial = tell.pvt(tell.sample_orbit("leo1"))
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
    state = tell.pvt(tell.sample_orbit("leo1"))
    with pytest.raises(ValueError, match="single state"):
        tplot.plot_elements(state, "sma")


def test_plot_rejects_callback_results():
    initial = tell.pvt(tell.sample_orbit("leo1"))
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
    ax = tplot.plot_groundtrack(leo_result, cartopy=False)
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
        cartopy=False,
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
        tell.pvt(tell.sample_orbit("leo2")),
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
        leo_result, cartopy=False, stations=[COLLEGE_PARK, svalbard], visibility=True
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
        tplot.plot_groundtrack(leo_result, cartopy=True)


# --- time ticks and revolutions ----------------------------------------------


def _track_lines(ax):
    return [line for line in ax.lines if line.get_marker() in ("None", "", None)]


def test_plot_groundtrack_time_ticks_elapsed(leo_result):
    ax = tplot.plot_groundtrack(leo_result, cartopy=False, time_ticks=30 * u.min)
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
    ax = tplot.plot_groundtrack(leo_result, cartopy=False, time_ticks=1 * u.hour)
    assert [text.get_text() for text in ax.texts] == ["1 h", "2 h", "3 h", "4 h"]

    ax = tplot.plot_groundtrack(
        leo_result, cartopy=False, time_ticks=1 * u.hour, time_labels="absolute"
    )
    times = leo_result.pvt().time[60::60].utc
    expected = [times[0].strftime("%Y-%m-%d %H:%M UTC")]
    expected += [t.strftime("%H:%M") for t in times[1:]]
    assert [text.get_text() for text in ax.texts] == expected

    ax = tplot.plot_groundtrack(
        leo_result, cartopy=False, time_ticks=1 * u.hour, time_labels=None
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
        leo_result, cartopy=False, revolutions=True, color="red", label="leo1"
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
    ax = tplot.plot_groundtrack(leo_result, cartopy=False, revolutions=True)
    lines = _track_lines(ax)
    for before, after in itertools.pairwise(lines):
        end = [v[np.isfinite(v)][-1] for v in before.get_data()]
        start = [v[np.isfinite(v)][0] for v in after.get_data()]
        np.testing.assert_allclose(end, start)
    # Without revolutions, the track is one line in one color
    ax = tplot.plot_groundtrack(leo_result, cartopy=False)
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
        tplot.plot_groundtrack(leo_result, cartopy=False, **kwargs)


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
