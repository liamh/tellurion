"""Open saved Cesium viewer pages in a browser and check the viewer works.

Skipped unless run with ``pytest -m browser``. They need Playwright and its
Firefox (``python -m pip install playwright`` and ``python -m playwright
install firefox``) and network access, to download CesiumJS from jsDelivr;
each page takes up to a minute to load, with WebGL in software.
"""

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell

pytest.importorskip("czml3")
pytest.importorskip("anywidget")
playwright = pytest.importorskip("playwright.sync_api")

import tellurion.viz as viz  # noqa: E402

pytestmark = [pytest.mark.browser, pytest.mark.slow]

# Loading CesiumJS and drawing the first globe in software takes about 40 s
LOAD_TIMEOUT_MS = 180_000

KOKEE = tell.Station(tell.lla(22.13 * u.deg, -159.67 * u.deg, 1170 * u.m), "Kokee Park")


@pytest.fixture(scope="module")
def viewer():
    """leo2 with eclipse colors, a station with its elevation mask and line of
    sight, and the ground track."""
    result = tell.propagate(
        tell.pvt(tell.sample_orbit("leo2")),
        np.arange(0, 200) * u.min,
        events={"eclipse": [True, True], "visibility": [KOKEE]},
        output="pvt",
    )
    return viz.show(
        result, name="leo2", stations=[KOKEE], ground_track=True, elevation_mask=True
    )


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as driver:
        browser = driver.firefox.launch(headless=True)
        yield browser
        browser.close()


def _open(browser, path):
    """Open a page from disk and wait for the viewer; return it and the
    problems the browser reported."""
    page = browser.new_page()
    problems = []
    page.on("pageerror", lambda error: problems.append(f"page error: {error}"))
    page.on(
        "console",
        lambda message: message.type == "error" and problems.append(message.text),
    )
    page.goto(path.as_uri())
    return page, problems


def _wait(frame):
    """Wait for the viewer in a page or frame to show its CZML and globe."""
    viewer = frame.wait_for_selector(
        ".tellurion-cesium[data-entities], .tellurion-cesium[data-error]",
        timeout=LOAD_TIMEOUT_MS,
    )
    assert viewer.get_attribute("data-error") is None, viewer.get_attribute(
        "data-error"
    )
    frame.wait_for_selector(
        ".tellurion-cesium[data-globe=loaded]", timeout=LOAD_TIMEOUT_MS
    )
    return viewer


ADVANCE = """seconds => {
  const viewer = document.querySelector(".tellurion-cesium").cesiumViewer;
  const satellite = viewer.dataSources.get(0).entities.getById("leo2");
  const before = viewer.clock.currentTime.clone();
  const start = satellite.position.getValue(before);
  viewer.clock.currentTime = Cesium.JulianDate.addSeconds(
    before, seconds, new Cesium.JulianDate());
  const end = satellite.position.getValue(viewer.clock.currentTime);
  return {
    moved: Cesium.Cartesian3.distance(start, end),
    time: Cesium.JulianDate.toIso8601(viewer.clock.currentTime, 3),
  };
}"""


def test_saved_page(browser, viewer, tmp_path):
    path = tmp_path / "leo2.html"
    viewer.save_html(path)
    page, problems = _open(browser, path)
    element = _wait(page)

    # Every packet but the document is an entity
    assert int(element.get_attribute("data-entities")) == len(viewer.czml) - 1
    assert element.get_attribute("data-camera") == "inertial"

    # A minute later the satellite has moved about 7.6 km/s * 60 s, and the
    # viewer reports the new time
    advanced = page.evaluate(ADVANCE, 60)
    assert 400e3 < advanced["moved"] < 500e3
    page.wait_for_function(
        "time => document.querySelector('.tellurion-cesium').dataset.time === time",
        arg=advanced["time"],
        timeout=10_000,
    )
    assert problems == []
    page.close()


def test_static_view_in_a_frame(browser, viewer, tmp_path):
    # The frame a notebook shows where no kernel runs the widget, in a page
    # opened from disk: an opaque origin, where workers start from data: URLs
    data, _ = viewer._repr_mimebundle_()
    path = tmp_path / "frame.html"
    path.write_text(
        f"<!DOCTYPE html><html><body>{data['text/html']}</body></html>",
        encoding="utf-8",
    )
    page, problems = _open(browser, path)
    frame = page.frame_locator("iframe")
    element = frame.locator(".tellurion-cesium[data-globe=loaded]")
    element.wait_for(timeout=LOAD_TIMEOUT_MS)
    assert int(element.get_attribute("data-entities")) == len(viewer.czml) - 1
    assert problems == []
    page.close()
