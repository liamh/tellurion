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


CAMERA = """seconds => {
  const viewer = document.querySelector(".tellurion-cesium").cesiumViewer;
  const camera = viewer.camera;
  const inIcrf = () => {
    const toIcrf = Cesium.Matrix3.transpose(
      Cesium.Transforms.computeIcrfToFixedMatrix(viewer.clock.currentTime),
      new Cesium.Matrix3());
    const at = new Cesium.Cartesian3();
    return Cesium.Matrix3.multiplyByVector(toIcrf, camera.positionWC, at);
  };
  const free = Cesium.Matrix4.equals(camera.transform, Cesium.Matrix4.IDENTITY);
  const icrf = inIcrf(), fixed = camera.positionWC.clone();
  viewer.clock.currentTime = Cesium.JulianDate.addSeconds(
    viewer.clock.currentTime, seconds, new Cesium.JulianDate());
  viewer.scene.render(viewer.clock.currentTime);
  return {
    free: free && Cesium.Matrix4.equals(camera.transform, Cesium.Matrix4.IDENTITY),
    icrf: Cesium.Cartesian3.distance(icrf, inIcrf()),
    fixed: Cesium.Cartesian3.distance(fixed, camera.positionWC),
  };
}"""


def test_camera_modes(browser, viewer, tmp_path):
    # Inertial: still among the stars as the clock runs, and free, not
    # anchored to the Earth's center, so the controls can tilt and pan
    path = tmp_path / "leo2.html"
    viewer.save_html(path)
    page, problems = _open(browser, path)
    _wait(page)
    inertial = page.evaluate(CAMERA, 600)
    assert inertial["free"]
    assert inertial["icrf"] < 1.0
    assert inertial["fixed"] > 1e5  # the Earth turned under it
    # Earth-fixed: turns with the Earth
    page.click(".tellurion-cesium-camera")
    page.wait_for_selector(".tellurion-cesium[data-camera=fixed]")
    fixed = page.evaluate(CAMERA, 600)
    assert fixed["free"]
    assert fixed["fixed"] < 1.0
    assert problems == []
    page.close()


def test_keeps_time(browser, viewer, tmp_path):
    # The page opens at the view's time, not the CZML's start, and keeps it
    # when the CZML changes, as viewer.clear() and viewer.add() change it;
    # the clock passes through the CZML's start while it loads, and that
    # mustn't be reported back over the time
    start = viewer.time
    viewer.goto(tell.abstime(start) + 50 * u.min)
    try:
        time = viewer.time
        path = tmp_path / "later.html"
        viewer.save_html(path)
    finally:
        viewer.time = start
    # Reach the page's stand-in model, to change the CZML as Python would
    call = "render({ model, el: document"
    page_text = path.read_text(encoding="utf-8")
    assert page_text.count(call) == 1
    path.write_text(
        page_text.replace(call, "window.model = model; " + call), encoding="utf-8"
    )
    page, problems = _open(browser, path)
    element = _wait(page)
    clock = (
        "() => Cesium.JulianDate.toIso8601("
        "document.querySelector('.tellurion-cesium').cesiumViewer.clock.currentTime, 3)"
    )
    assert page.evaluate(clock) == time
    assert element.get_attribute("data-time") == time
    # Slowed down, as from the dial, it stays slow
    page.evaluate(
        "() => { document.querySelector('.tellurion-cesium')"
        ".cesiumViewer.clock.multiplier = 7; }"
    )
    page.evaluate(
        "czml => { const c = window.model.get('czml');"
        " window.model.set('czml', []); window.model.set('czml', c.slice(0, -1)); }"
    )
    page.wait_for_function(
        "n => document.querySelector('.tellurion-cesium').dataset.entities == n",
        arg=str(len(viewer.czml) - 2),
        timeout=30_000,
    )
    page.wait_for_timeout(1000)
    assert page.evaluate(clock) == time
    assert page.evaluate("window.model.get('time')") == time
    speed = "document.querySelector('.tellurion-cesium').cesiumViewer.clock.multiplier"
    assert page.evaluate(speed) == 7
    # A time Python sets while the CZML loads, as viewer.goto() after
    # viewer.add() does, wins over the time the view had before
    later = viz.widget._millisecond(tell.abstime(time) + 10 * u.min)
    page.evaluate(
        "later => { const c = window.model.get('czml');"
        " window.model.set('czml', []); window.model.set('czml', c.slice());"
        " window.model.set('time', later); }",
        later,
    )
    page.wait_for_timeout(3000)
    assert page.evaluate(clock) == later
    assert problems == []
    page.close()


DIAL = """() => {
  const viewers = [...document.querySelectorAll('.tellurion-cesium')];
  const shown = viewers.find((v) => v.offsetParent !== null);
  return [...shown.querySelectorAll(
    '.cesium-animation-shuttleRingPausePointer, .cesium-animation-shuttleRingSwoosh,'
    + ' .cesium-animation-knobOuter, .cesium-animation-knobInner')].map((part) => {
    const id = getComputedStyle(part).fill.match(/#([^"')]+)/)[1];
    const gradient = document.getElementById(id);
    const own = Boolean(gradient && shown.contains(gradient));
    return [part.getAttribute('class'), id, own];
  });
}"""


def test_dials_with_a_hidden_viewer(browser, viewer, tmp_path):
    # Two viewers on a page, the first hidden, as in a notebook with another
    # tab in the background: the shown one's dial still has its ring and
    # pointer, drawn with gradients of its own
    path = tmp_path / "two.html"
    viewer.save_html(path)
    call = 'render({ model, el: document.getElementById("tellurion-viewer") });'
    page_text = path.read_text(encoding="utf-8")
    assert page_text.count(call) == 1
    hidden = (
        "const hidden = document.createElement('div');"
        " hidden.style.display = 'none'; document.body.prepend(hidden);"
        " await render({ model, el: hidden });"
    )
    path.write_text(page_text.replace(call, hidden + " " + call), encoding="utf-8")
    page, problems = _open(browser, path)
    page.wait_for_function(
        "document.querySelectorAll('.tellurion-cesium[data-globe=loaded]').length >= 1",
        timeout=LOAD_TIMEOUT_MS,
    )
    page.wait_for_function(
        "document.querySelectorAll('.tellurion-cesium').length == 2", timeout=30_000
    )
    parts = page.evaluate(DIAL)
    assert len(parts) == 4
    assert all(own for _, _, own in parts), parts
    assert problems == []
    page.close()


CAMERA_NOW = """() => {
  const viewer = document.querySelector('.tellurion-cesium').cesiumViewer;
  const c = viewer.camera, v = (p) => [p.x, p.y, p.z];
  return {position: v(c.positionWC), direction: v(c.directionWC), up: v(c.upWC),
          speed: viewer.clock.multiplier, playing: viewer.clock.shouldAnimate};
}"""
SIDE_VIEW = {
    # Over Hawaii, 8000 km out, looking back at it
    "position": [-6.0e6, -2.2e6, 3.3e6],
    "direction": [0.84, 0.31, -0.45],
    "up": [0.42, 0.15, 0.89],
}


def _page_with_model(viewer, path):
    """The viewer saved at ``path``, with its stand-in model as window.model."""
    viewer.save_html(path)
    call = "render({ model, el: document"
    page_text = path.read_text(encoding="utf-8")
    assert page_text.count(call) == 1
    path.write_text(
        page_text.replace(call, "window.model = model; " + call), encoding="utf-8"
    )


def _unit(vector):
    vector = np.asarray(vector, dtype=float)
    return vector / np.linalg.norm(vector)


def test_view_speed_and_playing(browser, viewer, tmp_path):
    saved = viewer.view, viewer.speed, viewer.playing
    try:
        # A page opens with the view, speed and play state it's given
        viewer.view, viewer.speed, viewer.playing = SIDE_VIEW, 12.5, False
        _page_with_model(viewer, tmp_path / "given.html")
        page, problems = _open(browser, tmp_path / "given.html")
        element = _wait(page)
        now = page.evaluate(CAMERA_NOW)
        np.testing.assert_allclose(now["position"], SIDE_VIEW["position"], atol=1.0)
        np.testing.assert_allclose(
            now["direction"], _unit(SIDE_VIEW["direction"]), atol=1e-6
        )
        assert now["speed"] == 12.5
        assert now["playing"] is False
        assert element.get_attribute("data-speed") == "12.5"

        # Moved in the browser, as with the mouse and the dial, it's reported
        page.evaluate(
            "() => { const v = document.querySelector('.tellurion-cesium')"
            ".cesiumViewer; v.camera.rotateRight(0.3); v.camera.zoomIn(1.0e6);"
            " v.clock.multiplier = 3; }"
        )
        page.wait_for_function("window.model.get('speed') === 3", timeout=10_000)
        page.wait_for_timeout(1000)
        moved = page.evaluate(CAMERA_NOW)
        reported = page.evaluate("window.model.get('view')")
        np.testing.assert_allclose(reported["position"], moved["position"], atol=0.01)
        np.testing.assert_allclose(reported["up"], moved["up"], atol=1e-8)
        assert np.linalg.norm(np.subtract(moved["position"], now["position"])) > 1e5
        page.evaluate(
            "() => { document.querySelector('.tellurion-cesium')"
            ".cesiumViewer.clock.shouldAnimate = true; }"
        )
        page.wait_for_function("window.model.get('playing') === true", timeout=10_000)
        assert problems == []
        page.close()

        # The reported view, read into Python, opens a page there again
        viewer.view, viewer.speed, viewer.playing = reported, 3, False
        _page_with_model(viewer, tmp_path / "again.html")
        page, problems = _open(browser, tmp_path / "again.html")
        _wait(page)
        again = page.evaluate(CAMERA_NOW)
        np.testing.assert_allclose(again["position"], moved["position"], atol=1.0)
        np.testing.assert_allclose(again["direction"], moved["direction"], atol=1e-6)
        assert again["speed"] == 3
        assert problems == []
        page.close()
    finally:
        viewer.view, viewer.speed, viewer.playing = saved


# No worker may start
NO_WORKERS = '<meta http-equiv="Content-Security-Policy" content="worker-src \'none\'">'
# Workers start, but their imports fail, as in Colab's output frames: a
# worker made from a blob that imports a module fails as it starts
NO_WORKER_IMPORTS = """
(() => {
  const NativeBlob = window.Blob, NativeWorker = window.Worker;
  const texts = new WeakMap(), urls = new Map();
  window.Blob = class extends NativeBlob {
    constructor(parts, options) {
      super(parts, options);
      if (parts && parts.every((part) => typeof part === "string")) {
        texts.set(this, parts.join(""));
      }
    }
  };
  const createObjectURL = URL.createObjectURL.bind(URL);
  URL.createObjectURL = (object) => {
    const url = createObjectURL(object);
    if (texts.has(object)) urls.set(url, texts.get(object));
    return url;
  };
  window.Worker = function (url, options) {
    if (!/\\bimport\\b/.test(urls.get(String(url)) || "")) {
      return new NativeWorker(url, options);
    }
    const failed = new EventTarget();
    failed.postMessage = () => {};
    failed.terminate = () => {};
    setTimeout(() => {
      const event = new ErrorEvent("error", { message: "import failed" });
      if (failed.onerror) failed.onerror(event);
      failed.dispatchEvent(event);
    });
    return failed;
  };
})();
"""
FRAME_WORKERS = "document.querySelectorAll('iframe[title=\"CesiumJS worker\"]').length"


@pytest.mark.parametrize("limit", ["none", "no workers", "no worker imports", "colab"])
def test_globe_without_workers(browser, viewer, tmp_path, limit):
    """Where CesiumJS's workers can't run, they run in frames of the page,
    and the globe is drawn; served over http, as Colab's frame is. Where
    they can, they run as workers, except in Colab, which Python reports."""
    import functools
    import http.server
    import threading

    path = tmp_path / "leo2.html"
    viewer.save_html(path)
    text = path.read_text(encoding="utf-8")
    if limit == "no workers":
        text = text.replace("<head>", "<head>" + NO_WORKERS, 1)
    if limit == "colab":
        # As the widget's state is in Colab
        assert text.count('{"czml": ') == 1
        text = text.replace('{"czml": ', '{"_colab": true, "czml": ')
    path.write_text(text, encoding="utf-8")
    handler = functools.partial(
        http.server.SimpleHTTPRequestHandler, directory=str(tmp_path)
    )
    handler.log_message = lambda *args: None
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        page = browser.new_page()
        if limit == "no worker imports":
            page.add_init_script(NO_WORKER_IMPORTS)
        problems = []
        page.on("pageerror", lambda error: problems.append(f"page error: {error}"))
        page.goto(f"http://127.0.0.1:{server.server_port}/leo2.html")
        element = _wait(page)
        assert int(element.get_attribute("data-entities")) == len(viewer.czml) - 1
        framed = limit != "none"
        assert page.evaluate("window.__tellurionFrameWorkers === true") == framed
        assert (page.evaluate(FRAME_WORKERS) > 0) == framed
        assert problems == []
        page.close()
    finally:
        server.shutdown()


STALL = """seconds => {
  const clock = document.querySelector(".tellurion-cesium").cesiumViewer.clock;
  const end = performance.now() + seconds * 1000;
  while (performance.now() < end) {}
}"""


def test_a_stall_in_colab_doesnt_jump_the_clock(browser, viewer, tmp_path):
    """In Colab the page stalls while CesiumJS's workers, in frames, redraw
    shapes. Playing backward at 190x 10 minutes after the start, a 4 s
    stall would jump the clock 12.7 minutes back, to the start, where
    CesiumJS stops it; instead it keeps playing, about where it was."""
    import functools
    import http.server
    import threading

    path = tmp_path / "leo2.html"
    _page_with_model(viewer, path)
    text = path.read_text(encoding="utf-8")
    text = text.replace('{"czml": ', '{"_colab": true, "czml": ', 1)
    path.write_text(text, encoding="utf-8")
    handler = functools.partial(
        http.server.SimpleHTTPRequestHandler, directory=str(tmp_path)
    )
    handler.log_message = lambda *args: None
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        page = browser.new_page()
        page.goto(f"http://127.0.0.1:{server.server_port}/leo2.html")
        _wait(page)
        assert page.evaluate("window.__tellurionFrameWorkers === true")
        start_offset = page.evaluate(
            """() => {
              const clock = document.querySelector(".tellurion-cesium")
                .cesiumViewer.clock;
              clock.currentTime = Cesium.JulianDate.addSeconds(
                clock.startTime, 600, new Cesium.JulianDate());
              window.model.set("speed", -190);
              window.model.set("playing", true);
              return 600;
            }"""
        )
        page.evaluate(STALL, 4)
        page.wait_for_timeout(500)
        playing, offset = page.evaluate(
            """() => {
              const clock = document.querySelector(".tellurion-cesium")
                .cesiumViewer.clock;
              return [clock.shouldAnimate,
                Cesium.JulianDate.secondsDifference(
                  clock.currentTime, clock.startTime)];
            }"""
        )
        assert playing
        # Half a second's play, and the stall's one frame, at 190x
        assert start_offset - 200 < offset < start_offset
        page.close()
    finally:
        server.shutdown()


UNASKED_PAUSE = """dial => {
  const viewer = document.querySelector(".tellurion-cesium").cesiumViewer;
  const clock = viewer.clock;
  clock.currentTime = Cesium.JulianDate.addSeconds(
    clock.startTime, 3600, new Cesium.JulianDate());
  window.model.set("speed", -20);
  window.model.set("playing", true);
  // A reload, as a tickbox makes, and a pause while it loads
  const czml = window.model.get("czml");
  window.model.set("czml", []);
  window.model.set("czml", czml);
  if (dial) {
    viewer.animation.container.dispatchEvent(new PointerEvent("pointerdown"));
  }
  clock.shouldAnimate = false;
  viewer.clockViewModel.shouldAnimate = false;
}"""


@pytest.mark.parametrize("dial", [False, True])
def test_a_reload_doesnt_pause_the_clock(browser, viewer, tmp_path, dial):
    """In Colab, a reload sometimes paused a clock playing backward. A pause
    nobody asked for during a reload is undone; one from the dial stays."""
    path = tmp_path / "leo2.html"
    _page_with_model(viewer, path)
    page, problems = _open(browser, path)
    _wait(page)
    page.evaluate(UNASKED_PAUSE, dial)
    page.wait_for_timeout(1500)
    playing = page.evaluate(
        "document.querySelector('.tellurion-cesium').cesiumViewer.clock.shouldAnimate"
    )
    assert playing is (not dial)
    assert problems == []
    page.close()
