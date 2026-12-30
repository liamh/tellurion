// The CesiumViewer widget's front end (anywidget).
//
// Loads CesiumJS from jsDelivr once per page, then shows the widget's CZML
// on a globe with a timeline and an animation dial. Python sets the CZML,
// the height and the imagery; an ion token, when used, comes by message so
// it is never saved with the notebook. The camera mode, the tracked object
// and the clock's time are synced both ways.

// Report the clock's time to Python at most this often while it runs
const TIME_REPORT_MS = 250;
// With CesiumJS's workers in frames, a gap this long between frames is the
// page stalled by their work; the clock then advances by one frame
const STALL_MS = 250;
const FRAME_MS = 1000 / 60;
// How long after CZML reloads a pause that nobody asked for is undone
const KEEP_PLAYING_MS = 2000;

const loading = {};

// Whether a module worker here can import CesiumJS's worker modules, as
// CesiumJS's workers do: in Colab's output frames a worker starts, but its
// imports from the CDN fail, and CesiumJS, whose workers build the globe's
// surface, then draws no globe and reports no error.
function workersStart(base) {
  return new Promise((resolve) => {
    let worker;
    const done = (ok) => {
      clearTimeout(timer);
      if (worker) worker.terminate();
      resolve(ok);
    };
    const timer = setTimeout(() => done(false), 3000);
    try {
      const module = JSON.stringify(`${base}Workers/transferTypedArrayTest.js`);
      const url = URL.createObjectURL(
        new Blob([`import ${module};\npostMessage(1);`], { type: "text/javascript" }),
      );
      worker = new Worker(url, { type: "module" });
      worker.onmessage = () => done(true);
      worker.onerror = () => done(false);
    } catch {
      done(false);
    }
  });
}

// A stand-in for a CesiumJS worker where none can start: the worker's
// module runs in a hidden frame of this page, where its global onmessage
// and postMessage take the place of a worker's. Messages are copied both
// ways, as a worker's are; the work runs on the page, so it is slower.
class FrameWorker extends EventTarget {
  constructor(module) {
    super();
    this.onmessage = null;
    this.onerror = null;
    this.pending = [];
    this.frame = document.createElement("iframe");
    this.frame.style.display = "none";
    this.frame.title = "CesiumJS worker";
    document.body.appendChild(this.frame);
    const scope = this.frame.contentWindow;
    // The module's replies: postMessage(message, transfer)
    scope.postMessage = (data) => this.reply(structuredClone(data));
    const script = scope.document.createElement("script");
    script.type = "module";
    script.src = URL.createObjectURL(
      new Blob([`import ${JSON.stringify(module)};`], { type: "text/javascript" }),
    );
    script.onload = () => {
      this.scope = scope;
      for (const data of this.pending.splice(0)) this.deliver(data);
    };
    script.onerror = () => this.fail(new Error(`could not load ${module}`));
    scope.document.head.appendChild(script);
  }

  postMessage(data) {
    const copy = structuredClone(data);
    if (this.scope) this.deliver(copy);
    else this.pending.push(copy);
  }

  deliver(data) {
    setTimeout(() => {
      if (this.scope && this.scope.onmessage) this.scope.onmessage({ data });
    });
  }

  reply(data) {
    setTimeout(() => {
      const event = new MessageEvent("message", { data });
      if (this.onmessage) this.onmessage(event);
      this.dispatchEvent(event);
    });
  }

  fail(error) {
    const event = new ErrorEvent("error", { error, message: error.message });
    if (this.onerror) this.onerror(event);
    this.dispatchEvent(event);
  }

  terminate() {
    this.scope = null;
    this.frame.remove();
  }
}

// Has CesiumJS's workers run as FrameWorkers. CesiumJS starts each worker
// from a blob: URL holding `import "<worker module>";`, so the module is
// read from the blob as it is made.
function useFrameWorkers(base) {
  if (window.__tellurionFrameWorkers) return;
  window.__tellurionFrameWorkers = true;
  const NativeBlob = window.Blob;
  const NativeWorker = window.Worker;
  const modules = new WeakMap();
  const urls = new Map();
  window.Blob = class extends NativeBlob {
    constructor(parts, options) {
      super(parts, options);
      const line =
        parts && parts.length === 1 && typeof parts[0] === "string" &&
        /^import "([^"]+)";$/.exec(parts[0]);
      if (line) modules.set(this, line[1]);
    }
  };
  const createObjectURL = URL.createObjectURL.bind(URL);
  URL.createObjectURL = (object) => {
    const url = createObjectURL(object);
    if (modules.has(object)) urls.set(url, modules.get(object));
    return url;
  };
  window.Worker = function (url, options) {
    const module = urls.get(String(url));
    // A bare name, as rewritten for VS Code and saved pages, is a worker's
    if (module) {
      const bare = /^[\w-]+$/.test(module);
      return new FrameWorker(bare ? `${base}Workers/${module}.js` : module);
    }
    return new NativeWorker(url, options);
  };
}

function loadCesium(version, colab = false) {
  if (window.Cesium) return Promise.resolve(window.Cesium);
  if (loading[version]) return loading[version];
  const base = `https://cdn.jsdelivr.net/npm/cesium@${version}/Build/Cesium/`;
  // CesiumJS starts each web worker from a blob: URL holding one line,
  // `import "<worker module>";`. Outside http(s) that fails without an
  // error, and no globe is drawn:
  // - in VS Code's webviews or an about:srcdoc frame, CesiumJS takes its
  //   CDN modules for same-origin ones and imports a bare `"name"`, which
  //   can't load; import the worker's full URL instead, as czml3 does;
  // - in a page opened from file://, or an about:srcdoc frame in one, the
  //   page's origin is opaque, and a blob: URL it makes can't start a
  //   module worker; a data: URL with the same import can.
  if (!/^https?:$/.test(location.protocol) && !window.__tellurionWorkers) {
    window.__tellurionWorkers = true;
    const NativeBlob = window.Blob;
    const sources = new WeakMap();
    window.Blob = class extends NativeBlob {
      constructor(parts, options) {
        const line =
          parts && parts.length === 1 && typeof parts[0] === "string" &&
          /^import "([^"]+)";$/.exec(parts[0]);
        if (line && /^[\w-]+$/.test(line[1])) {
          parts = [`import ${JSON.stringify(`${base}Workers/${line[1]}.js`)};`];
        }
        super(parts, options);
        if (line) sources.set(this, parts[0]);
      }
    };
    if (location.protocol === "file:" || window.origin === "null") {
      const createObjectURL = URL.createObjectURL.bind(URL);
      URL.createObjectURL = (object) =>
        sources.has(object)
          ? `data:text/javascript;charset=utf-8,${encodeURIComponent(sources.get(object))}`
          : createObjectURL(object);
    }
  }
  const cesium = new Promise((resolve, reject) => {
    const css = document.createElement("link");
    css.rel = "stylesheet";
    css.href = `${base}Widgets/widgets.css`;
    document.head.appendChild(css);
    const script = document.createElement("script");
    script.src = `${base}Cesium.js`;
    script.onload = () => resolve(window.Cesium);
    script.onerror = () => {
      delete loading[version];
      reject(new Error(`could not load CesiumJS ${version} from ${base}`));
    };
    document.head.appendChild(script);
  });
  // Tested while CesiumJS loads, and settled before it starts a worker; other
  // pages, VS Code's and saved ones, have their workers fixed above. In
  // Colab, which Python reports, CesiumJS's workers draw no globe even where
  // a test worker runs, so there they always run in frames.
  const tested = colab
    ? false
    : /^https?:$/.test(location.protocol)
      ? workersStart(base)
      : true;
  loading[version] = Promise.all([cesium, tested]).then(([Cesium, start]) => {
    if (!start) useFrameWorkers(base);
    return Cesium;
  });
  loading[version].catch(() => delete loading[version]);
  return loading[version];
}

function baseLayer(Cesium, imagery) {
  if (imagery === "osm") {
    return new Cesium.ImageryLayer(
      new Cesium.OpenStreetMapImageryProvider({ url: "https://tile.openstreetmap.org/" }),
    );
  }
  if (imagery === "ion") return Cesium.ImageryLayer.fromWorldImagery();
  // Natural Earth II, shipped with CesiumJS: no account, no tile server
  return Cesium.ImageryLayer.fromProviderAsync(
    Cesium.TileMapServiceImageryProvider.fromUrl(
      Cesium.buildModuleUrl("Assets/Textures/NaturalEarthII"),
    ),
  );
}

function ionToken(model) {
  // Python answers "ready" with the token, which isn't synced state
  return new Promise((resolve) => {
    const listen = (msg) => {
      if (msg && msg.type === "ion_token") {
        model.off("msg:custom", listen);
        resolve(msg.token);
      }
    };
    model.on("msg:custom", listen);
    model.send({ type: "ready" });
  });
}

function interval(Cesium, czml) {
  const clock = czml.length ? czml[0].clock : undefined;
  if (!clock || !clock.interval) return undefined;
  const [start, stop] = clock.interval.split("/");
  return new Cesium.TimeInterval({
    start: Cesium.JulianDate.fromIso8601(start),
    stop: Cesium.JulianDate.fromIso8601(stop),
  });
}

// The largest distance from the Earth's center in the CZML's positions, m
function extent(czml) {
  let largest = 0;
  for (const packet of czml) {
    const position = packet.position || {};
    const values = position.cartesian || position.cartesianVelocity;
    if (!Array.isArray(values)) continue;
    const stride = position.cartesianVelocity ? 7 : 4;
    // Each sample is [t, x, y, z] or [t, x, y, z, vx, vy, vz]
    for (let k = 0; k + 3 < values.length; k += stride) {
      largest = Math.max(largest, Math.hypot(values[k + 1], values[k + 2], values[k + 3]));
    }
  }
  return largest;
}

// The animation dial's gradients, and the style rules that use them, by
// CesiumJS's own ids; prefixed below with the viewer's own scope, which
// keeps the rules' order and relative specificity
const DIAL_FILLS = [
  [".cesium-animation-rectButton .cesium-animation-buttonGlow", "filter", "animation_blurred"],
  [".cesium-animation-rectButton .cesium-animation-buttonMain", "fill", "animation_buttonNormal"],
  [".cesium-animation-buttonToggled .cesium-animation-buttonMain", "fill", "animation_buttonToggled"],
  [".cesium-animation-rectButton:hover .cesium-animation-buttonMain", "fill", "animation_buttonHovered"],
  [".cesium-animation-buttonDisabled .cesium-animation-buttonMain", "fill", "animation_buttonDisabled"],
  [".cesium-animation-shuttleRingG .cesium-animation-shuttleRingSwoosh", "fill", "animation_shuttleRingSwooshGradient"],
  [".cesium-animation-shuttleRingG:hover .cesium-animation-shuttleRingSwoosh", "fill", "animation_shuttleRingSwooshHovered"],
  [".cesium-animation-shuttleRingPointer", "fill", "animation_shuttleRingPointerGradient"],
  [".cesium-animation-shuttleRingPausePointer", "fill", "animation_shuttleRingPointerPaused"],
  [".cesium-animation-knobOuter", "fill", "animation_knobOuter"],
  [".cesium-animation-knobInner", "fill", "animation_knobInner"],
];
let dials = 0;

// Give the dial gradients of its own. CesiumJS defines them in each dial
// with the same ids, and its page-wide style rules use them by id, so
// every dial on the page takes the first dial's; with that one hidden, as
// in a notebook tab in the background, the others lose their ring and
// pointer. CesiumJS defines them again when the dial is first shown.
function ownDialGradients(viewer, container) {
  const svg = viewer.animation && viewer.animation.container.querySelector("svg");
  if (!svg) return;
  const suffix = `tellurion${++dials}${Math.random().toString(36).slice(2, 8)}`;
  container.classList.add(suffix);
  const style = document.createElement("style");
  style.textContent = DIAL_FILLS.map(
    ([selector, property, id]) =>
      `.tellurion-cesium.${suffix} ${selector} { ${property}: url(#${id}-${suffix}); }`,
  ).join("\n");
  container.appendChild(style);
  const rename = () => {
    for (const element of svg.querySelectorAll('defs [id^="animation_"]')) {
      if (!element.id.endsWith(suffix)) element.id = `${element.id}-${suffix}`;
    }
  };
  rename();
  new MutationObserver(rename).observe(svg, { childList: true });
}

// A first view of the whole Earth and every orbit, looking at the first
// object where it is at the view's time
function overview(Cesium, viewer, czml, source) {
  const earth = Cesium.Ellipsoid.WGS84.maximumRadius;
  const radius = Math.max(earth, extent(czml)) * 1.1;
  const frustum = viewer.camera.frustum;
  const half = Math.min(frustum.fovy, frustum.fov) / 2;
  const distance = radius / Math.sin(half);
  let longitude = 0;
  let latitude = 20;
  const entity = source && source.entities.values.find((e) => e.position);
  const where = entity && entity.position.getValue(viewer.clock.currentTime);
  if (where) {
    const place = Cesium.Cartographic.fromCartesian(where);
    if (place) {
      longitude = Cesium.Math.toDegrees(place.longitude);
      latitude = Math.max(-60, Math.min(60, Cesium.Math.toDegrees(place.latitude)));
    }
  }
  viewer.camera.setView({
    destination: Cesium.Cartesian3.fromDegrees(longitude, latitude, distance - earth),
  });
}

async function render({ model, el }) {
  const container = document.createElement("div");
  container.className = "tellurion-cesium";
  // Positioned here rather than only in viewer.css, so the camera button
  // sits on the view wherever the stylesheet isn't applied
  container.style.position = "relative";
  container.style.width = "100%";
  // A height of 0 fills the window, as in a page saved with save_html
  const height = () => (model.get("height") ? `${model.get("height")}px` : "100vh");
  container.style.height = height();
  el.appendChild(container);
  const status = (key, value) => {
    container.dataset[key] = value;
  };

  let Cesium;
  try {
    const colab = Boolean(model.get("_colab"));
    Cesium = await loadCesium(model.get("cesium_version"), colab);
  } catch (error) {
    container.textContent = String(error);
    status("error", String(error));
    return;
  }
  const imagery = model.get("imagery");
  if (imagery === "ion") Cesium.Ion.defaultAccessToken = await ionToken(model);

  const viewer = new Cesium.Viewer(container, {
    baseLayer: baseLayer(Cesium, imagery),
    geocoder: false,
    baseLayerPicker: false,
    homeButton: false,
    navigationHelpButton: false,
    sceneModePicker: false,
    infoBox: true,
    timeline: true,
    animation: true,
  });
  ownDialGradients(viewer, container);
  // For debugging in the browser's console, and for tests
  container.cesiumViewer = viewer;
  // CesiumJS's clock advances by the time since its last tick, times its
  // speed. Where its workers run in frames, as in Colab, the page stalls
  // while they redraw shapes, and the clock would then jump: when playing
  // backward, to the start, where CesiumJS stops it. A stall advances it by
  // one frame instead, as if the work had run beside the page.
  if (window.__tellurionFrameWorkers) {
    const clock = viewer.clock;
    const tick = clock.tick.bind(clock);
    clock.tick = () => {
      const now = Cesium.getTimestamp();
      if (now - clock._lastSystemTime > STALL_MS) clock._lastSystemTime = now - FRAME_MS;
      return tick();
    };
  }
  viewer.scene.globe.tileLoadProgressEvent.addEventListener((queued) => {
    if (queued === 0) status("globe", "loaded");
  });

  // The camera: in the inertial view it keeps still among the stars and
  // the Earth turns under it; in the Earth-fixed view it turns with the
  // Earth. Following an object overrides both. To keep still, the camera
  // is turned each frame by the Earth's turn since the last, the change
  // in the ICRF-to-fixed rotation, in Earth-fixed axes. It stays free:
  // anchoring it to the ICRF axes with lookAtTransform, as CesiumJS's
  // example does, would leave the controls only orbiting the Earth's
  // center and zooming toward it.
  const camera = viewer.camera;
  let lastTurn = null;
  const turnSince = (time) => {
    const icrfToFixed = Cesium.Transforms.computeIcrfToFixedMatrix(time);
    if (!icrfToFixed) return null;
    const turn =
      lastTurn &&
      Cesium.Matrix3.multiply(
        icrfToFixed,
        Cesium.Matrix3.transpose(lastTurn, new Cesium.Matrix3()),
        new Cesium.Matrix3(),
      );
    lastTurn = icrfToFixed;
    return turn;
  };
  const inertial = (scene, time) => {
    const turn = turnSince(time);
    if (!turn || scene.mode !== Cesium.SceneMode.SCENE3D || viewer.trackedEntity) return;
    for (const vector of [camera.position, camera.direction, camera.up, camera.right]) {
      Cesium.Matrix3.multiplyByVector(turn, vector, vector);
    }
  };
  const toggle = document.createElement("button");
  toggle.className = "tellurion-cesium-camera cesium-button";
  toggle.type = "button";
  Object.assign(toggle.style, {
    position: "absolute",
    top: "5px",
    left: "5px",
    zIndex: "10",
    margin: "0",
  });
  container.appendChild(toggle);
  function setCamera() {
    const mode = model.get("camera");
    viewer.scene.postUpdate.removeEventListener(inertial);
    if (mode === "inertial") {
      // Start from now, so that switching doesn't move the view
      lastTurn = null;
      turnSince(viewer.clock.currentTime);
      viewer.scene.postUpdate.addEventListener(inertial);
    }
    toggle.textContent = mode === "inertial" ? "Inertial view" : "Earth-fixed view";
    toggle.title =
      mode === "inertial"
        ? "The camera keeps still among the stars; click to turn with the Earth"
        : "The camera turns with the Earth; click to keep still among the stars";
    status("camera", mode);
  }
  toggle.addEventListener("click", () => {
    model.set("camera", model.get("camera") === "inertial" ? "fixed" : "inertial");
    model.save_changes();
  });

  // Following an object: from Python's `tracked`, or a double click
  let source;
  function setTracked() {
    const id = model.get("tracked");
    const entity = id && source ? source.entities.getById(id) : undefined;
    if (viewer.trackedEntity !== entity) viewer.trackedEntity = entity;
    status("tracked", entity ? entity.id : "");
  }
  viewer.trackedEntityChanged.addEventListener((entity) => {
    const id = entity ? entity.id : "";
    status("tracked", id);
    if (model.get("tracked") !== id) {
      model.set("tracked", id);
      model.save_changes();
    }
    if (!entity) setCamera();
  });

  // The clock's time: reported to Python, throttled, and set from it.
  // Not while CZML loads: the clock passes through the CZML's start
  // before the time to keep, or Python's, is set, and reporting that
  // would overwrite Python's time with it
  // The camera's view, the clock's speed and whether it runs are reported
  // with it, when they change, and set from Python the same way
  let reported = "";
  let reportedView = "";
  let reportedSpeed;
  let reportedPlaying;
  let lastReport = 0;
  let pending;
  let loads = 0;
  // The camera's view in the Earth-fixed frame, to the millimeter and to
  // a nanoradian or so, so that a camera at rest isn't reported again
  const round = (vector, digits) => [vector.x, vector.y, vector.z].map((x) => +x.toFixed(digits));
  const viewNow = () => ({
    position: round(camera.positionWC, 3),
    direction: round(camera.directionWC, 9),
    up: round(camera.upWC, 9),
  });
  function report() {
    pending = undefined;
    if (loads) return;
    lastReport = Date.now();
    const clock = viewer.clock;
    let changed = false;
    const iso = Cesium.JulianDate.toIso8601(clock.currentTime, 3);
    if (iso !== reported) {
      reported = iso;
      status("time", iso);
      model.set("time", iso);
      changed = true;
    }
    const view = viewNow();
    const key = JSON.stringify(view);
    if (key !== reportedView) {
      reportedView = key;
      model.set("view", view);
      changed = true;
    }
    if (clock.multiplier !== reportedSpeed) {
      reportedSpeed = clock.multiplier;
      status("speed", reportedSpeed);
      model.set("speed", reportedSpeed);
      changed = true;
    }
    if (clock.shouldAnimate !== reportedPlaying) {
      reportedPlaying = clock.shouldAnimate;
      status("playing", reportedPlaying);
      model.set("playing", reportedPlaying);
      changed = true;
    }
    if (changed) model.save_changes();
  }
  viewer.clock.onTick.addEventListener(() => {
    if (pending) return;
    const wait = TIME_REPORT_MS - (Date.now() - lastReport);
    pending = setTimeout(report, Math.max(0, wait));
  });
  function setTime() {
    const iso = model.get("time");
    if (!iso || iso === reported) return;
    const time = Cesium.JulianDate.fromIso8601(iso);
    reported = Cesium.JulianDate.toIso8601(time, 3);
    viewer.clock.currentTime = time;
    status("time", reported);
  }
  // Python's view, if it has one; whether it set it
  function setView() {
    const view = model.get("view");
    if (!view || !view.position) return false;
    const key = JSON.stringify(view);
    if (key === reportedView) return true;
    reportedView = key;
    const direction = Cesium.Cartesian3.normalize(
      Cesium.Cartesian3.fromArray(view.direction),
      new Cesium.Cartesian3(),
    );
    // Up square to the direction, as CesiumJS's camera needs
    const right = Cesium.Cartesian3.cross(
      direction,
      Cesium.Cartesian3.fromArray(view.up),
      new Cesium.Cartesian3(),
    );
    const up = Cesium.Cartesian3.normalize(
      Cesium.Cartesian3.cross(right, direction, right),
      new Cesium.Cartesian3(),
    );
    // Set as they are: setView goes by heading, pitch and roll, and comes
    // back a tenth of a degree off
    camera.lookAtTransform(Cesium.Matrix4.IDENTITY);
    camera.position = Cesium.Cartesian3.fromArray(view.position);
    camera.direction = direction;
    camera.up = up;
    camera.right = Cesium.Cartesian3.cross(direction, up, new Cesium.Cartesian3());
    return true;
  }
  function setSpeed() {
    const speed = model.get("speed");
    if (speed === null || speed === undefined || speed === reportedSpeed) return;
    reportedSpeed = speed;
    viewer.clock.multiplier = speed;
    status("speed", speed);
  }
  function setPlaying() {
    const playing = Boolean(model.get("playing"));
    if (playing === reportedPlaying) return;
    asked = Date.now();
    reportedPlaying = playing;
    viewer.clock.shouldAnimate = playing;
    status("playing", playing);
  }

  let generation = 0;
  // Whether the view has been framed on what's shown: once, on the first
  // CZML, whether given at the start or added later
  let framed = false;
  // Whether the clock played when reloads began, and until when a pause
  // nobody asked for is undone; the dial, or Python, still pauses it at any
  // time. In Colab, toggling the station geometry tutorial's tickboxes
  // during a pass sometimes paused a clock playing backward, at the time of
  // the click. The cause wasn't found: it couldn't be reproduced outside
  // Colab, so this undoes the effect. NOT COMPLETELY SOLVED: checked in
  // Colab (2026-12-28), the clock still paused in about 1 toggle in 5 when
  // playing backward, presumably where the pause comes after this window
  // or in a way this doesn't catch. Playing forward is unaffected.
  let playedBefore = false;
  let keepPlayingUntil = 0;
  let reloadsBegan = 0;
  // When the dial, or Python, last set whether the clock plays
  let asked = 0;
  if (viewer.animation) {
    viewer.animation.container.addEventListener("pointerdown", () => {
      asked = Date.now();
    });
  }
  viewer.clock.onTick.addEventListener((clock) => {
    if (clock.shouldAnimate || !playedBefore) return;
    const now = Date.now();
    if (!loads && now > keepPlayingUntil) return;
    if (asked > reloadsBegan) return;
    const inside =
      Cesium.JulianDate.lessThan(clock.startTime, clock.currentTime) &&
      Cesium.JulianDate.lessThan(clock.currentTime, clock.stopTime);
    if (!inside) return;
    clock.shouldAnimate = true;
    viewer.clockViewModel.shouldAnimate = true;
  });
  async function load(keepView) {
    if (!loads) {
      playedBefore = keepView && viewer.clock.shouldAnimate;
      reloadsBegan = Date.now();
    }
    loads++;
    try {
      await loadCzml(keepView);
    } finally {
      loads--;
      if (!loads) keepPlayingUntil = Date.now() + KEEP_PLAYING_MS;
    }
  }
  async function loadCzml(keepView) {
    const mine = ++generation;
    const czml = model.get("czml");
    const clock = viewer.clock;
    try {
      let loaded;
      if (czml.length) {
        // Cesium turns INERTIAL positions to the Earth with the IAU 2006
        // ICRF-to-fixed data; without it loaded for the span, it falls back
        // to an approximation
        const span = interval(Cesium, czml);
        if (span) await Cesium.Transforms.preloadIcrfFixed(span);
        loaded = await Cesium.CzmlDataSource.load(czml);
      }
      if (mine !== generation) return;
      // The view to keep, as it is now the CZML has loaded, not as it was
      // when loading began: Python may have moved the time meanwhile, as
      // viewer.clear(), viewer.add() and viewer.goto() in turn do
      const time = clock.currentTime.clone();
      const view = {
        destination: camera.positionWC.clone(),
        orientation: { direction: camera.directionWC.clone(), up: camera.upWC.clone() },
      };
      const animating = clock.shouldAnimate;
      const speed = clock.multiplier;
      viewer.trackedEntity = undefined;
      viewer.dataSources.removeAll();
      source = loaded;
      if (source) {
        await viewer.dataSources.add(source);
        viewer.clockTrackedDataSource = source;
      }
      if (keepView && framed) {
        const inside =
          !source ||
          (Cesium.JulianDate.lessThanOrEquals(clock.startTime, time) &&
            Cesium.JulianDate.lessThanOrEquals(time, clock.stopTime));
        if (inside) clock.currentTime = time;
        clock.shouldAnimate = animating;
        clock.multiplier = speed;
        camera.lookAtTransform(Cesium.Matrix4.IDENTITY);
        camera.setView(view);
      } else {
        setTime();
        // Python's speed, or the CZML's, and its play state
        reportedSpeed = undefined;
        reportedPlaying = undefined;
        setSpeed();
        setPlaying();
        if (source) {
          reportedView = "";
          if (!setView()) {
            camera.lookAtTransform(Cesium.Matrix4.IDENTITY);
            overview(Cesium, viewer, czml, source);
          }
          framed = true;
        }
      }
      setTracked();
      setCamera();
      report();
      status("entities", source ? source.entities.values.length : 0);
    } catch (error) {
      status("error", String(error));
      console.error("tellurion CesiumViewer:", error);
    }
  }

  await load(false);
  const reload = () => load(true);
  const resize = () => {
    container.style.height = height();
  };
  const listeners = {
    "change:czml": reload,
    "change:height": resize,
    "change:camera": setCamera,
    "change:tracked": setTracked,
    "change:time": setTime,
    "change:view": setView,
    "change:speed": setSpeed,
    "change:playing": setPlaying,
  };
  for (const [event, listener] of Object.entries(listeners)) model.on(event, listener);
  return () => {
    for (const [event, listener] of Object.entries(listeners)) model.off(event, listener);
    if (pending) clearTimeout(pending);
    viewer.destroy();
  };
}

export default { render };
