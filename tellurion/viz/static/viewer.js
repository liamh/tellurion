// The CesiumViewer widget's front end (anywidget).
//
// Loads CesiumJS from jsDelivr once per page, then shows the widget's CZML
// on a globe with a timeline and an animation dial. Python sets the CZML,
// the height and the imagery; an ion token, when used, comes by message so
// it is never saved with the notebook.

const loading = {};

function loadCesium(version) {
  if (window.Cesium) return Promise.resolve(window.Cesium);
  if (loading[version]) return loading[version];
  const base = `https://cdn.jsdelivr.net/npm/cesium@${version}/Build/Cesium/`;
  // Outside http(s), as in VS Code's webviews or an about:srcdoc frame,
  // CesiumJS takes its CDN worker modules for cross-origin URLs and starts
  // each worker with a bare `import "name";`, which can't load: no globe is
  // drawn and no error is raised. Import the worker's full URL instead, as
  // czml3 does for about:srcdoc.
  if (!/^https?:$/.test(location.protocol) && !window.__tellurionBlob) {
    const NativeBlob = window.Blob;
    window.__tellurionBlob = true;
    window.Blob = class extends NativeBlob {
      constructor(parts, options) {
        const bare =
          parts && parts.length === 1 && typeof parts[0] === "string" &&
          /^import "([\w-]+)";$/.exec(parts[0]);
        if (bare) {
          parts = [`import ${JSON.stringify(`${base}Workers/${bare[1]}.js`)};`];
        }
        super(parts, options);
      }
    };
  }
  loading[version] = new Promise((resolve, reject) => {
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

async function render({ model, el }) {
  const container = document.createElement("div");
  container.className = "tellurion-cesium";
  container.style.height = `${model.get("height")}px`;
  el.appendChild(container);
  const status = (key, value) => {
    container.dataset[key] = value;
  };

  let Cesium;
  try {
    Cesium = await loadCesium(model.get("cesium_version"));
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
  // For debugging in the browser's console, and for tests
  container.cesiumViewer = viewer;
  viewer.scene.globe.tileLoadProgressEvent.addEventListener((queued) => {
    if (queued === 0) status("globe", "loaded");
  });

  let generation = 0;
  async function load(keepView) {
    const mine = ++generation;
    const czml = model.get("czml");
    const clock = viewer.clock;
    const time = clock.currentTime.clone();
    const camera = viewer.camera;
    const view = {
      destination: camera.positionWC.clone(),
      orientation: { direction: camera.directionWC.clone(), up: camera.upWC.clone() },
    };
    const animating = clock.shouldAnimate;
    try {
      let source;
      if (czml.length) {
        // Cesium turns INERTIAL positions to the Earth with the IAU 2006
        // ICRF-to-fixed data; without it loaded for the span, it falls back
        // to an approximation
        const span = interval(Cesium, czml);
        if (span) await Cesium.Transforms.preloadIcrfFixed(span);
        source = await Cesium.CzmlDataSource.load(czml);
      }
      if (mine !== generation) return;
      viewer.dataSources.removeAll();
      if (source) {
        await viewer.dataSources.add(source);
        viewer.clockTrackedDataSource = source;
      }
      if (keepView) {
        const inside =
          !source ||
          (Cesium.JulianDate.lessThanOrEquals(clock.startTime, time) &&
            Cesium.JulianDate.lessThanOrEquals(time, clock.stopTime));
        if (inside) clock.currentTime = time;
        clock.shouldAnimate = animating;
        camera.setView(view);
      }
      status("entities", source ? source.entities.values.length : 0);
    } catch (error) {
      status("error", String(error));
      console.error("tellurion CesiumViewer:", error);
    }
  }

  await load(false);
  const reload = () => load(true);
  const resize = () => {
    container.style.height = `${model.get("height")}px`;
  };
  model.on("change:czml", reload);
  model.on("change:height", resize);
  return () => {
    model.off("change:czml", reload);
    model.off("change:height", resize);
    viewer.destroy();
  };
}

export default { render };
