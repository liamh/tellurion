"""The CesiumViewer widget: CZML on a CesiumJS globe in Jupyter."""

import html
import json
import os
import pathlib
import sys
import warnings

import anywidget
import czml3
import numpy as np
import traitlets
from astropy.time import Time

import tellurion as tell
from tellurion.core.geog import Station

from .czml import Packets, _is_source, _slug, czml, czml_document

# The CesiumJS release the viewer loads from jsDelivr
CESIUM_VERSION = "1.148.1"

# The style keywords of show() that also apply to stations shown alone
STATION_STYLE = ("elevation_mask", "mask_height")

# The height of the static view, in pixels, of a viewer that fills the
# window (height 0)
STATIC_HEIGHT = 500

IMAGERY = ("offline", "osm", "ion")

CAMERAS = ("inertial", "fixed")
# A camera view's parts, each three numbers in the Earth-fixed frame
VIEW_KEYS = ("position", "direction", "up")

_STATIC = pathlib.Path(__file__).parent / "static"


class CesiumViewer(anywidget.AnyWidget):
    """A CesiumJS globe in a Jupyter cell, showing CZML.

    The viewer has a timeline, an animation dial and an info box for the
    object clicked. It loads CesiumJS from a CDN, so it needs network access
    in the browser, but no Cesium ion account unless ``imagery="ion"``.

    Parameters
    ----------
    *items : packets from `czml`, a `czml3.Document`, or states
        What to show. A `~tellurion.PositionVelocityT` series is turned into
        packets with `czml`.
    imagery : {"offline", "osm", "ion"}, default "offline"
        The globe's imagery: Natural Earth II, shipped with CesiumJS, which
        needs no tile server; OpenStreetMap; or Cesium ion's world imagery,
        which needs ``ion_token`` or the ``CESIUM_ION_TOKEN`` environment
        variable. The token is sent to the browser but isn't saved with the
        notebook.
    height : int, default 500
        The height in pixels.
    camera : {"inertial", "fixed"}, default "inertial"
        How the camera moves as time passes: ``"inertial"`` keeps it still
        among the stars, so the Earth turns under the orbits; ``"fixed"``
        turns it with the Earth, as for ground tracks and stations. A
        button on the view switches between them, and `camera` follows.
    ion_token : str, optional
        A Cesium ion access token, for ``imagery="ion"``.
    title : str, optional
        The document's name.
    view : dict, optional
        Where the camera starts, as `view` reads it; by default it starts
        on the whole Earth and every orbit.
    speed : float, optional
        How many times faster than real time the clock runs, as `speed`
        reads it; by default, the document's own speed.
    playing : bool, default False
        Whether the clock starts running.

    Attributes
    ----------
    camera : str
        ``"inertial"`` or ``"fixed"``; set it to change the view.
    tracked : str
        The id of the object the camera follows, or ``""``; set by `track`
        or by double-clicking an object in the view.
    current_time : `~astropy.time.Time`
        The view's time; see `goto`.
    view : dict
        Where the camera is: ``"position"``, in meters, and the unit
        vectors ``"direction"`` it looks along and ``"up"``, each three
        numbers in the Earth-fixed frame, or ``{}`` before the browser
        reports. Read it once the view is as wanted, and set it, or pass it
        as ``view=``, to go back there; in the inertial view, the camera
        moves in the Earth-fixed frame as time passes, so set the time,
        with `goto`, as it was too.
    speed : float or None
        How many times faster than real time the clock runs, negative to
        run backward; None until the browser reports. Set it to change it.
    playing : bool
        Whether the clock is running; set it to start or stop it.

    The browser reports the camera, speed and play state as they change,
    and `save_html` keeps them, so a saved page opens as the view is.

    Notes
    -----
    Positions in CZML's ``INERTIAL`` frame are turned to the Earth by
    CesiumJS with the IAU 2006 ICRF-to-fixed data, which the viewer loads
    for the document's time span before showing it.
    """

    _esm = _STATIC / "viewer.js"
    _css = _STATIC / "viewer.css"

    czml = traitlets.List().tag(sync=True)
    height = traitlets.Int(500).tag(sync=True)
    imagery = traitlets.Unicode("offline").tag(sync=True)
    cesium_version = traitlets.Unicode(CESIUM_VERSION).tag(sync=True)
    camera = traitlets.Unicode("inertial").tag(sync=True)
    tracked = traitlets.Unicode("").tag(sync=True)
    # The view's time, ISO 8601 UTC to the millisecond: set from Python by
    # goto, and reported by the browser, about four times a second as the
    # clock runs
    time = traitlets.Unicode("").tag(sync=True)
    # Set from Python and reported by the browser, as the time is
    view = traitlets.Dict().tag(sync=True)
    speed = traitlets.Float(None, allow_none=True).tag(sync=True)
    playing = traitlets.Bool(False).tag(sync=True)
    # In Colab, CesiumJS's own workers draw no globe, even where a test
    # worker runs, so the browser runs them in frames of the page instead
    _colab = traitlets.Bool().tag(sync=True)

    @traitlets.default("_colab")
    def _in_colab(self):
        return "google.colab" in sys.modules

    def __init__(
        self,
        *items,
        imagery="offline",
        height=500,
        camera="inertial",
        ion_token=None,
        title=None,
        view=None,
        speed=None,
        playing=False,
    ):
        if imagery not in IMAGERY:
            raise ValueError(
                f"imagery must be one of {', '.join(IMAGERY)}, not {imagery!r}"
            )
        token = None
        if imagery == "ion":
            token = ion_token or os.environ.get("CESIUM_ION_TOKEN")
            if not token:
                raise ValueError(
                    'imagery="ion" needs ion_token= or the CESIUM_ION_TOKEN '
                    "environment variable"
                )
        self._ion_token = token
        self._title = title
        self._items = []
        super().__init__(
            imagery=imagery,
            height=height,
            camera=camera,
            view=view or {},
            speed=speed,
            playing=playing,
        )
        self.on_msg(self._on_message)
        self.add(*items)

    @traitlets.validate("camera")
    def _check_camera(self, proposal):
        if proposal["value"] not in CAMERAS:
            raise traitlets.TraitError(
                f"camera must be one of {', '.join(CAMERAS)}, not {proposal['value']!r}"
            )
        return proposal["value"]

    @traitlets.validate("view")
    def _check_view(self, proposal):
        view = proposal["value"]
        if not view:
            return {}
        if set(view) != set(VIEW_KEYS):
            given = ", ".join(map(str, view))
            raise traitlets.TraitError(
                f"view must have {', '.join(VIEW_KEYS)}, not {given}"
            )
        checked = {}
        for key in VIEW_KEYS:
            value = np.asarray(view[key], dtype=float)
            if value.shape != (3,) or not np.all(np.isfinite(value)):
                raise traitlets.TraitError(f"view {key!r} must be three finite numbers")
            if key != "position" and not np.any(value):
                raise traitlets.TraitError(f"view {key!r} can't be zero")
            checked[key] = value.tolist()
        return checked

    @traitlets.validate("speed")
    def _check_speed(self, proposal):
        speed = proposal["value"]
        if speed is not None and (not np.isfinite(speed) or speed == 0):
            raise traitlets.TraitError(
                f"speed must be a finite number other than 0, not {speed!r}"
            )
        return speed

    @traitlets.observe("czml")
    def _czml_changed(self, change):
        clock = change["new"][0].get("clock", {}) if change["new"] else {}
        if not change["new"]:
            self.time = ""
            self.tracked = ""
            return
        if self.tracked and self.tracked not in self._ids():
            self.tracked = ""
        if not self.time and clock.get("currentTime"):
            # Until the browser reports, the view starts at the clock's time
            self.time = _millisecond(_parse(clock["currentTime"]))

    def _ids(self):
        return [p["id"] for p in self.czml if p.get("id") != "document"]

    def track(self, id=None):
        """Follow an object with the camera, by its packet id; None to stop."""
        if id is None:
            self.tracked = ""
            return
        if id not in self._ids():
            known = ", ".join(self._ids()) or "none"
            raise ValueError(f"no object {id!r} is shown; the ids are: {known}")
        self.tracked = id

    def goto(self, time):
        """Move the view to ``time``, anything `tellurion.abstime` takes."""
        if not self.czml:
            raise ValueError("nothing is shown yet to go to a time in")
        time = tell.abstime(time)
        if not time.isscalar:
            raise ValueError("goto takes a single time")
        interval = self.czml[0].get("clock", {}).get("interval")
        if interval:
            start, end = (_parse(t) for t in interval.split("/"))
            if time < start or time > end:
                raise ValueError(
                    f"{time.utc.isot} is outside the view's span, "
                    f"{start.utc.isot} to {end.utc.isot}"
                )
        self.time = _millisecond(time)

    def save_html(self, path, title=None):
        """Save the view as a web page that works without Python.

        One HTML file, with the CZML and the viewer's code inside it; it
        loads CesiumJS from jsDelivr, so it needs network access, and works
        opened from a file as well as from a web server. It opens where the
        view is now: at its time, with its camera mode and the object it
        follows, and fills the browser's window.

        Parameters
        ----------
        path : str or path-like
            The file to write.
        title : str, optional
            The page's title. Default: the document's name.

        Warns
        -----
        UserWarning
            With ``imagery="ion"``: the page uses the offline imagery, since
            the token isn't written to the file.
        """
        if not self.czml:
            raise ValueError("nothing is shown to save")
        if self.imagery == "ion":
            warnings.warn(
                "the page uses the offline imagery: the Cesium ion token isn't "
                "written to the file",
                UserWarning,
                stacklevel=2,
            )
        pathlib.Path(path).write_text(self._page(title), encoding="utf-8")

    def _page(self, title=None):
        """The view as one web page: what `save_html` writes."""
        imagery = "offline" if self.imagery == "ion" else self.imagery
        state = {
            "czml": self.czml,
            "height": 0,
            "imagery": imagery,
            "cesium_version": self.cesium_version,
            "camera": self.camera,
            "tracked": self.tracked,
            "time": self.time,
            "view": self.view,
            "speed": self.speed,
            "playing": self.playing,
        }
        if title is None:
            title = self._title or self.czml[0].get("name") or "Orbits"
        return _PAGE.format(
            title=html.escape(title),
            css=_STATIC.joinpath("viewer.css").read_text(encoding="utf-8"),
            script=_front_end(),
            # In a <script>, "</" could end it early; "<\/" reads the same
            state=json.dumps(state).replace("</", "<\\/"),
        )

    def _repr_mimebundle_(self, **kwargs):
        """The widget, and the view as a page in a frame, for where no
        kernel runs the widget: the docs, nbviewer, or a notebook opened
        without Jupyter. Jupyter shows the widget.
        """
        bundle = super()._repr_mimebundle_(**kwargs)
        if not self.czml or bundle is None:
            return bundle
        data, metadata = bundle
        height = self.height or STATIC_HEIGHT
        title = self._title or self.czml[0].get("name") or "Orbits"
        data["text/html"] = (
            f'<iframe srcdoc="{html.escape(self._page(), quote=True)}" '
            f'title="{html.escape(title, quote=True)}" '
            f'style="width: 100%; height: {height}px; border: 0;" '
            # Started only when scrolled to: a page of several globes runs
            # one WebGL context for each one started
            'loading="lazy" allowfullscreen></iframe>'
        )
        return data, metadata

    @property
    def current_time(self):
        """The view's time as an Astropy `~astropy.time.Time` in UTC, or None."""
        return _parse(self.time) if self.time else None

    def _on_message(self, _widget, content, _buffers):
        if isinstance(content, dict) and content.get("type") == "ready":
            if self._ion_token:
                self.send({"type": "ion_token", "token": self._ion_token})

    def add(self, *items):
        """Show more objects, keeping the view's time and camera."""
        self._items.extend(_packet_list(item) for item in items)
        self.czml = self._document()

    def clear(self):
        """Remove everything shown."""
        self._items = []
        self.czml = []

    def _document(self):
        if not self._items:
            return []
        documents = [item for item in self._items if isinstance(item, czml3.Document)]
        if len(self._items) == 1 and documents:
            # A whole document keeps its own clock
            document = documents[0]
        else:
            lists = [
                [p for p in item.packets if p.id != "document"]
                if isinstance(item, czml3.Document)
                else item
                for item in self._items
            ]
            document = czml_document(*lists, name=self._title)
        return json.loads(document.dumps())


_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
html, body {{ margin: 0; height: 100%; overflow: hidden; background: #000; }}
{css}</style>
</head>
<body>
<div id="tellurion-viewer"></div>
<script type="module">
{script}
// The widget's state, saved by tellurion.viz.CesiumViewer.save_html; the
// model stands in for Jupyter's, with no Python to talk to
const state = {state};
const handlers = {{}};
const model = {{
  get: (key) => state[key],
  set: (key, value) => {{
    const old = state[key];
    state[key] = value;
    if (old !== value) (handlers[`change:${{key}}`] || []).forEach((h) => h());
  }},
  on: (event, handler) => {{
    (handlers[event] = handlers[event] || []).push(handler);
  }},
  off: (event, handler) => {{
    handlers[event] = (handlers[event] || []).filter((h) => h !== handler);
  }},
  send: () => {{}},
  save_changes: () => {{}},
}};
render({{ model, el: document.getElementById("tellurion-viewer") }});
</script>
</body>
</html>
"""


def _front_end():
    """The viewer's script, as a page's module rather than anywidget's."""
    script = _STATIC.joinpath("viewer.js").read_text(encoding="utf-8")
    export = "export default { render };"
    if export not in script:  # pragma: no cover - guards edits to viewer.js
        raise RuntimeError("viewer.js no longer ends with its export")
    return script.replace(export, "")


def _parse(iso):
    """An ISO 8601 UTC string, with or without the Z, as a UTC Time."""
    return Time(iso.rstrip("Z"), format="isot", scale="utc")


def _millisecond(time):
    """A time as ISO 8601 UTC to the millisecond, as CesiumJS reports it."""
    return Time(time, precision=3).utc.isot + "Z"


def _number_repeats(packets, items):
    """Number default names that repeat, so each orbit has its own id.

    An orbit's own packets, such as its ground track and lines of sight,
    are renamed with it; its stations are not.
    """
    made = [
        p
        for p, item in zip(packets, items, strict=True)
        if _is_source(item) and not isinstance(item, Station)
    ]
    names = [p[0].name for p in made]
    counts = {name: names.count(name) for name in names}
    seen = {}
    for packet_list in made:
        name, slug = packet_list[0].name, packet_list[0].id
        if counts[name] < 2:
            continue
        seen[name] = seen.get(name, 0) + 1
        numbered, new_slug = f"{name} {seen[name]}", _slug(f"{name} {seen[name]}")
        for k, packet in enumerate(packet_list):
            if not packet.id.startswith(slug):
                continue  # a station
            update = {"id": new_slug + packet.id[len(slug) :]}
            if packet.name.startswith(name):
                update["name"] = numbered + packet.name[len(name) :]
                update["description"] = _renamed(
                    packet.description, packet.name, update["name"]
                )
            elif packet.name.endswith(f" to {name}"):  # a line of sight
                update["name"] = packet.name[: -len(name)] + numbered
            if packet.label is not None:
                update["label"] = packet.label.model_copy(update={"text": numbered})
            if packet.polyline is not None:
                references = [
                    new_slug + r[len(slug) :] if r == f"{slug}#position" else r
                    for r in packet.polyline.positions.references.values
                ]
                positions = czml3.PositionList(references=references)
                update["polyline"] = packet.polyline.model_copy(
                    update={"positions": positions}
                )
            packet_list[k] = packet.model_copy(update=update)


def _renamed(description, old, new):
    """The default description, with its heading renamed."""
    heading = f"<p><b>{html.escape(old)}</b></p>"
    text = description if isinstance(description, str) else None
    if text is None or not text.startswith(heading):
        return description
    return f"<p><b>{html.escape(new)}</b></p>" + text[len(heading) :]


def _packet_list(item):
    if _is_source(item):
        return czml(item)
    if isinstance(item, (czml3.Document, Packets)):
        return item
    if isinstance(item, list) and all(isinstance(p, czml3.Packet) for p in item):
        return item
    raise TypeError(
        "expected packets from tellurion.viz.czml, a czml3.Document, states, "
        f"a propagation result, an ephemeris or an element set, not "
        f"{type(item).__name__}"
    )


def show(
    *items,
    imagery="offline",
    height=500,
    camera="inertial",
    ion_token=None,
    title=None,
    view=None,
    speed=None,
    playing=False,
    **style,
):
    """Show trajectories on a CesiumJS globe in Jupyter.

    Each series of states, propagation result, ephemeris or element set is
    turned into packets with `czml`, with the style keywords (``name=``,
    ``color=``, ``path=`` and so on); other items, packets or a
    `czml3.Document`, are shown as they are. When several such items have
    no ``name=``, each keeps its own default (the propagator, the object's
    name, or ``orbit``), numbered where two would be the same: ``numerical
    1``, ``numerical 2``. ``imagery=``, ``height=``, ``camera=``,
    ``ion_token=``, ``view=``, ``speed=`` and ``playing=`` go to the
    `CesiumViewer`, and ``title=`` names the document.

    Returns
    -------
    CesiumViewer
        The viewer, to display, add to, or clear.
    """
    packets = [
        czml(item, **{k: v for k, v in style.items() if k in STATION_STYLE})
        if isinstance(item, Station)
        else czml(item, **style)
        if _is_source(item)
        else item
        for item in items
    ]
    if "name" not in style and "id" not in style:
        _number_repeats(packets, items)
    return CesiumViewer(
        *packets,
        imagery=imagery,
        height=height,
        camera=camera,
        ion_token=ion_token,
        title=title,
        view=view,
        speed=speed,
        playing=playing,
    )
