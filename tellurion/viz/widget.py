"""The CesiumViewer widget: CZML on a CesiumJS globe in Jupyter."""

import json
import os
import pathlib

import anywidget
import czml3
import traitlets
from astropy.time import Time

import tellurion as tell
from tellurion.core.posvel import PositionVelocityT

from .czml import Packets, czml, czml_document

# The CesiumJS release the viewer loads from jsDelivr
CESIUM_VERSION = "1.148.1"

IMAGERY = ("offline", "osm", "ion")

CAMERAS = ("inertial", "fixed")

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

    Attributes
    ----------
    camera : str
        ``"inertial"`` or ``"fixed"``; set it to change the view.
    tracked : str
        The id of the object the camera follows, or ``""``; set by `track`
        or by double-clicking an object in the view.
    current_time : `~astropy.time.Time`
        The view's time; see `goto`.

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

    def __init__(
        self,
        *items,
        imagery="offline",
        height=500,
        camera="inertial",
        ion_token=None,
        title=None,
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
        super().__init__(imagery=imagery, height=height, camera=camera)
        self.on_msg(self._on_message)
        self.add(*items)

    @traitlets.validate("camera")
    def _check_camera(self, proposal):
        if proposal["value"] not in CAMERAS:
            raise traitlets.TraitError(
                f"camera must be one of {', '.join(CAMERAS)}, not {proposal['value']!r}"
            )
        return proposal["value"]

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


def _parse(iso):
    """An ISO 8601 UTC string, with or without the Z, as a UTC Time."""
    return Time(iso.rstrip("Z"), format="isot", scale="utc")


def _millisecond(time):
    """A time as ISO 8601 UTC to the millisecond, as CesiumJS reports it."""
    return Time(time, precision=3).utc.isot + "Z"


def _packet_list(item):
    if isinstance(item, PositionVelocityT):
        return czml(item)
    if isinstance(item, (czml3.Document, Packets)):
        return item
    if isinstance(item, list) and all(isinstance(p, czml3.Packet) for p in item):
        return item
    raise TypeError(
        "expected packets from tellurion.viz.czml, a czml3.Document or a "
        f"PositionVelocityT series, not {type(item).__name__}"
    )


def show(
    *items,
    imagery="offline",
    height=500,
    camera="inertial",
    ion_token=None,
    title=None,
    **style,
):
    """Show trajectories on a CesiumJS globe in Jupyter.

    Each `~tellurion.PositionVelocityT` series is turned into packets with
    `czml`, with the style keywords (``name=``, ``color=``, ``path=`` and so
    on); other items, packets or a `czml3.Document`, are shown as they are.
    Several series without names are named ``orbit 1``, ``orbit 2``, and so
    on. ``imagery=``, ``height=``, ``camera=`` and ``ion_token=`` go to the
    `CesiumViewer`, and ``title=`` names the document.

    Returns
    -------
    CesiumViewer
        The viewer, to display, add to, or clear.
    """
    series = [item for item in items if isinstance(item, PositionVelocityT)]
    number = iter(range(1, len(series) + 1))
    packets = []
    for item in items:
        if isinstance(item, PositionVelocityT):
            options = dict(style)
            if len(series) > 1 and "name" not in options:
                options["name"] = f"orbit {next(number)}"
            packets.append(czml(item, **options))
        else:
            packets.append(item)
    return CesiumViewer(
        *packets,
        imagery=imagery,
        height=height,
        camera=camera,
        ion_token=ion_token,
        title=title,
    )
