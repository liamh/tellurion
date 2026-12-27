"""The CesiumViewer widget: CZML on a CesiumJS globe in Jupyter."""

import json
import os
import pathlib

import anywidget
import czml3
import traitlets

from tellurion.core.posvel import PositionVelocityT

from .czml import Packets, czml, czml_document

# The CesiumJS release the viewer loads from jsDelivr
CESIUM_VERSION = "1.148.1"

IMAGERY = ("offline", "osm", "ion")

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
    ion_token : str, optional
        A Cesium ion access token, for ``imagery="ion"``.
    name : str, optional
        The document's name.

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

    def __init__(
        self, *items, imagery="offline", height=500, ion_token=None, name=None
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
        self._name = name
        self._items = []
        super().__init__(imagery=imagery, height=height)
        self.on_msg(self._on_message)
        self.add(*items)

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
            document = czml_document(*lists, name=self._name)
        return json.loads(document.dumps())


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


def show(*items, imagery="offline", height=500, ion_token=None, name=None, **style):
    """Show trajectories on a CesiumJS globe in Jupyter.

    Each `~tellurion.PositionVelocityT` series is turned into packets with
    `czml`, with the style keywords (``name=``, ``color=``, ``path=`` and so
    on); other items, packets or a `czml3.Document`, are shown as they are.
    Several series without names are named ``orbit 1``, ``orbit 2``, and so
    on.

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
        *packets, imagery=imagery, height=height, ion_token=ion_token, name=name
    )
