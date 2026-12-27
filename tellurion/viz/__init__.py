"""Orbits in 3D in CesiumJS, through CZML (optional).

`czml` turns a series of states into CZML packets, the JSON that CesiumJS
reads; `czml_document` gathers packets into a document with a clock, and
`write_czml` saves it. Open the file in any CesiumJS viewer, such as
https://sandcastle.cesium.com, or show it with czml3's ``Document.to_html``.

Install with the ``viz`` extra::

    python -m pip install "tellurion[viz]"

``import tellurion`` doesn't import this module or czml3.
"""

try:
    import czml3
except ImportError as exc:  # pragma: no cover - exercised in a subprocess test
    raise ImportError(
        'tellurion.viz needs czml3: python -m pip install "tellurion[viz]"'
    ) from exc

from .czml import czml, czml_document, write_czml

__all__ = ["czml", "czml_document", "write_czml"]
