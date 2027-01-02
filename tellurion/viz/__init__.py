"""Orbits in 3D in CesiumJS, through CZML (optional).

`show` puts trajectories on a CesiumJS globe in Jupyter, in a
`CesiumViewer`. `czml` turns a series of states into CZML packets, the JSON
that CesiumJS reads; `czml_document` gathers packets into a document with a
clock, and `write_czml` saves it for any other CesiumJS viewer.

Install with the ``viz`` extra::

    python -m pip install "tellurion[viz]"

``import tellurion`` doesn't import this module, czml3 or anywidget.
"""

try:
    import anywidget
    import czml3
except ImportError as exc:  # pragma: no cover - exercised in a subprocess test
    raise ImportError(
        f'tellurion.viz needs {exc.name}: python -m pip install "tellurion[viz]"'
    ) from exc

from .czml import czml, czml_document, write_czml
from .widget import CesiumViewer, show

__all__ = ["CesiumViewer", "czml", "czml_document", "show", "write_czml"]
