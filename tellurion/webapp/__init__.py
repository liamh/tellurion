"""Standard selectors for web apps that use Tellurion, built on Streamlit (optional).

A selector draws itself where it is called, lets the app's user build any
number of named items, and returns them::

    from tellurion.webapp import orbit_selector

    for orbit in orbit_selector():
        result = tell.propagate(orbit.given, 90 * u.min)

Install with the ``webapp`` extra::

    python -m pip install "tellurion[webapp]"

``import tellurion`` doesn't import this module or Streamlit.
"""

try:
    import streamlit
except ImportError as exc:  # pragma: no cover - exercised in a subprocess test
    raise ImportError(
        f'tellurion.webapp needs {exc.name}: python -m pip install "tellurion[webapp]"'
    ) from exc

from .collection import TELLURION_LOCK
from .orbits import Orbit, Satellite, orbit_selector

__all__ = ["TELLURION_LOCK", "Orbit", "Satellite", "orbit_selector"]
