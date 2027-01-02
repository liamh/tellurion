"""Standard selectors for Tellurion web apps, built on Streamlit (#381).

Each selector draws itself where it is called, lets the user build any number
of named items, and returns them::

    from toolkit import orbit_selector

    for orbit in orbit_selector():
        result = tell.propagate(orbit.given, times)

See ``README.md`` in this folder for the pattern they share.
"""

from toolkit.collection import TELLURION_LOCK
from toolkit.orbits import Orbit, Satellite, orbit_selector

__all__ = ["TELLURION_LOCK", "Orbit", "Satellite", "orbit_selector"]
