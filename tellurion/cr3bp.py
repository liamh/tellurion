"""The circular restricted three-body problem (CR3BP).

A spacecraft moves in the gravity of two bodies, such as the Earth and the
Moon, that go around each other in circles. ``import tellurion`` does not
import this module; import it when you need it::

    from tellurion import cr3bp

    halos = cr3bp.periodic_orbits("earth-moon", "halo", point="L2", branch="S")
    orbit = halos[0]
    path = cr3bp.propagate(orbit, np.linspace(0, 1, 200) * orbit.period)
"""

from tellurion.core.cr3bp import SYSTEMS, StateT, System, propagate
from tellurion.core.periodic_orbits import PeriodicOrbitT, periodic_orbits

__all__ = [
    "SYSTEMS",
    "PeriodicOrbitT",
    "StateT",
    "System",
    "periodic_orbits",
    "propagate",
]
