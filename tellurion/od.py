"""Orbit determination: from a station's measurements to an orbit.

``import tellurion`` does not import this module; import it when you need
it::

    from tellurion import od

    obs = od.Measurements(times, station, azim=azim, elev=elev)

Importing it does not start Java.
"""

from tellurion.core.measurements import Measurements

__all__ = ["Measurements"]
