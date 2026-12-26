"""Plots of Tellurion results with Matplotlib.

Install the plotting dependencies with ``pip install "tellurion[plot]"``, or
``pip install "tellurion[maps]"`` to also draw ground tracks on Cartopy maps.
``import tellurion`` does not import this module or Matplotlib; import it
when you need it::

    import tellurion.plot as tplot

    tplot.plot_elements(result, ["sma", "ecc"])
    tplot.plot_groundtrack(result)

Each function takes Tellurion objects directly: a
:class:`~tellurion.PropagationResult`, a series of states
(:class:`~tellurion.PositionVelocityT`), or an ephemeris table. Pass ``ax=``
to draw on existing axes, and use the returned axes to customize the plot.
"""

import importlib.util

if importlib.util.find_spec("matplotlib") is None:
    raise ImportError('tellurion.plot needs Matplotlib: pip install "tellurion[plot]"')

from .elements import plot_elements
from .groundtrack import plot_groundtrack, split_at_antimeridian, visibility_circle

__all__ = [
    "plot_elements",
    "plot_groundtrack",
    "split_at_antimeridian",
    "visibility_circle",
]
