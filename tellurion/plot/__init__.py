"""Plots of Tellurion results with Matplotlib, and in 3D with Plotly.

Install the plotting dependencies with ``pip install "tellurion[plot]"``, or
``pip install "tellurion[maps]"`` to also draw ground tracks on Cartopy maps.
``import tellurion`` does not import this module or Matplotlib; import it
when you need it::

    import tellurion.plot as tplot

    tplot.plot_elements(result, ["sma", "ecc"])
    tplot.plot_groundtrack(result)
    tplot.plot_skytrack(result, station)
    tplot.plot_observations(result, station)
    tplot.plot_access(result, stations)
    tplot.plot_parametric(result, "ex", "ey", time_ticks=1 * u.day)
    tplot.plot_orbit3d(result)

Each function takes Tellurion objects directly: a
:class:`~tellurion.PropagationResult`, a series of states
(:class:`~tellurion.PositionVelocityT`), or an ephemeris table. Pass ``ax=``
to draw on existing axes, and use the returned axes to customize the plot;
`plot_orbit3d` takes ``fig=`` and returns a Plotly figure.

A propagation result and a series of states also have these plots as
methods of their ``plot`` attribute, named without ``plot_``: for example,
``result.plot.groundtrack()``.
"""

import importlib.util

if importlib.util.find_spec("matplotlib") is None:
    raise ImportError('tellurion.plot needs Matplotlib: pip install "tellurion[plot]"')

from .animation import animate_groundtrack, animate_skytrack, animate_tracks, player
from .elements import plot_elements
from .groundtrack import plot_groundtrack, split_at_antimeridian, visibility_circle
from .orbit3d import animate_orbit3d, plot_orbit3d
from .parametric import plot_parametric
from .passes import plot_access, plot_observations
from .skytrack import plot_skytrack

__all__ = [
    "animate_groundtrack",
    "animate_orbit3d",
    "animate_skytrack",
    "animate_tracks",
    "player",
    "plot_access",
    "plot_elements",
    "plot_groundtrack",
    "plot_observations",
    "plot_orbit3d",
    "plot_parametric",
    "plot_skytrack",
    "split_at_antimeridian",
    "visibility_circle",
]
