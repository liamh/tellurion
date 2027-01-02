"""The ``.plot`` accessor of propagation results and state series."""


class PlotAccessor:
    """Plots of a propagation result or a series of states.

    Reached as ``result.plot`` or ``states.plot``. Each method calls the
    `tellurion.plot` function of the same name, with ``plot_`` dropped,
    passing these states first and every other argument unchanged, and
    returns what it returns. For example, ``result.plot.groundtrack()`` is
    ``tellurion.plot.plot_groundtrack(result)``, and
    ``result.plot.skytrack(station, radec_grid=True)`` is
    ``tellurion.plot.plot_skytrack(result, station, radec_grid=True)``.

    ``import tellurion`` doesn't import `tellurion.plot` or Matplotlib: the
    first plot does, so install the ``plot`` extra to use these.

    ``cesium()`` shows the trajectory on a CesiumJS globe instead, with
    `tellurion.viz.show`; it needs the ``viz`` extra.
    """

    def __init__(self, source):
        self._source = source

    def __repr__(self):
        names = ", ".join((*_PLOTS, "cesium"))
        return f"<plots of {type(self._source).__name__}: {names}>"

    def __dir__(self):
        return [*super().__dir__(), *_PLOTS, "cesium"]

    def _call(self, function, *args, **kwargs):
        import tellurion.plot  # noqa: PLC0415 (Matplotlib only when plotting)

        return getattr(tellurion.plot, function)(self._source, *args, **kwargs)

    def elements(self, *args, **kwargs):
        """Orbital elements over time: `tellurion.plot.plot_elements`."""
        return self._call("plot_elements", *args, **kwargs)

    def parametric(self, *args, **kwargs):
        """One element against another: `tellurion.plot.plot_parametric`."""
        return self._call("plot_parametric", *args, **kwargs)

    def groundtrack(self, *args, **kwargs):
        """The ground track: `tellurion.plot.plot_groundtrack`."""
        return self._call("plot_groundtrack", *args, **kwargs)

    def skytrack(self, *args, **kwargs):
        """Passes on a station's sky: `tellurion.plot.plot_skytrack`."""
        return self._call("plot_skytrack", *args, **kwargs)

    def observations(self, *args, **kwargs):
        """Range and elevation from a station: `tellurion.plot.plot_observations`."""
        return self._call("plot_observations", *args, **kwargs)

    def access(self, *args, **kwargs):
        """When stations can see the satellite: `tellurion.plot.plot_access`."""
        return self._call("plot_access", *args, **kwargs)

    def orbit3d(self, *args, **kwargs):
        """The orbit in 3D, with Plotly: `tellurion.plot.plot_orbit3d`."""
        return self._call("plot_orbit3d", *args, **kwargs)

    def animate_groundtrack(self, *args, **kwargs):
        """An animated ground track: `tellurion.plot.animate_groundtrack`."""
        return self._call("animate_groundtrack", *args, **kwargs)

    def animate_skytrack(self, *args, **kwargs):
        """An animated sky track: `tellurion.plot.animate_skytrack`."""
        return self._call("animate_skytrack", *args, **kwargs)

    def animate_tracks(self, *args, **kwargs):
        """Ground and sky tracks animated together: `tellurion.plot.animate_tracks`."""
        return self._call("animate_tracks", *args, **kwargs)

    def animate_orbit3d(self, *args, **kwargs):
        """The orbit animated in 3D: `tellurion.plot.animate_orbit3d`."""
        return self._call("animate_orbit3d", *args, **kwargs)

    def cesium(self, *args, **kwargs):
        """The trajectory on a CesiumJS globe: `tellurion.viz.show`.

        Other items to show with it come first, then the keywords of
        `~tellurion.viz.show`: ``result.plot.cesium(other, color="red")``.
        """
        import tellurion.viz  # noqa: PLC0415 (czml3 and anywidget only here)

        return tellurion.viz.show(self._source, *args, **kwargs)


# The plots, as the accessor's method names, in the order of the Plotting page
_PLOTS = (
    "elements",
    "parametric",
    "groundtrack",
    "skytrack",
    "observations",
    "access",
    "orbit3d",
    "animate_groundtrack",
    "animate_skytrack",
    "animate_tracks",
    "animate_orbit3d",
)
