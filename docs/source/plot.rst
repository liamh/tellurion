.. _plotting:

********
Plotting
********

:mod:`tellurion.plot` draws common plots of Tellurion results with
Matplotlib, so that looking at an orbit doesn't take a page of plotting
code. Install Matplotlib with the ``plot`` extra, or with the ``maps`` extra
to also draw ground tracks on maps with coastlines (see
:ref:`plot-cartopy`):

.. code-block:: bash

   python -m pip install "tellurion[plot]"
   python -m pip install "tellurion[maps]"

``import tellurion`` doesn't import the plotting module or Matplotlib;
import it when you need it. Each function takes a
:class:`~tellurion.PropagationResult`, a series of states
(:class:`~tellurion.PositionVelocityT`) or an ephemeris table. It draws on
new axes, or on those given as ``ax=``, and returns the axes for further
changes.

The examples on this page propagate three revolutions of the
:ref:`sample orbit <sample-orbits>` ``leo2``, with the :math:`J_2` to
:math:`J_5` zonal harmonics, every minute:

.. jupyter-execute::

    import numpy as np
    import astropy.units as u
    import tellurion as tell
    import tellurion.plot as tplot

    initial = tell.pvt(tell.sample_orbit("leo2"))
    result = tell.propagate(initial, np.arange(0, 290)*u.min,
                            propagator="brouwer-lyddane",
                            forceenv=tell.setgravity(5, 0), output="pvt")

Orbital elements over time
==========================

:func:`~tellurion.plot.plot_elements` draws one panel per element, sharing
the time axis. Names are those of :func:`~tellurion.elementval`, so
Keplerian, equinoctial and circular elements and derived quantities such as
``altper`` can be plotted:

.. jupyter-execute::

    axes = tplot.plot_elements(result, ["sma", "ecc", "raan", "argper"])

Under :math:`J_2`, the osculating semimajor axis oscillates twice a
revolution and the eccentricity once, while the node drifts west.

Time is measured from the first state, in minutes, hours or days according
to the span; ``time="absolute"`` plots UTC dates instead. An angle that
wraps, from 360° to 0° for example, is drawn with a gap rather than a line
across the panel. To compare runs, draw them on the same axes:

.. jupyter-execute::

    kepler = tell.propagate(initial, np.arange(0, 290)*u.min,
                            propagator="keplerian", output="pvt")
    ax = tplot.plot_elements(result, "raan", label="Brouwer-Lyddane (J2-J5)")
    tplot.plot_elements(kepler, "raan", ax=ax, label="Keplerian")
    ax.legend();

Ground tracks
=============

:func:`~tellurion.plot.plot_groundtrack` plots the geodetic latitude and
longitude of the point below the satellite, from
:func:`~tellurion.earth_fixed_to_geodetic`. The track is split where it
crosses the ±180° meridian, so no line runs across the map. A circle marks
the first state and a square the last, so the direction of travel shows;
``start_marker=False`` and ``end_marker=False`` turn them off. Ground stations
are marked and labeled, and ``visibility=True`` draws each one's visibility
circle, dashed:

.. jupyter-execute::

    stations = [
        tell.Station(tell.lla(38.99*u.deg, -76.94*u.deg, 50*u.m), "College Park"),
        tell.Station(tell.lla(22.13*u.deg, -159.67*u.deg, 1170*u.m), "Kokee Park"),
    ]
    ax = tplot.plot_groundtrack(result, stations=stations, visibility=True,
                                cartopy=False)

While the track is inside a station's circle, the satellite is above the
station's ``minimum_elevation``, 10° by default, so each crossing is a pass.
In these three orbits the track passes through Kokee Park's circle, in
Hawaii, but not College Park's. The visibility events from propagation (see
:ref:`ground-station-visibility`) agree:

.. jupyter-execute::

    passes = tell.propagate(initial, np.arange(0, 290)*u.min,
                            propagator="brouwer-lyddane",
                            forceenv=tell.setgravity(5, 0),
                            events={"visibility": stations})
    for name, transitions in passes.events["visibility"].items():
        if transitions is None:
            print(f"{name}: no passes")
        else:
            print(f"{name}: rises (ny) and sets (yn)")
            transitions["time", f"{name} visibility"].pprint_all()

The circle is computed by :func:`~tellurion.plot.visibility_circle` for the
track's mean altitude, treating the Earth as a sphere with the ellipsoid's
radius at the station. It is close for a near-circular orbit, within a
fraction of a degree in low Earth orbit, but an eccentric orbit's altitude,
and so its circle, changes around the orbit.

Each revolution's track crosses the equator about 25° west of the last,
as the Earth turns under the orbit. See :doc:`tutorials/ground_tracks` for
the track's shape explained and checked.

Time along the track
--------------------

``time_ticks`` puts a dot on the track at an interval from the first
state, labeled with the time since then; ``time_labels="absolute"`` labels
them with the UTC time instead, and ``time_labels=None`` leaves them
unlabeled. ``revolutions=True`` draws each revolution in its own shade of
the track's color, from light for the first to the full color for the last:

.. jupyter-execute::

    ax = tplot.plot_groundtrack(result, revolutions=True,
                                time_ticks=30*u.min, cartopy=False)

A revolution here is one orbital period, counted from the first state:

.. jupyter-execute::

    tell.elementval(result.pvt()[0], "period").to(u.min)

That's the Keplerian period of the first state's osculating elements.
Perturbations such as J2 make the real period differ a little, so over many
revolutions the shading drifts from where each revolution begins.

Sample often enough that the track moves less than 180° of longitude
between states: every few minutes in low Earth orbit. That also keeps the
interpolated time ticks close to the track. If the propagation used a
non-default :ref:`Earth model <earth-model>`, pass
``earth_model=env.earth_model`` so that the latitudes use the same
ellipsoid.

.. _plot-cartopy:

Maps with Cartopy
-----------------

Without Cartopy, the track is drawn on plain longitude and latitude axes,
as above. If `Cartopy <https://scitools.org.uk/cartopy/>`_ is installed,
new ground-track axes are a Plate Carrée map with coastlines, unless
``cartopy=False`` is given. Cartopy downloads the coastline data the first
time it draws them. For another projection, pass Cartopy axes:

.. not run: needs Cartopy, which downloads coastline data the first time it draws them

.. code-block:: python

    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(subplot_kw={"projection": ccrs.Robinson()})
    ax.set_global()
    ax.coastlines()
    tplot.plot_groundtrack(result, ax=ax)

Cartopy isn't part of the ``plot`` extra, because it is a larger install;
the ``maps`` extra adds it.

API Reference
=============

.. autofunction:: tellurion.plot.plot_elements

.. autofunction:: tellurion.plot.plot_groundtrack

.. autofunction:: tellurion.plot.split_at_antimeridian

.. autofunction:: tellurion.plot.visibility_circle
