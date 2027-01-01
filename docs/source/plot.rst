.. _plotting:

********
Plotting
********

:mod:`tellurion.plot` draws common plots of Tellurion results with
Matplotlib, and orbits in 3D with Plotly, so that looking at an orbit
doesn't take a page of plotting code. Install Matplotlib and Plotly with the
``plot`` extra, or with the ``maps`` extra to also draw ground tracks on
maps with coastlines (see :ref:`plot-cartopy`):

.. code-block:: bash

   python -m pip install "tellurion[plot]"
   python -m pip install "tellurion[maps]"

``import tellurion`` doesn't import the plotting module or Matplotlib;
import it when you need it. Each function takes a
:class:`~tellurion.PropagationResult`, a series of states
(:class:`~tellurion.PositionVelocityT`) or an ephemeris table. It draws on
new axes, or on those given as ``ax=``, and returns the axes for further
changes.

A propagation result and a series of states also have the plots as
methods of their ``plot`` attribute, named without ``plot_``:
``result.plot.groundtrack()`` is ``tplot.plot_groundtrack(result)``, and
``result.plot.skytrack(station)`` is ``tplot.plot_skytrack(result,
station)``. They take the same arguments, and import :mod:`tellurion.plot`
when first used. An ephemeris table, an Astropy ``TimeSeries``, has no
``plot`` attribute of Tellurion's; pass it to the functions instead.

The examples on this page propagate three revolutions of the
:ref:`sample orbit <sample-orbits>` ``leo2``, with the :math:`J_2` to
:math:`J_5` zonal harmonics, every minute:

.. jupyter-execute::

    import numpy as np
    import astropy.units as u
    import tellurion as tell
    import tellurion.plot as tplot

    initial = tell.sample_orbit("leo2").pvt()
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

One element against another
===========================

:func:`~tellurion.plot.plot_parametric` plots one element against another:
the curve the orbit traces through the two elements as it evolves. With
``time_ticks``, ticks cross the curve at that interval, like the ties of a
railroad track, and show how fast the orbit moves along it.

The eccentricity vector shows the long-period motion that the zonal
harmonics cause. Its circular components, ``cex`` and ``cey``, are
:math:`e\cos\omega` and :math:`e\sin\omega`. Over 60 days, the mean
elements from DSST (see the :doc:`tutorials/mean_osculating` tutorial) give:

.. jupyter-execute::

    mean = tell.propagate(initial, np.linspace(0, 60, 241)*u.day,
                          propagator="dsst", forceenv=tell.setgravity(5, 0),
                          state_type="mean", output="pvt")
    ax = tplot.plot_parametric(mean, "cex", "cey", time_ticks=10*u.day)
    ax.set_aspect("equal")

:math:`J_2` turns the line of apsides, so the vector goes round a circle,
here about once a month. :math:`J_3` moves the circle's center off the
origin, to :math:`\omega = 90°`: an orbit started at the center would keep
its eccentricity and perigee, a *frozen orbit*.

Mean elements suit these plots. Osculating elements also oscillate within
each revolution, and sampled less often than that they zigzag across the
plot. Time labels are elapsed time by default, or the UTC date with
``time_labels="absolute"``; ``None`` leaves the ticks unlabeled. An angle
that wraps is drawn with a gap, as in :func:`~tellurion.plot.plot_elements`.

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
    ax = tplot.plot_groundtrack(result, stations=stations, visibility=True)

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

    ax = tplot.plot_groundtrack(result, revolutions=True, time_ticks=30*u.min)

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

Animating a ground track
------------------------

:func:`~tellurion.plot.animate_groundtrack` plays the orbit as a movie: the
satellite moves along its ground track, leaving the track it has flown,
with a clock in the corner. Each frame is a moment of the orbit, evenly
spaced from the first state to the last, and ``duration`` sets how long the
whole orbit takes to play. :func:`~tellurion.plot.player` turns it into a
player with a slider and buttons to play, pause and step:

.. jupyter-execute::

    anim = tplot.animate_groundtrack(result, frames=60, duration=12*u.s,
                                     stations=stations, visibility=True)
    tplot.player(anim)

The player stores each frame as a PNG image with a palette of 64 colors, so
60 frames of a map take a little under 2 MB; ``colors=None`` keeps full
color, and ``dpi=`` sets the resolution. Outside a notebook,
``plt.show()`` plays the animation in a window, and
``anim.save("track.mp4")`` writes a video if ffmpeg is installed.

.. _plot-cartopy:

Maps with Cartopy
-----------------

If `Cartopy <https://scitools.org.uk/cartopy/>`_ is installed, new
ground-track axes are a Plate Carrée map with coastlines, as on this page.
Without it, or with ``map=False``, the track is drawn on plain longitude
and latitude axes with the same limits and labels. Cartopy downloads the
coastline data the first time it draws them. For another projection, pass
Cartopy axes:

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

Sky tracks
==========

:func:`~tellurion.plot.plot_skytrack` shows a satellite's passes as the
station sees them: the sky as a disk, seen looking up, as on a star chart,
with north at the top, east to the left and west to the right, the zenith at
the center and the horizon at the edge. East is on the left because the sky
is seen from below, the mirror image of a map, which is seen from above.
The distance from the center is 90° minus the elevation, and the dashed
circle is the station's ``minimum_elevation``. Each part of the track above
it is a pass, in its own shade, from light for the first to the full color
for the last. A circle marks where each pass rises above the minimum
elevation and a square where it sets. Here are Kokee Park's three passes from
the ground tracks above, with a dot every two minutes:

.. jupyter-execute::

    kokee = stations[1]
    ax = tplot.plot_skytrack(result, kokee, time_ticks=2*u.min)

Each pass runs from west to east, as the orbit is prograde. The first
passes nearly overhead, at about 82°; the next two reach only about 39° and
34°, because each revolution's track crosses about 25° further west. The
states here are a minute apart, so the drawn first pass cuts the corner and
peaks near 70°. A pass begins and ends where the elevation crosses the
minimum, interpolated between states, so even with a sample every minute it
agrees with the visibility events above to within a few seconds.

To follow the passes closely, ask for more states during them, with
``"sample every"`` in the visibility event (see :ref:`pass-sampling`). The
states between passes stay a minute apart, and the first pass now peaks where
it should:

.. jupyter-execute::

    closer = tell.propagate(initial, np.arange(0, 290)*u.min,
                            propagator="brouwer-lyddane",
                            forceenv=tell.setgravity(5, 0), output="pvt",
                            events={"visibility": {"stations": [kokee],
                                                   "sample every": 5*u.s}})
    ax = tplot.plot_skytrack(closer, kokee, time_ticks=2*u.min)

``radec_grid=True`` adds dashed ochre lines of constant right ascension, every two
hours, and declination, every 30°, as the sky stands in the middle of the
first pass, or at ``grid_time``. The hour lines meet at the celestial pole,
due north and as high as the station's latitude:

.. jupyter-execute::

    ax = tplot.plot_skytrack(result, kokee, radec_grid=True)

Azimuth and elevation are geometric, from
:func:`~tellurion.state_to_observation`, with no refraction or aberration.
The grid is computed the same way, with Tellurion's Earth orientation data
and directions fixed in the GCRF, so it lines up with the track; it is not
an apparent-place star chart.

.. _plot-sky-bodies:

The Sun and the Moon
--------------------

``sun=True`` and ``moon=True`` mark the Sun, as a gold disk, and the Moon,
as a grey one, where they are at the grid's time, if above the horizon.
The first pass over Kokee Park is just before midnight local time, so the
Sun is below the horizon and isn't drawn, and the nearly full Moon is high
in the northwest:

.. jupyter-execute::

    ax = tplot.plot_skytrack(result, kokee, radec_grid=True, sun=True, moon=True)

They are Orekit's Sun and Moon, from its planetary ephemeris, seen from the
station as the satellite is, so the Moon's parallax, up to about 1°, is
included. A marker is the body's center, not drawn to scale.

.. _plot-sky-stars:

The stars
---------

``stars=True`` draws the stars above the horizon at the grid's time, as
dots sized by brightness, with names for those brighter than magnitude 1.
It draws stars to magnitude 3, about 170 in the whole sky; a number, such as
``stars=4``, sets the faintest magnitude instead, up to 4. Just before
midnight in Hawaii in January, Orion is near the meridian, Sirius is in the
south-southeast and Canopus is low in the south:

.. jupyter-execute::

    ax = tplot.plot_skytrack(result, kokee, stars=True, moon=True)

The stars are those of the Yale Bright Star Catalogue (Hoffleit and Warren,
1991) brighter than magnitude 4, bundled with Tellurion, with names from the
IAU Catalog of Star Names (IAU Working Group on Star Names, CC BY 4.0). Their
J2000 positions are placed as fixed directions in the GCRF, as the grid's
are, without proper motion: the fastest of them, Alpha Centauri, has moved
about 1.6 minutes of arc since 2000, far less than a dot.

``constellations=True`` adds the constellation figures, as faint lines
joining their stars, under the stars and the track:

.. jupyter-execute::

    ax = tplot.plot_skytrack(result, kokee, stars=True, constellations=True)

The figures are those of d3-celestial (Olaf Frohn, BSD 3-Clause License),
after the IAU's constellation charts, bundled with Tellurion. Of their 757
corners, 322 are stars fainter than magnitude 4, and so not among the
bundled stars, and a few are as faint as magnitude 6.7, so a figure often
bends where no star is drawn. Each line is drawn as the
great-circle arc between its stars, so it curves as the sky does and ends
at the horizon.

Passes over time
================

:func:`~tellurion.plot.plot_access` shows when each station can see the
satellite: one row per station, with a bar for each pass, labeled with the
number of passes and the total time in view. Over a whole day, College Park
sees the satellite too:

.. jupyter-execute::

    day = tell.propagate(initial, np.arange(0, 1441)*u.min,
                         propagator="brouwer-lyddane",
                         forceenv=tell.setgravity(5, 0),
                         events={"visibility": {"stations": stations,
                                                "sample every": 10*u.s}})
    ax = tplot.plot_access(day, stations)

Kokee Park, at 22° latitude, is under the 28.5° orbit's track for a run of
revolutions each day, and sees it for about 51 minutes in seven passes.
College Park, at 39°, is beyond the track, and sees it only low in the south
for about 14 minutes in three passes. A pass's times come from the visibility
events, which the propagator finds exactly; without them, the elevation is
interpolated between states.

:func:`~tellurion.plot.plot_observations` plots what a station observes
against time: any of azimuth, elevation, range and range rate, one axes each,
with the passes shaded. ``pass_index`` zooms to one pass; here is Kokee
Park's first:

.. jupyter-execute::

    axes = tplot.plot_observations(day, kokee,
                                   ("azim", "elev", "range", "rangerate"),
                                   pass_index=0)

With a state every 10 seconds during passes, the curves follow the pass closely. The
satellite climbs to about 82°, where the range is least, about 530 km, and
the range rate passes through zero, from approaching at 6.5 km/s to receding
at the same speed: the swing in Doppler shift a station tracks.

.. _plot-by-eye:

Passes visible by eye
=====================

Only some passes can be seen without instruments: the satellite must be in
sunlight while the station and the air in front of it are dark. Ask for the
``"visible by eye"`` event (see :ref:`visible-by-eye`), and then for
``by_eye=True`` in the plot. On the access timeline, the part of each pass
that can be seen is in full color:

.. jupyter-execute::

    night = tell.propagate(initial, np.arange(0, 1441)*u.min,
                           propagator="brouwer-lyddane",
                           forceenv=tell.setgravity(5, 0),
                           events={"visibility": {"stations": [kokee],
                                                  "sample every": 10*u.s},
                                   "visible by eye": [kokee]})
    ax = tplot.plot_access(night, kokee, by_eye=True)

On the sky track it is a wide line:

.. jupyter-execute::

    ax = tplot.plot_skytrack(night, kokee, by_eye=True)

Of the day's seven passes, one can be seen for most of its length and another
only in its last minute, low in the east. During the other five, the sky is
dark but the satellite is in the Earth's shadow too.

Animating passes
================

:func:`~tellurion.plot.animate_tracks` plays the ground track and each
station's sky together, on one clock: as the satellite crosses a station's
circle on the map, it crosses that station's sky. Under each sky, a line
gives the satellite's elevation and azimuth while it is in view, and the
time to its next rise otherwise. Here are the last five and a quarter hours
of the day above, when the satellite passes over both stations:

.. jupyter-execute::

    states = day.pvt()
    evening = states[states.time >= states.time[0] + 18.75*u.hour]
    anim = tplot.animate_tracks(evening, stations, frames=100,
                                duration=15*u.s, pass_slowdown=10)
    tplot.player(anim)

A pass lasts only a few minutes, so with frames evenly spaced in time, a
pass would get only a frame or two. ``pass_slowdown=10`` runs time ten times
slower while any station can see the satellite: the passes, 26 of the 315
minutes, get 47 of the 100 frames instead of about 8, and the clock says
"slowed 10×" while they play.
:func:`~tellurion.plot.animate_skytrack` animates one station's sky alone,
and :func:`~tellurion.plot.animate_groundtrack` also takes
``pass_slowdown``, for the passes over its ``stations``.

With ``radec_grid=True``, the animated skies' right ascension and
declination lines turn with the sky: a grid more than ``grid_refresh`` out
of date, 10 minutes by default, is redrawn for the frame's time, so it is
never more than 2.5° off, whether a pass lasts minutes or, in medium Earth
orbit, hours. The Sun and the Moon, with ``sun=True`` and ``moon=True``,
the stars, with ``stars=True``, and the constellations, with
``constellations=True``, move by the same rule.

The evening's states are taken from ``day`` rather than propagated from
18.75 hours: a propagation's result begins with the initial state, at the
epoch, and an animation would spend most of its frames on the hours between.
To animate such a result, pass ``skip_gaps=1*u.hour``: gaps between states
longer than that get no frames, and the clock jumps across them.

Orbits in 3D
============

:func:`~tellurion.plot.plot_orbit3d` draws an orbit around the Earth in 3D,
with Plotly. Turn it with the mouse, zoom with the scroll wheel, and hover
over the orbit for the time and position. By default it is drawn in the
states' own inertial frame, the one their ``frame`` names, where the three
revolutions nearly close on themselves:

.. jupyter-execute::
    :hide-code:

    import plotly.io as pio
    pio.renderers.default = "notebook_connected"

.. jupyter-execute::

    print(result.pvt().frame.axes)
    fig = tplot.plot_orbit3d(result, name="leo2")
    fig

The Earth is an ellipsoid with lines of latitude and longitude every 30°.
With Cartopy installed, it has coastlines, and its land and water are
filled in the colors of the filled ground-track maps, with the orbit in the
same dark purple as their track; ``land=`` and ``water=`` change the fills,
and ``land=None`` leaves the Earth all water blue. In the inertial frame it
is drawn turned as it stands at the first state, with the same Earth
orientation as the ground tracks, so the orbit starts over the right place.
The Earth turns under the orbit about 15° an hour, so later in the orbit the
drawn Earth is behind.

With ``frame="earth-fixed"`` the orbit is drawn in the ITRF, which turns
with the Earth, so each revolution crosses the equator further west, as the
ground track does:

.. jupyter-execute::

    fig = tplot.plot_orbit3d(result, frame="earth-fixed", name="leo2")
    fig

The axes are labeled with the frame. States in an Earth-centered inertial
frame, such as EME2000, GCRF or TEME, are drawn in it, with the Earth turned
into it; states in another frame, such as one centered on the Moon, are
drawn in the GCRF, so that the Earth is at the center.

Pass ``fig=`` to add another orbit to a figure, in the figure's frame; the
Earth is drawn once, and each orbit gets its own color. Save a figure as a
page that works without Python with ``fig.write_html("orbit.html")``.

:func:`~tellurion.plot.animate_orbit3d` animates an orbit in 3D: a marker
flies along the faint orbit, drawing it as it goes, with a clock, a play
button and a time slider, and the figure can be turned while it plays. In
an inertial frame the Earth turns under the orbit: whenever it is more than
``earth_refresh``, 10 minutes by default, out of date, it is redrawn as it
stands at the frame's time, so it is never more than 2.5° off. Here is the
first revolution:

.. jupyter-execute::

    states = result.pvt()
    period = tell.elementval(states[0], "period")
    first = states[states.time <= states.time[0] + period]
    tplot.animate_orbit3d(first, frames=60, name="leo2")

Each redraw adds the whole Earth to the figure, so while the Earth turns
its surface is drawn every 3° rather than every degree; even so, a long
span makes a large page, a few megabytes for a few revolutions in low Earth
orbit. With ``earth_refresh=None`` the Earth stands as it was at the first
state, and in the Earth-fixed frame it stands still, so neither adds to the
figure as the animation runs.

API Reference
=============

.. autofunction:: tellurion.plot.plot_elements

.. autofunction:: tellurion.plot.plot_groundtrack

.. autofunction:: tellurion.plot.plot_parametric

.. autofunction:: tellurion.plot.plot_skytrack

.. autofunction:: tellurion.plot.plot_access

.. autofunction:: tellurion.plot.plot_observations

.. autofunction:: tellurion.plot.plot_orbit3d

.. autofunction:: tellurion.plot.animate_orbit3d

.. autofunction:: tellurion.plot.animate_groundtrack

.. autofunction:: tellurion.plot.animate_skytrack

.. autofunction:: tellurion.plot.animate_tracks

.. autofunction:: tellurion.plot.player

.. autofunction:: tellurion.plot.split_at_antimeridian

.. autofunction:: tellurion.plot.visibility_circle

.. autoclass:: tellurion.core.plotaccess.PlotAccessor
   :members:
