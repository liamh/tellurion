.. _viz:

*****************
Orbits in Cesium
*****************

:mod:`tellurion.viz` shows orbits on a 3D globe with
`CesiumJS <https://cesium.com/platform/cesiumjs/>`_, with imagery, a timeline
and an animation clock, in Jupyter. It hands the trajectories to CesiumJS as
CZML (see `Orbits as CZML files`_), written with
`czml3 <https://github.com/Stoops-ML/czml3>`_, and shows them with an
`anywidget <https://anywidget.dev>`_ widget; install both with the ``viz``
extra:

.. code-block:: bash

   python -m pip install "tellurion[viz]"

The :doc:`tutorials/visualizing_orbits` tutorial works through eclipses,
orbits drifting apart and a pass over a ground station on the globe, and
:doc:`tutorials/station_geometry` draws shapes of its own on it.
``import tellurion`` doesn't import :mod:`tellurion.viz`, czml3 or anywidget.
For a 3D look that needs neither a kernel nor network access once drawn,
:func:`~tellurion.plot.plot_orbit3d` draws with Plotly instead (see
:doc:`plot`).

Showing orbits in Jupyter
=========================

:func:`~tellurion.viz.show` puts what :func:`~tellurion.propagate` returned
on the globe in a notebook cell. The examples on this page propagate three
revolutions of the :ref:`sample orbit <sample-orbits>` ``leo2``, every
minute:

.. not run: the viewer needs a live Jupyter kernel and a browser

.. code-block:: python

    import numpy as np
    import astropy.units as u
    import tellurion as tell
    import tellurion.viz as viz

    initial = tell.pvt(tell.sample_orbit("leo2"))
    result = tell.propagate(initial, np.arange(0, 290)*u.min,
                            propagator="brouwer-lyddane",
                            forceenv=tell.setgravity(5, 0), output="pvt")
    viewer = viz.show(result, name="leo2", color="#7b3294")
    viewer

``result.plot.cesium(name="leo2", color="#7b3294")`` does the same, beside
the result's other plots (see :doc:`plot`). Here is that viewer, saved as a web page with ``viewer.save_html`` (see
`Saving a web page`_) while these docs were built; turn it, zoom it and play
it as in Jupyter:

.. jupyter-execute::
    :hide-code:

    import os
    import tempfile

    import numpy as np
    import astropy.units as u
    import tellurion as tell
    import tellurion.viz as viz

    _initial = tell.pvt(tell.sample_orbit("leo2"))
    _result = tell.propagate(_initial, np.arange(0, 290)*u.min,
                             propagator="brouwer-lyddane",
                             forceenv=tell.setgravity(5, 0), output="pvt")
    _viewer = viz.show(_result, name="leo2", color="#7b3294",
                       title="Three revolutions of leo2")
    # conf.py names the folder the docs build copies to the site; run
    # anywhere else, the page goes to a temporary folder
    if os.environ.get("TELLURION_DOCS_PAGES"):
        _viewer.save_html(os.path.join(os.environ["TELLURION_DOCS_PAGES"],
                                       "cesium_leo2.html"))
    else:
        with tempfile.TemporaryDirectory() as _folder:
            _viewer.save_html(os.path.join(_folder, "cesium_leo2.html"))

.. raw:: html

   <iframe src="cesium_leo2.html" title="The leo2 orbit on a CesiumJS globe"
           style="width: 100%; height: 500px; border: 0;" loading="lazy"
           allowfullscreen></iframe>

Drag to turn the globe, scroll to zoom, and press play on the dial, or drag
the timeline, to fly the satellite along its orbit; click it for its name,
the propagator and its osculating elements at the start. ``viewer.add(...)``
shows more orbits in the same view, keeping its time and camera, and
``viewer.clear()`` removes them. ``name=`` and the other style keywords,
such as ``color=``, go to :func:`~tellurion.viz.czml`, and ``title=`` names
the document.

What you can show
-----------------

:func:`~tellurion.viz.show`, :func:`~tellurion.viz.czml` and
``viewer.add`` take any of these, as many as you like:

- a :class:`~tellurion.PropagationResult`, from ``output="pvt"``: its
  samples, named after its propagator. When it stopped early, at an
  altitude event for example, the trajectory ends at the stop, not at the
  last sample before it. A result from ``mode="callback"`` keeps no samples
  to show.
- a :class:`~tellurion.PropagationEphemeris`, ``result.trajectory`` from
  ``mode="ephemeris"``: sampled evenly from its start to its end, 120 times
  a period unless ``step=`` says otherwise.
- a :class:`~tellurion.MeanElementSetT`, such as one from Space-Track:
  propagated with SGP4 from its epoch for one period, or ``duration=``, and
  named after the object.
- a series of states, :class:`~tellurion.PositionVelocityT`, or an
  ephemeris table.
- a :class:`~tellurion.Station`: a point and a label at the station.

Unnamed orbits keep those names, numbered where two would be the same, so
that each has its own id. A multibody result, in the solar system
barycentre's frame, is shown around the Earth like any other.

Ground tracks and the Earth-fixed frame
---------------------------------------

``ground_track=True`` adds the satellite's ground track: the point below it
on the WGS84 ellipsoid, which is CesiumJS's Earth, drawing its path over the
ground:

.. not run: the viewer needs a live Jupyter kernel and a browser

.. code-block:: python

    viz.show(result, name="leo2", color="#7b3294", ground_track=True)

The ground track is computed in tellurion, in the Earth-fixed ITRF, at the
same times as the orbit; its id is the orbit's with ``-ground-track``
added, ``leo2-ground-track`` here.

The orbit itself is written in the inertial GCRF unless ``frame="fixed"``,
which writes it in the ITRF instead. Either way, the satellite is over the
same place on the Earth, to within a few hundred meters: CesiumJS turns
inertial positions to the rotating Earth with no Earth orientation
parameters, taking UT1 to be UTC, which can be 0.9 s apart, during which
the Earth turns by about 400 m at the equator. tellurion turns fixed
positions with the IERS data, so they are exact. Choose ``frame="fixed"``
when that matters, as for passes over a station, and to draw the path as it
looks from the turning Earth: a curve that winds around it, best seen with
``camera="fixed"``:

.. not run: the viewer needs a live Jupyter kernel and a browser

.. code-block:: python

    viz.show(result, name="leo2", frame="fixed", camera="fixed")

Eclipses, stations and lines of sight
-------------------------------------

A result propagated with eclipse and visibility events (see
:ref:`ground-station-visibility`) shows them:

.. not run: the viewer needs a live Jupyter kernel and a browser

.. code-block:: python

    kokee = tell.Station(tell.lla(22.13*u.deg, -159.67*u.deg, 1170*u.m),
                         "Kokee Park")
    college_park = tell.Station(tell.lla(38.99*u.deg, -76.94*u.deg, 50*u.m),
                                "College Park")
    events = {"eclipse": [True, True], "visibility": [kokee, college_park]}
    passes = tell.propagate(initial, np.arange(0, 290)*u.min, events=events,
                            output="pvt")
    viz.show(passes, name="leo2", stations=[kokee, college_park])

The satellite's point is yellow in sunlight, orange in the Earth's
penumbra and grey in its umbra, changing at the eclipse events' times;
``eclipse_colors=`` changes the colors, and ``eclipse=False`` keeps the
orbit's own. ``stations=`` shows the stations, each where Orekit puts it
for visibility, and, for each station with visibility events, a line from
the station to the satellite while the station can see it, from the
events' rise and set times. Here Kokee Park, in Hawaii, sees three passes,
and College Park none, so it has no line. A station alone, such as
``viz.show(passes, kokee)``, is shown without lines.

``elevation_mask=True`` shows each station's elevation mask: a translucent
cone from the station around its zenith, opening down to its
``minimum_elevation``, 10° above the horizon by default. The satellite is
in view while it's inside the cone, which is when the line of sight
shows:

.. not run: the viewer needs a live Jupyter kernel and a browser

.. code-block:: python

    viz.show(passes, name="leo2", stations=[kokee], elevation_mask=True,
             frame="fixed", camera="fixed")

The cone reaches 1000 km above the station unless ``mask_height=`` says
otherwise. It's straight, as elevation is measured, so a low mask makes a
wide, flat cone: at 10°, 1000 km up, it's about 11,300 km across.

Driving the view from Python
----------------------------

The viewer and Python share the view's camera, the object it follows and
its time, each way:

.. not run: the viewer needs a live Jupyter kernel and a browser

.. code-block:: python

    viewer.goto("2026-01-01T12:00")   # the clock jumps to 12:00 UTC
    viewer.track("leo2")              # the camera follows the satellite
    viewer.track()                    # and stops
    viewer.camera = "fixed"           # the camera turns with the Earth

The camera starts inertial: it keeps still among the stars, and the Earth
turns under the orbits, as in :func:`~tellurion.plot.animate_orbit3d`'s
inertial view. Earth-fixed, it turns with the Earth, as for ground tracks
and stations. The button at the top left switches between them, and
``viewer.camera`` follows it. Double-clicking an object follows it too, and
sets ``viewer.tracked`` to its id.

``viewer.current_time`` is the view's time, as an Astropy
:class:`~astropy.time.Time` in UTC; the browser reports it about four times
a second as the clock runs, so pause the animation at a moment of interest
and look up the state there:

.. not run: the viewer needs a live Jupyter kernel and a browser

.. code-block:: python

    state = result.trajectory.at(viewer.current_time).states

with a result propagated with ``mode="ephemeris"``, which keeps a
trajectory to query between the samples. ``viewer.goto`` takes any time
:func:`~tellurion.abstime` takes, within the span shown.

Setting up a view to show again
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The browser also reports where the camera is, ``viewer.view``, the clock's
speed, ``viewer.speed``, and whether it's running, ``viewer.playing``. To
show a view again, as for a class or a talk, set it up by hand: turn and
zoom the globe, move the clock to the moment, and set the speed on the
dial. Then print the settings, in a cell of their own:

.. not run: the viewer needs a live Jupyter kernel and a browser

.. code-block:: python

    print(repr(viewer.current_time.isot))
    print(viewer.view)
    print(viewer.speed)

``view`` is a dictionary of three-number lists, the camera's
``"position"`` in meters and the ``"direction"`` it looks along and its
``"up"``, in the Earth-fixed frame. Printed, the settings outlive the
kernel: paste them into the notebook, and pass them to
:func:`~tellurion.viz.show` to start there:

.. not run: the viewer needs a live Jupyter kernel and a browser

.. code-block:: python

    time = "2026-03-16T14:28:58.796"
    view = {
        "position": [-501879.079, -9926602.901, 2689097.229],
        "direction": [0.295202762, 0.92562524, 0.236797898],
        "up": [0.373244096, -0.339872967, 0.863235316],
    }
    demo = viz.show(result, camera="fixed", view=view, speed=20)
    demo.goto(time)
    demo

Within one session, ``viz.show(result, view=viewer.view,
speed=viewer.speed)`` works without printing. Give the new viewer a name
of its own, such as ``demo``: code that uses ``viewer``, such as a
tickbox's handler, goes on driving the first. The
:doc:`tutorials/visualizing_orbits` tutorial has a view recorded this way.
``playing=True`` starts the clock running. The settings can also be set on
a viewer already shown: ``viewer.view = view``,
``viewer.speed = 10``, ``viewer.playing = True``. In the inertial view,
the camera keeps still among the stars, so it moves in the Earth-fixed
frame as time passes: go to the same time as well as the same view.
:meth:`~tellurion.viz.CesiumViewer.save_html` keeps all of them, so a page
saved from the viewer opens as it was.

The viewer loads CesiumJS from a CDN, so the browser needs network access,
but no Cesium account (see `Imagery`_).

The viewer shows nothing where no kernel runs it, as in a notebook rendered
on GitHub; save it as a web page to look at it elsewhere.

Imagery
-------

``imagery=`` chooses the picture of the Earth on the globe:

.. list-table::
   :header-rows: 1

   * - ``imagery=``
     - Imagery
     - Account
   * - ``"offline"``, the default
     - Natural Earth II, a set of image tiles that ships with CesiumJS
     - none
   * - ``"osm"``
     - OpenStreetMap's street map, from its tile servers
     - none
   * - ``"ion"``
     - Cesium ion's world imagery: satellite and aerial photographs
     - a free `Cesium ion <https://ion.cesium.com/signup>`_ account's token

Natural Earth II covers the whole Earth but is coarse when you zoom in close,
to a region or a ground station; that detail is what Cesium ion's imagery
adds. Give the token as ``ion_token=``, in the ``CESIUM_ION_TOKEN``
environment variable, or with :func:`~tellurion.set_credentials`; in a
notebook, the viewer asks for it if none is set (see :doc:`credentials`).
The token is sent to the browser but isn't saved with the notebook.

Saving a web page
-----------------

``viewer.save_html`` writes the view as one HTML file, with the CZML and the
viewer inside it, which works without Python: open it from disk, put it on
a web server, or send it to someone.

.. not run: writes a file in the current directory

.. code-block:: python

    viewer.save_html("leo2.html")

The page fills the browser's window and opens where the view is: at its
time, with its camera mode and the object it follows. It loads CesiumJS
from jsDelivr, so it needs network access. A viewer with
``imagery="ion"`` is saved with the offline imagery, since the token isn't
written to the file.

Orbits as CZML files
====================

You don't need this section to show orbits in Jupyter or to save a web
page: the viewer does both for you. It's for taking the orbits beyond
tellurion, for example to:

- show them in your own CesiumJS web page or application, such as a
  mission website or a course page;
- send them to someone who doesn't use Python, who can drop the file on
  `Cesium Sandcastle <https://sandcastle.cesium.com>`_ in a browser;
- combine them with other objects in one scene, such as aircraft,
  vehicles or ground assets that another program wrote for Cesium;
- keep a scenario as one file, to reload later or compare with another
  run;
- change how an orbit looks, with czml3, in ways the style keywords don't
  cover, and show the changed packets with :func:`~tellurion.viz.show`;
- check exactly what the viewer is given, when something looks wrong.

`CZML <https://github.com/AnalyticalGraphicsInc/czml-writer/wiki/CZML-Guide>`_
is the file format CesiumJS reads to animate a scene:
`JSON <https://www.json.org/json-en.html>`_ text that describes objects and
how they change with time, much as `KML <https://developers.google.com/kml>`_
describes places for Google Earth. A CZML document is a list of *packets*.
The first describes the document itself and its clock: when the animation
starts and ends and how fast it runs. Each of the others is one object, here
a satellite, with properties such as a position, a label, a color and the
path it draws. A property can change with time: a position is a list of
time-tagged samples, which CesiumJS interpolates between, and the object's
*availability* is the span when it exists. CZML can describe much more, such
as ground stations, the lines of sight between objects and colors that
change at events.

To write it, :func:`~tellurion.viz.czml`, which :func:`~tellurion.viz.show`
calls too, turns a result, or anything else the viewer can show, into
packets: a point and a label
that move along the trajectory, drawing it as a path.
:func:`~tellurion.viz.czml_document` gathers packets, from one orbit or
several, into a document with a clock, and
:func:`~tellurion.viz.write_czml` saves it:

.. jupyter-execute::

    import numpy as np
    import astropy.units as u
    import tellurion as tell
    import tellurion.viz as viz

    initial = tell.pvt(tell.sample_orbit("leo2"))
    result = tell.propagate(initial, np.arange(0, 290)*u.min,
                            propagator="brouwer-lyddane",
                            forceenv=tell.setgravity(5, 0), output="pvt")
    packets = viz.czml(result, name="leo2", color="#7b3294")
    document = viz.czml_document(packets, name="Three revolutions of leo2")
    orbit = document.packets[1]
    print(orbit.id, orbit.position.referenceFrame, orbit.availability.start,
          orbit.availability.end)

Save it as a file:

.. not run: writes a file in the current directory

.. code-block:: python

    viz.write_czml(document, "leo2.czml")

Drop the file on a CesiumJS viewer, such as
`Cesium Sandcastle <https://sandcastle.cesium.com>`_, or load it in your own
page with ``Cesium.CzmlDataSource.load("leo2.czml")``. czml3 can also make a
page of its own: ``document.save_html("leo2.html")``.

What the CZML holds
===================

The trajectory is in Earth's GCRF, CZML's ``INERTIAL`` frame, transformed
with Orekit from the states' own frame: here EME2000, about half a meter
away in low Earth orbit. With ``frame="fixed"``, it's in Earth's ITRF,
CZML's ``FIXED`` frame, and a ground track is always in the ITRF, as
geodetic longitude, latitude and a height of zero (``cartographicDegrees``). CesiumJS turns inertial positions to the rotating
Earth itself, with the IAU 2006 ICRF-to-fixed data;
:class:`~tellurion.viz.CesiumViewer` loads it for the document's time span
before showing it, and another viewer should call
``Cesium.Transforms.preloadIcrfFixed`` too, or CesiumJS approximates the
turn.

Times are ISO 8601 UTC strings, and each sample is the number of SI seconds
since the first, counted in TAI, so that a trajectory across a leap second
has no jump. Cesium interpolates between samples with Lagrange polynomials
through six samples; pass ``use_velocity=True`` to write the velocities too
and interpolate with Hermite polynomials through both. Sample often enough
for the orbit to look smooth, every minute or so in low Earth orbit:
:func:`~tellurion.viz.czml` warns when samples are more than 1/20 of the
period apart.

The document's clock runs from the earliest start to the latest end of its
orbits, looping, fast enough that the shortest orbit plays in about 30
seconds. Pass ``clock=`` to :func:`~tellurion.viz.czml_document` for another.

API Reference
=============

.. autofunction:: tellurion.viz.show

.. autoclass:: tellurion.viz.CesiumViewer
   :members: add, clear, track, goto, current_time, save_html

.. autofunction:: tellurion.viz.czml

.. autofunction:: tellurion.viz.czml_document

.. autofunction:: tellurion.viz.write_czml
