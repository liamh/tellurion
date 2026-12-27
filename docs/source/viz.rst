.. _viz:

*****************
Orbits in Cesium
*****************

:mod:`tellurion.viz` shows orbits on a 3D globe with
`CesiumJS <https://cesium.com/platform/cesiumjs/>`_, with imagery, a timeline
and an animation clock, in Jupyter. It writes the trajectories as CZML, the
JSON that CesiumJS reads, with `czml3 <https://github.com/Stoops-ML/czml3>`_,
and shows them with an `anywidget <https://anywidget.dev>`_ widget; install
both with the ``viz`` extra:

.. code-block:: bash

   python -m pip install "tellurion[viz]"

``import tellurion`` doesn't import :mod:`tellurion.viz`, czml3 or anywidget.
For a 3D look that needs neither a kernel nor network access once drawn,
:func:`~tellurion.plot.plot_orbit3d` draws with Plotly instead (see
:doc:`plot`).

Showing orbits in Jupyter
=========================

:func:`~tellurion.viz.show` puts a series of states on the globe in a
notebook cell. The examples on this page propagate three revolutions of the
:ref:`sample orbit <sample-orbits>` ``leo2``, every minute:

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
    viewer = viz.show(result.pvt(), name="leo2", color="#7b3294")
    viewer

Here is that viewer, saved as a web page with ``viewer.save_html`` (see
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
    _viewer = viz.show(_result.pvt(), name="leo2", color="#7b3294",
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
the timeline, to fly the satellite along its orbit; click it for its name.
``viewer.add(...)`` shows more orbits in the same view, keeping its time and
camera, and ``viewer.clear()`` removes them. Several series passed to
:func:`~tellurion.viz.show` at once are named ``orbit 1``, ``orbit 2`` and
so on, unless named; ``name=`` and the other style keywords, such as
``color=``, go to :func:`~tellurion.viz.czml`, and ``title=`` names the
document.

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

The viewer loads CesiumJS from a CDN, so the browser needs network access,
but no Cesium account: the globe's imagery is Natural Earth II, which
ships with CesiumJS. Pass ``imagery="osm"`` for OpenStreetMap, or
``imagery="ion"`` for Cesium ion's world imagery, with a token from a free
Cesium ion account as ``ion_token=`` or in the ``CESIUM_ION_TOKEN``
environment variable; the token is sent to the browser but isn't saved with
the notebook.

The viewer shows nothing where no kernel runs it, as in a notebook rendered
on GitHub; save it as a web page to look at it elsewhere.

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

Writing CZML
============

:func:`~tellurion.viz.czml`, which :func:`~tellurion.viz.show` calls, turns a series of states into CZML packets: a
point and a label that move along the trajectory, drawing it as a path.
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
    packets = viz.czml(result.pvt(), name="leo2", color="#7b3294")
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
away in low Earth orbit. CesiumJS turns inertial positions to the rotating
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
