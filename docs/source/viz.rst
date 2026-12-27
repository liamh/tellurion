.. _viz:

*****************
Orbits in Cesium
*****************

:mod:`tellurion.viz` writes trajectories as CZML, the JSON that
`CesiumJS <https://cesium.com/platform/cesiumjs/>`_ reads, to show orbits on
a 3D globe with imagery, a timeline and an animation clock. It builds the
CZML with `czml3 <https://github.com/Stoops-ML/czml3>`_; install both with
the ``viz`` extra:

.. code-block:: bash

   python -m pip install "tellurion[viz]"

``import tellurion`` doesn't import :mod:`tellurion.viz` or czml3. For a
quick 3D look without leaving Python, :func:`~tellurion.plot.plot_orbit3d`
draws with Plotly instead (see :doc:`plot`).

Writing CZML
============

:func:`~tellurion.viz.czml` turns a series of states into CZML packets: a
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
Earth itself; to keep it from approximating that turn, a viewer should call
``Cesium.Transforms.preloadIcrfFixed`` for the document's time span before
loading it.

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

.. autofunction:: tellurion.viz.czml

.. autofunction:: tellurion.viz.czml_document

.. autofunction:: tellurion.viz.write_czml
