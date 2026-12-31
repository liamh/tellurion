******************
Astropy extensions
******************

Importing Tellurion patches convenience methods onto Astropy classes and adds
a unit. These additions affect every library using those classes in the same
Python process; IDEs and type checkers do not see the patched methods.

.. jupyter-execute::

   import numpy as np
   import astropy.units as u
   from astropy.time import Time
   from astropy.timeseries import TimeSeries
   import tellurion as tell

Quantity
========

``Quantity.to_dict()`` converts a structured quantity to a dictionary of
field quantities, or a regular quantity to a dictionary with an empty-string
key and its value; the equivalent function is ``tell.quantity_to_dict``.

.. jupyter-execute::

   quantity = tell.make_quantity({"x": 5, "y": 10}, u.m)
   quantity.to_dict()

``Quantity.to_array()`` extracts numeric values without units, converting
structured values to an unstructured array; the equivalent function is
``tell.quantity_to_array``.

.. jupyter-execute::

   quantity.to_array()

``Quantity.tovector()`` wraps a scalar quantity in a one-element quantity
array and leaves a non-scalar unchanged; there is no Tellurion function,
but ``numpy.atleast_1d`` gives the same result.

.. jupyter-execute::

   (5 * u.m).tovector()

Time
====

``Time.to_array()`` converts times to a NumPy array in a chosen time format
(MJD by default); the equivalent function is ``tell.to_array``.
This differs from ``Quantity.to_array()``, which extracts quantity values
and discards their units.

.. jupyter-execute::

   times = Time(["2025-01-01T00:00:00", "2025-01-01T00:00:02"])
   times.to_array(format="mjd")

.. autofunction:: tellurion.to_array

TimeSeries and Row
==================

``TimeSeries.fromtime(offset)`` returns a series starting at an offset from
the start when positive, or from the end when zero or negative, with an
elapsed-time column; ``tell.fromtime`` instead takes an absolute reference
time.

.. jupyter-execute::

   series = TimeSeries(time=times)
   series["position"] = np.array([[1, 2, 3], [4, 5, 6]]) * u.km
   series["velocity"] = np.array([[0, 1, 0], [0, 1, 0]]) * u.km / u.s
   series.fromtime(1 * u.s)

``TimeSeries.components(column)`` splits a three-vector column into scalar
columns named using the original name's first three characters followed by
``x``, ``y``, or ``z`` (for example, ``pos x``, ``pos y``, and ``pos z`` for
``position``), removing the original by default; it modifies the table in
place and has no equivalent function.

.. jupyter-execute::

   split_series = series.copy()
   split_series.components("position")
   split_series.colnames

``TimeSeries.pvt()`` and ``Row.pvt()`` create a Tellurion position/time object
or, when velocity is present, a position/velocity/time object from the
``time``, ``position`` and optional ``velocity`` columns; neither has an
equivalent function.

.. jupyter-execute::

   states = series.pvt()
   first_state = series[0].pvt()
   states.position, first_state.position

Revolution unit
===============

Tellurion defines a revolution as one full circle and adds ``u.rev`` to
``astropy.units``; ``tell.rev`` and ``tell.revolution`` are aliases for the
same unit, and both ``"rev"`` and ``"revolution"`` can be parsed as unit
names, but Tellurion does not add a ``u.revolution`` attribute.

.. jupyter-execute::

   (1 * u.rev).to(u.deg), u.Unit("revolution") == tell.revolution
