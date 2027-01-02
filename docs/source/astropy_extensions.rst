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

Time
====

``tell.to_array`` converts times to a NumPy array in a chosen time format
(MJD by default).

.. autofunction:: tellurion.to_array

TimeSeries and Row
==================

.. jupyter-execute::

   times = Time(["2025-01-01T00:00:00", "2025-01-01T00:00:02"])
   series = TimeSeries(time=times)
   series["position"] = np.array([[1, 2, 3], [4, 5, 6]]) * u.km
   series["velocity"] = np.array([[0, 1, 0], [0, 1, 0]]) * u.km / u.s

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

Tellurion defines a revolution as one full circle; ``tell.rev`` and
``tell.revolution`` are aliases for the
same unit, and both ``"rev"`` and ``"revolution"`` can be parsed as unit
names, but Tellurion does not add a ``u.revolution`` attribute.

.. jupyter-execute::

   (1 * tell.rev).to(u.deg), u.Unit("revolution") == tell.revolution

Deprecated additions
====================

These additions remain available but issue a ``DeprecationWarning``. The
standalone Tellurion functions are not deprecated.

.. list-table::
   :header-rows: 1

   * - Deprecated
     - Use instead
   * - ``Quantity.to_array()``
     - ``tell.quantity_to_array(q)``
   * - ``Quantity.tovector()``
     - ``np.atleast_1d(q)``
   * - ``Time.to_array()``
     - ``t.to_value(format)`` or ``t.mjd`` for the default
   * - ``TimeSeries.fromtime()``
     - ``ts[ts.time >= start]``; use ``tell.fromtime`` to keep the elapsed-time column
   * - ``TimeSeries.components()``
     - Index the column, e.g. ``ts["position"][:, 0]``
   * - ``u.rev``
     - ``tell.rev``

The old ``TimeSeries.fromtime(offset)`` selects relative to the start for
positive offsets and the end otherwise. ``tell.fromtime`` takes an absolute
reference time. ``TimeSeries.components`` modifies the series in place;
indexing a column does not.
