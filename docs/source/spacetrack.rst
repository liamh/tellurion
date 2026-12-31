.. _spacetrack:

*************************************************************
Space-Track data
*************************************************************

Introduction
============

Tellurion can fetch mean element sets (the data behind two-line
elements) from `space-track.org <https://www.space-track.org>`_ using
the `spacetrack <https://github.com/python-astrodynamics/spacetrack>`_
package (``pip install "tellurion[spacetrack]"``). You need to `create a free
space-track.org account
<https://www.space-track.org/auth/createAccount>`_ if you do not
already have one. In a notebook or at a terminal, the first call asks
for your username and password. To avoid that, or to run where no one can
answer, such as a script or a web app, set ``SPACETRACK_IDENTITY`` and
``SPACETRACK_PASSWORD`` or call :func:`~tellurion.set_credentials`; see
:doc:`credentials`. You can also pass a client explicitly with the
``stclient`` argument of any function below.

If you already have a TLE, you need neither an account nor the package: see
:ref:`from-tle`.

Three functions are provided:

* :func:`~tellurion.spacetrack_latest` -- latest element set by NORAD ID
* :func:`~tellurion.spacetrack_history` -- element sets over a time range
* :func:`~tellurion.spacetrack_query` -- any query that ``spacetrack``
  allows

Results of the first two (and of ``spacetrack_query`` on the ``gp`` and
``gp_history`` classes) are a dictionary keyed by NORAD catalog ID
whose values are :class:`~tellurion.MeanElementSetT`.

Latest element set by NORAD ID
==============================

.. not run: needs a Space-Track account

.. code-block:: python

    import tellurion as tell

    latest = tell.spacetrack_latest([25544, 41335])
    iss = latest[25544]
    iss.scdata["name"]      # 'ISS (ZARYA)'
    iss.time                # epoch, a scalar astropy Time
    iss.els["inc"]          # <Quantity 51.6 deg>
    iss.tle                 # [line1, line2]

By default ``spacetrack_latest`` returns the newest element set however
old it is. Pass ``recent=7`` to accept only epochs within the last 7
days.

Element sets over a time range
==============================

.. not run: needs a Space-Track account

.. code-block:: python

    hist = tell.spacetrack_history(25544, "2026-10-01", "2026-10-07")
    iss = hist[25544]
    len(iss)                # number of element sets
    iss.time                # vector Time, ascending
    iss.els["inc"]          # vector Quantity
    iss.tle                 # [list of line 1s, list of line 2s]

``start`` and ``end`` accept anything :func:`~tellurion.abstime`
accepts. Objects with no data in the range are absent from the result.

To keep only objects still in orbit now, use ``in_orbit=True``. This
first looks up the IDs in ``satcat`` and drops those with a decay date:

.. not run: needs a Space-Track account

.. code-block:: python

    hist = tell.spacetrack_history([25544, 41335], "2026-10-01",
                                   "2026-10-07", in_orbit=True)

General queries
===============

``spacetrack_query(class_="gp", ...)`` passes its keyword arguments to
the ``spacetrack`` client as space-track predicates, so any field of the
request class can be used, together with ``orderby`` and ``limit``.
Comparison, range and pattern values are written with
``spacetrack.operators``.

Find satellites by name
-----------------------

.. not run: needs a Space-Track account

.. code-block:: python

    import spacetrack.operators as op

    sats = tell.spacetrack_query(object_name=op.like("SENTINEL"), limit=10)
    for catid, s in sats.items():
        print(catid, s.scdata["name"])

Select by orbit shape
---------------------

Highly elliptical orbits, perigee altitude below 500 km and apogee
altitude above 35000 km:

.. not run: needs a Space-Track account

.. code-block:: python

    sats = tell.spacetrack_query(
        periapsis=op.less_than(500),
        apoapsis=op.greater_than(35000),
        object_type="PAYLOAD",
        orderby="apoapsis desc",
    )
    for catid, s in sats.items():
        print(catid, s.scdata["name"], s.els["peralt"], s.els["apoalt"])

Select by inclination range
---------------------------

.. not run: needs a Space-Track account

.. code-block:: python

    polar = tell.spacetrack_query(inclination=op.inclusive_range(97, 99),
                                  limit=50)

Other request classes
---------------------

For classes other than ``gp`` and ``gp_history`` the result is the list
of raw record dictionaries:

.. not run: needs a Space-Track account

.. code-block:: python

    cat = tell.spacetrack_query("satcat", norad_cat_id=25544, current="Y")
    cat[0]["LAUNCH"]

The ``gp_history`` class can also be queried directly:

.. not run: needs a Space-Track account

.. code-block:: python

    h = tell.spacetrack_query("gp_history", norad_cat_id=25544,
                              epoch=op.inclusive_range("2026-10-01",
                                                       "2026-10-07"))

.. _spacetrack-recent:

Stale element sets and ``recent``
=================================

The ``gp`` class holds every object that has not been marked decayed.
That includes lost and deep-space objects whose last element set is
decades old; for example Giotto (NORAD 15875) has a 1985 epoch.
``spacetrack_query`` therefore restricts ``gp`` queries to epochs
within the last ``recent`` days, **30 by default**:

.. not run: needs a Space-Track account

.. code-block:: python

    tell.spacetrack_query(periapsis=op.less_than(500))             # last 30 days
    tell.spacetrack_query(periapsis=op.less_than(500), recent=7)   # last 7 days
    tell.spacetrack_query(norad_cat_id=15875, recent=None)         # no restriction

``recent`` has no effect for other classes, or if you give an explicit
``epoch`` predicate. Objects in highly elliptical orbits are sometimes
updated less often than every 30 days; widen ``recent`` if results look
sparse.

Time series element sets
========================

A :class:`~tellurion.MeanElementSetT` is either a single element set or
a time series for one object:

.. list-table::
   :header-rows: 1
   :widths: 15, 40, 40

   * - Attribute
     - Single set
     - Time series
   * - ``time``
     - scalar :class:`~astropy.time.Time`
     - vector :class:`~astropy.time.Time`
   * - ``els``
     - dict of scalar quantities
     - dict of vector quantities
   * - ``tle``
     - ``[line1, line2]``
     - ``[list of line1, list of line2]``
   * - ``model``, ``scdata``
     - one value (the newest set's, for a series)
     - same

The ``els`` keys are ``sma``, ``ecc``, ``inc``, ``raan``, ``argper``,
``ma``, ``memo`` (mean motion), ``memod``, ``memodd``, ``period``,
``peralt``, ``apoalt`` and ``B``. ``memod`` and ``memodd`` are the TLE
fields as space-track gives them (``MEAN_MOTION_DOT`` and
``MEAN_MOTION_DDOT``): half the first derivative of mean motion, ṅ/2, and
a sixth of the second, n̈/6, not the derivatives themselves. Like ``B``
(B* converted to m²/kg), they matter only to SGP4.

A series supports ``len()``, indexing and iteration, like a numpy array:

.. not run: needs a Space-Track account

.. code-block:: python

    iss[-1]                 # newest element set, a single set
    iss[:3]                 # first three, a series
    iss[iss.els["inc"] > 51.6 * u.deg]   # boolean mask
    for s in iss:           # one single set per epoch
        print(s.time.iso, s.els["sma"])

A single set is not subscriptable.

Missing or null numeric fields in the space-track record become NaN.

.. _from-tle:

An element set from a TLE
=========================

Give a TLE you already have, such as one from a file, to
:class:`~tellurion.MeanElementSetT` as a string or a list of lines. The name
line is optional:

.. jupyter-execute::

    import tellurion as tell

    sentinel = tell.MeanElementSetT(tle="""
    SENTINEL 3A
    1 41335U 16011A   26075.29441245  .00000119  00000-0  67121-4 0  9998
    2 41335  98.6216 143.9843 0001241  96.1282 264.0040 14.26736471524815
    """)
    print(sentinel.time.iso, sentinel.els["inc"], sentinel.scdata)

Several TLEs of one object give a time series, in order of epoch. TLEs of
different objects raise an error, so make an element set for each. So does a
line with a wrong checksum, which means that it wasn't copied exactly.

A TLE has less than a Space-Track record: no object type, a name only if there
is a name line, and fewer digits of the eccentricity. Add catalog data with
``scdata``, such as ``scdata={"name": "SENTINEL 3A", "type": "PAYLOAD"}``. ``sma``,
``period``, ``peralt`` and ``apoalt`` are computed from the mean motion and
eccentricity with SGP4's WGS 72 constants, so they can differ by a few meters
from Space-Track's.

Saving and loading
==================

Element sets of either kind can be saved with the HDF5 support
described in :doc:`hdf5_serialization`. The :doc:`tutorials/sgp4` tutorial
loads a saved element set and propagates it with SGP4.

API Reference
=============

.. autofunction:: tellurion.spacetrack_latest

.. autofunction:: tellurion.spacetrack_history

.. autofunction:: tellurion.spacetrack_query

.. autoclass:: tellurion.MeanElementSetT
   :members:
