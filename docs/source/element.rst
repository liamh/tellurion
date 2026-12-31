.. _element:

*******************************************************
Elements
*******************************************************

Introduction
============

Tellurion (typically imported as ``import tellurion as tell``) provides classes and functions for
representing satellite orbits as sets of scalar orbital elements paired with
an epoch time.  Three classical element types are supported:

* **Keplerian** elements — the traditional six-element set based on conic
  section geometry
* **Equinoctial** elements — a non-singular alternative well-suited to
  near-circular and near-equatorial orbits
* **Circular** elements — a hybrid set that removes the singularity at zero
  eccentricity while retaining inclination and RAAN explicitly

All three types share the same container class :class:`~tellurion.ElementSetT`
and follow the same construction, inspection, and conversion patterns.

Getting Started
===============

Creating a Keplerian Element Set
---------------------------------

The :func:`~tellurion.kepler` factory function accepts a
dictionary of element values.  Any element whose value is not already an
:class:`~astropy.units.Quantity` is given the default unit for its physical
type (see :ref:`units`):

.. jupyter-execute::

    import astropy.units as u
    import tellurion as tell

    kep = tell.kepler(
        {"sma": 8000.0*u.km, "ecc": 0.1,
         "inc": 42.0*u.deg, "argper": 66.0*u.deg,
         "raan": 217.4*u.deg, "ma": 7.25*u.deg},
        tell.abstime('2023-09-14T08:30:00'))

    print(kep)               # an ElementSetT
    print(kep.elements)      # structured Quantity
    print(kep.time)          # astropy Time

The epoch argument is optional.  Without it, :func:`~tellurion.kepler`
returns the structured :class:`~astropy.units.Quantity` alone:

.. jupyter-execute::

    els_only = tell.kepler({"sma": 8000.0*u.km, "ecc": 0.1,
                            "inc": 42.0*u.deg, "argper": 66.0*u.deg,
                            "raan": 217.4*u.deg, "ma": 7.25*u.deg})
    els_only

Field Order
-----------

An element set's fields are always in the same order, whatever order the
dictionary gives them in, and the same as the conversions from a state give.
Two element sets for the same orbit then compare equal, and stack:

.. jupyter-execute::

    shuffled = tell.kepler({"ma": 7.25*u.deg, "raan": 217.4*u.deg,
                            "argper": 66.0*u.deg, "inc": 42.0*u.deg,
                            "ecc": 0.1, "sma": 8000.0*u.km})
    print(shuffled.dtype.names)
    print(shuffled == els_only)

The orders are:

- **Keplerian:** ``sma, ecc, inc, argper, raan``, then ``ma`` or ``ta``,
  then ``radper, radapo, altper, altapo, memo, period``;
- **equinoctial:** ``sma, ex, ey, hx, hy``, then ``ml`` or ``tl``;
- **circular:** ``sma, cex, cey, inc, raan``, then ``mla`` or ``tla``.

Defining Orbits by Altitude
----------------------------

The orbit's size and shape can be given by any two independent quantities
from this table, so that you can define an orbit in whatever form is most
natural. :func:`~tellurion.kepler` computes the rest and stores all of them
(the names are in ``tell.plane_names``):

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Quantity
     - Names
   * - Size
     - ``sma`` (semimajor axis), ``memo`` (mean motion) or ``period``
   * - Shape
     - ``ecc`` (eccentricity)
   * - Perigee
     - ``radper`` (radius) or ``altper`` (altitude)
   * - Apogee
     - ``radapo`` (radius) or ``altapo`` (altitude)

Two names for the same row, such as ``sma`` and ``memo``, are not
independent. More than two quantities may be given, for example a complete
set copied from another element set, as long as they agree to a relative
tolerance of 1e-9; otherwise :func:`~tellurion.kepler` raises
:class:`ValueError` naming the quantity that disagrees:

.. jupyter-execute::

    # GEO transfer orbit defined by perigee and apogee altitudes
    gto = tell.kepler(
        {"altper": 350*u.km, "altapo": tell.sma(1.0, altitude=True),
         "inc": 0.0*u.deg, "argper": 120.0*u.deg,
         "raan": 0.0*u.deg, "ma": 90.0*u.deg},
        tell.abstime('2026-01-01T05:55:00'))
    print(gto.elements["ecc"])

    # Geosynchronous orbit defined by mean motion
    geo = tell.kepler(
        {"memo": 1.0*tell.rev/u.sday, "ecc": 0.0,
         "inc": 0.0*u.deg, "argper": 120.0*u.deg,
         "raan": 0.0*u.deg, "ma": 0.0*u.deg},
        tell.abstime('2026-01-01T20:30:00'))
    print(geo.elements["sma"])

    # Low orbit by perigee altitude and eccentricity; with no epoch, the
    # result is the structured Quantity alone
    leo = tell.kepler({"altper": 400*u.km, "ecc": 0.01, "inc": 51.6*u.deg,
                       "argper": 0*u.deg, "raan": 0*u.deg, "ma": 0*u.deg})
    print(leo["sma"])

A hyperbolic orbit has a negative ``sma`` and infinite ``radapo``,
``altapo`` and ``period``. Its mean anomaly is not wrapped and is negative
before perigee. See also :func:`~tellurion.sma`, which converts mean motion,
period, specific energy or altitude to a semimajor axis.

Mean motion and period use Earth's gravitational parameter,
``tell.DEFAULT_EARTH_MU`` (the value in Orekit's gravity field), so
:func:`~tellurion.kepler` does not start the JVM.

For these orbital element conversions, altitude is orbital radius minus the
equatorial radius of the force environment's :ref:`Earth model <earth-model>`;
it is not the geodetic altitude of a specific position. Pass the same
``forceenv`` to element functions, including :func:`~tellurion.kepler`,
when using a non-default Earth model.

Element Set Container
=====================

All element types are stored in an :class:`~tellurion.ElementSetT`
instance — a lightweight class pairing a structured
:class:`~astropy.units.Quantity` with an :class:`~astropy.time.Time` epoch.

Attributes
----------

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Attribute
     - Description
   * - ``elements``
     - Structured :class:`~astropy.units.Quantity` whose field names are the
       element names (e.g. ``'sma'``, ``'ecc'``, ``'inc'``).
   * - ``time``
     - :class:`~astropy.time.Time` epoch associated with the element set.

Accessing Individual Elements
------------------------------

Fields of the structured Quantity are accessed by name:

.. jupyter-execute::

    print(kep.elements['sma'])
    print(kep.elements['ecc'])
    print(kep.elements['inc'])

Unpacking
---------

For compatibility with code that expects a two-tuple, :class:`ElementSetT`
supports iteration and indexing:

.. jupyter-execute::

    els, t = kep          # unpack
    els = kep[0]          # first element → els
    t   = kep[1]          # second element → t
    print(t)

Element Types
=============

Keplerian Elements
------------------

The classical six-element set describing the shape, orientation, and position
of an orbit.

.. list-table::
   :header-rows: 1
   :widths: 15 25 20 40

   * - Name
     - Description
     - Physical type
     - Notes
   * - ``sma``
     - Semi-major axis
     - length
     -
   * - ``ecc``
     - Eccentricity
     - dimensionless
     -
   * - ``inc``
     - Inclination
     - angle
     - Must be in [0°, 180°]
   * - ``argper``
     - Argument of perigee
     - angle
     - ω; in [0°, 360°)
   * - ``raan``
     - Right ascension of the ascending node
     - angle
     - Ω; in [0°, 360°)
   * - ``ma``
     - Mean anomaly *(time element, mean variant)*
     - angle
     - M; in [0°, 360°)
   * - ``ta``
     - True anomaly *(time element, true variant)*
     - angle
     - f; in [0°, 360°)

Exactly one of ``ma`` or ``ta`` must be present.

Derived quantities available via :func:`~tellurion.elementval`:

.. list-table::
   :header-rows: 1
   :widths: 15 25 60

   * - Name
     - Description
     - Notes
   * - ``radper``
     - Radius of perigee
     - :math:`a(1-e)`
   * - ``radapo``
     - Radius of apogee
     - :math:`a(1+e)`
   * - ``altper``
     - Altitude of perigee
     - :math:`a(1-e) - R_\oplus`
   * - ``altapo``
     - Altitude of apogee
     - :math:`a(1+e) - R_\oplus`
   * - ``memo``
     - Mean motion
     - :math:`\sqrt{\mu/a^3}`
   * - ``period``
     - Orbital period
     - :math:`2\pi/n`

Equinoctial Elements
--------------------

A non-singular set that avoids the breakdown of Keplerian elements at zero
eccentricity or zero inclination.  The equinoctial elements are related to
the Keplerian elements by:

.. math::

   e_x &= e \cos(\omega + \Omega) \\
   e_y &= e \sin(\omega + \Omega) \\
   h_x &= \tan(i/2) \cos\Omega \\
   h_y &= \tan(i/2) \sin\Omega

.. list-table::
   :header-rows: 1
   :widths: 15 35 20 30

   * - Name
     - Description
     - Physical type
     - Notes
   * - ``sma``
     - Semi-major axis
     - length
     -
   * - ``ex``
     - Equinoctial eccentricity x-component
     - dimensionless
     - :math:`e\cos(\omega+\Omega)`
   * - ``ey``
     - Equinoctial eccentricity y-component
     - dimensionless
     - :math:`e\sin(\omega+\Omega)`
   * - ``hx``
     - Equinoctial inclination x-component
     - dimensionless
     - :math:`\tan(i/2)\cos\Omega`
   * - ``hy``
     - Equinoctial inclination y-component
     - dimensionless
     - :math:`\tan(i/2)\sin\Omega`
   * - ``ml``
     - Mean longitude *(time element, mean variant)*
     - angle
     - :math:`M + \omega + \Omega`
   * - ``tl``
     - True longitude *(time element, true variant)*
     - angle
     - :math:`f + \omega + \Omega`

Exactly one of ``ml`` or ``tl`` must be present.


.. note::
   For a circular orbit ``ex = ey = 0``; for a zero-inclination orbit
   ``hx = hy = 0``.  These are the cases where Keplerian elements are
   singular and equinoctial elements are most valuable.

Circular Elements
-----------------

A hybrid set that removes the eccentricity singularity while keeping
inclination and RAAN in their familiar form.  The eccentricity vector
components are measured relative to the latitude argument:

.. math::

   e_x^c &= e \cos(\omega) \\
   e_y^c &= e \sin(\omega)

.. list-table::
   :header-rows: 1
   :widths: 15 35 20 30

   * - Name
     - Description
     - Physical type
     - Notes
   * - ``sma``
     - Semi-major axis
     - length
     -
   * - ``cex``
     - Circular eccentricity x-component
     - dimensionless
     - :math:`e\cos\omega`
   * - ``cey``
     - Circular eccentricity y-component
     - dimensionless
     - :math:`e\sin\omega`
   * - ``inc``
     - Inclination
     - angle
     -
   * - ``raan``
     - Right ascension of the ascending node
     - angle
     -
   * - ``mla``
     - Mean argument of latitude *(time element, mean variant)*
     - angle
     - :math:`M + \omega`
   * - ``tla``
     - True argument of latitude *(time element, true variant)*
     - angle
     - :math:`f + \omega`

Exactly one of ``mla`` or ``tla`` must be present.

.. note::
   Circular elements remain singular at zero inclination (the RAAN is
   undefined).  For equatorial near-circular orbits, use equinoctial elements.

.. _element-rules:

Validation, Angle Ranges and Series
-----------------------------------

:func:`~tellurion.kepler`, :func:`~tellurion.equinoctial` and
:func:`~tellurion.circular` check what they are given, and raise
``ValueError`` for:

* a missing element, or both or neither of the two time elements (such as
  ``ma`` and ``ta``);
* an unknown element name;
* a value of the wrong physical type, such as an inclination in meters;
* an inclination outside [0°, 180°].

**Angle ranges.** Angles are returned in [0°, 360°): ``raan``, ``argper``,
the true anomaly, elliptical mean anomaly, longitudes and latitude arguments.
The inclination and hyperbolic mean anomaly are not wrapped; hyperbolic mean
anomaly is negative before perigee. This holds whether the set is built
directly or converted from a state, and for :func:`~tellurion.elementval`.
(Orekit itself has no single range: its Cartesian-to-Keplerian conversion
gives (−180°, 180°] on an ellipse, and its circular and equinoctial
conversions don't wrap at all.) The wrapped range matches TLEs and CCSDS OMM
messages.

**Series.** Element values may be one-dimensional arrays, and scalars are
broadcast against them. With a time series, there must be one value (or a
scalar) per time. Without a time, the result has the same layout: a
structured Quantity with one row per set:

.. jupyter-execute::

    times = tell.abstime(["2026-01-01T00:00:00", "2026-01-01T01:00:00"])
    kep = tell.kepler({"sma": 7000*u.km, "ecc": 0.01, "inc": 51.6*u.deg,
                       "raan": 270*u.deg, "argper": 300*u.deg,
                       "ma": [350, 10]*u.deg}, times)
    states = kep.pvt()        # a two-state series
    kep2 = states.kepler()    # a two-set series again
    print(kep2.elements["ma"])

Element Set Types
=================

:func:`~tellurion.element_type` says which type an element set is:
``"keplerian"``, ``"equinoctial"`` or ``"circular"``. It takes an
:class:`ElementSetT` or just its elements, the structured
:class:`~astropy.units.Quantity` without an epoch, and gives ``None`` for
anything else:

.. jupyter-execute::

    print(tell.element_type(kep))
    print(tell.element_type(kep.elements))   # the structured Quantity only

    pvt = kep.pvt()
    print(tell.element_type(pvt.equinoctial()))
    print(tell.element_type(pvt.circular()))
    print(tell.element_type(pvt))            # a state, not an element set

To check for one type, compare: ``tell.element_type(kep) == "keplerian"``.

Conversions
===========

Between Element Sets and Cartesian State
-----------------------------------------

To convert between :class:`ElementSetT <tellurion.ElementSetT>` and
:class:`PositionVelocityT <tellurion.PositionVelocityT>`, use their methods:

.. jupyter-execute::

    # Keplerian → Cartesian → Keplerian
    pvt   = kep.pvt()
    kep2  = pvt.kepler()

    # Cartesian → equinoctial
    eq    = pvt.equinoctial()

    # Cartesian → circular
    circ  = pvt.circular()

    # Equinoctial → Cartesian
    pvt2  = eq.pvt()

    # Circular → Cartesian
    pvt3  = circ.pvt()
    print(pvt3.position_vector - pvt.position_vector)

.. note::
   The instance conversion methods
   :meth:`~tellurion.ElementSetT.pvt`,
   :meth:`~tellurion.PositionVelocityT.kepler`,
   :meth:`~tellurion.PositionVelocityT.equinoctial`, and
   :meth:`~tellurion.PositionVelocityT.circular` are distinct from the top-level
   constructor functions :func:`~tellurion.kepler`,
   :func:`~tellurion.equinoctial` and :func:`~tellurion.circular`.
   Use the instance methods when you already have an
   :class:`~tellurion.ElementSetT` or :class:`~tellurion.PositionVelocityT`.
   The :class:`~tellurion.PositionVelocityT` conversion methods accept an
   optional ``mean_time_element`` keyword (default ``True``) to select between
   mean and true angle variants.

Frames
------

Element sets have no frame of their own: they are in the force environment's
celestial frame, EME2000 by default, which also supplies the gravitational
parameter. :meth:`~tellurion.ElementSetT.pvt`
takes an optional ``forceenv`` and returns a state tagged with that frame.

:meth:`~tellurion.PositionVelocityT.kepler`,
:meth:`~tellurion.PositionVelocityT.equinoctial` and
:meth:`~tellurion.PositionVelocityT.circular` transform a state tagged with
another supported Earth-centered frame, such as GCRF, TEME or the Earth-fixed
ITRF, to the environment's frame at its own epoch before converting, as
:func:`~tellurion.earth_fixed_to_geodetic` does. A state centered elsewhere,
such as the Moon or the solar-system barycenter, raises ``ValueError``,
because its elements about the Earth would be misleading. A state without a
frame descriptor is taken to be in the environment's frame. The state needs
an epoch.

Reading Individual Element Values
----------------------------------

:func:`~tellurion.elementval` extracts one or more element values
from any orbital state representation and returns them as
:class:`~astropy.units.Quantity` in the preferred units:

.. jupyter-execute::

    import numpy as np
    import astropy.units as u
    import tellurion as tell

    kep = tell.sample_orbit("leo2")
    pvt = kep.pvt()

    # From a Keplerian ElementSetT
    print(tell.elementval(kep, 'altper'))

    # From an equinoctial ElementSetT
    print(tell.elementval(pvt.equinoctial(), 'sma'))

    # Multiple elements at once
    print(tell.elementval(kep, ['sma', 'ecc', 'inc']))   # returns a list

    # From a Cartesian PVT
    print(tell.elementval(pvt, 'altper'))
    print(tell.elementval(pvt, ['ex', 'ey']))

An element set gives elements of its own type. A Cartesian state gives
Keplerian elements and derived quantities, or equinoctial or circular
elements when the names need them, such as ``'ex'`` or ``'cex'``. Names
that the types share, ``sma``, ``inc`` and ``raan``, give the same values
whichever type is used. Names from more than one type in one request, such
as ``['ecc', 'ex']``, raise ``ValueError``; request them separately.

Time Series of Elements
------------------------

Given a series, :func:`~tellurion.elementval` computes the elements of each
state. A list of names gives an AstroPy
:class:`~astropy.timeseries.TimeSeries` with a column for each, and a single
name gives a :class:`~astropy.units.Quantity` with a value for each state. The
series can be states, element sets, a propagation result, or the table from
an ``ephemeris()`` method:

.. jupyter-execute::

    times = np.linspace(0, 90, 7)*u.min
    ephem = tell.propagate(pvt, times, include_init=True).states

    # One element: a Quantity
    print(tell.elementval(ephem, "altper"))

    # Keplerian derived quantities
    ts = tell.elementval(ephem, ["altper", "altapo"])

    # Equinoctial components
    ts = tell.elementval(ephem, ["sma", "ex", "ey", "hx", "hy", "ml"])

    # Circular components
    ts = tell.elementval(ephem, ["sma", "cex", "cey", "inc", "raan", "mla"])
    ts

Example: Complete Workflow
===========================

Here's a complete example converting between all three element types for a
GPS-like semisynchronous orbit:

.. jupyter-execute::

    import numpy as np
    import astropy.units as u
    import tellurion as tell

    # Define a semisynchronous orbit (GPS-like)
    kep = tell.kepler(
        {"sma": tell.sma(2.0), "ecc": 0.0,
         "inc": 55.0*u.deg, "argper": 0.0*u.deg,
         "raan": 120.0*u.deg, "ma": 77.0*u.deg},
        tell.abstime('2026-01-01T12:20:00'))

    # Convert to Cartesian and then to the other element types
    pvt  = kep.pvt()
    eq   = pvt.equinoctial()
    circ = pvt.circular()

    # All three give the same semimajor axis
    print(tell.elementval(kep,  'sma').to(u.km))
    print(tell.elementval(eq,   'sma').to(u.km))
    print(tell.elementval(circ, 'sma').to(u.km))

    # Round-trip back to Cartesian
    pvt_from_eq   = eq.pvt()
    pvt_from_circ = circ.pvt()

    # Propagate and extract equinoctial elements over time
    ephem = tell.propagate(pvt, np.linspace(5*u.minute, 60*u.minute, 12),
                           include_init=True).states
    ts = tell.elementval(ephem, ["sma", "ex", "ey", "ml"])
    print(ts)

Choosing an Element Type
=========================

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Situation
     - Recommended type
   * - General orbit, any eccentricity, any inclination
     - Keplerian
   * - Near-circular orbit (``ecc`` ≲ 0.01)
     - Equinoctial or Circular
   * - Near-equatorial orbit (``inc`` ≲ 1°)
     - Equinoctial
   * - Near-circular *and* near-equatorial
     - Equinoctial
   * - Near-circular but inclined (e.g. ISS, LEO constellations)
     - Circular (retains familiar ``inc`` and ``raan``)
   * - Numerical propagation internal representation
     - Equinoctial (Orekit's default for numerical integrators)

.. _sample-orbits:

Sample Orbits
=============

:func:`tellurion.sample_orbit` returns one of a fixed set of named orbits as
a Keplerian element set. Tellurion's tests and tutorials use the same
orbits, so examples can be compared across them. The definitions don't
change; a new orbit gets a new name. :data:`tellurion.SAMPLE_ORBITS`
describes each one:

.. jupyter-execute::

    import tellurion as tell

    for name, description in tell.SAMPLE_ORBITS.items():
        print(f"{name:6} {description}")

.. jupyter-execute::

    leo2 = tell.sample_orbit("leo2")
    leo2.elements.to_dict()

Each call returns a new element set, which converts to a state and propagates
like any other:

.. jupyter-execute::

    pvt = tell.sample_orbit("ell2").pvt()
    pvt

API Reference
=============

Container Class
---------------

.. autoclass:: tellurion.ElementSetT
   :members:

.. _element-constructors:

Constructors
------------

.. autofunction:: tellurion.kepler

.. autofunction:: tellurion.equinoctial

.. autofunction:: tellurion.circular

Sample Orbits
-------------

.. autofunction:: tellurion.sample_orbit

.. autodata:: tellurion.SAMPLE_ORBITS
   :no-value:

Helpers
-------

.. autofunction:: tellurion.abstime
   :no-index:

.. autofunction:: tellurion.elementval

.. autofunction:: tellurion.element_type

.. autofunction:: tellurion.sma

.. seealso::
   :ref:`posvel` — position, velocity, and time representation.

   :ref:`hdf5-serialization` — saving and loading element sets.


