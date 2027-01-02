.. _ai-assistants:

Using Tellurion with an AI Assistant
====================================

AI assistants can write Tellurion code, but they may guess at names and
defaults, or follow another library's habits. This page has a prompt to give an
assistant, and the conventions that correct code follows. Check what an
assistant writes as you would your own work: code that runs can still answer a
different question.

What to give the assistant
--------------------------

- **An assistant that can open web pages:** give it the address of this page
  or of ``llms.txt``, a list of the documentation's pages:
  ``https://tellurion.readthedocs.io/en/production/llms.txt``.
- **An assistant that can read a long file:** give it ``llms-full.txt``, at the
  same address, which holds the source of the user guide and tutorials in one
  file of about half a megabyte.
- **An assistant that can run Python:** ask it to read the docstrings, for
  example ``help(tell.propagate)``, and to run its code.
- **Any other assistant:** paste the prompt below, and the recipes you need
  from :doc:`howto`.

A prompt to paste
-----------------

.. code-block:: text

   Write Python code that uses the Tellurion astrodynamics package.

   Documentation: https://tellurion.readthedocs.io/en/production/llms.txt
   Recipes: https://tellurion.readthedocs.io/en/production/howto.html

   Follow these conventions:
   - Import it as `import tellurion as tell`, with `import astropy.units as u`.
   - Put AstroPy units on every quantity, for example 410 * u.km.
   - Make times with tell.abstime("2027-01-01T00:00:00"); strings are UTC.
   - Make an orbit with tell.kepler({...}, epoch). The names are sma, ecc, inc,
     raan, argper, and ma or ta; altper and altapo can replace sma and ecc.
   - Propagate with tell.propagate(orbit, times, propagator=..., forceenv=...).
     Show the states with result.ephemeris(), a table, and calculate with
     result.pvt(), their positions and velocities.
   - Always name the propagator and the forces. Without forceenv there is no
     J2 and no drag. Use forceenv=tell.setgravity(degree, order), and
     tell.dragforce(...) to add drag, tell.srpforce(...) for solar radiation
     pressure.
   - States are in the inertial EME2000 frame unless their .frame says
     otherwise. Never relabel a frame; convert with state.transform_to(frame).
   - Elements are osculating unless they come from a TLE, which needs SGP4.
   - Use only names that are in the documentation. If you aren't sure that
     a function or argument exists, say so instead of guessing.

   State the force model, frame and time scale you used, and check the result
   against a simple estimate, such as the orbit's period or altitude.

   My goal:

Conventions
-----------

Imports and units
~~~~~~~~~~~~~~~~~

The public interface is ``tell.*``. Plots are in :mod:`tellurion.plot`, and the
Cesium globe in :mod:`tellurion.viz`, imported separately. Don't import from
``tellurion.core`` or ``tellurion.ork``, or call Orekit's Java classes.

Quantities are AstroPy quantities. Where a plain number is accepted, it is read
in Tellurion's preferred units, km, km/s, degrees and seconds, but writing the
unit avoids mistakes. Results carry units too, so convert them with ``.to()``.

.. jupyter-execute::

    import astropy.units as u
    import numpy as np
    import tellurion as tell

    orbit = tell.kepler(
        {"sma": 7000 * u.km, "ecc": 0.01, "inc": 50 * u.deg,
         "raan": 0 * u.deg, "argper": 0 * u.deg, "ma": 0 * u.deg},
        tell.abstime("2027-01-01T00:00:00"),
    )
    print(orbit.elements["period"].to(u.min))

Times
~~~~~

- Epochs are AstroPy ``Time`` objects. :func:`~tellurion.abstime` makes them
  from strings, which it reads as UTC.
- The times given to :func:`~tellurion.propagate` are either durations from the
  initial epoch, such as ``np.arange(0, 91) * u.min``, or absolute times. They
  must be in order, and all on one side of the initial epoch.
- States from :func:`~tellurion.horizons` have times in TDB, not UTC.

Frames
~~~~~~

- States propagated about the Earth are in **EME2000**, an Earth-centered
  inertial frame. ``state.frame`` says which frame a state is in.
- Setting a frame descriptor doesn't move the coordinates; ``transform_to``
  does.
- The Earth-fixed frame needs its kind:
  ``tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)``.
- Latitude, longitude and altitude come from
  :func:`~tellurion.earth_fixed_to_geodetic`, which accepts inertial states
  and transforms them itself.

Osculating and mean elements
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Elements given to :func:`~tellurion.kepler` are **osculating**.
- A TLE's elements are SGP4 **mean** elements. Propagate them with SGP4, as in
  :doc:`howto`; as osculating elements they give the wrong orbit.
- The ``"dsst"`` propagator returns **mean** states by default. Pass
  ``state_type="osculating"`` to compare it with another propagator.

.. _choose-propagator:

Which propagator to use
~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 40 25 35

   * - Goal
     - ``propagator=``
     - ``forceenv=``
   * - Two-body motion, or a first check
     - ``"keplerian"``
     - none needed
   * - An accurate orbit, with gravity and drag
     - ``"numerical"``
     - ``setgravity(20, 20)``, with ``dragforce`` in low orbit and ``srpforce``
       in high orbit
   * - A long span, or mean elements
     - ``"dsst"``
     - ``setgravity(8, 8)``
   * - A quick analytic orbit with :math:`J_2` to :math:`J_5`
     - ``"brouwer-lyddane"``
     - ``setgravity(5, 0)``
   * - A TLE
     - ``"sgp4"``
     - none needed
   * - Beyond the Earth, with the Sun and Moon
     - ``"multibody"``
     - ``ForceEnvironment(point_mass_bodies=("Sun", "Earth", "Moon"))``

The gravity degrees are starting points: raise them and see whether the answer
changes. More: :ref:`propagators`.

Common pitfalls
---------------

**Leaving out the forces.** Without ``forceenv`` a propagation has only the
Earth's point mass: no :math:`J_2` and no drag, and no warning. After a day,
the node of a 7000 km orbit is several degrees off:

.. jupyter-execute::

    for forces in (tell.setgravity(0, 0), tell.setgravity(2, 0)):
        final = tell.propagate(orbit, 1 * u.day, propagator="numerical",
                               forceenv=forces).final_state
        print(final.kepler().elements["raan"])

**Taking the result for the states.** :func:`~tellurion.propagate` returns a
:class:`~tellurion.PropagationResult`. Its states are ``result.pvt()``, and the
last one is ``result.final_state``.

**Expecting the initial state.** A list of times includes the initial state in
the result, adding it if the list doesn't start there. A single time doesn't.
``include_init`` changes either:

.. jupyter-execute::

    result = tell.propagate(orbit, [10, 20] * u.min, propagator="keplerian")
    print(len(result.pvt()))    # the initial state, 10 min and 20 min

**Not noticing an early stop.** An orbit about the Earth stops at an altitude of
125 km. Check ``result.termination_reason`` and ``result.unreached_times``.

**Swapping latitude and longitude.** :func:`~tellurion.lla` takes latitude
first, and AstroPy's ``EarthLocation.from_geodetic`` takes longitude first.

**Using the default spacecraft.** :func:`~tellurion.setgravity` assumes 100 kg,
and :func:`~tellurion.dragforce` a drag coefficient of 1 and an area of 1 m².
:func:`~tellurion.srpforce` assumes a coefficient of 1.5 and its own area of
1 m². Give your spacecraft's values, since both forces depend on them.

**Mixing up station heights.** A :class:`~tellurion.Station` reads the altitude
as height above sea level, unless given ``height="ellipsoidal"``. See
:ref:`station-height`.
