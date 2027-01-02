.. _cr3bp:

Three-Body Orbits
=================

Near the Moon, neither the Earth's gravity nor the Moon's can be left out, so an orbit
there isn't an ellipse. The simplest model that has both is the *circular restricted
three-body problem* (CR3BP):

* Two bodies, such as the Earth and the Moon, go around each other in circles.
* The third, a spacecraft, is too light to move them.

Its orbits include ones with no counterpart around a single body, such as the halo
orbits that missions use near the Moon and between the Earth and the Sun. The module
:mod:`tellurion.cr3bp` has this model. ``import tellurion`` doesn't import it, so import
it when you want it:

.. jupyter-execute::

    import astropy.units as u
    import matplotlib.pyplot as plt
    import numpy as np
    from tellurion import cr3bp

The two bodies
--------------

:data:`tellurion.cr3bp.SYSTEMS` has seven pairs of bodies, with the values that JPL uses:

.. jupyter-execute::

    list(cr3bp.SYSTEMS)

.. jupyter-execute::

    moon = cr3bp.SYSTEMS["earth-moon"]
    moon

Positions are in a frame that turns with the bodies, so they stand still in it. Its
origin is their barycenter, x points to the smaller body, and z is along their angular
velocity. Velocities are relative to this frame.

There are five places where a spacecraft could stand still too, the *libration points*
or Lagrange points:

.. jupyter-execute::

    moon.libration_points

Normalized units
----------------

Textbooks divide every length by the distance between the bodies, and measure time so
that they go around in 2π. Then the motion depends on a single number, the mass ratio μ.
Plain numbers are taken to be in these units, and values come back in km, km/s and
seconds:

.. jupyter-execute::

    state = cr3bp.StateT("earth-moon", [0.8, 0, 0], [0, 0.3, 0])
    print(state.pos, state.vel)
    print(state.normalized)

The units themselves are ``length``, ``time`` and ``speed`` of the system. JPL's distance
for the Earth and the Moon, 389,703 km, is not the 384,400 km that many books have, so
compare normalized values with a book's, not kilometers.

There is no date. The model has the same motion on any day, and times count from
whichever start you like.

Propagating
-----------

Here is the starting state of a halo orbit around L2, from JPL's catalog. It passes close
to the Moon, and far on the other side, in six and a half days:

.. jupyter-execute::

    start = cr3bp.StateT(
        "earth-moon",
        [1.0196625817475922, 0, -0.18041918731575562],
        [0, -0.098059824670690757, 0],
    )
    period = 1.4799795545729917 * moon.time
    path = cr3bp.propagate(start, np.linspace(0, 1, 300) * period)
    print(period.to(u.day))

The times are since the starting state, and negative ones go backward. After one period
it is back where it started:

.. jupyter-execute::

    np.linalg.norm(path.pos[-1] - path.pos[0]).to(u.m)

.. jupyter-execute::

    fig, axes = plt.subplots(1, 2, figsize=(9, 5))
    x, y, z = path.pos.to_value(1000 * u.km).T
    l2 = moon.libration_points["L2"].to_value(1000 * u.km)
    body = moon.secondary.to_value(1000 * u.km)
    for ax, across, place in ((axes[0], x, 0), (axes[1], y, 1)):
        ax.plot(across, z)
        ax.plot(body[place], body[2], "o", color="gray", label="Moon")
        ax.plot(l2[place], l2[2], "k+", label="L2")
        ax.set_aspect("equal")
        ax.set_xlabel(f"{'xy'[place]} (1000 km)")
    axes[0].set_ylabel("z (1000 km)")
    axes[0].legend();

Energy isn't constant in this frame, but one combination of position and speed is, the
*Jacobi constant*. It tells which regions a spacecraft can reach, and how much it changes
along a path shows how good the propagation is:

.. jupyter-execute::

    path.jacobi.min(), path.jacobi.max()

Some books add μ(1−μ) to it. Tellurion and JPL don't.

Both bodies are points here, so nothing stops a path that goes below the surface of the
Moon. :meth:`~tellurion.cr3bp.StateT.ephemeris` gives the states as a table.

.. _jpl-periodic-orbits:

JPL's periodic orbits
---------------------

JPL has a `catalog of periodic orbits
<https://ssd.jpl.nasa.gov/tools/periodic_orbits.html>`_, with thousands in each of twelve
families. :func:`~tellurion.cr3bp.periodic_orbits` gets them, without an account. This
asks for the southern halo orbits around L2 with periods from 6 to 8 days:

.. not run: queries JPL, which needs network access
.. code-block:: python

    halos = cr3bp.periodic_orbits(
        "earth-moon", "halo", point="L2", branch="S", period=[6, 8] * u.day
    )
    halos.period, halos.jacobi, halos.stability

    orbit = halos[0]
    path = cr3bp.propagate(orbit, np.linspace(0, 1, 300) * orbit.period)

The *stability index* says what becomes of a small error. At 1 the orbit is stable:
small errors stay small. For a large index ν, an error grows by about 2ν in each period,
so a spacecraft needs regular corrections to stay. (If λ is the factor for the error that
grows fastest, ν is half of λ + 1/λ.) To ask for the most stable, use
``stability=[0, 1.5]``.

The catalog has bodies without a size too, and some of its orbits go below the surface of
the Moon, so check the distance of the one that you choose.

The real Moon
-------------

The real Moon's distance changes by more than 10% in a month, and the Sun pulls too, so
none of these orbits is exactly periodic in reality. For real dates and forces, use
:func:`tellurion.propagate` with ``propagator="multibody"``; see :ref:`multibody`.

Reference
---------

.. automodule:: tellurion.cr3bp
   :no-members:

.. py:data:: tellurion.cr3bp.SYSTEMS

   The systems that JPL's catalog has, with its values: a read-only dictionary of
   :class:`~tellurion.cr3bp.System` by name, such as ``"earth-moon"``.

.. autoclass:: tellurion.cr3bp.System
   :members: speed, period, primary, secondary, libration_points

.. autoclass:: tellurion.cr3bp.StateT
   :members:

.. autofunction:: tellurion.cr3bp.propagate

.. autofunction:: tellurion.cr3bp.periodic_orbits

.. autoclass:: tellurion.cr3bp.PeriodicOrbitT
   :members:
