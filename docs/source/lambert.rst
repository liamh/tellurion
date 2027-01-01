.. _lambert:

************************************
Lambert solver
************************************

Introduction
============

Tellurion provides a Lambert solver through :func:`tellurion.lambert`.
It computes a transfer orbit connecting two position vectors at their
respective epochs.

Basic Usage
===========

Use top-level Tellurion imports and pass two :class:`tellurion.PositionT`
objects with valid epochs:

.. jupyter-execute::

    import astropy.units as u
    import tellurion as tell

    pvt0 = tell.pvtcart(
        [5740.1326835, 3314.06715, 0.0, -2.7508268, 4.7645718, 5.5016537],
        tell.abstime("2025-01-01T00:00:00"),
    )

    tof = 45.0 * u.minute
    pvtf = tell.propagate(pvt0, tof, propagator="keplerian",
                          output="pvt").final_state

    pvt1_lambert, pvt2_lambert = tell.lambert(pvt0.position, pvtf.position)
    print(pvt1_lambert.velocity_vector - pvt0.velocity_vector)

The function returns a two-row :class:`~tellurion.PositionVelocityT`, which
unpacks into the transfer state at the initial epoch and the transfer state at
the final epoch.

Frames
======

The problem is solved about the Earth, in the frame of the first position.
That frame must be Earth-centered and inertial: EME2000, GCRF, TEME, ``TOD`` or
``MOD``. If the second position is in a different one of these, it is
transformed into the first's frame at its own epoch. A position without a
frame descriptor is taken to be in the force environment's celestial frame,
EME2000 by default. The result is tagged with the frame it was solved in.

Positions in the Earth-fixed ITRF, or in lunar or barycentric frames, raise
``ValueError``:

.. jupyter-execute::
   :raises: ValueError

    itrf = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)
    p2_itrf = pvtf.position.transform_to(itrf)
    tell.lambert(pvt0.position, p2_itrf)

Transform them first:

.. jupyter-execute::

    eme2000 = tell.FrameDescriptor("Earth", "EME2000")
    p2 = p2_itrf.transform_to(eme2000)
    transfer = tell.lambert(pvt0.position, p2)
    print(transfer.frame)

Transfer Direction and Revolutions
==================================

Control transfer geometry with:

* ``shortway`` (default ``True``): short-way vs long-way branch.
* ``n_rev`` (default ``0``): number of complete revolutions.

Example:

.. jupyter-execute::

    p1 = pvt0.position
    pvt_short = tell.lambert(p1, p2, shortway=True, n_rev=0)
    pvt_long = tell.lambert(p1, p2, shortway=False, n_rev=0)

    # The long way round starts in the opposite direction
    print(pvt_short[0].velocity_vector)
    print(pvt_long[0].velocity_vector)

Correcting for Other Forces
===========================

A Lambert solution is a two-body orbit, so with real forces the spacecraft misses
the target. This transfer, propagated with an 8×8 gravity field, misses by:

.. jupyter-execute::

    import numpy as np

    forces = tell.setgravity(8, 8)
    start = tell.abstime("2027-01-01T00:00:00")
    departure = tell.pvtcart([7000, 0, 0] * u.km, start)
    arrival = tell.pvtcart([0, 8000, 1000] * u.km, start + 30 * u.min)

    def miss(state):
        """How far from ``arrival`` the spacecraft is, starting from ``state``."""
        flown = tell.propagate(state, 30 * u.min, propagator="numerical",
                               forceenv=forces, output="pvt").final_state
        return np.linalg.norm(flown.position_vector - arrival.position_vector)

    leave, arrive = tell.lambert(departure, arrival)
    print(miss(leave))

With ``corrected=True``, the departure velocity is adjusted until the propagation
with all the forces in ``forceenv`` arrives:

.. jupyter-execute::

    leave_corrected, arrive_corrected = tell.lambert(
        departure, arrival, forceenv=forces, corrected=True)
    print(miss(leave_corrected).to(u.mm))
    print(leave_corrected.velocity_vector - leave.velocity_vector)

This is called **differential correction**, or targeting. If the position at
arrival is off by :math:`\delta\mathbf{r}`, the departure velocity changes by

.. math::

    \delta\mathbf{v}_1 = -\Phi_{rv}^{-1}\, \delta\mathbf{r},
    \qquad \Phi_{rv} = \frac{\partial \mathbf{r}_2}{\partial \mathbf{v}_1},

where :math:`\Phi_{rv}` is the upper right 3×3 block of the state transition
matrix. That would be exact if the motion were linear. It isn't, so the steps
repeat until the miss is negligible.

Drag and the gravity of the Sun and the Moon are included if they are in
``forceenv``, and so is the spacecraft's mass. The correction starts from the
two-body solution, so the further the forces take the spacecraft from that, as
over many revolutions, the less likely it is to converge. If it doesn't, it raises
``ValueError``.

To fly the transfer, burn from your orbit to the departure velocity, with
``frame="inertial"``. This spacecraft is on a circular orbit when it leaves:

.. jupyter-execute::

    orbit = tell.pvtcart(([7000, 0, 0] * u.km, [0, 7.546, 0] * u.km / u.s), start)
    dv = leave_corrected.velocity_vector - orbit.velocity_vector
    burn = tell.Maneuver(at=0 * u.s, dv=dv, frame="inertial")
    flown = tell.propagate(orbit, 30 * u.min, propagator="numerical",
                           forceenv=forces, maneuvers=[burn], output="pvt")
    print(np.linalg.norm(dv).to(u.m / u.s))
    print(flown.final_state.position_vector)

Neither solution checks that the transfer stays above the ground.
:func:`~tellurion.propagate` stops if it comes down to 125 km.

Current Multi-Revolution Limitation
===================================

For ``n_rev > 0``, the underlying Orekit Lambert implementation currently
returns the short-period (low-energy) branch and does not return the
corresponding long-period (high-energy) branch.

Related Tutorial
================

See :doc:`tutorials/lambert1` for a step-by-step notebook workflow.

See Also
========

* :ref:`propagation` for force-model and propagator setup patterns used before
  Lambert targeting workflows.
* :doc:`tutorials/state_transition_matrix` for sensitivity analysis using the
  state transition matrix.

API Reference
=============

.. autofunction:: tellurion.lambert
