from __future__ import annotations

from typing import Any

from tellurion.astro import quantity_utils as qu
from tellurion.core import posvel
from tellurion.core.frame import FrameKind
from tellurion.ork import convert, ensure_orekit_initialized, force
from tellurion.ork.frame import (
    _same_origin,
    describe_orekit_frame,
    resolve_orekit_frame,
    transform_state,
)

ensure_orekit_initialized()

from org.orekit.estimation.iod import IodLambert

# Currently does not get long-period solutions
# This should be possible in Orekit 14: https://forum.orekit.org/t/orekit-lambert-solver/4265/16

# pt1 = tell.pvtcart(demoa.propa.cartephem[0]['position'],
# demoa.propa.cartephem[0]['time']) pt2 =
# tell.pvtcart(demoa.propa.cartephem[-1]['position'],
# demoa.propa.cartephem[-1]['time'])


def lambert(
    p1: posvel.PositionT | posvel.PositionVelocityT,
    p2: posvel.PositionT | posvel.PositionVelocityT,
    shortway: bool = True,
    n_rev: int = 0,
    forceenv: force.ForceEnvironment | dict[str, Any] = force.deffe,
) -> posvel.PositionVelocityT:
    """Solve Lambert's problem to determine the orbital transfer between two points.

    Uses Orekit's ``IodLambert`` solver to compute the two-body trajectory
    about the Earth connecting two positions at their respective epochs.

    Parameters
    ----------
    p1 : `~tellurion.PositionT`
        Initial position and epoch. A `~tellurion.PositionVelocityT` may be
        given; its velocity is ignored.
    p2 : `~tellurion.PositionT`
        Final position and epoch.
    shortway : bool, optional
        Motion direction flag. If True, solves for short way direction;
        if False, solves for long way direction. Default is True.
    n_rev : int, optional
        Number of complete revolutions around the central body. Default is 0.
    forceenv : `~tellurion.ForceEnvironment`, optional
        Supplies the Earth's gravitational parameter, and the frame assumed
        for positions without a frame descriptor, by default EME2000.

    Returns
    -------
    `~tellurion.PositionVelocityT`
        A two-row state series: the transfer orbit's position and velocity
        at the epochs of ``p1`` and ``p2``. Unpack it as
        ``pvt1, pvt2 = tell.lambert(p1, p2)``. It is in the frame of ``p1``,
        or the environment's celestial frame if ``p1`` has none, and is
        tagged with that frame.

    Raises
    ------
    ValueError
        If a position's frame is not Earth-centered and inertial (such as
        the Earth-fixed ITRF, or a lunar or barycentric frame); transform it
        first with its ``transform_to`` method.

    Notes
    -----
    The problem is solved in the frame of ``p1``: EME2000, GCRF, TEME, TOD or
    MOD. If ``p2`` is in a different one of these, it is transformed to the
    frame of ``p1`` at its own epoch first. A position without a frame
    descriptor is taken to be in the environment's celestial frame.

    For multi-revolution transfers (``n_rev > 0``), Orekit's ``IodLambert`` solver
    currently yields only the short-period (low-energy) branch and does not return
    the corresponding long-period (high-energy) solution.

    See Also
    --------
    pvtcart : Make a position with a time.
    propagate : Follow the transfer from its first state.

    Examples
    --------
    >>> import astropy.units as u
    >>> import numpy as np
    >>> import tellurion as tell
    >>> t0 = tell.abstime("2027-01-01T00:00:00")
    >>> p1 = tell.pvtcart([7000, 0, 0] * u.km, t0)
    >>> p2 = tell.pvtcart([0, 8000, 0] * u.km, t0 + 30 * u.min)
    >>> leave, arrive = tell.lambert(p1, p2)
    >>> bool(np.allclose(arrive.position_vector, p2.position_vector))
    True
    """
    forceenv = force._view_environment(forceenv)
    descriptor = p1.frame or describe_orekit_frame(forceenv.celestial_frame)
    solve_frame = _lambert_frame(descriptor, "p1", forceenv)
    if p2.frame is not None and p2.frame != descriptor:
        _lambert_frame(p2.frame, "p2", forceenv)
        p2 = transform_state(p2, descriptor)
    # Convert inputs to Orekit TimeStampedPVCoordinates
    tspvc1 = convert._tspvc(p1)
    tspvc2 = convert._tspvc(p2)

    # Estimate orbit at t1
    solver = IodLambert(qu.sifloat(forceenv.earth_mu))
    orbit1 = solver.estimate(
        solve_frame,
        shortway,
        n_rev,
        tspvc1.getPosition(),
        tspvc1.getDate(),
        tspvc2.getPosition(),
        tspvc2.getDate(),
    )

    # Propagate state to t2
    dt = tspvc2.getDate().durationFrom(tspvc1.getDate())
    orbit2 = orbit1.shiftedBy(dt)

    # Convert Orekit Orbit objects back to a single PositionVelocityT with two elements
    result = convert._pvt(orbit1).concatenate(convert._pvt(orbit2))
    result.frame = descriptor
    return result


def _lambert_frame(descriptor, name, forceenv):
    """The Orekit frame of an Earth-centered pseudo-inertial descriptor."""
    frame = None
    if descriptor is not None and descriptor.kind is FrameKind.INERTIAL:
        frame = resolve_orekit_frame(descriptor)
    if (
        frame is None
        or not frame.isPseudoInertial()
        or not _same_origin(frame, forceenv.celestial_frame)
    ):
        axes = (
            "unknown"
            if descriptor is None
            else f"{descriptor.origin} {descriptor.axes}"
        )
        raise ValueError(
            f"{name} must be in an Earth-centered inertial frame, such as "
            f"EME2000 or GCRF, not {axes}; transform it with "
            "its transform_to method first"
        )
    return frame
