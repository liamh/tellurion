from __future__ import annotations

import collections.abc
from typing import Any

from tellurion.astro import units
from tellurion.core.frame import FrameDescriptor, FrameKind
from tellurion.core.posvel import PositionVelocityT
from tellurion.ork import convert, ensure_orekit_initialized, prop

ensure_orekit_initialized()

from org.orekit.attitudes import LofOffset
from org.orekit.frames import LOFType
from org.orekit.orbits import CartesianOrbit
from org.orekit.propagation import SpacecraftState


def ntw(
    relsc: PositionVelocityT
    | SpacecraftState
    | collections.abc.Sequence[SpacecraftState],
    refsc: PositionVelocityT
    | SpacecraftState
    | collections.abc.Sequence[SpacecraftState],
    unitlookup: collections.abc.Mapping[str, Any] = units.prefunits,
) -> PositionVelocityT:
    """Relative state of a secondary spacecraft in the NTW frame.

    The NTW local orbital frame is centered on the reference spacecraft
    and has axes:

    * **N** -- in the orbital plane, normal to the velocity vector
    * **T** -- tangential, along the velocity vector (in-track)
    * **W** -- along the orbital angular momentum (cross-track)

    Parameters
    ----------
    relsc : `~tellurion.PositionVelocityT` or Orekit ``SpacecraftState``
        The secondary ("deputy"/"chaser") state(s) whose relative
        coordinates are wanted.  May be a time series.
    refsc : `~tellurion.PositionVelocityT` or Orekit ``SpacecraftState``
        The reference ("chief"/"target") state(s) defining the frame
        origin and orientation.  Must be inertial, with one state per
        ``relsc`` state at the same epoch; otherwise `ValueError` is
        raised.
    unitlookup : dict, optional
        Units of the result, by default km and km/s; pass ``tell.siunits`` for
        SI units.

    Returns
    -------
    `~tellurion.PositionVelocityT`
        Position and velocity of ``relsc`` relative to ``refsc``,
        expressed in the NTW axes, with ``name == "NTW"``.  A time
        series if the inputs are.

    See Also
    --------
    lvlh : Relative state in the radial / along-track / cross-track frame.
    inv_ntw : Inverse transformation.

    Notes
    -----
    Velocity is the velocity of ``relsc`` relative to ``refsc`` as seen
    in the rotating frame, i.e. it includes the frame rotation
    (transport) term.

    Examples
    --------
    A spacecraft 1 km ahead of the reference, along its velocity:

    >>> import tellurion as tell
    >>> t0 = tell.abstime("2027-01-01T00:00:00")
    >>> chief = tell.pvtcart([7000, 0, 0, 0, 7.5, 0], t0)
    >>> deputy = tell.pvtcart([7000, 1, 0, 0, 7.5, 0], t0)
    >>> relative = tell.ntw(deputy, chief)
    >>> print(relative.position_vector[1].round(6))
    1.0 km
    """
    rf = _relframe(LOFType.NTW, relsc, refsc, unitlookup)
    rf.name = "NTW"
    rf.frame = _relative_frame_descriptor(refsc, "NTW")
    return rf


def lvlh(
    relsc: PositionVelocityT
    | SpacecraftState
    | collections.abc.Sequence[SpacecraftState],
    refsc: PositionVelocityT
    | SpacecraftState
    | collections.abc.Sequence[SpacecraftState],
    unitlookup: collections.abc.Mapping[str, Any] = units.prefunits,
) -> PositionVelocityT:
    """Relative state of a secondary spacecraft in the LVLH (RSW) frame.

    The local-vertical/local-horizontal frame is centered on the
    reference spacecraft and has axes:

    * **R** -- radial, from the central body toward the reference
    * **S** -- along-track, completing the right-handed set
    * **W** -- cross-track, along the orbital angular momentum

    Parameters
    ----------
    relsc : `~tellurion.PositionVelocityT` or Orekit ``SpacecraftState``
        The secondary ("deputy" or "chaser") state, or a series, in an inertial
        frame.
    refsc : `~tellurion.PositionVelocityT` or Orekit ``SpacecraftState``
        The reference ("chief" or "target") state, or a series with one state
        for each of ``relsc``'s at the same epoch, in an inertial frame.
    unitlookup : dict, optional
        Units of the result, by default km and km/s; pass ``tell.siunits`` for
        SI units.

    Returns
    -------
    `~tellurion.PositionVelocityT`
        Position and velocity of ``relsc`` relative to ``refsc`` in the RSW
        axes, with ``name == "LVLH"``. A series if the inputs are.

    Raises
    ------
    ValueError
        If the two series have different lengths or epochs.

    See Also
    --------
    ntw : The same, with an axis along the velocity.
    inv_lvlh : The inverse.

    Notes
    -----
    The velocity is as seen in the rotating frame, so it includes the frame's
    rotation.

    This is the convention of Curtis, *Orbital Mechanics for Engineering
    Students*, 4th ed., Example 7.1 (see the Relative motion tutorial).

    Examples
    --------
    A spacecraft 1 km above the reference is at 1 km on the radial axis:

    >>> import tellurion as tell
    >>> t0 = tell.abstime("2027-01-01T00:00:00")
    >>> chief = tell.pvtcart([7000, 0, 0, 0, 7.5, 0], t0)
    >>> deputy = tell.pvtcart([7001, 0, 0, 0, 7.5, 0], t0)
    >>> relative = tell.lvlh(deputy, chief)
    >>> print(relative.position_vector[0].round(6))
    1.0 km
    """
    rf = _relframe(LOFType.LVLH, relsc, refsc, unitlookup)
    rf.name = "LVLH"
    rf.frame = _relative_frame_descriptor(refsc, "LVLH")
    return rf


def inv_ntw(relpvt, refsc):
    """Convert NTW relative states back to inertial states.

    Inverse of `ntw`.

    Parameters
    ----------
    relpvt : `~tellurion.PositionVelocityT`
        Relative state(s) in NTW axes, as returned by `ntw`. A state
        tagged with other axes, such as the output of the other
        local-frame function or an inertial state, raises `ValueError`.
    refsc : `~tellurion.PositionVelocityT` or Orekit ``SpacecraftState``
        The inertial reference state(s) used to define the frame: one per
        ``relpvt`` state, at the same epochs.

    Returns
    -------
    `~tellurion.PositionVelocityT`
        Inertial state(s) of the secondary spacecraft, in the frame of the
        reference, and tagged with it.

    See Also
    --------
    ntw
    """
    return _inv_relframe(LOFType.NTW, relpvt, refsc)


def inv_lvlh(relpvt, refsc):
    """Convert LVLH (RSW) relative states back to inertial states.

    Inverse of `lvlh`.

    Parameters
    ----------
    relpvt : `~tellurion.PositionVelocityT`
        Relative state(s) in LVLH axes, as returned by `lvlh`. A state
        tagged with other axes, such as the output of the other
        local-frame function or an inertial state, raises `ValueError`.
    refsc : `~tellurion.PositionVelocityT` or Orekit ``SpacecraftState``
        The inertial reference state(s): one per ``relpvt`` state, at the
        same epochs.

    Returns
    -------
    `~tellurion.PositionVelocityT`
        Inertial state(s) of the secondary spacecraft, in the frame of the
        reference, and tagged with it.

    See Also
    --------
    lvlh
    """
    return _inv_relframe(LOFType.LVLH, relpvt, refsc)


_EPOCH_TOLERANCE = 1e-6  # s


def _states(value):
    """A list of Orekit SpacecraftStates, and whether ``value`` is scalar."""
    states = prop._to_spacecraft_state(value)
    if isinstance(states, SpacecraftState):
        return [states], True
    if isinstance(states, collections.abc.Iterable):
        return list(states), False
    raise TypeError("states must be PositionVelocityT or Orekit SpacecraftState")


def _check_epochs(dates, references):
    """Require one reference per state, at the same epoch."""
    if len(dates) != len(references):
        raise ValueError(
            f"the secondary has {len(dates)} state(s) and the reference "
            f"{len(references)}; they must be paired one to one at the same "
            "epochs (propagate the reference to the secondary's times)"
        )
    for index, (date, reference) in enumerate(zip(dates, references, strict=True)):
        if abs(date.durationFrom(reference.getDate())) > _EPOCH_TOLERANCE:
            raise ValueError(
                f"the epochs of state {index} differ by "
                f"{date.durationFrom(reference.getDate()):.6g} s; the secondary "
                "and reference must be at the same epochs"
            )


def _local_transform(frame, reference):
    """Transform from the reference's inertial frame to its local orbital frame."""
    # See https://forum.orekit.org/t/1478/2
    local = LofOffset(reference.getFrame(), frame)
    converted = SpacecraftState(
        reference.getOrbit(),
        local.getAttitude(
            reference.getOrbit(), reference.getDate(), reference.getFrame()
        ),
    )
    return converted.toTransform()


def _relframe(frame, relsc, refsc, unitlookup=units.prefunits):
    secondaries, secondary_scalar = _states(relsc)
    references, reference_scalar = _states(refsc)
    _check_epochs([state.getDate() for state in secondaries], references)
    relative = [
        _local_transform(frame, reference).transformPVCoordinates(
            secondary.getPVCoordinates(reference.getFrame())
        )
        for secondary, reference in zip(secondaries, references, strict=True)
    ]
    if secondary_scalar and reference_scalar:
        return convert._pvt(relative[0])
    return convert._pvt(relative)


_LOCAL_AXES = {LOFType.NTW: "NTW", LOFType.LVLH: "LVLH"}


def _check_local_frame(relpvt, frame):
    """Reject relative states tagged with other local axes, or not local."""
    descriptor = getattr(relpvt, "frame", None)
    if descriptor is None:
        return
    expected = _LOCAL_AXES[frame]
    if (
        descriptor.kind is not FrameKind.LOCAL_ORBITAL
        or descriptor.axes.casefold() != expected.casefold()
    ):
        axes = (
            descriptor.axes
            if descriptor.kind is FrameKind.LOCAL_ORBITAL
            else f"{descriptor.axes} ({descriptor.kind.value})"
        )
        raise ValueError(
            f"relpvt is in {axes} axes, not {expected}; use the inverse that "
            "matches the function that produced it"
        )


def _inv_relframe(frame, relpvt, refsc):
    if not isinstance(relpvt, PositionVelocityT):
        raise TypeError("relpvt must be a PositionVelocityT")
    if relpvt.time is None:
        raise ValueError("relpvt must have epochs")
    _check_local_frame(relpvt, frame)
    references, reference_scalar = _states(refsc)
    relatives = [relpvt] if relpvt.isscalar else [relpvt[i] for i in range(len(relpvt))]
    _check_epochs(
        [convert._abstime_to_okad(state.time) for state in relatives], references
    )
    inertial = []
    for relative, reference in zip(relatives, references, strict=True):
        # _relframe is inertial -> local; this is the inverse
        pv = (
            _local_transform(frame, reference)
            .getInverse()
            .transformPVCoordinates(convert._tspvc(relative))
        )
        orbit = CartesianOrbit(
            pv, reference.getFrame(), reference.getDate(), reference.getOrbit().getMu()
        )
        inertial.append(SpacecraftState(orbit))
    scalar = relpvt.isscalar and reference_scalar
    result = convert._pvt(inertial[0] if scalar else inertial)
    if getattr(refsc, "frame", None) is not None:
        result.frame = refsc.frame
    return result


def _relative_frame_descriptor(refsc, axes):
    reference = getattr(refsc, "name", None)
    return FrameDescriptor(
        origin=reference or "reference spacecraft",
        axes=axes,
        kind=FrameKind.LOCAL_ORBITAL,
        reference=reference,
    )


# import astropy.coordinates as coord
# ntw_position = demoa.prop.ntw_4x4hpB01_to_4x4[12]['NTW position']
# cart12 = coord.CartesianRepresentation(ntw_position)
# coord.SphericalRepresentation.from_cartesian(cart12)
# [2025-09-12 Fri 13:42] .spherical method for PVT will do this, want
# to cyclic permute to WNT?
