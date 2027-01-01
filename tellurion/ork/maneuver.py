"""Apply impulsive burns during a propagation.

Orekit's ``ImpulseManeuver`` isn't used, because of what it does at the ends
of a run (Orekit 13.1.9, #317): a burn at the initial epoch is ignored, one at
the time a numerical run stops is applied again when the run continues, and of
two at the same time in a backward analytical run, one is lost. Here, burns at
either end are applied to the state outside the propagator, and those at the
same time are one event.

A state at the time of a burn is always the one after it, in the order of
time, whichever way the run goes.
"""

import math

import astropy.units as u
import numpy as np
from jpype import JImplements, JOverride

import tellurion.astro.time as atime
from tellurion.core.maneuver import Maneuver
from tellurion.ork import convert, ensure_orekit_initialized

ensure_orekit_initialized()

from org.hipparchus.geometry.euclidean.threed import Vector3D
from org.hipparchus.ode.events import Action
from org.orekit.frames import FramesFactory
from org.orekit.orbits import CartesianOrbit
from org.orekit.propagation import SpacecraftState
from org.orekit.propagation.events import DateDetector
from org.orekit.utils import AbsolutePVCoordinates, TimeStampedPVCoordinates

_STANDARD_GRAVITY = 9.80665  # m/s², exact by definition
_SAME_TIME = 1e-6  # s, as for the ends of a run in `tellurion.ork.prop`


def _validate(maneuvers):
    """The maneuvers as a tuple; empty for None."""
    if maneuvers is None:
        return ()
    if isinstance(maneuvers, Maneuver):
        return (maneuvers,)
    try:
        maneuvers = tuple(maneuvers)
    except TypeError:
        maneuvers = (None,)
    if not all(isinstance(burn, Maneuver) for burn in maneuvers):
        raise TypeError(
            "maneuvers must be a sequence of tell.Maneuver; for example, "
            "maneuvers=[tell.Maneuver(at=10 * u.min, dv=[0, 50, 0] * u.m / u.s)]"
        )
    return maneuvers


def _check_derivatives(maneuvers, propagator, requested):
    """Reject derivatives that Orekit gets wrong across a burn.

    Its analytical propagators ignore the burn in the derivatives, and no
    propagator includes how the direction of a burn turns with the orbit.
    """
    if not (maneuvers and requested):
        return
    if propagator not in ("numerical", "multibody"):
        raise ValueError(
            f"derivatives aren't supported with maneuvers for {propagator}; "
            "use propagator='numerical'"
        )
    if any(burn.frame != "inertial" for burn in maneuvers):
        raise ValueError(
            "derivatives with maneuvers need each burn's frame='inertial'; they "
            "don't include how an NTW or LVLH burn turns with the orbit"
        )


def _inertial_dv(burn, position, velocity):
    """The burn's change of velocity (m/s) for an Earth-centered state."""
    dv = burn.dv.to_value(u.m / u.s)
    if burn.frame == "inertial":
        return dv
    normal = np.cross(position, velocity)
    normal /= np.linalg.norm(normal)
    if burn.frame == "NTW":
        along = velocity / np.linalg.norm(velocity)
        first = np.cross(along, normal)
    else:
        first = position / np.linalg.norm(position)
        along = np.cross(normal, first)
    return dv @ np.array([first, along, normal])


def _undone_dv(burn, position, after):
    """The change of velocity that ended in the velocity ``after``.

    The axes are those before the burn, so this solves for the velocity
    before it.
    """
    dv = _inertial_dv(burn, position, after)
    for _ in range(200):
        again = _inertial_dv(burn, position, after - dv)
        if np.linalg.norm(again - dv) <= 1e-13 * np.linalg.norm(after):
            return again
        dv = again
    raise ValueError(
        "couldn't undo a burn in a backward propagation: it is too large for "
        "the velocity before it to be found; give it with frame='inertial'"
    )


class _Burns:
    """The burns of one run, and a record of those applied."""

    def __init__(self, maneuvers, epoch, end, backward):
        """``epoch`` and ``end`` are Orekit dates of the run's ends."""
        self.backward = backward
        self.end = end
        sign = -1.0 if backward else 1.0
        reference = convert._abstime_from_okad(epoch)
        groups = []  # [date, burns], in the order of time
        dated = [
            (convert._abstime_to_okad(atime.abstime(burn.at, reference)), burn)
            for burn in maneuvers
        ]
        for date, burn in sorted(dated, key=lambda item: item[0].durationFrom(epoch)):
            if sign * date.durationFrom(epoch) < -_SAME_TIME:
                raise ValueError(
                    f"the maneuver at {convert._abstime_from_okad(date).isot} is "
                    f"{'after' if backward else 'before'} the initial epoch of a "
                    f"run going {'backward' if backward else 'forward'}"
                )
            if groups and abs(date.durationFrom(groups[-1][0])) <= _SAME_TIME:
                groups[-1][1].append(burn)
            else:
                groups.append((date, [burn]))
        self.at_start, self.during, self.at_end = [], [], []
        for date, burns in groups:
            if abs(date.durationFrom(epoch)) <= _SAME_TIME:
                self.at_start = burns
            elif abs(date.durationFrom(end)) <= _SAME_TIME:
                # A backward run ends with the state after the burn
                self.at_end = [] if backward else burns
            elif sign * date.durationFrom(end) < 0:
                self.during.append((date, burns))
        self.applied = []  # (burn, state after it, mass before, mass after)
        self._after = []  # (date, state after all the burns at it)

    def start(self, state):
        """The state to propagate from, given the initial one."""
        return self._apply(state, self.at_start) if self.at_start else state

    def finish(self, state):
        """The last state of a run that got to its end."""
        return self._apply(state, self.at_end) if self.at_end else state

    def add_to(self, propagator):
        for date, burns in self.during:
            propagator.addEventDetector(
                DateDetector(date).withHandler(_BurnHandler(self, burns))
            )

    def pending(self, date):
        """Whether ``date`` is that of a burn not applied yet."""
        dates = [when for when, _ in self.during]
        if self.at_end:
            dates.append(self.end)
        return self.after(date) is None and any(
            abs(date.durationFrom(when)) <= _SAME_TIME for when in dates
        )

    def after(self, date):
        """The state after the burns at ``date``, or None if there are none."""
        for when, state in self._after:
            if abs(date.durationFrom(when)) <= _SAME_TIME:
                return state
        return None

    def table(self, make_pvt, output):
        """The applied burns, in the order of time, or None."""
        if not self.applied:
            return None
        rows = sorted(
            self.applied,
            key=lambda row: row[1].getDate().durationFrom(self.applied[0][1].getDate()),
        )
        pvt = make_pvt([state for _, state, _, _ in rows])
        speeds = [np.linalg.norm(burn.dv.to_value(u.m / u.s)) for burn, *_ in rows]
        pvt.aux = {
            "delta-v": speeds * u.m / u.s,
            "mass before": [before for _, _, before, _ in rows] * u.kg,
            "mass after": [after for *_, after in rows] * u.kg,
        }
        return pvt if output == "pvt" else pvt.ephemeris()

    def _apply(self, state, burns):
        """Apply the burns to a state, or undo them in a backward run."""
        given = state
        records = []
        for burn in reversed(burns) if self.backward else burns:
            position, velocity = _geocentric(state)
            if self.backward:
                dv = -_undone_dv(burn, position, velocity)
            else:
                dv = _inertial_dv(burn, position, velocity)
            new = _kicked(state, dv, self._mass(burn, state.getMass()))
            after, before = (state, new) if self.backward else (new, state)
            records.append((burn, after, before.getMass(), after.getMass()))
            state = new
        self.applied.extend(reversed(records) if self.backward else records)
        self._after.append((given.getDate(), given if self.backward else state))
        return state

    def _mass(self, burn, mass):
        if burn.isp is None:
            return mass
        ratio = math.exp(
            np.linalg.norm(burn.dv.to_value(u.m / u.s))
            / (burn.isp.to_value(u.s) * _STANDARD_GRAVITY)
        )
        return mass * ratio if self.backward else mass / ratio


@JImplements("org.orekit.propagation.events.handlers.EventHandler")
class _BurnHandler:
    def __init__(self, burns, group):
        self.burns = burns
        self.group = group

    @JOverride
    def init(self, state, target, detector):
        pass

    @JOverride
    def finish(self, state, detector):
        pass

    @JOverride
    def eventOccurred(self, state, detector, increasing):
        return Action.RESET_STATE

    @JOverride
    def resetState(self, detector, state):
        return self.burns._apply(state, self.group)


def _geocentric(state):
    """Position and velocity (m, m/s) from the Earth's center.

    The axes are those of the state's own frame, which is EME2000, or ICRF
    for multibody states.
    """
    frame = state.getFrame() if state.isOrbitDefined() else FramesFactory.getGCRF()
    return tuple(np.array(vector.toArray()) for vector in _pv(state, frame))


def _pv(state, frame):
    # JPype can't find getVelocity() on the AbsolutePVCoordinates that a
    # multibody state's getPVCoordinates can return
    provider = state.getOrbit() if state.isOrbitDefined() else state.getAbsPVA()
    date = state.getDate()
    return provider.getPosition(date, frame), provider.getVelocity(date, frame)


def _kicked(state, dv, mass):
    """The state with its velocity changed by ``dv`` (m/s, inertial)."""
    position, velocity = _pv(state, state.getFrame())
    pv = TimeStampedPVCoordinates(
        state.getDate(),
        position,
        velocity.add(Vector3D(*(float(x) for x in dv))),
    )
    if state.isOrbitDefined():
        moved = CartesianOrbit(pv, state.getFrame(), state.getOrbit().getMu())
    else:
        moved = AbsolutePVCoordinates(state.getFrame(), pv)
    return SpacecraftState(
        moved,
        state.getAttitude(),
        float(mass),
        state.getAdditionalDataValues(),
        state.getAdditionalStatesDerivatives(),
    )
