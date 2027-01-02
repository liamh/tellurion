"""Apply burns during a propagation. Those with thrust are in `.thrust`.

Orekit's ``ImpulseManeuver`` isn't used, because of what it does at the ends
of a run (Orekit 13.1.9, #317): a burn at the initial epoch is ignored, one at
the time a numerical run stops is applied again when the run continues, and of
two at the same time in a backward analytical run, one is lost. Here, burns at
either end are applied to the state outside the propagator, and those at the
same time are one event.

A burn at an event waits for the maneuver listed before it: an event before
that one's first burn doesn't count. So a burn at apogee after one that raises
the apogee isn't set off by an apsis of the nearly circular orbit before it.

A state at the time of a burn is always the one after it, in the order of
time, whichever way the run goes.
"""

import dataclasses
import math

import astropy.units as u
import numpy as np
from jpype import JImplements, JOverride

import tellurion.astro.time as atime
from tellurion.core.maneuver import Maneuver
from tellurion.ork import convert, ensure_orekit_initialized, thrust
from tellurion.ork.event import condition, prop as event

ensure_orekit_initialized()

from org.hipparchus.geometry.euclidean.threed import Vector3D
from org.hipparchus.ode.events import Action
from org.orekit.frames import FramesFactory
from org.orekit.orbits import CartesianOrbit
from org.orekit.propagation import SpacecraftState
from org.orekit.propagation.events import DateDetector
from org.orekit.utils import AbsolutePVCoordinates, TimeStampedPVCoordinates

_STANDARD_GRAVITY = 9.80665  # m/s², exact by definition
# A burn can leave the orbit at the same event, such as an apogee that becomes a
# perigee. An event this soon (s) after one that set off a maneuver isn't another.
_SAME_EVENT = 1.0
_DELAY_MAX_CHECK = 60.0  # s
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


def _check_thrust(maneuvers, propagator):
    """Reject burns with thrust where there is no numerical integration."""
    if propagator != "numerical" and any(burn.thrust is not None for burn in maneuvers):
        raise ValueError(
            f"a maneuver with thrust isn't supported for {propagator}; use "
            "propagator='numerical', or leave out thrust for an impulsive burn"
        )


def _check_derivatives(maneuvers, propagator, requested):
    """Reject derivatives that Orekit gets wrong across a burn.

    Its analytical propagators ignore the burn in the derivatives, and no
    propagator includes how the direction of a burn turns with the orbit.
    """
    if not (maneuvers and requested):
        return
    if any(callable(burn.dv) for burn in maneuvers):
        raise ValueError(
            "derivatives aren't supported with a maneuver whose dv is a function; "
            "they don't include how the burn depends on the initial state"
        )
    if any(burn.when is not None for burn in maneuvers):
        raise ValueError(
            "derivatives aren't supported with a maneuver that has when; they don't "
            "include how the times it turns the engine off and on depend on the "
            "initial state"
        )
    if any(isinstance(burn.at, dict) for burn in maneuvers):
        raise ValueError(
            "derivatives aren't supported with a maneuver at an event; they don't "
            "include how the time of the event depends on the initial state"
        )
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


def _resolved(burn, state):
    """The burn with its ``dv`` for this state, or None if there is none."""
    if not callable(burn.dv):
        return burn
    dv = burn.dv(condition._user_state(state))
    if dv is None:
        return None
    try:
        return dataclasses.replace(burn, dv=dv)
    except (TypeError, ValueError) as exc:
        raise type(exc)(
            f"the function for dv of a maneuver returned {dv!r}, not a change of "
            f"velocity or None: {exc}"
        ) from exc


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

    def __init__(self, maneuvers, epoch, end, backward, forceenv):
        """``epoch`` and ``end`` are Orekit dates of the run's ends."""
        self.triggers = [
            _Trigger(self, burn, previous, forceenv)
            for previous, burn in zip((None, *maneuvers), maneuvers, strict=False)
            if isinstance(burn.at, dict)
        ]
        if backward and self.triggers:
            raise ValueError(
                "a maneuver at an event isn't supported in a backward run, which "
                "can't tell where the event was on the orbit before the burn; give "
                "its time instead"
            )
        if backward and any(callable(burn.dv) for burn in maneuvers):
            raise ValueError(
                "a maneuver whose dv is a function isn't supported in a backward "
                "run, which has only the state after the burn; give its dv instead"
            )
        if backward and any(burn.when is not None for burn in maneuvers):
            raise ValueError(
                "a maneuver with when isn't supported in a backward run, which "
                "can't tell how long the engine had run before the end of the burn"
            )
        self.backward = backward
        self.end = end
        sign = -1.0 if backward else 1.0
        reference = convert._abstime_from_okad(epoch)
        groups = []  # [date, burns], in the order of time
        dated = [
            (convert._abstime_to_okad(atime.abstime(burn.at, reference)), burn)
            for burn in maneuvers
            if not isinstance(burn.at, dict)
        ]
        thrust._check_same_start(dated)
        self.finite = []
        for date, burn in sorted(dated, key=lambda item: item[0].durationFrom(epoch)):
            if sign * date.durationFrom(epoch) < -_SAME_TIME:
                raise ValueError(
                    f"the maneuver at {convert._abstime_from_okad(date).isot} is "
                    f"{'after' if backward else 'before'} the initial epoch of a "
                    f"run going {'backward' if backward else 'forward'}"
                )
            if burn.thrust is not None:
                # One that would start when the run is over never does
                if backward or date.durationFrom(end) < -_SAME_TIME:
                    self.finite.append(
                        thrust._FiniteBurn(self, burn, date, len(self.finite), forceenv)
                    )
                continue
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
        # (burn, state after it, mass before, mass after, delta-v, duration)
        self.applied = []
        self._after = []  # (date, state after all the burns at it)

    def start(self, state):
        """The state to propagate from, given the initial one."""
        if self.at_start:
            state = self._apply(state, self.at_start)
        if self.backward:
            self._schedule_backward(state)
        for burn in self.finite:
            burn.start(state)
        return state

    def finish(self, state, terminated=False):
        """The last state of the run, which an event may have ended."""
        if self.at_end and not terminated:
            state = self._apply(state, self.at_end)
        for burn in self.finite:
            burn.cut_short(state)
        return state

    def settle(self, state):
        """End a finite burn that is over at ``state``; raise if one isn't."""
        for burn in self.finite:
            burn.settle(state)

    def _schedule_backward(self, state):
        """Find when each finite burn ended, which depends on the mass then."""
        epoch, mass = state.getDate(), state.getMass()
        later = epoch
        groups = [*self.during, *((burn.date, burn) for burn in self.finite)]
        groups.sort(key=lambda item: item[0].durationFrom(later), reverse=True)
        for date, group in groups:
            ended = date
            if isinstance(group, list):
                for burn in group:
                    mass = self._mass(burn, mass)
            else:
                ended, mass = group.schedule_backward(mass)
            if ended.durationFrom(later) > _SAME_TIME:
                if later is epoch:
                    raise ValueError(
                        "a maneuver with thrust is still going on at the initial "
                        "epoch of a backward run; start the run after its end"
                    )
                raise ValueError(thrust._OVERLAP)
            later = date

    def add_to(self, propagator):
        if self.finite:
            steps = thrust._Steps(propagator)
            for burn in self.finite:
                burn.add_to(propagator, steps)
        for date, burns in self.during:
            propagator.addEventDetector(
                DateDetector(date).withHandler(
                    _BurnHandler(lambda state, burns=burns: self._apply(state, burns))
                )
            )
        for trigger in self.triggers:
            trigger.add_to(propagator)

    def applied_once(self, burn):
        return any(burn is done for done, *_ in self.applied)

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
        for when, state in reversed(self._after):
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
        _, states, before, after, speeds, durations = zip(*rows, strict=True)
        pvt = make_pvt(list(states))
        pvt.aux = {
            "delta-v": speeds * u.m / u.s,
            "mass before": before * u.kg,
            "mass after": after * u.kg,
            "duration": durations * u.s,
        }
        return pvt if output == "pvt" else pvt.ephemeris()

    def _apply(self, state, burns):
        """Apply the burns to a state, or undo them in a backward run."""
        given = state
        records = []
        for listed in reversed(burns) if self.backward else burns:
            burn = _resolved(listed, state)
            if burn is None:
                continue
            self.settle(state)
            position, velocity = _geocentric(state)
            if self.backward:
                dv = -_undone_dv(burn, position, velocity)
            else:
                dv = _inertial_dv(burn, position, velocity)
            new = _kicked(state, dv, self._mass(burn, state.getMass()))
            after, before = (state, new) if self.backward else (new, state)
            speed = float(np.linalg.norm(burn.dv.to_value(u.m / u.s)))
            records.append(
                (listed, after, before.getMass(), after.getMass(), speed, 0.0)
            )
            state = new
        self.applied.extend(reversed(records) if self.backward else records)
        if records or not isinstance(burns[0].at, dict):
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
    def __init__(self, apply):
        """``apply`` gives the state after the burn, from the one before it."""
        self.apply = apply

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
        return self.apply(state)


@JImplements("org.orekit.propagation.events.handlers.EventHandler")
class _Trigger:
    """The handler of the event that sets off a maneuver."""

    def __init__(self, burns, burn, previous, forceenv):
        """``previous`` is the maneuver listed before this one, or None."""
        self.burns = burns
        self.burn = burn
        self.previous = previous
        self.key, self.options = event._trigger_options(burn.at)
        self.forceenv = forceenv
        self.delay = float(burn.delay.to_value(u.s))
        self.count = 0
        self.last = None  # date of the last event that counted
        self.delayed = None

    def add_to(self, propagator):
        if self.delay:
            # Filled in as the events occur
            self.delayed = (
                DateDetector()
                .withMaxCheck(_DELAY_MAX_CHECK)
                .withMinGap(_SAME_EVENT / 2)
                .withHandler(_BurnHandler(self._burn))
            )
            propagator.addEventDetector(self.delayed)
        propagator.addEventDetector(
            event._trigger_detector(self.key, self.options, self.forceenv, self)
        )

    def _counts(self, state, increasing):
        if self.burn.count is not None and self.count >= self.burn.count:
            return False
        if self.previous is not None and not self.burns.applied_once(self.previous):
            return False
        date = state.getDate()
        if self.last is not None and date.durationFrom(self.last) < _SAME_EVENT:
            return False
        return event._selected(self.key, self.options, state, increasing)

    @JOverride
    def init(self, state, target, detector):
        pass

    @JOverride
    def finish(self, state, detector):
        pass

    @JOverride
    def eventOccurred(self, state, detector, increasing):
        if not self._counts(state, increasing):
            return Action.CONTINUE
        self.count += 1
        self.last = state.getDate()
        if self.delayed is not None:
            self.delayed.addEventDate(self.last.shiftedBy(self.delay))
        # With a delay, this resets to the same state: otherwise the new date
        # would be missed if it is in this step. Action.RESET_EVENTS, meant for
        # that, finds the same event again (Orekit 13.1.9).
        return Action.RESET_STATE

    @JOverride
    def resetState(self, detector, state):
        if self.delayed is not None:
            return state
        return self._burn(state)

    def _burn(self, state):
        applied = len(self.burns.applied)
        state = self.burns._apply(state, [self.burn])
        if len(self.burns.applied) == applied:
            self.count -= 1  # the function for dv returned None
        return state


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
