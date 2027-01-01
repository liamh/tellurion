"""Burns of finite length, for numerical propagation.

Each finite burn is an Orekit thrust force that is there for the whole run, with
a thrust of zero except during the burn. How long a burn lasts depends on the
mass when it starts, which is known only then. So an event detector stops the
integrator at the start of each piece of the burn, and its handler puts that
piece's thrust in place. The thrust goes on by the same polynomial until the handler
puts the next piece's in place, so no step has a discontinuity: the one that goes
past the end of the piece is cut there by the detector. Steps are kept short during
the burn, because one that went far past its end could use up the mass.

With ``when``, the burn pauses while the engine may not run: its thrust is zero, and
its clock stops, until the detector of that condition starts it again.
"""

import math

import astropy.units as u
import numpy as np
from jpype import JImplements, JOverride

from tellurion.ork import ensure_orekit_initialized
from tellurion.ork.event import condition, util

ensure_orekit_initialized()

from org.hipparchus.analysis.polynomials import PolynomialFunction
from org.hipparchus.ode.events import Action
from org.hipparchus.ode.nonstiff import AdaptiveStepsizeIntegrator, StepsizeHelper
from org.orekit.attitudes import FrameAlignedProvider, LofOffset
from org.orekit.forces.maneuvers import (
    Control3DVectorCostType,
    Maneuver as OrekitManeuver,
)
from org.orekit.forces.maneuvers.propulsion import (
    PolynomialThrustSegment,
    ProfileThrustPropulsionModel,
)
from org.orekit.forces.maneuvers.trigger import DateBasedManeuverTriggers
from org.orekit.frames import LOFType
from org.orekit.propagation.events import EclipseDetector, FunctionalDetector
from org.orekit.propagation.integration import AbstractIntegratedPropagator
from org.orekit.utils import TimeSpanMap

_STANDARD_GRAVITY = 9.80665  # m/s², exact by definition
_SAME_TIME = 1e-6  # s, as in `tellurion.ork.maneuver`
_SHORTEST = 1e-3  # s, of a burn, as of the pieces of a profile
_TIMER_THRESHOLD = 1e-10  # s
_JUST_AFTER = 1e-3  # s
_WHEN = "when of a maneuver"
_ALWAYS = 1e10  # s, longer than any run


def _impulse(pieces):
    """The total impulse (N s) of pieces ``(duration, coefficients)``."""
    return sum(
        duration * sum(c / (power + 1) for power, c in enumerate(coefficients))
        for duration, coefficients in pieces
    )


def _pieces(burn, mass, backward=False):
    """The burn's pieces, ``(duration in s, coefficients in N)``.

    ``mass`` (kg) is at the start of the burn, or at its end if ``backward``.
    """
    exhaust = burn.isp.to_value(u.s) * _STANDARD_GRAVITY
    if isinstance(burn.thrust, tuple):
        pieces = [
            (float(duration.to_value(u.s)), [float(c) for c in force.to_value(u.N)])
            for duration, force in burn.thrust
        ]
        if not backward and _impulse(pieces) >= exhaust * mass:
            raise ValueError(
                f"the thrust profile needs {_impulse(pieces) / exhaust:.6g} kg of "
                f"propellant, and the spacecraft's whole mass is {mass:.6g} kg"
            )
        return pieces
    ratio = np.linalg.norm(burn.dv.to_value(u.m / u.s)) / exhaust
    impulse = mass * exhaust * (math.expm1(ratio) if backward else -math.expm1(-ratio))
    thrust = float(burn.thrust.to_value(u.N))
    up, down = (0.0, 0.0) if burn.ramp is None else map(float, burn.ramp.to_value(u.s))
    flat = impulse / thrust - (up + down) / 2
    if flat < 0:
        raise ValueError(
            "the ramps of a maneuver deliver more than its dv: "
            f"{thrust * (up + down) / 2:.6g} N s, and dv needs {impulse:.6g} N s; "
            "use shorter ramps or less thrust"
        )
    if up + flat + down < _SHORTEST:
        raise ValueError(
            "a maneuver with this much thrust would last less than 1 ms; leave out "
            "thrust for an impulsive burn"
        )
    pieces = [(up, [0.0, thrust]), (flat, [thrust]), (down, [thrust, -thrust])]
    return [piece for piece in pieces if piece[0] > _SAME_TIME]


def _check_same_start(dated):
    """Reject a burn at the time a finite one starts; takes (date, burn) pairs."""
    for index, (date, burn) in enumerate(dated):
        for when, other in dated[:index]:
            if (burn.thrust is not None or other.thrust is not None) and abs(
                when.durationFrom(date)
            ) <= _SAME_TIME:
                raise ValueError(_OVERLAP)


_OVERLAP = (
    "maneuvers can't overlap: one starts during another that has thrust; give it "
    "a later time"
)


class _Steps:
    """The longest step of a propagator's integrator, to change during a run.

    The integrator's public method for this makes it forget how many variables
    it controls the error of (Hipparchus 4.0), so this sets the value itself.
    """

    def __init__(self, propagator):
        get = AbstractIntegratedPropagator.class_.getDeclaredMethod("getIntegrator")
        get.setAccessible(True)
        helper = AdaptiveStepsizeIntegrator.class_.getDeclaredField("stepsizeHelper")
        helper.setAccessible(True)
        self.integrator = get.invoke(propagator)
        self.helper = helper.get(self.integrator)
        self.field = StepsizeHelper.class_.getDeclaredField("maxStep")
        self.field.setAccessible(True)
        self.longest = float(self.helper.getMaxStep())

    def limit(self, step):
        """Take steps of at most ``step`` (s); None is the usual limit."""
        shortest = float(self.helper.getMinStep())
        longest = self.longest if step is None else min(step, self.longest)
        longest = max(longest, shortest)
        self.field.setDouble(self.helper, longest)
        # For a burn at the start of the run; this is only used there
        if self.helper.getInitialStep() > longest:
            self.integrator.setInitialStepSize(longest)


@JImplements("java.util.function.ToDoubleFunction")
class _Timer:
    """The switching function that is zero when a burn's next piece starts.

    It changes sign there, and keeps the new sign until the piece after it. So
    it has no other zeros, however the burn is paused and resumed.
    """

    def __init__(self, burn):
        self.burn = burn
        self.sign = -1.0

    @JOverride
    def applyAsDouble(self, state):
        remaining = self.burn.remaining(state.getDate())
        return self.sign * (_ALWAYS if remaining is None else remaining)


@JImplements("org.orekit.propagation.events.handlers.EventHandler")
class _Switch:
    """Turns the engine off and on, as ``when`` says."""

    def __init__(self, burn, forceenv):
        self.burn = burn
        self.on = None
        when = burn.burn.when
        if when == "sunlight":
            self.detector = (
                EclipseDetector(
                    forceenv.sun,
                    forceenv.sun_radius.to_value(u.m),
                    forceenv.body("earth"),
                )
                .withMaxCheck(util._ECLIPSE_MAX_CHECK)
                .withPenumbra()
                .withHandler(self)
            )
        else:
            options = condition._validate_one(_WHEN, when)
            self.detector = condition._detector(_WHEN, options, self)

    def start(self, state):
        """Find whether the engine may run at the start of the burn."""
        # Just after it: at a change the switching function is about zero, and
        # the detector doesn't report one at the very start of a run
        self.on = self.detector.g(state.shiftedBy(_JUST_AFTER)) > 0

    @JOverride
    def init(self, state, target, detector):
        pass

    @JOverride
    def finish(self, state, detector):
        pass

    @JOverride
    def eventOccurred(self, state, detector, increasing):
        self.on = bool(increasing)
        return Action.RESET_STATE

    @JOverride
    def resetState(self, detector, state):
        self.burn.switched(state)
        return state


@JImplements("org.orekit.propagation.events.handlers.EventHandler")
class _FiniteBurn:
    """One burn with thrust in a run, and the handler of its dates."""

    def __init__(self, burns, burn, date, index, forceenv):
        """``date`` is when the burn starts, as an Orekit date."""
        self.burns = burns
        self.burn = burn
        self.date = date
        self.name = f"maneuver {index}"
        self.exhaust = burn.isp.to_value(u.s) * _STANDARD_GRAVITY  # m/s
        direction = burn.dv if burn.direction is None else burn.direction
        self.direction = np.array(getattr(direction, "value", direction))
        self.direction /= np.linalg.norm(self.direction)
        self.thrust = TimeSpanMap(self._segment(date, [0.0]))
        self.next = date  # when the next piece starts, or the burn is over
        self.pieces = None  # those left, in the order the run meets them
        self.first = None  # the state where the run met the burn
        self.over = False
        # The clock of the burn stops while `when` keeps the engine off
        self.since = None  # when the engine last came on, or None if it is off
        self.into = 0.0  # s that the current piece ran before that
        self.ran = 0.0  # s that the engine ran before that
        self.switch = None if burn.when is None else _Switch(self, forceenv)
        self.timer = _Timer(self)
        self.steps = None
        self.step_limit = None

    def schedule_backward(self, mass):
        """When the burn ended, if it left ``mass``, and the mass before it."""
        pieces = _pieces(self.burn, mass, backward=True)
        self.next = self.date.shiftedBy(sum(duration for duration, _ in pieces))
        return self.next, mass + _impulse(pieces) / self.exhaust

    def start(self, state):
        """Meet the burn now if it is at the start of the run."""
        if abs(self.next.durationFrom(state.getDate())) <= _SAME_TIME:
            self._advance(state)

    def add_to(self, propagator, steps):
        """``steps`` is the `_Steps` of the propagator."""
        frame = propagator.getFrame()
        if self.burn.frame == "inertial":
            attitude = FrameAlignedProvider(frame)
        else:
            axes = LOFType.NTW if self.burn.frame == "NTW" else LOFType.QSW
            attitude = LofOffset(frame, axes)
        propagator.addForceModel(
            OrekitManeuver(
                attitude,
                DateBasedManeuverTriggers(
                    self.name, self.date.shiftedBy(-_ALWAYS), 2 * _ALWAYS
                ),
                ProfileThrustPropulsionModel(
                    self.thrust,
                    float(self.burn.isp.to_value(u.s)),
                    Control3DVectorCostType.TWO_NORM,
                    self.name,
                ),
            )
        )
        propagator.addEventDetector(
            FunctionalDetector()
            .withFunction(self.timer)
            .withMaxCheck(_ALWAYS)
            .withThreshold(_TIMER_THRESHOLD)
            .withHandler(self)
        )
        if self.switch is not None:
            propagator.addEventDetector(self.switch.detector)
        self.steps = steps
        if self.since is not None:
            self.steps.limit(self.step_limit)

    @property
    def active(self):
        return self.pieces is not None and not self.over

    def remaining(self, date):
        """Seconds until the next piece or the end, or None if there is none."""
        if self.over:
            return None
        if self.active and self.since is None:
            return self.pieces[0][0] - self.into
        seconds = self.next.durationFrom(date)
        return -seconds if self.burns.backward else seconds

    def _due(self, state):
        remaining = self.remaining(state.getDate())
        return remaining is not None and abs(remaining) <= _SAME_TIME

    def settle(self, state):
        """Before another burn at ``state``: end this one if it is over."""
        if self.active:
            if len(self.pieces) > 1 or not self._due(state):
                raise ValueError(_OVERLAP)
            self._advance(state)

    def cut_short(self, state):
        """Record a burn that was going on when the run ended."""
        if self.active:
            self._end(state)

    def _advance(self, state):
        """Go on to the next piece, or end the burn."""
        self.timer.sign = -self.timer.sign
        if self.pieces is None:
            self.burns.settle(state)
            self.pieces = _pieces(self.burn, state.getMass(), self.burns.backward)
            if self.burns.backward:
                self.pieces.reverse()
            self.first = state
            if self.switch is not None:
                self.switch.start(state)
        else:
            self._stop_clock(state)
            self.pieces.pop(0)
            self.into = 0.0
        if not self.pieces:
            self._place([0.0], state.getDate(), state.getDate())
            self._end(state)
            return
        self._limit_steps(state.getMass(), *self.pieces[0])
        if self.switch is None or self.switch.on:
            self._run(state)
        else:
            self._pause(state)

    def _run(self, state):
        """Put the thrust of the current piece in place, from where it got to."""
        now = self.since = state.getDate()
        duration, coefficients = self.pieces[0]
        left = duration - self.into
        self.next = now.shiftedBy(-left if self.burns.backward else left)
        self._place(
            [c / duration**power for power, c in enumerate(coefficients)],
            self.next if self.burns.backward else now.shiftedBy(-self.into),
            now,
        )
        if self.steps is not None:
            self.steps.limit(self.step_limit)

    def _pause(self, state):
        self._stop_clock(state)
        self._place([0.0], state.getDate(), state.getDate())
        if self.steps is not None:
            self.steps.limit(None)

    def _stop_clock(self, state):
        if self.since is not None:
            ran = abs(state.getDate().durationFrom(self.since))
            self.into += ran
            self.ran += ran
            self.since = None

    def switched(self, state):
        """The engine may run now, or no longer may."""
        if not self.active:
            return
        if self._due(state):
            self._advance(state)
        elif self.switch.on and self.since is None:
            self._run(state)
        elif not self.switch.on:
            self._pause(state)

    def _limit_steps(self, mass, duration, coefficients):
        """Keep the integrator from going far past the end of a piece.

        A step is at most a tenth of it, and uses at most half the mass left.
        """
        flow = sum(abs(c) * 1.1**power for power, c in enumerate(coefficients))
        flow /= self.exhaust
        if not self.burns.backward:
            mass -= _impulse([(duration, coefficients)]) / self.exhaust
        self.step_limit = duration / 10
        if flow:
            self.step_limit = min(self.step_limit, mass / (2 * flow))

    def _place(self, coefficients, reference, now):
        """Use this thrust from ``now`` on, in the direction of the run."""
        # It starts a little early, so that an evaluation at `now` has it too
        segment = self._segment(reference, coefficients)
        if self.burns.backward:
            self.thrust.addValidBefore(segment, now.shiftedBy(_SAME_TIME), True)
        else:
            self.thrust.addValidAfter(segment, now.shiftedBy(-_SAME_TIME), True)

    def _segment(self, reference, coefficients):
        """Thrust (N) as a polynomial in seconds since ``reference``."""
        return PolynomialThrustSegment(
            reference,
            *(
                PolynomialFunction([float(c * axis) for c in coefficients])
                for axis in self.direction
            ),
        )

    def _end(self, state):
        self._stop_clock(state)
        self.over = True
        if self.steps is not None:
            self.steps.limit(None)
        if not self.ran:
            return  # `when` never let the engine run
        before, after = self.first, state
        if self.burns.backward:
            before, after = after, before
        self.burns.applied.append(
            (
                self.burn,
                after,
                before.getMass(),
                after.getMass(),
                self.exhaust * math.log(before.getMass() / after.getMass()),
                self.ran,
            )
        )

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
        if self._due(state):  # not if `settle` has moved on from it already
            self._advance(state)
        return state
