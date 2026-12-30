"""Watch for the fix to Orekit issue 2043 (Tellurion #109).

Orekit's Brouwer-Lyddane propagator, from 12.2 through at least 13.1.10, has
five short-period coefficients that differ from Brouwer's expressions
(https://gitlab.orekit.org/orekit/orekit/-/issues/2043). A first-order theory
leaves errors of order J2², so halving J2 should divide its error by about 4;
with the wrong coefficients the error is of order J2, and halving J2 divides
it by 2.

If this test fails because the ratio is now near 4, Orekit has been fixed.
Then remove the `upstream` label from #109 and revisit:
- the warning in prop.rst ("Brouwer-Lyddane (zonal perturbations)") and the
  Brouwer-Lyddane passages of the numerical-propagation and mean/osculating
  tutorials;
- the near-circular conversion advice in prop.rst, and the fallback to a
  1e-5 conversion tolerance in `tellurion.ork.prop` (#72), which work around
  conversion failures the bug causes;
- this test, which should then check the ratio of 4.
"""

import numpy as np
import pytest

MU = 3.986004415e14
AE = 6378136.3
C20 = -1.0826266835531513e-3


def _one_day_error(c20):
    """Largest Brouwer-Lyddane position error over a day for a GNSS orbit,
    against numerical propagation with the same J2-only field, as in the
    Orekit issue.
    """
    from org.hipparchus.ode.nonstiff import DormandPrince853Integrator
    from org.orekit.attitudes import FrameAlignedProvider
    from org.orekit.forces.gravity import HolmesFeatherstoneAttractionModel
    from org.orekit.forces.gravity.potential import GravityFieldFactory, TideSystem
    from org.orekit.frames import FramesFactory
    from org.orekit.orbits import KeplerianOrbit, OrbitType, PositionAngleType
    from org.orekit.propagation import PropagationType, Propagator, SpacecraftState
    from org.orekit.propagation.analytical import BrouwerLyddanePropagator
    from org.orekit.propagation.conversion.osc2mean import FixedPointConverter
    from org.orekit.propagation.numerical import NumericalPropagator
    from org.orekit.time import AbsoluteDate

    frame = FramesFactory.getEME2000()
    epoch = AbsoluteDate.J2000_EPOCH.shiftedBy(584.0)
    field = GravityFieldFactory.getNormalizedProvider(
        AE,
        MU,
        TideSystem.UNKNOWN,
        [[1.0], [0.0, 0.0], [c20 / np.sqrt(5.0), 0.0, 0.0]],
        [[0.0], [0.0, 0.0], [0.0, 0.0, 0.0]],
    )
    orbit = KeplerianOrbit(
        26560e3,
        0.01,
        np.radians(55.0),
        1.1,
        0.3,
        0.4,
        PositionAngleType.TRUE,
        frame,
        epoch,
        MU,
    )
    tolerances = NumericalPropagator.tolerances(1e-6, orbit, OrbitType.CARTESIAN)
    numerical = NumericalPropagator(
        DormandPrince853Integrator(1e-3, 300.0, tolerances[0], tolerances[1])
    )
    numerical.setOrbitType(OrbitType.CARTESIAN)
    numerical.addForceModel(HolmesFeatherstoneAttractionModel(frame, field))
    numerical.setInitialState(SpacecraftState(orbit))
    analytic = BrouwerLyddanePropagator(
        orbit,
        FrameAlignedProvider.of(frame),
        Propagator.DEFAULT_MASS,
        AE,
        MU,
        c20,
        0.0,
        0.0,
        0.0,
        PropagationType.OSCULATING,
        0.0,
        FixedPointConverter(1e-13, 500, 1.0),
    )
    errors = []
    for seconds in np.arange(0.0, 86401.0, 1800.0):
        date = epoch.shiftedBy(float(seconds))
        errors.append(
            numerical.propagate(date)
            .getPosition()
            .distance(analytic.propagate(date).getPosition())
        )
    return max(errors)


def test_brouwer_lyddane_error_is_first_order_in_j2():
    from tellurion.ork import ensure_orekit_initialized

    ensure_orekit_initialized()
    full = _one_day_error(C20)
    half = _one_day_error(C20 / 2)
    assert full > 1e3, "Brouwer-Lyddane is now within a kilometer: see the docstring"
    assert full / half == pytest.approx(2.0, abs=0.1), (
        "Halving J2 no longer halves the Brouwer-Lyddane error: Orekit issue "
        "2043 may be fixed; see this module's docstring"
    )
