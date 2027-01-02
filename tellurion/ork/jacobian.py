import numpy as np

from tellurion.ork import ensure_orekit_initialized
from tellurion.ork.force import parameter_columns

ensure_orekit_initialized()

from org.hipparchus.linear import MatrixUtils

# setupMatricesComputation https://www.orekit.org/static/apidocs/org/orekit/propagation/AbstractPropagator.html#setupMatricesComputation(java.lang.String,org.hipparchus.linear.RealMatrix,org.orekit.utils.DoubleArrayDictionary)
# Tutorial example https://gitlab.orekit.org/orekit/orekit-tutorials/-/blob/develop/src/main/java/org/orekit/tutorials/propagation/StateTransitionMatrixPropagation.java


def _add_stm(propagator, dimension=6):
    """Request that the state-transition matrix be added to the
    propagation computation; dimension = 6 without mass, 7 with
    mass. Returns the harvester.
    """
    initstm = MatrixUtils.createRealIdentityMatrix(dimension)
    # or could be None if dimension = 6
    return propagator.setupMatricesComputation("STM", initstm, None)


def stm(harvester, finalstate):
    """Return the computed state-transition matrix with dimensions in
    3x3 blocks [[none, seconds],[1/seconds, none]].
    """
    return np.array(harvester.getStateTransitionMatrix(finalstate).getData())


def pjac(harvester, finalstate, forceenv):
    """Return the force parameters Jacobian and its column names.

    The matrix is None if Orekit provides none. Columns are named
    ``'drag coefficient'``, ``'drag area'``, ``'reflection coefficient'`` and
    ``'radiation area'``; see
    `tellurion.ork.force.parameter_columns`.
    """
    columns = parameter_columns(
        forceenv, [str(name) for name in harvester.getJacobiansColumnsNames()]
    )
    names = tuple(name for name, _ in columns)
    fs = harvester.getParametersJacobian(finalstate)
    if not fs:
        return None, names
    return np.array(fs.getData()) * [scale for _, scale in columns], names
