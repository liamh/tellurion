"""Public exports for tellurion.core."""

from importlib import import_module

from tellurion.core._credentials import CredentialsError, credentials, set_credentials
from tellurion.core.element import (
    DEFAULT_EARTH_MU,
    ElementSetT,
    circeltma_names,
    circeltta_names,
    circtimeelements,
    circular,
    element_type,
    equeltma_names,
    equeltta_names,
    equinoctial,
    equtimeelements,
    iscircels,
    isequels,
    iskepels,
    kepeltma_names,
    kepeltta_names,
    kepler,
    plane_names,
    sfdict,
    statefnval,
    timeelements,
)
from tellurion.core.force import DragOptions, ForceEnvironment
from tellurion.core.frame import FrameDescriptor, FrameKind
from tellurion.core.geodetic import (
    DEFAULT_EARTH_MODEL,
    earth_fixed_to_geodetic,
    geodetic_to_earth_fixed,
    lla,
)
from tellurion.core.geog import Station
from tellurion.core.geonames import elev, gnuserid, location, userid
from tellurion.core.horizons import horizons
from tellurion.core.integrator import IntegratorOptions, MultibodyIntegratorOptions
from tellurion.core.maneuver import Maneuver
from tellurion.core.obs import EarthObservationT, azelrange, obsdict1
from tellurion.core.oem import oempvt
from tellurion.core.posvel import (
    PVT,
    PositionBase,
    PositionT,
    PositionVelocityT,
    pvtcart,
    spherical_angle_names,
)
from tellurion.core.propagation import (
    PropagationDerivatives,
    PropagationEphemeris,
    PropagationResult,
    PropagationSample,
)
from tellurion.core.spacetrack import (
    MeanElementSetT,
    satdata,
    spacetrack_history,
    spacetrack_latest,
    spacetrack_query,
    stscdata,
)
from tellurion.core.util import magdiff

__all__ = [
    "DEFAULT_EARTH_MODEL",
    "DEFAULT_EARTH_MU",
    "PVT",
    "CredentialsError",
    "DragOptions",
    "EarthObservationT",
    "ElementSetT",
    "ForceEnvironment",
    "FrameDescriptor",
    "FrameKind",
    "IntegratorOptions",
    "MeanElementSetT",
    "MultibodyIntegratorOptions",
    "PositionBase",
    "PositionT",
    "PositionVelocityT",
    "PropagationDerivatives",
    "PropagationEphemeris",
    "PropagationResult",
    "PropagationSample",
    "Station",
    "azelrange",
    "circeltma_names",
    "circeltta_names",
    "circtimeelements",
    "circular",
    "credentials",
    "earth_fixed_to_geodetic",
    "element_type",
    "elev",
    "equeltma_names",
    "equeltta_names",
    "equinoctial",
    "equtimeelements",
    "geodetic_to_earth_fixed",
    "gnuserid",
    "horizons",
    "iscircels",
    "isequels",
    "iskepels",
    "kepeltma_names",
    "kepeltta_names",
    "kepler",
    "lla",
    "location",
    "magdiff",
    "obsdict1",
    "oempvt",
    "plane_names",
    "pvtcart",
    "satdata",
    "set_credentials",
    "sfdict",
    "spacetrack_history",
    "spacetrack_latest",
    "spacetrack_query",
    "spherical_angle_names",
    "statefnval",
    "stscdata",
    "timeelements",
    "userid",
]

# Optional HDF5 serialization modules are exposed when installed.
try:
    import astropy_hdf5io

    element_hdf5 = import_module("tellurion.core.element_hdf5")
    posvel_hdf5 = import_module("tellurion.core.posvel_hdf5")
    spacetrack_hdf5 = import_module("tellurion.core.spacetrack_hdf5")

    __all__ += ["element_hdf5", "posvel_hdf5", "spacetrack_hdf5"]
except ImportError:
    pass
