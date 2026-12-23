"""Public exports for tellurion.core."""

from importlib import import_module

from tellurion.core.element import (
    DEFAULT_EARTH_MU,
    ElementSetT,
    circeltma_names,
    circeltta_names,
    circtimeelements,
    circular,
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
from tellurion.core.frame import FrameDescriptor, FrameKind
from tellurion.core.force import DragOptions, ForceEnvironment
from tellurion.core.integrator import IntegratorOptions, MultibodyIntegratorOptions
from tellurion.core.propagation import (
    PropagationDerivatives, PropagationEphemeris, PropagationResult, PropagationSample,
)
from tellurion.core.geog import Station
from tellurion.core.geodetic import (
    DEFAULT_EARTH_MODEL, earth_fixed_to_geodetic, geodetic_to_earth_fixed, lla,
)
from tellurion.core.geonames import elev, gnuserid, location, userid
from tellurion.core.horizons import horizons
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
    "ElementSetT",
    "Station",
    "DEFAULT_EARTH_MODEL",
    "DEFAULT_EARTH_MU",
    "EarthObservationT",
    "DragOptions",
    "ForceEnvironment",
    "FrameDescriptor",
    "FrameKind",
    "IntegratorOptions",
    "MultibodyIntegratorOptions",
    "MeanElementSetT",
    "PVT",
    "PositionBase",
    "PositionT",
    "PositionVelocityT",
    "PropagationDerivatives",
    "PropagationEphemeris",
    "PropagationResult",
    "PropagationSample",
    "azelrange",
    "circular",
    "circeltma_names",
    "circeltta_names",
    "circtimeelements",
    "earth_fixed_to_geodetic",
    "elev",
    "equeltma_names",
    "equeltta_names",
    "equinoctial",
    "equtimeelements",
    "gnuserid",
    "geodetic_to_earth_fixed",
    "horizons",
    "iscircels",
    "isequels",
    "iskepels",
    "kepeltma_names",
    "kepeltta_names",
    "kepler",
    "plane_names",
    "location",
    "lla",
    "magdiff",
    "oempvt",
    "obsdict1",
    "pvtcart",
    "spherical_angle_names",
    "satdata",
    "sfdict",
    "spacetrack_history",
    "spacetrack_latest",
    "spacetrack_query",
    "statefnval",
    "stscdata",
    "timeelements",
    "userid",
]

# Optional HDF5 serialization modules are exposed when installed.
try:
    import astropy_hdf5io  # noqa: F401

    element_hdf5 = import_module("tellurion.core.element_hdf5")
    posvel_hdf5 = import_module("tellurion.core.posvel_hdf5")
    spacetrack_hdf5 = import_module("tellurion.core.spacetrack_hdf5")

    __all__.extend(["element_hdf5", "posvel_hdf5", "spacetrack_hdf5"])
except ImportError:
    pass
