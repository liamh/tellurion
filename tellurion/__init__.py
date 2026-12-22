"""Top-level Tellurion public API."""

from importlib import import_module as _import_module, util as _importlib_util
from importlib.metadata import PackageNotFoundError, version as _version
import inspect
from functools import wraps

import numpy as np
from astropy.table import conf as table_conf

# Configure printing
table_conf.format_size_threshold = 3
np.set_printoptions(suppress=True, precision=4, linewidth=np.inf)

import tellurion.core as _core
from tellurion.astro import (
    abstime,
    change_units,
    from_array,
    fromtime,
    gravconstunits,
    hcat,
    hstack,
    make_quantity,
    normalizeangle,
    orkunits,
    prefunits,
    prefnumabstime,
    quantity_to_array,
    quantity_to_dict,
    rev,
    revolution,
    siunits,
    sifloat,
    striptime,
    tc,
    time_concat,
    timesec,
    to_array,
    tq,
    vstack,
)
from tellurion.core import (
    DEFAULT_EARTH_ELLIPSOID,
    FrameDescriptor,
    FrameKind,
    ForceEnvironment,
    DragOptions,
    IntegratorOptions,
    MultibodyIntegratorOptions,
    PVT,
    EarthObservationT,
    GeodeticLocation,
    ElementSetT,
    MeanElementSetT,
    PositionBase,
    PositionT,
    PositionVelocityT,
    PropagationDerivatives,
    PropagationEphemeris,
    PropagationResult,
    PropagationSample,
    azelrange,
    cartesian_to_lla,
    circular,
    circeltma_names,
    circeltta_names,
    circtimeelements,
    earthloc,
    earth_fixed_to_geodetic,
    elev,
    equeltma_names,
    equeltta_names,
    equinoctial,
    equtimeelements,
    gnuserid,
    geodetic_to_earth_fixed,
    horizons,
    iscircels,
    isequels,
    iskepels,
    kepeltma_names,
    kepeltta_names,
    kepler,
    location,
    lla,
    lla_to_cartesian,
    magdiff,
    nullisland,
    oempvt,
    obsdict1,
    is_station,
    observer_location,
    pvtcart,
    satdata,
    sfdict,
    spacetrack_history,
    spacetrack_latest,
    spacetrack_query,
    statefnval,
    stscdata,
    timeelements,
    userid,
)

try:
    __version__ = _version("tellurion")
except PackageNotFoundError:
    __version__ = "0+unknown"

# Whether Orekit bridge module appears importable; does not initialize JVM.
_ORK_AVAILABLE = _importlib_util.find_spec("orekit_jpype") is not None


def _is_missing_orekit_bridge_error(exc):
    current = exc
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ModuleNotFoundError):
            if (current.name or "").startswith("orekit_jpype"):
                return True
        elif isinstance(current, ImportError):
            if (getattr(current, "name", "") or "").startswith("orekit_jpype"):
                return True
        current = current.__cause__ or current.__context__
    return False


def _is_orekit_init_error(exc):
    text = str(exc)
    return (
        "Failed to initialize Orekit JVM/data." in text
        or "Orekit initialization previously failed." in text
    )


def _raise_orekit_runtime_error(exc):
    raise RuntimeError(
        "Orekit support is not available or failed to initialize. "
        "Install/configure Java + orekit-jpype, then retry."
    ) from exc


def _ork_attr(name):
    """Fetch a lazy Orekit-backed symbol from tellurion.ork."""
    if not _ORK_AVAILABLE:
        _raise_orekit_runtime_error(RuntimeError("orekit_jpype not available"))
    try:
        value = getattr(_import_module("tellurion.ork"), name)
    except RuntimeError as exc:
        if _is_missing_orekit_bridge_error(exc) or _is_orekit_init_error(exc):
            _raise_orekit_runtime_error(exc)
        raise
    except ModuleNotFoundError as exc:
        if _is_missing_orekit_bridge_error(exc):
            _raise_orekit_runtime_error(exc)
        raise
    if callable(value):
        @wraps(value)
        def _wrapped(*args, **kwargs):
            try:
                return value(*args, **kwargs)
            except RuntimeError as exc:
                if _is_missing_orekit_bridge_error(exc) or _is_orekit_init_error(exc):
                    _raise_orekit_runtime_error(exc)
                raise
        return _wrapped
    return value


def init_orekit():
    """Initialize JVM + Orekit data explicitly."""
    return _ork_attr("init_orekit")()


def orekit_available():
    """Return True if orekit-jpype bridge module is importable."""
    try:
        ork = _import_module("tellurion.ork")
        return bool(getattr(ork, "orekit_available")())
    except Exception:
        return bool(_importlib_util.find_spec("orekit_jpype") is not None)


def prepare(*args, **kwargs):
    """Prepare an Orekit-backed propagation."""
    return _ork_attr("prepare")(*args, **kwargs)


def propagate(*args, **kwargs):
    """Propagate an initial state or evaluate a prepared propagation."""
    return _ork_attr("propagate")(*args, **kwargs)


def setgravity(*args, **kwargs):
    """Create an Orekit force environment."""
    return _ork_attr("setgravity")(*args, **kwargs)


def dragforce(*args, **kwargs):
    """Add atmospheric drag to an Orekit force environment."""
    return _ork_attr("dragforce")(*args, **kwargs)


def siderealtime(*args, **kwargs):
    """Compute sidereal time using Orekit reference frames."""
    return _ork_attr("siderealtime")(*args, **kwargs)


def resolve_orekit_frame(*args, **kwargs):
    """Resolve a supported frame descriptor to an Orekit Frame."""
    return _ork_attr("resolve_orekit_frame")(*args, **kwargs)


def transform_pvt(*args, **kwargs):
    """Transform a PVT state or series to a supported inertial frame."""
    return _ork_attr("transform_pvt")(*args, **kwargs)

def transform_state(*args, **kwargs):
    """Transform a position or position-velocity state to a supported frame."""
    return _ork_attr("transform_state")(*args, **kwargs)

def state_to_observation(*args, **kwargs):
    """Compute an Earth observation from a position or state."""
    return _ork_attr("state_to_observation")(*args, **kwargs)

def site_state(*args, **kwargs):
    """Compute an Earth site's position and velocity in a celestial frame."""
    return _ork_attr("site_state")(*args, **kwargs)

def observation_to_position(*args, **kwargs):
    """Compute a position from an Earth observation with range."""
    return _ork_attr("observation_to_position")(*args, **kwargs)

def observation_to_state(*args, **kwargs):
    """Compute a position-only state from an Earth observation with range."""
    return _ork_attr("observation_to_state")(*args, **kwargs)


def elementval(*args, **kwargs):
    """Compute orbital element values from a state representation."""
    return _ork_attr("elementval")(*args, **kwargs)


def pvt(*args, **kwargs):
    """Convert an Orekit/object representation to PositionVelocityT."""
    return _ork_attr("pvt")(*args, **kwargs)


def allplane(*args, **kwargs):
    return _ork_attr("allplane")(*args, **kwargs)


def sma(*args, **kwargs):
    """Compute semimajor axis from related orbit parameters."""
    return _ork_attr("sma")(*args, **kwargs)


def kepleranalytic(*args, **kwargs):
    """Create a Kepler-only Orekit force environment."""
    return _ork_attr("kepleranalytic")(*args, **kwargs)


def tselements(*args, **kwargs):
    """Build a TimeSeries of orbital elements from one or more states."""
    return _ork_attr("tselements")(*args, **kwargs)


def __getattr__(name):
    """Fallback lazy Orekit symbol exposure for advanced/internal use."""
    if name in ("element_hdf5", "posvel_hdf5", "spacetrack_hdf5"):
        if hasattr(_core, name):
            value = getattr(_core, name)
            globals()[name] = value
            return value
        raise AttributeError(f"module 'tellurion' has no attribute '{name}'")

    try:
        value = _ork_attr(name)
    except AttributeError as exc:
        raise AttributeError(f"module 'tellurion' has no attribute '{name}'") from exc
    globals()[name] = value
    return value


__all__ = [
    "__version__",
    "DEFAULT_EARTH_ELLIPSOID",
    "ElementSetT",
    "EarthObservationT",
    "GeodeticLocation",
    "DragOptions",
    "FrameDescriptor",
    "FrameKind",
    "ForceEnvironment",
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
    "abstime",
    "allplane",
    "azelrange",
    "cartesian_to_lla",
    "change_units",
    "circular",
    "circeltma_names",
    "circeltta_names",
    "circtimeelements",
    "dragforce",
    "earthloc",
    "earth_fixed_to_geodetic",
    "elev",
    "elementval",
    "equeltma_names",
    "equeltta_names",
    "equinoctial",
    "equtimeelements",
    "from_array",
    "fromtime",
    "gnuserid",
    "geodetic_to_earth_fixed",
    "horizons",
    "gravconstunits",
    "hcat",
    "hstack",
    "init_orekit",
    "iscircels",
    "isequels",
    "iskepels",
    "kepeltma_names",
    "kepeltta_names",
    "kepler",
    "kepleranalytic",
    "location",
    "lla",
    "lla_to_cartesian",
    "magdiff",
    "make_quantity",
    "normalizeangle",
    "orkunits",
    "obsdict1",
    "prefunits",
    "nullisland",
    "oempvt",
    "observer_location",
    "is_station",
    "observation_to_position",
    "observation_to_state",
    "orekit_available",
    "prefnumabstime",
    "prepare",
    "propagate",
    "pvt",
    "pvtcart",
    "resolve_orekit_frame",
    "quantity_to_array",
    "quantity_to_dict",
    "rev",
    "revolution",
    "setgravity",
    "siderealtime",
    "satdata",
    "sfdict",
    "siunits",
    "sifloat",
    "sma",
    "spacetrack_history",
    "spacetrack_latest",
    "spacetrack_query",
    "statefnval",
    "state_to_observation",
    "site_state",
    "stscdata",
    "striptime",
    "tc",
    "timeelements",
    "time_concat",
    "timesec",
    "transform_pvt",
    "transform_state",
    "to_array",
    "tselements",
    "tq",
    "userid",
    "vstack",
]

for _opt_name in ("element_hdf5", "posvel_hdf5", "spacetrack_hdf5"):
    if hasattr(_core, _opt_name):
        __all__.append(_opt_name)

# Mapping of parameter names to their clean signature representations for Sphinx/help()
_CLEAN_PARAM_REPRS = {
    "forceenv": "force.deffe",
    "unitlookup": "units.prefunits",
}

# Synchronize docstrings, signatures, and clean defaults from
# tellurion.ork onto top-level wrappers
try:
    import tellurion.ork as _ork_module

    for _name in __all__:
        _wrapper = globals().get(_name)
        if callable(_wrapper) and hasattr(_ork_module, _name):
            _impl = getattr(_ork_module, _name)

            # 1. Sync Docstrings
            if hasattr(_impl, "__doc__") and _impl.__doc__:
                _wrapper.__doc__ = _impl.__doc__

            # 2. Sync Signatures & Format Defaults
            try:
                sig = inspect.signature(_impl)
                new_params = []
                for param_name, param in sig.parameters.items():
                    if param_name in _CLEAN_PARAM_REPRS:
                        display_str = _CLEAN_PARAM_REPRS[param_name]

                        class _DefaultDisplay:
                            def __init__(self, repr_str):
                                self._repr_str = repr_str

                            def __repr__(self):
                                return self._repr_str

                        param = param.replace(default=_DefaultDisplay(display_str))
                    new_params.append(param)

                _wrapper.__signature__ = sig.replace(parameters=new_params)
            except (ValueError, TypeError):
                pass
except Exception:
    # Gracefully handle missing Orekit/Java dependencies during bare import
    pass
