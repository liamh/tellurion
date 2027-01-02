"""Top-level Tellurion public API."""

import ast
import inspect
import sys
import warnings
from functools import wraps
from importlib import import_module as _import_module, util as _importlib_util
from importlib.metadata import PackageNotFoundError, version as _version
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from astropy.table import conf as table_conf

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
    prefnumabstime,
    prefunits,
    quantity_to_array,
    quantity_to_dict,
    rev,
    revolution,
    sifloat,
    siunits,
    striptime,
    tc,
    time_concat,
    timesec,
    to_array,
    tq,
    vstack,
)
from tellurion.core import (
    DEFAULT_EARTH_MODEL,
    DEFAULT_EARTH_MU,
    PVT,
    CredentialsError,
    DragOptions,
    EarthObservationT,
    ElementSetT,
    ForceEnvironment,
    FrameDescriptor,
    FrameKind,
    IntegratorOptions,
    MeanElementSetT,
    MultibodyIntegratorOptions,
    PositionBase,
    PositionT,
    PositionVelocityT,
    PropagationDerivatives,
    PropagationEphemeris,
    PropagationResult,
    PropagationSample,
    SRPOptions,
    Station,
    azelrange,
    circular,
    credentials,
    earth_fixed_to_geodetic,
    element_type,
    equinoctial,
    geodetic_to_earth_fixed,
    horizons,
    kepler,
    lla,
    oempvt,
    plane_names,
    pvtcart,
    set_credentials,
    spacetrack_history,
    spacetrack_latest,
    spacetrack_query,
    spherical_angle_names,
)
from tellurion.samples import SAMPLE_ORBITS, sample_orbit

# Configure printing
table_conf.format_size_threshold = 3
np.set_printoptions(suppress=True, precision=4, linewidth=np.inf)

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
        "Failed to initialize Orekit JVM/data" in text
        or "Orekit initialization previously failed" in text
    )


def _orekit_data_error(exc):
    """Return the OrekitDataError behind ``exc``, if any."""
    from tellurion.ork.orekit_data import OrekitDataError

    current, seen = exc, set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, OrekitDataError):
            return current
        current = current.__cause__ or current.__context__
    return None


def _raise_orekit_runtime_error(exc):
    data_error = _orekit_data_error(exc)
    if data_error is not None:
        # The Orekit data is the problem, not Java; say what is wrong with it
        raise RuntimeError(f"Orekit data could not be loaded: {data_error}") from exc
    raise RuntimeError(
        "Orekit support is not available or failed to initialize "
        f"({exc}). Install/configure Java + orekit-jpype, then retry."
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
        return bool(ork.orekit_available())
    except ImportError:
        return bool(_importlib_util.find_spec("orekit_jpype") is not None)


def orekit_data_info(date=None):
    return _ork_attr("orekit_data_info")(date)


def update_orekit_data(path=None):
    return _ork_attr("update_orekit_data")(path)


if TYPE_CHECKING:
    from tellurion.ork.force import (
        dragforce as dragforce,
        setgravity as setgravity,
        srpforce as srpforce,
    )
    from tellurion.ork.geog import (
        observation_to_position as observation_to_position,
        state_to_observation as state_to_observation,
    )
    from tellurion.ork.iod import lambert as lambert
    from tellurion.ork.prop import prepare as prepare, propagate as propagate
    from tellurion.ork.relative import lvlh as lvlh, ntw as ntw
else:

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

    def srpforce(*args, **kwargs):
        """Add solar radiation pressure to an Orekit force environment."""
        return _ork_attr("srpforce")(*args, **kwargs)

    def state_to_observation(*args, **kwargs):
        """Compute a ground-station observation of a position or state."""
        return _ork_attr("state_to_observation")(*args, **kwargs)

    def observation_to_position(*args, **kwargs):
        """Compute a position from a ground-station observation with range."""
        return _ork_attr("observation_to_position")(*args, **kwargs)

    def lambert(*args, **kwargs):
        """Solve Lambert's problem between two positions."""
        return _ork_attr("lambert")(*args, **kwargs)

    def ntw(*args, **kwargs):
        """Relative state in the primary's NTW frame."""
        return _ork_attr("ntw")(*args, **kwargs)

    def lvlh(*args, **kwargs):
        """Relative state in the primary's LVLH frame."""
        return _ork_attr("lvlh")(*args, **kwargs)


def siderealtime(*args, **kwargs):
    """Compute sidereal time using Orekit reference frames."""
    return _ork_attr("siderealtime")(*args, **kwargs)


def ut1_utc(*args, **kwargs):
    """UT1 - UTC from the Earth orientation data Tellurion uses."""
    return _ork_attr("ut1_utc")(*args, **kwargs)


def with_ut1(*args, **kwargs):
    """A copy of ``time`` whose UT1 agrees with Tellurion's."""
    return _ork_attr("with_ut1")(*args, **kwargs)


def resolve_orekit_frame(*args, **kwargs):
    """Resolve a supported frame descriptor to an Orekit Frame."""
    return _ork_attr("resolve_orekit_frame")(*args, **kwargs)


def geoid_height(*args, **kwargs):
    """Height of the geoid above the Earth-model ellipsoid at LLA points."""
    return _ork_attr("geoid_height")(*args, **kwargs)


def site_state(*args, **kwargs):
    """Compute a ground station's position and velocity in a celestial frame."""
    return _ork_attr("site_state")(*args, **kwargs)


def elementval(*args, **kwargs):
    """Compute orbital element values from a state or a series of states."""
    return _ork_attr("elementval")(*args, **kwargs)


def sma(*args, **kwargs):
    """Compute semimajor axis from related orbit parameters."""
    return _ork_attr("sma")(*args, **kwargs)


def timerange(*args, **kwargs):
    """Time span covered by a prepared propagation."""
    return _ork_attr("timerange")(*args, **kwargs)


def inv_ntw(*args, **kwargs):
    """Inverse of `ntw`: a state from a relative NTW state."""
    return _ork_attr("inv_ntw")(*args, **kwargs)


def inv_lvlh(*args, **kwargs):
    """Inverse of `lvlh`: a state from a relative LVLH state."""
    return _ork_attr("inv_lvlh")(*args, **kwargs)


_INTERNAL = "it is an internal name, with no public replacement"

# Names that were public until 0.2.3 (#140), each with what to use instead.
# They still work, with a DeprecationWarning.
_DEPRECATED = {
    "iskepels": 'use tell.element_type(x) == "keplerian"',
    "isequels": 'use tell.element_type(x) == "equinoctial"',
    "iscircels": 'use tell.element_type(x) == "circular"',
    "tselements": "use tell.elementval, which takes a series of states too",
    "pvt": "use the element set's method, orbit.pvt()",
    "transform_state": "use the state's method, state.transform_to(frame)",
    "transform_pvt": "use the state's method, state.transform_to(frame)",
    "kepleranalytic": 'use tell.propagate(..., propagator="keplerian"), with '
    "forceenv=tell.setgravity(0, 0, earth_model=...) for another Earth model",
    "magdiff": "use np.linalg.norm(a - b, axis=-1)",
    **dict.fromkeys(
        (
            "circeltma_names",
            "circeltta_names",
            "circtimeelements",
            "elev",
            "equeltma_names",
            "equeltta_names",
            "equtimeelements",
            "gnuserid",
            "kepeltma_names",
            "kepeltta_names",
            "location",
            "obsdict1",
            "satdata",
            "sfdict",
            "statefnval",
            "stscdata",
            "timeelements",
        ),
        _INTERNAL,
    ),
}


def __getattr__(name):
    """Deprecated names, and lazy Orekit symbols for advanced/internal use."""
    if name in _DEPRECATED:
        warnings.warn(
            f"tellurion.{name} is deprecated: {_DEPRECATED[name]}",
            DeprecationWarning,
            stacklevel=2,
        )
        # Not cached in globals(), so that each use warns
        return getattr(_core, name) if hasattr(_core, name) else _ork_attr(name)
    if name == "userid":
        warnings.warn(
            "tellurion.userid is deprecated, and setting it never changed the "
            "GeoNames userid: set GEONAMES_USERID, or call "
            'tell.set_credentials("geonames", userid=...)',
            DeprecationWarning,
            stacklevel=2,
        )
        return _core.geonames.userid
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
    "DEFAULT_EARTH_MODEL",
    "DEFAULT_EARTH_MU",
    "PVT",
    "SAMPLE_ORBITS",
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
    "SRPOptions",
    "Station",
    "__version__",
    "abstime",
    "azelrange",
    "change_units",
    "circular",
    "credentials",
    "dragforce",
    "earth_fixed_to_geodetic",
    "element_type",
    "elementval",
    "equinoctial",
    "from_array",
    "fromtime",
    "geodetic_to_earth_fixed",
    "geoid_height",
    "gravconstunits",
    "hcat",
    "horizons",
    "hstack",
    "init_orekit",
    "inv_lvlh",
    "inv_ntw",
    "kepler",
    "lambert",
    "lla",
    "lvlh",
    "make_quantity",
    "normalizeangle",
    "ntw",
    "observation_to_position",
    "oempvt",
    "orekit_available",
    "orekit_data_info",
    "orkunits",
    "plane_names",
    "prefnumabstime",
    "prefunits",
    "prepare",
    "propagate",
    "pvtcart",
    "quantity_to_array",
    "quantity_to_dict",
    "resolve_orekit_frame",
    "rev",
    "revolution",
    "sample_orbit",
    "set_credentials",
    "setgravity",
    "siderealtime",
    "sifloat",
    "site_state",
    "siunits",
    "sma",
    "spacetrack_history",
    "spacetrack_latest",
    "spacetrack_query",
    "spherical_angle_names",
    "srpforce",
    "state_to_observation",
    "striptime",
    "tc",
    "time_concat",
    "timerange",
    "timesec",
    "to_array",
    "tq",
    "update_orekit_data",
    "ut1_utc",
    "vstack",
    "with_ut1",
]

__all__ += [
    _name
    for _name in ("element_hdf5", "posvel_hdf5", "spacetrack_hdf5")
    if hasattr(_core, _name)
]


class _SourceDefault:
    """A default value shown as it is written in the source, e.g. ``force.deffe``."""

    def __init__(self, text):
        self._text = text

    def __repr__(self):
        return self._text


_PLAIN_VALUES = (str, int, float, bool, type(None))


def _module_constants(tree):
    """Plain values a module's source gives its names: literal assignments,
    and names imported from modules that are already loaded (so nothing is
    imported, and the JVM is not started).
    """
    constants = {}
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            try:
                constants[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                pass
        elif (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module in sys.modules
            and not node.module.startswith("tellurion.ork")
        ):
            for alias in node.names:
                # vars(), not getattr: a module __getattr__ could import more
                value = vars(sys.modules[node.module]).get(alias.name)
                if isinstance(value, _PLAIN_VALUES):
                    constants[alias.asname or alias.name] = value
    return constants


def _default_from_source(node, constants):
    """A default's value if it is a literal or a plain-valued module name,
    otherwise its source text.
    """
    if isinstance(node, ast.Name) and node.id in constants:
        return constants[node.id]
    try:
        return ast.literal_eval(node)
    except (ValueError, SyntaxError):
        return _SourceDefault(ast.unparse(node))


def _signature_from_source(function, constants):
    """The `inspect.Signature` of a function parsed by `ast`, without importing it."""
    arguments = function.args
    Parameter = inspect.Parameter

    def parameter(argument, kind, default=Parameter.empty):
        annotation = (
            Parameter.empty
            if argument.annotation is None
            else _SourceDefault(ast.unparse(argument.annotation))
        )
        return Parameter(argument.arg, kind, default=default, annotation=annotation)

    positional = arguments.posonlyargs + arguments.args
    defaults = [_default_from_source(node, constants) for node in arguments.defaults]
    defaults = [Parameter.empty] * (len(positional) - len(defaults)) + defaults
    positional_only = len(arguments.posonlyargs)
    parameters = [
        parameter(
            argument,
            Parameter.POSITIONAL_ONLY
            if index < positional_only
            else Parameter.POSITIONAL_OR_KEYWORD,
            default,
        )
        for index, (argument, default) in enumerate(
            zip(positional, defaults, strict=True)
        )
    ]
    if arguments.vararg is not None:
        parameters.append(parameter(arguments.vararg, Parameter.VAR_POSITIONAL))
    keyword_only = zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True)
    for argument, default in keyword_only:
        parameters.append(
            parameter(
                argument,
                Parameter.KEYWORD_ONLY,
                Parameter.empty
                if default is None
                else _default_from_source(default, constants),
            )
        )
    if arguments.kwarg is not None:
        parameters.append(parameter(arguments.kwarg, Parameter.VAR_KEYWORD))
    return_annotation = (
        inspect.Signature.empty
        if function.returns is None
        else _SourceDefault(ast.unparse(function.returns))
    )
    return inspect.Signature(parameters, return_annotation=return_annotation)


def _compiled_docstring(doc):
    """A docstring read from source as the compiler stores it.

    From Python 3.13 the compiler strips docstrings' indentation: the first
    line's leading whitespace, the other lines' common indent, and lines of
    only whitespace. A wrapper's docstring, read from source, matches its
    implementation's only if cleaned the same way.
    """
    if doc is None or sys.version_info < (3, 13):
        return doc
    lines = doc.expandtabs().split("\n")
    indents = [len(line) - len(line.lstrip(" ")) for line in lines[1:] if line.strip()]
    margin = min(indents, default=0)
    rest = [line[margin:] if line.strip() else "" for line in lines[1:]]
    return "\n".join([lines[0].lstrip(" "), *rest])


def _sync_wrappers_from_ork():
    """Give the top-level wrappers the docstrings and signatures of their
    `tellurion.ork` implementations, for help() and Sphinx.

    The implementations are read from source with `ast`, not imported:
    importing them starts the JVM and loads Orekit data (#27), which
    ``import tellurion`` must not do. Functions defined in
    ``tellurion/ork/__init__.py`` itself are taken directly, since that
    module does not start the JVM.
    """
    import tellurion.ork as ork

    package = Path(ork.__file__).parent
    trees = {}
    for name in __all__:
        wrapper = globals().get(name)
        if not callable(wrapper) or getattr(wrapper, "__module__", None) != __name__:
            continue
        if name in vars(ork):
            implementation = vars(ork)[name]
            wrapper.__doc__ = implementation.__doc__ or wrapper.__doc__
            wrapper.__signature__ = inspect.signature(implementation)
            continue
        for module in [ork._EXPORTS[name]] if name in ork._EXPORTS else []:
            if module not in trees:
                path = package / (module.replace(".", "/") + ".py")
                tree = ast.parse(path.read_text(encoding="utf-8"))
                trees[module] = (tree, _module_constants(tree))
            tree, constants = trees[module]
            functions = (ast.FunctionDef, ast.AsyncFunctionDef)
            function = next(
                (
                    node
                    for node in reversed(tree.body)
                    if isinstance(node, functions) and node.name == name
                ),
                None,
            )
            if function is not None:
                wrapper.__doc__ = (
                    _compiled_docstring(ast.get_docstring(function, clean=False))
                    or wrapper.__doc__
                )
                wrapper.__signature__ = _signature_from_source(function, constants)
                break


_sync_wrappers_from_ork()
