"""Lazy Orekit/JVM initialization and symbol loading for tellurion.ork."""

import threading
from importlib import import_module, util as importlib_util
from threading import Lock

__all__ = ["ensure_orekit_initialized", "init_orekit", "orekit_available"]

_INIT_LOCK = Lock()
_VM_INITIALIZED = False
_INIT_ERROR = None

_OREKIT_TOPLEVEL_SUBMODULES = (
    "convert",
    "dsst",
    "element",
    "force",
    "frame",
    "geog",
    "iod",
    "jacobian",
    "multibody",
    "prop",
    "relative",
)
#: The public Orekit-backed names and the submodule defining each. Only
#: these are reachable as ``tellurion.ork.<name>`` (and ``tellurion.<name>``);
#: everything else stays inside its submodule.
_EXPORTS = {
    "deffe": "force",
    "dragforce": "force",
    "kepleranalytic": "force",
    "setgravity": "force",
    "elementval": "element",
    "pvt": "element",
    "sma": "element",
    "tselements": "element",
    "resolve_orekit_frame": "frame",
    "transform_pvt": "frame",
    "transform_state": "frame",
    "geoid_height": "geog",
    "observation_to_position": "geog",
    "siderealtime": "geog",
    "site_state": "geog",
    "state_to_observation": "geog",
    "lambert": "iod",
    "prepare": "prop",
    "propagate": "prop",
    "timerange": "prop",
    "inv_lvlh": "relative",
    "inv_ntw": "relative",
    "lvlh": "relative",
    "ntw": "relative",
}


def init_orekit():
    """Initialize JVM + Orekit data once, explicitly or on first Orekit use."""
    global _VM_INITIALIZED, _INIT_ERROR
    if _VM_INITIALIZED:
        return
    with _INIT_LOCK:
        if _VM_INITIALIZED:
            return
        if _INIT_ERROR is not None:
            raise RuntimeError(
                f"Orekit initialization previously failed: {_INIT_ERROR} "
                "Restart your Python session after fixing the problem."
            ) from _INIT_ERROR
        try:
            import jpype
            import orekit_jpype as orekit

            starting = not jpype.isJVMStarted()
            orekit.initVM()
            if starting and threading.current_thread() is not threading.main_thread():
                _release_starting_thread()
            from java.io import File
            from org.orekit.data import DataContext, DirectoryCrawler

            from tellurion.ork.orekit_data import orekit_data_path

            manager = DataContext.getDefault().getDataProvidersManager()
            manager.addProvider(DirectoryCrawler(File(str(orekit_data_path()))))
            _VM_INITIALIZED = True
        except Exception as exc:
            _INIT_ERROR = exc
            # Imported here: importing tellurion must not load ork submodules
            from tellurion.ork.orekit_data import OrekitDataError

            if isinstance(exc, OrekitDataError):
                # The data, not Java, is the problem; its message says why
                raise RuntimeError(
                    f"Failed to initialize Orekit JVM/data: {exc}"
                ) from exc
            raise RuntimeError(
                f"Failed to initialize Orekit JVM/data: {exc}. "
                "Install/configure Java + orekit-jpype, then call "
                "`tellurion.ork.init_orekit()`."
            ) from exc


def _release_starting_thread():
    """Detach the thread that started the JVM, so it can't block exit.

    The thread that starts the JVM is attached to it as a non-daemon thread,
    and Python's exit waits for every non-daemon Java thread. When that thread
    is a worker thread (a web app's session thread, for example), the
    interpreter then hangs at exit. Detached, the thread re-attaches on its
    next Java call as a daemon thread, as other Python threads do.
    """
    import jpype

    jpype.java.lang.Thread.detach()


def ensure_orekit_initialized():
    """Guard used by Orekit-dependent modules before importing Java classes."""
    init_orekit()


def orekit_available():
    """Return True if orekit-jpype bridge module is importable."""
    return importlib_util.find_spec("orekit_jpype") is not None


def _import_ork_submodule(name):
    module = import_module(f"tellurion.ork.{name}")
    if "." not in name:
        globals()[name] = module
    return module


def __getattr__(name):
    if name in _OREKIT_TOPLEVEL_SUBMODULES:
        return _import_ork_submodule(name)
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module 'tellurion.ork' has no attribute '{name}'")
    ensure_orekit_initialized()
    value = getattr(_import_ork_submodule(module_name), name)
    globals()[name] = value
    return value
