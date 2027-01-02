"""Lazy Orekit/JVM initialization and symbol loading for tellurion.ork."""

import threading
from importlib import import_module, util as importlib_util
from threading import Lock

__all__ = ["ensure_orekit_initialized", "init_orekit", "orekit_available"]

_INIT_LOCK = Lock()
_VM_INITIALIZED = False
_INIT_ERROR = None
_DATA_PATH = None
_DATA_SOURCE = None
_DATA_SNAPSHOT = None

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
    "srpforce": "force",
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
    "ut1_utc": "geog",
    "with_ut1": "geog",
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
    global _VM_INITIALIZED, _INIT_ERROR, _DATA_PATH, _DATA_SOURCE, _DATA_SNAPSHOT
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
            vmargs = _use_bundled_java_if_none() if starting else None
            orekit.initVM(vmargs=vmargs)
            if starting and threading.current_thread() is not threading.main_thread():
                _release_starting_thread()
            from java.io import File
            from org.orekit.data import DataContext, DirectoryCrawler

            from tellurion.ork.orekit_data import _data_selection

            path, source, snapshot = _data_selection()
            manager = DataContext.getDefault().getDataProvidersManager()
            manager.addProvider(DirectoryCrawler(File(str(path))))
            _DATA_PATH, _DATA_SOURCE, _DATA_SNAPSHOT = path, source, snapshot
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
    _check_leap_seconds()


def _check_leap_seconds():
    """Warn, once Orekit has started, if its leap seconds differ from
    Astropy's (#224). A failure of the check itself doesn't stop Tellurion.
    """
    try:
        from tellurion.ork import convert

        convert._check_leap_seconds()
    except Warning:
        raise  # a warning made an error by the warnings filter
    except Exception:  # noqa: BLE001, S110 - the check is advisory
        pass


# Java 24 and later warn, at start-up, that JPype loads its native library,
# and that a future release will block it unless this is given; the option
# exists from Java 22 (#146)
_NATIVE_ACCESS = "--enable-native-access=ALL-UNNAMED"


def _use_bundled_java_if_none():
    """Point JAVA_HOME at the bundled Java runtime if JPype finds no Java.

    JPype finds a Java installed on the system or named by ``JAVA_HOME``,
    and that one is used. Without either, as on a Windows laptop with no
    Java installed, ``JAVA_HOME`` is set to the Java runtime the jdk4py
    package bundles, which Tellurion requires: JPype doesn't look for it,
    and orekit_jpype asks JPype for the JVM again after starting it, so
    naming the library alone isn't enough.

    Returns the JVM options to start it with: ``--enable-native-access``
    for the bundled runtime, whose version is known, and none for a Java
    found otherwise, which may be too old to accept it.
    """
    import os

    import jpype

    try:
        jpype.getDefaultJVMPath()
    except jpype.JVMNotFoundException:
        import jdk4py

        os.environ["JAVA_HOME"] = str(jdk4py.JAVA_HOME)
        jpype.getDefaultJVMPath()  # raises, saying why, if it has no JVM
        if jdk4py.JAVA_VERSION[0] >= 22:
            return _NATIVE_ACCESS
    return None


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


def orekit_data_info(date=None):
    """Report the Orekit data in use and its coverage.

    Parameters
    ----------
    date : str, datetime.date, datetime.datetime or astropy.time.Time, optional
        UTC date to compare with the data dates; defaults to today in UTC.

    Returns
    -------
    dict
        ``source`` (``TELLURION_OREKIT_DATA``, ``installed snapshot`` or
        ``cache``), ``path``, ``snapshot_commit``, and ``date``. The ``eop``,
        ``space_weather`` and ``leap_seconds`` entries each have ``end``,
        ``past_end`` and ``action``. Dates are datetime.date objects. Action
        is None when not past the end. Missing data has an end and past_end
        of None, with advice in action. The leap-second date is the last known
        leap, not an expiration date: a later date alone does not mean that
        the table is stale.
    """
    from tellurion.ork.orekit_data import _data_info

    return _data_info(date)


def update_orekit_data(path=None):
    """Download current Orekit data and print the setting needed to use it.

    The default destination is the Tellurion cache. Set the printed
    environment variable and start a new Python session to use the download;
    data already loaded in this session does not change. An active data
    directory cannot be overwritten: choose another path instead.

    Returns
    -------
    pathlib.Path
        The downloaded data directory.
    """
    from tellurion.ork.orekit_data import _update_data

    return _update_data(path)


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
