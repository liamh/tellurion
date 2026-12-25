"""``import tellurion`` must not start the JVM (issue #27)."""

import inspect
import subprocess
import sys

import tellurion


def _run(code):
    subprocess.run([sys.executable, "-c", code], check=True)


def test_import_does_not_start_the_jvm():
    _run(
        "import sys, jpype, tellurion\n"
        "assert not jpype.isJVMStarted()\n"
        "loaded = [m for m in sys.modules if m.startswith('tellurion.ork.')]\n"
        "assert not loaded, loaded\n"
    )


def test_astropy_only_work_does_not_start_the_jvm():
    _run(
        "import pickle, jpype, tellurion\n"
        "time = tellurion.abstime('2025-01-01T00:00:00')\n"
        "state = tellurion.pvtcart([7000, 0, 0, 0, 7.5, 0], time)\n"
        "state = pickle.loads(pickle.dumps(state))\n"
        "assert not jpype.isJVMStarted()\n"
    )


def test_first_orekit_call_starts_the_jvm():
    _run(
        "import jpype, tellurion\n"
        "tellurion.siderealtime(tellurion.abstime('2025-01-01T00:00:00'))\n"
        "assert jpype.isJVMStarted()\n"
    )


def _wrappers():
    return [
        name
        for name in tellurion.__all__
        if callable(getattr(tellurion, name, None))
        and getattr(getattr(tellurion, name), "__module__", None) == "tellurion"
        and getattr(getattr(tellurion, name), "__signature__", None) is not None
    ]


def test_wrappers_have_their_implementations_docs_and_signatures():
    """Read from source at import; must match the imported implementations."""
    import tellurion.ork as ork

    names = _wrappers()
    assert len(names) >= 19
    for name in names:
        wrapper, implementation = getattr(tellurion, name), getattr(ork, name)
        if implementation.__doc__:
            assert wrapper.__doc__ == implementation.__doc__, name
        shown = inspect.signature(wrapper).parameters
        actual = inspect.signature(implementation).parameters
        assert list(shown) == list(actual), name
        for parameter, expected in actual.items():
            displayed = shown[parameter]
            assert displayed.kind == expected.kind, (name, parameter)
            assert (displayed.default is inspect.Parameter.empty) == (
                expected.default is inspect.Parameter.empty
            ), (name, parameter)
            if isinstance(expected.default, (str, int, float, bool, type(None))):
                assert displayed.default == expected.default, (name, parameter)
            elif expected.default is not inspect.Parameter.empty:
                # Shown as written in the source, e.g. ``force.deffe``
                assert repr(displayed.default).isidentifier() or "." in repr(
                    displayed.default
                ), (name, parameter)
