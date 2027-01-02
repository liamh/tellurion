"""``import tellurion`` must not start the JVM (issue #27)."""

import ast
import importlib.resources
import inspect
import subprocess
import sys
import typing

import tellurion


def _run(code):
    subprocess.run([sys.executable, "-c", code], check=True)


def test_typing_marker_is_installed():
    assert importlib.resources.files("tellurion").joinpath("py.typed").is_file()


def test_import_does_not_start_the_jvm():
    _run(
        "import sys, jpype, tellurion\n"
        "assert not jpype.isJVMStarted()\n"
        "loaded = [m for m in sys.modules if m.startswith('tellurion.ork.')]\n"
        "assert not loaded, loaded\n"
    )


def test_import_teach_does_not_start_the_jvm():
    _run(
        "import sys, jpype, tellurion.teach\n"
        "assert not jpype.isJVMStarted()\n"
        "loaded = [m for m in sys.modules if m.startswith('tellurion.ork.')]\n"
        "assert not loaded, loaded\n"
    )


def test_import_cr3bp_does_not_start_the_jvm():
    _run(
        "import jpype\n"
        "from tellurion import cr3bp\n"
        "state = cr3bp.StateT('earth-moon', [0.8, 0, 0], [0, 0.3, 0])\n"
        "state.jacobi\n"
        "assert not jpype.isJVMStarted()\n"
    )


def test_astropy_only_work_does_not_start_the_jvm():
    _run(
        "import pickle, jpype, tellurion\n"
        "time = tellurion.abstime('2025-01-01T00:00:00')\n"
        "state = tellurion.pvtcart([7000, 0, 0, 0, 7.5, 0], time)\n"
        "state = pickle.loads(pickle.dumps(state))\n"
        "assert not jpype.isJVMStarted()\n"
    )


def test_source_signature_preserves_return_annotation():
    function = ast.parse("def f(value: Thing) -> Thing | None: pass").body[0]
    signature = tellurion._signature_from_source(function, {})
    assert repr(signature.parameters["value"].annotation) == "Thing"
    assert repr(signature.return_annotation) == "Thing | None"
    assert str(signature) == "(value: Thing) -> Thing | None"
    function = ast.parse("def f(): pass").body[0]
    assert (
        tellurion._signature_from_source(function, {}).return_annotation
        is inspect.Signature.empty
    )


def test_propagation_annotations_resolve():
    from tellurion.ork.prop import prepare, propagate

    assert typing.get_type_hints(prepare)["return"] == dict[str, typing.Any]
    assert "return" in typing.get_type_hints(propagate)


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


def test_starting_orekit_in_a_worker_thread_lets_python_exit():
    """A web app's first Orekit call runs in a worker thread (#144).

    The thread that starts the JVM used to stay attached as a non-daemon Java
    thread, and the interpreter hung at exit. The subprocess must now finish,
    with the worker re-attached as a daemon thread.
    """
    code = (
        "import threading, tellurion\n"
        "result = {}\n"
        "def work():\n"
        "    tellurion.siderealtime(tellurion.abstime('2025-01-01T00:00:00'))\n"
        "    from java.lang import Thread\n"
        "    result['daemon'] = bool(Thread.currentThread().isDaemon())\n"
        "worker = threading.Thread(target=work)\n"
        "worker.start()\n"
        "worker.join()\n"
        "assert result['daemon'], result\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)
