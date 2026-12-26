"""Run the user guide's executed examples (#123).

Each page in docs/source with ``.. jupyter-execute::`` blocks is run here as
the docs build runs it: its blocks in order, in one namespace. A failure's
traceback shows the page and line. Network access is blocked, so executed
examples must run offline. Cartopy is hidden, so that ground tracks, drawn on
Cartopy maps where it's installed (as in the docs build), are drawn on plain
axes here rather than downloading coastlines. Pages listed in ``ISOLATED``
run in a fresh process, while an issue makes them depend on what ran
before. Deselect the runs with ``-m "not user_guide"``, or only the slow
pages, listed in ``SLOW``, with ``-m "not slow"``.

An example that can't run, because it needs the network or an account for
example, is a ``.. code-block:: python`` directly after a comment that gives
the reason, ``.. not run: <reason>``. A test checks that every other Python
example on the pages is executed.
"""

import ast
import importlib.util
import os
import re
import socket
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "docs" / "source"

if not SOURCE.is_dir():  # pragma: no cover - tests run outside a checkout
    pytest.skip("the user guide is only in a source checkout", allow_module_level=True)

_DIRECTIVE = re.compile(r"^(\s*)\.\. jupyter-execute::\s*$")
_OPTION = re.compile(r"^\s+:([\w-]+):")
_PYTHON_BLOCK = re.compile(r"^(\s*)\.\. code-block::\s*(python|py|pycon|ipython)\s*$")
_NOT_RUN = re.compile(r"^\s*\.\. not run: \S")
_TELLURION_CODE = re.compile(r"\btell\.|^\s*(import|from)\s", re.MULTILINE)


def _block_body(lines, i, indent):
    """Return the index after the block whose body starts at ``i``, and the body."""
    start = i
    while i < len(lines) and (
        not lines[i].strip() or len(lines[i]) - len(lines[i].lstrip()) > indent
    ):
        i += 1
    return i, textwrap.dedent("\n".join(lines[start:i])).strip("\n")


def _parses_as_python(code):
    try:
        ast.parse(code)
    except SyntaxError:
        return False
    return True


def unrun_python_blocks(path):
    """Return ``(line, reason)`` for each Python example that isn't executed.

    These are ``.. code-block:: python`` blocks, whose reason is the
    ``.. not run:`` comment before them (None if there's none), and literal
    ``::`` blocks that parse as Python and use Tellurion or import something,
    which can't carry a reason. ``line`` is the 1-based line of the directive
    or of the ``::`` paragraph.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    found = []
    i = 0
    while i < len(lines):
        line = lines[i]
        indent = len(line) - len(line.lstrip())
        block = _PYTHON_BLOCK.match(line)
        if block:
            before = next(
                (lines[j] for j in range(i - 1, -1, -1) if lines[j].strip()), ""
            )
            reason = before.strip().removeprefix(".. not run:").strip()
            found.append((i + 1, reason if _NOT_RUN.match(before) else None))
            i += 1
            continue
        if line.rstrip().endswith("::") and not line.lstrip().startswith(".."):
            end, code = _block_body(lines, i + 1, indent)
            if code and _parses_as_python(code) and _TELLURION_CODE.search(code):
                found.append((i + 1, None))
            i = end
            continue
        i += 1
    return found


def executed_blocks(path):
    """Return ``(line, code, options)`` for each jupyter-execute block.

    ``line`` is the 1-based line of the block's first code line. ``code`` is
    padded with blank lines so that its line numbers are the page's.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    found = []
    i = 0
    while i < len(lines):
        directive = _DIRECTIVE.match(lines[i])
        i += 1
        if not directive:
            continue
        indent = len(directive.group(1))
        options = set()
        while i < len(lines) and _OPTION.match(lines[i]):
            options.add(_OPTION.match(lines[i]).group(1))
            i += 1
        body_start = i
        while i < len(lines) and (
            not lines[i].strip() or len(lines[i]) - len(lines[i].lstrip()) > indent
        ):
            i += 1
        body = lines[body_start:i]
        while body and not body[0].strip():
            body.pop(0)
            body_start += 1
        if not body:
            continue
        code = "\n" * body_start + textwrap.dedent("\n".join(body))
        found.append((body_start + 1, code, options))
    return found


PAGES = sorted(path for path in SOURCE.glob("*.rst") if executed_blocks(path))

# Pages whose examples run in a fresh Python process, with the issue that
# makes them depend on what ran earlier in the same process. Remove a page
# when its issue is fixed.
ISOLATED = {
    # The DSST example fails after an Earth-fixed transform at certain dates,
    # such as test_plot.py's propagations of leo1 make
    "plot": "#169",
}
_CHILD = "TELLURION_USER_GUIDE_CHILD"

# Pages whose examples take over about 5 s, marked slow, so that a quick check,
# -m "not slow", leaves them out
SLOW = {"plot", "prop"}


def test_pages_with_executed_examples_found():
    assert SOURCE / "prop.rst" in PAGES


def test_executed_blocks_parsed(tmp_path):
    page = tmp_path / "page.rst"
    page.write_text(
        "Text::\n\n    not_run()\n\n"
        ".. jupyter-execute::\n    :hide-code:\n\n    x = 1\n\n    y = x + 1\n"
        "Next paragraph.\n\n"
        ".. jupyter-execute::\n    :raises:\n\n    1 / 0\n",
        encoding="utf-8",
    )
    blocks = executed_blocks(page)
    assert [(line, options) for line, _, options in blocks] == [
        (8, {"hide-code"}),
        (16, {"raises"}),
    ]
    namespace = {}
    exec(compile(blocks[0][1], str(page), "exec"), namespace)  # noqa: S102
    assert namespace["y"] == 2
    assert blocks[1][1].splitlines()[15] == "1 / 0"


def test_unrun_python_blocks_found(tmp_path):
    page = tmp_path / "page.rst"
    page.write_text(
        "A literal block::\n\n    x = tell.f()\n\n"
        "Shell output::\n\n    $ ls -l\n\n"
        ".. not run: needs the network\n\n.. code-block:: python\n\n    fetch()\n\n"
        ".. code-block:: python\n\n    no_reason()\n\n"
        ".. jupyter-execute::\n\n    import tellurion as tell\n",
        encoding="utf-8",
    )
    assert unrun_python_blocks(page) == [
        (1, None),
        (11, "needs the network"),
        (15, None),
    ]


def test_every_python_example_runs_or_says_why_not():
    """An example that isn't executed is a code block with a reason (#123)."""
    missing = [
        f"{path.name}:{line}"
        for path in sorted(SOURCE.glob("*.rst"))
        for line, reason in unrun_python_blocks(path)
        if reason is None
    ]
    assert not missing, (
        "Python examples that neither run nor give a reason; make each a "
        "'.. jupyter-execute::' block, or a '.. code-block:: python' after a "
        "'.. not run: <reason>' comment: " + ", ".join(missing)
    )


@pytest.fixture
def no_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise OSError("network access is blocked in the user guide's examples")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)


@pytest.fixture
def no_cartopy(monkeypatch):
    """Make Cartopy look uninstalled to code that checks with find_spec."""
    find_spec = importlib.util.find_spec

    def without_cartopy(name, *args, **kwargs):
        if name == "cartopy" or name.startswith("cartopy."):
            return None
        return find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", without_cartopy)


@pytest.mark.user_guide
@pytest.mark.parametrize(
    "page",
    [
        pytest.param(page, marks=pytest.mark.slow) if page.stem in SLOW else page
        for page in PAGES
    ],
    ids=[page.stem for page in PAGES],
)
def test_user_guide_examples_run(page, no_network, no_cartopy):
    if page.stem in ISOLATED and not os.environ.get(_CHILD):
        # Rerun this test alone in a new process, which blocks the network and
        # hides Cartopy itself, as here
        node = f"{Path(__file__).resolve()}::test_user_guide_examples_run[{page.stem}]"
        child = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", node],
            env=os.environ | {_CHILD: "1"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert child.returncode == 0, (
            f"{page.name}, run in its own process ({ISOLATED[page.stem]}):\n"
            + child.stdout[-4000:]
            + child.stderr[-2000:]
        )
        return
    namespace = {"__name__": "__main__"}
    for _line, code, options in executed_blocks(page):
        # The traceback names the page and its line
        compiled = compile(code, str(page), "exec")
        if "raises" in options:
            with pytest.raises(Exception):  # noqa: B017
                exec(compiled, namespace)  # noqa: S102
        else:
            exec(compiled, namespace)  # noqa: S102
