"""Run the user guide's executed examples (#123).

Each page in docs/source with ``.. jupyter-execute::`` blocks is run here as
the docs build runs it: its blocks in order, in one namespace. A failure's
traceback shows the page and line. Network access is blocked, so executed
examples must run offline; examples that need the network or credentials
stay plain code blocks. Deselect the runs with ``-m "not user_guide"``.
"""

import re
import socket
import textwrap
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "docs" / "source"

if not SOURCE.is_dir():  # pragma: no cover - tests run outside a checkout
    pytest.skip("the user guide is only in a source checkout", allow_module_level=True)

_DIRECTIVE = re.compile(r"^(\s*)\.\. jupyter-execute::\s*$")
_OPTION = re.compile(r"^\s+:([\w-]+):")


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


@pytest.fixture
def no_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise OSError("network access is blocked in the user guide's examples")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)


@pytest.mark.user_guide
@pytest.mark.parametrize("page", PAGES, ids=[page.stem for page in PAGES])
def test_user_guide_examples_run(page, no_network):
    namespace = {"__name__": "__main__"}
    for _line, code, options in executed_blocks(page):
        # The traceback names the page and its line
        compiled = compile(code, str(page), "exec")
        if "raises" in options:
            with pytest.raises(Exception):  # noqa: B017
                exec(compiled, namespace)  # noqa: S102
        else:
            exec(compiled, namespace)  # noqa: S102
