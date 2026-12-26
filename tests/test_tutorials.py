"""Check and run the published tutorials in docs/source/tutorials (#87).

The published tutorials are the percent-format files that docs/source/conf.py
does not exclude; tools/tutorials.py, which builds the Colab notebooks, uses
the same rule. Deselect the slow runs with ``-m "not tutorials"``.
"""

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "tutorials.py"
LINKS_TOOL = ROOT / "tools" / "rtd_links.py"

if not TOOL.exists():  # pragma: no cover - tests run outside a checkout
    pytest.skip("tutorials are only in a source checkout", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("_tutorials_tool", TOOL)
tutorials = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tutorials)

_spec = importlib.util.spec_from_file_location("_rtd_links_tool", LINKS_TOOL)
rtd_links = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rtd_links)

PUBLISHED = tutorials.published()
NAMES = [path.stem for path in PUBLISHED]


def test_published_tutorials_found():
    assert PUBLISHED, "no published tutorials found"


def test_examples_page_lists_each_tutorial():
    """examples.rst lists, links and includes every published tutorial."""
    text = (tutorials.SOURCE / "examples.rst").read_text(encoding="utf-8")
    linked = re.findall(r":doc:`tutorials/([\w-]+)`", text)
    toctree = re.findall(r"^   tutorials/([\w-]+)$", text, re.MULTILINE)
    colab = re.findall(r"colab-notebooks/([\w-]+)\.ipynb>`__ \|", text)
    download = re.findall(r"colab-notebooks/([\w-]+)\.ipynb>`__$", text, re.MULTILINE)
    for listed in (linked, toctree, colab, download):
        assert sorted(listed) == sorted(NAMES)


def _setup_cell(path):
    jupytext = pytest.importorskip("jupytext")
    cells = [
        cell
        for cell in jupytext.read(path).cells
        if cell.cell_type == "code" and cell.source.startswith(tutorials.COLAB_TITLE)
    ]
    assert len(cells) == 1, "expected one Colab setup cell"
    return cells[0]


def _run_setup(source, *, colab_module=False, colab_env=False):
    """Run the setup cell's source with subprocess.run mocked."""
    modules = {"google.colab": object()} if colab_module else {}
    with (
        patch.dict(sys.modules, modules),
        patch.dict(os.environ),
        patch.object(subprocess, "run") as run,
    ):
        if not colab_module:
            sys.modules.pop("google.colab", None)
        os.environ.pop("COLAB_RELEASE_TAG", None)
        if colab_env:
            os.environ["COLAB_RELEASE_TAG"] = "test"
        exec(source, {})  # noqa: S102
    return run


@pytest.mark.parametrize("path", PUBLISHED, ids=NAMES)
def test_colab_setup_cell(path):
    """The setup cell is hidden, installs Tellurion in Colab only, and pins."""
    cell = _setup_cell(path)
    assert "remove-cell" in cell.metadata.get("tags", [])
    match = tutorials.INSTALL.search(cell.source)
    assert match is not None
    package = "tellurion" + (match.group(1) or "")
    expected = [sys.executable, "-m", "pip", "install", "-q", package]
    for kwargs in ({"colab_module": True}, {"colab_env": True}):
        run = _run_setup(cell.source, **kwargs)
        run.assert_called_once_with(expected, check=True)
    _run_setup(cell.source).assert_not_called()
    # The Colab build pins the install to the released version
    pinned = tutorials.pin(cell.source, "9.8.7")
    run = _run_setup(pinned, colab_env=True)
    run.assert_called_once_with([*expected[:-1], f"{package}==9.8.7"], check=True)


@pytest.mark.parametrize(
    ("package", "pinned"),
    [("tellurion", "tellurion==9.8.7"), ("tellurion[hdf5]", "tellurion[hdf5]==9.8.7")],
)
def test_pin_keeps_extras(package, pinned):
    """Pinning keeps the extras a tutorial installs."""
    source = (
        f'subprocess.run([sys.executable, "-m", "pip", "install", "-q", "{package}"])'
    )
    assert f'"{pinned}"' in tutorials.pin(source, "9.8.7")


@pytest.mark.parametrize("path", PUBLISHED, ids=NAMES)
def test_doc_links_name_published_tutorials(path):
    """Links to other tutorials name published ones, each on one line."""
    text = path.read_text(encoding="utf-8")
    roles = re.findall(r"\{doc\}`[^`]*`", text)
    assert text.count("{doc}`") == len(roles), "a {doc} link spans lines"
    for role in roles:
        match = rtd_links.DOC_RE.fullmatch(role)
        assert match is not None, role
        target = (match.group(2) or match.group(3)).strip()
        if not target.startswith("/"):
            assert target in NAMES, f"{role} is not a published tutorial"


@pytest.mark.parametrize(
    ("source", "link"),
    [
        (
            "{doc}`Relative motion <relative_motion>`",
            "[Relative motion](https://example.org/tutorials/relative_motion.html)",
        ),
        (
            "{doc}`relative_motion`",
            "[relative_motion](https://example.org/tutorials/relative_motion.html)",
        ),
        ("{doc}`Propagation </prop>`", "[Propagation](https://example.org/prop.html)"),
    ],
)
def test_doc_links_for_colab(source, link):
    """The Colab build turns {doc} roles into links to Read the Docs."""
    text = f"See the {source} tutorial; {{py:func}}`~tellurion.lvlh` is unchanged."
    expected = f"See the {link} tutorial; {{py:func}}`~tellurion.lvlh` is unchanged."
    assert rtd_links.doc_links(text, "https://example.org") == expected


def test_pin_needs_one_install():
    with pytest.raises(ValueError, match="one tellurion"):
        tutorials.pin("print('no install')", "9.8.7")


@pytest.mark.tutorials
@pytest.mark.slow
@pytest.mark.parametrize("path", PUBLISHED, ids=NAMES)
def test_tutorial_runs(path):
    """Each tutorial runs as a plain script without errors."""
    env = {**os.environ, "MPLBACKEND": "Agg"}
    env.pop("COLAB_RELEASE_TAG", None)
    result = subprocess.run(
        [sys.executable, path.name],
        cwd=path.parent,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-4000:]
