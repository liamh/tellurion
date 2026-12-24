#!/usr/bin/env python3
"""List the published tutorials and build their Colab notebooks.

The published tutorials are the Jupytext percent files in
``docs/source/tutorials`` that ``docs/source/conf.py`` does not exclude.
``tests/test_tutorials.py`` uses the same rule.

Usage::

    python tools/tutorials.py list
    python tools/tutorials.py build OUTDIR

``build`` converts each published tutorial to a notebook, pins the Colab
setup cell's ``pip install tellurion`` to the version in ``pyproject.toml``,
executes the notebook, and writes it to OUTDIR.
"""

import ast
import fnmatch
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "source"
TUTORIALS = SOURCE / "tutorials"

# The Colab setup cell, which installs the released package in Colab only,
# with any extras the tutorial needs, such as "tellurion[hdf5]"
COLAB_TITLE = "#@title Install Tellurion in Colab"
INSTALL = re.compile(r'"pip", "install", "-q", "tellurion(\[[a-z0-9,]+\])?"')


def excluded_patterns():
    """Return ``exclude_patterns`` from the Sphinx configuration."""
    tree = ast.parse((SOURCE / "conf.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "exclude_patterns" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    return []


def published():
    """Return the paths of the published tutorials, sorted by name."""
    patterns = excluded_patterns()
    return [
        path
        for path in sorted(TUTORIALS.glob("*.py"))
        if not any(
            fnmatch.fnmatch(path.relative_to(SOURCE).as_posix(), p) for p in patterns
        )
    ]


def release_version():
    """Return the package version from ``pyproject.toml``."""
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if match is None:
        raise SystemExit("No version found in pyproject.toml")
    return match.group(1)


def pin(source, version):
    """Pin the Colab setup cell's install to ``version``, keeping extras."""
    if len(INSTALL.findall(source)) != 1:
        raise ValueError(
            "expected one tellurion pip install in the Colab setup cell"
        )
    return INSTALL.sub(lambda match: match.group(0)[:-1] + f'=={version}"', source)


def build(outdir):
    """Convert, pin and execute every published tutorial into ``outdir``."""
    # Imported here: only building needs the notebook packages
    import jupytext  # noqa: PLC0415
    from nbclient import NotebookClient  # noqa: PLC0415

    version = release_version()
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for path in published():
        print(f"Building {path.name} (tellurion=={version})", flush=True)
        notebook = jupytext.read(path)
        notebook.metadata["kernelspec"] = {
            "name": "python3",
            "display_name": "Python 3",
            "language": "python",
        }
        setup = [
            cell
            for cell in notebook.cells
            if cell.cell_type == "code" and cell.source.startswith(COLAB_TITLE)
        ]
        if len(setup) != 1:
            raise ValueError(f"{path.name} must have one Colab setup cell")
        setup[0].source = pin(setup[0].source, version)
        NotebookClient(
            notebook,
            timeout=300,
            kernel_name="python3",
            resources={"metadata": {"path": str(TUTORIALS)}},
        ).execute()
        jupytext.write(notebook, outdir / f"{path.stem}.ipynb")


def main(args):
    if args == ["list"]:
        for path in published():
            print(path.relative_to(ROOT))
    elif len(args) == 2 and args[0] == "build":
        build(args[1])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
