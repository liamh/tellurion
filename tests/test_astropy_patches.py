import ast
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest

from tellurion.astro import units

PACKAGE = Path(__file__).resolve().parents[1] / "tellurion"
PATCHED_ATTRIBUTES = {"to_dict", "to_array", "tovector", "fromtime", "components"}


def _patch_uses(source):
    tree = ast.parse(source)
    units_aliases = set()
    time_aliases = set()
    direct_rev = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "astropy.units" and alias.asname:
                    units_aliases.add(alias.asname)
                if alias.name == "tellurion.astro.time" and alias.asname:
                    time_aliases.add(alias.asname)
        elif isinstance(node, ast.ImportFrom):
            if node.module == "astropy.units":
                direct_rev.update(
                    alias.asname or alias.name
                    for alias in node.names
                    if alias.name == "rev"
                )
            elif node.module == "astropy":
                units_aliases.update(
                    alias.asname or alias.name
                    for alias in node.names
                    if alias.name == "units"
                )
            elif node.module == "tellurion.astro":
                time_aliases.update(
                    alias.asname or alias.name
                    for alias in node.names
                    if alias.name == "time"
                )

    uses = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id in direct_rev
        ):
            uses.append((node.lineno, node.id))
        if not isinstance(node, ast.Attribute):
            continue
        receiver = ast.unparse(node.value)
        if node.attr == "rev" and receiver in units_aliases | {"astropy.units"}:
            uses.append((node.lineno, f"{receiver}.rev"))
        elif node.attr in PATCHED_ATTRIBUTES:
            if receiver in time_aliases and node.attr in {"to_array", "fromtime"}:
                continue
            if receiver == "PositionVelocityT" and node.attr == "to_array":
                continue
            uses.append((node.lineno, f"{receiver}.{node.attr}"))
    return uses


@pytest.mark.parametrize(
    "source",
    [
        "import astropy.units as u\nx = u.rev",
        "import astropy.units as units\nx = units.rev",
        "from astropy import units as u\nx = u.rev",
        "import astropy.units\nx = astropy.units.rev",
        "from astropy.units import rev as revolution\nx = revolution",
        "x.to_dict()",
        "x.to_array()",
        "x.tovector()",
        "TimeSeries.fromtime(x)",
        "x.components",
    ],
)
def test_finds_patch_uses(source):
    assert _patch_uses(source)


def test_allows_plain_functions_and_examples():
    source = '''
import tellurion.astro.time as atime
from tellurion.astro import time as other_time
"""u.rev and x.tovector() are examples."""
atime.to_array(t)
other_time.fromtime(ts)
PositionVelocityT.to_array(pvt)
'''
    assert not _patch_uses(source)


def test_package_does_not_use_astropy_patches():
    uses = []
    for path in PACKAGE.rglob("*.py"):
        relative = path.relative_to(PACKAGE)
        if relative.parts[0] == "astro" or relative == Path("samples.py"):
            continue
        uses.extend(
            f"{relative}:{line}: {name}" for line, name in _patch_uses(path.read_text())
        )
    assert not uses, "\n".join(uses)


@pytest.mark.parametrize("shape", [(), (1,), (2,)])
def test_atleast_1d_preserves_structured_quantities(shape):
    values = np.zeros(
        shape, dtype=[("position", float, (3,)), ("velocity", float, (3,))]
    )
    quantity = u.Quantity(values, unit=u.StructuredUnit((u.m, u.m / u.s)))
    actual = np.atleast_1d(quantity)
    expected = quantity.tovector()
    assert actual.shape == expected.shape
    assert actual.unit == expected.unit
    np.testing.assert_array_equal(actual.value, expected.value)


def test_revolution_unit_is_unchanged():
    assert units.rev is u.rev
