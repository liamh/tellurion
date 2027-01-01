import ast
import inspect
import pickle
import subprocess
import sys
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.time import Time
from astropy.timeseries import TimeSeries

import tellurion as tell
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
        if relative.parts[0] == "astro":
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
    with pytest.warns(DeprecationWarning, match="np.atleast_1d"):
        expected = quantity.tovector()
    assert actual.shape == expected.shape
    assert actual.unit == expected.unit
    np.testing.assert_array_equal(actual.value, expected.value)


def test_revolution_unit_is_unchanged():
    with pytest.warns(DeprecationWarning, match="tell.rev"):
        assert units.rev is u.rev


def test_deprecated_methods_warn_at_call_site():
    q = tell.make_quantity({"x": [1, 2], "y": [3, 4]}, u.m)
    t = Time(["2025-01-01", "2025-01-02"])
    ts = TimeSeries(time=t, data={"position": [[1, 2, 3], [4, 5, 6]]})
    original_column = ts["position"].copy()

    line = inspect.currentframe().f_lineno + 4
    with pytest.warns(
        DeprecationWarning, match=r"tell.quantity_to_array\(q\)"
    ) as caught:
        array = q.to_array()
    assert caught[0].filename == __file__
    assert caught[0].lineno == line
    np.testing.assert_array_equal(array, tell.quantity_to_array(q))

    line = inspect.currentframe().f_lineno + 2
    with pytest.warns(DeprecationWarning, match=r"np.atleast_1d\(q\)") as caught:
        vector = (3 * u.m).tovector()
    assert caught[0].filename == __file__
    assert caught[0].lineno == line
    np.testing.assert_array_equal(vector, np.atleast_1d(3 * u.m))

    line = inspect.currentframe().f_lineno + 4
    with pytest.warns(
        DeprecationWarning, match=r"t.to_value\(format\).*t.mjd"
    ) as caught:
        times = t.to_array()
    assert caught[0].filename == __file__
    assert caught[0].lineno == line
    np.testing.assert_array_equal(times, t.mjd)
    with pytest.warns(DeprecationWarning, match="t.to_value"):
        np.testing.assert_array_equal(t.to_array(format="jd"), t.to_value("jd"))

    start = t[0] + 1 * u.day
    line = inspect.currentframe().f_lineno + 4
    with pytest.warns(
        DeprecationWarning, match=r"ts\[ts.time >= start\].*tell.fromtime"
    ) as caught:
        later = ts.fromtime(1 * u.day)
    assert caught[0].filename == __file__
    assert caught[0].lineno == line
    assert np.all(later.time == ts[ts.time >= start].time)
    expected = tell.fromtime(ts, reftime=start)
    assert np.all(later.time == expected.time)
    assert np.all(later[later.colnames[1]] == expected[expected.colnames[1]])

    line = inspect.currentframe().f_lineno + 2
    with pytest.warns(DeprecationWarning, match=r'ts\["position"\]\[:, 0\]') as caught:
        result = ts.components("position")
    assert caught[0].filename == __file__
    assert caught[0].lineno == line
    assert result is None
    for i, axis in enumerate("xyz"):
        np.testing.assert_array_equal(ts[f"pos {axis}"], original_column[:, i])


def test_deprecated_unit_access_and_compatibility():
    line = inspect.currentframe().f_lineno + 2
    with pytest.warns(DeprecationWarning, match="tell.rev") as caught:
        unit = u.rev
    assert caught[0].filename == __file__
    assert caught[0].lineno == line
    assert unit is tell.rev
    with pytest.warns(DeprecationWarning, match="tell.rev"):
        from astropy.units import rev
    assert rev is tell.rev
    assert u.Unit("rev/day") == tell.rev / u.day
    assert u.Unit("revolution") == tell.rev
    assert pickle.loads(pickle.dumps(tell.rev)) == tell.rev
    with pytest.raises(AttributeError, match="no_such_tellurion_unit"):
        u.no_such_tellurion_unit


def test_imports_and_kept_api_without_deprecation_warnings():
    code = """
import tellurion as tell
from tellurion import *
from astropy import units as u
from astropy.time import Time
from astropy.timeseries import TimeSeries
import numpy as np
from astropy.units import *
from astropy import units as u
q = tell.make_quantity({"x": [1, 2]}, u.m)
q.to_dict()
tell.quantity_to_array(q)
t = Time(["2025-01-01", "2025-01-02"])
tell.from_array(tell.to_array(t))
ts = TimeSeries(time=t, data={"position": np.ones((2, 3)) * u.km})
ts.pvt()
ts[0].pvt()
tell.fromtime(ts, reftime=t[0])
p = tell.pvtcart([1, 2, 3], t[0])
p.to_array()
pv = tell.pvtcart([1, 2, 3, 4, 5, 6], t[0])
pv.to_array()
assert u.Unit("rev") == tell.rev
"""
    subprocess.run(
        [sys.executable, "-W", "error::DeprecationWarning", "-c", code],
        check=True,
    )


def test_existing_units_getattr_is_preserved():
    code = """
import astropy.units as u
def previous(name):
    if name == "custom_name":
        return "custom value"
    raise AttributeError(name)
u.__getattr__ = previous
import tellurion
assert u.custom_name == "custom value"
try:
    u.missing_name
except AttributeError as exc:
    assert str(exc) == "missing_name"
else:
    raise AssertionError("missing attribute did not raise")
"""
    subprocess.run([sys.executable, "-c", code], check=True)
