"""The teaching tools in tellurion.teach (#227)."""

import subprocess
import sys

import astropy.units as u
import numpy as np
import pytest
from astropy.time import Time

import tellurion as tell
import tellurion.teach as teach
from tellurion.teach.gravity import normalization_factor

pytestmark = pytest.mark.requires_orekit_data


def test_not_imported_with_tellurion():
    # Like tellurion.plot and tellurion.viz, imported only when asked for
    run = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import sys, tellurion; print('tellurion.teach' in sys.modules)",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    assert run.stdout.strip() == "False"
    assert not hasattr(tell, "gravity_coefficients")
    assert teach.__all__ == ["gravity_coefficients"]


def test_unnormcoef_is_gone():
    import tellurion.ork.force as force

    assert not hasattr(force, "unnormcoef")


@pytest.mark.parametrize(
    ("n", "m", "factor"),
    [
        (2, 0, np.sqrt(5)),
        (2, 1, np.sqrt(2 * 5 / 6)),  # 1! / 3!
        (2, 2, np.sqrt(2 * 5 / 24)),  # 0! / 4!
        (3, 0, np.sqrt(7)),
        (4, 3, np.sqrt(2 * 9 / 5040)),  # 1! / 7!
    ],
)
def test_normalization_factor(n, m, factor):
    assert normalization_factor(n, m) == pytest.approx(factor, rel=1e-14)


def test_normalization_factor_at_high_degree():
    # (n + m)! alone overflows a float; the factor itself doesn't underflow
    assert normalization_factor(86, 86) == pytest.approx(4.0261019993e-155, rel=1e-9)


def test_table_rows_and_columns():
    table = teach.gravity_coefficients(4)
    assert table.colnames == [
        "n",
        "m",
        "C",
        "S",
        "C_normalized",
        "S_normalized",
        "factor",
    ]
    expected = [(n, m) for n in range(2, 5) for m in range(n + 1)]
    assert list(zip(table["n"], table["m"], strict=True)) == expected
    zonal = teach.gravity_coefficients(4, 0)
    assert list(zonal["n"]) == [2, 3, 4]
    assert set(zonal["m"]) == {0}
    assert teach.gravity_coefficients(4, 2)["m"].max() == 2
    np.testing.assert_array_equal(table["S"][table["m"] == 0], 0)


def test_j2():
    table = teach.gravity_coefficients(2)
    c20, c20_normalized = table["C"][0], table["C_normalized"][0]
    j2 = -c20
    assert j2 == pytest.approx(1.0826e-3, rel=1e-4)
    assert c20_normalized == pytest.approx(-j2 / np.sqrt(5), rel=1e-14)


@pytest.mark.parametrize("degree", [8, 86])
def test_unnormalized_is_normalized_times_factor(degree):
    table = teach.gravity_coefficients(degree)
    for name in ("C", "S"):
        raw = table[name]
        nonzero = raw != 0
        np.testing.assert_allclose(
            raw[nonzero],
            table[f"{name}_normalized"][nonzero] * table["factor"][nonzero],
            rtol=1e-12,
        )


def test_meta():
    meta = teach.gravity_coefficients(2).meta
    assert meta["mu"].to_value(u.km**3 / u.s**2) == pytest.approx(398600.4415)
    assert meta["radius"].to_value(u.km) == pytest.approx(6378.13646)
    assert meta["tide_system"] == "TIDE_FREE"
    assert abs(meta["time"] - meta["reference_epoch"]) < 1 * u.ms


def test_time():
    # The model's coefficients drift slowly: C20 changes in its seventh
    # significant digit from 2005 to 2025
    later = Time("2025-01-01T00:00:00", scale="utc")
    table = teach.gravity_coefficients(2, time=later)
    assert abs(table.meta["time"] - later) < 1 * u.ms
    then = teach.gravity_coefficients(2)["C_normalized"][0]
    now = table["C_normalized"][0]
    assert now != then
    assert now == pytest.approx(then, rel=1e-6)
    from_string = teach.gravity_coefficients(2, time="2025-01-01T00:00:00")
    assert from_string["C_normalized"][0] == now


@pytest.mark.parametrize(
    ("degree", "order", "message"),
    [
        (1, None, "degree must be from 2 to 86"),
        (87, None, "lose precision"),
        (4, 5, "order must be from 0 to the degree"),
        (4, -1, "order must be from 0 to the degree"),
    ],
)
def test_bad_degree_or_order(degree, order, message):
    with pytest.raises(ValueError, match=message):
        teach.gravity_coefficients(degree, order)
