"""The check that Astropy's and Orekit's leap seconds agree (#224)."""

import subprocess
import sys
import warnings

import erfa
import numpy as np
import pytest

pytestmark = pytest.mark.requires_orekit_data


@pytest.fixture
def convert():
    from tellurion.ork import convert

    return convert


def _with_row(year, month, tai_utc):
    table = erfa.leap_seconds.get()
    return np.concatenate(
        [table, np.array([(year, month, tai_utc)], dtype=table.dtype)]
    )


def test_the_tables_agree(convert):
    by_astropy, by_orekit = convert._leap_second_tables()
    assert by_astropy == by_orekit
    assert by_orekit[(1972, 1)] == 10.0
    assert by_orekit[(2017, 1)] == 37.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert convert._check_leap_seconds() is None


def test_a_leap_second_only_astropy_has(convert, monkeypatch):
    extended = _with_row(2027, 1, 38.0)
    monkeypatch.setattr(erfa.leap_seconds, "get", lambda: extended)
    with pytest.warns(
        UserWarning, match="differ from 2027-01-01: only Astropy's"
    ) as caught:
        assert convert._check_leap_seconds() == (2027, 1)
    assert "newer Orekit data" in str(caught[0].message)


def test_a_leap_second_only_orekit_has(convert, monkeypatch):
    table = erfa.leap_seconds.get()
    monkeypatch.setattr(erfa.leap_seconds, "get", lambda: table[:-1])  # drop 2017
    with pytest.warns(
        UserWarning, match="differ from 2017-01-01: only Orekit's"
    ) as caught:
        assert convert._check_leap_seconds() == (2017, 1)
    assert "Update Astropy" in str(caught[0].message)


def test_starting_orekit_checks():
    # In a fresh interpreter: Orekit starts once per process
    script = (
        "import warnings, erfa, numpy as np\n"
        "t = erfa.leap_seconds.get()\n"
        "row = np.array([(2027, 1, 38.0)], dtype=t.dtype)\n"
        "erfa.leap_seconds.get = staticmethod(lambda: np.concatenate([t, row]))\n"
        "import tellurion.ork as ork\n"
        "with warnings.catch_warnings(record=True) as w:\n"
        "    warnings.simplefilter('always')\n"
        "    ork.init_orekit()\n"
        "print(sum('leap-second tables differ' in str(x.message) for x in w))\n"
    )
    run = subprocess.run(
        [sys.executable, "-I", "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    assert run.stdout.strip().splitlines()[-1] == "1"


def test_a_failing_check_doesnt_stop_orekit(convert, monkeypatch):
    import tellurion.ork as ork

    def broken():
        raise RuntimeError("no table")

    monkeypatch.setattr(convert, "_check_leap_seconds", broken)
    ork._check_leap_seconds()  # no exception
