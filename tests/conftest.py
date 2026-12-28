# conftest.py
"""Shared test fixtures for orbit and element tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

import tellurion as tell

# Plot without opening windows, in tests/test_plot.py and the user guide's examples
os.environ.setdefault("MPLBACKEND", "Agg")


def keppvt(name):
    """The sample orbit ``name`` as its Kepler elements (``"kep"``) and its
    PVT (``"pvt"``), with the spherical coordinates already computed. The
    orbits are defined in `tellurion.samples`, shared with the tutorials.
    """
    d = {"kep": tell.sample_orbit(name)}
    d["pvt"] = tell.pvt(d["kep"])
    d["pvt"].spherical  # noqa: B018 (computes and caches it)
    return d


# -----------------------------------------------------------------------
# Orbit Fixtures (see tell.SAMPLE_ORBITS for their descriptions)
# -----------------------------------------------------------------------


@pytest.fixture
def leo1():
    """A LEO circular orbit like the ISS"""
    return keppvt("leo1")


@pytest.fixture
def leo2():
    """A LEO near-circular orbit like the HST"""
    return keppvt("leo2")


@pytest.fixture
def geo1():
    """A GEO orbit"""
    return keppvt("geo1")


@pytest.fixture
def ell1():
    """A GEO transfer orbit"""
    return keppvt("ell1")


@pytest.fixture
def ell2():
    """An elliptical orbit"""
    return keppvt("ell2")


@pytest.fixture
def vang1():
    """Like Vanguard 1"""
    return keppvt("vang1")


@pytest.fixture
def gps1():
    """A semisynchronous orbit like GPS"""
    return keppvt("gps1")


@pytest.fixture
def all_orbits(leo1, leo2, geo1, ell1, ell2, vang1, gps1):
    """All orbit fixtures as a list"""
    return [leo1, leo2, geo1, ell1, ell2, vang1, gps1]


# -----------------------------------------------------------------------
# Orekit data fixtures
# -----------------------------------------------------------------------


def _candidate_paths(repo_root: Path) -> list[Path]:
    return [
        # explicit override
        Path(os.environ["OREKIT_DATA_PATH"]).expanduser().resolve()
        if "OREKIT_DATA_PATH" in os.environ
        else Path("__missing__"),
        # package-bundled
        repo_root / "tellurion" / "ork" / "_orekit_data",
        repo_root / "tellurion" / "ork" / "_orekit_data.zip",
        # cache
        Path.home() / ".cache" / "tellurion",
        Path.home() / ".cache" / "tellurion" / "orekit-data.zip",
    ]


def _find_orekit_data(repo_root: Path) -> Path | None:
    for p in _candidate_paths(repo_root):
        if p.exists():
            return p
    return None


@pytest.fixture(scope="session")
def orekit_data_path() -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    p = _find_orekit_data(repo_root)
    if p is None:
        pytest.skip(
            "Orekit data not found. Checked tellurion/ork/_orekit_data, "
            "tellurion/ork/_orekit_data.zip, ~/.cache/tellurion, "
            "~/.cache/tellurion/orekit-data.zip, and OREKIT_DATA_PATH."
        )
    return p


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "requires_orekit_data: mark test as requiring local Orekit data files",
    )


def pytest_collection_modifyitems(config, items):
    # Browser tests download CesiumJS and run a browser: only when asked for,
    # with -m browser
    if "browser" not in (config.option.markexpr or ""):
        skip_browser = pytest.mark.skip(reason="a browser test: run with -m browser")
        for item in items:
            if "browser" in item.keywords:
                item.add_marker(skip_browser)

    repo_root = Path(__file__).resolve().parents[1]
    data_path = _find_orekit_data(repo_root)
    if data_path is not None:
        return

    skip_marker = pytest.mark.skip(
        reason="Orekit data not found (set OREKIT_DATA_PATH or install "
        "cached/package data)."
    )
    for item in items:
        if "requires_orekit_data" in item.keywords:
            item.add_marker(skip_marker)
