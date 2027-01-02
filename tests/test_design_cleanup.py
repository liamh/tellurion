"""Design clean-up: dead code, mutable globals, exports, small items (#64)."""

import importlib
import io
import subprocess
import sys
import zipfile
from unittest import mock

import astropy.units as u
import pytest
import requests

import tellurion as tell
from tellurion.core import geonames, spacetrack
from tellurion.ork import orekit_data

# --- Dead code ----------------------------------------------------------------


def test_dead_code_is_gone():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("tellurion.astro.quant")
    from tellurion.ork import force, prop

    assert not hasattr(force, "celestial")
    assert not hasattr(prop, "blprep_def")
    assert not hasattr(prop, "_moon_cartorb")
    assert not hasattr(tell.PositionBase, "_make_instance")


def test_tovector_is_defined_once():
    import inspect

    from tellurion.astro import units

    assert inspect.getsourcefile(u.Quantity.tovector) == inspect.getsourcefile(units)
    with pytest.warns(DeprecationWarning, match="np.atleast_1d"):
        assert (3 * u.m).tovector().shape == (1,)


# --- Unit tables --------------------------------------------------------------


@pytest.mark.parametrize("name", ["prefunits", "siunits", "orkunits"])
def test_unit_tables_are_read_only(name):
    table = getattr(tell, name)
    with pytest.raises(TypeError):
        table["length"] = u.m
    assert table["gravconst"] == table["length"] ** 3 / table["time"] ** 2


def test_gravconstunits_returns_a_copy():
    mine = {**tell.prefunits, "length": u.m}
    result = tell.gravconstunits(mine)
    assert result["gravconst"] == u.m**3 / u.s**2
    assert result is not mine and mine["gravconst"] == u.km**3 / u.s**2
    assert tell.prefunits["gravconst"] == u.km**3 / u.s**2


def test_read_only_tables_still_work_as_unit_lookups():
    quantity = tell.make_quantity({"sma": 7000.0}, {"sma": u.km})
    assert quantity["sma"] == 7000 * u.km
    elements = tell.kepler(
        {"sma": 7e6, "ecc": 0.01, "inc": 0.9, "raan": 0, "argper": 0, "ma": 0},
        unitlookup=tell.siunits,
    )
    assert elements["sma"] == 7e6 * u.m


# --- Space-Track --------------------------------------------------------------


def test_prompted_client_is_kept_without_touching_main(monkeypatch):
    main = sys.modules["__main__"]
    monkeypatch.delattr(main, "stclient", raising=False)
    monkeypatch.delenv("SPACETRACK_IDENTITY", raising=False)
    monkeypatch.delenv("SPACETRACK_PASSWORD", raising=False)
    monkeypatch.setattr(spacetrack, "_clients", {})
    monkeypatch.setattr(spacetrack._credentials, "_process", {})
    monkeypatch.setattr(spacetrack._credentials, "_interactive", lambda: True)
    client_class = mock.Mock()
    fake = mock.Mock(SpaceTrackClient=client_class)
    with (
        mock.patch.object(spacetrack, "_spacetrack", return_value=fake),
        mock.patch("builtins.input", return_value="user"),
        mock.patch("getpass.getpass", return_value="secret") as getpass,
    ):
        first = spacetrack.get_stclient()
        second = spacetrack.get_stclient()
    assert first is second is client_class.return_value
    assert getpass.call_count == 1
    assert not hasattr(main, "stclient")


def test_session_stclient_is_used(monkeypatch):
    client = object()
    monkeypatch.setattr(sys.modules["__main__"], "stclient", client, raising=False)
    with pytest.warns(DeprecationWarning, match="stclient defined in __main__"):
        assert spacetrack.get_stclient() is client


def test_spacetrack_is_imported_only_when_used():
    code = "import sys, tellurion\nassert 'spacetrack' not in sys.modules\n"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_missing_spacetrack_says_how_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "spacetrack", None)
    monkeypatch.setitem(sys.modules, "spacetrack.operators", None)
    with pytest.raises(ImportError, match=r"tellurion\[spacetrack\]"):
        tell.spacetrack_query(stclient=mock.Mock())


# --- Exports ------------------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["lambert", "ntw", "inv_ntw", "lvlh", "inv_lvlh", "timerange"]
)
def test_relative_and_lambert_functions_are_exported(name):
    import tellurion.ork as ork

    assert name in tell.__all__
    wrapper = vars(tell)[name]
    assert wrapper.__module__ == "tellurion"
    assert wrapper.__doc__ == getattr(ork, name).__doc__


@pytest.mark.parametrize(
    "name",
    [
        "posvelsiu",
        "unnormcoef",
        "SGP4prep",
        "kaprep",
        "compute_drag_pjac",
        "MOON_FLATTENING",
    ],
)
def test_internal_names_are_not_exported(name):
    with pytest.raises(AttributeError):
        getattr(tell, name)


def test_every_export_resolves():
    import tellurion.ork as ork

    for name, module in ork._EXPORTS.items():
        assert getattr(ork, name) is getattr(
            importlib.import_module(f"tellurion.ork.{module}"), name
        ), name


# --- Geonames -----------------------------------------------------------------


def test_elevation_request_has_a_timeout_and_failures_give_none():
    with mock.patch.object(
        requests, "get", side_effect=requests.Timeout("slow")
    ) as get:
        assert geonames.elev(30.0, -97.0) is None
    assert get.call_args.kwargs["timeout"] == geonames._TIMEOUT


def test_geonames_does_not_swallow_keyboard_interrupt():
    with mock.patch.object(requests, "get", side_effect=KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            geonames.elev(30.0, -97.0)


# --- Orekit data --------------------------------------------------------------


def test_invalid_data_directory_variable_is_reported(monkeypatch, tmp_path):
    monkeypatch.setenv(orekit_data.ENV_VAR, str(tmp_path))
    with pytest.raises(RuntimeError, match="is not an Orekit data directory"):
        orekit_data.orekit_data_path()


def _archive(members):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in members:
            archive.writestr(name, "data")
    return buffer.getvalue()


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def test_download_falls_back_after_a_timeout(tmp_path):
    good = _archive(["orekit-data-master/tai-utc.dat"])
    calls = []

    def urlopen(url, timeout):
        calls.append(url)
        if len(calls) == 1:
            raise TimeoutError("timed out")
        return _Response(good)

    with mock.patch("urllib.request.urlopen", side_effect=urlopen):
        path = orekit_data.download_orekit_data(tmp_path / "data")
    assert calls == list(orekit_data.DATA_URLS)
    assert (path / "tai-utc.dat").exists()


def test_archive_with_an_unsafe_path_is_refused(tmp_path):
    bad = _archive(["orekit-data-main/tai-utc.dat", "../escaped.txt"])
    with mock.patch("urllib.request.urlopen", return_value=_Response(bad)):
        with pytest.raises(RuntimeError, match="unsafe path"):
            orekit_data.download_orekit_data(tmp_path / "data")
    assert not (tmp_path / "escaped.txt").exists()
