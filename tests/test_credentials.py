"""Credentials for online data providers (#79)."""

# The passwords here are stand-ins, not real ones
# ruff: noqa: S106

import sys
import threading
import types
from unittest import mock

import pytest

import tellurion as tell
from tellurion.core import _credentials, geonames, spacetrack

ENV = ("SPACETRACK_IDENTITY", "SPACETRACK_PASSWORD", "GEONAMES_USERID")


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    """No credentials from the environment, the process or a session."""
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(_credentials, "_process", {})
    monkeypatch.setattr(spacetrack, "_clients", {})
    monkeypatch.delattr(sys.modules["__main__"], "stclient", raising=False)
    monkeypatch.setattr(geonames, "userid", "")


def _interactive(monkeypatch, value):
    monkeypatch.setattr(_credentials, "_interactive", lambda: value)


def _prompts(identity="prompted", password="prompted-pw"):  # noqa: S107 - a stand-in
    """Patch the prompts; returns the input and getpass mocks."""
    return (
        mock.patch("builtins.input", return_value=identity),
        mock.patch("getpass.getpass", return_value=password),
    )


# --- The lookup order ---


def test_lookup_order(monkeypatch):
    """Explicit values, then a context, then the process, then the
    environment, then a prompt."""
    _interactive(monkeypatch, True)
    ask, secret = _prompts()
    with ask, secret:
        assert _credentials.lookup("spacetrack")["identity"] == "prompted"
    monkeypatch.setattr(_credentials, "_process", {})
    monkeypatch.setenv("SPACETRACK_IDENTITY", "env")
    monkeypatch.setenv("SPACETRACK_PASSWORD", "env-pw")
    assert _credentials.lookup("spacetrack")["identity"] == "env"
    tell.set_credentials("spacetrack", identity="process", password="process-pw")
    assert _credentials.lookup("spacetrack")["identity"] == "process"
    with tell.credentials("spacetrack", identity="context", password="context-pw"):
        assert _credentials.lookup("spacetrack")["identity"] == "context"
        found = _credentials.lookup("spacetrack", identity="given", password="pw")
        assert dict(found) == {"identity": "given", "password": "pw"}
    assert _credentials.lookup("spacetrack")["identity"] == "process"
    tell.set_credentials("spacetrack")
    assert _credentials.lookup("spacetrack")["identity"] == "env"


def test_half_set_environment_is_not_used(monkeypatch):
    monkeypatch.setenv("SPACETRACK_IDENTITY", "env")
    _interactive(monkeypatch, False)
    with pytest.raises(tell.CredentialsError, match="SPACETRACK_PASSWORD"):
        _credentials.lookup("spacetrack")


def test_not_interactive_raises_and_never_prompts(monkeypatch):
    _interactive(monkeypatch, False)
    ask, secret = _prompts()
    with ask as asked, secret as secreted:
        with pytest.raises(tell.CredentialsError) as error:
            _credentials.lookup("spacetrack")
    asked.assert_not_called()
    secreted.assert_not_called()
    message = str(error.value)
    for hint in (
        "SPACETRACK_IDENTITY and SPACETRACK_PASSWORD",
        'tell.set_credentials("spacetrack", identity=..., password=...)',
        "stclient=",
        "space-track.org",
    ):
        assert hint in message
    assert isinstance(error.value, ValueError)


def test_prompt_once_with_the_password_hidden(monkeypatch, capsys):
    _interactive(monkeypatch, True)
    ask, secret = _prompts()
    with ask as asked, secret as secreted:
        first = _credentials.lookup("spacetrack")
        second = _credentials.lookup("spacetrack")
    assert first is second
    assert dict(first) == {"identity": "prompted", "password": "prompted-pw"}
    asked.assert_called_once()
    secreted.assert_called_once()
    assert "SPACETRACK_IDENTITY and SPACETRACK_PASSWORD" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("provider", "values", "match"),
    [
        ("celestrak", {"key": "x"}, "unknown data provider"),
        ("spacetrack", {"identity": "x"}, "need password"),
        ("spacetrack", {"identity": "x", "password": "y", "pin": "z"}, "not pin"),
        ("geonames", {"userid": ""}, "need userid"),
    ],
)
def test_bad_credentials_are_rejected(provider, values, match):
    with pytest.raises(ValueError, match=match):
        tell.set_credentials(provider, **values)
    with pytest.raises(ValueError, match=match), tell.credentials(provider, **values):
        pass


# --- Contexts ---


def test_contexts_are_kept_apart_across_threads(monkeypatch):
    """Two users' calls running at once each see only their own
    credentials, and the process sees neither."""
    _interactive(monkeypatch, False)
    both_inside = threading.Barrier(2, timeout=10)
    seen = {}

    def user(name):
        with tell.credentials("spacetrack", identity=name, password=f"{name}-pw"):
            both_inside.wait()
            seen[name] = dict(_credentials.lookup("spacetrack"))
            both_inside.wait()

    threads = [threading.Thread(target=user, args=(name,)) for name in ("ann", "bo")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert seen == {
        "ann": {"identity": "ann", "password": "ann-pw"},
        "bo": {"identity": "bo", "password": "bo-pw"},
    }
    with pytest.raises(tell.CredentialsError):
        _credentials.lookup("spacetrack")


def test_nested_contexts_restore():
    with tell.credentials("geonames", userid="outer"):
        with tell.credentials("geonames", userid="inner"):
            assert _credentials.lookup("geonames")["userid"] == "inner"
        assert _credentials.lookup("geonames")["userid"] == "outer"


# --- Whether someone can answer a prompt ---


class _Terminal:
    def isatty(self):
        return True


def test_a_terminal_is_interactive(monkeypatch):
    monkeypatch.setitem(sys.modules, "IPython", None)
    monkeypatch.setattr(sys, "stdin", _Terminal())
    assert _credentials._interactive()


def test_a_server_thread_is_not_interactive(monkeypatch):
    """Such as Streamlit's script thread, even when the server was started
    from a terminal."""
    monkeypatch.setitem(sys.modules, "IPython", None)
    monkeypatch.setattr(sys, "stdin", _Terminal())
    found = []
    thread = threading.Thread(target=lambda: found.append(_credentials._interactive()))
    thread.start()
    thread.join()
    assert found == [False]


def test_a_kernel_is_interactive(monkeypatch):
    shell = types.SimpleNamespace(kernel=object())
    ipython = types.SimpleNamespace(get_ipython=lambda: shell)
    monkeypatch.setitem(sys.modules, "IPython", ipython)
    monkeypatch.setattr(sys, "stdin", None)
    assert _credentials._interactive()


def test_no_terminal_is_not_interactive(monkeypatch):
    monkeypatch.setitem(sys.modules, "IPython", None)
    monkeypatch.setattr(sys, "stdin", None)
    assert not _credentials._interactive()


# --- The providers ---


def _fake_spacetrack(monkeypatch):
    client_class = mock.Mock(side_effect=mock.Mock)
    fake = mock.Mock(SpaceTrackClient=client_class)
    monkeypatch.setattr(spacetrack, "_spacetrack", lambda module="spacetrack": fake)
    return client_class


def test_one_space_track_client_per_account(monkeypatch):
    client_class = _fake_spacetrack(monkeypatch)
    with tell.credentials("spacetrack", identity="ann", password="a"):
        ann = spacetrack.get_stclient()
        assert spacetrack.get_stclient() is ann
    with tell.credentials("spacetrack", identity="bo", password="b"):
        bo = spacetrack.get_stclient()
    with tell.credentials("spacetrack", identity="ann", password="changed"):
        ann_again = spacetrack.get_stclient()
    assert len({id(ann), id(bo), id(ann_again)}) == 3
    assert client_class.call_count == 3
    client_class.assert_any_call(identity="bo", password="b")


def test_space_track_without_credentials_says_how(monkeypatch):
    _fake_spacetrack(monkeypatch)
    _interactive(monkeypatch, False)
    with pytest.raises(tell.CredentialsError, match="SPACETRACK_IDENTITY"):
        tell.spacetrack_latest([25544])


def test_main_stclient_is_deprecated(monkeypatch):
    client = object()
    monkeypatch.setattr(sys.modules["__main__"], "stclient", client, raising=False)
    with pytest.warns(DeprecationWarning, match="SPACETRACK_IDENTITY"):
        assert spacetrack.get_stclient() is client


def test_geonames_userid(monkeypatch):
    monkeypatch.setenv("GEONAMES_USERID", "from-env")
    assert geonames.gnuserid() == "from-env"
    with tell.credentials("geonames", userid="from-context"):
        assert geonames.gnuserid() == "from-context"
    monkeypatch.setattr(geonames, "userid", "from-module")
    with pytest.warns(DeprecationWarning, match="GEONAMES_USERID"):
        assert geonames.gnuserid() == "from-module"


def test_tell_userid_is_deprecated():
    with pytest.warns(DeprecationWarning, match="never changed"):
        assert tell.userid == ""
    assert "userid" not in tell.__all__
