"""Credentials for online data providers (#79).

Every provider that needs an account, such as Space-Track or GeoNames,
finds its credentials the same way, in this order:

1. an explicit argument, such as ``stclient=`` or ``ion_token=``;
2. credentials set in the current context with `~tellurion.credentials`;
3. credentials set for the process with `~tellurion.set_credentials`;
4. environment variables, such as ``SPACETRACK_IDENTITY`` and
   ``SPACETRACK_PASSWORD``;
5. a prompt, only in an interactive session: a Jupyter or IPython kernel,
   or the main thread with standard input on a terminal;
6. otherwise `~tellurion.CredentialsError`, saying how to supply them.

A web app, where no one can answer a prompt, sets them for the process, or
for each user's calls with ``with credentials(...)``.
"""

import contextlib
import contextvars
import getpass
import os
import sys
import threading
from dataclasses import dataclass
from types import MappingProxyType


class CredentialsError(ValueError):
    """A data provider's credentials weren't supplied, and can't be asked
    for because the session isn't interactive.
    """


@dataclass(frozen=True)
class _Field:
    name: str
    env: str
    prompt: str
    secret: bool = False


@dataclass(frozen=True)
class _Provider:
    name: str
    title: str
    fields: tuple[_Field, ...]
    signup: str
    argument: str = ""


_PROVIDERS = {
    provider.name: provider
    for provider in (
        _Provider(
            "spacetrack",
            "Space-Track",
            (
                _Field(
                    "identity", "SPACETRACK_IDENTITY", "space-track.org username/email"
                ),
                _Field(
                    "password",
                    "SPACETRACK_PASSWORD",
                    "space-track.org password",
                    secret=True,
                ),
            ),
            "https://www.space-track.org/auth/createAccount",
            "pass stclient= to the spacetrack functions",
        ),
        _Provider(
            "geonames",
            "GeoNames",
            (_Field("userid", "GEONAMES_USERID", "GeoNames userid"),),
            "https://www.geonames.org/login (then enable web services at "
            "https://www.geonames.org/manageaccount)",
        ),
        _Provider(
            "cesium_ion",
            "Cesium ion",
            (_Field("token", "CESIUM_ION_TOKEN", "Cesium ion token", secret=True),),
            "https://ion.cesium.com/signup",
            "pass ion_token= to viz.show or CesiumViewer",
        ),
    )
}

# Set with set_credentials, for the process; prompted values are kept here
_process: dict[str, MappingProxyType] = {}
_process_lock = threading.Lock()
# Set with credentials(), for the current context: a thread, a task, a request
_context: contextvars.ContextVar = contextvars.ContextVar(
    "tellurion_credentials", default=MappingProxyType({})
)


def _provider(name):
    try:
        return _PROVIDERS[name]
    except KeyError:
        raise ValueError(
            f"unknown data provider {name!r}; the known ones are "
            f"{', '.join(sorted(_PROVIDERS))}"
        ) from None


def _checked(provider, values):
    """``values`` as a read-only mapping with all of ``provider``'s fields."""
    names = [field.name for field in provider.fields]
    unknown = sorted(set(values) - set(names))
    missing = [name for name in names if not values.get(name)]
    if unknown:
        raise ValueError(
            f"{provider.title} credentials are {', '.join(names)}, "
            f"not {', '.join(unknown)}"
        )
    if missing:
        raise ValueError(f"{provider.title} credentials need {', '.join(missing)}")
    return MappingProxyType({name: str(values[name]) for name in names})


def set_credentials(provider, **values):
    """Set a data provider's credentials for this process.

    They're used whenever no explicit argument or `~tellurion.credentials` context
    gives them, ahead of environment variables and prompts. Call with no
    values to clear them. Every thread and user of the process shares them:
    for per-user credentials in a web app, use `~tellurion.credentials` instead.
    Share an account only if the provider allows it. Space-Track doesn't: each
    user needs their own.

    Parameters
    ----------
    provider : str
        ``"spacetrack"`` (``identity`` and ``password``), ``"geonames"``
        (``userid``) or ``"cesium_ion"`` (``token``).
    **values : str
        All of the provider's fields.

    Examples
    --------
    Your own Space-Track account, for the rest of the process::

        tell.set_credentials("spacetrack", identity=..., password=...)

    In a web app, at startup, a Cesium ion token for all its users::

        tell.set_credentials("cesium_ion", token=...)
    """
    spec = _provider(provider)
    with _process_lock:
        if values:
            _process[provider] = _checked(spec, values)
        else:
            _process.pop(provider, None)


@contextlib.contextmanager
def credentials(provider, **values):
    """Use a data provider's credentials inside a ``with`` block.

    They apply only to the current context: the thread, async task or web
    request running the block, not to others running at the same time. That
    suits a web app where each user signs in with their own account.

    Parameters
    ----------
    provider : str
        ``"spacetrack"`` (``identity`` and ``password``), ``"geonames"``
        (``userid``) or ``"cesium_ion"`` (``token``).
    **values : str
        All of the provider's fields.

    Examples
    --------
    ::

        with tell.credentials("spacetrack", identity=user, password=pw):
            elsets = tell.spacetrack_latest([25544])
    """
    spec = _provider(provider)
    current = _context.get()
    token = _context.set(
        MappingProxyType({**current, provider: _checked(spec, values)})
    )
    try:
        yield
    finally:
        _context.reset(token)


def _interactive():
    """Whether someone can answer a prompt: a Jupyter or IPython kernel, or
    the main thread with standard input on a terminal.
    """
    ipython = sys.modules.get("IPython")
    shell = ipython.get_ipython() if ipython is not None else None
    if shell is not None and getattr(shell, "kernel", None) is not None:
        return True
    if threading.current_thread() is not threading.main_thread():
        # A web app's request or script thread, such as Streamlit's
        return False
    stdin = sys.stdin
    try:
        return stdin is not None and stdin.isatty()
    except (AttributeError, ValueError):
        return False


def _prompt(spec):
    print(
        f"{spec.title} credentials (set "
        f"{' and '.join(field.env for field in spec.fields)} to skip this):"
    )
    values = {}
    for field in spec.fields:
        ask = getpass.getpass if field.secret else input
        values[field.name] = ask(f"{field.prompt}: ")
    return values


def _error(spec):
    names = " and ".join(field.name for field in spec.fields)
    envs = " and ".join(field.env for field in spec.fields)
    keywords = ", ".join(f"{field.name}=..." for field in spec.fields)
    ways = [f"Set {envs}", f'call tell.set_credentials("{spec.name}", {keywords})']
    if spec.argument:
        ways.append(spec.argument)
    return CredentialsError(
        f"{spec.title} needs {names}, and this session isn't interactive, so it "
        f"can't ask. {', or '.join(ways)}. Sign up at {spec.signup}."
    )


def lookup(provider, **given):
    """A data provider's credentials, as a read-only mapping of its fields.

    ``given`` are explicit values, such as a function's ``ion_token=``
    argument; when they're all there they're used as they are. Otherwise
    the credentials come from a `~tellurion.credentials` context,
    `~tellurion.set_credentials`, environment variables, or a prompt in an
    interactive session, in that order. Prompted values are kept for the
    rest of the process.

    Raises
    ------
    CredentialsError
        If none of those give them and the session isn't interactive.
    """
    spec = _provider(provider)
    given = {name: value for name, value in given.items() if value}
    if given:
        return _checked(spec, given)
    found = _context.get().get(provider) or _process.get(provider)
    if found:
        return found
    env = {field.name: os.environ.get(field.env) for field in spec.fields}
    if all(env.values()):
        return _checked(spec, env)
    if not _interactive():
        raise _error(spec)
    with _process_lock:
        if provider not in _process:
            _process[provider] = _checked(spec, _prompt(spec))
        return _process[provider]
