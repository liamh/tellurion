"""The pattern every selector shares: a list of named items the user builds.

`collection` draws an "Add" button and the items, each with buttons to edit
and delete it. A selector supplies the form for one item, which opens in a
dialog so that it fits in a sidebar or a narrow column too.
"""

import dataclasses
import ipaddress
import threading
from collections.abc import Callable, Sequence
from typing import Any
from urllib.parse import urlsplit

import streamlit as st

#: Hold this while calling Tellurion. Streamlit runs each user's session in
#: its own thread, they all share one Java runtime, and Tellurion is untested
#: with threads (#220).
TELLURION_LOCK = threading.RLock()


def on_own_computer() -> bool:
    """Whether the user's browser reached the app on the computer it runs on.

    A form should ask for a password only then. Elsewhere, whoever runs the
    app could read it, and so could the network if the address isn't HTTPS.
    The address is the one in the user's browser; if it isn't known, the
    answer is no.
    """
    host = urlsplit(st.context.url or "").hostname or ""
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class FormError(ValueError):
    """Something in a form that the user has to correct."""


class Form:
    """One item's input widgets, remembering what was entered.

    Each method draws a widget and returns its value. The values are kept in
    ``inputs``, by field name, so that the same form can be opened again with
    them to edit the item.

    Parameters
    ----------
    prefix : str
        What the widgets' keys start with; each opening of a form has its own.
    inputs : dict, optional
        Values from an earlier opening, used instead of the defaults.
    """

    def __init__(self, prefix, inputs=None):
        self.prefix = prefix
        self._earlier = dict(inputs or {})
        self.inputs = {}

    def _start(self, field, default):
        return self._earlier.get(field, default)

    def _keep(self, field, value):
        self.inputs[field] = value
        return value

    def key(self, field):
        return f"{self.prefix}.{field}"

    def number(self, field, label, default, *, where=st, **options):
        options.setdefault("format", "%.10g")
        value = self._start(field, default)
        return self._keep(
            field,
            where.number_input(label, value=value, key=self.key(field), **options),
        )

    def text(self, field, label, default="", *, where=st, **options):
        value = self._start(field, default)
        return self._keep(
            field, where.text_input(label, value, key=self.key(field), **options)
        )

    def choice(self, field, label, options, default=None, *, where=st, **more):
        options = list(options)
        value = self._start(field, default)
        index = options.index(value) if value in options else 0
        return self._keep(
            field,
            where.selectbox(label, options, index=index, key=self.key(field), **more),
        )

    def switch(self, field, label, options, default=None, *, where=st, **more):
        """One of a few options, all in view."""
        options = list(options)
        value = self._start(field, default)
        value = value if value in options else options[0]
        chosen = where.segmented_control(
            label, options, default=value, key=self.key(field), required=True, **more
        )
        return self._keep(field, chosen)


def _add(items_key, item):
    st.session_state[items_key] = [*st.session_state[items_key], item]


def _replace(items_key, old, item):
    st.session_state[items_key] = [
        item if each is old else each for each in st.session_state[items_key]
    ]


def _delete(items_key, item):
    st.session_state[items_key] = [
        each for each in st.session_state[items_key] if each is not item
    ]


def _checked_name(name, others, noun):
    name = name.strip()
    if not name:
        raise FormError(f"Give the {noun} a name.")
    if name in {other.name for other in others}:
        raise FormError(f"Another {noun} is already called {name}.")
    return name


def _new_name(items, noun):
    """The first of "Orbit 1", "Orbit 2", ... not in use."""
    names = {item.name for item in items}
    number = 1
    while f"{noun.capitalize()} {number}" in names:
        number += 1
    return f"{noun.capitalize()} {number}"


def collection(
    key: str,
    noun: str,
    form: Callable[[Form, Any], Callable[[], Any]],
    *,
    default: Callable[[], Sequence[Any]] = tuple,
    limit: int | None = None,
    summary: Callable[[Any], str] = str,
) -> list:
    """Draw the items with their buttons, and return them.

    Parameters
    ----------
    key : str
        Tells this selector from the others in the app. Two pages that use
        the same key share their items.
    noun : str
        What an item is, such as ``"orbit"``, for the labels.
    form : callable
        ``form(form, item)`` draws the inputs for one item, below its name,
        and returns a function that makes the item from them. ``item`` is the
        one being edited, or None. Items are frozen dataclasses with ``name``
        and ``inputs`` fields, which are filled in here. The function may
        raise any exception; its message is shown in the form.
    default : callable, optional
        Returns the items to start with; called once per session.
    limit : int, optional
        The most items the user may have. By default, any number.
    summary : callable, optional
        Describes an item in a line.
    """
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be at least 1 or None, not {limit!r}")
    items_key = f"{key}.items"
    if items_key not in st.session_state:
        st.session_state[items_key] = list(default())[:limit]
    items = st.session_state[items_key]

    def dialog(item=None):
        @st.dialog(f"Edit {item.name}" if item else f"Add {_a(noun)}", width="medium")
        def body():
            _item_form(items_key, prefix, noun, form, item)

        # New keys each time, so that a form doesn't open with what was typed
        # in the one before
        opened = st.session_state.get(f"{key}.opened", 0) + 1
        st.session_state[f"{key}.opened"] = opened
        prefix = f"{key}.form{opened}"
        body()

    for number, item in enumerate(items):
        with st.container(horizontal=True, vertical_alignment="center"):
            with st.container():
                st.markdown(f"**{_plain(item.name)}**  \n:small[{summary(item)}]")
            if st.button(
                "Edit",
                icon=":material/edit:",
                help=f"Edit this {noun}",
                key=f"{key}.edit.{number}",
            ):
                dialog(item)
            st.button(
                "Delete",
                icon=":material/delete:",
                help=f"Delete this {noun}",
                key=f"{key}.delete.{number}",
                on_click=_delete,
                args=(items_key, item),
            )

    full = limit is not None and len(items) >= limit
    if st.button(
        f"Add {_a(noun)}",
        icon=":material/add:",
        key=f"{key}.add",
        disabled=full,
        help=f"At most {limit} here: edit or delete one instead." if full else None,
    ):
        dialog()
    return list(items)


def _item_form(items_key, prefix, noun, form, item):
    items = st.session_state[items_key]
    fields = Form(prefix, item.inputs if item else None)
    name = fields.text("name", "Name", _new_name(items, noun))
    make = form(fields, item)
    with st.container(horizontal=True):
        submitted = st.button(
            "Save" if item else f"Add {noun}", type="primary", key=f"{prefix}.submit"
        )
        if item is not None and st.button(
            f"Delete {noun}", icon=":material/delete:", key=f"{prefix}.delete"
        ):
            _delete(items_key, item)
            st.rerun()
    if not submitted:
        return
    try:
        name = _checked_name(name, [each for each in items if each is not item], noun)
        with TELLURION_LOCK:
            made = make()
    except FormError as error:
        st.error(str(error))
        return
    except Exception as error:  # noqa: BLE001 (Java exceptions included)
        st.error(f"Tellurion couldn't make this {noun}: {error}")
        return
    made = dataclasses.replace(made, name=name, inputs=fields.inputs)
    if item is None:
        _add(items_key, made)
    else:
        _replace(items_key, item, made)
    st.rerun()


def _a(noun):
    return f"{'an' if noun[0] in 'aeiou' else 'a'} {noun}"


def _plain(text):
    """Text typed by the user, with its Markdown characters escaped."""
    return "".join(f"\\{c}" if c in r"\`*_{}[]()<>#+-.!|~:$" else c for c in text)
