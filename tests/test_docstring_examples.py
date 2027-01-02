"""Run the examples in the core functions' docstrings (#138).

``help(tell.propagate)`` is what an assistant or an IDE shows, so its examples
must work. The names listed here have a complete docstring: parameters, what
is returned, and an example, which is run as a doctest.
"""

import doctest
import inspect
import re

import pytest

import tellurion as tell

NAMES = [
    "DragOptions",
    "ForceEnvironment",
    "IntegratorOptions",
    "MeanElementSetT",
    "SRPOptions",
    "Station",
    "circular",
    "dragforce",
    "earth_fixed_to_geodetic",
    "equinoctial",
    "geodetic_to_earth_fixed",
    "kepler",
    "lambert",
    "lla",
    "lvlh",
    "ntw",
    "observation_to_position",
    "prepare",
    "propagate",
    "pvtcart",
    "sample_orbit",
    "setgravity",
    "srpforce",
    "state_to_observation",
]


def _parameters(doc):
    """The names in a numpydoc docstring's Parameters section."""
    section = re.search(
        r"^Parameters\n-+\n(.*?)(?=^\S[^\n]*\n-{3,}$|\Z)", doc, re.MULTILINE | re.DOTALL
    )
    if section is None:
        return set()
    entries = re.findall(r"^(\w[\w, ]*) :", section.group(1), re.MULTILINE)
    return {name.strip() for entry in entries for name in entry.split(",")}


@pytest.mark.parametrize("name", NAMES)
def test_docstring_covers_the_signature(name):
    function = getattr(tell, name)
    doc = inspect.getdoc(function)
    assert _parameters(doc) == set(inspect.signature(function).parameters)
    if not inspect.isclass(function):
        assert "\nReturns\n-------\n" in doc


@pytest.mark.parametrize("name", NAMES)
def test_public_signature_is_annotated(name):
    function = getattr(tell, name)
    signature = inspect.signature(function)
    assert all(
        parameter.annotation is not inspect.Parameter.empty
        for parameter in signature.parameters.values()
    )
    if not inspect.isclass(function):
        assert signature.return_annotation is not inspect.Signature.empty


@pytest.mark.parametrize("name", NAMES)
def test_docstring_examples_run(name):
    doc = inspect.getdoc(getattr(tell, name))
    test = doctest.DocTestParser().get_doctest(doc, {}, name, None, None)
    assert test.examples, f"tell.{name} has no example"
    assert not any(doctest.SKIP in example.options for example in test.examples)
    failures = []
    doctest.DocTestRunner().run(test, out=failures.append)
    assert not failures, "".join(failures)
