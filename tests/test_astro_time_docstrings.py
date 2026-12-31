"""Run the examples in the astro time module and its TimeSeries methods."""

import doctest
import inspect

import astropy.timeseries
import pytest

from tellurion.astro import time as atime


@pytest.mark.parametrize(
    "test",
    [test for test in doctest.DocTestFinder().find(atime) if test.examples],
    ids=lambda test: test.name,
)
def test_module_docstring_examples(test):
    run_examples(test)


@pytest.mark.parametrize(
    "function",
    [
        atime.timesec,
        atime.striptime,
        atime.hcat,
        atime.fromtime,
        astropy.timeseries.TimeSeries.fromtime,
        astropy.timeseries.TimeSeries.components,
    ],
)
def test_required_docstring_examples(function):
    test = doctest.DocTestParser().get_doctest(
        inspect.getdoc(function), {}, function.__name__, None, None
    )
    run_examples(test)


def run_examples(test):
    assert test.examples
    assert not any(doctest.SKIP in example.options for example in test.examples)
    failures = []
    doctest.DocTestRunner().run(test, out=failures.append)
    assert not failures, "".join(failures)
