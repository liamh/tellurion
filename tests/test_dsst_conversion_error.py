"""DSST's mean-conversion failure reaches the user as a ValueError (#119).

No current orbit and settings reproduce the failure: the cases recorded in
#119 and #169 came from direct mode restarting DSST at each requested time,
fixed by #246. So the translation is tested with Orekit's own exception.
"""

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell


def _exception(cause=None):
    from jpype import JInt
    from org.orekit.errors import OrekitException, OrekitMessages

    message = OrekitMessages.UNABLE_TO_COMPUTE_DSST_MEAN_PARAMETERS
    if cause is None:
        return OrekitException(message, JInt(201))
    return OrekitException(cause, message, JInt(201))


@pytest.fixture
def orekit():
    from tellurion.ork import ensure_orekit_initialized

    ensure_orekit_initialized()


def test_failure_is_recognized(orekit):
    from org.orekit.errors import OrekitException, OrekitMessages

    from tellurion.ork.prop import _dsst_unconverged

    assert _dsst_unconverged(_exception()) == 201
    wrapped = OrekitException(_exception(), OrekitMessages.INTERNAL_ERROR, "x")
    assert _dsst_unconverged(wrapped) == 201
    assert (
        _dsst_unconverged(OrekitException(OrekitMessages.INTERNAL_ERROR, "x")) is None
    )


@pytest.mark.parametrize("entry", ["propagate", "prepare"])
def test_failure_raises_value_error(orekit, monkeypatch, entry):
    from tellurion.ork import prop

    def fail(*args, **kwargs):
        raise _exception()

    monkeypatch.setattr(prop, "_propagate_one_step", fail)
    from tellurion.ork import dsst

    monkeypatch.setattr(dsst, "dsstprep", fail)
    call = getattr(tell, entry)
    when = [0, 1] * u.day if entry == "propagate" else 1 * u.day
    with pytest.raises(ValueError, match="did not converge after 201 iterations"):
        call(
            tell.sample_orbit("leo2"),
            when,
            propagator="dsst",
            forceenv=tell.setgravity(5, 0),
        )


def test_other_orekit_errors_pass_through(orekit, monkeypatch):
    from org.orekit.errors import OrekitException, OrekitMessages

    from tellurion.ork import prop

    def fail(*args, **kwargs):
        raise OrekitException(OrekitMessages.INTERNAL_ERROR, "other")

    monkeypatch.setattr(prop, "_propagate_one_step", fail)
    with pytest.raises(OrekitException):
        tell.propagate(
            tell.sample_orbit("leo2"),
            [0, 1] * u.day,
            propagator="dsst",
            forceenv=tell.setgravity(5, 0),
        )


def test_issue_169_reproduction_now_converges(orekit):
    """An Earth-frame transform at leo1's epoch made this fail in direct mode
    before #246 (#169)."""
    from org.orekit.frames import FramesFactory
    from org.orekit.time import AbsoluteDate, TimeScalesFactory
    from org.orekit.utils import IERSConventions

    date = AbsoluteDate(2026, 1, 1, 5, 55, 0.0, TimeScalesFactory.getUTC())
    FramesFactory.getITRF(IERSConventions.IERS_2010, True).getTransformTo(
        FramesFactory.getEME2000(), date
    )
    result = tell.propagate(
        tell.sample_orbit("leo2"),
        np.linspace(0, 60, 241) * u.day,
        propagator="dsst",
        forceenv=tell.setgravity(5, 0),
        state_type="mean",
        output="pvt",
    )
    assert result.termination_reason == "completed"
    assert len(result.pvt()) == 241
