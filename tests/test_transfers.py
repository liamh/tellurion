"""Two-body teaching formulas, independent of Orekit."""

import subprocess
import sys

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell
import tellurion.teach as teach


@pytest.mark.parametrize(("r1", "r2"), [(7000, 42000), (42000, 7000)])
def test_hohmann_vis_viva(r1, r2):
    mu = tell.DEFAULT_EARTH_MU.to_value(u.km**3 / u.s**2)
    transfer = teach.hohmann(r1 * u.km, r2 * u.km)
    a = (r1 + r2) / 2
    expected = [abs(np.sqrt(mu * (2 / r - 1 / a)) - np.sqrt(mu / r)) for r in (r1, r2)]
    np.testing.assert_allclose(transfer.burns.to_value(u.km / u.s), expected)
    assert transfer.burns.shape == (2,)
    assert transfer.total.isscalar
    assert transfer.total.to_value(u.km / u.s) == pytest.approx(sum(expected))
    assert transfer.time.to_value(u.s) == pytest.approx(np.pi * np.sqrt(a**3 / mu))


@pytest.mark.parametrize(
    ("r1", "r2", "rb"), [(7000, 42000, 80000), (42000, 7000, 80000)]
)
def test_bielliptic_vis_viva(r1, r2, rb):
    mu = tell.DEFAULT_EARTH_MU.to_value(u.km**3 / u.s**2)
    a1, a2 = (r1 + rb) / 2, (r2 + rb) / 2
    v = lambda r, a: np.sqrt(mu * (2 / r - 1 / a))
    expected = [
        abs(v(r1, a1) - np.sqrt(mu / r1)),
        abs(v(rb, a2) - v(rb, a1)),
        abs(np.sqrt(mu / r2) - v(r2, a2)),
    ]
    transfer = teach.bielliptic(r1 * u.km, r2 * u.km, rb * u.km)
    np.testing.assert_allclose(transfer.burns.to_value(u.km / u.s), expected)
    assert transfer.burns.shape == (3,)
    assert transfer.total.isscalar
    assert transfer.total.to_value(u.km / u.s) == pytest.approx(sum(expected))
    assert transfer.time.to_value(u.s) == pytest.approx(
        np.pi * (np.sqrt(a1**3 / mu) + np.sqrt(a2**3 / mu))
    )


def test_transfer_limits():
    r1, r2 = 7000 * u.km, 42000 * u.km
    assert teach.hohmann(r1, r1).total == 0 * u.m / u.s
    assert teach.bielliptic(r1, r1, r1).total == 0 * u.m / u.s
    h = teach.hohmann(r1, r2)
    b = teach.bielliptic(r1, r2, r2)
    assert b.total.to_value(u.m / u.s) == pytest.approx(h.total.to_value(u.m / u.s))
    assert b.time.to_value(u.s) == pytest.approx(
        h.time.to_value(u.s)
        + np.pi * np.sqrt((r2**3 / tell.DEFAULT_EARTH_MU).to_value(u.s**2))
    )
    assert (
        teach.bielliptic(r1, 20 * r1, 1000 * r1).total
        < teach.hohmann(r1, 20 * r1).total
    )


def test_vallado_companion_worked_examples():
    # Vallado 2007 Examples 6-1 and 6-2, published companion-code test values:
    # https://github.com/CelesTrak/fundamentals-of-astrodynamics/blob/9dedccd1894cc7a81209c9b104edeea02797c7bc/software/python/tests/astro/maneuver/test_transfer.py
    r1 = 6569.4774 * u.km
    h = teach.hohmann(r1, 42159.48487 * u.km)
    np.testing.assert_allclose(
        h.burns.to_value(u.km / u.s),
        [2.457038635627854, 1.478187015430896],
        rtol=1e-10,
    )
    assert h.time.to_value(u.min) == pytest.approx(315.4027569935991)
    b = teach.bielliptic(r1, 382688.1363 * u.km, 510251.1363 * u.km)
    np.testing.assert_allclose(
        b.burns.to_value(u.km / u.s),
        [3.1562341430432026, 0.6773580299907941, 0.07046593708633986],
        rtol=1e-10,
    )
    assert b.time.to_value(u.hour) == pytest.approx(593.9199987732167)


@pytest.mark.parametrize("kind", ["hohmann", "bielliptic"])
def test_burns_broadcast_over_input_arrays(kind):
    r1 = np.array([[7000], [8000]]) * u.km
    r2 = np.array([14000, 20000, 30000]) * u.km
    if kind == "hohmann":
        result = teach.hohmann(r1, r2)
        expected = teach.hohmann(r1[1, 0], r2[2])
        count = 2
    else:
        result = teach.bielliptic(7000 * u.km, r2, 40000 * u.km)
        expected = teach.bielliptic(7000 * u.km, r2[2], 40000 * u.km)
        count = 3
    assert isinstance(result.burns, u.Quantity)
    assert result.burns.shape == ((count, 2, 3) if kind == "hohmann" else (count, 3))
    np.testing.assert_allclose(
        result.total.to_value(u.m / u.s),
        result.burns.to_value(u.m / u.s).sum(axis=0),
    )
    actual = result.burns[:, 1, 2] if kind == "hohmann" else result.burns[:, 2]
    np.testing.assert_allclose(actual.to_value(u.m / u.s), expected.burns.value)


def test_custom_mu_and_intermediate_radius():
    r1, r2 = 7000 * u.km, 42000 * u.km
    mu = 4902.8 * u.km**3 / u.s**2
    h = teach.hohmann(r2, r1, mu=mu)
    b = teach.bielliptic(r2, r1, r2, mu=mu)
    assert b.total.to_value(u.m / u.s) == pytest.approx(h.total.to_value(u.m / u.s))
    assert teach.bielliptic(r1, r1, r2).total > 0 * u.m / u.s


def test_plane_change_and_propellant():
    speed = 7 * u.km / u.s
    assert teach.plane_change(speed, 60 * u.deg).to_value(u.km / u.s) == pytest.approx(
        7
    )
    assert teach.plane_change(speed, 0 * u.deg, 9 * u.km / u.s).to_value(
        u.km / u.s
    ) == pytest.approx(2)
    assert teach.plane_change(speed, 90 * u.deg, 9 * u.km / u.s).to_value(
        u.km / u.s
    ) == pytest.approx(np.sqrt(130))
    used = teach.propellant(2 * u.km / u.s, 1000 * u.kg, 300 * u.s)
    assert used.to_value(u.kg) == pytest.approx(
        1000 * (1 - np.exp(-2000 / (300 * 9.80665)))
    )
    assert teach.propellant(0 * u.m / u.s, 1000 * u.kg, 300 * u.s) == 0 * u.kg


@pytest.mark.parametrize("radius", [0, -1, np.nan, np.inf])
def test_invalid_radius(radius):
    with pytest.raises(ValueError, match="center"):
        teach.hohmann(radius * u.km, 7000 * u.km)
    with pytest.raises(ValueError, match="center"):
        teach.bielliptic(7000 * u.km, 8000 * u.km, radius * u.km)


def test_invalid_arguments():
    with pytest.raises(ValueError, match="center"):
        teach.bielliptic(7000 * u.km, 8000 * u.km, 7500 * u.km)
    for bad in (7 * u.s, 7):
        with pytest.raises((TypeError, u.UnitConversionError), match="r1"):
            teach.hohmann(bad, 7000 * u.km)
    with pytest.raises((TypeError, u.UnitConversionError), match="mu"):
        teach.hohmann(7000 * u.km, 8000 * u.km, mu=1 * u.s)
    with pytest.raises((TypeError, u.UnitConversionError), match="angle"):
        teach.plane_change(7 * u.km / u.s, 30 * u.km)
    with pytest.raises((TypeError, u.UnitConversionError), match="isp"):
        teach.propellant(1 * u.km / u.s, 1000 * u.kg, 300 * u.kg)
    with pytest.raises(ValueError, match="speed"):
        teach.plane_change(-1 * u.km / u.s, 30 * u.deg)
    with pytest.raises(ValueError, match="isp"):
        teach.propellant(1 * u.km / u.s, 1000 * u.kg, 0 * u.s)


def test_functions_do_not_start_java():
    code = """
import sys, jpype, astropy.units as u
import tellurion as tell
import tellurion.teach as teach
teach.hohmann(7000*u.km, 8000*u.km)
teach.bielliptic(7000*u.km, 8000*u.km, 9000*u.km)
teach.plane_change(7*u.km/u.s, 20*u.deg)
teach.propellant(1*u.km/u.s, 1000*u.kg, 300*u.s)
assert not jpype.isJVMStarted()
assert not [m for m in sys.modules if m.startswith("tellurion.ork.")]
names = ("hohmann", "bielliptic", "plane_change", "propellant")
assert all(not hasattr(tell, name) for name in names)
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)
