# Create element sets and convert to both Cartesian and spherical
# (right ascension, declination, distance) position-velocity specification

# Run with pytest -q test_element.py

import importlib
from pathlib import Path
from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pytest
from astropy.time import Time

import tellurion as tell
from tellurion.core.element import (
    ElementSetT,
    circeltma_names,
    equeltma_names,
    iscircels,
    isequels,
    iskepels,
)

# conftest.py is auto-discovered by pytest, so fixtures are available

_OREKIT_DATA = Path(__file__).resolve().parents[1] / "orekit-data.zip"


def _make_eq_from_pvt(pvtobj):
    """Equinoctial ElementSetT from a PVT via the monkey-patch."""
    return pvtobj.equinoctial()


def _make_circ_from_pvt(pvtobj):
    """Circular ElementSetT from a PVT via the monkey-patch."""
    return pvtobj.circular()


# -----------------------------------------------------------------------
# ElementSetT structure tests
# -----------------------------------------------------------------------


class TestElementSetT:
    def test_is_class_not_namedtuple(self, leo1):
        est = leo1["kep"]
        assert isinstance(est, ElementSetT)

    def test_has_elements_attribute(self, leo1):
        est = leo1["kep"]
        assert isinstance(est.elements, u.Quantity)

    def test_has_time_attribute(self, leo1):
        est = leo1["kep"]
        assert isinstance(est.time, Time)

    def test_iskepels_true_elements_only(self, leo1):
        est = leo1["kep"]
        assert isinstance(est, ElementSetT)

    def test_unpack_iteration(self, leo1):
        est = leo1["kep"]
        elements, time = est
        assert isinstance(elements, u.Quantity)
        assert isinstance(time, Time)

    def test_getitem(self, leo1):
        est = leo1["kep"]
        assert est[0] is est.elements
        assert est[1] is est.time

    def test_pvt_method_delegates_to_ork_converter(self, monkeypatch):
        est = tell.kepler(
            {
                "sma": 7000 * u.km,
                "ecc": 0.01 * u.dimensionless_unscaled,
                "inc": 30 * u.deg,
                "argper": 40 * u.deg,
                "raan": 50 * u.deg,
                "ma": 60 * u.deg,
            },
            tell.abstime("2026-01-01 00:00:00"),
        )
        sentinel = object()
        calls = []

        def fake_import(name):
            calls.append(("import", name))
            return SimpleNamespace(
                pvt=lambda arg: calls.append(("pvt", arg)) or sentinel
            )

        monkeypatch.setattr(
            importlib,
            "import_module",
            fake_import,
        )

        assert est.pvt() is sentinel
        assert calls == [("import", "tellurion.ork.element"), ("pvt", est)]

    @pytest.mark.requires_orekit_data
    def test_pvt_method_integration(self, leo1):
        est = leo1["kep"]
        via_method = est.pvt()
        via_fixture = leo1["pvt"]

        assert isinstance(via_method, tell.PositionVelocityT)
        assert via_method.time == via_fixture.time
        np.testing.assert_allclose(
            via_method.cartesian["position"].si.value,
            via_fixture.cartesian["position"].si.value,
            rtol=1e-10,
        )
        np.testing.assert_allclose(
            via_method.cartesian["velocity"].si.value,
            via_fixture.cartesian["velocity"].si.value,
            rtol=1e-10,
        )

    def test_iskepels_true_with_epoch(self, leo1):
        est = leo1["kep"]
        assert iskepels(est, est=True)

    def test_iskepels_false_for_plain_quantity(self, leo1):
        assert not iskepels(1.0 * u.km, est=False)

    def test_repr(self, leo1):
        est = leo1["kep"]
        r = repr(est)
        assert "ElementSetT" in r

    def test_equality(self, leo1):
        est1 = leo1["kep"]
        est2 = leo1["kep"]
        assert est1 == est2

    def test_inequality(self, leo1):
        est1 = leo1["kep"]
        est2 = tell.kepler(
            {
                "altper": 400 * u.km,
                "altapo": 400 * u.km,
                "inc": 55.0 * u.deg,
                "argper": 120.0 * u.deg,
                "raan": 20.0 * u.deg,
                "ma": 30.0 * u.deg,
            },
            tell.abstime("2026-01-01 05:55:00"),
        )
        assert est1 != est2

    def test_constructor_rejects_bad_t(self, leo1):
        est = leo1["kep"]
        with pytest.raises(TypeError):
            ElementSetT(est.elements, "not-a-time")


# -----------------------------------------------------------------------
# Orbit size and shape (kepler plane completion) / sma conversion tests
# -----------------------------------------------------------------------

ANGLES = {
    "inc": 28.5 * u.deg,
    "argper": 0.0 * u.deg,
    "raan": 0.0 * u.deg,
    "ma": 0.0 * u.deg,
}


def test_kepler_completes_plane(geo1, ell1):
    smaecc = tell.kepler({"altper": 160 * u.km, "altapo": 20250 * u.km} | ANGLES)
    alts = tell.kepler(
        {"sma": 8000 * u.km, "ecc": 0.1 * u.dimensionless_unscaled} | ANGLES
    )

    np.testing.assert_allclose(smaecc["sma"], 16583.1366 * u.km)
    np.testing.assert_allclose(smaecc["ecc"], 0.60573583 * u.dimensionless_unscaled)
    np.testing.assert_allclose(alts["altper"], 821.8634 * u.km)
    np.testing.assert_allclose(alts["altapo"], 2421.8634 * u.km)
    assert set(tell.plane_names) <= set(smaecc.dtype.names)
    assert smaecc.dtype.names[:6] == ("sma", "ecc", "inc", "argper", "raan", "ma")
    np.testing.assert_allclose(geo1["kep"].elements["sma"], 42164.1696233 * u.km)
    np.testing.assert_allclose(geo1["kep"].elements["period"], 1 * u.sday)
    # Test conversion to semimajor axis
    np.testing.assert_allclose(tell.sma(1e4 * u.s), 10032.11910363 * u.km)
    np.testing.assert_allclose(tell.sma(-20 * (u.km / u.s) ** 2), 9965.0110375 * u.km)
    np.testing.assert_allclose(ell1["kep"].elements["sma"], 24446.15304165 * u.km)


@pytest.mark.parametrize(
    "pair",
    [
        {"sma": 8000 * u.km, "ecc": 0.1},
        {"memo": 0.00088245 * u.rad / u.s, "ecc": 0.1},
        {"period": 7121.7 * u.s, "ecc": 0.1},
        {"radper": 7200 * u.km, "radapo": 8800 * u.km},
        {"altper": 821.8634 * u.km, "altapo": 2421.8634 * u.km},
        {"altper": 821.8634 * u.km, "ecc": 0.1},
        {"radapo": 8800 * u.km, "ecc": 0.1},
        {"sma": 8000 * u.km, "radper": 7200 * u.km},
        {"sma": 8000 * u.km, "altapo": 2421.8634 * u.km},
    ],
)
def test_kepler_accepts_any_two_independent_quantities(pair):
    kep = tell.kepler(pair | ANGLES)
    rtol = 1e-4 if {"memo", "period"} & set(pair) else 1e-12
    np.testing.assert_allclose(kep["sma"], 8000 * u.km, rtol=rtol)
    np.testing.assert_allclose(kep["ecc"], 0.1, rtol=rtol * 10)
    np.testing.assert_allclose(kep["radper"], kep["sma"] * (1 - kep["ecc"]), rtol=1e-12)
    np.testing.assert_allclose(
        kep["period"] * kep["memo"], 2 * np.pi * u.rad, rtol=1e-12
    )


def test_kepler_round_trips_complete_sets_and_pvt():
    t = tell.abstime("2026-01-01 08:05:00")
    kep = tell.kepler({"altper": 160 * u.km, "altapo": 20250 * u.km} | ANGLES, t)
    again = tell.kepler(kep.elements, t)
    assert again == kep
    back = kep.pvt().kepler()
    for name in tell.plane_names:
        np.testing.assert_allclose(back.elements[name], kep.elements[name], rtol=1e-9)


def test_kepler_vector_elements():
    t = tell.abstime(["2026-01-01", "2026-01-02"])
    kep = tell.kepler(
        {
            "altper": [160, 400] * u.km,
            "altapo": [20250, 400] * u.km,
            "inc": [28.5, 51.6] * u.deg,
            "argper": [0, 0] * u.deg,
            "raan": [0, 0] * u.deg,
            "ma": [0, 0] * u.deg,
        },
        t,
    )
    np.testing.assert_allclose(kep.elements["ecc"], [0.60573583, 0], atol=1e-8)


def test_kepler_hyperbolic():
    kep = tell.kepler(
        {
            "radper": 7000 * u.km,
            "ecc": 1.5,
            "inc": 0 * u.deg,
            "argper": 0 * u.deg,
            "raan": 0 * u.deg,
            "ta": 0 * u.deg,
        }
    )
    assert kep["sma"] == -14000 * u.km
    assert (
        np.isinf(kep["radapo"]) and np.isinf(kep["altapo"]) and np.isinf(kep["period"])
    )


def _hyperbolic_orbit(anomaly, name="ma"):
    return tell.kepler(
        {
            "sma": -20000 * u.km,
            "ecc": 1.4,
            "inc": 40 * u.deg,
            "raan": 0 * u.deg,
            "argper": 30 * u.deg,
            name: anomaly * u.deg,
        },
        tell.abstime("2025-01-01"),
    )


def _assert_same_state(first, second):
    for name in ("position", "velocity"):
        np.testing.assert_allclose(
            first.cartesian[name].si.value,
            second.cartesian[name].si.value,
            rtol=1e-10,
            atol=1e-7,
        )


@pytest.mark.parametrize("anomaly", [-60, 60])
def test_hyperbolic_mean_anomaly_distance_and_direction(anomaly):
    state = _hyperbolic_orbit(anomaly).pvt()
    position = state.position_vector.to_value(u.km)
    velocity = state.velocity_vector.to_value(u.km / u.s)
    assert np.linalg.norm(position) == pytest.approx(34359, abs=1)
    assert np.sign(np.dot(position, velocity)) == np.sign(anomaly)


@pytest.mark.parametrize("anomaly", [-420, -60, 60, 200, 300, 420])
def test_hyperbolic_mean_anomaly_round_trip(anomaly):
    orbit = _hyperbolic_orbit(anomaly)
    assert orbit.elements["ma"].to_value(u.deg) == pytest.approx(anomaly)
    state = orbit.pvt()
    assert tell.elementval(state, "ma").to_value(u.deg) == pytest.approx(anomaly)
    assert state.kepler().elements["ma"].to_value(u.deg) == pytest.approx(anomaly)
    _assert_same_state(state, state.kepler().pvt())


def test_hyperbolic_true_anomaly_round_trip():
    orbit = _hyperbolic_orbit(-60, "ta")
    assert orbit.elements["ta"].to_value(u.deg) == pytest.approx(300)
    state = orbit.pvt()
    assert np.dot(state.position_vector.value, state.velocity_vector.value) < 0
    assert tell.elementval(state, "ta").to_value(u.deg) == pytest.approx(300)
    assert tell.elementval(state, "ma") < 0 * u.deg
    _assert_same_state(state, state.kepler().pvt())


def test_mixed_orbits_wrap_only_closed_mean_anomaly():
    values = {
        "sma": [20000, -20000] * u.km,
        "ecc": [0.4, 1.4],
        "inc": 40 * u.deg,
        "raan": -10 * u.deg,
        "argper": -30 * u.deg,
        "ma": -60 * u.deg,
    }
    times = tell.abstime(["2025-01-01", "2025-01-01"])
    orbit = tell.kepler(values, times)
    np.testing.assert_allclose(orbit.elements["ma"].to_value(u.deg), [300, -60])
    np.testing.assert_allclose(tell.kepler(values)["ma"].to_value(u.deg), [300, -60])
    np.testing.assert_allclose(orbit.elements["raan"].to_value(u.deg), [350, 350])
    np.testing.assert_allclose(orbit.elements["argper"].to_value(u.deg), [330, 330])
    np.testing.assert_allclose(
        tell.elementval(orbit, "ma").to_value(u.deg), [300, -60], atol=1e-10
    )
    np.testing.assert_allclose(
        tell.elementval(orbit.pvt(), "ma").to_value(u.deg), [300, -60], atol=1e-10
    )
    np.testing.assert_allclose(
        tell.elementval(orbit.pvt(), ["ma", "ta"])["ma"].to_value(u.deg),
        [300, -60],
        atol=1e-10,
    )


def test_hyperbolic_keplerian_propagation_passes_perigee():
    states = tell.propagate(
        _hyperbolic_orbit(-60),
        [0, 1.3, 2.6] * u.hour,
        propagator="keplerian",
        output="pvt",
    ).pvt()
    distances = np.linalg.norm(states.position_vector.to_value(u.km), axis=1)
    assert distances[1] < distances[0]
    assert distances[1] < distances[2]
    radial_motion = np.sum(
        states.position_vector.value * states.velocity_vector.value, axis=1
    )
    assert radial_motion[0] < 0 < radial_motion[2]


@pytest.mark.parametrize(
    "plane, message",
    [
        (
            {"altper": 350, "altapo": 35786, "ecc": 0.0},
            "inconsistent orbit size and shape: ecc",
        ),
        ({"sma": 7000, "memo": 0.001 * u.rad / u.s}, "two independent quantities"),
        ({"altper": 400}, "two independent quantities"),
        ({"altper": 500, "altapo": 400}, "eccentricity is negative"),
        ({"sma": 7000, "ecc": 1.0}, "parabolic"),
        ({"sma": 7000, "ecc": 1.5}, "negative for a hyperbola"),
        ({"period": 7000 * u.s, "ecc": 1.5}, "hyperbolic orbit has no period"),
    ],
)
def test_kepler_rejects_bad_planes(plane, message):
    with pytest.raises(ValueError, match=message):
        tell.kepler(plane | ANGLES)


def test_kepler_without_forceenv_does_not_need_orekit_mu():
    from tellurion.ork import force

    assert tell.DEFAULT_EARTH_MU == force._view_environment(force.deffe).earth_mu


def test_element_altitude_uses_selected_earth_model():
    iers = tell.ForceEnvironment(earth_model="iers2010")
    wgs = tell.ForceEnvironment(earth_model="wgs84")
    elements = {
        "sma": 8000 * u.km,
        "ecc": 0.1,
        "inc": 45 * u.deg,
        "argper": 0 * u.deg,
        "raan": 0 * u.deg,
        "ma": 0 * u.deg,
    }
    kep = tell.kepler(elements, tell.abstime("2025-01-01"))
    for env in (iers, wgs):
        alt = tell.elementval(kep, "altper", forceenv=env)
        computed = tell.kepler(elements, forceenv=env)["altper"]
        np.testing.assert_allclose(
            alt.to_value(u.m), computed.to_value(u.m), rtol=0, atol=1e-6
        )
    assert (
        tell.elementval(kep, "altper", forceenv=iers)
        - tell.elementval(kep, "altper", forceenv=wgs)
    ).to_value(u.m) == pytest.approx(0.4)
    assert tell.elementval(kep, "altper", earthrad=6000000, forceenv=wgs).to_value(
        u.m
    ) == pytest.approx(1200000)


# -----------------------------------------------------------------------
# Position-velocity tests
# -----------------------------------------------------------------------


def test_posvel(leo1, leo2, geo1, ell1, ell2, vang1, gps1):
    """Add all fixtures as parameters"""
    np.testing.assert_allclose(
        leo1["pvt"].cartesian["position"].si.value,
        np.array([-6135286.90982537, -179677.30883764, 2755683.36773215]),
    )
    np.testing.assert_allclose(
        leo1["pvt"].cartesian["velocity"].si.value,
        np.array([-2308.74628271, -4909.03309813, -5460.30174535]),
    )
    np.testing.assert_allclose(
        np.array(leo1["pvt"].spherical.si.value.tolist()),
        np.array(
            [
                3.17087017e00,
                4.21989266e-01,
                6.72813660e06,
                7.88434305e-04,
                -8.89601706e-04,
                -2.66453526e-12,
            ]
        ),
        atol=1.0e-7,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        leo2["pvt"].cartesian["position"].si.value,
        np.array([4542282.92387955, 5170057.21334251, 565092.22923442]),
    )
    np.testing.assert_allclose(
        leo2["pvt"].cartesian["velocity"].si.value,
        np.array([-5236.82832614, 4199.24378643, 3574.26419318]),
    )
    np.testing.assert_allclose(
        np.array(leo2["pvt"].spherical.si.value.tolist()),
        np.array(
            [
                8.49945142e-01,
                8.19279154e-02,
                6.90515423e06,
                9.74389282e-04,
                5.19462927e-04,
                -8.25996492e00,
            ]
        ),
    )
    np.testing.assert_allclose(
        geo1["pvt"].cartesian["position"].si.value,
        np.array([-21082084.8116475, 36515242.02324963, 0.0]),
    )
    np.testing.assert_allclose(
        geo1["pvt"].cartesian["velocity"].si.value,
        np.array([-2662.73375321, -1537.33004919, -0.0]),
    )
    np.testing.assert_allclose(
        np.array(geo1["pvt"].spherical.si.value.tolist()),
        np.array(
            [
                2.0943951023931953,
                0.0,
                42164169.623295024,
                7.292115855377073e-05,
                0.0,
                0.0,
            ]
        ),
        atol=1.0e-7,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        ell1["pvt"].cartesian["position"].si.value,
        np.array([3698345.45792049, -34232447.31322606, -0.0]),
    )
    np.testing.assert_allclose(
        ell1["pvt"].cartesian["velocity"].si.value,
        np.array([2148.20304004, -1494.36501206, 0.0]),
    )
    np.testing.assert_allclose(
        np.array(ell1["pvt"].spherical.si.value.tolist()),
        np.array(
            [
                4.82000783e00,
                0.00000000e00,
                3.44316454e07,
                5.73676739e-05,
                0.00000000e00,
                1.71646077e03,
            ]
        ),
    )
    np.testing.assert_allclose(
        ell2["pvt"].cartesian["position"].si.value, np.array([6538136.46, 0.0, 0.0])
    )
    np.testing.assert_allclose(
        ell2["pvt"].cartesian["velocity"].si.value,
        np.array([-0.0, 8695.15748257, 4721.08531441]),
    )
    np.testing.assert_allclose(
        np.array(ell2["pvt"].spherical.si.value.tolist()),
        np.array(
            [
                0.00000000e00,
                0.00000000e00,
                6.53813646e06,
                1.32991374e-03,
                7.22084243e-04,
                0.00000000e00,
            ]
        ),
    )
    np.testing.assert_allclose(
        vang1["pvt"].cartesian["position"].si.value,
        np.array([3313526.7287987, -12405644.53079198, -9013228.33893749]),
    )
    np.testing.assert_allclose(
        vang1["pvt"].cartesian["velocity"].si.value,
        np.array([4321.62378008, -676.43293734, -491.45729632]),
    )
    np.testing.assert_allclose(
        np.array(vang1["pvt"].spherical.si.value.tolist()),
        np.array(
            [
                4.973394318345154,
                -0.6120236334818134,
                15688140.76609011,
                0.00031156788681119144,
                3.91331269159631e-05,
                1730.0341520321017,
            ]
        ),
    )
    np.testing.assert_allclose(
        gps1["pvt"].cartesian["position"].si.value,
        np.array([-15843456.17405487, -2247776.5833332, 21200462.73723146]),
    )
    np.testing.assert_allclose(
        gps1["pvt"].cartesian["velocity"].si.value,
        np.array([1454.40855181, -3518.76365779, 713.82704166]),
    )
    np.testing.assert_allclose(
        np.array(gps1["pvt"].spherical.si.value.tolist()),
        np.array(
            [
                3.28252622e00,
                9.24230194e-01,
                2.65617624e07,
                2.30480399e-04,
                4.46083005e-05,
                1.11022302e-13,
            ]
        ),
        atol=1.0e-7,
        rtol=1.0e-8,
    )


# -----------------------------------------------------------------------
# Equinoctial: structural tests
# -----------------------------------------------------------------------


class TestEquinoctialStructure:
    def test_returns_elementset_t(self, leo1):
        est = _make_eq_from_pvt(leo1["pvt"])
        assert isinstance(est, ElementSetT)

    def test_has_t_attribute(self, leo1):
        est = _make_eq_from_pvt(leo1["pvt"])
        assert isinstance(est.time, Time)

    def test_els_is_quantity(self, leo1):
        est = _make_eq_from_pvt(leo1["pvt"])
        assert isinstance(est.elements, u.Quantity)

    def test_field_names_mean(self, leo1):
        """Round-trip via mean longitude should produce mean-longitude field names."""
        est = _make_eq_from_pvt(leo1["pvt"])  # default is mean
        assert set(equeltma_names) <= set(est.elements.dtype.names)

    def test_unpack(self, leo1):
        est = _make_eq_from_pvt(leo1["pvt"])
        els, t = est
        assert isinstance(els, u.Quantity)
        assert isinstance(t, Time)

    def test_getitem(self, leo1):
        est = _make_eq_from_pvt(leo1["pvt"])
        assert est[0] is est.elements
        assert est[1] is est.time

    def test_repr(self, leo1):
        est = _make_eq_from_pvt(leo1["pvt"])
        assert "ElementSetT" in repr(est)

    def test_equality(self, leo1):
        est1 = _make_eq_from_pvt(leo1["pvt"])
        est2 = _make_eq_from_pvt(leo1["pvt"])
        assert est1 == est2

    def test_inequality(self, leo1, leo2):
        eq_leo1 = _make_eq_from_pvt(leo1["pvt"])
        eq_leo2 = _make_eq_from_pvt(leo2["pvt"])
        assert eq_leo1 != eq_leo2


# -----------------------------------------------------------------------
# Equinoctial: predicate tests
# -----------------------------------------------------------------------


class TestIsequels:
    def test_true_with_epoch(self, leo1):
        est = _make_eq_from_pvt(leo1["pvt"])
        assert isequels(est, est=True)

    def test_true_els_only(self, leo1):
        est = _make_eq_from_pvt(leo1["pvt"])
        assert isequels(est.elements, est=False)

    def test_false_for_keplerian_est(self, leo1):
        assert not isequels(leo1["kep"])

    def test_false_for_plain_quantity(self):
        assert not isequels(1.0 * u.km, est=False)

    def test_false_for_circular_est(self, leo1):
        circ = _make_circ_from_pvt(leo1["pvt"])
        assert not isequels(circ)

    def test_iskepels_false_for_equinoctial(self, leo1):
        est = _make_eq_from_pvt(leo1["pvt"])
        assert not iskepels(est)


# -----------------------------------------------------------------------
# Equinoctial: numerical consistency
# -----------------------------------------------------------------------


class TestEquinoctialValues:
    def test_sma_matches_keplerian(self, leo1):
        """Equinoctial sma must equal Keplerian sma for the same orbit."""
        eq_sma = tell.elementval(leo1["pvt"].equinoctial(), "sma")
        kep_sma = tell.elementval(leo1["pvt"].kepler(), "sma")
        np.testing.assert_allclose(eq_sma.si.value, kep_sma.si.value, rtol=1e-10)

    def test_circular_orbit_ex_ey_near_zero(self, leo1):
        """For a near-circular orbit (leo1, altper=altapo=350km), ex and ey ≈ 0."""
        est = _make_eq_from_pvt(leo1["pvt"])
        np.testing.assert_allclose(est.elements["ex"].value, 0.0, atol=1e-6)
        np.testing.assert_allclose(est.elements["ey"].value, 0.0, atol=1e-6)

    def test_geo_hx_hy_near_zero(self, geo1):
        """For a zero-inclination GEO orbit, hx=tan(i/2)cos(Ω)≈0, hy≈0."""
        est = _make_eq_from_pvt(geo1["pvt"])
        np.testing.assert_allclose(est.elements["hx"].value, 0.0, atol=1e-8)
        np.testing.assert_allclose(est.elements["hy"].value, 0.0, atol=1e-8)

    def test_elementval_sma_from_equinoctial(self, gps1):
        """elementval dispatches correctly to _eqdict for an equinoctial ElementSetT."""
        est = _make_eq_from_pvt(gps1["pvt"])
        sma = tell.elementval(est, "sma")
        np.testing.assert_allclose(
            sma.to(u.km).value, tell.sma(2.0).to(u.km).value, rtol=1e-6
        )

    def test_elementval_list_from_equinoctial(self, leo2):
        """elementval with a list of element names works for equinoctial."""
        est = _make_eq_from_pvt(leo2["pvt"])
        vals = tell.elementval(est, ["sma", "ex", "ey", "hx", "hy", "ml"])
        assert len(vals) == 6
        assert all(isinstance(v, u.Quantity) for v in vals)

    def test_sma_multiple_orbits(self, all_orbits):
        """Equinoctial sma matches Keplerian sma across a range of orbit types."""
        for d in all_orbits:
            eq_sma = tell.elementval(_make_eq_from_pvt(d["pvt"]), "sma")
            kep_sma = tell.elementval(d["kep"], "sma")
            np.testing.assert_allclose(
                eq_sma.si.value,
                kep_sma.si.value,
                rtol=1e-9,
                err_msg=f"sma mismatch for {d}",
            )


# -----------------------------------------------------------------------
# Equinoctial: round-trip tests
# -----------------------------------------------------------------------


class TestEquinoctialRoundTrip:
    def _pvt_array(self, pvtobj):
        return np.concatenate(
            [
                pvtobj.cartesian["position"].si.value,
                pvtobj.cartesian["velocity"].si.value,
            ]
        )

    def test_pvt_to_equinoctial_to_pvt(self, leo1):
        """PVT → equinoctial ElementSetT → PVT should recover original."""
        eq_est = _make_eq_from_pvt(leo1["pvt"])
        recovered = eq_est.pvt()
        np.testing.assert_allclose(
            self._pvt_array(recovered), self._pvt_array(leo1["pvt"]), rtol=1e-9
        )

    def test_round_trip_elliptical(self, ell2):
        eq_est = _make_eq_from_pvt(ell2["pvt"])
        recovered = eq_est.pvt()
        np.testing.assert_allclose(
            self._pvt_array(recovered), self._pvt_array(ell2["pvt"]), rtol=1e-9
        )

    def test_round_trip_geo(self, geo1):
        eq_est = _make_eq_from_pvt(geo1["pvt"])
        recovered = eq_est.pvt()
        np.testing.assert_allclose(
            self._pvt_array(recovered), self._pvt_array(geo1["pvt"]), rtol=1e-9
        )


# -----------------------------------------------------------------------
# Circular: structural tests
# -----------------------------------------------------------------------


class TestCircularStructure:
    def test_returns_elementset_t(self, leo1):
        est = _make_circ_from_pvt(leo1["pvt"])
        assert isinstance(est, ElementSetT)

    def test_has_t_attribute(self, leo1):
        est = _make_circ_from_pvt(leo1["pvt"])
        assert isinstance(est.time, Time)

    def test_els_is_quantity(self, leo1):
        est = _make_circ_from_pvt(leo1["pvt"])
        assert isinstance(est.elements, u.Quantity)

    def test_field_names_mean(self, leo1):
        est = _make_circ_from_pvt(leo1["pvt"])
        assert set(circeltma_names) <= set(est.elements.dtype.names)

    def test_unpack(self, leo1):
        est = _make_circ_from_pvt(leo1["pvt"])
        els, t = est
        assert isinstance(els, u.Quantity)
        assert isinstance(t, Time)

    def test_repr(self, leo1):
        est = _make_circ_from_pvt(leo1["pvt"])
        assert "ElementSetT" in repr(est)

    def test_equality(self, leo1):
        est1 = _make_circ_from_pvt(leo1["pvt"])
        est2 = _make_circ_from_pvt(leo1["pvt"])
        assert est1 == est2

    def test_inequality(self, leo1, leo2):
        c1 = _make_circ_from_pvt(leo1["pvt"])
        c2 = _make_circ_from_pvt(leo2["pvt"])
        assert c1 != c2


# -----------------------------------------------------------------------
# Circular: predicate tests
# -----------------------------------------------------------------------


class TestIscircels:
    def test_true_with_epoch(self, leo1):
        est = _make_circ_from_pvt(leo1["pvt"])
        assert iscircels(est, est=True)

    def test_true_els_only(self, leo1):
        est = _make_circ_from_pvt(leo1["pvt"])
        assert iscircels(est.elements, est=False)

    def test_false_for_keplerian_est(self, leo1):
        assert not iscircels(leo1["kep"])

    def test_false_for_plain_quantity(self):
        assert not iscircels(1.0 * u.km, est=False)

    def test_false_for_equinoctial_est(self, leo1):
        eq = _make_eq_from_pvt(leo1["pvt"])
        assert not iscircels(eq)

    def test_iskepels_false_for_circular(self, leo1):
        est = _make_circ_from_pvt(leo1["pvt"])
        assert not iskepels(est)


# -----------------------------------------------------------------------
# Circular: numerical consistency
# -----------------------------------------------------------------------


class TestCircularValues:
    def test_sma_matches_keplerian(self, leo1):
        circ_sma = tell.elementval(_make_circ_from_pvt(leo1["pvt"]), "sma")
        kep_sma = tell.elementval(leo1["kep"], "sma")
        np.testing.assert_allclose(circ_sma.si.value, kep_sma.si.value, rtol=1e-10)

    def test_inc_matches_keplerian(self, leo2):
        circ_inc = tell.elementval(_make_circ_from_pvt(leo2["pvt"]), "inc")
        kep_inc = tell.elementval(leo2["kep"], "inc")
        np.testing.assert_allclose(circ_inc.si.value, kep_inc.si.value, rtol=1e-10)

    def test_raan_matches_keplerian(self, leo2):
        circ_raan = tell.elementval(_make_circ_from_pvt(leo2["pvt"]), "raan")
        kep_raan = tell.elementval(leo2["kep"], "raan")
        np.testing.assert_allclose(circ_raan.si.value, kep_raan.si.value, rtol=1e-10)

    def test_circular_orbit_cex_cey_near_zero(self, leo1):
        """For a near-circular orbit, cex and cey ≈ 0."""
        est = _make_circ_from_pvt(leo1["pvt"])
        np.testing.assert_allclose(est.elements["cex"].value, 0.0, atol=1e-6)
        np.testing.assert_allclose(est.elements["cey"].value, 0.0, atol=1e-6)

    def test_elementval_list_from_circular(self, leo2):
        est = _make_circ_from_pvt(leo2["pvt"])
        vals = tell.elementval(est, ["sma", "cex", "cey", "inc", "raan", "mla"])
        assert len(vals) == 6
        assert all(isinstance(v, u.Quantity) for v in vals)

    def test_sma_multiple_orbits(self, all_orbits):
        for d in all_orbits:
            circ_sma = tell.elementval(_make_circ_from_pvt(d["pvt"]), "sma")
            kep_sma = tell.elementval(d["kep"], "sma")
            np.testing.assert_allclose(
                circ_sma.si.value,
                kep_sma.si.value,
                rtol=1e-9,
                err_msg=f"sma mismatch for {d}",
            )


# -----------------------------------------------------------------------
# Circular: round-trip tests
# -----------------------------------------------------------------------


class TestCircularRoundTrip:
    def _pvt_array(self, pvtobj):
        return np.concatenate(
            [
                pvtobj.cartesian["position"].si.value,
                pvtobj.cartesian["velocity"].si.value,
            ]
        )

    def test_pvt_to_circular_to_pvt(self, leo1):
        circ_est = _make_circ_from_pvt(leo1["pvt"])
        recovered = circ_est.pvt()
        np.testing.assert_allclose(
            self._pvt_array(recovered), self._pvt_array(leo1["pvt"]), rtol=1e-9
        )

    def test_round_trip_elliptical(self, ell2):
        circ_est = _make_circ_from_pvt(ell2["pvt"])
        recovered = circ_est.pvt()
        np.testing.assert_allclose(
            self._pvt_array(recovered), self._pvt_array(ell2["pvt"]), rtol=1e-9
        )

    def test_round_trip_gps(self, gps1):
        circ_est = _make_circ_from_pvt(gps1["pvt"])
        recovered = circ_est.pvt()
        np.testing.assert_allclose(
            self._pvt_array(recovered), self._pvt_array(gps1["pvt"]), rtol=1e-9
        )


# -----------------------------------------------------------------------
# Cross-type predicate exclusivity
# -----------------------------------------------------------------------


class TestPredicateExclusivity:
    """Each is*els predicate must be True for exactly one element type."""

    def test_keplerian_only(self, leo1):
        est = leo1["kep"]
        assert iskepels(est)
        assert not isequels(est)
        assert not iscircels(est)

    def test_equinoctial_only(self, leo1):
        est = _make_eq_from_pvt(leo1["pvt"])
        assert not iskepels(est)
        assert isequels(est)
        assert not iscircels(est)

    def test_circular_only(self, leo1):
        est = _make_circ_from_pvt(leo1["pvt"])
        assert not iskepels(est)
        assert not isequels(est)
        assert iscircels(est)
