import numpy as np
import pytest
import astropy.units as u

import tellurion as tell


pytestmark = pytest.mark.requires_orekit_data


EARTH_EME2000 = tell.FrameDescriptor("Earth", "EME2000")
EARTH_GCRF = tell.FrameDescriptor("Earth", "GCRF")
SSB_ICRF = tell.FrameDescriptor("Solar System Barycenter", "ICRF")
MOON_ICRF = tell.FrameDescriptor("Moon", "ICRF")
MOON_FIXED = tell.FrameDescriptor("Moon", "IAU_MOON", tell.FrameKind.BODY_FIXED)
MOON_EQUATOR = tell.FrameDescriptor("Moon", "OREKIT_MOON_EQUATOR", tell.FrameKind.CUSTOM)


def test_resolve_supported_inertial_frames():
    assert tell.resolve_orekit_frame(EARTH_EME2000).getName() == "EME2000"
    assert tell.resolve_orekit_frame(EARTH_GCRF).getName() == "GCRF"
    assert tell.resolve_orekit_frame(SSB_ICRF).getName() == "ICRF"
    assert tell.resolve_orekit_frame(MOON_ICRF).getName() == "Moon/ICRF"
    assert tell.resolve_orekit_frame(MOON_FIXED).getName() == "Moon/rotating"
    assert tell.resolve_orekit_frame(MOON_EQUATOR).getName() == "Moon/inertial"
    assert tell.resolve_orekit_frame(
        tell.FrameDescriptor("Moon", "ICRF/Earth-equator")
    ).equals(tell.resolve_orekit_frame(MOON_ICRF))
    assert tell.resolve_orekit_frame(
        tell.FrameDescriptor("earth", "J2000")
    ).getName() == "EME2000"
    assert tell.resolve_orekit_frame(
        tell.FrameDescriptor("SSB", "ICRF")
    ).getName() == "ICRF"


@pytest.mark.parametrize(
    "descriptor",
    [
        tell.FrameDescriptor("Earth", "ICRF"),
        tell.FrameDescriptor("Moon", "GCRF"),
        tell.FrameDescriptor("Moon", "EME2000"),
        tell.FrameDescriptor("Moon", "IAU_MOON"),
        tell.FrameDescriptor("Moon", "OREKIT_MOON_EQUATOR"),
        tell.FrameDescriptor("Moon", "ICRF", tell.FrameKind.BODY_FIXED),
        tell.FrameDescriptor(
            "Earth", "ITRF", tell.FrameKind.BODY_FIXED
        ),
    ],
)
def test_reject_unsupported_frame_descriptors(descriptor):
    with pytest.raises(ValueError, match="Unsupported|not supported"):
        tell.resolve_orekit_frame(descriptor)


def test_transform_pvt_round_trip_scalar():
    state = tell.pvtcart(
        [7000.0, -1200.0, 500.0, 1.0, 7.0, -0.5],
        tell.abstime("2025-01-01T00:00:00"),
        frame=EARTH_EME2000,
    )

    barycentric = tell.transform_pvt(state, SSB_ICRF)
    restored = tell.transform_pvt(barycentric, EARTH_EME2000)

    assert barycentric.frame == SSB_ICRF
    assert np.linalg.norm(barycentric.position_vector.to_value(u.m)) > 1e10
    np.testing.assert_allclose(
        restored.position_vector.to_value(u.m),
        state.position_vector.to_value(u.m),
        rtol=0.0,
        atol=1e-2,
    )
    np.testing.assert_allclose(
        restored.velocity_vector.to_value(u.m / u.s),
        state.velocity_vector.to_value(u.m / u.s),
        rtol=0.0,
        atol=1e-5,
    )


def test_gcrf_transforms_translate_origin_and_rotate_eme2000():
    from org.orekit.bodies import CelestialBodyFactory
    from org.orekit.frames import FramesFactory
    from tellurion.ork import convert

    state = tell.pvtcart(
        [7000.0, -1200.0, 500.0, 1.0, 7.0, -0.5],
        tell.abstime("2025-01-01T00:00:00"),
        frame=EARTH_GCRF,
    )
    bary = tell.transform_pvt(state, SSB_ICRF)
    earth = CelestialBodyFactory.getEarth().getPVCoordinates(
        convert._abstime_to_okad(state.time), FramesFactory.getICRF()
    )
    expected_pos = np.array([earth.getPosition().getX(), earth.getPosition().getY(),
                             earth.getPosition().getZ()])
    expected_vel = np.array([earth.getVelocity().getX(), earth.getVelocity().getY(),
                             earth.getVelocity().getZ()])
    np.testing.assert_allclose(
        bary.position_vector.to_value(u.m),
        expected_pos + state.position_vector.to_value(u.m), rtol=0, atol=1e-3
    )
    np.testing.assert_allclose(
        bary.velocity_vector.to_value(u.m / u.s),
        expected_vel + state.velocity_vector.to_value(u.m / u.s), rtol=0, atol=1e-8
    )
    restored = tell.transform_pvt(bary, EARTH_GCRF)
    assert restored.frame == EARTH_GCRF
    np.testing.assert_allclose(
        restored.position_vector.to_value(u.m),
        state.position_vector.to_value(u.m), rtol=0, atol=1e-3
    )
    np.testing.assert_allclose(
        restored.velocity_vector.to_value(u.m / u.s),
        state.velocity_vector.to_value(u.m / u.s), rtol=0, atol=1e-8
    )
    eme = tell.transform_pvt(state, EARTH_EME2000)
    assert np.linalg.norm(
        eme.position_vector.to_value(u.m) - state.position_vector.to_value(u.m)
    ) > 0.01


def test_transform_pvt_round_trip_series():
    times = tell.abstime(
        ["2025-01-01T00:00:00", "2025-01-01T00:10:00"]
    )
    states = np.array(
        [
            [7000.0, -1200.0, 500.0, 1.0, 7.0, -0.5],
            [7010.0, -1150.0, 470.0, 0.9, 7.1, -0.4],
        ]
    )
    pvt = tell.pvtcart(states, times, frame=EARTH_EME2000)

    restored = tell.transform_pvt(
        tell.transform_pvt(pvt, SSB_ICRF), EARTH_EME2000
    )

    assert len(restored) == len(pvt)
    assert np.all(restored.time == pvt.time)
    np.testing.assert_allclose(
        restored.position_vector.to_value(u.m),
        pvt.position_vector.to_value(u.m),
        rtol=0.0,
        atol=1e-2,
    )
    np.testing.assert_allclose(
        restored.velocity_vector.to_value(u.m / u.s),
        pvt.velocity_vector.to_value(u.m / u.s),
        rtol=0.0,
        atol=1e-5,
    )


def test_transform_requires_frame_and_epoch():
    pvt = tell.pvtcart(
        [7000.0, 0.0, 0.0, 0.0, 7.5, 0.0],
        tell.abstime("2025-01-01T00:00:00"),
    )
    with pytest.raises(ValueError, match="frame descriptor"):
        tell.transform_pvt(pvt, SSB_ICRF)

    no_epoch = tell.pvtcart(
        [7000.0, 0.0, 0.0, 0.0, 7.5, 0.0],
        None,
        frame=EARTH_EME2000,
    )
    with pytest.raises(ValueError, match="epoch"):
        tell.transform_pvt(no_epoch, SSB_ICRF)


@pytest.mark.parametrize("epoch", ["2025-01-01", "2026-04-02"])
def test_moon_icrf_origin_and_velocity(epoch):
    from org.orekit.bodies import CelestialBodyFactory
    from org.orekit.frames import FramesFactory
    from tellurion.ork import convert

    state = tell.pvtcart([2000, -100, 500, 0.2, 1.5, -0.1],
                         tell.abstime(epoch), frame=MOON_ICRF)
    bary = tell.transform_pvt(state, SSB_ICRF)
    moon = CelestialBodyFactory.getMoon().getPVCoordinates(
        convert._abstime_to_okad(state.time), FramesFactory.getICRF()
    )
    moon_pos = np.array([moon.getPosition().getX(), moon.getPosition().getY(),
                         moon.getPosition().getZ()])
    moon_vel = np.array([moon.getVelocity().getX(), moon.getVelocity().getY(),
                         moon.getVelocity().getZ()])
    np.testing.assert_allclose(bary.position_vector.to_value(u.m),
                               moon_pos + state.position_vector.to_value(u.m),
                               rtol=0, atol=1e-3)
    np.testing.assert_allclose(bary.velocity_vector.to_value(u.m / u.s),
                               moon_vel + state.velocity_vector.to_value(u.m / u.s),
                               rtol=0, atol=1e-8)


@pytest.mark.parametrize("target", [SSB_ICRF, EARTH_EME2000, EARTH_GCRF,
                                    MOON_FIXED, MOON_EQUATOR])
def test_moon_transform_series_roundtrip(target):
    times = tell.abstime(["2025-01-01T00:00:00", "2025-01-02T00:00:00"])
    pvt = tell.pvtcart([[2000, 100, -500, 0.1, 1.6, -0.2],
                        [1900, -200, 300, -0.2, 1.5, 0.1]],
                       times, frame=MOON_ICRF)
    restored = tell.transform_pvt(tell.transform_pvt(pvt, target), MOON_ICRF)
    assert restored.frame == MOON_ICRF
    assert np.all(restored.time == pvt.time)
    np.testing.assert_allclose(restored.position_vector.to_value(u.m),
                               pvt.position_vector.to_value(u.m), rtol=0, atol=1e-2)
    np.testing.assert_allclose(restored.velocity_vector.to_value(u.m / u.s),
                               pvt.velocity_vector.to_value(u.m / u.s), rtol=0, atol=1e-5)


def test_moon_fixed_transport_velocity():
    fixed = tell.pvtcart([1737.4, 0, 0, 0, 0, 0], tell.abstime("2025-01-01"),
                         frame=MOON_FIXED)
    inertial = tell.transform_pvt(fixed, MOON_ICRF)
    velocity = np.linalg.norm(inertial.velocity_vector.to_value(u.m / u.s))
    assert 4 < velocity < 5


def test_moon_equator_axes_and_rotation():
    from org.hipparchus.geometry.euclidean.threed import Vector3D
    from org.orekit.bodies import CelestialBodyFactory
    from org.orekit.frames import FramesFactory
    from tellurion.ork import convert

    moon = CelestialBodyFactory.getMoon()
    equator = tell.resolve_orekit_frame(MOON_EQUATOR)
    icrf = FramesFactory.getICRF()
    directions = []
    for epoch in ("2025-01-01", "2026-01-01"):
        date = convert._abstime_to_okad(tell.abstime(epoch))
        transform = equator.getTransformTo(icrf, date)
        pole = moon.getBodyOrientedFrame().getTransformTo(icrf, date).getRotation().applyTo(
            Vector3D.PLUS_K
        )
        node = Vector3D.crossProduct(Vector3D.PLUS_K, pole).normalize()
        x_axis = transform.getRotation().applyTo(Vector3D.PLUS_I)
        z_axis = transform.getRotation().applyTo(Vector3D.PLUS_K)
        assert Vector3D.distance(x_axis, node) < 1e-12
        assert Vector3D.distance(z_axis, pole) < 1e-12
        assert transform.getRotationRate().getNorm() > 0
        directions.append(x_axis)
    assert Vector3D.distance(*directions) > 0.001


def test_moon_icrf_field_date_and_lunar_orbit_mu():
    from org.hipparchus.util import Binary64Field
    from org.orekit.bodies import CelestialBodyFactory
    from org.orekit.time import FieldAbsoluteDate
    from tellurion.ork import convert
    from tellurion.ork.prop import _moon_cartorb

    state = tell.pvtcart([2000, 0, 0, 0, 1.6, 0], tell.abstime("2025-01-01"),
                         frame=MOON_ICRF)
    moon_frame = tell.resolve_orekit_frame(MOON_ICRF)
    date = convert._abstime_to_okad(state.time)
    field_date = FieldAbsoluteDate(Binary64Field.getInstance(), date)
    transform = moon_frame.getTransformTo(tell.resolve_orekit_frame(SSB_ICRF), date)
    field = moon_frame.getTransformTo(tell.resolve_orekit_frame(SSB_ICRF), field_date)
    assert field.getTranslation().getX().getReal() == pytest.approx(
        transform.getTranslation().getX(), abs=1e-3
    )

    class Gravity:
        def getMu(self):
            return 4.9e12

    assert _moon_cartorb(state).getMu() == CelestialBodyFactory.getMoon().getGM()
    assert _moon_cartorb(state, Gravity()).getMu() == 4.9e12
    with pytest.raises(ValueError, match="frame does not match"):
        _moon_cartorb(tell.transform_pvt(state, MOON_FIXED))


def test_earth_orbit_helpers_reject_moon_frame():
    state = tell.pvtcart([2000, 0, 0, 0, 1.6, 0], tell.abstime("2025-01-01"),
                         frame=MOON_ICRF)
    for action in (lambda: tell.prepare(state, 1 * u.min),
                   lambda: tell.propagate(state, 1 * u.min),
                   state.kepler, state.circular, state.equinoctial,
                   lambda: tell.ntw(state, state)):
        with pytest.raises(ValueError, match="frame does not match"):
            action()
