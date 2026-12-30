"""Relative motion pairing, Lambert frames and frame coverage (#62)."""

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell
from tellurion.core.frame import FrameDescriptor, FrameKind
from tellurion.core.oem import _frame_kind

EME2000 = FrameDescriptor("Earth", "EME2000")
GCRF = FrameDescriptor("Earth", "GCRF")
ITRF = FrameDescriptor("Earth", "ITRF", FrameKind.BODY_FIXED)
MOON_ICRF = FrameDescriptor("Moon", "ICRF")


def _series(initial, seconds):
    generator = tell.prepare(initial, 1 * u.hour, propagator="keplerian", output="pvt")
    return tell.propagate(generator, seconds * u.s, include_init=False, output="pvt")


@pytest.fixture
def pair(leo1):
    reference = leo1["pvt"]
    offset = np.r_[np.array([1.0, -0.5, 0.2]), np.array([0.0, 1e-3, 0.0])]
    secondary = tell.pvtcart(
        np.r_[
            reference.position_vector.to_value(u.km),
            reference.velocity_vector.to_value(u.km / u.s),
        ]
        + offset,
        reference.time,
        frame=reference.frame,
    )
    return reference, secondary


# --- Relative motion --------------------------------------------------------


@pytest.mark.parametrize("function", [tell.ntw, tell.lvlh])
def test_relative_rejects_different_lengths(pair, function):
    reference, secondary = pair
    # The reviewer's case: 3 reference rows, 2 secondary rows at other times
    with pytest.raises(ValueError, match="paired one to one"):
        function(_series(secondary, [600, 1200]), _series(reference, [0, 60, 120]))


@pytest.mark.parametrize("function", [tell.ntw, tell.lvlh])
def test_relative_rejects_different_epochs(pair, function):
    reference, secondary = pair
    with pytest.raises(ValueError, match="epochs of state 2 differ by -1 s"):
        function(_series(secondary, [0, 60, 120]), _series(reference, [0, 60, 121]))


@pytest.mark.parametrize("function", [tell.ntw, tell.lvlh])
def test_relative_rejects_scalar_reference_with_series(pair, function):
    reference, secondary = pair
    with pytest.raises(ValueError, match="has 3 state\\(s\\) and the reference 1"):
        function(_series(secondary, [0, 60, 120]), reference)


@pytest.mark.parametrize(
    "forward, inverse", [(tell.ntw, tell.inv_ntw), (tell.lvlh, tell.inv_lvlh)]
)
def test_inverse_rejects_scalar_reference_with_series(pair, forward, inverse):
    reference, secondary = pair
    relative = forward(
        _series(secondary, [0, 60, 120]), _series(reference, [0, 60, 120])
    )
    with pytest.raises(ValueError, match="has 3 state\\(s\\) and the reference 1"):
        inverse(relative, reference)
    with pytest.raises(ValueError, match="epochs of state 0"):
        inverse(relative, _series(reference, [1, 60, 120]))


@pytest.mark.parametrize(
    "forward, inverse", [(tell.ntw, tell.inv_ntw), (tell.lvlh, tell.inv_lvlh)]
)
def test_relative_series_round_trip(pair, forward, inverse):
    reference, secondary = pair
    references = _series(reference, [0, 60, 120])
    secondaries = _series(secondary, [0, 60, 120])
    relative = forward(secondaries, references)
    assert len(relative) == 3
    back = inverse(relative, references)
    assert back.frame == EME2000
    np.testing.assert_allclose(
        back.position_vector.to_value(u.m),
        secondaries.position_vector.to_value(u.m),
        atol=1e-6,
    )


def test_relative_scalar_pair(pair):
    reference, secondary = pair
    relative = tell.ntw(secondary, reference)
    assert relative.isscalar
    back = tell.inv_ntw(relative, reference)
    assert back.isscalar
    np.testing.assert_allclose(
        back.position_vector.to_value(u.m),
        secondary.position_vector.to_value(u.m),
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "forward, inverse", [(tell.ntw, tell.inv_lvlh), (tell.lvlh, tell.inv_ntw)]
)
def test_inverse_rejects_other_local_axes(pair, forward, inverse):
    reference, secondary = pair
    # The reviewer's case: inv_lvlh(ntw(...)) was 130 m off with no error
    with pytest.raises(ValueError, match="axes, not"):
        inverse(forward(secondary, reference), reference)


@pytest.mark.parametrize("inverse", [tell.inv_ntw, tell.inv_lvlh])
def test_inverse_rejects_inertial_state(pair, inverse):
    reference, secondary = pair
    with pytest.raises(ValueError, match="EME2000 \\(inertial\\) axes"):
        inverse(secondary, reference)


# --- Lambert ----------------------------------------------------------------


@pytest.fixture
def transfer(leo1):
    initial = leo1["pvt"]
    final = tell.propagate(
        tell.prepare(initial, 30 * u.min, propagator="keplerian"),
        30 * u.min,
        include_init=False,
        output="pvt",
    )
    return initial, final


def test_lambert_returns_tagged_two_row_pvt(transfer):
    initial, final = transfer
    result = tell.lambert(initial.position, final.position)
    assert isinstance(result, tell.PositionVelocityT)
    assert len(result) == 2
    assert result.frame == EME2000
    first, second = result
    np.testing.assert_allclose(
        first.velocity_vector.to_value(u.m / u.s),
        initial.velocity_vector.to_value(u.m / u.s),
        atol=1e-6,
    )


def test_lambert_untagged_positions_use_environment_frame(transfer):
    initial, final = transfer
    p1, p2 = initial.position, final.position
    p1.frame = p2.frame = None
    result = tell.lambert(p1, p2)
    assert result.frame == EME2000


def test_lambert_solves_in_the_first_position_frame(transfer):
    initial, final = transfer
    initial_gcrf = tell.transform_state(initial, GCRF)
    final_gcrf = tell.transform_state(final, GCRF)
    for p2 in (final_gcrf.position, final.position):  # same frame, then mixed
        result = tell.lambert(initial_gcrf.position, p2)
        assert result.frame == GCRF
        np.testing.assert_allclose(
            result[0].velocity_vector.to_value(u.m / u.s),
            initial_gcrf.velocity_vector.to_value(u.m / u.s),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            result[1].position_vector.to_value(u.m),
            final_gcrf.position_vector.to_value(u.m),
            atol=1e-3,
        )


@pytest.mark.parametrize("which", ["p1", "p2"])
@pytest.mark.parametrize(
    "frame", [ITRF, MOON_ICRF, FrameDescriptor("Solar System Barycenter", "ICRF")]
)
def test_lambert_rejects_frames_that_are_not_earth_inertial(transfer, frame, which):
    initial, final = transfer
    p1, p2 = initial.position, final.position
    if which == "p1":
        p1 = tell.transform_state(initial, frame).position
    else:
        p2 = tell.transform_state(final, frame).position
    with pytest.raises(ValueError, match=f"{which} must be in an Earth-centered"):
        tell.lambert(p1, p2)


# --- Frames -----------------------------------------------------------------


def test_frame_kind_string_representation():
    assert str(FrameKind.INERTIAL) == "FrameKind.INERTIAL"


@pytest.mark.parametrize(
    "axes, version",
    [
        ("ITRF2000", "ITRF-2000"),
        ("ITRF-93", "ITRF-1993"),
        ("ITRF97", "ITRF-1997"),
        ("ITRF2014", "ITRF-2014"),
        ("itrf_2020", "ITRF-2020"),
    ],
)
def test_itrf_realizations_resolve(axes, version):
    # As oempvt tags an OEM REF_FRAME
    descriptor = FrameDescriptor("Earth", axes, _frame_kind(axes))
    assert descriptor.kind is FrameKind.BODY_FIXED
    frame = tell.resolve_orekit_frame(descriptor)
    assert str(frame.getName()).startswith(version)


def test_unknown_itrf_realization_is_rejected():
    with pytest.raises(ValueError, match="Unknown ITRF realization"):
        tell.resolve_orekit_frame(
            FrameDescriptor("Earth", "ITRF2099", FrameKind.BODY_FIXED)
        )


def test_geodetic_from_itrf_realization(leo1):
    state = tell.transform_state(leo1["pvt"], ITRF)
    expected = tell.earth_fixed_to_geodetic(state)
    realization = FrameDescriptor("Earth", "ITRF-93", FrameKind.BODY_FIXED)
    tagged = tell.pvtcart(
        np.r_[
            state.position_vector.to_value(u.km),
            state.velocity_vector.to_value(u.km / u.s),
        ],
        state.time,
        frame=realization,
    )
    result = tell.earth_fixed_to_geodetic(tagged)
    # Realizations differ by up to a few decimeters (13 cm here), not more
    difference = abs((result["altitude"] - expected["altitude"]).to_value(u.m))
    assert 0 < difference < 0.5
    assert abs((result["latitude"] - expected["latitude"]).to(u.arcsec).value) < 0.02


@pytest.mark.parametrize(
    "axes, orekit_name", [("TEME", "TEME"), ("TOD", "TOD"), ("MOD", "MOD")]
)
def test_teme_tod_mod_resolve_and_transform(leo1, axes, orekit_name):
    descriptor = FrameDescriptor("Earth", axes, _frame_kind(axes))
    assert descriptor.kind is FrameKind.INERTIAL
    frame = tell.resolve_orekit_frame(descriptor)
    assert str(frame.getName()).startswith(orekit_name)
    there = tell.transform_state(leo1["pvt"], descriptor)
    assert there.frame == descriptor
    # Not the same axes as EME2000, but the same origin
    rotation = np.linalg.norm(
        (there.position_vector - leo1["pvt"].position_vector).to_value(u.m)
    )
    assert 1 < rotation < 1e5
    back = tell.transform_state(there, EME2000)
    np.testing.assert_allclose(
        back.position_vector.to_value(u.m),
        leo1["pvt"].position_vector.to_value(u.m),
        atol=1e-6,
    )


def test_teme_matches_sgp4_output_frame():
    from org.orekit.frames import FramesFactory

    descriptor = FrameDescriptor("Earth", "TEME")
    assert tell.resolve_orekit_frame(descriptor).equals(FramesFactory.getTEME())


@pytest.mark.parametrize(
    "descriptor",
    [
        EME2000,
        GCRF,
        FrameDescriptor("Earth", "TEME"),
        FrameDescriptor("Earth", "TOD"),
        FrameDescriptor("Earth", "MOD"),
        ITRF,
        MOON_ICRF,
        FrameDescriptor("Solar System Barycenter", "ICRF"),
        FrameDescriptor("Earth", "ITRF2014", FrameKind.BODY_FIXED),
    ],
)
def test_describe_orekit_frame_round_trips(descriptor):
    from tellurion.ork.frame import describe_orekit_frame

    assert describe_orekit_frame(tell.resolve_orekit_frame(descriptor)) == descriptor


def test_conversion_tags_states_with_their_orekit_frame(leo1):
    from org.orekit.frames import FramesFactory
    from org.orekit.orbits import CartesianOrbit

    from tellurion.ork import convert

    coordinates = convert._tspvc(leo1["pvt"])
    assert convert._pvt(coordinates).frame is None
    orbit = CartesianOrbit(coordinates, FramesFactory.getGCRF(), 3.986004415e14)
    assert convert._pvt(orbit).frame == GCRF
    assert convert._pvt([orbit, orbit]).frame == GCRF
    assert convert._pvt(
        coordinates, frame=FramesFactory.getTEME()
    ).frame == FrameDescriptor("Earth", "TEME")
