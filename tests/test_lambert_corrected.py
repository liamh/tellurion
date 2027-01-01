"""Lambert transfers corrected for all the forces (#337)."""

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell

START = tell.abstime("2027-01-01T00:00:00")
GRAVITY = tell.setgravity(8, 8)
DRAG = tell.dragforce(GRAVITY, dragcoef=2.2, dragarea=20 * u.m**2)
SUN_MOON = tell.ForceEnvironment(8, 8, third_bodies=("Sun", "Moon"))
TARGET = [0, 8000, 1000]


def point(xyz, minutes=0.0, frame=None):
    return tell.pvtcart(xyz * u.km, START + minutes * u.min, frame=frame)


def transfer(minutes, forceenv=GRAVITY, xyz=TARGET, **options):
    departure, arrival = point([7000, 0, 0]), point(xyz, minutes)
    return arrival, tell.lambert(departure, arrival, forceenv=forceenv, **options)


def distance(one, other):
    return np.linalg.norm((one.position_vector - other.position_vector).to_value(u.m))


def flown(state, minutes, forceenv):
    """Where the spacecraft gets to, also if that is below the ground."""
    return tell.propagate(
        state,
        minutes * u.min,
        propagator="numerical",
        forceenv=forceenv,
        events={"reentry": None},
        output="pvt",
    ).final_state


@pytest.mark.parametrize(
    "forceenv", [GRAVITY, DRAG, SUN_MOON], ids=["gravity", "drag", "Sun and Moon"]
)
def test_arrives_with_the_forces(forceenv):
    arrival, (leave, arrive) = transfer(300, forceenv, n_rev=2, corrected=True)
    _, (two_body, _) = transfer(300, forceenv, n_rev=2)
    assert distance(flown(two_body, 300, forceenv), arrival) > 1e5
    there = flown(leave, 300, forceenv)
    assert distance(there, arrival) < 0.01
    assert distance(arrive, arrival) < 1e-3
    np.testing.assert_allclose(
        arrive.velocity_vector.to_value(u.m / u.s),
        there.velocity_vector.to_value(u.m / u.s),
        atol=1e-5,
    )
    assert distance(leave, point([7000, 0, 0])) < 1e-6


def test_forces_change_the_correction():
    velocities = [
        transfer(300, env, n_rev=2, corrected=True)[1][0].velocity_vector.to_value(
            u.m / u.s
        )
        for env in (GRAVITY, DRAG, SUN_MOON)
    ]
    for other in velocities[1:]:
        assert np.linalg.norm(other - velocities[0]) > 1e-5


@pytest.mark.parametrize(
    "minutes, options",
    [(30, {}), (100, {"shortway": False}), (300, {"shortway": False, "n_rev": 2})],
)
def test_ways_round(minutes, options):
    arrival, (leave, _) = transfer(minutes, corrected=True, **options)
    _, (two_body, _) = transfer(minutes, **options)
    assert distance(flown(leave, minutes, GRAVITY), arrival) < 0.01
    # The same way round as the two-body solution
    assert leave.velocity_vector[1] * two_body.velocity_vector[1] > 0


def test_two_body_gravity_needs_no_correction():
    env = tell.setgravity(0, 0)
    _, plain = transfer(30, env)
    _, corrected = transfer(30, env, corrected=True)
    for one, other in zip(plain, corrected, strict=True):
        assert distance(one, other) < 1e-3
        np.testing.assert_allclose(
            one.velocity_vector.to_value(u.m / u.s),
            other.velocity_vector.to_value(u.m / u.s),
            atol=1e-5,
        )


def test_default_is_the_two_body_solution():
    _, default = transfer(30)
    _, plain = transfer(30, corrected=False)
    _, central = transfer(30, tell.setgravity(0, 0))
    for other in (plain, central):
        np.testing.assert_array_equal(
            default.velocity_vector.value, other.velocity_vector.value
        )


@pytest.mark.parametrize("axes", ["GCRF", "TEME", "TOD"])
def test_other_frames(axes):
    """The same transfer, whichever inertial axes the positions are in."""
    eme2000 = tell.FrameDescriptor("Earth", "EME2000")
    frame = tell.FrameDescriptor("Earth", axes)
    departure = point([7000, 0, 0], frame=eme2000)
    arrival = point(TARGET, 30, frame=eme2000)
    leave, _ = tell.lambert(departure, arrival, forceenv=GRAVITY, corrected=True)
    moved = tell.lambert(
        departure.transform_to(frame), arrival, forceenv=GRAVITY, corrected=True
    )
    assert moved.frame == frame
    back = moved[0].transform_to(eme2000)
    assert distance(back, leave) < 1e-3
    np.testing.assert_allclose(
        back.velocity_vector.to_value(u.m / u.s),
        leave.velocity_vector.to_value(u.m / u.s),
        atol=1e-3,
    )
    assert distance(moved[1].transform_to(eme2000), arrival) < 1e-3


def test_burn_reaches_the_target():
    arrival, (leave, _) = transfer(30, corrected=True)
    orbit = tell.pvtcart(([7000, 0, 0] * u.km, [0, 7.546, 0] * u.km / u.s), START)
    burn = tell.Maneuver(
        at=0 * u.s, dv=leave.velocity_vector - orbit.velocity_vector, frame="inertial"
    )
    final = tell.propagate(
        orbit,
        30 * u.min,
        propagator="numerical",
        forceenv=GRAVITY,
        maneuvers=[burn],
        output="pvt",
    ).final_state
    assert distance(final, arrival) < 0.01


def test_remaining_miss_is_reported(monkeypatch):
    from tellurion.ork import iod

    monkeypatch.setattr(iod, "_MAX_CORRECTIONS", 1)
    with pytest.raises(ValueError, match=r"still misses p2 by [\d.]+ km"):
        transfer(300, n_rev=2, corrected=True)


def test_failed_propagation_is_explained():
    with pytest.raises(ValueError, match="couldn't correct the transfer"):
        transfer(3000, n_rev=20, corrected=True)


@pytest.mark.parametrize(
    "forceenv, match",
    [
        (tell.ForceEnvironment(None, None), "gravity field"),
        (
            tell.ForceEnvironment(point_mass_bodies=("Sun", "Earth", "Moon")),
            "third_bodies",
        ),
    ],
)
def test_forces_it_cannot_use(forceenv, match):
    with pytest.raises(ValueError, match=match):
        transfer(30, forceenv, corrected=True)
