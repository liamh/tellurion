"""An initial orbit from angles, by Gauss's method (#266)."""

import warnings

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell
from tellurion import od

pytestmark = pytest.mark.requires_orekit_data

MAUI = tell.Station(tell.lla(20.7 * u.deg, -156.3 * u.deg, 3 * u.km), "Maui")
DIEGO = tell.Station(tell.lla(-7.3 * u.deg, 72.4 * u.deg, 0 * u.km), "Diego Garcia")
UK = tell.Station(tell.lla(52 * u.deg, 0 * u.deg, 0 * u.km), "UK")
PERFECT = {"angles": 1e-6 * u.arcsec}


def _true(orbit, state):
    return tell.propagate(orbit, state.time, output="pvt").pvt()


def _error(orbit, state):
    difference = state.position_vector - _true(orbit, state).position_vector
    return np.linalg.norm(difference).to(u.km)


@pytest.fixture(scope="module")
def leo2_pass():
    return od.simulate(
        tell.sample_orbit("leo2"), MAUI, 20 * u.min, step=15 * u.s, sigma=PERFECT
    )


def _around(measurements, spacing):
    middle = len(measurements) // 2
    return measurements[[middle - spacing, middle, middle + spacing]]


@pytest.mark.parametrize(
    "name, span, position, velocity",
    [
        pytest.param(
            "leo1", 2 * u.min, 2 * u.km, 20 * u.m / u.s, marks=pytest.mark.slow
        ),
        ("leo2", 2 * u.min, 2 * u.km, 20 * u.m / u.s),
        ("leo3", 2 * u.min, 2 * u.km, 20 * u.m / u.s),
        ("vang1", 5 * u.min, 20 * u.km, 20 * u.m / u.s),
        ("gps1", 20 * u.min, 50 * u.km, 20 * u.m / u.s),
        ("geo1", 60 * u.min, 200 * u.km, 20 * u.m / u.s),
    ],
)
def test_perfect_angles_over_a_short_arc_give_the_orbit(name, span, position, velocity):
    orbit = tell.sample_orbit(name)
    tracking = od.simulate(
        orbit, [MAUI, DIEGO, UK], 24 * u.hour, step=span / 8, sigma=PERFECT
    )
    longest = max(tracking.passes(), key=len)
    state = od.gauss(_around(longest, 4))
    assert isinstance(state, tell.PositionVelocityT)
    assert state.isscalar
    assert _error(orbit, state) < position
    change = state.velocity_vector - _true(orbit, state).velocity_vector
    assert np.linalg.norm(change) < velocity


def test_error_grows_as_the_square_of_the_spacing(leo2_pass):
    """The method's own error, as its series approximation predicts."""
    orbit = tell.sample_orbit("leo2")
    errors = [_error(orbit, od.gauss(_around(leo2_pass, n))).value for n in (2, 4, 8)]
    np.testing.assert_allclose(np.divide(errors[1:], errors[:-1]), 4, rtol=0.15)


def test_the_state_can_be_used(leo2_pass):
    state = od.gauss(leo2_pass)
    assert state.frame == tell.FrameDescriptor("Earth", "EME2000")
    result = tell.propagate(state, 10 * u.min, output="pvt")
    assert len(np.atleast_1d(result.pvt().time)) == 1


def test_first_last_and_middle_in_time_are_used(leo2_pass):
    # Without some sightings after the first, the middle by count is not the
    # middle by time
    uneven = leo2_pass[[0, *range(8, len(leo2_pass))]]
    elapsed = (uneven.time - uneven.time[0]).to_value(u.s)
    middle = int(np.argmin(np.abs(elapsed - elapsed[-1] / 2)))
    assert middle != len(uneven) // 2
    state = od.gauss(uneven)
    chosen = od.gauss(uneven[[0, middle, len(uneven) - 1]])
    assert abs((state.time - uneven.time[middle]).to(u.us)) < 1 * u.us
    assert np.all(state.position_vector == chosen.position_vector)


def test_sightings_without_angles_are_passed_over(leo2_pass):
    doppler = od.Measurements(
        leo2_pass.time[:3] - 1 * u.s, MAUI, rangerate=1 * u.km / u.s
    )
    assert np.all(
        od.gauss(doppler + leo2_pass).position_vector
        == od.gauss(leo2_pass).position_vector
    )


def test_three_sightings_may_be_from_different_stations():
    orbit = tell.sample_orbit("leo2")
    stations = [
        MAUI,
        tell.Station(tell.lla(22.1 * u.deg, -159.7 * u.deg, 1 * u.km), "Kauai"),
        tell.Station(tell.lla(19.5 * u.deg, -155.6 * u.deg, 3 * u.km), "Mauna Loa"),
    ]
    tracking = od.simulate(orbit, stations, 20 * u.min, step=1 * u.min, sigma=PERFECT)
    peak = tracking.time[len(tracking) // 2]
    rows = [
        np.flatnonzero(
            (tracking.station == station.name)
            & (np.abs((tracking.time - peak - minutes * u.min).to_value(u.s)) < 1)
        )[0]
        for station, minutes in zip(stations, (-1, 0, 1), strict=True)
    ]
    mixed = tracking[rows]
    assert len(mixed.stations) == 3
    assert _error(orbit, od.gauss(mixed)) < 5 * u.km


def test_too_few_or_unsuitable_sightings(leo2_pass):
    with pytest.raises(ValueError, match="three sightings with angles, not 2"):
        od.gauss(leo2_pass[:2])
    ranging = od.Measurements(leo2_pass.time, MAUI, range=1000 * u.km)
    with pytest.raises(ValueError, match="needs azimuth and elevation"):
        od.gauss(ranging)
    with pytest.raises(ValueError, match="three different times"):
        od.gauss(leo2_pass[[0, 1, 1]])
    with pytest.raises(TypeError, match=r"od\.Measurements"):
        od.gauss(leo2_pass.obs)
    several = od.simulate(tell.sample_orbit("leo2"), MAUI, 6 * u.hour, sigma=PERFECT)
    with pytest.raises(ValueError, match="sightings from one pass"):
        od.gauss(several)


def test_directions_that_no_orbit_fits():
    """A direction that hardly moves, then jumps, is not an orbit's."""
    times = tell.abstime("2026-01-01T00:00:00") + [0, 1, 2] * u.min
    jump = od.Measurements(
        times, MAUI, azim=[10, 10.001, 190] * u.deg, elev=[80, 80, 20] * u.deg
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises((ValueError, UserWarning), match="farther apart"):
            od.gauss(jump)


def test_an_orbit_through_the_earth_warns_where_it_was_called():
    """Large errors over a short arc give an orbit that can't be right."""
    orbit = tell.sample_orbit("leo2")
    outcomes = {"warned": 0, "raised": 0, "neither": 0}
    for seed in range(12):
        tracking = od.simulate(
            orbit,
            MAUI,
            20 * u.min,
            step=15 * u.s,
            sigma={"angles": 1 * u.arcmin},
            seed=seed,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                state = od.gauss(_around(tracking, 1))
            except ValueError as exc:
                assert "no closed orbit" in str(exc)  # noqa: PT017
                outcomes["raised"] += 1
                continue
        below = tell.elementval(state, "altper") < 0 * u.km
        assert bool(caught) == bool(below)
        if caught:
            assert "below the Earth's surface" in str(caught[0].message)
            assert caught[0].filename == __file__
        outcomes["warned" if caught else "neither"] += 1
    assert all(outcomes.values()), outcomes
