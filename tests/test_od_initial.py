"""Initial orbits by the methods of Laplace, Gooding, Gibbs and Herrick-Gibbs (#42)."""

import warnings

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell
from tellurion import od, teach

pytestmark = pytest.mark.requires_orekit_data

MAUI = tell.Station(tell.lla(20.7 * u.deg, -156.3 * u.deg, 3 * u.km), "Maui")
DIEGO = tell.Station(tell.lla(-7.3 * u.deg, 72.4 * u.deg, 0 * u.km), "Diego Garcia")
PERFECT = {"angles": 1e-6 * u.arcsec, "range": 1 * u.mm}
T0 = tell.abstime("2026-01-01T00:00:00")
FROM_ANGLES = [od.gauss, od.laplace, od.gooding]
FROM_POSITIONS = [od.gibbs, od.herrick_gibbs]


def _errors(orbit, state):
    """Distance from the true position, and difference from the true velocity."""
    true = tell.propagate(orbit, state.time, output="pvt").pvt()
    return (
        np.linalg.norm(state.position_vector - true.position_vector).to(u.km),
        np.linalg.norm(state.velocity_vector - true.velocity_vector).to(u.m / u.s),
    )


def _track(name, **kwargs):
    options = {"step": 15 * u.s, "sigma": PERFECT} | kwargs
    duration = options.pop("duration", 20 * u.min)
    return od.simulate(tell.sample_orbit(name), MAUI, duration, **options)


@pytest.fixture(scope="module")
def leo2_pass():
    return _track("leo2")


@pytest.fixture(scope="module")
def geo1_track():
    return od.simulate(
        tell.sample_orbit("geo1"), DIEGO, 8 * u.hour, step=20 * u.min, sigma=PERFECT
    )


@pytest.fixture(scope="module")
def states():
    """True states of leo2 every half minute for an hour."""
    times = np.arange(0, 60.5, 0.5) * u.min
    return tell.propagate(tell.sample_orbit("leo2"), times, output="pvt").pvt()


# Published examples


def test_gibbs_textbook_example():
    """Vallado, Fundamentals of Astrodynamics and Applications, example 7-3."""
    positions = tell.pvtcart(
        [[0, 0, 6378.137], [0, -4464.696, -5102.509], [0, 5740.323, 3189.068]] * u.km,
        T0 + [0, 1, 2] * u.min,
    )
    with warnings.catch_warnings():
        # It starts on the surface, so rounding may put the perigee below
        warnings.simplefilter("ignore")
        state = od.gibbs(positions)
    np.testing.assert_allclose(
        state.velocity_vector.to_value(u.km / u.s), [0, 5.531148, -5.191806], atol=1e-5
    )


def test_herrick_gibbs_matches_its_formula():
    """The formula for the middle velocity, in Vallado's algorithm 55."""
    r = (
        np.array(
            [
                [3419.85564, 6019.82602, 2784.60022],
                [2935.91195, 6326.18324, 2660.59584],
                [2434.95202, 6597.38674, 2521.52311],
            ]
        )
        * u.km
    )
    t = [0, 76.48, 153.04] * u.s
    t21, t32, t31 = t[1] - t[0], t[2] - t[1], t[2] - t[0]
    gravity = tell.DEFAULT_EARTH_MU / (12 * np.linalg.norm(r, axis=1) ** 3)
    velocity = (
        -t32 * (1 / (t21 * t31) + gravity[0]) * r[0]
        + (t32 - t21) * (1 / (t21 * t32) + gravity[1]) * r[1]
        + t21 * (1 / (t32 * t31) + gravity[2]) * r[2]
    )
    state = od.herrick_gibbs(tell.pvtcart(r, T0 + t))
    np.testing.assert_allclose(
        state.velocity_vector.to_value(u.km / u.s),
        velocity.to_value(u.km / u.s),
        atol=1e-8,
    )


def test_right_ascension_and_declination_textbook_example():
    """Curtis, Orbital Mechanics for Engineering Students, example 5.11.

    It gives the station's sidereal time instead of its longitude. Its answer,
    after the improvement in example 5.12, is rounded from angles with few
    digits, and the Earth's rotation rate and gravity differ slightly.
    """
    longitude = 44.506 * u.deg - teach.siderealtime(T0).to(u.deg)
    station = tell.Station(tell.lla(40 * u.deg, longitude, 1 * u.km), "Site")
    sightings = od.Measurements(
        T0 + [0, 118.10, 237.58] * u.s,
        station,
        rtasc=[43.537, 54.420, 64.318] * u.deg,
        decl=[-8.7833, -12.074, -15.105] * u.deg,
        frame="TOD",
    )
    state = od.gooding(sightings).transform_to(tell.FrameDescriptor("Earth", "TOD"))
    np.testing.assert_allclose(
        state.position_vector.to_value(u.km), [5662.1, 6538.0, 3269.0], atol=3
    )
    np.testing.assert_allclose(
        state.velocity_vector.to_value(u.km / u.s),
        [-3.8856, 5.1214, -2.2433],
        atol=0.006,
    )


# Accuracy


def test_gooding_is_accurate_over_a_whole_pass(leo2_pass):
    """Only the light time, which it ignores, is left."""
    orbit = tell.sample_orbit("leo2")
    position, velocity = _errors(orbit, od.gooding(leo2_pass))
    assert position < 0.05 * u.km
    assert velocity < 0.5 * u.m / u.s
    assert _errors(orbit, od.gauss(leo2_pass))[0] > 100 * position


@pytest.mark.parametrize("name", ["leo1", "leo3", "vang1", "ell1", "gps1"])
def test_gooding_finds_different_orbits(name):
    orbit = tell.sample_orbit(name)
    tracking = od.simulate(
        orbit, [MAUI, DIEGO], 12 * u.hour, step=30 * u.s, sigma=PERFECT
    )
    longest = max(tracking.passes(), key=len)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _errors(orbit, od.gooding(longest))[0] < 1 * u.km


def test_gooding_works_where_gauss_gives_no_start():
    """Orekit's own first guess is from Gauss's method, which fails here."""
    orbit = tell.kepler(
        {
            "altper": 2000 * u.km,
            "ecc": 0.2,
            "inc": 40 * u.deg,
            "raan": 0 * u.deg,
            "argper": 0 * u.deg,
            "ta": 0 * u.deg,
        },
        T0,
    )
    tracking = od.simulate(
        orbit, [MAUI, DIEGO], 24 * u.hour, step=2 * u.min, sigma=PERFECT
    )
    failed = 0
    for one_pass in tracking.passes():
        if len(one_pass) < 20:
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                od.gauss(one_pass)
        except ValueError:
            failed += 1
            assert _errors(orbit, od.gooding(one_pass))[0] < 1 * u.km
    assert failed


def test_gooding_more_than_halfway_round():
    """Three sightings that cover more than half of a geosynchronous orbit."""
    orbit = tell.sample_orbit("geo1")
    tracking = od.simulate(orbit, DIEGO, 15 * u.hour, step=20 * u.min, sigma=PERFECT)
    assert _errors(orbit, od.gooding(tracking))[0] < 1 * u.km


def test_laplace_suits_slow_satellites(geo1_track, leo2_pass):
    orbit = tell.sample_orbit("geo1")
    near = od.laplace(geo1_track, spacing=1 * u.hour)
    far = od.laplace(geo1_track, spacing=2 * u.hour)
    assert _errors(orbit, near)[0] < 100 * u.km
    assert _errors(orbit, near)[0] < _errors(orbit, far)[0]
    # For a low satellite, Gauss's method does better
    low = tell.sample_orbit("leo2")
    chosen = leo2_pass
    laplace = _errors(low, od.laplace(chosen, spacing=1 * u.min))[0]
    gauss = _errors(low, od.gauss(chosen, spacing=1 * u.min))[0]
    assert laplace > 10 * gauss


def test_gibbs_is_exact_at_any_spacing(states):
    orbit = tell.sample_orbit("leo2")
    for spacing in (1, 10, 30) * u.min:
        position, velocity = _errors(orbit, od.gibbs(states, spacing=spacing))
        assert position < 1 * u.mm
        assert velocity < 1 * u.mm / u.s


def test_herrick_gibbs_gets_worse_farther_apart(states):
    orbit = tell.sample_orbit("leo2")
    errors = [
        _errors(orbit, od.herrick_gibbs(states, spacing=n * u.min))[1].value
        for n in (1, 2, 4)
    ]
    assert errors[0] < 0.1
    assert errors[0] < errors[1] < errors[2]


def test_herrick_gibbs_is_better_with_errors_close_together():
    orbit = tell.sample_orbit("leo2")
    noisy = {"angles": 20 * u.arcsec, "range": 10 * u.m}
    errors = {od.gibbs: [], od.herrick_gibbs: []}
    for seed in range(8):
        tracking = _track("leo2", sigma=noisy, seed=seed)
        for method, found in errors.items():
            state = method(tracking, spacing=15 * u.s)
            found.append(_errors(orbit, state)[1].value)
    assert np.median(errors[od.herrick_gibbs]) < np.median(errors[od.gibbs]) / 3


# What goes in and comes out


@pytest.mark.parametrize("method", FROM_ANGLES + FROM_POSITIONS)
def test_result_is_the_state_at_the_middle(method, leo2_pass):
    state = method(leo2_pass, spacing=1 * u.min)
    assert isinstance(state, tell.PositionVelocityT)
    assert state.isscalar
    assert state.frame == tell.FrameDescriptor("Earth", "EME2000")
    elapsed = (leo2_pass.time - leo2_pass.time[0]).to_value(u.s)
    middle = np.argmin(np.abs(elapsed - elapsed[-1] / 2))
    assert abs(state.time - leo2_pass.time[middle]) < 1 * u.us


@pytest.mark.parametrize("method", FROM_ANGLES + FROM_POSITIONS)
def test_spacing_selects_sightings(method, leo2_pass):
    middle = int(np.argmin(np.abs((leo2_pass.time - method(leo2_pass).time).sec)))
    chosen = method(leo2_pass[[middle - 4, middle, middle + 4]])
    for spacing in (1 * u.min, 60, 62 * u.s):
        state = method(leo2_pass, spacing=spacing)
        assert np.all(state.position_vector == chosen.position_vector)
        assert np.all(state.velocity_vector == chosen.velocity_vector)


def test_spacing_that_does_not_suit(leo2_pass, states):
    with pytest.raises(ValueError, match="shorter than the time between"):
        od.gauss(leo2_pass, spacing=5 * u.s)
    with pytest.raises(ValueError, match="on one side of the middle"):
        od.gooding(leo2_pass, spacing=10 * u.min)
    with pytest.raises(ValueError, match="on one side of the middle"):
        od.gibbs(states, spacing=2 * u.hour)
    for spacing in (0 * u.s, -1 * u.min, [1, 2] * u.min, np.nan):
        with pytest.raises(ValueError, match="single positive time"):
            od.gauss(leo2_pass, spacing=spacing)
    with pytest.raises(u.UnitConversionError):
        od.gauss(leo2_pass, spacing=1 * u.km)


@pytest.mark.parametrize("method", FROM_POSITIONS)
def test_positions_states_and_measurements_agree(method, leo2_pass):
    chosen = leo2_pass[[8, 12, 16]]
    positions = tell.observation_to_position(chosen)
    from_radar = method(chosen)
    from_positions = method(positions)
    backwards = method(positions[[2, 0, 1]])
    for state in (from_positions, backwards):
        for part in ("position_vector", "velocity_vector"):
            difference = getattr(state, part) - getattr(from_radar, part)
            assert np.all(np.abs(difference.si.value) < 1e-3)


@pytest.mark.parametrize("method", FROM_POSITIONS)
def test_result_is_in_the_frame_of_the_positions(method, states):
    gcrf = tell.FrameDescriptor("Earth", "GCRF")
    chosen = states[[10, 12, 14]]
    state = method(chosen.position.transform_to(gcrf))
    assert state.frame == gcrf
    expected = method(chosen).transform_to(gcrf)
    difference = (state.velocity_vector - expected.velocity_vector).to_value(u.m / u.s)
    assert np.all(np.abs(difference) < 1e-5)
    itrf = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)
    with pytest.raises(ValueError, match="positions must be in an Earth-centered"):
        method(chosen.position.transform_to(itrf))


def test_gooding_combines_stations_but_laplace_cannot():
    orbit = tell.sample_orbit("leo2")
    kauai = tell.Station(tell.lla(22.1 * u.deg, -159.7 * u.deg, 1 * u.km), "Kauai")
    tracking = od.simulate(
        orbit, [MAUI, kauai], 20 * u.min, step=1 * u.min, sigma=PERFECT
    )
    first = tracking[tracking.station == "Kauai"][0]
    others = tracking[tracking.station == "Maui"]
    mixed = first + others[others.time > first.time[0]][[1, 3]]
    assert len(mixed.stations) == 2
    assert _errors(orbit, od.gooding(mixed))[0] < 1 * u.km
    with pytest.raises(ValueError, match="the same station"):
        od.laplace(mixed)


@pytest.mark.parametrize("method", FROM_ANGLES)
def test_either_kind_of_direction_gives_the_same_orbit(method):
    both = _track("leo2", sigma=dict.fromkeys(("angles", "radec"), 1e-6 * u.arcsec))
    obs, where = both.obs, (both.time, MAUI)
    azel = od.Measurements(*where, azim=obs["azim"], elev=obs["elev"])
    radec = od.Measurements(*where, rtasc=obs["rtasc"], decl=obs["decl"])
    chosen = [12, 16, 20]
    expected = method(azel[chosen]).position_vector
    mixed = radec[[12]] + azel[[16]] + radec[[20]]
    for sightings in (radec[chosen], mixed, both[chosen]):
        difference = method(sightings).position_vector - expected
        assert np.all(np.abs(difference) < 1 * u.cm)


# Errors


@pytest.mark.parametrize("method", FROM_ANGLES + FROM_POSITIONS)
def test_unsuitable_measurements(method, leo2_pass):
    with pytest.raises(ValueError, match=r"needs three .*, not 2"):
        method(leo2_pass[:2])
    with pytest.raises(ValueError, match="three different times"):
        method(leo2_pass[[0, 1, 1]])
    with pytest.raises(TypeError, match=r"od\.Measurements"):
        method(leo2_pass.obs)
    doppler = od.Measurements(leo2_pass.time, MAUI, rangerate=1 * u.km / u.s)
    with pytest.raises(ValueError, match="needs azimuth"):
        method(doppler)
    several = _track("leo2", duration=6 * u.hour, step=30 * u.s)
    with pytest.raises(ValueError, match="sightings from one pass"):
        method(several)


@pytest.mark.parametrize("method", FROM_POSITIONS)
def test_unsuitable_positions(method, leo2_pass, states):
    angles = od.Measurements(
        leo2_pass.time,
        MAUI,
        azim=leo2_pass.obs["azim"],
        elev=leo2_pass.obs["elev"],
    )
    with pytest.raises(ValueError, match="azimuth, elevation and range"):
        method(angles)
    with pytest.raises(ValueError, match="needs three positions, not 1"):
        method(states[0])
    with pytest.raises(ValueError, match="needs three positions, not 2"):
        method(states[:2])
    out_of_plane = tell.pvtcart(
        [[7000, 0, 0], [5000, 3000, 4000], [0, 7000, 0]] * u.km,
        T0 + [0, 10, 20] * u.min,
    )
    in_line = tell.pvtcart(
        [[7000, 0, 0], [7500, 0, 0], [8000, 0, 0]] * u.km, T0 + [0, 1, 2] * u.min
    )
    escaping = tell.pvtcart(
        [[7000, 0, 0], [7000, 7000, 0], [7000, 14000, 0]] * u.km, T0 + [0, 1, 2] * u.min
    )
    with pytest.raises(ValueError, match="not in one plane"):
        method(out_of_plane)
    for positions in (in_line, escaping):
        with pytest.raises(ValueError, match="no closed orbit through these positions"):
            method(positions)


@pytest.mark.parametrize("method", FROM_ANGLES)
def test_warning_or_error_points_at_the_caller(method):
    """Large errors over a short arc give orbits that can't be right."""
    outcomes = []
    for seed in range(12):
        tracking = _track("leo2", sigma={"angles": 1 * u.arcmin}, seed=seed)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                state = method(tracking, spacing=15 * u.s)
            except ValueError as exc:
                assert "no closed orbit" in str(exc)  # noqa: PT017
                continue
        below = tell.elementval(state, "altper") < 0 * u.km
        assert below == any("below the Earth" in str(w.message) for w in caught)
        assert all(w.filename == __file__ for w in caught)
        outcomes.append(bool(below))
    assert any(outcomes)


def test_gooding_chooses_between_orbits():
    """These three directions have several orbits; the whole track has one."""
    orbit = tell.kepler(
        {
            "sma": 42164 * u.km,
            "ecc": 0.2,
            "inc": 11 * u.deg,
            "raan": 20 * u.deg,
            "argper": 100 * u.deg,
            "ta": 140 * u.deg,
        },
        T0,
    )
    tracking = od.simulate(
        orbit, DIEGO, 12 * u.hour, step=25 * u.min, sigma=PERFECT, seed=1
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        state = od.gooding(tracking, spacing=2 * u.hour)
    assert _errors(orbit, state)[0] < 1 * u.km
    middle = int(np.argmin(np.abs((tracking.time - state.time).to_value(u.s))))
    chosen = tracking[[middle - 5, middle, middle + 5]]
    with pytest.warns(UserWarning, match="more than one orbit") as caught:
        od.gooding(chosen)
    assert caught[0].filename == __file__
