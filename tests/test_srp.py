"""Solar radiation pressure in numerical and DSST propagation (#74)."""

import contextlib
import dataclasses

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell

PRESSURE = 4.56e-6  # N/m², sunlight at 1 au on a surface that absorbs it
AU = 149597870.7e3  # m
MASS = 1000.0  # kg
AREA = 100.0  # m²: a high area-to-mass ratio, so the effect is easy to see
CR = 1.5
GRAVITY = tell.setgravity(2, 0, mass=MASS)
EPOCH = tell.abstime("2025-03-20T00:00:00")  # near the equinox

TLE = [
    "1 25544U 98067A   24306.50000000  .00001234  00000-0  23456-4 0  9991",
    "2 25544  51.6436 150.1234 0001234  90.1234 270.0123 15.49567890123456",
]


def _pv(pvt):
    """Position and velocity as an array of m and m/s."""
    return np.concatenate(
        [
            np.ravel(pvt.position_vector.to_value(u.m)),
            np.ravel(pvt.velocity_vector.to_value(u.m / u.s)),
        ]
    )


def _final(initial, duration, forceenv, propagator="numerical", **options):
    result = tell.propagate(
        initial,
        duration,
        forceenv=forceenv,
        propagator=propagator,
        state_type="osculating",
        output="pvt",
        **options,
    )
    return _pv(result.final_state), result.final_derivatives


def _sun():
    """The Sun's position from the Earth at the epoch, in EME2000, in m."""
    from tellurion.ork import convert, force

    sun = force._view_environment(GRAVITY).sun
    frame = force._view_environment(GRAVITY).celestial_frame
    position = sun.getPosition(convert._abstime_to_okad(EPOCH), frame)
    return np.array([position.getX(), position.getY(), position.getZ()])


def _circular(direction, radius):
    """A state on a circular orbit, at ``direction`` from the Earth's center."""
    direction = direction / np.linalg.norm(direction)
    across = np.cross([0, 0, 1], direction)
    across /= np.linalg.norm(across)
    speed = np.sqrt(3.986004415e14 / radius)
    return tell.pvtcart(
        np.concatenate([direction * radius / 1e3, across * speed / 1e3]), EPOCH
    )


def _eccentricity_vector(state):
    r, v = state[:3], state[3:]
    return np.cross(v, np.cross(r, v)) / 3.986004415e14 - r / np.linalg.norm(r)


def test_srpforce_makes_a_new_environment():
    drag = tell.dragforce(GRAVITY, "hp", 2.2, 3)
    env = tell.srpforce(drag, [1.3, True], [20 * u.m**2, False])
    assert drag.srp is None
    assert env.srp == tell.SRPOptions(1.3, 20, True, False)
    assert env.drag == drag.drag
    assert env.mass == MASS
    assert tell.srpforce(GRAVITY, srparea=2e4 * u.cm**2).srp.area == pytest.approx(2)
    with pytest.raises(dataclasses.FrozenInstanceError):
        env.srp.area = 3


@pytest.mark.parametrize(
    "options",
    [
        {"area": -1},
        {"area": 1 * u.m},
        {"coefficient": np.inf},
        {"coefficient": 1 * u.m},
        {"coefficient_selected": 1},
        {"area": 0, "area_selected": True},
    ],
)
def test_invalid_options(options):
    with pytest.raises(ValueError):
        tell.SRPOptions(**options)


@pytest.mark.parametrize(
    "options, error, message",
    [
        ({"srp": {}}, TypeError, "SRPOptions"),
        (
            {"gravity_degree": None, "gravity_order": None, "srp": tell.SRPOptions()},
            ValueError,
            "gravity field",
        ),
        (
            {"point_mass_bodies": ("Sun", "Earth"), "srp": tell.SRPOptions()},
            ValueError,
            "point-mass bodies",
        ),
        (
            {"central_body": "Moon", "srp": tell.SRPOptions()},
            ValueError,
            "Earth-centered",
        ),
    ],
)
def test_invalid_environments(options, error, message):
    with pytest.raises(error, match=message):
        tell.ForceEnvironment(**options)


def test_srpforce_needs_a_force_environment():
    with pytest.raises(TypeError, match="ForceEnvironment"):
        tell.srpforce("gravity")
    with pytest.raises(ValueError, match="srpcoef"):
        tell.srpforce(GRAVITY, srpcoef=[1.5])


@pytest.mark.parametrize("area", [AREA, 2 * AREA])
def test_acceleration_size_and_direction(area):
    """Over a few minutes the displacement is a t²/2, away from the Sun, with
    a = P Cr A/m at the Sun's distance."""
    sun = _sun()
    initial = _circular(np.cross(sun, [0, 0, 1]), 42164e3)
    duration = 300.0
    plain, _ = _final(initial, duration * u.s, GRAVITY)
    pushed, _ = _final(initial, duration * u.s, tell.srpforce(GRAVITY, CR, area))
    acceleration = (pushed - plain)[:3] * 2 / duration**2
    from_sun = _pv(initial)[:3] - sun
    distance = np.linalg.norm(from_sun)
    expected = PRESSURE * (AU / distance) ** 2 * CR * area / MASS
    np.testing.assert_allclose(
        acceleration, expected * from_sun / distance, rtol=0, atol=2e-3 * expected
    )


def test_no_force_in_the_earths_shadow():
    sun = _sun()
    forces = tell.srpforce(GRAVITY, CR, AREA)

    def displacement(direction):
        initial = _circular(direction, 7000e3)
        plain, _ = _final(initial, 300 * u.s, GRAVITY)
        pushed, _ = _final(initial, 300 * u.s, forces)
        return np.linalg.norm((pushed - plain)[:3])

    assert displacement(sun) > 0.02
    assert displacement(-sun) < 1e-5


def test_numerical_and_dsst_agree_at_geostationary_height():
    """The eccentricity vector grows by 3 a / (2 v), across the Sun's direction.

    Over 30 days near the equinox that is the textbook estimate; the two
    propagators agree with it, and much better with each other.
    """
    days = 30
    initial = tell.sample_orbit("geo1").pvt()
    forces = tell.srpforce(tell.setgravity(2, 0, mass=MASS), CR, AREA)
    changes = {}
    for propagator in ("numerical", "dsst"):
        plain, pushed = (
            _eccentricity_vector(_final(initial, days * u.day, env, propagator)[0])
            for env in (GRAVITY, forces)
        )
        changes[propagator] = pushed - plain
    np.testing.assert_allclose(changes["dsst"], changes["numerical"], atol=3e-6)
    speed = np.linalg.norm(_pv(initial)[3:])
    estimate = 1.5 * PRESSURE * CR * AREA / MASS / speed * days * 86400
    assert np.linalg.norm(changes["numerical"]) == pytest.approx(estimate, rel=0.1)


def _both(**values):
    """Drag and solar radiation pressure, with the radiation values given."""
    drag = tell.dragforce(GRAVITY, "hp", [2.2, True], 3.0)
    return tell.srpforce(drag, **values)


def test_jacobians_match_finite_differences(leo1):
    """Columns have the right names, also together with a drag parameter.

    The force moves a low orbit by only decimeters in this time. Steps of up to
    10 s resolve the penumbra; with the default steps, the differences are off
    by a millimeter, 0.6%, whatever the position tolerance.
    """
    initial, duration = leo1["pvt"], 2 * u.hour
    short_steps = tell.IntegratorOptions(max_step=10 * u.s)

    def final(**values):
        return _final(
            initial, duration, _both(**values), integrator_options=short_steps
        )

    _, derivatives = final(srpcoef=[CR, True], srparea=[20.0, True])
    jacobian = dict(
        zip(derivatives.parameter_names, derivatives.parameter_jacobian.T, strict=True)
    )
    assert set(jacobian) == {
        "drag coefficient",
        "reflection coefficient",
        "radiation area",
    }

    h = 0.5
    coefficient = (
        final(srpcoef=CR + h, srparea=20.0)[0] - final(srpcoef=CR - h, srparea=20.0)[0]
    ) / (2 * h)
    h = 5.0
    area = (
        final(srpcoef=CR, srparea=20.0 + h)[0] - final(srpcoef=CR, srparea=20.0 - h)[0]
    ) / (2 * h)
    for name, expected in (
        ("reflection coefficient", coefficient),
        ("radiation area", area),
    ):
        scale = np.repeat(
            [np.linalg.norm(expected[:3]), np.linalg.norm(expected[3:])], 3
        )
        np.testing.assert_allclose(
            jacobian[name] / scale, expected / scale, rtol=0, atol=1e-4
        )


@pytest.mark.parametrize("workflow", [tell.prepare, tell.propagate])
@pytest.mark.parametrize("propagator", ["keplerian", "brouwer-lyddane", "sgp4"])
def test_unsupported_propagators(leo1, propagator, workflow):
    initial = (
        tell.MeanElementSetT({}, tell.abstime("2024-11-01T12:00:00"), TLE, "SGP4", {})
        if propagator == "sgp4"
        else leo1["pvt"]
    )
    forces = tell.srpforce(tell.setgravity(5, 0))
    with pytest.raises(ValueError, match="radiation pressure is not supported"):
        workflow(initial, 10 * u.min, propagator=propagator, forceenv=forces)


def test_multibody_is_rejected(leo1):
    with pytest.raises(ValueError, match="point_mass_bodies"):
        tell.propagate(
            leo1["pvt"],
            10 * u.min,
            propagator="multibody",
            forceenv=tell.srpforce(GRAVITY),
        )


@pytest.mark.parametrize("workflow", [tell.prepare, tell.propagate])
def test_dsst_derivatives_are_rejected(leo1, workflow):
    forces = tell.srpforce(GRAVITY, [1.5, True])
    with pytest.raises(ValueError, match="derivatives are not supported"):
        workflow(leo1["pvt"], 10 * u.min, propagator="dsst", forceenv=forces)


def test_two_step_propagation_matches_one_step(leo1):
    forces = tell.srpforce(GRAVITY, [CR, True], AREA)
    options = {"forceenv": forces, "propagator": "numerical"}
    generator = tell.prepare(leo1["pvt"], 30 * u.min, **options)
    one_step = tell.propagate(leo1["pvt"], 30 * u.min, output="pvt", **options)
    final = generator["final"]
    assert final["parameter names"] == ("reflection coefficient",)
    np.testing.assert_allclose(_pv(final["pvt"]), _pv(one_step.final_state), atol=1e-6)
    np.testing.assert_allclose(
        final["parameters jacobian"], one_step.final_derivatives.parameter_jacobian
    )


@pytest.mark.parametrize("propagator", ["numerical", "dsst"])
def test_legacy_dictionary_keeps_the_force(leo1, propagator):
    from tellurion.ork import force

    typed = tell.srpforce(GRAVITY, CR, AREA)
    legacy = force._resolve_environment(typed).to_legacy()
    states = []
    for environment, warns in (
        (typed, contextlib.nullcontext()),
        (legacy, pytest.warns(DeprecationWarning, match="a dictionary as")),
    ):
        with warns:
            states.append(_final(leo1["pvt"], 10 * u.min, environment, propagator)[0])
    np.testing.assert_allclose(states[0], states[1], rtol=0, atol=1e-6)
