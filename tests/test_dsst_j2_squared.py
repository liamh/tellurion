"""DSST includes the second-order J2 secular terms (#253)."""

import astropy.units as u
import numpy as np

import tellurion as tell


def test_dsst_adds_the_zeis_model_for_zonal_fields():
    from tellurion.ork import ensure_orekit_initialized

    ensure_orekit_initialized()
    from org.orekit.propagation import PropagationType

    from tellurion.ork import dsst

    def models(forceenv):
        _, engine = dsst._build_dsst(
            tell.sample_orbit("leo2").pvt(),
            forceenv,
            tell.IntegratorOptions(),
            PropagationType.MEAN,
        )
        return [m.getClass().getSimpleName() for m in engine.getAllForceModels()]

    assert "DSSTJ2SquaredClosedForm" in models(tell.setgravity(2, 0))
    assert "DSSTJ2SquaredClosedForm" in models(tell.setgravity(8, 8))


def test_orbit_plane_follows_numerical_propagation():
    """Without J2², leo2's cross-track gap was 7.8 km after 10 days."""
    times = [0, 10] * u.day
    common = {"forceenv": tell.setgravity(2, 0), "output": "pvt"}
    numerical = tell.propagate(
        tell.sample_orbit("leo2"), times, propagator="numerical", **common
    ).final_state
    semi = tell.propagate(
        tell.sample_orbit("leo2"),
        times,
        propagator="dsst",
        state_type="osculating",
        **common,
    ).final_state
    r = np.ravel(numerical.position_vector.to_value(u.m))
    v = np.ravel(numerical.velocity_vector.to_value(u.m / u.s))
    normal = np.cross(r, v) / np.linalg.norm(np.cross(r, v))
    gap = np.ravel(semi.position_vector.to_value(u.m)) - r
    assert abs(gap @ normal) < 200.0
