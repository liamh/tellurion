# Run with pytest -q test_astro.py

import astropy.units as u
import numpy as np

import tellurion as tell


def test_angnorm():
    np.testing.assert_allclose(
        tell.normalizeangle(225 * u.deg, tell.rev / 2), -135 * u.deg
    )
    np.testing.assert_allclose(
        tell.normalizeangle(45 * u.deg, tell.rev / 2), 45 * u.deg
    )
    np.testing.assert_allclose(
        tell.normalizeangle(-45 * u.deg, 1 * tell.rev), 315 * u.deg
    )
    np.testing.assert_allclose(
        tell.normalizeangle(1135 * u.deg, tell.rev / 2), 55 * u.deg
    )
