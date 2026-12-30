"""Normalized and unnormalized coefficients of the Earth's gravity field."""

from math import exp, lgamma, sqrt

import astropy.units as u
import numpy as np
from astropy.table import QTable

from tellurion.astro.time import abstime

#: The largest degree for which Orekit's unnormalized coefficients are
#: accurate: they agree with the normalized ones times the factor to 1e-12
#: through degree 86, but lose precision from 87, by 1.6% at degree and
#: order 89, and from 90 Orekit gives none, the factor being too small
LARGEST_UNNORMALIZED_DEGREE = 86


def normalization_factor(n, m):
    r"""The factor between unnormalized and fully normalized coefficients.

    :math:`N_{nm} = \sqrt{(2 - \delta_{0m})(2n + 1)(n - m)! / (n + m)!}`, so
    that :math:`C_{nm} = N_{nm} \bar C_{nm}` and
    :math:`S_{nm} = N_{nm} \bar S_{nm}`.
    """
    # The square root in logarithms: (n + m)! alone is too large for a float
    half_log_ratio = (lgamma(n - m + 1) - lgamma(n + m + 1)) / 2
    return sqrt((1 if m == 0 else 2) * (2 * n + 1)) * exp(half_log_ratio)


def gravity_coefficients(degree, order=None, time=None):
    r"""The Earth's gravity coefficients, unnormalized and normalized.

    Students learn the geopotential with unnormalized coefficients,
    :math:`C_{nm}` and :math:`S_{nm}`, with the zonal terms often given as
    :math:`J_n = -C_{n0}`. Orekit, and most propagators, use fully
    normalized coefficients, :math:`\bar C_{nm}` and :math:`\bar S_{nm}`,
    which stay near the same size as the degree grows. This table gives
    both from the gravity model Tellurion propagates with, and the factor
    between them,

    .. math::

        N_{nm} = \sqrt{\frac{(2 - \delta_{0m})(2n + 1)(n - m)!}{(n + m)!}},
        \qquad C_{nm} = N_{nm} \bar C_{nm}, \quad S_{nm} = N_{nm} \bar S_{nm}.

    Parameters
    ----------
    degree : int
        The largest degree, :math:`n`, from 2 to 86.
    order : int, optional
        The largest order, :math:`m`; by default, ``degree``. Rows with
        :math:`m > n` don't exist and aren't included.
    time : `~astropy.time.Time` or str, optional
        When to evaluate the model, whose coefficients drift slowly; by
        default, the model's reference epoch.

    Returns
    -------
    `~astropy.table.QTable`
        One row for each degree :math:`n` from 2 and order :math:`m`, with
        columns ``n``, ``m``, ``C``, ``S``, ``C_normalized``,
        ``S_normalized`` and ``factor``. Its ``meta`` gives the model's
        ``mu`` and equatorial ``radius``, its ``tide_system``, its
        ``reference_epoch`` and the ``time`` used.

    Raises
    ------
    ValueError
        For a degree beyond 86. There, the factor :math:`N_{nm}` is so
        small, under :math:`10^{-150}`, that the unnormalized coefficients
        lose precision in floating point, and from degree 90 Orekit gives
        none: this is why propagators use normalized coefficients.

    Examples
    --------
    >>> import tellurion.teach as teach
    >>> table = teach.gravity_coefficients(4)
    >>> j2 = -table["C"][0]  # n = 2, m = 0
    """
    order = degree if order is None else order
    if not 2 <= degree <= LARGEST_UNNORMALIZED_DEGREE:
        raise ValueError(
            f"degree must be from 2 to {LARGEST_UNNORMALIZED_DEGREE}, not {degree}:"
            " beyond that, the unnormalized coefficients are so small that they"
            " lose precision in floating point, which is why propagators use"
            " normalized coefficients"
        )
    if not 0 <= order <= degree:
        raise ValueError(f"order must be from 0 to the degree, {degree}, not {order}")

    from tellurion.ork import ensure_orekit_initialized  # noqa: PLC0415

    ensure_orekit_initialized()
    from org.orekit.forces.gravity.potential import (  # noqa: PLC0415
        GravityFieldFactory,
    )

    from tellurion.ork.convert import (  # noqa: PLC0415
        _abstime_from_okad,
        _abstime_to_okad,
    )

    normalized = GravityFieldFactory.getNormalizedProvider(degree, order)
    unnormalized = GravityFieldFactory.getUnnormalizedProvider(degree, order)
    reference = normalized.getReferenceDate()
    date = reference if time is None else _abstime_to_okad(abstime(time))
    harmonics = normalized.onDate(date)
    raw = unnormalized.onDate(date)

    rows = [(n, m) for n in range(2, degree + 1) for m in range(min(n, order) + 1)]
    n, m = (np.array(column) for column in zip(*rows, strict=True))
    table = QTable(
        {
            "n": n,
            "m": m,
            "C": [raw.getUnnormalizedCnm(*row) for row in rows],
            "S": [raw.getUnnormalizedSnm(*row) for row in rows],
            "C_normalized": [harmonics.getNormalizedCnm(*row) for row in rows],
            "S_normalized": [harmonics.getNormalizedSnm(*row) for row in rows],
            "factor": [normalization_factor(*row) for row in rows],
        },
        meta={
            "mu": normalized.getMu() * u.m**3 / u.s**2,
            "radius": normalized.getAe() * u.m,
            "tide_system": str(normalized.getTideSystem()),
            "reference_epoch": _abstime_from_okad(reference),
            "time": _abstime_from_okad(date),
        },
    )
    for name in ("C", "S", "C_normalized", "S_normalized", "factor"):
        table[name].info.format = ".6e"
    return table
