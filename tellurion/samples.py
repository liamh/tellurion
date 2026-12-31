"""Sample orbits shared by Tellurion's tests and tutorials.

Each sample is a named Keplerian element set at a fixed epoch, chosen to
cover common kinds of Earth orbit. The tests check results for these
orbits, and the tutorials use them as examples, so their definitions do
not change: a new orbit is added under a new name instead.

Examples
--------
>>> import tellurion as tell
>>> sorted(tell.SAMPLE_ORBITS)  # doctest: +SKIP
['ell1', 'ell2', 'geo1', 'gps1', 'leo1', 'leo2', 'leo3', 'vang1']
>>> leo2 = tell.sample_orbit("leo2")
>>> leo2.elements["altper"]  # doctest: +SKIP
<Quantity 525. km>
"""

from types import MappingProxyType
from typing import NamedTuple

import astropy.units as u

from tellurion.astro import abstime, rev
from tellurion.core import ElementSetT, kepler

__all__ = ["SAMPLE_ORBITS", "sample_orbit"]


def _sma(revs_per_sidereal_day, altitude=False):
    """Semimajor axis, or altitude, for a mean motion in revs per sidereal day."""
    # Imported here: tellurion.sma uses Orekit's Earth model, which needs the
    # JVM, so it is called only when an orbit that uses it is built
    import tellurion  # noqa: PLC0415

    return tellurion.sma(revs_per_sidereal_day, altitude=altitude)


class _Sample(NamedTuple):
    description: str
    epoch: str  # UTC
    elements: object  # callable returning the defining elements


_SAMPLES = {
    "leo1": _Sample(
        "A circular low Earth orbit like the ISS's: 350 km, 55°",
        "2026-01-01 05:55:00",
        lambda: {
            "altper": 350 * u.km,
            "altapo": 350 * u.km,
            "inc": 55.0 * u.deg,
            "argper": 120.0 * u.deg,
            "raan": 20.0 * u.deg,
            "ma": 30.0 * u.deg,
        },
    ),
    "leo2": _Sample(
        "A near-circular low Earth orbit like the HST's: 525 km by 555 km, 28.5°",
        "2026-01-01 09:30:00",
        lambda: {
            "altper": 525.0 * u.km,
            "altapo": 555.0 * u.km,
            "inc": 28.5 * u.deg,
            "argper": 40.0 * u.deg,
            "raan": 40.0 * u.deg,
            "ma": -30.0 * u.deg,
        },
    ),
    "leo3": _Sample(
        "A very low circular orbit, about 220 km, that drag brings down within"
        " days: for lifetime estimates",
        "2026-01-01 00:00:00",
        lambda: {
            "sma": 6600.0 * u.km,
            "ecc": 0.0,
            "inc": 42.0 * u.deg,
            "argper": 66.0 * u.deg,
            "raan": 217.4 * u.deg,
            "ma": 7.25 * u.deg,
        },
    ),
    "geo1": _Sample(
        "A geostationary orbit: one revolution per sidereal day, equatorial",
        "2026-01-01 20:30:00",
        lambda: {
            "memo": 1.0 * rev / u.sday,
            "ecc": 0.0,
            "inc": 0.0 * u.deg,
            "argper": 120.0 * u.deg,
            "raan": 0.0 * u.deg,
            "ma": 0.0 * u.deg,
        },
    ),
    "ell1": _Sample(
        "A geostationary transfer orbit: perigee at 350 km, apogee at GEO",
        "2026-01-01 05:55:00",
        lambda: {
            "altper": 350 * u.km,
            "altapo": _sma(1.0, altitude=True),
            "inc": 0.0 * u.deg,
            "argper": 120.0 * u.deg,
            "raan": 0.0 * u.deg,
            "ma": 90.0 * u.deg,
        },
    ),
    "ell2": _Sample(
        "An elliptical orbit, 160 km by 20,250 km, 28.5°, starting at perigee",
        "2026-01-01 08:05:00",
        lambda: {
            "altper": 160 * u.km,
            "altapo": 20250 * u.km,
            "inc": 28.5 * u.deg,
            "argper": 0.0 * u.deg,
            "raan": 0.0 * u.deg,
            "ma": 0.0 * u.deg,
        },
    ),
    "vang1": _Sample(
        "An orbit like Vanguard 1's: 600 km by 12,000 km, 36°",
        "2026-01-01 14:45:00",
        lambda: {
            "altper": 600.0 * u.km,
            "altapo": 12000.0 * u.km,
            "inc": 36.0 * u.deg,
            "argper": 140.0 * u.deg,
            "raan": 0.0 * u.deg,
            "ma": 100.0 * u.deg,
        },
    ),
    "gps1": _Sample(
        "A semisynchronous orbit like GPS: two revolutions per sidereal day, 55°",
        "2026-01-01 12:20:00",
        lambda: {
            "sma": _sma(2.0),
            "ecc": 0.0,
            "inc": 55.0 * u.deg,
            "argper": 0.0 * u.deg,
            "raan": 120.0 * u.deg,
            "ma": 77.0 * u.deg,
        },
    ),
}

#: Descriptions of the sample orbits, by name. Read-only.
SAMPLE_ORBITS = MappingProxyType(
    {name: sample.description for name, sample in _SAMPLES.items()}
)


def sample_orbit(name: str) -> ElementSetT:
    """Return a sample orbit as a Keplerian element set.

    Parameters
    ----------
    name : str
        The sample's name, one of the keys of `SAMPLE_ORBITS`.

    Returns
    -------
    ElementSetT
        The orbit's Keplerian elements at its epoch, in UTC. A new object is
        returned each time.

    Raises
    ------
    ValueError
        If ``name`` is not a sample orbit.

    See Also
    --------
    SAMPLE_ORBITS : The samples' names and descriptions.
    kepler : Make another orbit.

    Notes
    -----
    ``ell1`` and ``gps1`` are defined using Orekit's Earth model (the
    geosynchronous altitude, and the semimajor axis for two revolutions per
    sidereal day), so building them needs Orekit; the others do not.

    Examples
    --------
    >>> import tellurion as tell
    >>> orbit = tell.sample_orbit("leo2")
    >>> print(orbit.elements["altper"], orbit.elements["inc"])
    525.0 km 28.5 deg
    """
    try:
        sample = _SAMPLES[name]
    except (KeyError, TypeError):
        names = ", ".join(_SAMPLES)
        raise ValueError(
            f"unknown sample orbit {name!r}; the samples are: {names}"
        ) from None
    return kepler(sample.elements(), abstime(sample.epoch))
