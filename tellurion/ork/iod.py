from __future__ import annotations

import warnings
from typing import Any

import astropy.units as u
import numpy as np

from tellurion.astro import quantity_utils as qu
from tellurion.core import posvel
from tellurion.core.frame import FrameKind
from tellurion.core.measurements import _DIRECTIONS, Measurements, _mask
from tellurion.ork import convert, ensure_orekit_initialized, force, geog
from tellurion.ork.frame import (
    _same_origin,
    describe_orekit_frame,
    resolve_orekit_frame,
    transform_state,
)
from tellurion.ork.measurements import _to_orekit

ensure_orekit_initialized()

from java.lang import NullPointerException
from jpype import JBoolean, JDouble, JInt
from org.hipparchus.exception import MathRuntimeException
from org.hipparchus.geometry.euclidean.threed import Vector3D
from org.orekit.errors import OrekitException, OrekitMessages
from org.orekit.estimation.iod import (
    IodGauss,
    IodGibbs,
    IodGooding,
    IodHerrickGibbs,
    IodLambert,
    IodLaplace,
)
from org.orekit.orbits import Orbit

# Currently does not get long-period solutions
# This should be possible in Orekit 14: https://forum.orekit.org/t/orekit-lambert-solver/4265/16

# pt1 = tell.pvtcart(demoa.propa.cartephem[0]['position'],
# demoa.propa.cartephem[0]['time']) pt2 =
# tell.pvtcart(demoa.propa.cartephem[-1]['position'],
# demoa.propa.cartephem[-1]['time'])


def lambert(
    p1: posvel.PositionT | posvel.PositionVelocityT,
    p2: posvel.PositionT | posvel.PositionVelocityT,
    shortway: bool = True,
    n_rev: int = 0,
    forceenv: force.ForceEnvironment | dict[str, Any] = force.deffe,
) -> posvel.PositionVelocityT:
    """Solve Lambert's problem to determine the orbital transfer between two points.

    Uses Orekit's ``IodLambert`` solver to compute the two-body trajectory
    about the Earth connecting two positions at their respective epochs.

    Parameters
    ----------
    p1 : `~tellurion.PositionT`
        Initial position and epoch. A `~tellurion.PositionVelocityT` may be
        given; its velocity is ignored.
    p2 : `~tellurion.PositionT`
        Final position and epoch.
    shortway : bool, optional
        Motion direction flag. If True, solves for short way direction;
        if False, solves for long way direction. Default is True.
    n_rev : int, optional
        Number of complete revolutions around the central body. Default is 0.
    forceenv : `~tellurion.ForceEnvironment`, optional
        Supplies the Earth's gravitational parameter, and the frame assumed
        for positions without a frame descriptor, by default EME2000.

    Returns
    -------
    `~tellurion.PositionVelocityT`
        A two-row state series: the transfer orbit's position and velocity
        at the epochs of ``p1`` and ``p2``. Unpack it as
        ``pvt1, pvt2 = tell.lambert(p1, p2)``. It is in the frame of ``p1``,
        or the environment's celestial frame if ``p1`` has none, and is
        tagged with that frame.

    Raises
    ------
    ValueError
        If a position's frame is not Earth-centered and inertial (such as
        the Earth-fixed ITRF, or a lunar or barycentric frame); transform it
        first with its ``transform_to`` method. Also if ``p2`` is not later
        than ``p1``, if the time is too short for ``n_rev`` revolutions, or if
        no orbit is found, as when the two positions are in line with the
        Earth's center, so that they don't define a plane.

    Notes
    -----
    The problem is solved in the frame of ``p1``: EME2000, GCRF, TEME, TOD or
    MOD. If ``p2`` is in a different one of these, it is transformed to the
    frame of ``p1`` at its own epoch first. A position without a frame
    descriptor is taken to be in the environment's celestial frame.

    For multi-revolution transfers (``n_rev > 0``), Orekit's ``IodLambert`` solver
    currently yields only the short-period (low-energy) branch and does not return
    the corresponding long-period (high-energy) solution.

    See Also
    --------
    pvtcart : Make a position with a time.
    propagate : Follow the transfer from its first state.

    Examples
    --------
    >>> import astropy.units as u
    >>> import numpy as np
    >>> import tellurion as tell
    >>> t0 = tell.abstime("2027-01-01T00:00:00")
    >>> p1 = tell.pvtcart([7000, 0, 0] * u.km, t0)
    >>> p2 = tell.pvtcart([0, 8000, 0] * u.km, t0 + 30 * u.min)
    >>> leave, arrive = tell.lambert(p1, p2)
    >>> bool(np.allclose(arrive.position_vector, p2.position_vector))
    True
    """
    forceenv = force._view_environment(forceenv)
    descriptor = p1.frame or describe_orekit_frame(forceenv.celestial_frame)
    solve_frame = _inertial_frame(descriptor, "p1", forceenv)
    if p2.frame is not None and p2.frame != descriptor:
        _inertial_frame(p2.frame, "p2", forceenv)
        p2 = transform_state(p2, descriptor)
    # Convert inputs to Orekit TimeStampedPVCoordinates
    tspvc1 = convert._tspvc(p1)
    tspvc2 = convert._tspvc(p2)

    dt = tspvc2.getDate().durationFrom(tspvc1.getDate())
    if not dt > 0:
        raise ValueError("p2 must be at a later time than p1")
    if n_rev < 0:
        raise ValueError("n_rev must be zero or more")

    # Estimate orbit at t1
    orbit1 = _estimate(
        IodLambert(qu.sifloat(forceenv.earth_mu)),
        solve_frame,
        shortway,
        n_rev,
        tspvc1.getPosition(),
        tspvc1.getDate(),
        tspvc2.getPosition(),
        tspvc2.getDate(),
    )

    if orbit1 is None:
        raise ValueError(
            f"no orbit from p1 to p2 makes n_rev={n_rev} complete revolutions in "
            f"{dt:g} s; use a longer time or a smaller n_rev"
        )
    try:
        if isinstance(orbit1, Exception):
            raise orbit1
        # Propagate state to t2
        orbit2 = orbit1.shiftedBy(dt)
    except (OrekitException, MathRuntimeException) as exc:
        raise ValueError(
            "Lambert's problem has no solution for these positions and times. "
            "The positions must not be in line with the Earth's center"
        ) from exc

    # Convert Orekit Orbit objects back to a single PositionVelocityT with two elements
    result = convert._pvt(orbit1).concatenate(convert._pvt(orbit2))
    result.frame = descriptor
    return result


def _inertial_frame(descriptor, name, forceenv):
    """The Orekit frame of an Earth-centered pseudo-inertial descriptor."""
    frame = None
    if descriptor is not None and descriptor.kind is FrameKind.INERTIAL:
        frame = resolve_orekit_frame(descriptor)
    if (
        frame is None
        or not frame.isPseudoInertial()
        or not _same_origin(frame, forceenv.celestial_frame)
    ):
        axes = (
            "unknown"
            if descriptor is None
            else f"{descriptor.origin} {descriptor.axes}"
        )
        raise ValueError(
            f"{name} must be in an Earth-centered inertial frame, such as "
            f"EME2000 or GCRF, not {axes}; transform it with "
            "its transform_to method first"
        )
    return frame


# Starting distances for Gooding's method, from a low satellite to beyond a
# geostationary one
_STARTING_RANGES = (1e6, 3e6, 1e7, 2e7, 3e7, 4e7, 5e7, 6e7)  # m

_APART = (
    "choose three sightings farther apart if these are close together, or "
    "closer together if they cover much of an orbit"
)


def gauss(measurements, spacing=None):
    """See `tellurion.od.gauss`."""
    chosen = _three_sightings(measurements, spacing, "Gauss's method")
    return _from_angles(
        IodGauss,
        "Gauss's method",
        chosen,
        lambda directions: [
            part
            for date, station, toward in directions
            for part in (station.getPosition(), date, toward)
        ],
    )


def laplace(measurements, spacing=None):
    """See `tellurion.od.laplace`."""
    chosen = _three_sightings(measurements, spacing, "Laplace's method")
    if len(set(chosen.station)) > 1:
        # Orekit would use the middle sighting's station for all three
        raise ValueError(
            "Laplace's method needs three sightings from the same station; "
            "od.gauss and od.gooding can combine stations"
        )
    return _from_angles(
        IodLaplace,
        "Laplace's method",
        chosen,
        lambda directions: [
            directions[1][1],
            *(part for date, _, toward in directions for part in (date, toward)),
        ],
    )


def _from_angles(solver, method, chosen, arguments):
    """The state from one of Orekit's methods that take only three angles."""
    forceenv = force._view_environment(force.deffe)
    orbit = _estimate(
        solver(qu.sifloat(forceenv.earth_mu)),
        forceenv.celestial_frame,
        *arguments(_directions(chosen, forceenv)),
    )
    return _checked_state(orbit, method, "sightings", _APART, forceenv)


def gooding(measurements, spacing=None):
    """See `tellurion.od.gooding`."""
    method = "Gooding's method"
    chosen = _three_sightings(measurements, spacing, method)
    forceenv = force._view_environment(force.deffe)
    directions = _directions(chosen, forceenv)
    frame = forceenv.celestial_frame
    solver = IodGooding(qu.sifloat(forceenv.earth_mu))
    # It improves a guess of the distances, and may reach a wrong answer, or
    # none, from a poor guess. So try several, and keep the orbits that do pass
    # through the three directions. The last argument is whether the satellite
    # goes less than halfway round the Earth.
    orbits = []
    for short_way in (True, False):
        for start in _STARTING_RANGES:
            orbit = _estimate(
                solver,
                frame,
                *(station.getPosition() for _, station, _ in directions),
                *(part for date, _, toward in directions for part in (toward, date)),
                JDouble(start),
                JDouble(start),
                JInt(0),
                JBoolean(short_way),
            )
            if (
                _is_closed(orbit)
                and _misfit(orbit, directions, frame) < u.arcsec.to(u.rad)
                and not any(_same_orbit(orbit, other) for other in orbits)
            ):
                orbits.append(orbit)
    seen = measurements[_has_direction(measurements)]
    if len(orbits) > 1 and len(seen) > 3:
        # Three directions can have several solutions; the rest of the pass
        # shows which one is right
        rows = np.unique(np.linspace(0, len(seen) - 1, 9).astype(int))
        others = _directions(seen[rows], forceenv)
        orbits = [min(orbits, key=lambda orbit: _misfit(orbit, others, frame))]
    radius = forceenv.earth_radius.to_value(u.m)
    orbits = [o for o in orbits if _perigee(o) >= radius] or orbits or [None]
    if len(orbits) > 1:
        warnings.warn(
            "more than one orbit passes through these three directions; this is "
            "the most nearly circular one. Give the whole pass to choose the one "
            "that agrees with the other sightings",
            UserWarning,
            stacklevel=3,
        )
        orbits.sort(key=lambda orbit: orbit.getE())
    return _checked_state(orbits[0], method, "sightings", _APART, forceenv, 4)


def gibbs(positions, spacing=None):
    """See `tellurion.od.gibbs`."""
    return _from_positions(
        IodGibbs,
        "the Gibbs method",
        positions,
        spacing,
        "if the positions are close together, od.herrick_gibbs may do better",
    )


def herrick_gibbs(positions, spacing=None):
    """See `tellurion.od.herrick_gibbs`."""
    return _from_positions(
        IodHerrickGibbs,
        "the Herrick-Gibbs method",
        positions,
        spacing,
        "if the positions are far apart, od.gibbs may do better",
    )


def _from_positions(solver, method, positions, spacing, advice):
    forceenv = force._view_environment(force.deffe)
    if isinstance(positions, Measurements):
        positions = geog.observation_to_position(
            _three_sightings(positions, spacing, method, ranges=True),
            forceenv=forceenv,
        )
    elif isinstance(positions, posvel.PositionT | posvel.PositionVelocityT):
        if positions.isscalar or len(positions) < 3:
            count = 1 if positions.isscalar else len(positions)
            raise ValueError(f"{method} needs three positions, not {count}")
        positions = positions[np.argsort(positions.time)]
        positions = positions[_three_times(positions.time, spacing, method)]
    else:
        raise TypeError(
            f"{method} takes a PositionT series with three or more positions, or "
            "od.Measurements with azimuth, elevation and range"
        )
    descriptor = positions.frame or describe_orekit_frame(forceenv.celestial_frame)
    frame = _inertial_frame(descriptor, "positions", forceenv)
    points = [convert._tspvc(positions[row]) for row in range(3)]
    orbit = _estimate(
        solver(qu.sifloat(forceenv.earth_mu)),
        frame,
        *(part for p in points for part in (p.getPosition(), p.getDate())),
    )
    state = _checked_state(orbit, method, "positions", advice, forceenv)
    state.frame = descriptor
    return state


def _measured(measurements, name):
    """Whether each sighting has this quantity."""
    if name not in measurements.obs.dtype.names:
        return np.zeros(len(measurements), dtype=bool)
    return ~_mask(measurements.obs[name])


def _has_direction(measurements):
    """Whether each sighting has a direction, of either kind."""
    return np.any([_measured(measurements, n) for n, _ in _DIRECTIONS.values()], axis=0)


def _directions(sightings, forceenv):
    """Each sighting's date, station state and direction, in the celestial frame."""
    frame = forceenv.celestial_frame
    found = {}
    for row, kind, measurement in _to_orekit(sightings, forceenv):
        # A sighting with both kinds of direction gives the first
        if kind in _DIRECTIONS.values() and row not in found:
            found[row] = (
                measurement.getDate(),
                measurement.getGroundStationCoordinates(frame),
                measurement.getObservedLineOfSight(frame),
            )
    return [found[row] for row in sorted(found)]


def _estimate(solver, *arguments):
    """Orekit's estimate, or the exception that it raised.

    `IodGooding` has a null pointer when its steps lead to distances that no
    orbit joins.
    """
    try:
        return solver.estimate(*arguments)
    except (OrekitException, MathRuntimeException, NullPointerException) as exc:
        return exc


def _is_closed(orbit):
    # A hyperbola or a NaN fails these comparisons too. Motion in a straight
    # line through the Earth's center has an eccentricity of 1, but for rounding
    return (
        isinstance(orbit, Orbit) and 0 <= orbit.getE() < 1 - 1e-9 and orbit.getA() > 0
    )


def _perigee(orbit):
    return orbit.getA() * (1 - orbit.getE())


def _misfit(orbit, directions, frame):
    """The largest angle between the orbit and the directions, in radians."""
    worst = 0.0
    for date, station, toward in directions:
        seen = orbit.shiftedBy(date.durationFrom(orbit.getDate())).getPosition(frame)
        off = Vector3D.angle(seen.subtract(station.getPosition()), toward)
        worst = max(worst, float(off))
    return worst


def _same_orbit(one, other):
    """Whether two orbits at the same time have nearly the same position."""
    one, other = one.getPosition(), other.getPosition()
    return Vector3D.distance(one, other) < 1e-3 * one.getNorm()


def _checked_state(orbit, method, given, advice, forceenv, stacklevel=5):
    """The state of a closed orbit, with a warning if it goes underground."""
    if (
        isinstance(orbit, OrekitException)
        and orbit.getSpecifier() == OrekitMessages.NON_COPLANAR_POINTS
    ):
        raise ValueError(
            f"the three {given} are not in one plane with the Earth's center, so "
            "they are not from one orbit"
        ) from orbit
    if not _is_closed(orbit):
        raise ValueError(
            f"{method} found no closed orbit through these {given}; {advice}"
        ) from (orbit if isinstance(orbit, Exception) else None)
    if _perigee(orbit) < forceenv.earth_radius.to_value(u.m):
        warnings.warn(
            f"the orbit from {method} passes below the Earth's surface, so "
            f"it is a rough estimate at best; {advice}",
            UserWarning,
            stacklevel=stacklevel,
        )
    return convert._pvt(orbit)


def _three_sightings(measurements, spacing, method, ranges=False):
    """Three sightings of a single pass, chosen by `_three_times`."""
    if not isinstance(measurements, Measurements):
        raise TypeError(f"{method} takes od.Measurements, such as od.simulate gives")
    if ranges:
        known = _measured(measurements, "azim") & (
            _measured(measurements, "range") | _measured(measurements, "twoway_range")
        )
        needs, what = "azimuth, elevation and range", "angles and range"
    else:
        known = _has_direction(measurements)
        needs = "azimuth and elevation, or right ascension and declination"
        what = "angles"
    if len(measurements) and not np.any(known):
        raise ValueError(f"{method} needs {needs}")
    seen = measurements[known]
    if len(seen) < 3:
        raise ValueError(f"{method} needs three sightings with {what}, not {len(seen)}")
    # Three sightings are a choice already made, whatever stations or passes
    # they are from
    if len(seen) > 3 and len(seen.passes()) > 1:
        raise ValueError(
            f"{method} needs sightings from one pass; choose one, such as "
            "tracking.passes()[0], or choose three sightings yourself"
        )
    return seen[_three_times(seen.time, spacing, method)]


def _three_times(time, spacing, method):
    """Rows of the first, middle and last times, or ``spacing`` from the middle."""
    elapsed = (time - time[0]).to_value(u.s)
    middle = 1 + int(np.argmin(np.abs(elapsed[1:-1] - elapsed[-1] / 2)))
    if not 0 < elapsed[middle] < elapsed[-1]:
        raise ValueError(f"{method} needs three different times")
    if spacing is None:
        return [0, middle, len(time) - 1]
    apart = u.Quantity(spacing, u.s).value
    if not (np.ndim(apart) == 0 and apart > 0):
        raise ValueError("spacing must be a single positive time")
    offset = elapsed - elapsed[middle]
    longest = min(-offset[0], offset[-1])
    if apart > longest * (1 + 1e-9):
        raise ValueError(
            f"spacing is {apart:g} s, but there are only {longest:g} s on one side "
            "of the middle"
        )
    rows = [int(np.argmin(np.abs(offset + sign * apart))) for sign in (1, 0, -1)]
    if not rows[0] < middle < rows[2]:
        raise ValueError(
            f"spacing is {apart:g} s, shorter than the time between sightings"
        )
    return [rows[0], middle, rows[2]]
