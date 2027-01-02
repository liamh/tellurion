"""Measurements with Orekit: what would be measured of an orbit.

This converts `tellurion.od.Measurements` to and from Orekit's measurement
objects. None of it is public; `tellurion.od` has the functions to use.
"""

import astropy.units as u
import numpy as np

from tellurion.core.geog import Station, _require_station
from tellurion.core.measurements import (
    _DIRECTIONS,
    _TWO_STATIONS,
    _VECTORS,
    Measurements,
    _fields,
    _mask,
    _merge_stations,
    _sigma_by_quantity,
)
from tellurion.ork import convert, ensure_orekit_initialized, force, frame, geog, prop
from tellurion.ork.corrections import (
    _add_aberration,
    _check_corrections,
    _earth_velocity,
    _modifiers,
    _remove_aberration,
)

ensure_orekit_initialized()

from org.hipparchus.geometry.euclidean.threed import Vector3D
from org.orekit.estimation.measurements import (
    FDOA,
    PV,
    TDOA,
    AngularAzEl,
    AngularRaDec,
    BistaticRange,
    BistaticRangeRate,
    GroundStation,
    ObservableSatellite,
    Position,
    Range,
    RangeRate,
    TurnAroundRange,
)
from org.orekit.utils import PVCoordinates

# Orekit's measurement objects, by the quantities of Measurements each one has. A
# position may also be without its velocity
_KINDS = (
    *_DIRECTIONS.values(),
    ("range",),
    ("rangerate",),
    ("twoway_range",),
    ("twoway_rangerate",),
    *((name,) for name in _TWO_STATIONS),
    _VECTORS,
)
_UNITS = {
    "azim": u.rad,
    "elev": u.rad,
    "rtasc": u.rad,
    "decl": u.rad,
    "range": u.m,
    "rangerate": u.m / u.s,
    "twoway_range": u.m,
    "twoway_rangerate": u.m / u.s,
    "turnaround_range": u.m,
    "bistatic_range": u.m,
    "bistatic_rangerate": u.m / u.s,
    "tdoa": u.s,
    "fdoa": u.Hz,
    "position": u.m,
    "velocity": u.m / u.s,
}


def _od_environment(forceenv):
    """The force environment to use, two-body by default."""
    forceenv = force.deffe if forceenv is None else forceenv
    if getattr(forceenv, "point_mass_bodies", None) is not None:
        raise ValueError(
            "orbit determination doesn't support point_mass_bodies; use a force "
            "environment from tell.setgravity"
        )
    return forceenv


def _ground_station(station, forceenv, date):
    """Orekit's estimation station for a `~tellurion.Station`.

    Its Earth-orientation parameters are zero corrections, but Orekit needs a
    reference date for them to compute any measurement.
    """
    ground = GroundStation(geog._topoframe(station, forceenv))
    for driver in (
        ground.getPrimeMeridianOffsetDriver(),
        ground.getPrimeMeridianDriftDriver(),
        ground.getPolarOffsetXDriver(),
        ground.getPolarDriftXDriver(),
        ground.getPolarOffsetYDriver(),
        ground.getPolarDriftYDriver(),
    ):
        driver.setReferenceDate(date)
    return ground


def _orekit_measurement(kind, ground, date, value, sigma, satellite, axes):
    """One Orekit measurement by a station, dated when the station receives it.

    ``kind`` is one of `_KINDS`; ``value`` and ``sigma`` have a number for each
    of its quantities, in SI units. ``axes`` is the Orekit frame of right
    ascension and declination.
    """
    twoway = kind[0].startswith("twoway")
    if kind == ("azim", "elev"):
        return AngularAzEl(ground, date, value, sigma, [1.0, 1.0], satellite)
    if kind == ("rtasc", "decl"):
        return AngularRaDec(ground, axes, date, value, sigma, [1.0, 1.0], satellite)
    if kind[0].endswith("range"):
        return Range(ground, twoway, date, value[0], sigma[0], 1.0, satellite)
    return RangeRate(ground, date, value[0], sigma[0], 1.0, twoway, satellite)


def _two_station_measurement(name, grounds, date, value, sigma, satellite, freq):
    """One Orekit measurement by two stations, dated when the first receives it."""
    first, second = grounds
    rest = (date, value, sigma, 1.0, satellite)
    if name == "turnaround_range":
        return TurnAroundRange(first, second, *rest)
    if name == "bistatic_range":
        return BistaticRange(second, first, *rest)
    if name == "bistatic_rangerate":
        return BistaticRangeRate(second, first, *rest)
    if name == "tdoa":
        return TDOA(first, second, *rest)
    return FDOA(first, second, freq, *rest)


def _orekit_position(date, vectors, sigma, satellite, axes, inertial):
    """Orekit's measurement of a position, with any velocity, in its own frame.

    The uncertainty is the same in every direction, so turning the axes doesn't
    change it. (The Earth's rotation adds the position's, times 7e-5/s, to that
    of a velocity relative to the Earth, which is left out.)
    """
    moved = axes.getTransformTo(inertial, date).transformPVCoordinates(
        PVCoordinates(
            *(Vector3D(*vector.tolist()) for vector in vectors),
            *[Vector3D.ZERO] * (2 - len(vectors)),
        )
    )
    if len(vectors) == 1:
        return Position(date, moved.getPosition(), *sigma, 1.0, satellite)
    return PV(date, moved.getPosition(), moved.getVelocity(), *sigma, 1.0, satellite)


def _to_orekit(measurements, forceenv, corrections=(), inertial=None):
    """Orekit's measurements, each with its row and quantities.

    Returns a list of ``(row, kind, measurement)``, in time order. A sighting
    gives one for each direction, range and range rate it has. An uncertainty that
    isn't given is 1 SI unit. The measurements have the effects that
    ``corrections`` names, so Orekit's estimates include them, except for
    aberration, which is removed from the values. ``inertial`` is the Orekit
    frame for positions, which must be the one that the orbit is propagated in.
    """
    if not len(measurements):
        return []
    dates = convert._abstime_to_okad(measurements.time)
    grounds = {
        name: _ground_station(station, forceenv, dates[0])
        for name, station in measurements.stations.items()
    }
    satellite = ObservableSatellite(0)
    axes = measurements.frame and frame.resolve_orekit_frame(measurements.frame)
    obs, sigma = _fields(measurements.obs), _fields(measurements.sigma)
    values, sigmas, present = {}, {}, {}
    for name, column in obs.items():
        unit = _UNITS[name]
        values[name] = getattr(column, "unmasked", column).to_value(unit)
        present[name] = ~_mask(column)
        sigmas[name] = np.ones(column.shape)
        if name in sigma:
            known = ~_mask(sigma[name])
            given = getattr(sigma[name], "unmasked", sigma[name]).to_value(unit)
            sigmas[name][known] = given[known]
    if "aberration" in corrections and "rtasc" in values:
        values["rtasc"], values["decl"] = _remove_aberration(
            values["rtasc"],
            values["decl"],
            _earth_velocity(measurements.time, dates, axes),
        )
    modifiers = {
        name: _modifiers(corrections, ground.getBaseFrame().getPoint().getAltitude())
        for name, ground in grounds.items()
    }
    second = measurements.second_station
    freq = measurements.transmit_freq
    if freq is not None:
        freq = getattr(freq, "unmasked", freq).to_value(u.Hz).tolist()
    result = []
    for row, station in enumerate(measurements.station):
        for kind in _KINDS:
            has = tuple(name for name in kind if name in values and present[name][row])
            if not has:
                continue
            if kind == _VECTORS:
                measurement = _orekit_position(
                    dates[row],
                    [values[name][row] for name in has],
                    [float(sigmas[name][row, 0]) for name in has],
                    satellite,
                    axes,
                    inertial,
                )
                result.append((row, has, measurement))
                continue
            if kind[0] in _TWO_STATIONS:
                measurement = _two_station_measurement(
                    kind[0],
                    (grounds[station], grounds[second[row]]),
                    dates[row],
                    float(values[kind[0]][row]),
                    float(sigmas[kind[0]][row]),
                    satellite,
                    freq and freq[row],
                )
            else:
                measurement = _orekit_measurement(
                    kind,
                    grounds[station],
                    dates[row],
                    [float(values[name][row]) for name in kind],
                    [float(sigmas[name][row]) for name in kind],
                    satellite,
                    axes,
                )
            if kind in modifiers[station]:
                measurement.addModifier(modifiers[station][kind])
            result.append((row, kind, measurement))
    return result


def _computed(measurements, states, forceenv, corrections=()):
    """What would be measured without noise, by quantity.

    ``states`` has the satellite's state at each measurement's time, when the
    station receives the signal. Orekit finds the earlier time the signal left
    the satellite. Values are NaN where there is no measurement.
    """
    result = {
        name: np.full(column.shape, np.nan) * _UNITS[name]
        for name, column in _fields(measurements.obs).items()
    }
    sighted = np.ones(len(measurements), bool)
    if "position" in result:
        sighted = _mask(measurements.obs["position"])
        known = states[~sighted].transform_to(measurements.frame)
        result["position"][~sighted] = known.position_vector
        if "velocity" in result:
            # Also where it wasn't measured, which the mask hides
            result["velocity"][~sighted] = known.velocity_vector
    rows = np.flatnonzero(sighted)
    spacecraft = {}
    for index, kind, measurement in _to_orekit(
        measurements[sighted], forceenv, corrections
    ):
        row = rows[index]
        if row not in spacecraft:
            spacecraft[row] = prop._to_spacecraft_state(states[row], forceenv)
        value = measurement.estimateWithoutDerivatives(
            [spacecraft[row]]
        ).getEstimatedValue()
        for name, number in zip(kind, value, strict=True):
            result[name][row] = float(number) * _UNITS[name]
    if "aberration" in corrections and "rtasc" in result:
        result["rtasc"], result["decl"] = (
            angle * u.rad
            for angle in _add_aberration(
                result["rtasc"].value,
                result["decl"].value,
                _earth_velocity(
                    measurements.time,
                    convert._abstime_to_okad(measurements.time),
                    frame.resolve_orekit_frame(measurements.frame),
                ),
            )
        )
    return result


def _add_noise(measurements, rng):
    """The same measurements, each with a Gaussian error of its uncertainty."""
    obs, sigma = _fields(measurements.obs), _fields(measurements.sigma)
    noisy = {
        name: column + rng.standard_normal(column.shape) * sigma[name]
        for name, column in obs.items()
    }
    for around, up in _DIRECTIONS.values():
        if up in noisy:
            # An error that carries the direction past the zenith, or a
            # celestial pole, comes down on the other side of the sky
            pole = np.sign(noisy[up]) * 90 * u.deg
            over = np.abs(noisy[up]) > 90 * u.deg
            noisy[up][over] = 2 * pole[over] - noisy[up][over]
            noisy[around][over] += 180 * u.deg
    return noisy


def _elevations(states, dates, station, forceenv):
    """The geometric elevation of each state from a station.

    Only that, for speed: most states are below the horizon.
    """
    topocentric = geog._topoframe(station, forceenv)
    inertial = frame.resolve_orekit_frame(states.frame)
    positions = states.position_vector.to_value(u.m).tolist()
    return (
        np.array(
            [
                topocentric.getElevation(Vector3D(*position), inertial, date)
                for position, date in zip(positions, dates, strict=True)
            ],
            dtype=float,
        )
        * u.rad
    )


def simulate(
    orbit,
    stations,
    duration,
    *,
    sigma,
    step,
    second_station,
    transmit_freq,
    forceenv,
    corrections,
    seed,
):
    """See `tellurion.od.simulate`."""
    kinds = {} if sigma is None else _sigma_by_quantity(sigma)
    if not kinds:
        raise ValueError(
            "sigma must name what the stations measure, such as "
            '{"angles": 20*u.arcsec, "rangerate": 5*u.cm/u.s}'
        )
    onboard = not set(kinds).isdisjoint(_VECTORS)
    if onboard and not set(kinds).issubset(_VECTORS):
        raise ValueError(
            "position and velocity are from the satellite, not from a station; "
            "simulate them separately, and add the two"
        )
    if onboard != (stations is None):
        raise ValueError(
            "position and velocity are from the satellite, so give None for stations"
            if onboard
            else "at least one station is required, for what it measures"
        )
    if onboard:
        stations = []
    else:
        stations = [stations] if isinstance(stations, Station) else list(stations)
        if not stations:
            raise ValueError("at least one station is required")
    for station in stations:
        _require_station(station)
    if len(_merge_stations(stations)) != len(stations):
        raise ValueError("the same station is given twice")
    _check_second(second_station, stations, kinds)
    if (transmit_freq is not None) != ("fdoa" in kinds):
        raise ValueError(
            "transmit_freq is the frequency that the satellite sends, for fdoa: give "
            "both or neither"
        )
    if any(np.ndim(value) for value in kinds.values()):
        raise ValueError("each sigma must be a single value, for every sighting")
    corrections = _check_corrections(corrections, kinds)
    duration, step = _seconds("duration", duration), _seconds("step", step)
    if step > duration:
        raise ValueError("step must not be longer than duration")
    forceenv = _od_environment(forceenv)
    rng = np.random.default_rng(seed)

    # A tolerance, so that rounding doesn't lose a last sample at the end
    steps = int(np.floor(duration / step * (1 + 1e-12)))
    states = prop.propagate(
        orbit, np.arange(steps + 1) * step * u.s, forceenv=forceenv, output="pvt"
    ).pvt()
    rows, seen = [], []
    dates = convert._abstime_to_okad(states.time)

    def sees(station):
        elev = _elevations(states, dates, station, forceenv)
        return elev >= station.minimum_elevation

    both = True if second_station is None else sees(second_station)
    for station in stations:
        above = np.flatnonzero(sees(station) & both)
        rows += above.tolist()
        seen += [station] * len(above)
    if onboard:
        seen = None
    elif not rows:
        raise ValueError(
            "the satellite is never above a station's minimum elevation at the "
            "times sampled"
            + ("" if second_station is None else ", and the second station's too")
            + "; try a longer duration, a shorter step or other stations"
        )
    else:
        order = np.argsort(rows, kind="stable")
        rows = np.asarray(rows)[order]
        seen = [seen[i] for i in order]
        states = states[rows]

    others = {"second_station": second_station, "transmit_freq": transmit_freq}
    # Placeholders for the values say what is measured
    blank = Measurements(
        states.time,
        seen,
        **others,
        **{name: np.ones(3) if name in _VECTORS else 1.0 for name in kinds},
    )
    exact = Measurements(
        states.time,
        seen,
        **others,
        **_computed(blank, states, forceenv, corrections),
        sigma=sigma,
    )
    return Measurements(
        states.time, seen, **others, **_add_noise(exact, rng), sigma=sigma
    )


def _check_second(second_station, stations, kinds):
    """Check that there is a second station if, and only if, it is of use."""
    pairs = [name for name in _TWO_STATIONS if name in kinds]
    if second_station is None:
        if pairs:
            raise ValueError(f"{pairs[0]} needs second_station, the other station")
        return
    if not pairs:
        raise ValueError(
            "second_station is only for " + ", ".join(_TWO_STATIONS) + ", and sigma "
            "has none of them"
        )
    _require_station(second_station)
    if len(_merge_stations([*stations, second_station])) == len(stations):
        raise ValueError("second_station is one of stations; give another one")


def _seconds(name, value):
    """A positive time interval, in seconds."""
    try:
        seconds = u.Quantity(value, u.s)
    except (TypeError, u.UnitConversionError) as exc:
        raise ValueError(
            f"{name} must be a length of time, such as 30*u.s or 12*u.hour"
        ) from exc
    if not seconds.isscalar or not np.isfinite(seconds) or seconds <= 0 * u.s:
        raise ValueError(f"{name} must be a single positive time")
    return seconds.value
