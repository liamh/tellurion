"""Measurements with Orekit: what would be measured of an orbit.

This converts `tellurion.od.Measurements` to and from Orekit's measurement
objects. None of it is public; `tellurion.od` has the functions to use.
"""

import astropy.units as u
import numpy as np
from jpype import JDouble

from tellurion.core.geog import Station
from tellurion.core.measurements import (
    _DIRECTIONS,
    _TWO_STATIONS,
    _VECTORS,
    Measurements,
    _fields,
    _mask,
    _merge_stations,
    _require_station,
    _sigma_by_quantity,
)
from tellurion.core.space_observer import SpaceObserver
from tellurion.ork import convert, ensure_orekit_initialized, force, frame, geog, prop
from tellurion.ork.corrections import (
    _APPLIES_TO,
    _add_aberration,
    _check_corrections,
    _delay_toward,
    _earth_velocity,
    _Ionosphere,
    _ionosphere_delay,
    _modifiers,
    _remove_aberration,
)
from tellurion.ork.parameters import (
    _AXES,
    _bias_modifiers,
    _check_bias,
    _station_drivers,
)
from tellurion.ork.space_observer import (
    _clear_of_earth,
    _Relay,
    _Trajectory,
    _with_reference_date,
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
from org.orekit.utils import CartesianDerivativesFilter, PVCoordinates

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
    "fourway_range": u.m,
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
    """Orekit's estimation station for a `~tellurion.Station`."""
    return _with_reference_date(GroundStation(geog._topoframe(station, forceenv)), date)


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


def _check_atmosphere(measurements, corrections):
    """Check that this wouldn't put an atmosphere around a satellite."""
    stations = measurements.stations
    obs = _fields(measurements.obs)
    for correction in {"troposphere", "ionosphere"} & set(corrections):
        for name in set(_TWO_STATIONS) & set(_APPLIES_TO[correction]) & set(obs):
            if name == "fourway_range":
                continue
            for row in np.flatnonzero(~_mask(obs[name])):
                for each in (measurements.station, measurements.second_station):
                    if isinstance(stations[each[row]], SpaceObserver):
                        raise ValueError(
                            f"the {correction!r} correction can't be used for {name} "
                            "with an observer in space"
                        )


def _to_orekit(
    measurements,
    forceenv,
    corrections=(),
    inertial=None,
    relays=None,
    bias=None,
    estimated=(),
):
    """Orekit's measurements, each with its row and quantities.

    Returns a list of ``(row, kind, measurement)``, in time order. A sighting
    gives one for each direction, range and range rate it has. An uncertainty that
    isn't given is 1 SI unit. The measurements have the effects that
    ``corrections`` names, so Orekit's estimates include them, except for
    aberration, which is removed from the values. ``inertial`` is the Orekit
    frame for positions, which must be the one that the orbit is propagated in.

    A four-way range is a two-way range from the relay. ``relays``, if given, is a
    dictionary to fill with the `_Relay` of each row that has one.

    ``bias`` has biases by station and quantity, in SI units, which are in Orekit's
    estimates too. ``estimated`` has the station and name of each parameter to
    estimate, as `_check_estimate` gives them.
    """
    if not len(measurements):
        return []
    _check_atmosphere(measurements, corrections)
    dates = convert._abstime_to_okad(measurements.time)
    stations = measurements.stations
    trajectories = {
        name: _Trajectory(station, measurements.time)
        for name, station in stations.items()
        if isinstance(station, SpaceObserver)
    }
    grounds = {
        name: trajectories[name].station(dates[0])
        if name in trajectories
        else _ground_station(station, forceenv, dates[0])
        for name, station in stations.items()
    }
    bias = {} if bias is None else bias
    biases = {}
    for name, ground in grounds.items():
        chosen = {quantity for station, quantity in estimated if station == name}
        drivers = _station_drivers(ground)
        for each in chosen & {"clock", *_AXES}:
            drivers[each].setSelected(True)
        values = bias.get(name, {})
        if "clock" in values:
            drivers["clock"].setValue(values["clock"])
        biases[name] = _bias_modifiers(name, values, chosen)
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
        name: {}
        if name in trajectories
        else _modifiers(corrections, ground.getBaseFrame().getPoint().getAltitude())
        for name, ground in grounds.items()
    }
    second = measurements.second_station
    freq = measurements.transmit_freq
    if freq is not None:
        freq = getattr(freq, "unmasked", freq).to_value(u.Hz).tolist()
    result = []

    def toward_relay(*leg):
        delay = _delay_toward(*leg) if "troposphere" in corrections else 0.0
        if "ionosphere" in corrections:
            delay += _ionosphere_delay(*leg, corrections["ionosphere"])
        return delay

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
            if kind == ("fourway_range",):
                relay = _Relay(
                    grounds[station],
                    grounds[second[row]],
                    dates[row],
                    force._view_environment(forceenv).celestial_frame,
                    None if station in trajectories else toward_relay,
                )
                if relays is not None:
                    relays[row] = relay
                measurement = Range(
                    trajectories[second[row]].station(
                        dates[row], label=f" {row}", received=relay.received
                    ),
                    True,
                    dates[row],
                    relay.twoway(float(values[kind[0]][row])),
                    float(sigmas[kind[0]][row]),
                    1.0,
                    satellite,
                )
            elif kind[0] in _TWO_STATIONS:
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
            if (
                "ionosphere" in corrections
                and kind[0] in _APPLIES_TO["ionosphere"]
                and kind != ("fourway_range",)
                and station not in trajectories
            ):
                pair = [station, second[row]] if kind[0] in _TWO_STATIONS else [station]
                measurement.addModifier(
                    _Ionosphere(
                        kind[0],
                        [grounds[name] for name in pair],
                        corrections["ionosphere"],
                        freq and freq[row],
                    )
                )
            if kind in biases[station]:
                measurement.addModifier(biases[station][kind])
            result.append((row, kind, measurement))
    return result


def _turn(inertial, axes, measurement):
    """Derivatives of a measured position, with any velocity, in its own frame."""
    jacobian = JDouble[6, 6]
    inertial.getTransformTo(
        frame.resolve_orekit_frame(axes), measurement.getDate()
    ).getJacobian(CartesianDerivativesFilter.USE_PV, jacobian)
    size = int(measurement.getDimension())
    return np.array(jacobian, dtype=float)[:size, :size]


def _computed(measurements, states, forceenv, corrections=(), bias=None):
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
    spacecraft, relays = {}, {}
    for index, kind, measurement in _to_orekit(
        measurements[sighted], forceenv, corrections, relays=relays, bias=bias
    ):
        row = rows[index]
        if row not in spacecraft:
            spacecraft[row] = prop._to_spacecraft_state(states[row], forceenv)
        value = measurement.estimateWithoutDerivatives(
            [spacecraft[row]]
        ).getEstimatedValue()
        if kind == ("fourway_range",):
            value = [value[0] + relays[index].legs(float(value[0]))]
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
    return _within_sky(noisy)


def _within_sky(columns):
    """The columns, with directions past the zenith on the other side of the sky.

    An error can carry a direction past the zenith, or a celestial pole.
    """
    for around, up in _DIRECTIONS.values():
        if up in columns:
            pole = np.sign(columns[up]) * 90 * u.deg
            over = np.abs(columns[up]) > 90 * u.deg
            columns[up][over] = 2 * pole[over] - columns[up][over]
            columns[around][over] += 180 * u.deg
    return columns


def _elevations(positions, inertial, dates, station, forceenv):
    """The geometric elevation from a station of each position, in meters.

    Only that, for speed: most of them are below the horizon.
    """
    topocentric = geog._topoframe(station, forceenv)
    return (
        np.array(
            [
                topocentric.getElevation(Vector3D(*position), inertial, date)
                for position, date in zip(positions.tolist(), dates, strict=True)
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
    bias,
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
        one = isinstance(stations, (Station, SpaceObserver))
        stations = [stations] if one else list(stations)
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
    bias = _check_bias(
        bias,
        {station.name: station for station in stations},
        {station.name: set(kinds) for station in stations},
    )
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

    inertial = frame.resolve_orekit_frame(states.frame)
    satellite = states.position_vector.to_value(u.m)
    radius = force._view_environment(forceenv).earth_radius.to_value(u.m)

    def sees(station, positions=satellite):
        if isinstance(station, SpaceObserver):
            own = _Trajectory(station, states.time).positions(dates, inertial)
            return _clear_of_earth(own, positions, radius)
        elev = _elevations(positions, inertial, dates, station, forceenv)
        return elev >= station.minimum_elevation

    both = True if second_station is None else sees(second_station)
    target = satellite
    if "fourway_range" in kinds:
        # A station needs to see the relay, and not the satellite
        target = _Trajectory(second_station, states.time).positions(dates, inertial)
    for station in [] if onboard else stations:
        above = np.flatnonzero(sees(station, target) & both)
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
        **_within_sky(_computed(blank, states, forceenv, corrections, bias)),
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
    if "fourway_range" in kinds:
        if len(kinds) > 1:
            raise ValueError(
                "fourway_range is measured when the station sees the relay, and not "
                "the satellite; simulate it separately, and add the two"
            )
        if not isinstance(second_station, SpaceObserver):
            raise ValueError(
                "fourway_range needs a relay in space, an od.SpaceObserver, as its "
                "second_station"
            )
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
