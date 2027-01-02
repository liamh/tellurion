"""A set of measurements of a satellite, for orbit determination."""

from collections.abc import Mapping

import astropy.units as u
import numpy as np
from astropy import constants
from astropy.time import Time
from astropy.timeseries import TimeSeries
from astropy.utils.masked import Masked

from tellurion.astro import time as atime, units
from tellurion.core.frame import FrameDescriptor, FrameKind
from tellurion.core.geog import Station, _require_station

# Each quantity that can be measured, with its kind of unit
_QUANTITIES = {
    "azim": "angle",
    "elev": "angle",
    "rtasc": "angle",
    "decl": "angle",
    "range": "length",
    "rangerate": "speed",
    "twoway_range": "length",
    "twoway_rangerate": "speed",
    "position": "length",
    "velocity": "speed",
}

# These are vectors, which a receiver on the satellite measures and not a station
_VECTORS = ("position", "velocity")

# These may be given as Doppler shifts. A signal is shifted once on each way
_DOPPLER = {"rangerate": 1, "twoway_rangerate": 2}

# How each is shown: angles to 0.4 or 0.04 arcsec, range to 0.1 m, rates to 1 mm/s
_FORMATS = {
    "azim": ".4f",
    "elev": ".4f",
    "rtasc": ".5f",
    "decl": ".5f",
    "range": ".4f",
    "rangerate": ".6f",
    "twoway_range": ".4f",
    "twoway_rangerate": ".6f",
    "position": ".4f",
    "velocity": ".6f",
}

# The two angles of a direction, and the key of ``sigma`` for its error on the
# sky. The first angle is around the sky, and the second from its equator
_DIRECTIONS = {"angles": ("azim", "elev"), "radec": ("rtasc", "decl")}

# The frames that directions and positions may be in, by name. Star catalogs are
# in the ICRS, whose axes the GCRF has
_FRAMES = {name: name for name in ("GCRF", "EME2000", "TEME", "TOD", "MOD")} | {
    "ICRS": "GCRF",
    "ICRF": "GCRF",
    "J2000": "EME2000",
}
_EARTH_FIXED = FrameDescriptor("Earth", "ITRF", FrameKind.BODY_FIXED)


class Measurements:
    """Measurements of one satellite.

    There is one row for each sighting: one station at one time. A sighting
    has azimuth and elevation, right ascension and declination, range, range
    rate, or any combination of them. A row can also be the satellite's own
    position, and velocity, from a receiver on board. Rows are kept in time
    order.

    Parameters
    ----------
    time : `~astropy.time.Time`
        When each sighting was made: a scalar or a one-dimensional series.
    station : `~tellurion.Station` or sequence of `~tellurion.Station`
        The station that made every sighting, or one station for each.
        Different stations must have different names. Leave it out for
        ``position`` and ``velocity``.
    azim, elev : Quantity, optional
        Azimuth, clockwise from north, and elevation above the horizon. They
        are given together.
    rtasc, decl : Quantity, optional
        Right ascension and declination of the satellite as seen from the
        station, as a telescope measures. They are given together.
    range : Quantity, optional
        One-way distance from the station to the satellite.
    rangerate : Quantity, optional
        One-way rate of change of range, positive when range increases. With
        ``transmit_freq``, it can be a Doppler shift instead.
    twoway_range : Quantity, optional
        The range from the time a signal takes from the station to the satellite
        and back, as a radar measures: half the distance the signal goes. Some
        data have the whole distance, which must be divided by two.
    twoway_rangerate : Quantity, optional
        The same for range rate: half the rate of change of that distance. With
        ``transmit_freq``, it can be a Doppler shift instead.
    position, velocity : Quantity, optional
        The satellite's position, or its position and velocity, in ``frame``, as
        a GPS receiver on board finds them. Each has three components, in an
        array of shape (3,) for one time or (n, 3) for n.
    sigma : dict, optional
        The 1-sigma uncertainty of the measurements, with any of the keys
        ``"angles"``, ``"radec"``, and the names of the other measurements, such
        as ``"range"``.
        ``"angles"`` is the pointing error on the sky, in any direction, of
        azimuth and elevation. It sets the uncertainty of elevation to that
        angle, and of azimuth to that angle divided by the cosine of the
        elevation, because lines of azimuth converge at the zenith.
        ``"radec"`` does the same for right ascension and declination. To set
        the two angles yourself, use ``"azim"`` and ``"elev"``, or ``"rtasc"``
        and ``"decl"``. ``"position"`` and ``"velocity"`` are the uncertainty of
        each component, the same for all three.
    frame : str or `~tellurion.FrameDescriptor`, optional
        The frame of ``rtasc`` and ``decl``, or of ``position`` and
        ``velocity``: ``"GCRF"``, the default, whose axes are those of star
        catalogs (the ICRS), ``"EME2000"``, ``"TEME"``, or the true (``"TOD"``)
        or mean (``"MOD"``) equator and equinox of date. Positions can also be
        in ``"ITRF"``, which turns with the Earth.
    transmit_freq : Quantity, optional
        The frequency that was transmitted, if ``rangerate`` or
        ``twoway_rangerate`` is a Doppler shift, in units of frequency: the
        received frequency minus the transmitted one. It is negative when the
        satellite moves away. The uncertainty is then a frequency too.

    Notes
    -----
    Right ascension and declination are the direction from the station to the
    satellite, in the frame's axes, without stellar aberration. Directions
    measured against the background stars include up to 21 arcseconds of it,
    from the Earth's motion around the Sun. `fit` allows for it with
    ``corrections="aberration"``.

    Doppler shifts are converted to range rates, as for a source and a receiver
    that move at ordinary speeds: a range rate *v* makes the received frequency
    1/(1 + v/c) of the transmitted one, and (1 - v/c)/(1 + v/c) on two ways.
    Relativity changes a one-way rate by up to about 0.1 m/s for a low satellite,
    nearly constant, as an error of the transmitter's frequency does too.
    If a transponder on the satellite changes the frequency by a known ratio,
    divide the received frequency by it first.

    Each measurement and uncertainty is a scalar, which applies to every
    sighting, or has one value for each. A number without a unit is in
    `~tellurion.prefunits`: degrees, kilometers or km/s. Where a sighting
    lacks a measurement that others have, use NaN or a masked value.

    Examples
    --------
    >>> import astropy.units as u
    >>> import tellurion as tell
    >>> from tellurion import od
    >>> maui = tell.Station(tell.lla(20.7 * u.deg, -156.3 * u.deg, 3 * u.km), "Maui")
    >>> times = tell.abstime("2026-01-01T09:38:30") + [0, 30] * u.s
    >>> tracking = od.Measurements(
    ...     times,
    ...     maui,
    ...     azim=[231, 228] * u.deg,
    ...     elev=[15, 20] * u.deg,
    ...     sigma={"angles": 20 * u.arcsec},
    ... )
    >>> tracking.obs["elev"]
    <Quantity [15., 20.] deg>
    """

    __hash__ = None

    def __init__(
        self,
        time,
        station=None,
        *,
        azim=None,
        elev=None,
        rtasc=None,
        decl=None,
        range=None,
        rangerate=None,
        twoway_range=None,
        twoway_rangerate=None,
        position=None,
        velocity=None,
        sigma=None,
        frame=None,
        transmit_freq=None,
    ):
        time = _time_series(time)
        rows = len(time)
        given = {
            "azim": azim,
            "elev": elev,
            "rtasc": rtasc,
            "decl": decl,
            "range": range,
            "rangerate": rangerate,
            "twoway_range": twoway_range,
            "twoway_rangerate": twoway_rangerate,
            "position": position,
            "velocity": velocity,
        }
        given = {name: value for name, value in given.items() if value is not None}
        if not given:
            raise ValueError(
                "at least one measurement is required: azim and elev, rtasc and "
                "decl, range, rangerate, twoway_range, twoway_rangerate or position"
            )
        names, stations = _observers(station, given, rows)
        if transmit_freq is not None:
            given, sigma = _from_doppler(given, sigma, transmit_freq)
        columns = {name: _column(name, value, rows) for name, value in given.items()}
        _check_values(columns)
        if frame is not None and not {"rtasc", "position"} & set(columns):
            raise ValueError(
                "frame is only for rtasc and decl, or position, which aren't given"
            )
        sigma = _sigma_columns(sigma, columns, rows)
        frame = _frame(frame, "position" in columns)
        self._set(time, names, columns, sigma, stations, frame)

    def _set(self, time, names, obs, sigma, stations, frame):
        """Hold valid columns, by name, in time order.

        A quantity that no sighting has is left out.
        """
        names = np.asarray(names, dtype=str)
        order = time.argsort(kind="stable")
        self._time = time[order]
        self._names = names[order]
        obs, sigma = (
            {
                name: columns[name][order]
                for name in _QUANTITIES
                if name in columns and not (len(names) and np.all(_mask(columns[name])))
            }
            for columns in (obs, sigma)
        )
        self._obs = _structured(obs)
        self._sigma = _structured(sigma) if sigma else None
        present = set(self._names.tolist())
        self._stations = {k: v for k, v in stations.items() if k in present}
        self._frame = frame if {"rtasc", "position"} & set(obs) else None

    @classmethod
    def _from_columns(cls, *args):
        new = cls.__new__(cls)
        new._set(*args)
        return new

    @property
    def time(self):
        """The `~astropy.time.Time` of each sighting."""
        return self._time.copy()

    @property
    def station(self):
        """The name of each sighting's station, as an array.

        It is empty for a position from the satellite itself.
        """
        return self._names.copy()

    @property
    def stations(self):
        """A dictionary of the stations, by name."""
        return dict(self._stations)

    @property
    def frame(self):
        """The frame of ``rtasc`` and ``decl``, and of ``position``.

        A `~tellurion.FrameDescriptor`, or None if there are none of them.
        """
        return self._frame

    @property
    def obs(self):
        """The measured values, as a structured `~astropy.units.Quantity`.

        Its fields are the quantities that were measured, with the names that
        they are given by, so ``obs["elev"]`` is the elevation of each sighting.
        ``position`` and ``velocity`` have three components. If a sighting
        lacks a measurement that others have, the quantity is masked there.
        """
        return self._obs.copy()

    @property
    def sigma(self):
        """The 1-sigma uncertainties, as a structured Quantity, or None.

        The fields have the same names as those of `obs`.
        """
        return None if self._sigma is None else self._sigma.copy()

    def __len__(self):
        return len(self._names)

    def __getitem__(self, item):
        """The selected sightings, as `Measurements`.

        Select with an integer, a slice, a list of integers or an array of
        booleans, such as ``tracking[tracking.obs["elev"] > 30*u.deg]``. A
        sighting for which a masked comparison has no answer is left out.
        """
        if isinstance(item, (int, np.integer)) and not isinstance(item, bool):
            if not -len(self) <= item < len(self):
                raise IndexError(
                    f"sighting {item} is out of range for {len(self)} sightings"
                )
            item = [item]
        elif not isinstance(item, slice):
            if isinstance(item, Masked):
                item = item.filled(False)
            item = np.asarray(item)
            if item.size == 0 and item.dtype.kind != "b":
                item = item.astype(int)
            if item.ndim != 1 or item.dtype.kind not in "biu":
                raise TypeError(
                    "select sightings with an integer, a slice, a list of "
                    "integers or an array of booleans"
                )
            if item.dtype.kind == "b" and len(item) != len(self):
                raise IndexError(
                    f"{len(item)} booleans were given for {len(self)} sightings"
                )
        return self._from_columns(
            self._time[item],
            self._names[item],
            {name: column[item] for name, column in _fields(self._obs).items()},
            {name: column[item] for name, column in _fields(self._sigma).items()},
            self._stations,
            self._frame,
        )

    def __add__(self, other):
        """Both sets of measurements, in time order."""
        if not isinstance(other, Measurements):
            return NotImplemented
        if self._frame and other._frame and self._frame != other._frame:
            raise ValueError(
                "these have directions or positions in different frames, "
                f"{self._frame.axes} and {other._frame.axes}; for positions, "
                "transform them first with a state's transform_to method"
            )
        sizes = (len(self), len(other))
        return self._from_columns(
            np.concatenate([self._time, other._time]),
            np.concatenate([self._names, other._names]),
            _join(_fields(self._obs), _fields(other._obs), sizes),
            _join(_fields(self._sigma), _fields(other._sigma), sizes),
            _merge_stations([*self._stations.values(), *other._stations.values()]),
            self._frame or other._frame,
        )

    def __eq__(self, other):
        if not isinstance(other, Measurements):
            return NotImplemented
        return (
            len(self) == len(other)
            and self._frame == other._frame
            and self._stations.keys() == other._stations.keys()
            and all(
                _same_station(station, other._stations[name])
                for name, station in self._stations.items()
            )
            and bool(np.all(self._time == other._time))
            and np.array_equal(self._names, other._names)
            and _equal(_fields(self._obs), _fields(other._obs))
            and _equal(_fields(self._sigma), _fields(other._sigma))
        )

    def __repr__(self):
        table = self.ephemeris(elapsed=False, reftime=None)
        return "\n".join([self._title(), *table.pformat(max_lines=25, max_width=-1)])

    def _repr_html_(self):
        table = self.ephemeris(elapsed=False, reftime=None)
        return f"<p>{self._title()}</p>{table._repr_html_()}"

    def _title(self):
        def count(number, noun):
            return f"{number} {noun}{'' if number == 1 else 's'}"

        positions = len(self) - int(np.sum(self._names != ""))
        parts = []
        if self._stations or not positions:
            parts.append(
                f"{count(len(self) - positions, 'sighting')} from "
                f"{count(len(self._stations), 'station')}"
            )
            if "rtasc" in self._obs.dtype.names:
                parts[0] += f", rtasc and decl in {self._frame.axes}"
        if positions:
            parts.append(f"{count(positions, 'position')} in {self._frame.axes}")
        return f"Measurements: {'; '.join(parts)}"

    def ephemeris(self, elapsed=True, reftime="epoch"):
        """Create an Astropy time series, as `PositionVelocityT.ephemeris` does.

        Parameters
        ----------
        elapsed : bool, optional
            If True (default), add a column with the time since the previous
            sighting.
        reftime : str or `~astropy.time.Time`, optional
            ``"epoch"`` (default) adds a column with the time since the first
            sighting. A time adds one with the time since then, and leaves out
            earlier sightings. None adds no column.

        Returns
        -------
        `~astropy.timeseries.TimeSeries`
            One row for each sighting, with its ``time``, the name of its
            ``station``, each measured quantity, and its uncertainty if given,
            such as ``range_sigma``. Its ``meta["stations"]`` is the
            dictionary of stations, and ``meta["frame"]`` is `frame`, if there
            are directions or positions in one.
        """
        obs, sigma = _fields(self._obs), _fields(self._sigma)
        columns, formats = {}, {}
        for name, column in obs.items():
            columns[name] = column
            formats[name] = _FORMATS[name]
            if name in sigma:
                columns[f"{name}_sigma"] = sigma[name]
                formats[f"{name}_sigma"] = ".4g"
        return _sighting_series(self, columns, formats, elapsed, reftime)

    def passes(self, gap=30 * u.min):
        """Split the measurements into passes over each station.

        Positions from the satellite itself are split in the same way, as if
        from one station.

        Parameters
        ----------
        gap : Quantity, optional
            A new pass begins when a station goes longer than this between
            sightings. The default, 30 minutes, suits low orbits. Use a
            longer time for a high orbit sighted less often than that.

        Returns
        -------
        list of `Measurements`
            One for each pass, in order of their first sightings.
        """
        gap = u.Quantity(gap, units.prefunits["time"])
        if not gap.isscalar or not gap > 0 * u.s:
            raise ValueError("gap must be a single positive time")
        found = []
        for name in np.unique(self._names):
            rows = np.flatnonzero(self._names == name)
            times = self._time[rows]
            breaks = np.flatnonzero((times[1:] - times[:-1]).to(u.s) > gap) + 1
            found += np.split(rows, breaks)
        return [self[rows] for rows in sorted(found, key=lambda rows: rows[0])]


def _sighting_series(measurements, columns, formats, elapsed, reftime):
    """A time series with these columns for each sighting."""
    time = measurements.time
    ts = TimeSeries(time=time)
    ts.meta["stations"] = measurements.stations
    if measurements.frame is not None:
        ts.meta["frame"] = measurements.frame
    ts["station"] = measurements.station
    for name, column in columns.items():
        ts[name] = column
        ts[name].info.format = formats[name]
    return _add_time_columns(ts, elapsed, reftime)


def _add_time_columns(ts, elapsed, reftime):
    """Add the time since the previous row, and since a reference time."""
    time = ts.time
    if elapsed:
        steps = [step.quantity_str for step in np.diff(time)]
        ts.add_column(["", *steps][: len(time)], index=1, name="elapsed")
    if reftime is not None and len(time):
        atime.fromtime(ts, reftime=reftime, copy=False)
    return ts


def _time_series(time):
    if not isinstance(time, Time):
        raise TypeError("time must be an Astropy Time, such as tell.abstime gives")
    if time.isscalar:
        time = time.reshape(1)
    if time.ndim != 1:
        raise ValueError("time must be a scalar or a one-dimensional series")
    if np.any(time.mask):
        raise ValueError("every sighting needs a time")
    return time


def _station_names(station, rows):
    """The station's name for each row, and the stations by name."""
    if isinstance(station, Station):
        return [station.name] * rows, {station.name: station}
    try:
        listed = list(station)
    except TypeError:
        listed = [station]
    for each in listed:
        _require_station(each)
    if len(listed) != rows:
        raise ValueError(
            f"{len(listed)} stations were given for {rows} times; give one "
            "station, or one for each time"
        )
    return [each.name for each in listed], _merge_stations(listed)


def _observers(station, given, rows):
    """The station's name for each row, and the stations by name.

    A receiver on the satellite has no station, and its name is empty.
    """
    vectors = [name for name in _VECTORS if name in given]
    if not vectors:
        if station is None:
            raise ValueError("station is required, for what it measured")
        return _station_names(station, rows)
    if len(vectors) < len(given):
        raise ValueError(
            "position and velocity are from the satellite, not from a station; make "
            "separate Measurements of them, and add the two"
        )
    if station is not None:
        raise ValueError(
            "position and velocity are from the satellite, so leave out station"
        )
    return [""] * rows, {}


def _merge_stations(stations):
    """Stations by name, which must tell different stations apart."""
    merged = {}
    for station in stations:
        known = merged.setdefault(station.name, station)
        if not _same_station(known, station):
            raise ValueError(
                f"two different stations are named {station.name!r}; give each "
                "station its own name"
            )
    return merged


def _same_station(first, second):
    return first is second or bool(np.all(first == second))


def _column(name, value, rows, *, unit=None, sigma=False):
    """A quantity with one value for each row, masked where it is missing.

    A value is a number, or a vector of three. ``sigma`` is for uncertainties,
    which have one number for each row in any case.
    """
    label = f"sigma for {name}" if sigma else name
    preferred = units.prefunits[_QUANTITIES[name]]
    mask = np.asarray(getattr(value, "mask", False))
    value = getattr(value, "unmasked", value)
    if isinstance(value, np.ma.MaskedArray):
        value = value.astype(float).filled(np.nan)
    try:
        value = u.Quantity(value, dtype=float)
        if value.unit == u.dimensionless_unscaled:
            value = value.value * preferred
        # A plain Quantity: a Longitude would wrap uncertainties
        value = u.Quantity(value.to(unit or value.unit), subok=False)
        value.to(preferred)
    except (TypeError, ValueError, u.UnitConversionError) as exc:
        raise ValueError(
            f"{label} must be in units of {_QUANTITIES[name]}, such as {preferred}"
        ) from exc
    mask = mask | np.isnan(value.value)
    vector = name in _VECTORS and not sigma
    if vector:
        if value.shape not in ((3,), (1, 3), (rows, 3)):
            raise ValueError(
                f"{label} has shape {value.shape} for {rows} times; give three "
                f"components for each time, of shape ({rows}, 3)"
            )
    elif value.shape not in ((), (1,), (rows,)):
        raise ValueError(
            f"{label} has shape {value.shape} for {rows} times; give one value, "
            "or one for each time"
        )
    shape = (rows, 3) if vector else (rows,)
    value = np.broadcast_to(value, shape, subok=True).copy()
    mask = np.broadcast_to(mask, shape)
    return _masked(value, mask.any(axis=1) if vector else mask)


def _masked(column, mask):
    """A column that is masked in these rows, with all of its components."""
    if not np.any(mask):
        return column
    mask = np.reshape(mask, (-1,) + (1,) * (column.ndim - 1))
    return Masked(column, mask=np.broadcast_to(mask, column.shape).copy())


def _mask(column):
    """Whether each row of a column is masked."""
    mask = np.broadcast_to(getattr(column, "mask", False), column.shape)
    return mask.any(axis=tuple(range(1, mask.ndim)))


def _present(column):
    """The values of a column that are not masked, as a plain Quantity."""
    return getattr(column, "unmasked", column)[~_mask(column)]


def _check_values(columns):
    """Check the measured values, and put them in the preferred units."""
    for around, up in _DIRECTIONS.values():
        if (around in columns) != (up in columns) or (
            around in columns and np.any(_mask(columns[around]) != _mask(columns[up]))
        ):
            raise ValueError(
                f"{around} and {up} must be given together for each sighting"
            )
    if "velocity" in columns and (
        "position" not in columns
        or np.any(_mask(columns["position"]) & ~_mask(columns["velocity"]))
    ):
        raise ValueError("velocity must be given with position")
    for name, column in columns.items():
        columns[name] = column.to(units.prefunits[_QUANTITIES[name]])
        if not np.all(np.isfinite(_present(columns[name]))):
            raise ValueError(f"{name} must be finite")
    for around, up in _DIRECTIONS.values():
        if around in columns:
            columns[around] = columns[around] % (360 * u.deg)
            if np.any(np.abs(_present(columns[up])) > 90 * u.deg):
                raise ValueError(f"{up} must be between -90 and 90 degrees")
    for name in ("range", "twoway_range"):
        if name in columns and np.any(_present(columns[name]) <= 0 * u.km):
            raise ValueError(f"{name} must be positive")
    empty = np.all([_mask(column) for column in columns.values()], axis=0)
    if np.any(empty):
        raise ValueError(
            f"sighting {np.flatnonzero(empty)[0]} has no measurement; leave it out"
        )


def _frame(frame, positions):
    """The descriptor of a frame for directions, or for positions."""
    name = "GCRF" if frame is None else frame
    if isinstance(frame, FrameDescriptor):
        name = frame.axes
    known = _FRAMES.get(name.strip().upper()) if isinstance(name, str) else None
    found = FrameDescriptor("Earth", known) if known else None
    if positions and isinstance(name, str) and name.strip().upper() == "ITRF":
        found = _EARTH_FIXED
    if found is None or (isinstance(frame, FrameDescriptor) and frame != found):
        raise ValueError(
            "frame must be 'GCRF', 'EME2000', 'TEME', 'TOD' or 'MOD', "
            + (
                "or 'ITRF', the frame of position"
                if positions
                else "the frame of rtasc and decl"
            )
            + f", not {frame!r}"
        )
    return found


def _from_doppler(given, sigma, transmit_freq):
    """The measurements and uncertainties, with Doppler shifts as range rates."""
    try:
        transmit_freq = u.Quantity(transmit_freq).to(u.Hz)
    except (TypeError, u.UnitConversionError) as exc:
        raise ValueError(
            "transmit_freq must be a frequency, such as 2.2*u.GHz"
        ) from exc
    if not np.all(np.isfinite(transmit_freq) & (transmit_freq > 0 * u.Hz)):
        raise ValueError("transmit_freq must be positive")
    given = dict(given)
    sigma = dict(sigma) if isinstance(sigma, Mapping) else sigma
    shifts = [name for name in _DOPPLER if _is_frequency(given.get(name))]
    if not shifts:
        raise ValueError(
            "transmit_freq is for a rangerate or twoway_rangerate that is a Doppler "
            "shift, in units of frequency"
        )
    for name in shifts:
        ratio = 1 + (given[name] / transmit_freq).to(u.one)
        if _DOPPLER[name] == 1:
            given[name] = (constants.c * (1 / ratio - 1)).to(u.km / u.s)
        else:
            given[name] = (constants.c * (1 - ratio) / (1 + ratio)).to(u.km / u.s)
        if isinstance(sigma, dict) and _is_frequency(sigma.get(name)):
            # The shift is such a small fraction that this is linear
            error = constants.c * sigma[name] / transmit_freq / _DOPPLER[name]
            sigma[name] = error.to(u.km / u.s)
    return given, sigma


def _is_frequency(value):
    unit = getattr(value, "unit", None)
    return unit is not None and unit.is_equivalent(u.Hz)


def _sigma_by_quantity(sigma):
    """``sigma`` by quantity, with the error of a direction given to both angles."""
    if not isinstance(sigma, Mapping):
        raise TypeError(
            'sigma must be a dictionary, such as {"angles": 20*u.arcsec, '
            '"range": 10*u.m}'
        )
    unknown = set(sigma) - {*_DIRECTIONS, *_QUANTITIES}
    if unknown:
        raise ValueError(
            f"sigma has no key {min(map(str, unknown))!r}; use 'angles', "
            "'radec', " + ", ".join(repr(name) for name in _QUANTITIES)
        )
    given = dict(sigma)
    for key, (around, up) in _DIRECTIONS.items():
        if key in given:
            if around in given or up in given:
                raise ValueError(
                    f"give sigma for {key!r}, or for {around!r} and {up!r}"
                )
            given[around] = given[up] = given.pop(key)
    return given


def _sigma_columns(sigma, columns, rows):
    """The uncertainty columns, masked where the measurement is missing."""
    if sigma is None:
        return {}
    given = _sigma_by_quantity(sigma)
    result = {}
    for name, value in given.items():
        if name not in columns:
            raise ValueError(f"sigma is given for {name}, which was not measured")
        column = _column(name, value, rows, sigma=True)
        good = _present(column)
        if not np.all(np.isfinite(good)) or np.any(good.value <= 0):
            raise ValueError(f"sigma for {name} must be positive and finite")
        mask = _mask(column) | _mask(columns[name])
        column = getattr(column, "unmasked", column)
        for key, (around, up) in _DIRECTIONS.items():
            if name == around and key in sigma:
                latitude = getattr(columns[up], "unmasked", columns[up])
                column = column / np.cos(latitude).value
        if name in _VECTORS:
            column = np.repeat(column[:, np.newaxis], 3, axis=1)
        result[name] = _masked(column, mask)
    return result


def _structured(columns):
    """One structured quantity from the columns, masked only if one is."""
    rows = len(next(iter(columns.values())))
    values, mask = (
        np.empty(
            rows, dtype=[(name, kind, col.shape[1:]) for name, col in columns.items()]
        )
        for kind in (float, bool)
    )
    for name, column in columns.items():
        values[name] = getattr(column, "unmasked", column).value
        mask[name] = np.broadcast_to(getattr(column, "mask", False), column.shape)
    unit = u.StructuredUnit(
        tuple(column.unit for column in columns.values()), names=tuple(columns)
    )
    quantity = u.Quantity(values, unit)
    if any(np.any(mask[name]) for name in columns):
        return Masked(quantity, mask=mask)
    return quantity


def _fields(quantity):
    """The fields of a structured quantity, by name; none for None."""
    if quantity is None:
        return {}
    return {name: quantity[name] for name in quantity.dtype.names}


def _join(first, second, sizes):
    """Join two sets of columns, masked where one set lacks the column."""
    joined = {}
    for name in first | second:
        known = first.get(name, second.get(name))
        joined[name] = np.concatenate(
            [
                Masked(columns[name].to(known.unit))
                if name in columns
                else Masked(
                    np.full((size, *known.shape[1:]), np.nan) * known.unit, mask=True
                )
                for columns, size in zip((first, second), sizes, strict=True)
            ]
        )
    return joined


def _equal(first, second):
    return first.keys() == second.keys() and all(
        np.array_equal(_mask(column), _mask(second[name]))
        and np.all(_present(column) == _present(second[name]))
        for name, column in first.items()
    )
