"""A set of ground-station measurements, for orbit determination."""

from collections.abc import Mapping

import astropy.units as u
import numpy as np
from astropy.time import Time
from astropy.timeseries import TimeSeries
from astropy.utils.masked import Masked

from tellurion.astro import time as atime, units
from tellurion.core.geog import Station, _require_station

# Each quantity a station can measure, with its kind of unit
_QUANTITIES = {
    "azim": "angle",
    "elev": "angle",
    "range": "length",
    "rangerate": "speed",
}

# How each is shown: angles to 0.4 arcsec, range to 0.1 m, rates to 1 mm/s
_FORMATS = {"azim": ".4f", "elev": ".4f", "range": ".4f", "rangerate": ".6f"}


class Measurements:
    """Measurements of one satellite from one or more ground stations.

    There is one row for each sighting: one station at one time. A sighting
    has azimuth and elevation, range, range rate, or any combination of them.
    Rows are kept in time order.

    Parameters
    ----------
    time : `~astropy.time.Time`
        When each sighting was made: a scalar or a one-dimensional series.
    station : `~tellurion.Station` or sequence of `~tellurion.Station`
        The station that made every sighting, or one station for each.
        Different stations must have different names.
    azim, elev : Quantity, optional
        Azimuth, clockwise from north, and elevation above the horizon. They
        are given together.
    range : Quantity, optional
        One-way distance from the station to the satellite.
    rangerate : Quantity, optional
        One-way rate of change of range, positive when range increases.
    sigma : dict, optional
        The 1-sigma uncertainty of the measurements, with any of the keys
        ``"angles"``, ``"azim"``, ``"elev"``, ``"range"`` and
        ``"rangerate"``. ``"angles"`` is the pointing error on the sky, in
        any direction. It sets the uncertainty of elevation to that angle,
        and of azimuth to that angle divided by the cosine of the elevation,
        because lines of azimuth converge at the zenith.

    Notes
    -----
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
        station,
        *,
        azim=None,
        elev=None,
        range=None,
        rangerate=None,
        sigma=None,
    ):
        time = _time_series(time)
        rows = len(time)
        names, stations = _station_names(station, rows)
        given = {"azim": azim, "elev": elev, "range": range, "rangerate": rangerate}
        columns = {
            name: _column(name, value, rows)
            for name, value in given.items()
            if value is not None
        }
        if not columns:
            raise ValueError(
                "at least one measurement is required: azim and elev, range or "
                "rangerate"
            )
        _check_values(columns)
        self._set(time, names, columns, _sigma_columns(sigma, columns, rows), stations)

    def _set(self, time, names, obs, sigma, stations):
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
        """The name of each sighting's station, as an array."""
        return self._names.copy()

    @property
    def stations(self):
        """A dictionary of the stations, by name."""
        return dict(self._stations)

    @property
    def obs(self):
        """The measured values, as a structured `~astropy.units.Quantity`.

        Its fields are the quantities that were measured, of ``azim``,
        ``elev``, ``range`` and ``rangerate``, so ``obs["elev"]`` is the
        elevation of each sighting. If a sighting lacks a measurement that
        others have, the quantity is masked there.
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
        )

    def __add__(self, other):
        """Both sets of measurements, in time order."""
        if not isinstance(other, Measurements):
            return NotImplemented
        sizes = (len(self), len(other))
        return self._from_columns(
            np.concatenate([self._time, other._time]),
            np.concatenate([self._names, other._names]),
            _join(_fields(self._obs), _fields(other._obs), sizes),
            _join(_fields(self._sigma), _fields(other._sigma), sizes),
            _merge_stations([*self._stations.values(), *other._stations.values()]),
        )

    def __eq__(self, other):
        if not isinstance(other, Measurements):
            return NotImplemented
        return (
            len(self) == len(other)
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

        return (
            f"Measurements: {count(len(self), 'sighting')} from "
            f"{count(len(self._stations), 'station')}"
        )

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
            dictionary of stations.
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
        for name in self._stations:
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
    ts["station"] = measurements.station
    for name, column in columns.items():
        ts[name] = column
        ts[name].info.format = formats[name]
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


def _column(name, value, rows, *, unit=None, label=None):
    """A quantity with one value for each row, masked where it is missing."""
    label = label or name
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
    if value.shape not in ((), (1,), (rows,)):
        raise ValueError(
            f"{label} has shape {value.shape} for {rows} times; give one value, "
            "or one for each time"
        )
    value = np.broadcast_to(value, (rows,), subok=True).copy()
    mask = np.broadcast_to(mask, (rows,)).copy()
    return Masked(value, mask=mask) if np.any(mask) else value


def _mask(column):
    return np.broadcast_to(getattr(column, "mask", False), column.shape)


def _present(column):
    """The values of a column that are not masked, as a plain Quantity."""
    return getattr(column, "unmasked", column)[~_mask(column)]


def _check_values(columns):
    """Check the measured values, and put them in the preferred units."""
    if ("azim" in columns) != ("elev" in columns) or (
        "azim" in columns and np.any(_mask(columns["azim"]) != _mask(columns["elev"]))
    ):
        raise ValueError("azim and elev must be given together for each sighting")
    for name, column in columns.items():
        columns[name] = column.to(units.prefunits[_QUANTITIES[name]])
        if not np.all(np.isfinite(_present(columns[name]))):
            raise ValueError(f"{name} must be finite")
    if "azim" in columns:
        columns["azim"] = columns["azim"] % (360 * u.deg)
        if np.any(np.abs(_present(columns["elev"])) > 90 * u.deg):
            raise ValueError("elev must be between -90 and 90 degrees")
    if "range" in columns and np.any(_present(columns["range"]) <= 0 * u.km):
        raise ValueError("range must be positive")
    empty = np.all([_mask(column) for column in columns.values()], axis=0)
    if np.any(empty):
        raise ValueError(
            f"sighting {np.flatnonzero(empty)[0]} has no measurement; leave it out"
        )


def _sigma_by_quantity(sigma):
    """``sigma`` with ``"angles"`` given as ``"azim"`` and ``"elev"``."""
    if not isinstance(sigma, Mapping):
        raise TypeError(
            'sigma must be a dictionary, such as {"angles": 20*u.arcsec, '
            '"range": 10*u.m}'
        )
    unknown = set(sigma) - {"angles", *_QUANTITIES}
    if unknown:
        raise ValueError(
            f"sigma has no key {min(map(str, unknown))!r}; use 'angles', "
            "'azim', 'elev', 'range' or 'rangerate'"
        )
    given = dict(sigma)
    if "angles" in given:
        if "azim" in given or "elev" in given:
            raise ValueError("give sigma for 'angles', or for 'azim' and 'elev'")
        given["azim"] = given["elev"] = given.pop("angles")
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
        column = _column(name, value, rows, label=f"sigma for {name}")
        good = _present(column)
        if not np.all(np.isfinite(good)) or np.any(good.value <= 0):
            raise ValueError(f"sigma for {name} must be positive and finite")
        mask = _mask(column) | _mask(columns[name])
        column = getattr(column, "unmasked", column)
        if name == "azim" and "angles" in sigma:
            elev = columns["elev"]
            column = column / np.cos(getattr(elev, "unmasked", elev)).value
        result[name] = Masked(column, mask=mask) if np.any(mask) else column
    return result


def _structured(columns):
    """One structured quantity from the columns, masked only if one is."""
    rows = len(next(iter(columns.values())))
    values = np.empty(rows, dtype=[(name, float) for name in columns])
    mask = np.empty(rows, dtype=[(name, bool) for name in columns])
    for name, column in columns.items():
        values[name] = getattr(column, "unmasked", column).value
        mask[name] = _mask(column)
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
        unit = (first.get(name, second.get(name))).unit
        joined[name] = np.concatenate(
            [
                Masked(columns[name].to(unit))
                if name in columns
                else Masked(np.full(size, np.nan) * unit, mask=True)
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
