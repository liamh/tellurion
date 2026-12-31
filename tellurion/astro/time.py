"""
AstroPy definitions
"""

import bisect
import collections.abc
import datetime
import numbers
import warnings

import astropy.table
import astropy.time
import astropy.timeseries
import astropy.units as u
import numpy as np

################################################################################
## Time
################################################################################

prefnumabstime = "mjd" # Preferred numerical format for absolute time

def abstime(ratimes, reftime="now"):
    """Convert ``ratimes``, which is a relative time (also known as
    "time delta" or "time interval"), or an absolute time, or an
    iterable of those things, into an absolute time
    (`~astropy.time.Time`) or a list of absolute times. If `reftime` is
    not provided, it defaults to the current time.

    Parameters
    ----------
    ratimes :  `str` as ISO8601 date/time, `int`, `float`, `~astropy.time.Time`, `~astropy.units.Quantity` with ``unit`` having physical dimension of ``time`` e.g., ``u.s``, `datetime`, :class:`numpy.datetime64`, or iterable
        The relative or absolute time(s) to convert.
    reftime : str or `~astropy.time.Time`, optional
        The reference time for relative times. A date string is interpreted
        in UTC. Default is ``"now"``.

    Returns
    -------
    astropy.time.Time
        The absolute time(s).

    Examples
    --------
    >>> import tellurion as tell
    >>> import astropy.units as u
    >>> import numpy as np
    >>> newyear = tell.abstime("2025-01-01T00:00:00")
    >>> prop5m1h = np.linspace(5.0*u.minute, 60.0*u.minute, 12)
    >>> tell.abstime(["2025-01-01T00:00:00", "2025-01-02T00:00:00"]).isot.tolist()
    ['2025-01-01T00:00:00.000', '2025-01-02T00:00:00.000']
    >>> tell.abstime(prop5m1h, newyear).isot[[0, -1]].tolist()
    ['2025-01-01T00:05:00.000', '2025-01-01T01:00:00.000']
    >>> tell.abstime(5*u.hour, "2025-01-01T00:00:00").isot
    '2025-01-01T05:00:00.000'
    >>> tell.abstime("12d 17hr 23min 33.1s", newyear).isot
    '2025-01-13T17:23:33.100'
    >>> tell.abstime([5*u.hour, "12d 17hr 23min 33.1s"], newyear).isot.tolist()
    ['2025-01-01T05:00:00.000', '2025-01-13T17:23:33.100']

    Using datetime objects:

    >>> import datetime
    >>> tell.abstime(datetime.datetime(2025, 4, 17, 22, 54, 8, 684006)).isot
    '2025-04-17T22:54:08.684'
    """
    if isinstance(reftime, str):
        if reftime=="now":
            reftime = astropy.time.Time(datetime.datetime.now(datetime.UTC), scale="utc")
        else:
            try:
                reftime = astropy.time.Time(reftime, scale="utc")
            except ValueError:
                raise ValueError(f"Cannot interpret reftime {reftime!r} as a date") from None
    if ratimes is None:  # no time, e.g. an untimed state
        return None
    if isinstance(ratimes, astropy.time.Time):
        return ratimes
    if isinstance(ratimes, (datetime.datetime, np.datetime64)):
        # Naive datetimes are UTC; aware ones are converted to UTC.
        return astropy.time.Time(ratimes, scale="utc")
    if isinstance(ratimes, str):
        try:
            return astropy.time.Time(ratimes, scale="utc")
        except ValueError:
            pass
        try:
            return abstime(astropy.time.TimeDelta(ratimes).to_value("sec")*u.s, reftime)
        except ValueError:
            raise ValueError(f"Cannot interpret string {ratimes!r} as a relative "
                             "or absolute time") from None
    if isinstance(ratimes, numbers.Real) and not isinstance(ratimes, (bool, np.bool_)):
        return abstime(float(ratimes)*u.s, reftime)
    if isinstance(ratimes, u.Quantity):
        return reftime + ratimes
    if isinstance(ratimes, collections.abc.Iterable):
        times = [abstime(t, reftime) for t in ratimes]
        if not times:
            raise ValueError("Cannot make an absolute time from an empty sequence")
        # np.concatenate keeps each time's full (two-part) precision and
        # converts them to the first one's scale.
        return np.concatenate([t.reshape(1) if t.isscalar else t.ravel()
                               for t in times])
    raise TypeError(f"Cannot interpret {type(ratimes).__name__} as a relative or "
                    "absolute time")

def time_concat(time1, time2):
    """Concatenate two Time objects or arrays of Time objects.

    Parameters
    ----------
    time1 : astropy.time.Time
        First time or array of times
    time2 : astropy.time.Time
        Second time or array of times

    Returns
    -------
    astropy.time.Time
        Concatenated times, in the scale and format of ``time1``, at full
        precision.
    """
    return np.concatenate([time.reshape(1) if time.isscalar else time.ravel()
                           for time in (time1, time2)])

def timesec(t):
    """Convert time quantities to seconds, or treat plain numbers as seconds.

    Parameters
    ----------
    t : number, `~astropy.units.Quantity`, or iterable
        A number in seconds, a time quantity, or an iterable of these.

    Returns
    -------
    float or list
        Seconds as a Python number, or a list of converted values for an
        iterable or array quantity.

    Examples
    --------
    >>> import tellurion as tell
    >>> import astropy.units as u
    >>> tell.timesec([2*u.min, 3])
    [120.0, 3.0]
    """
    if type(t) is u.Quantity and u.get_physical_type(t) == "time":
        pt = t.si.value.tolist() # convert to seconds and get the value_unit
    elif isinstance(t, collections.abc.Iterable):
        return [timesec(i) for i in t]
    else:
        pt = float(t) # assume seconds
    return(pt)

def tc(t):
    """Convert a u.Quantity with physical dimension time to a string
    of duration (time interval) components; this is the inverse of
    tq().

    Parameters
    ----------
    t : u.Quantity
        A quantity with time dimension.

    Returns
    -------
    str
        Duration string with components (days, hours, minutes, seconds).

    Examples
    --------
    >>> import tellurion as tell
    >>> import astropy.units as u
    >>> tell.tc(tell.tq('12d 17hr 23min 33.1s'))
    '12d 17hr 23min 33.1s'
    >>> tell.tc(123456*u.s)
    '1d 10hr 17min 36.0s'
    """
    return astropy.time.TimeDelta(t).quantity_str

def tq(compstr):
    """Convert a string of duration (time interval) components to a
    u.Quantity with physical dimension time; this is the inverse of
    tc().

    Parameters
    ----------
    compstr : str
        Duration string with components (e.g., '12d 17hr 23min 33.1s').

    Returns
    -------
    u.Quantity
        Time quantity in seconds.

    Examples
    --------
    >>> import tellurion as tell
    >>> import astropy.units as u
    >>> tell.tq('12d 17hr 23min 33.1s')
    <Quantity 1099413.1 s>
    >>> tell.tq(tell.tc(123456*u.s))
    <Quantity 123456. s>
    """
    return astropy.time.TimeDelta(compstr).to_value("sec")*u.s

################################################################################
## Time
################################################################################

def _time_to_array_method(self, format=prefnumabstime, scale=None):
    warnings.warn(
        "Time.to_array is deprecated; use t.to_value(format), or t.mjd for the default.",
        DeprecationWarning, stacklevel=2,
    )
    return to_array(self, format, scale)

astropy.time.Time.to_array = _time_to_array_method

def to_array(tms, format=prefnumabstime, scale=None):
    """Convert the absolute time(s) to a Numpy array using the
    specified format to convert absolute times to a float.

    Parameters
    ----------
    tms :  astropy.time.Time
        The time or times to convert.
    format : str, optional
        The time format for conversion. Common formats include ``'mjd'``
        (Modified Julian Date), ``'jd'`` (Julian Date), ``'unix'`` (Unix
        timestamp), ``'gps'``
        (GPS seconds), ``'plot_date'`` (Matplotlib plot date). See the
        `astropy.time.Time formats documentation
        <https://docs.astropy.org/en/stable/time/index.html#time-format>`_
        for a complete list.  Default is ``'mjd'``.
    scale : str, optional
        The time scale to write the values in, such as ``'utc'`` or
        ``'tt'``. Default is the time's own scale. The array does not record
        the scale, so read it back with the same ``scale`` in `from_array`.

    Returns
    -------
    numpy.ndarray
        Array of time values in the specified format.

    Notes
    -----
    Each value is one float, whereas `~astropy.time.Time` uses two. A
    round trip through `from_array` can lose precision: for example, MJD
    may be off by a fraction of a microsecond. Keep the `~astropy.time.Time`
    when that precision matters.

    Examples
    --------
    >>> import tellurion as tell
    >>> import astropy.time
    >>> t = astropy.time.Time('2025-01-01T00:00:00')
    >>> tell.to_array(t, format='mjd')
    array([60676.])
    >>> tell.to_array(t, format='jd')
    array([2460676.5])
    """
    if scale is not None:
        tms = getattr(tms, scale)
    return np.atleast_1d(tms.to_value(format))

def from_array(array, format=prefnumabstime, scale="utc"):
    """Convert the absolute time(s) from a Numpy array using the
    specified format to convert absolute times from a float.

    Parameters
    ----------
    array : numpy.ndarray
        The numerical time value(s).
    format : str, optional
        The time format for conversion. Common formats include ``'mjd'``
        (Modified Julian Date), ``'jd'`` (Julian Date), ``'unix'`` (Unix
        timestamp), ``'cxcsec'`` (Chandra X-ray Center seconds), ``'gps'``
        (GPS seconds), ``'plot_date'`` (Matplotlib plot date). See the
        `astropy.time.Time formats documentation
        <https://docs.astropy.org/en/stable/time/index.html#time-format>`_
        for a complete list.  Default is ``'mjd'``.
    scale : str, optional
        The time scale the values are in, and of the result. Default is
        ``'utc'``. For formats counted from a fixed epoch, such as
        ``'gps'`` or ``'unix'``, the values keep their meaning and only the
        result is expressed in ``scale``.

    Returns
    -------
    astropy.time.Time
        The time(s), in ``scale``, shown in ISO format. The values are
        used as given, with no rounding.

    Notes
    -----
    Values from `to_array` have only one float per time, unlike the two
    used by `~astropy.time.Time`. A round trip in MJD can therefore be off
    by a fraction of a microsecond. Keep the original `~astropy.time.Time`
    when that precision matters.

    Examples
    --------
    >>> import tellurion as tell
    >>> import numpy as np
    >>> tell.from_array(np.array([60310.]), format='mjd')
    <Time object: scale='utc' format='isot' value=['2024-01-01T00:00:00.000']>
    >>> tell.from_array(np.array([2460310.5]), format='jd')
    <Time object: scale='utc' format='isot' value=['2024-01-01T00:00:00.000']>
    """
    times = astropy.time.Time(array, format=format, scale=scale)
    times.format = "isot"
    return times

################################################################################
## Time series and Tables
################################################################################

def striptime(ts):
    """Remove the time column from a TimeSeries and return a plain Table.

    Parameters
    ----------
    ts : astropy.timeseries.TimeSeries
        Time series whose non-time columns are retained.

    Returns
    -------
    astropy.table.Table
        Table containing the non-time columns.

    Examples
    --------
    >>> import tellurion as tell
    >>> from astropy.timeseries import TimeSeries
    >>> ts = TimeSeries(time=['2025-01-01'], data={'value': [1]})
    >>> tell.striptime(ts).colnames
    ['value']
    """
    return astropy.table.Table([ts[k] for k in ts.keys()[1:None]])

def hcat(ts1, ts2):
    """Concatenate time series by adding columns from another time series.

    Parameters
    ----------
    ts1, ts2 : astropy.timeseries.TimeSeries
        Series to combine horizontally, with the same number of rows.

    Returns
    -------
    astropy.table.Table
        Combined columns, using the times from ``ts1``.

    Warns
    -----
    UserWarning
        If the times are not all equal.

    Examples
    --------
    >>> import tellurion as tell
    >>> from astropy.timeseries import TimeSeries
    >>> first = TimeSeries(time=['2025-01-01'], data={'a': [1]})
    >>> second = TimeSeries(time=['2025-01-01'], data={'b': [2]})
    >>> tell.hcat(first, second).colnames
    ['time', 'a', 'b']
    """
    if not(all(ts1['time'].__eq__(ts2['time']))):
        warnings.warn("Times are not all equal; using times from first set")
    return astropy.table.hstack([ts1, striptime(ts2)])

def fromtime(ts, reftime='now', label = 'from now', copy = True):
    """Select rows at or after a reference time and add elapsed durations.

    Parameters
    ----------
    ts : astropy.timeseries.TimeSeries
        Time series sorted by time.
    reftime : astropy.time.Time or str, optional
        Reference time, ``'now'`` (the default), or ``'epoch'`` for the
        first time in the series.
    label : str, optional
        Name of the elapsed-time column, default ``'from now'``. The
        ``'epoch'`` reference overrides this with ``'from epoch'``.
    copy : bool, optional
        If true (default), return a copy; otherwise modify ``ts`` in place.

    Returns
    -------
    astropy.timeseries.TimeSeries
        Selected rows with a duration-string column after the time column.
        An existing column with the same label is replaced.

    Examples
    --------
    >>> import tellurion as tell
    >>> from astropy.timeseries import TimeSeries
    >>> ts = TimeSeries(time=['2025-01-01', '2025-01-02'], data={'value': [1, 2]})
    >>> result = tell.fromtime(ts, reftime='epoch')
    >>> result['from epoch'].tolist()
    ['0.0s', '1d']
    """
    if reftime=='now':
        reftime = abstime(0)
    elif reftime=='epoch':
        reftime=ts.time[0]
        label='from epoch'
    if copy:
        newts = ts.copy()
    else:
        newts = ts
    rowstart = bisect.bisect_left(newts.time, reftime)
    newts.remove_rows(slice(0, rowstart))
    newcol = astropy.table.Column((newts.time - reftime).quantity_str, name = label)
    if label in newts.keys():
        newts.remove_column(label)
    newts.add_column(newcol, index=1)
    return newts

def _fromtime_method(self, reltime):
    """Extract a portion of the time series relative to its start or end time.

    If `reltime` > 0, start at that time past the start time of the table.
    If `reltime` < 0, start at abs(`reltime`) before the end time of the table.

    Parameters
    ----------
    reltime : u.Quantity
        Relative time offset. Positive values are relative to the start,
        negative values are relative to the end.

    Returns
    -------
    astropy.timeseries.TimeSeries
        Time series starting from the specified relative time with an
        elapsed time column.

    Examples
    --------
    Get time series starting 12 hours from the beginning:

    >>> import tellurion as tell
    >>> import astropy.units as u
    >>> from astropy.timeseries import TimeSeries
    >>> ts = TimeSeries(time=['2025-01-01', '2025-01-02', '2025-01-03'])
    >>> tell.fromtime(ts, reftime=ts.time[0] + 12*u.hour).time.isot.tolist()
    ['2025-01-02T00:00:00.000', '2025-01-03T00:00:00.000']

    Get time series starting 1 hour before the end:

    >>> tell.fromtime(ts, reftime=ts.time[-1] - 1*u.h).time.isot.tolist()
    ['2025-01-03T00:00:00.000']
    """
    warnings.warn(
        "TimeSeries.fromtime is deprecated; use ts[ts.time >= start], or tell.fromtime "
        "to keep the elapsed-time column.",
        DeprecationWarning, stacklevel=2,
    )
    if reltime > 0:
        return fromtime(self, abstime(reltime, self.time[0]),
                       'from start+' + reltime.to_string())
    else:
        return fromtime(self, abstime(reltime, self.time[-1]),
                       'from end' + reltime.to_string())

# Attach the method to the class
astropy.timeseries.TimeSeries.fromtime = _fromtime_method

def _components_method(self, column, remove=True):
    """Replace a 3-vector column with three scalar component columns.

    Splits a column containing 3-vectors into three separate columns
    with ' x', ' y', and ' z' suffixes so that all components may be
    viewed individually.

    Parameters
    ----------
    column : str
        Name of the column containing 3-vectors to split.
    remove : bool, optional
        If ``True``, remove the original vector column after splitting.
        Default is ``True``.

    Examples
    --------
    >>> import tellurion
    >>> from astropy.timeseries import TimeSeries
    >>> ts = TimeSeries(time=['2025-01-01'], data={'position': [[1, 2, 3]]})
    >>> ts['position'][:, 0].tolist()
    [1]
    """
    warnings.warn(
        'TimeSeries.components is deprecated; index the column, e.g. ts["position"][:, 0].',
        DeprecationWarning, stacklevel=2,
    )
    # Split the 3-vector into three separate columns
    self[column[0:3]+' x'] = self[column][:, 0]
    self[column[0:3]+' y'] = self[column][:, 1]
    self[column[0:3]+' z'] = self[column][:, 2]
    # Optionally remove the original column
    if remove:
        self.remove_column(column)

astropy.timeseries.TimeSeries.components = _components_method
