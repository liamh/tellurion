"""The uncertainty of a state, as a covariance matrix."""

import astropy.units as u
import numpy as np
from astropy.timeseries import TimeSeries

from tellurion.core.fit import _parameter_unit, _si
from tellurion.core.frame import FrameDescriptor, FrameKind
from tellurion.core.posvel import PositionVelocityT

_CARTESIAN = ("x", "y", "z", "vx", "vy", "vz")
# Axes that move with the satellite, as `tellurion.lvlh` and `tellurion.ntw` have
_LOCAL = {"LVLH", "NTW"}
# The elements of each kind, as in an element set
_ELEMENTS = {
    "kepler": ("sma", "ecc", "inc", "argper", "raan", "ma"),
    "equinoctial": ("sma", "ex", "ey", "hx", "hy", "ml"),
    "circular": ("sma", "cex", "cey", "inc", "raan", "mla"),
}
_ANGLES = {"inc", "argper", "raan", "ma", "ml", "mla"}
_FRAMES = {
    name: FrameDescriptor("Earth", name)
    for name in ("EME2000", "GCRF", "TEME", "TOD", "MOD")
} | {"ITRF": FrameDescriptor("Earth", "ITRF", FrameKind.BODY_FIXED)}


class Covariance:
    """The uncertainty of a state, or of a series of states.

    A covariance matrix has the square of the uncertainty of each component on
    its diagonal. The rest says how the errors of the components go together.

    Parameters
    ----------
    state : `~tellurion.PositionVelocityT`
        The state that is uncertain, with its time and its frame, or a series of
        n states.
    matrix : array-like
        The 6×6 matrix, or n of them, of shape (n, 6, 6). Rows and columns are in
        the order x, y, z, vx, vy, vz, in meters and meters per second, or as
        ``form`` has them.
    form : str or `~tellurion.FrameDescriptor`, optional
        What ``matrix`` is the covariance of, with the names that `to` uses. By
        default, the state's components in its own frame.

    Examples
    --------
    >>> import numpy as np
    >>> import astropy.units as u
    >>> import tellurion as tell
    >>> from tellurion import od
    >>> state = tell.sample_orbit("leo2").pvt()
    >>> covariance = od.Covariance(state, np.diag([10, 10, 10, 0.01, 0.01, 0.01]) ** 2)
    >>> print(covariance.sigma["position"])
    [10. 10. 10.] m
    >>> later = covariance.propagate(3 * u.hour).to("LVLH")
    >>> print(later.sigma["position"].round(-1))
    [ 20. 510.  10.] m
    """

    __hash__ = None

    def __init__(self, state, matrix, form=None, *, _parameters=()):
        if not isinstance(state, PositionVelocityT) or state.time is None:
            raise TypeError(
                "state must be a PositionVelocityT with a time, such as tell.pvtcart "
                "makes; an element set's pvt() method gives one"
            )
        matrix = np.array(matrix, dtype=float)
        size = 6 + len(_parameters)
        shape = (size, size) if state.isscalar else (len(state), size, size)
        if matrix.shape != shape:
            raise ValueError(f"the matrix must have shape {shape}, not {matrix.shape}")
        _check_matrix(matrix)
        self._state = state
        self._parameters = tuple(_parameters)
        self._form = _form(form)
        # In the state's own frame too, which the other forms are made from
        self._own = matrix
        if self._form is not None:
            inverse = np.linalg.inv(self._jacobian(self._form))
            self._own = _transformed(inverse, matrix)
        self._matrix = matrix

    @classmethod
    def _from_own(cls, state, own, form, parameters):
        """From the matrix in the state's own frame, whatever the form."""
        new = cls(state, own, _parameters=parameters)
        new._form = form
        if form is not None:
            new._matrix = _transformed(new._jacobian(form), own)
        return new

    def _jacobian(self, form):
        """Derivatives of a form with respect to the state in its own frame."""
        # Imported here: it starts Java
        from tellurion.ork import covariance  # noqa: PLC0415

        states = [self._state] if self._state.isscalar else self._state
        size = 6 + len(self._parameters)
        result = np.zeros((len(states), size, size))
        result[:] = np.eye(size)
        for row, state in enumerate(states):
            result[row, :6, :6] = covariance.jacobian(state, form)
        return result[0] if self._state.isscalar else result

    @property
    def state(self):
        """The state that is uncertain, or the series of them."""
        return self._state

    @property
    def time(self):
        """The time of the state or states."""
        return self._state.time

    @property
    def form(self):
        """What the matrix is the covariance of, such as ``"LVLH"``."""
        form = self._state.frame if self._form is None else self._form
        if isinstance(form, FrameDescriptor):
            return form.axes
        return form or "the state's frame"

    @property
    def names(self):
        """The name of each row and column of `matrix`."""
        return (*_ELEMENTS.get(self._form_name, _CARTESIAN), *self._parameters)

    @property
    def _form_name(self):
        return self._form if isinstance(self._form, str) else None

    @property
    def matrix(self):
        """The matrix, as an array without units.

        It is in meters, seconds and radians, in the order of `names`. For a
        series of n states, there are n of them, along the first axis.
        """
        return self._matrix.copy()

    def __array__(self, dtype=None, copy=None):
        return np.array(self._matrix, dtype=dtype)

    @property
    def sigma(self):
        """The 1-sigma uncertainties, as a structured Quantity.

        They are the square roots of the diagonal. The fields are ``position``
        and ``velocity``, each with three components, or the names of the
        elements. What else a fit estimated adds its name, such as ``dragcoef`` or
        ``Maui range_bias``.
        """
        # Rounding can leave a tiny negative variance
        deviations = np.sqrt(
            np.clip(np.diagonal(self._matrix, axis1=-2, axis2=-1), 0, None)
        )
        if self._form_name in _ELEMENTS:
            columns = {
                name: (
                    deviations[..., index] * _si_unit(name),
                    u.deg if name in _ANGLES else _si_unit(name),
                )
                for index, name in enumerate(_ELEMENTS[self._form_name])
            }
        else:
            columns = {
                "position": (deviations[..., :3] * u.m, u.m),
                "velocity": (deviations[..., 3:6] * u.m / u.s, u.m / u.s),
            }
        for index, name in enumerate(self._parameters, start=6):
            unit = _parameter_unit(name)
            columns[name] = (deviations[..., index] * _si(unit), unit)
        values = np.empty(
            deviations.shape[:-1],
            dtype=[
                (name, float, column.shape[deviations.ndim - 1 :])
                for name, (column, _) in columns.items()
            ],
        )
        for name, (column, unit) in columns.items():
            values[name] = column.to_value(unit)
        units = tuple(unit for _, unit in columns.values())
        return u.Quantity(values, u.StructuredUnit(units, names=values.dtype.names))

    @property
    def correlation(self):
        """The correlation matrix: each covariance divided by the two sigmas.

        It is between -1 and 1. Near 0, the errors of two components are
        unrelated. Near ±1, one nearly determines the other.
        """
        deviations = np.sqrt(np.diagonal(self._matrix, axis1=-2, axis2=-1))
        scale = deviations[..., np.newaxis, :] * deviations[..., np.newaxis]
        with np.errstate(divide="ignore", invalid="ignore"):
            return self._matrix / scale

    def to(self, form):
        """The covariance of the same state in another form.

        Parameters
        ----------
        form : str or `~tellurion.FrameDescriptor`
            One of:

            - ``"LVLH"``, the radial, along-track and cross-track axes of
              `tellurion.lvlh`, or ``"NTW"``, the axes of `tellurion.ntw`. They
              turn with the satellite, and the velocity is relative to them.
            - ``"kepler"``, ``"equinoctial"`` or ``"circular"``, for orbital
              elements, with the names they have in an element set.
            - ``"EME2000"``, ``"GCRF"``, ``"TEME"``, ``"TOD"``, ``"MOD"`` or
              ``"ITRF"``, or the descriptor of another frame, for the
              components in it.

        Returns
        -------
        `Covariance`
            With the same ``state``.

        Notes
        -----
        The conversion is linear, so it holds for errors that are small
        compared with the orbit. Kepler elements don't suit a nearly circular
        or equatorial orbit, where small errors turn the perigee or the node a
        long way. Use the other elements there.

        Examples
        --------
        >>> import numpy as np
        >>> import tellurion as tell
        >>> from tellurion import od
        >>> state = tell.sample_orbit("leo2").pvt()
        >>> covariance = od.Covariance(state, np.diag([9, 9, 9, 1e-4, 1e-4, 1e-4]))
        >>> elements = covariance.to("kepler")
        >>> elements.names
        ('sma', 'ecc', 'inc', 'argper', 'raan', 'ma')
        >>> elements.sigma["inc"].unit
        Unit("deg")
        """
        return self._from_own(self._state, self._own, _form(form), self._parameters)

    def propagate(self, times, *, forceenv=None, noise=None):
        """The uncertainty at other times.

        The state is propagated with its state transition matrix, which says
        how errors grow along the orbit.

        Parameters
        ----------
        times : `~astropy.units.Quantity` or `~astropy.time.Time`
            One time or several, as `tellurion.propagate` takes them: a time
            since the state's, or an absolute one.
        forceenv : `~tellurion.ForceEnvironment`, optional
            The forces, as for `tellurion.propagate`. The default is two-body
            motion. Errors grow much the same with more forces, but the state
            itself needs them. For a fit, use its ``forceenv``.
        noise : `~astropy.units.Quantity`, optional
            The process noise, for forces that aren't in ``forceenv``, as in
            `kalman`. By default there is none.

        Returns
        -------
        `Covariance`
            One with a series of states for several times, in the same form.

        Examples
        --------
        >>> import numpy as np
        >>> import astropy.units as u
        >>> import tellurion as tell
        >>> from tellurion import od
        >>> state = tell.sample_orbit("leo2").pvt()
        >>> covariance = od.Covariance(state, np.diag([9, 9, 9, 1e-4, 1e-4, 1e-4]))
        >>> covariance.propagate([1, 2, 3] * u.hour).sigma["position"].shape
        (3, 3)
        """
        if not self._state.isscalar:
            raise ValueError(
                "propagate takes the covariance of one state; select it first, as in "
                "covariance[-1]"
            )
        # Imported here: it starts Java
        from tellurion.ork import covariance  # noqa: PLC0415

        states, matrices = covariance.propagate(
            self._state, self._own, self._parameters, times, forceenv, noise
        )
        return self._from_own(states, matrices, self._form, self._parameters)

    def ephemeris(self, elapsed=True, reftime="epoch"):
        """Create an Astropy time series of the uncertainties.

        Parameters
        ----------
        elapsed, reftime : optional
            Which time columns to add, as in `Measurements.ephemeris`.

        Returns
        -------
        `~astropy.timeseries.TimeSeries`
            One row for each state, with its ``time`` and the fields of `sigma`,
            such as ``position_sigma``.
        """
        from tellurion.core.measurements import _add_time_columns  # noqa: PLC0415

        sigma = self.sigma
        time = self.time
        if self._state.isscalar:
            time, sigma = time.reshape(1), sigma.reshape(1)
        ts = TimeSeries(time=time)
        for name in sigma.dtype.names:
            ts[f"{name}_sigma"] = sigma[name]
            ts[f"{name}_sigma"].info.format = ".4g"
        ts.meta["form"] = self.form
        return _add_time_columns(ts, elapsed, reftime)

    def __len__(self):
        if self._state.isscalar:
            raise TypeError("this is the covariance of one state, and has no length")
        return len(self._state)

    def __getitem__(self, index):
        """The covariance of the selected states of a series."""
        if self._state.isscalar:
            raise TypeError(
                "this is the covariance of one state; for an entry of its matrix, use "
                "covariance.matrix[row, column]"
            )
        new = self._from_own(
            self._state[index], self._own[index], None, self._parameters
        )
        new._form, new._matrix = self._form, self._matrix[index].copy()
        return new

    def __eq__(self, other):
        if not isinstance(other, Covariance):
            return NotImplemented
        return (
            self._form == other._form
            and self._parameters == other._parameters
            and bool(np.all(self._state == other._state))
            and np.array_equal(self._matrix, other._matrix)
        )

    def __repr__(self):
        sigma = self.sigma
        if not self._state.isscalar:
            return (
                f"Covariance: {len(self)} states from {self.time[0]} to "
                f"{self.time[-1]}, {self.form}"
            )
        lines = [f"Covariance at {self.time}, {self.form}, 1-sigma uncertainty:"]
        lines += [
            f"  {name}: {sigma[name].to_string(formatter='.4g')}"
            for name in sigma.dtype.names
        ]
        return "\n".join(lines)


def _form(form):
    """A form's name, or its frame's descriptor."""
    if form is None or isinstance(form, FrameDescriptor):
        return form
    if isinstance(form, str):
        for known in (*_LOCAL, *_ELEMENTS, *_FRAMES):
            if form.casefold() == known.casefold():
                return _FRAMES.get(known, known)
        if form.casefold() == "j2000":
            return _FRAMES["EME2000"]
    raise ValueError(
        f"{form!r} is not a form of covariance; use one of "
        + ", ".join(repr(known) for known in (*sorted(_LOCAL), *_ELEMENTS, *_FRAMES))
        + ", or a FrameDescriptor"
    )


def _si_unit(name):
    if name == "sma":
        return u.m
    return u.rad if name in _ANGLES else u.one


def _transformed(jacobian, matrix):
    result = jacobian @ matrix @ np.swapaxes(jacobian, -1, -2)
    return (result + np.swapaxes(result, -1, -2)) / 2


def _check_matrix(matrix):
    """Check that it can be a covariance, allowing for rounding."""
    if not np.all(np.isfinite(matrix)):
        raise ValueError("the matrix must be finite")
    variances = np.diagonal(matrix, axis1=-2, axis2=-1)
    if np.any(variances < 0):
        raise ValueError("the diagonal of the matrix, the variances, can't be negative")
    deviations = np.sqrt(variances)
    scale = deviations[..., np.newaxis, :] * deviations[..., np.newaxis]
    if np.any(np.abs(matrix - np.swapaxes(matrix, -1, -2)) > 1e-6 * scale):
        raise ValueError("the matrix must be symmetric")
    if np.any(np.abs(matrix) > (1 + 1e-6) * scale):
        raise ValueError(
            "the matrix is not a covariance: an entry is larger than the product of "
            "the two uncertainties"
        )
