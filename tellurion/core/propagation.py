"""Result types for one-step propagation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from astropy.time import Time
from astropy.timeseries import TimeSeries

from . import pvhelper
from .frame import FrameDescriptor
from .posvel import PositionVelocityT

if TYPE_CHECKING:
    from .plotaccess import PlotAccessor


@dataclass
class PropagationDerivatives:
    """Osculating Cartesian derivatives at the associated state time(s).

    Attributes
    ----------
    time : `~astropy.time.Time`
        Scalar or vector of sample times, aligned with the matrices.
    reference_time : `~astropy.time.Time`
        Initial state epoch, relative to which the STM is computed.
    stm : `~numpy.ndarray` or None
        Derivative of the state with respect to the initial state, shape
        ``(6, 6)`` for a scalar or ``(N, 6, 6)`` for a sequence.
    parameter_jacobian : `~numpy.ndarray` or None
        Derivative of the state with respect to selected force parameters,
        shape ``(6, P)`` for a scalar or ``(N, 6, P)`` for a sequence.
    parameter_names : tuple of str
        Orekit names in Jacobian column order; empty if none were selected.
    frame : `~tellurion.FrameDescriptor` or None
        Frame of the Cartesian states, if known. For a multibody STM this
        frame describes both the initial state at ``reference_time`` and
        the output state at ``time``, even if the input used another frame.

    Notes
    -----
    State rows and STM columns are ordered ``x, y, z, vx, vy, vz`` in
    meters and meters per second. The arrays do not carry units. Each
    Jacobian column is differentiated with respect to its named parameter.
    A matrix is None when that derivative was not requested. Derivatives
    are evaluated at a fixed state time; at an event stop they do not
    include sensitivity of the event time.
    """

    time: Time
    reference_time: Time
    stm: np.ndarray | None
    parameter_jacobian: np.ndarray | None
    parameter_names: tuple[str, ...]
    frame: FrameDescriptor | None


@dataclass
class PropagationSample:
    """States and aligned derivatives returned by an ephemeris query.

    ``states`` is a scalar or series PVT or a TimeSeries, depending on the
    query and its ``output``. ``derivatives`` is None if none were requested
    when the ephemeris was generated.
    """

    states: PositionVelocityT | TimeSeries
    derivatives: PropagationDerivatives | None


@dataclass
class PropagationEphemeris:
    """Reusable bounded trajectory, including requested derivatives.

    ``start_time`` and ``end_time`` are inclusive absolute bounds. Relative
    query times are measured from ``epoch``, the initial state time.

    An ephemeris pickles, but the copy keeps only its bounds and epoch:
    evaluating it needs the Orekit propagator, which can't be pickled, so
    `at` raises. To send results to another process or cache them, evaluate
    the ephemeris first and pickle the states that `at` returns.
    """

    start_time: Time
    end_time: Time
    epoch: Time
    _evaluate: Callable[[object, str], PropagationSample] = field(
        repr=False, compare=False
    )
    # The osculating trajectory in Orekit, for events of another satellite
    _provider: object = field(default=None, repr=False, compare=False)

    def at(self, times, output="pvt"):
        """Evaluate the trajectory and its requested derivatives.

        Parameters
        ----------
        times : time or sequence of times
            Absolute times or times relative to ``epoch``. A scalar or a
            nonempty one-dimensional sequence, in any order, including
            duplicates. Times must be within the inclusive bounds.
        output : {"pvt", "et"}, default "pvt"
            Return scalar or series PVTs, or a TimeSeries (one row for a
            scalar query).

        Returns
        -------
        `~tellurion.PropagationSample`
            States and derivatives in query order. Only derivatives selected
            when generating the ephemeris are available.

        Raises
        ------
        ValueError
            If times are empty, multidimensional, nonfinite or outside the
            bounds, or if ``output`` is unsupported.
        RuntimeError
            If the ephemeris was unpickled.
        """
        if self._evaluate is None:
            raise RuntimeError(
                "this ephemeris was unpickled and can't be evaluated: it needs "
                "the Orekit propagator, which isn't pickled. Evaluate it with "
                "at() before pickling and pickle those states, or propagate again"
            )
        return self._evaluate(times, output)

    def __getstate__(self):
        # Both hold an Orekit propagator, which can't be pickled (#29)
        return self.__dict__ | {"_evaluate": None, "_provider": None}


@dataclass
class PropagationResult:
    """Result of a one-step propagation.

    In direct and ephemeris modes, ``states`` contains reached requested
    samples in the selected output format, or None if none were reached. In
    callback mode, ``states`` and ``derivatives`` are always None.
    ``initial_state`` is a scalar PVT at the initial epoch; ``final_state``
    is a scalar PVT at the actual end, including an early
    termination point.
    ``unreached_times`` is an Astropy Time array. ``events`` contains the
    transition outputs using the same keys as the two-step generator.
    Derivatives align with ``states`` by time and describe osculating
    states even when the selected output is mean. ``final_derivatives``
    describes the physical state at the actual stop time, even when
    termination occurs between requested samples.
    ``frame`` identifies the propagated Cartesian frame when known. Direct
    and callback modes do not produce a reusable ``trajectory``. Ephemeris
    mode supplies a `PropagationEphemeris` for later bounded queries.
    ``pvt()`` and ``ephemeris()`` convert the reached samples, not the
    trajectory. They raise ValueError when no samples are retained.
    """

    states: PositionVelocityT | TimeSeries | None
    initial_state: PositionVelocityT
    final_state: PositionVelocityT
    start_time: Time
    requested_end_time: Time
    termination_reason: str
    unreached_times: Time
    propagator: str
    mode: str
    state_type: str
    frame: FrameDescriptor | None
    events: dict
    derivatives: PropagationDerivatives | None
    final_derivatives: PropagationDerivatives | None
    trajectory: PropagationEphemeris | None = None
    _sample_pvt: PositionVelocityT | None = field(
        default=None, repr=False, compare=False
    )

    @property
    def plot(self) -> PlotAccessor:
        """Plots of the reached samples: see `~tellurion.core.plotaccess.PlotAccessor`.

        For example, ``result.plot.groundtrack()`` or
        ``result.plot.skytrack(station)``.
        """
        from tellurion.core.plotaccess import PlotAccessor  # noqa: PLC0415

        return PlotAccessor(self)

    def pvt(self) -> PositionVelocityT:
        """Return reached samples as a PVT, or raise if none were retained."""
        if self._sample_pvt is None:
            raise ValueError("no sampled states are retained in this result")
        return self._sample_pvt

    def ephemeris(
        self,
        elapsed: bool = True,
        reftime: str | Time | None = "epoch",
        coordinate_type: str = "cartesian",
        columnnames: Sequence[str] | None = None,
        components: bool | None = None,
        pvformats: Sequence[str] = (pvhelper._pos_format, pvhelper._vel_format),
    ) -> TimeSeries:
        """Convert reached samples to a table, using PVT ephemeris options.

        A scalar sample produces a one-row table. No table is cached, so
        different formatting options can be used on each call.
        """
        pvt = _as_series(self.pvt())
        table = pvt.ephemeris(
            elapsed=elapsed,
            reftime=None if reftime == "epoch" else reftime,
            coordinate_type=coordinate_type,
            columnnames=columnnames,
            components=components,
            pvformats=pvformats,
        )
        if reftime == "epoch":
            table.add_column(
                (pvt.time - pvt.time[0]).quantity_str, index=1, name="from epoch"
            )
        return table


def _as_series(pvt):
    """Make scalar PVTs into one-element series for table conversion."""
    if not pvt.isscalar:
        return pvt
    series = PositionVelocityT(
        time=Time([pvt.time]),
        cartesian=pvt.cartesian.reshape(1),
        frame=pvt.frame,
        aux={key: [value] for key, value in pvt.aux.items()},
    )
    if hasattr(pvt, "name"):
        series.name = pvt.name
    return series
