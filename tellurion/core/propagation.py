"""Result types for one-step propagation."""

from dataclasses import dataclass

from astropy.time import Time
from astropy.timeseries import TimeSeries
import numpy as np

from .posvel import PositionVelocityT
from .frame import FrameDescriptor


@dataclass
class PropagationDerivatives:
    """Cartesian derivatives at the associated state time(s).

    ``stm`` has shape (6, 6) for a scalar time or (N, 6, 6) for a
    sequence. ``parameter_jacobian``, when available, has corresponding
    shape (6, P) or (N, 6, P). The derivatives are with respect to the
    initial Cartesian state and selected force parameters, respectively.
    """

    time: Time
    reference_time: Time
    stm: np.ndarray | None
    parameter_jacobian: np.ndarray | None
    parameter_names: tuple[str, ...]
    frame: FrameDescriptor | None


@dataclass
class PropagationResult:
    """Result of a one-step propagation.

    In direct mode, ``states`` contains reached requested samples in the
    selected output format, or None if none were reached. In callback mode,
    ``states`` and ``derivatives`` are always None. ``final_state`` is a
    scalar PVT at the actual end, including an early termination point.
    ``unreached_times`` is an Astropy Time array. ``events`` contains the
    transition outputs using the same keys as the two-step generator.
    Derivatives align with ``states``; ``final_derivatives`` describes
    ``final_state`` even when termination occurs between requested samples.
    ``frame`` identifies the propagated Cartesian frame when known. Direct
    and callback modes do not produce a reusable ``ephemeris``.
    """

    states: PositionVelocityT | TimeSeries | None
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
    ephemeris: None = None
