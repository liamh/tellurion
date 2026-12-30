"""Numerical controls for Earth-orbit propagation."""

import math
import numbers
from dataclasses import dataclass, field

import astropy.units as u


@dataclass(frozen=True)
class IntegratorOptions:
    """Numerical controls for propagation and mean-orbit conversion.

    The step sizes and position tolerance apply to numerical and DSST
    propagation. The position tolerance is used to derive Orekit's
    integrator tolerances; it is not a bound on the final position error.
    The mean conversion controls apply to Brouwer-Lyddane propagation.

    Parameters
    ----------
    min_step : `~astropy.units.Quantity`, default 0.001 s
        Minimum adaptive integration step for numerical and DSST propagation.
    max_step : `~astropy.units.Quantity`, default 1000 s
        Maximum adaptive integration step for numerical and DSST propagation.
    initial_step : `~astropy.units.Quantity`, default 60 s
        Starting integration step for numerical and DSST propagation. Must
        lie between ``min_step`` and ``max_step``.
    position_tolerance : `~astropy.units.Quantity`
        Positive scalar length used to derive numerical and DSST integrator
        tolerances; default 1e-6 m (1 µm).
    mean_conversion_tolerance : float or None, default None
        Dimensionless convergence threshold for Brouwer-Lyddane conversion.
        With `None`, the conversion is tried at 1e-10, which reproduces the
        initial state to about a millimeter, and, if it does not converge,
        again at 1e-5 with a warning giving how far the result is from the
        initial state. A number is used alone.
    mean_conversion_max_iterations : int, default 500
        Maximum iterations for each Brouwer-Lyddane mean conversion.
    mean_conversion_damping : float or None, default None
        Fraction of each correction applied by Orekit's fixed-point
        osculating-to-mean conversion, in (0, 1]; 1 is undamped. With
        `None`, the conversion is tried undamped and, if it does not
        converge, again with damping 0.5. A number is used alone. If the
        conversion fails, first raise ``mean_conversion_max_iterations``;
        see :ref:`prop-numerical-controls` for what else to try.

    Notes
    -----
    Quantities must be finite positive scalars with compatible units. Non-default
    controls not used by the selected propagator are rejected; Keplerian and
    SGP4 reject the options object altogether. See :ref:`prop-numerical-controls`
    for tuning guidance and examples.
    """

    min_step: u.Quantity = field(default_factory=lambda: 0.001 * u.s)
    max_step: u.Quantity = field(default_factory=lambda: 1000.0 * u.s)
    initial_step: u.Quantity = field(default_factory=lambda: 60.0 * u.s)
    position_tolerance: u.Quantity = field(default_factory=lambda: 1e-6 * u.m)
    mean_conversion_tolerance: float | None = None
    mean_conversion_max_iterations: int = 500
    mean_conversion_damping: float | None = None

    def __post_init__(self):
        for name, unit in (
            ("min_step", u.s),
            ("max_step", u.s),
            ("initial_step", u.s),
            ("position_tolerance", u.m),
        ):
            value = getattr(self, name)
            if not isinstance(value, u.Quantity) or not value.isscalar:
                raise ValueError(f"{name} must be a scalar quantity in {unit}")
            try:
                scalar = float(value.to_value(unit))
            except u.UnitConversionError as exc:
                raise ValueError(
                    f"{name} must have units compatible with {unit}"
                ) from exc
            if not math.isfinite(scalar) or scalar <= 0:
                raise ValueError(f"{name} must be finite and positive")
            canonical = scalar * unit
            canonical.flags.writeable = False
            object.__setattr__(self, name, canonical)

        if not self.min_step <= self.initial_step <= self.max_step:
            raise ValueError("min_step <= initial_step <= max_step is required")
        tolerance = self.mean_conversion_tolerance
        if tolerance is not None:
            if (
                isinstance(tolerance, bool)
                or not isinstance(tolerance, numbers.Real)
                or not math.isfinite(tolerance)
                or tolerance <= 0
            ):
                raise ValueError(
                    "mean_conversion_tolerance must be finite and positive, or None"
                )
            object.__setattr__(self, "mean_conversion_tolerance", float(tolerance))
        iterations = self.mean_conversion_max_iterations
        if (
            isinstance(iterations, bool)
            or not isinstance(iterations, numbers.Integral)
            or iterations <= 0
        ):
            raise ValueError(
                "mean_conversion_max_iterations must be a positive integer"
            )
        object.__setattr__(self, "mean_conversion_max_iterations", int(iterations))
        damping = self.mean_conversion_damping
        if damping is not None:
            if (
                isinstance(damping, bool)
                or not isinstance(damping, numbers.Real)
                or not 0 < damping <= 1
            ):
                raise ValueError("mean_conversion_damping must be in (0, 1] or None")
            object.__setattr__(self, "mean_conversion_damping", float(damping))

    def _validate_for(self, propagator):
        """Reject controls that the selected propagator cannot use."""
        defaults = IntegratorOptions()
        integration_fields = (
            "min_step",
            "max_step",
            "initial_step",
            "position_tolerance",
        )
        mean_fields = (
            "mean_conversion_tolerance",
            "mean_conversion_max_iterations",
            "mean_conversion_damping",
        )
        if propagator == "brouwer-lyddane":
            unused = integration_fields
        elif propagator in ("numerical", "dsst"):
            unused = mean_fields
        else:
            raise ValueError(f"integrator_options are not supported for {propagator}")
        if any(getattr(self, name) != getattr(defaults, name) for name in unused):
            raise ValueError(
                f"integrator_options contain controls not supported for {propagator}"
            )


@dataclass(frozen=True)
class MultibodyIntegratorOptions:
    """Scalar Dormand-Prince tolerances and step limits for absolute PV.

    Absolute tolerance is applied to SI position and velocity components;
    relative tolerance is dimensionless. Step limits are Astropy time quantities.
    """

    min_step: u.Quantity = field(default_factory=lambda: 0.001 * u.s)
    max_step: u.Quantity = field(default_factory=lambda: 86400 * u.s)
    absolute_tolerance: float = 1e-3
    relative_tolerance: float = 1e-12

    def __post_init__(self):
        for name in ("min_step", "max_step"):
            value = getattr(self, name)
            if not isinstance(value, u.Quantity) or not value.isscalar:
                raise ValueError(f"{name} must be a scalar time quantity")
            try:
                value = float(value.to_value(u.s))
            except u.UnitConversionError as exc:
                raise ValueError(f"{name} must have time units") from exc
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
            canonical = value * u.s
            canonical.flags.writeable = False
            object.__setattr__(self, name, canonical)
        if self.min_step > self.max_step:
            raise ValueError("min_step must not exceed max_step")
        for name in ("absolute_tolerance", "relative_tolerance"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, numbers.Real)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, float(value))
