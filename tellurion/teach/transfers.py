"""Two-body orbit transfers and the ideal rocket equation."""

from typing import NamedTuple

import astropy.units as u
import numpy as np

from tellurion.core import DEFAULT_EARTH_MU


class TransferResult(NamedTuple):
    """Burn magnitudes in order, their total, and the elapsed transfer time."""

    burns: u.Quantity
    total: u.Quantity
    time: u.Quantity


def _quantity(value, unit, name, *, positive=False, nonnegative=False, radius=False):
    suffix = " measured from the body's center, not altitude" if radius else ""
    if not isinstance(value, u.Quantity):
        raise TypeError(
            f"{name} must be a quantity with units equivalent to {unit}{suffix}"
        )
    try:
        value = value.to(unit)
    except u.UnitConversionError as error:
        raise u.UnitConversionError(
            f"{name} must have units equivalent to {unit}{suffix}"
        ) from error
    if (
        np.any(~np.isfinite(value.value))
        or (positive and np.any(value.value <= 0))
        or (nonnegative and np.any(value.value < 0))
    ):
        condition = "positive and finite" if positive else "nonnegative and finite"
        if not positive and not nonnegative:
            condition = "finite"
        raise ValueError(f"{name} must be {condition}{suffix}")
    return value


def _radius(value, name):
    return _quantity(value, u.m, name, positive=True, radius=True)


def _mu(value):
    return _quantity(value, u.m**3 / u.s**2, "mu", positive=True)


def _ellipse_speed(radius, other, mu):
    return np.sqrt(2 * mu * other / (radius * (radius + other)))


def _half_period(r1, r2, mu):
    return np.pi * np.sqrt(((r1 + r2) / 2) ** 3 / mu)


def _result(burns, time):
    burns = np.stack(np.broadcast_arrays(*burns, subok=True)).to(u.m / u.s)
    return TransferResult(burns, burns.sum(axis=0), time.to(u.s))


def hohmann(r1, r2, mu=DEFAULT_EARTH_MU):
    """Transfer between two circular orbits using two tangential burns.

    Parameters
    ----------
    r1, r2 : `~astropy.units.Quantity`
        Initial and final orbit radii, measured from the body's center, not
        altitudes. Each must be positive and have units of length.
    mu : `~astropy.units.Quantity`, optional
        Positive gravitational parameter in length cubed per time squared;
        defaults to Earth's.

    Returns
    -------
    result
        ``burns`` is a speed quantity containing two nonnegative delta-v
        magnitudes along its first axis, ``total`` their sum along that axis,
        and ``time`` the transfer duration as a time quantity. Scalar inputs
        give a scalar ``total``.

    Raises
    ------
    TypeError
        If an input is not a quantity.
    astropy.units.UnitConversionError
        If an input has incompatible units.
    ValueError
        If a radius or ``mu`` is nonpositive or not finite.

    Examples
    --------
    >>> import astropy.units as u
    >>> import tellurion.teach as teach
    >>> result = teach.hohmann(7000 * u.km, 42000 * u.km)
    >>> result.burns.to(u.km / u.s).shape
    (2,)
    """
    r1, r2, mu = _radius(r1, "r1"), _radius(r2, "r2"), _mu(mu)
    burns = (
        abs(_ellipse_speed(r1, r2, mu) - np.sqrt(mu / r1)),
        abs(np.sqrt(mu / r2) - _ellipse_speed(r2, r1, mu)),
    )
    return _result(burns, _half_period(r1, r2, mu))


def bielliptic(r1, r2, rb, mu=DEFAULT_EARTH_MU):
    """Transfer between circular orbits through an intermediate apoapsis.

    Parameters
    ----------
    r1, r2, rb : `~astropy.units.Quantity`
        Initial, final and intermediate apoapsis radii measured from the
        body's center, not altitudes. Each must be positive, with units of
        length, and ``rb`` must be at least as large as both ``r1`` and ``r2``.
    mu : `~astropy.units.Quantity`, optional
        Positive gravitational parameter in length cubed per time squared;
        defaults to Earth's.

    Returns
    -------
    result
        ``burns`` is a speed quantity containing three nonnegative delta-v
        magnitudes along its first axis, ``total`` their sum along that axis,
        and ``time`` the duration of both half-orbits as a time quantity.
        Scalar inputs give a scalar ``total``. Even when ``r1 == r2``, the
        transfer travels through ``rb``.

    Raises
    ------
    TypeError
        If an input is not a quantity.
    astropy.units.UnitConversionError
        If an input has incompatible units.
    ValueError
        If a radius or ``mu`` is nonpositive or not finite, or ``rb`` is
        smaller than ``r1`` or ``r2``.

    Examples
    --------
    >>> import astropy.units as u
    >>> import tellurion.teach as teach
    >>> result = teach.bielliptic(7000 * u.km, 140000 * u.km, 7000000 * u.km)
    >>> result.burns.to(u.km / u.s).shape
    (3,)
    """
    r1, r2, rb, mu = (
        _radius(r1, "r1"),
        _radius(r2, "r2"),
        _radius(rb, "rb"),
        _mu(mu),
    )
    if np.any((rb < r1) | (rb < r2)):
        raise ValueError(
            "rb must be at least r1 and r2; all radii are measured from "
            "the body's center, not altitudes"
        )
    burns = (
        abs(_ellipse_speed(r1, rb, mu) - np.sqrt(mu / r1)),
        abs(_ellipse_speed(rb, r2, mu) - _ellipse_speed(rb, r1, mu)),
        abs(np.sqrt(mu / r2) - _ellipse_speed(r2, rb, mu)),
    )
    return _result(burns, _half_period(r1, rb, mu) + _half_period(r2, rb, mu))


def plane_change(speed, angle, speed2=None):
    """Delta-v magnitude to rotate a velocity, optionally changing its speed.

    Parameters
    ----------
    speed : `~astropy.units.Quantity`
        Nonnegative initial speed.
    angle : `~astropy.units.Quantity`
        Finite angle between the velocities.
    speed2 : `~astropy.units.Quantity`, optional
        Nonnegative final speed; defaults to ``speed``.

    Returns
    -------
    `~astropy.units.Quantity`
        Nonnegative delta-v magnitude in meters per second.

    Raises
    ------
    TypeError
        If an input is not a quantity.
    astropy.units.UnitConversionError
        If an input has incompatible units.
    ValueError
        If a speed is negative or an input is not finite.

    Examples
    --------
    >>> import astropy.units as u
    >>> import tellurion.teach as teach
    >>> teach.plane_change(7 * u.km / u.s, 60 * u.deg).to(u.km / u.s)
    <Quantity 7. km / s>
    """
    speed = _quantity(speed, u.m / u.s, "speed", nonnegative=True)
    angle = _quantity(angle, u.rad, "angle")
    speed2 = (
        speed
        if speed2 is None
        else _quantity(speed2, u.m / u.s, "speed2", nonnegative=True)
    )
    return np.sqrt((speed2 - speed) ** 2 + 4 * speed * speed2 * np.sin(angle / 2) ** 2)


def propellant(dv, mass, isp):
    """Ideal propellant consumed for delta-v, starting mass, and specific impulse.

    The standard gravity used is exactly 9.80665 m/s².

    Parameters
    ----------
    dv : `~astropy.units.Quantity`
        Nonnegative delta-v magnitude in speed units.
    mass : `~astropy.units.Quantity`
        Positive initial mass, including propellant.
    isp : `~astropy.units.Quantity`
        Positive specific impulse in time units.

    Returns
    -------
    `~astropy.units.Quantity`
        Propellant consumed in kilograms.

    Raises
    ------
    TypeError
        If an input is not a quantity.
    astropy.units.UnitConversionError
        If an input has incompatible units.
    ValueError
        If ``dv`` is negative, ``mass`` or ``isp`` is nonpositive, or an
        input is not finite.

    Examples
    --------
    >>> import astropy.units as u
    >>> import tellurion.teach as teach
    >>> teach.propellant(0 * u.m / u.s, 1000 * u.kg, 300 * u.s)
    <Quantity 0. kg>
    """
    dv = _quantity(dv, u.m / u.s, "dv", nonnegative=True)
    mass = _quantity(mass, u.kg, "mass", positive=True)
    isp = _quantity(isp, u.s, "isp", positive=True)
    return -mass * np.expm1(-(dv / (isp * (9.80665 * u.m / u.s**2))).decompose())
