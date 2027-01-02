"""
Position, velocity and time sets in AstroPy.

This module provides classes for representing satellite orbital states with
position, velocity, and time information. It supports lazy conversion between
Cartesian and spherical coordinate systems.
"""

from __future__ import annotations

import abc
import importlib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any, Self

import astropy.table.row
import astropy.time
import astropy.units as u
import numpy as np
from astropy.coordinates import (
    Angle,
    CartesianDifferential,
    CartesianRepresentation,
    SphericalDifferential,
    SphericalRepresentation,
)
from astropy.timeseries import TimeSeries

import tellurion.astro.time as atime
from tellurion.astro import quantity_utils as quant, units
from tellurion.core import pvhelper
from tellurion.core.frame import FrameDescriptor, FrameKind

if TYPE_CHECKING:
    from tellurion.core.element import ElementSetT
    from tellurion.core.force import ForceEnvironment
    from tellurion.core.plotaccess import PlotAccessor

# Quantity.tovector is defined in tellurion.astro.units, imported above

INERTIAL_ANGLE_NAMES = ("rtasc", "decl")
"""Spherical angle names in an inertial or untagged frame: right ascension
and declination."""

TOPOCENTRIC_NAMES = ("azim", "elev", "range")
"""Spherical names in a station's topocentric frame, of east, north and
zenith axes: azimuth, clockwise from north, elevation above the horizon, and
range. The azimuth is 90° minus the spherical longitude, which is measured
from east toward north."""

FRAME_ANGLE_NAMES = ("lon", "lat")
"""Spherical angle names in any other frame (Earth-fixed, local orbital,
custom): spherical longitude and latitude. In the Earth-fixed frame these are
geocentric, unlike the geodetic ``longitude`` and ``latitude`` of `lla`."""


def spherical_angle_names(frame):
    """The names of the two spherical angles for states in ``frame``.

    Right ascension and declination (``rtasc``, ``decl``) apply to inertial
    frames, and to untagged states (``frame`` is None). A station's
    topocentric frame (``station.frame``) uses azimuth and elevation
    (``azim``, ``elev``), the azimuth clockwise from north, 90° minus the
    spherical longitude. Every other frame uses spherical longitude and
    latitude (``lon``, ``lat``). The distance is ``range`` in a topocentric
    frame and ``distance`` in every other; time derivatives add the suffix
    ``_r``.
    """
    if frame is None or frame.kind is FrameKind.INERTIAL:
        return INERTIAL_ANGLE_NAMES
    if frame.kind is FrameKind.TOPOCENTRIC:
        return TOPOCENTRIC_NAMES[:2]
    return FRAME_ANGLE_NAMES


def _spherical_names(frame):
    """The two angles' and the distance's names for states in ``frame``."""
    if frame is not None and frame.kind is FrameKind.TOPOCENTRIC:
        return TOPOCENTRIC_NAMES
    return (*spherical_angle_names(frame), "distance")


def _from_lon(lon, frame):
    """The first spherical angle for ``frame``, from the spherical longitude:
    in a station's frame, the azimuth, 90° - lon, from 0° to 360°.
    """
    if _spherical_names(frame) != TOPOCENTRIC_NAMES:
        return lon
    return Angle(90 * u.deg - lon).wrap_at(360 * u.deg)


def _to_lon(angle, name):
    """The spherical longitude from the first spherical angle, ``name``."""
    if name != TOPOCENTRIC_NAMES[0]:
        return angle
    return 90 * u.deg - angle


def _present_names(spherical):
    """The two angles' and the distance's names in a spherical quantity."""
    names = spherical.dtype.names or ()
    for candidate in (
        (*INERTIAL_ANGLE_NAMES, "distance"),
        (*FRAME_ANGLE_NAMES, "distance"),
        TOPOCENTRIC_NAMES,
    ):
        if set(candidate) <= set(names):
            return candidate
    raise ValueError(
        "spherical coordinates need the angles ('rtasc', 'decl') or ('lon', 'lat') "
        "and 'distance', or in a station's frame 'azim', 'elev' and 'range'; got "
        f"fields {names}"
    )


def _is_scalar_data(data):
    """Whether Cartesian or spherical coordinates hold a single state."""
    if data.dtype.names:
        return data.shape == ()
    return data.ndim == 1


def _data_rows(data):
    """The number of states in Cartesian or spherical coordinates, or None
    for a single state.
    """
    return None if _is_scalar_data(data) else data.shape[0]


def _aux_array(value):
    """``value`` as an array, or as a quantity if it is one."""
    return value if isinstance(value, u.Quantity) else np.asarray(value)


def _aux_column(key, parts, rows):
    """The ``aux`` entries of several states or series, end to end.

    Those without the entry get empty strings, or NaN if it is a quantity.
    """
    found = [
        np.atleast_1d(_aux_array(item.aux[key])) if key in item.aux else None
        for item in parts
    ]
    units = [value.unit for value in found if isinstance(value, u.Quantity)]
    return np.concatenate(
        [
            value
            if value is not None
            else np.full(count, np.nan) * units[0]
            if units
            else np.full(count, "")
            for value, count in zip(found, rows, strict=True)
        ]
    )


def _aux_value(key, value, rows):
    """Normalize one ``aux`` entry for a single state (``rows`` None) or a
    series of ``rows`` states.

    A single state holds one label. A series holds a one-dimensional array
    with one label per state, indexed like ``time``. A quantity keeps its unit.
    """
    if rows is None:
        if isinstance(value, (list, tuple, np.ndarray)):
            array = _aux_array(value)
            if array.size != 1:
                raise ValueError(
                    f"aux[{key!r}] of a single state must be one value, "
                    f"not {array.size}"
                )
            value = array.reshape(())[()]
        return value.item() if isinstance(value, np.generic) else value
    if isinstance(value, str):
        raise TypeError(
            f"aux[{key!r}] of a series must be a sequence with one value per "
            f"state, not a string; for space-separated labels use "
            f"{key!r}: labels.split()"
        )
    array = _aux_array(value).copy()
    if array.ndim != 1 or array.shape[0] != rows:
        raise ValueError(
            f"aux[{key!r}] has {array.size} value(s) for {rows} states; it "
            "must have one value per state"
        )
    return array


def _aux_equal(first, second):
    """Whether two ``aux`` dicts have the same keys and values."""
    if first.keys() != second.keys():
        return False
    return all(
        np.array_equal(_aux_array(first[key]), _aux_array(second[key])) for key in first
    )


class AuxDict(dict):
    """The ``aux`` dict of a state or series.

    Each value set is checked and normalized: for a series, to a NumPy
    array with one entry per state; for a single state, to one value.
    ``==`` compares whole arrays and returns a single bool, so
    ``a.aux == b.aux`` works as for a plain dict.
    """

    __hash__ = None

    def __init__(self, items=(), rows=None):
        super().__init__()
        self._rows = rows
        for key, value in dict(items).items():
            self[key] = value

    def __setitem__(self, key, value):
        if "_rows" in self.__dict__:  # unpickling sets items before state
            value = _aux_value(key, value, self._rows)
        super().__setitem__(key, value)

    def update(self, *args, **kwargs):
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = default
        return self[key]

    def __eq__(self, other):
        if not isinstance(other, dict):
            return NotImplemented
        return _aux_equal(self, other)

    def __ne__(self, other):
        result = self.__eq__(other)
        return result if result is NotImplemented else not result

    def copy(self):
        """A copy that shares no arrays with this one."""
        return AuxDict(
            {
                key: value.copy() if isinstance(value, np.ndarray) else value
                for key, value in self.items()
            },
            self._rows,
        )


##################################################
####  Base class for position-bearing objects ####
##################################################


class PositionBase(abc.ABC):
    """
    Base class for objects with cartesian and/or spherical position information.

    Provides lazy conversion between Cartesian and spherical coordinates,
    with the actual conversion logic implemented by subclasses depending
    on whether velocity information is present.

    Parameters
    ----------
    time : `~astropy.time.Time` or None
        The date and time of the position
    aux : dict, optional
        Discrete attributes (e.g., in sunlight): for a series, each value is
        a sequence with one entry per state, stored as a NumPy array; for a
        single state, one value
    cartesian : `~astropy.units.Quantity`, optional
        Cartesian coordinates (either position only or position+velocity)
    spherical : `~astropy.units.Quantity`, optional
        Spherical coordinates: two angles and distance, named by the frame
        (see `spherical_angle_names`)
    pv : `~astropy.units.Quantity`, optional
        Legacy parameter name for cartesian (for backwards compatibility)

    Attributes
    ----------
    time : `~astropy.time.Time`
        The date and time of the position
    aux : dict
        Discrete attributes (e.g., in sunlight), one array entry per state
        for a series; see `aux`
    isscalar : bool
        True if this represents a single epoch rather than multiple

    Notes
    -----
    This is an abstract base class. Use `PositionT` or `PositionVelocityT` instead.

    See Also
    --------
    PositionT : Position without velocity information
    PositionVelocityT : Position with velocity information
    """

    time: astropy.time.Time = None
    """The date and time of the position (optional)"""
    frame: FrameDescriptor = None
    """Coordinate-frame metadata, if known"""
    _cartesian: u.Quantity = None
    """Internal storage for Cartesian coordinates"""
    _spherical: u.Quantity = None
    """Internal storage for spherical coordinates"""
    __hash__ = None  # mutable, so unhashable, like a list

    def __init__(
        self, time, aux=None, cartesian=None, spherical=None, pv=None, frame=None
    ):
        """
        Initialize PositionBase with either cartesian or spherical coordinates.

        Parameters
        ----------
        time : `~astropy.time.Time` or None
            Time object or None
        frame : FrameDescriptor, optional
            Coordinate-frame metadata; None means the frame is unspecified.
        aux : dict, optional
            Dictionary of auxiliary attributes
        cartesian : `~astropy.units.Quantity`, optional
            Cartesian state vector (position + velocity) or array of state vectors
        spherical : `~astropy.units.Quantity`, optional
            Spherical state vector (r, theta, phi, vr, vtheta, vphi)
        pv : `~astropy.units.Quantity`, optional
            Legacy parameter name for cartesian (for backwards compatibility)

        Raises
        ------
        ValueError
            If both cartesian and spherical are specified, or if neither is
            specified; if the number of times differs from the number of
            states; or if an ``aux`` entry has the wrong length
        """
        self.time = time
        if frame is not None and not isinstance(frame, FrameDescriptor):
            raise TypeError(
                "frame must be a FrameDescriptor or None; give the frame the "
                "coordinates are in, for example "
                "tell.FrameDescriptor('Earth', 'EME2000')"
            )
        self.frame = frame

        # Handle legacy pv parameter
        if pv is not None and cartesian is None:
            cartesian = pv

        # Ensure only one coordinate system is provided
        if cartesian is not None and spherical is not None:
            raise ValueError(
                "Cannot specify both cartesian and spherical coordinates; "
                "supply only one coordinate representation"
            )
        if cartesian is None and spherical is None:
            raise ValueError(
                "Must specify either cartesian or spherical coordinates; "
                "supply one coordinate representation"
            )

        if spherical is not None:
            self._check_spherical(spherical)
        self._cartesian = cartesian
        self._spherical = spherical
        rows = _data_rows(cartesian if cartesian is not None else spherical)
        if self.time is not None:
            times = None if self.time.isscalar else len(self.time)
            if times != rows:
                have = "a scalar time" if times is None else f"{times} time(s)"
                need = "a single state" if rows is None else f"a series of {rows}"
                raise ValueError(
                    f"{have} for {need}: give a scalar time for a single "
                    "state, and one time per state for a series"
                )
        self.isscalar = rows is None
        self.aux = aux if aux is not None else {}

    @property
    def aux(self):
        """Discrete attributes, such as event labels, as a dict.

        For a series, each value is a one-dimensional NumPy array with one
        entry per state, indexed like ``time``; for a single state, each
        value is one entry. For example, eclipse labels are
        ``array(['s', 'p', 'u'])`` for three states and ``'s'`` for one.
        Assigning a dict, or setting an entry, checks the length and
        converts sequences to arrays. ``==`` between two ``aux`` dicts
        compares whole arrays and returns a single bool.
        """
        return self._aux

    @aux.setter
    def aux(self, value):
        self._aux = AuxDict(value or {}, None if self.isscalar else self._rows())

    def _rows(self):
        """The number of states, from the coordinates."""
        data = self._cartesian if self._cartesian is not None else self._spherical
        rows = _data_rows(data)
        return 1 if rows is None else rows

    def _copy_aux(self):
        """A copy of ``aux`` that shares no arrays with this object."""
        return self._aux.copy()

    def __eq__(self, other):
        """Whether two states hold the same times, coordinates, frame and
        ``aux``. Coordinates are compared exactly after conversion to SI
        units; a cached spherical form is ignored. Returns a single bool.
        """
        if type(other) is not type(self):
            return NotImplemented
        if self.isscalar != other.isscalar or self.frame != other.frame:
            return False
        if not self.isscalar and len(self) != len(other):
            return False
        if (self.time is None) != (other.time is None):
            return False
        if self.time is not None and not np.all(self.time == other.time):
            return False
        for name, unit in (("position_vector", u.m), ("velocity_vector", u.m / u.s)):
            mine, theirs = getattr(self, name), getattr(other, name)
            if (mine is None) != (theirs is None):
                return False
            if mine is not None and not np.array_equal(
                mine.to_value(unit), theirs.to_value(unit)
            ):
                return False
        return self.aux == other.aux

    def __repr__(self):
        name = type(self).__name__
        parts = [] if self.isscalar else [f"{len(self)} states"]
        if self.time is None:
            parts.append("time=None")
        elif self.time.isscalar:
            parts.append(f"time={self.time.isot} {self.time.scale.upper()}")
        else:
            parts.append(
                f"time={self.time[0].isot} to {self.time[-1].isot} "
                f"{self.time.scale.upper()}"
            )
        frame = (
            "None" if self.frame is None else f"{self.frame.origin} {self.frame.axes}"
        )
        parts.append(f"frame={frame}")

        def show(quantity):
            text = np.array2string(
                quantity.value,
                precision=6,
                threshold=6,
                separator=", ",
                max_line_width=10**6,
            )
            return f"{' '.join(text.split())} {quantity.unit}"

        parts.append(f"position={show(self.position_vector)}")
        if self.has_velocity:
            parts.append(f"velocity={show(self.velocity_vector)}")
        if self.aux:
            parts.append(f"aux keys={list(self.aux)}")
        return f"{name}({', '.join(parts)})"

    def _check_spherical(self, spherical):
        """Reject spherical coordinates whose names do not suit the frame."""
        names = _spherical_names(self.frame)
        if self._spherical_has_velocity:
            names += tuple(name + "_r" for name in names)
        if set(spherical.dtype.names or ()) != set(names):
            kind = (
                "untagged"
                if self.frame is None
                else self.frame.kind.name.lower().replace("_", "-")
            )
            raise ValueError(
                "spherical coordinates for a state in "
                f"a{'n' if kind[0] in 'aeiou' else ''} {kind} frame must have the "
                f"fields {names}; got {spherical.dtype.names}. "
                "Right ascension and declination ('rtasc', 'decl') apply only to "
                "inertial and untagged states, and azimuth, elevation and range "
                "('azim', 'elev', 'range') to a station's frame; other frames use "
                "spherical longitude and latitude ('lon', 'lat') and 'distance'."
            )

    def __len__(self):
        """
        Return the number of epochs in this object.

        Returns
        -------
        int
            Number of epochs

        Raises
        ------
        TypeError
            If called on a scalar object
        """
        if self.isscalar:
            raise TypeError(f"object of type '{type(self).__name__}' has no len()")
        return self._rows()

    def __getitem__(self, index: object) -> Self:
        """
        Get a single time step or slice.

        Parameters
        ----------
        index : int or slice
            Index or slice to extract

        Returns
        -------
        PositionBase
            A new instance with the selected data

        Raises
        ------
        TypeError
            If called on a scalar object

        Examples
        --------
        >>> pvt = pvtcart(states, None)
        >>> first = pvt[0]  # Get first epoch
        >>> subset = pvt[2:5]  # Get slice
        """
        if self.isscalar:
            raise TypeError(
                f"'{type(self).__name__}' scalar object is not subscriptable"
            )
        return type(self)(
            time=None if self.time is None else self.time[index],
            cartesian=self.cartesian[index],
            frame=self.frame,
            aux={key: value[index] for key, value in self.aux.items()},
        )

    if TYPE_CHECKING:

        def __iter__(self) -> Iterator[Self]: ...

    @property
    def cartesian(self) -> u.Quantity:
        """
        Cartesian coordinates (lazily evaluated from spherical if needed).

        Returns
        -------
        `~astropy.units.Quantity`
            Cartesian coordinates
        """
        if self._cartesian is None:
            self._cartesian = self._spherical_to_cartesian(self._spherical)
        return self._cartesian

    @cartesian.setter
    def cartesian(self, value: u.Quantity) -> None:
        """
        Set Cartesian coordinates and clear cached spherical.

        Parameters
        ----------
        value : `~astropy.units.Quantity`
            Cartesian coordinates to set
        """
        self._cartesian = value
        self._spherical = None

    @property
    def spherical(self) -> u.Quantity:
        """
        Spherical coordinates (lazily evaluated from Cartesian if needed).

        The angles are ``rtasc`` and ``decl`` (right ascension and
        declination) for an inertial or untagged state, and ``lon`` and
        ``lat`` (spherical, so geocentric in the Earth-fixed frame, unlike the
        geodetic ``longitude`` and ``latitude`` of `~tellurion.lla`) in any
        other frame; see `spherical_angle_names`. Then ``distance``, and with
        velocity the time derivatives with suffix ``_r``. In a station's
        topocentric frame (`Station.frame <tellurion.Station.frame>`), they
        are ``azim``, ``elev`` and ``range``: azimuth clockwise from north,
        elevation and range, as a station measures them.

        Returns
        -------
        `~astropy.units.Quantity`
            Spherical coordinates with structured dtype
        """
        if self._spherical is not None and _present_names(
            self._spherical
        ) != _spherical_names(self.frame):
            # The frame tag changed since these were computed; rename by recomputing.
            if self._cartesian is None:
                self._cartesian = self._spherical_to_cartesian(self._spherical)
            self._spherical = None
        if self._spherical is None:
            self._spherical = self._cartesian_to_spherical(self.cartesian)
        return self._spherical

    @spherical.setter
    def spherical(self, value: u.Quantity) -> None:
        """
        Set spherical coordinates and clear cached Cartesian.

        Parameters
        ----------
        value : `~astropy.units.Quantity`
            Spherical coordinates to set; the angle names must suit the
            frame (see `spherical_angle_names`)
        """
        self._check_spherical(value)
        self._spherical = value
        self._cartesian = None

    @property
    def position_vector(self) -> u.Quantity:
        """
        Get just the position 3-vector, regardless of whether velocity is present.

        Returns
        -------
        `~astropy.units.Quantity`
            3-vector with position components

        Examples
        --------
        >>> pvt = pvtcart(state, time)
        >>> pos = pvt.position_vector
        >>> pos.shape
        (3,)
        """
        cart = self.cartesian
        # Check if it's a structured quantity with position/velocity fields
        if (
            hasattr(cart, "dtype")
            and cart.dtype.names
            and pvhelper._eph_pos in cart.dtype.names
        ):
            return cart[pvhelper._eph_pos]
        else:
            return cart

    @property
    def has_velocity(self) -> bool:
        """
        Check if velocity information is present.

        Returns
        -------
        bool
            True if velocity data is available

        Examples
        --------
        >>> pt = PositionT(time=time, cartesian=pos)
        >>> pt.has_velocity
        False
        >>> pvt = PositionVelocityT(time=time, cartesian=state)
        >>> pvt.has_velocity
        True
        """
        cart = self.cartesian
        if (
            hasattr(cart, "dtype")
            and hasattr(cart.dtype, "names")
            and cart.dtype.names is not None
        ):
            return pvhelper._eph_vel in cart.dtype.names
        return False

    @property
    def velocity_vector(self) -> u.Quantity | None:
        """
        Get the velocity 3-vector if present, otherwise None.

        Returns
        -------
        astropy.units.Quantity or None
            3-vector with velocity components, or None if velocity is not present.
        """
        if self.has_velocity:
            return self.cartesian[pvhelper._eph_vel]
        return None

    def transform_to(self, target_frame: FrameDescriptor) -> Self:
        """Transform this position or state to a supported frame at its epoch."""
        # Imported here: starts the JVM: only on use (#27)
        from tellurion.ork.frame import transform_state  # noqa: PLC0415

        return transform_state(self, target_frame)

    @abc.abstractmethod
    def _cartesian_to_spherical(self, cartesian):
        """
        Convert Cartesian to spherical coordinates.

        Implemented by subclasses to handle position-only vs position+velocity.

        Parameters
        ----------
        cartesian : `~astropy.units.Quantity`
            Cartesian coordinates (format depends on subclass)

        Returns
        -------
        `~astropy.units.Quantity`
            Spherical coordinates in sph() format
        """

    @abc.abstractmethod
    def _spherical_to_cartesian(self, spherical):
        """
        Convert spherical to Cartesian coordinates.

        Implemented by subclasses to handle position-only vs position+velocity.

        Parameters
        ----------
        spherical : `~astropy.units.Quantity`
            Spherical coordinates in sph() format

        Returns
        -------
        `~astropy.units.Quantity`
            Cartesian coordinates (format depends on subclass)
        """

    @abc.abstractmethod
    def copy(self):
        """
        Create a copy of this object.

        Implemented by subclasses to return the correct type.

        Returns
        -------
        PositionBase
            A new independent copy
        """

    def timeorder(self) -> Self:
        """
        Sort in increasing time order.

        Returns
        -------
        PositionBase
            New instance of same type, sorted by time

        Examples
        --------
        >>> pvt_unordered = pvtcart(states_shuffled, None)
        >>> pvt_ordered = pvt_unordered.timeorder()
        """
        if self.time is None or self.isscalar:
            return self.copy()
        # A stable sort keeps states with equal times in their order
        return self[self.time.argsort(kind="stable")]

    def concatenate(self, other: Self | list[Self]) -> Self:
        """
        Concatenate rows from other objects onto the end of this object.

        All rows are joined in one pass, so the cost is linear in the total
        number of rows however many objects are given.

        Parameters
        ----------
        other : PositionBase or list of PositionBase
            Another instance of the same type, or a list of instances

        Returns
        -------
        PositionBase
            self (modified in place)

        Raises
        ------
        TypeError
            If any object is of a different type from this one
        ValueError
            If any object has a different frame from this one, or if some
            objects have times and others don't

        Notes
        -----
        An ``aux`` key missing from some of the objects is filled with
        empty strings for their states, or with NaN if it is a quantity.

        Examples
        --------
        >>> pvt1 = pvtcart(states1, None)
        >>> pvt2 = pvtcart(states2, None)
        >>> pvt1.concatenate(pvt2)
        >>> len(pvt1)
        10
        """
        others = list(other) if isinstance(other, list) else [other]
        if not others:
            return self
        if any(type(item) is not type(self) for item in others):
            raise TypeError(f"Can only concatenate {type(self).__name__} objects")
        if any(item.frame != self.frame for item in others):
            raise ValueError("Cannot concatenate states with different frames")
        parts = [self, *others]
        timed = [item.time is not None for item in parts]
        if any(timed) and not all(timed):
            raise ValueError("Cannot concatenate states with and without times")
        rows = [1 if item.isscalar else len(item) for item in parts]

        keys = list(dict.fromkeys(key for item in parts for key in item.aux))
        aux = {key: _aux_column(key, parts, rows) for key in keys}
        # A single state becomes one row: (3,) -> (1, 3) for positions,
        # () -> (1,) for structured states
        self._cartesian = np.concatenate(
            [
                item.cartesian[np.newaxis] if item.isscalar else item.cartesian
                for item in parts
            ]
        )
        self._spherical = None  # Clear cached spherical coordinates
        if all(timed):
            # np.concatenate keeps each Time's full two-part precision and
            # converts to the first one's scale.
            self.time = np.concatenate(
                [
                    item.time.reshape(1) if item.time.isscalar else item.time
                    for item in parts
                ]
            )
        self.isscalar = False
        self.aux = aux
        return self

    def merge(self, other: Self | list[Self]) -> Self:
        """
        Merge with another object and put in time order.

        Parameters
        ----------
        other : PositionBase
            Another instance of the same type

        Returns
        -------
        PositionBase
            New instance of same type, merged and sorted

        Examples
        --------
        >>> pvt_combined = pvt1.merge(pvt2)
        """
        return self.copy().concatenate(other).timeorder()

    def to_array(
        self,
        time_format: str = atime.prefnumabstime,
        *,
        specunits: Mapping[str, Any] = units.prefunits,
        time_scale: str = "utc",
    ) -> np.ndarray:
        """Convert to a NumPy array. The resulting array can be read back
        with `pvtcart()`, whose defaults match these.

        Parameters
        ----------
        time_format : str, optional
            Format for the time column (default: 'mjd'). A float64 MJD
            resolves about 1 µs at current epochs. If the array will be
            saved in printed form, print it at full precision:
            ``np.set_printoptions(precision=17, suppress=True)``.
        specunits : dict, optional
            Units for the position and velocity columns, looked up by
            physical type ("length", "speed"). Default is `prefunits`
            (km and km/s), the same default `pvtcart` assumes. Use
            ``tell.siunits`` for m and m/s.
        time_scale : str, optional
            Time scale of the time column (default: 'utc'). The array does
            not record it; pass the same ``time_scale`` to `pvtcart`.

        Returns
        -------
        ndarray
            For `PositionT`: shape (N, 4) with columns [px, py, pz, time].
            For `PositionVelocityT`: shape (N, 7) with columns
            [px, py, pz, vx, vy, vz, time].
            Without a time, the time column is omitted and a single state
            is one-dimensional.

        Notes
        -----
        Auxiliary attributes and the frame are not included in the array.

        Examples
        --------
        >>> pvt = tell.pvtcart(state, time)
        >>> arr = pvt.to_array()
        >>> arr.shape
        (1, 7)
        >>> arr[0, :3]  # position in km
        array([5740.1326835, 3314.06715  ,    0.       ])

        >>> np.save("arr.npy", arr)  # Save to a file
        >>> pvt_reload = tell.pvtcart(np.load("arr.npy"), None)  # Reload

        In SI units:

        >>> arr = pvt.to_array(specunits=tell.siunits)
        >>> pvt_reload = tell.pvtcart(arr, None, tell.siunits)
        """
        columns = [np.asarray(self.position_vector.to_value(specunits["length"]))]
        if self.has_velocity:
            columns.append(
                np.asarray(
                    self.cartesian[pvhelper._eph_vel].to_value(specunits["speed"])
                )
            )
        if self.time is None:
            return np.hstack(columns)
        columns = [np.atleast_2d(column) for column in columns]
        times = atime.to_array(self.time, time_format, time_scale)
        columns.append(times.reshape(-1, 1))
        return np.hstack(columns)

    def ephemeris(
        self,
        elapsed: bool = True,
        reftime: str | astropy.time.Time | None = "epoch",
        coordinate_type: str = "cartesian",
        columnnames: Sequence[str] | None = None,
        components: bool | None = None,
        pvformats: Sequence[str] = (pvhelper._pos_format, pvhelper._vel_format),
    ) -> TimeSeries:
        """
        Create an AstroPy time series.

        For `PositionT`: Creates a time series with position only.
        For `PositionVelocityT`: Creates a time series with position and velocity.
        Both include any `aux` attributes.

        Parameters
        ----------
        elapsed : bool, optional
            If True (default), add a column with elapsed time from previous step
        reftime : str, optional
            Reference time format (default: 'epoch')
        coordinate_type: str, optional
            'cartesian' (default) or 'spherical'; any other value raises
            `ValueError`.
        columnnames : list of str, optional
            Names for data columns only: [position, velocity] when velocity
            is present, or [position] for position-only objects. The time
            column is always named 'time'. For spherical coordinates, these
            names prefix their native component names. Do not include 'time'
            in this list; replace legacy [time, position, velocity] lists
            with [position, velocity] by dropping the leading 'time'. If the
            object has a non-empty `name` attribute, its value is converted
            to text and prefixes each data column.
        components : bool, optional
            If True, split Cartesian 3-vectors into scalar components named
            with '_x', '_y', and '_z' suffixes. If False, keep Cartesian
            vectors compact. If omitted, position-only Cartesian output uses
            its legacy split layout when default column names are used;
            custom column names produce compact position-only output.
            Spherical coordinates are already represented by scalar components.
        pvformats : tuple of str, optional
            Tuple of (position_format, velocity_format) for display

        Returns
        -------
        `~astropy.timeseries.TimeSeries`
            AstroPy time series with the data. Its ``meta["frame"]`` is the
            states' frame descriptor, or ``None``; ``.pvt()`` on the table
            or one of its rows restores it.

        Examples
        --------
        >>> pvt = pvtcart(SATELLITE_STATES, None)
        >>> ts = pvt.ephemeris()
        >>> print(ts)

        Ephemeris in spherical coordinates (angle names follow the frame; see
        `spherical_angle_names`)

        >>> pvt.ephemeris(coordinate_type="spherical")

        Create ephemeris without elapsed time column:

        >>> ts = pvt.ephemeris(elapsed=False)

        With custom column names:

        >>> ts = pvt.ephemeris(columnnames=["pos", "vel"])

        Prefix the default position and velocity names:

        >>> pvt.name = "Satellite"
        >>> ts = pvt.ephemeris()
        >>> ts.colnames  # 'time' is unchanged
        ['time', 'Satellite position', 'Satellite velocity']
        """
        if self.isscalar:
            raise ValueError("Cannot generate ephemeris from scalar")
        if coordinate_type not in ("cartesian", "spherical"):
            raise ValueError(
                "coordinate_type must be 'cartesian' or 'spherical', not "
                f"{coordinate_type!r}"
            )

        # Determine column names based on velocity presence.
        has_velocity = self.has_velocity
        expected_names = 2 if has_velocity else 1
        custom_columnnames = columnnames is not None
        if not custom_columnnames:
            columnnames = (
                [pvhelper._eph_pos, pvhelper._eph_vel]
                if has_velocity
                else [pvhelper._eph_pos]
            )
        elif len(columnnames) != expected_names:
            expected = "[position, velocity]" if has_velocity else "[position]"
            count_noun = "name" if expected_names == 1 else "names"
            raise ValueError(
                f"columnnames must contain exactly {expected_names} "
                f"data-column {count_noun} {expected}; got {len(columnnames)}. "
                "The time column is always named 'time'; drop the leading "
                "'time' entry from legacy lists."
            )
        else:
            columnnames = list(columnnames)

        name_prefix = getattr(self, "name", None)
        if name_prefix is not None:
            name_prefix = str(name_prefix)

        def prefix_column(name):
            return f"{name_prefix} {name}" if name_prefix else name

        data_names = [prefix_column(name) for name in columnnames]

        ts = TimeSeries(time=self.time)
        ts.meta["frame"] = self.frame
        if coordinate_type == "cartesian":
            pos = self.position_vector
            vel = self.velocity_vector
            # Keep the historical split layout for default position-only
            # output while honoring explicit components=False and custom names.
            split_components = (
                components
                if components is not None
                else not custom_columnnames and not has_velocity
            )
            if split_components:
                labels = ("x", "y", "z")
                for i, label in enumerate(labels):
                    name = f"{data_names[0]}_{label}"
                    ts[name] = pos[..., i]
                    ts[name].info.format = pvformats[0]
                if has_velocity:
                    for i, label in enumerate(labels):
                        name = f"{data_names[1]}_{label}"
                        ts[name] = vel[..., i]
                        ts[name].info.format = pvformats[1]
            else:
                ts[data_names[0]] = pos
                ts[data_names[0]].info.format = pvformats[0]
                if has_velocity:
                    ts[data_names[1]] = vel
                    ts[data_names[1]].info.format = pvformats[1]
        else:
            spherical = self.spherical
            fields = spherical.dtype.names
            position_fields = fields[:3]
            velocity_fields = fields[3:] if has_velocity else ()

            def spherical_column_name(data_name, field):
                base_name = f"{data_name}_{field}" if custom_columnnames else field
                return prefix_column(base_name)

            for field in position_fields:
                name = spherical_column_name(columnnames[0], field)
                ts[name] = spherical[field]
                ts[name].info.format = pvformats[0]
            for field in velocity_fields:
                name = spherical_column_name(columnnames[1], field)
                ts[name] = spherical[field]
                ts[name].info.format = pvformats[1]

        # Add aux attributes if present
        for key, value in self.aux.items():
            ts[key] = value

        # Add elapsed time column
        if elapsed:
            elapsed_times = [dt.quantity_str for dt in np.diff(self.time)]
            elapsed_times.insert(0, "")
            ts.add_column(elapsed_times, index=1, name="elapsed")

        # Apply reference time formatting
        if reftime is not None:
            atime.fromtime(ts, reftime=reftime, copy=False)

        return ts


# END class PositionBase()

##################################################
####   PositionT: Position with optional time ####
##################################################


class PositionT(PositionBase):
    """
    Position in space with optional time (no velocity information).

    Supports lazy conversion between Cartesian and spherical coordinates.
    Can include auxiliary attributes for metadata, flags, etc.

    Parameters
    ----------
    time : `~astropy.time.Time` or None
        The date and time of the position
    aux : dict, optional
        Dictionary of auxiliary attributes (metadata, labels, flags)
    cartesian : `~astropy.units.Quantity`, optional
        Cartesian position as a 3-vector or N×3 array
    spherical : `~astropy.units.Quantity`, optional
        Spherical position: two angles and distance, named by the frame
        (see `spherical_angle_names`)
    pv : `~astropy.units.Quantity`, optional
        Legacy parameter name for cartesian (for backwards compatibility)

    Attributes
    ----------
    cartesian : `~astropy.units.Quantity`
        Cartesian coordinates (lazily computed from spherical if needed)
    spherical : `~astropy.units.Quantity`
        Spherical coordinates (lazily computed from Cartesian if needed)
    position_vector : `~astropy.units.Quantity`
        Just the position 3-vector
    has_velocity : bool
        Always False for PositionT

    Examples
    --------
    Create a position from Cartesian coordinates:

    >>> import astropy.time
    >>> import astropy.units as u
    >>> import numpy as np
    >>> pos_cart = np.array([5740132.6835, 3314067.15, 0.0]) * u.km
    >>> time = astropy.time.Time(60676.0, format="mjd")
    >>> pos = PositionT(time=time, cartesian=pos_cart)

    Access spherical coordinates (computed lazily):

    >>> sph = pos.spherical
    >>> print(sph["rtasc"], sph["decl"], sph["distance"])

    Create from multiple positions:

    >>> positions = (
    ...     np.array(
    ...         [
    ...             [5740132.6835, 3314067.15, 0.0],
    ...             [4581815.8086, 4512263.1753, 1616826.6336],
    ...         ]
    ...     )
    ...     * u.km
    ... )
    >>> times = astropy.time.Time([60676.0, 60676.0035], format="mjd")
    >>> pos_series = PositionT(time=times, cartesian=positions)
    >>> len(pos_series)
    2

    See Also
    --------
    PositionVelocityT : Position with velocity information
    pvtcart : Helper function to create position/velocity objects
    """

    def __init__(
        self,
        time: astropy.time.Time | None,
        aux: dict[str, Any] | None = None,
        cartesian: u.Quantity | None = None,
        spherical: u.Quantity | None = None,
        pv: u.Quantity | None = None,
        frame: FrameDescriptor | None = None,
    ) -> None:
        """Initialize PositionT, passing pv parameter to parent."""
        super().__init__(time, aux, cartesian, spherical, pv, frame)

    _spherical_has_velocity = False

    def _cartesian_to_spherical(self, cartesian):
        """
        Convert a Cartesian position to spherical coordinates.

        Parameters
        ----------
        cartesian : `~astropy.units.Quantity`
            Cartesian position vector(s), shape ``(3,)`` or ``(N, 3)``, or the
            structured equivalent with a ``position`` field

        Returns
        -------
        `~astropy.units.Quantity`
            Structured quantity with the frame's angle names and ``distance``
        """
        if cartesian.dtype.names:
            cartesian = cartesian[pvhelper._eph_pos]
        sph = CartesianRepresentation(cartesian, xyz_axis=-1).represent_as(
            SphericalRepresentation
        )
        ret = pvhelper._sphericalpv(
            [_from_lon(sph.lon, self.frame), sph.lat, sph.distance],
            None,
            labels=list(_spherical_names(self.frame)),
        )
        return quant.change_units(ret, unit_lookup=units.prefunits)

    def _spherical_to_cartesian(self, spherical):
        """
        Convert spherical coordinates to a Cartesian position.

        Parameters
        ----------
        spherical : `~astropy.units.Quantity`
            Structured quantity with two angles and ``distance``

        Returns
        -------
        `~astropy.units.Quantity`
            Cartesian position, shape ``(3,)`` for one state or ``(N, 3)``
        """
        lon, lat, distance = _present_names(spherical)
        sph = SphericalRepresentation(
            lon=_to_lon(spherical[lon], lon),
            lat=spherical[lat],
            distance=spherical[distance],
        )
        return sph.to_cartesian().get_xyz(xyz_axis=-1).to(units.prefunits["length"])

    def copy(self) -> PositionT:
        """
        Create a copy of this PositionT.

        Returns
        -------
        PositionT
            A new independent copy

        Examples
        --------
        >>> pos1 = PositionT(time=time, cartesian=pos)
        >>> pos2 = pos1.copy()
        >>> pos2.aux["label"] = "modified"  # doesn't affect pos1
        """
        # Copy only the representation that is defined, to avoid computing the other
        if self._cartesian is not None:
            return PositionT(
                time=self.time.copy() if self.time is not None else None,
                aux=self._copy_aux(),
                cartesian=self.cartesian.copy(),
                frame=self.frame,
            )
        else:
            return PositionT(
                time=self.time.copy() if self.time is not None else None,
                aux=self._copy_aux(),
                spherical=self.spherical.copy(),
                frame=self.frame,
            )


##################################################
####   PositionVelocityT: Full state vector   ####
##################################################


class PositionVelocityT(PositionBase):
    """
    Orbital state vector with position, velocity, and time.

    Each field can have multiple rows, corresponding to an ephemeris.
    Supports lazy conversion between Cartesian and spherical coordinates.

    Parameters
    ----------
    time : `~astropy.time.Time`
        The date and time of the state(s)
    aux : dict, optional
        Dictionary of auxiliary attributes (metadata, labels, flags)
    cartesian : `~astropy.units.Quantity`, optional
        Cartesian state vector with 'position' and 'velocity' fields
    spherical : `~astropy.units.Quantity`, optional
        Spherical state vector with position and velocity components
    pv : `~astropy.units.Quantity`, optional
        Legacy parameter name for cartesian (for backwards compatibility)

    Attributes
    ----------
    cartesian : `~astropy.units.Quantity`
        Cartesian state vector (position and velocity)
    spherical : `~astropy.units.Quantity`
        Spherical state vector (lazily computed)
    position_vector : `~astropy.units.Quantity`
        Just the position 3-vector
    position : PositionT
        Extract position-only as a PositionT object
    has_velocity : bool
        Always True for PositionVelocityT
    pv : `~astropy.units.Quantity`
        Legacy alias for cartesian

    Examples
    --------
    Create from a single state vector:

    >>> import numpy as np
    >>> import astropy.time as atime
    >>> state = np.array(
    ...     [5740.1326835, 3314.06715, 0.0, -2.7508268, 4.7645718, 5.5016537]
    ... )  # km, km/s
    >>> time = atime.Time(60676.0, format="mjd")
    >>> pvt = pvtcart(state, time)
    >>> print(pvt.cartesian)

    Create from multiple states with time in array:

    >>> states = np.array(
    ...     [
    ...         [
    ...             5740132.6835,
    ...             3314067.15,
    ...             0.0,
    ...             -2750.8268,
    ...             4764.5718,
    ...             5501.6537,
    ...             60676.0,
    ...         ],
    ...         [
    ...             4581815.8086,
    ...             4512263.1753,
    ...             1616826.6336,
    ...             -4891.449,
    ...             3141.5916,
    ...             5166.4227,
    ...             60676.0035,
    ...         ],
    ...     ]
    ... )
    >>> pvt_series = pvtcart(states, None, siunits)  # m, m/s, MJD (UTC)
    >>> ephemeris = pvt_series.ephemeris()

    Extract position only:

    >>> pos = pvt.position
    >>> isinstance(pos, PositionT)
    True

    See Also
    --------
    PositionT : Position without velocity information
    pvtcart : Helper function to create position/velocity objects
    """

    def __init__(
        self,
        time: astropy.time.Time | None,
        aux: dict[str, Any] | None = None,
        cartesian: u.Quantity | None = None,
        spherical: u.Quantity | None = None,
        pv: u.Quantity | None = None,
        frame: FrameDescriptor | None = None,
    ) -> None:
        """Initialize PositionVelocityT, passing pv parameter to parent."""
        super().__init__(time, aux, cartesian, spherical, pv, frame)

    if TYPE_CHECKING:

        @property
        def velocity_vector(self) -> u.Quantity: ...

    @property
    def pv(self) -> u.Quantity:
        """
        Legacy property name for cartesian coordinates.

        Returns
        -------
        `~astropy.units.Quantity`
            Cartesian state vector (same as cartesian property)
        """
        return self.cartesian

    @pv.setter
    def pv(self, value: u.Quantity) -> None:
        """
        Legacy setter for cartesian coordinates.

        Parameters
        ----------
        value : `~astropy.units.Quantity`
            Cartesian state vector to set
        """
        self.cartesian = value

    @property
    def position(self) -> PositionT:
        """
        Extract position-only as a PositionT object.

        Returns
        -------
        PositionT
            New PositionT object with position but no velocity

        Examples
        --------
        >>> pvt = pvtcart(state, time)
        >>> pos = pvt.position
        >>> pos.has_velocity
        False
        """
        return PositionT(
            time=self.time,
            aux=self._copy_aux(),
            cartesian=self.position_vector,
            frame=self.frame,
        )

    _spherical_has_velocity = True

    def _cartesian_to_spherical(self, cartesian):
        """
        Convert a Cartesian state to spherical coordinates and their rates.

        Parameters
        ----------
        cartesian : `~astropy.units.Quantity`
            Structured Cartesian state with position and velocity fields

        Returns
        -------
        `~astropy.units.Quantity`
            Structured quantity with the frame's angle names, ``distance``, and
            their time derivatives (suffix ``_r``)
        """
        position = CartesianRepresentation(cartesian[pvhelper._eph_pos], xyz_axis=-1)
        velocity = CartesianDifferential(cartesian[pvhelper._eph_vel], xyz_axis=-1)
        sph = position.with_differentials(velocity).represent_as(
            SphericalRepresentation, differential_class=SphericalDifferential
        )
        rates = sph.differentials["s"]
        topocentric = _spherical_names(self.frame) == TOPOCENTRIC_NAMES
        ret = pvhelper._sphericalpv(
            [_from_lon(sph.lon, self.frame), sph.lat, sph.distance],
            [
                -rates.d_lon if topocentric else rates.d_lon,
                rates.d_lat,
                rates.d_distance,
            ],
            labels=list(_spherical_names(self.frame)),
        )
        return quant.change_units(ret, unit_lookup=units.prefunits)

    def _spherical_to_cartesian(self, spherical):
        """
        Convert spherical coordinates and their rates to a Cartesian state.

        Parameters
        ----------
        spherical : `~astropy.units.Quantity`
            Structured quantity with two angles, ``distance`` and their time
            derivatives (suffix ``_r``)

        Returns
        -------
        `~astropy.units.Quantity`
            Structured Cartesian state with position and velocity fields
        """
        lon, lat, distance = _present_names(spherical)
        sign = -1 if lon == TOPOCENTRIC_NAMES[0] else 1
        rates = SphericalDifferential(
            d_lon=sign * spherical[lon + "_r"],
            d_lat=spherical[lat + "_r"],
            d_distance=spherical[distance + "_r"],
        )
        sph = SphericalRepresentation(
            lon=_to_lon(spherical[lon], lon),
            lat=spherical[lat],
            distance=spherical[distance],
            differentials=rates,
        )
        cart = sph.represent_as(
            CartesianRepresentation, differential_class=CartesianDifferential
        )
        position = cart.get_xyz(xyz_axis=-1).to(units.prefunits["length"])
        velocity = (
            cart.differentials["s"].get_d_xyz(xyz_axis=-1).to(units.prefunits["speed"])
        )
        return pvhelper._cartesianpv((position, velocity), None)

    def copy(self) -> PositionVelocityT:
        """
        Create a copy of this PositionVelocityT.

        Returns
        -------
        PositionVelocityT
            A new independent copy

        Examples
        --------
        >>> import tellurion as tell
        >>> pvt1 = tell.pvtcart(state, time)
        >>> pvt2 = pvt1.copy()
        >>> pvt2.aux["label"] = "modified"  # doesn't affect pvt1
        """
        # Only copy the attribute that's currently defined to avoid
        # unnecessary computation
        if self._cartesian is not None:
            return PositionVelocityT(
                time=self.time.copy() if self.time is not None else None,
                cartesian=self.cartesian.copy(),
                aux=self._copy_aux(),
                frame=self.frame,
            )
        else:
            return PositionVelocityT(
                time=self.time.copy() if self.time is not None else None,
                spherical=self.spherical.copy(),
                aux=self._copy_aux(),
                frame=self.frame,
            )

    @property
    def plot(self) -> PlotAccessor:
        """Plots of this series: see `~tellurion.core.plotaccess.PlotAccessor`.

        For example, ``states.plot.groundtrack()`` or
        ``states.plot.orbit3d()``.
        """
        from tellurion.core.plotaccess import PlotAccessor  # noqa: PLC0415

        return PlotAccessor(self)

    def pvt(self) -> PositionVelocityT:
        """
        Return self (for API consistency).

        Returns
        -------
        PositionVelocityT
            self

        Notes
        -----
        This method exists for consistency with the `.pvt()` method added to
        AstroPy TimeSeries and Table Row objects.
        """
        return self

    def kepler(
        self,
        forceenv: ForceEnvironment | dict[str, Any] | None = None,
        mean_time_element: bool = True,
    ) -> ElementSetT:
        """Convert this Cartesian state to a Keplerian element set.

        Parameters
        ----------
        forceenv : `~tellurion.ForceEnvironment`, optional
            Supplies the Earth's gravitational parameter and equatorial
            radius.
        mean_time_element : bool, optional
            Whether to give the position in the orbit as a mean value,
            ``ma``, the default, or as a true one, ``ta``.

        Returns
        -------
        `~tellurion.ElementSetT`
            The osculating elements at the state's epoch, or a series for a
            series of states. The values are in its ``elements``.
        """
        ork_element = importlib.import_module("tellurion.ork.element")
        kwargs = {"mean_time_element": mean_time_element}
        if forceenv is not None:
            kwargs["forceenv"] = forceenv
        return ork_element._kepler(self, **kwargs)

    def equinoctial(
        self,
        forceenv: ForceEnvironment | dict[str, Any] | None = None,
        mean_time_element: bool = True,
    ) -> ElementSetT:
        """Convert this Cartesian state to an equinoctial element set.

        Parameters
        ----------
        forceenv : `~tellurion.ForceEnvironment`, optional
            Supplies the Earth's gravitational parameter and equatorial
            radius.
        mean_time_element : bool, optional
            Whether to give the position in the orbit as a mean value,
            ``ml``, the default, or as a true one, ``tl``.

        Returns
        -------
        `~tellurion.ElementSetT`
            The osculating elements at the state's epoch, or a series for a
            series of states. The values are in its ``elements``.
        """
        ork_element = importlib.import_module("tellurion.ork.element")
        kwargs = {"mean_time_element": mean_time_element}
        if forceenv is not None:
            kwargs["forceenv"] = forceenv
        return ork_element._equinoctial(self, **kwargs)

    def circular(
        self,
        forceenv: ForceEnvironment | dict[str, Any] | None = None,
        mean_time_element: bool = True,
    ) -> ElementSetT:
        """Convert this Cartesian state to a circular element set.

        Parameters
        ----------
        forceenv : `~tellurion.ForceEnvironment`, optional
            Supplies the Earth's gravitational parameter and equatorial
            radius.
        mean_time_element : bool, optional
            Whether to give the position in the orbit as a mean value,
            ``mla``, the default, or as a true one, ``tla``.

        Returns
        -------
        `~tellurion.ElementSetT`
            The osculating elements at the state's epoch, or a series for a
            series of states. The values are in its ``elements``.
        """
        ork_element = importlib.import_module("tellurion.ork.element")
        kwargs = {"mean_time_element": mean_time_element}
        if forceenv is not None:
            kwargs["forceenv"] = forceenv
        return ork_element._circular(self, **kwargs)


# END class PositionVelocityT

##################################################
####    Make PositionT,  PositionVelocityT    ####
##################################################


# The data shape determines the return class, which static types cannot express.
def pvtcart(
    pv: np.typing.ArrayLike | u.Quantity | Sequence[Any],
    time: astropy.time.Time
    | u.Quantity
    | str
    | float
    | datetime
    | np.datetime64
    | Iterable[Any]
    | None,
    specunits: Mapping[str, Any] = units.prefunits,
    frame: FrameDescriptor | None = None,
    *,
    time_format: str = atime.prefnumabstime,
    time_scale: str = "utc",
) -> PositionVelocityT | Any:  # noqa: ANN401
    """Make a state or position from its Cartesian components.

    Parameters
    ----------
    pv : array-like
        Position and optionally velocity data. Can be:

        - 3-element array: position only [x, y, z] → returns `PositionT`
        - 6-element array: [x, y, z, vx, vy, vz] → returns `PositionVelocityT`
        - N×3 array: multiple positions → returns `PositionT`
        - N×6 array: multiple states → returns `PositionVelocityT`
        - N×4 array: positions with time as last column → returns `PositionT`
        - N×7 array: states with time as last column → returns `PositionVelocityT`
        - list of numbers, or list of equal-length lists: as the array above
        - `~astropy.units.Quantity` with length units, of width 3 (N×3),
          or a list of 3 length Quantities, or of 3 length and 3 speed
          Quantities: units are converted
        - tuple ``(position, velocity)`` or ``(position,)`` of lists, arrays
          or Quantities, or a list of such tuples, one per state

        A Quantity array can't mix position and velocity units; pass a
        ``(position, velocity)`` tuple instead.

    time : `~astropy.time.Time` or None
        Time(s) associated with the state(s). If `pv` has 4 or 7 columns,
        the last column is the time, read with ``time_format`` and
        ``time_scale``.
    specunits : dict, optional
        The units to be assigned to plain numbers in `pv`. Default is
        `prefunits`, which expects km and km/s. Quantities keep their own
        units.
    frame : `~tellurion.FrameDescriptor`, optional
        The frame the coordinates are in, such as
        ``tell.FrameDescriptor("Earth", "EME2000")``. It doesn't convert them;
        ``state.transform_to(frame)`` does. If omitted, the frame is unspecified,
        and the state can't be transformed.
    time_format : str, optional
        Format of a time column (default: 'mjd').
    time_scale : str, optional
        Time scale of a time column (default: 'utc'). `to_array` uses the
        same defaults, so its output reads back unchanged.

    Returns
    -------
    PositionT or PositionVelocityT
        Appropriate object based on whether velocity is present

    Raises
    ------
    ValueError
        If the data don't have the shape of positions or states, or a position
        isn't a length or a velocity isn't a speed.

    See Also
    --------
    PositionT : Position without velocity
    PositionVelocityT : Position with velocity
    kepler : A state from orbital elements, with ``kepler(...).pvt()``

    Examples
    --------
    A state, with its time and frame. Plain numbers are in km and km/s:

    >>> import astropy.units as u
    >>> import numpy as np
    >>> import tellurion as tell
    >>> epoch = tell.abstime("2027-01-01T00:00:00")
    >>> eme2000 = tell.FrameDescriptor("Earth", "EME2000")
    >>> state = tell.pvtcart([7000, 0, 0, 0, 7.5, 0], epoch, frame=eme2000)
    >>> print(state.position_vector, state.velocity_vector)
    [7000.    0.    0.] km [0.  7.5 0. ] km / s

    The same from quantities, in any units:

    >>> r, v = [7.0e6, 0, 0] * u.m, [0, 7500, 0] * u.m / u.s
    >>> same = tell.pvtcart((r, v), epoch, frame=eme2000)
    >>> bool(np.allclose(same.position_vector, state.position_vector))
    True

    Several states, each with its time (UTC, as a modified Julian date) in the
    last column, here in m and m/s:

    >>> rows = np.array(
    ...     [
    ...         [7.0e6, 0.0, 0.0, 0.0, 7500.0, 0.0, 61406.0],
    ...         [6.9e6, 4.5e5, 0.0, -480.0, 7400.0, 0.0, 61406.0007],
    ...     ]
    ... )
    >>> states = tell.pvtcart(rows, None, tell.siunits)
    >>> print(len(states), states[0].time.iso)
    2 2027-01-01 00:00:00.000

    Position only:

    >>> print(tell.pvtcart([7000, 0, 0] * u.km, epoch).has_velocity)
    False
    """
    if (
        isinstance(pv, list)
        and pv
        and all(
            isinstance(x, tuple) or (isinstance(x, u.Quantity) and x.ndim > 0)
            for x in pv
        )
    ):
        # One state per element, e.g. (position, velocity) tuples
        cart = quant.vstack(
            [pvhelper._cartesianpv(pv1, True, specunits, units.prefunits) for pv1 in pv]
        )
        has_velocity = pvhelper._eph_vel in (cart.dtype.names or ())
        result_class = PositionVelocityT if has_velocity else PositionT
        return result_class(time=atime.abstime(time), cartesian=cart, frame=frame)
    pv = pvhelper._normalize_cartesian_input(pv)
    is_single_state = False
    if isinstance(pv, np.ndarray):
        width = pv.shape[-1]
        if width in (4, 7):
            times = atime.from_array(
                np.atleast_1d(pv[..., width - 1]), time_format, time_scale
            )
            if pv.ndim == 1:
                is_single_state = True
                time = times[0]
            else:
                time = times
    elif isinstance(pv, tuple):
        is_single_state = np.ndim(pv[0]) == 1
    cart = pvhelper._cartesianpv(pv, None, specunits, units.prefunits)

    # Create the appropriate object
    if cart.dtype.names and pvhelper._eph_vel in cart.dtype.names:
        result = PositionVelocityT(
            time=atime.abstime(time), cartesian=cart, frame=frame
        )
    else:
        result = PositionT(time=atime.abstime(time), cartesian=cart, frame=frame)

    # Force scalar if input was 1D array with time
    if is_single_state:
        result.isscalar = True

    return result


def _pvtattr(object, isscalar):
    """
    Create PositionVelocityT or PositionT from any object with time and position.

    This is used to add `.pvt()` methods to AstroPy classes.

    Parameters
    ----------
    object : object
        Any object (e.g., ephemeris, TimeSeries, Table Row) that has time,
        position, and optionally velocity properties
    isscalar : bool
        Whether the object represents a single epoch

    Returns
    -------
    PositionVelocityT or PositionT
        Appropriate object based on whether velocity is present. Its frame
        is the table's ``meta["frame"]`` (a row's table's), as written by
        `PositionBase.ephemeris`, or ``None`` if there is none.

    Raises
    ------
    ValueError
        If the object doesn't have the required time and position attributes

    Notes
    -----
    This function is used internally to monkey-patch `.pvt()` methods onto
    AstroPy's TimeSeries and Table Row classes.
    """

    def hasthing(object, thing):
        return hasattr(object, thing) or (
            hasattr(object, "colnames") and thing in object.colnames
        )

    if hasthing(object, pvhelper._eph_time) and hasthing(object, pvhelper._eph_pos):
        table = getattr(object, "table", object)  # a Row's table
        frame = getattr(table, "meta", {}).get("frame")
        if hasthing(object, pvhelper._eph_vel):
            cart = pvhelper._cartesianpv(
                (object[pvhelper._eph_pos], object[pvhelper._eph_vel]), isscalar
            )
            return PositionVelocityT(
                time=object[pvhelper._eph_time], cartesian=cart, frame=frame
            )
        else:
            return PositionT(
                time=object[pvhelper._eph_time],
                cartesian=object[pvhelper._eph_pos],
                frame=frame,
            )
    else:
        raise ValueError(
            "Cannot make a PositionVelocityT or PositionT from this object"
        )


# Monkey-patch .pvt() methods onto AstroPy classes
astropy.timeseries.TimeSeries.pvt = lambda self: _pvtattr(self, False)
astropy.table.row.Row.pvt = lambda self: _pvtattr(self, True)

##################################################
#### Legacy aliases for backward compatibility ####
##################################################

# Create aliases for backward compatibility
PVT = PositionVelocityT
