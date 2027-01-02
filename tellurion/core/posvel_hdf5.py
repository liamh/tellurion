"""
HDF5 serialization support for PositionT and PositionVelocityT classes.

This module extends astropy-hdf5io to support the custom position/velocity classes.
Simply import this module after importing astropy_hdf5io to enable serialization.
"""

import astropy.coordinates as coord
import astropy.units as u
import h5py
import numpy as np
from fsc.hdf5_io import from_hdf5, subscribe_hdf5, to_hdf5

from tellurion.core.frame import FrameDescriptor, FrameKind
from tellurion.core.posvel import PositionT, PositionVelocityT


def _write_frame_attrs(frame, hdf5_handle):
    hdf5_handle.attrs["has_frame"] = frame is not None
    if frame is not None:
        hdf5_handle.attrs["frame_origin"] = frame.origin
        hdf5_handle.attrs["frame_axes"] = frame.axes
        hdf5_handle.attrs["frame_kind"] = frame.kind.value
        hdf5_handle.attrs["frame_reference"] = frame.reference or ""
        if frame.station is not None:
            _write_station_attrs(frame.station, hdf5_handle)
            hdf5_handle.attrs["frame_earth_model"] = frame.earth_model


def _write_station_attrs(station, hdf5_handle):
    """A topocentric frame's station: its name, location, height type and
    minimum elevation, so the frame can be resolved again once read.
    """
    attrs = hdf5_handle.attrs
    attrs["frame_station_name"] = station.name
    attrs["frame_station_minimum_elevation_deg"] = station.minimum_elevation.degree
    location = station.location
    if isinstance(location, coord.EarthLocation):
        attrs["frame_station_xyz_m"] = [
            value.to_value(u.m) for value in (location.x, location.y, location.z)
        ]
    else:
        attrs["frame_station_lla"] = [
            location["latitude"].to_value(u.deg),
            location["longitude"].to_value(u.deg),
            location["altitude"].to_value(u.m),
        ]
        attrs["frame_station_height"] = station.height


def _read_station_attrs(attrs):
    """The station written by `_write_station_attrs`."""
    from tellurion.core.geodetic import lla  # noqa: PLC0415
    from tellurion.core.geog import Station  # noqa: PLC0415

    def text(value):
        return value.decode() if isinstance(value, bytes) else str(value)

    if "frame_station_xyz_m" in attrs:
        location = coord.EarthLocation.from_geocentric(
            *attrs["frame_station_xyz_m"], unit=u.m
        )
        height = None
    else:
        latitude, longitude, altitude = attrs["frame_station_lla"]
        location = lla(latitude * u.deg, longitude * u.deg, altitude * u.m)
        height = text(attrs["frame_station_height"])
    return Station(
        location,
        text(attrs["frame_station_name"]),
        attrs["frame_station_minimum_elevation_deg"] * u.deg,
        height,
    )


def _write_frame_descriptor(state, hdf5_handle):
    _write_frame_attrs(state.frame, hdf5_handle)


def _read_frame_descriptor(hdf5_handle):
    if not hdf5_handle.attrs.get("has_frame", False):
        return None
    reference = hdf5_handle.attrs.get("frame_reference", "")
    if isinstance(reference, bytes):
        reference = reference.decode()
    # Absent from files written before frames had one: the default model
    earth_model = hdf5_handle.attrs.get("frame_earth_model")
    if isinstance(earth_model, bytes):
        earth_model = earth_model.decode()
    return FrameDescriptor(
        origin=hdf5_handle.attrs["frame_origin"],
        axes=hdf5_handle.attrs["frame_axes"],
        kind=FrameKind(hdf5_handle.attrs["frame_kind"]),
        reference=reference or None,
        station=(
            _read_station_attrs(hdf5_handle.attrs)
            if "frame_station_name" in hdf5_handle.attrs
            else None
        ),
        earth_model=earth_model,
    )


def _write_aux(state, hdf5_handle):
    """Store ``aux``: labels as string attributes, one per key (an array of
    strings for a series), and other values as HDF5 objects.
    """
    hdf5_handle.attrs["has_aux"] = bool(state.aux)
    if not state.aux:
        return
    aux_group = hdf5_handle.create_group("aux")
    for key, value in state.aux.items():
        array = np.asarray(value)
        if array.dtype.kind in "US":
            if array.ndim == 0:
                aux_group.attrs[str(key)] = str(array.item())
            else:
                aux_group.attrs.create(
                    str(key), data=array.astype(object), dtype=h5py.string_dtype()
                )
            continue
        try:
            to_hdf5(value, aux_group.create_group(str(key)))
        except (TypeError, ValueError):
            aux_group.attrs[str(key)] = str(value)


def _read_aux(hdf5_handle):
    """Load ``aux``, including files written when a series stored its labels
    as one space-separated string per key.
    """
    aux = {}
    if not hdf5_handle.attrs.get("has_aux", False):
        return aux
    aux_group = hdf5_handle["aux"]
    for key in aux_group.keys():
        try:
            aux[key] = from_hdf5(aux_group[key])
        except (TypeError, ValueError, KeyError):
            pass
    series = not hdf5_handle.attrs.get("isscalar", True)
    for key in aux_group.attrs.keys():
        if key in aux:
            continue
        value = aux_group.attrs[key]
        if isinstance(value, bytes):
            value = value.decode()
        if isinstance(value, np.ndarray):
            value = np.array(
                [item.decode() if isinstance(item, bytes) else item for item in value],
                dtype=str,
            )
        elif isinstance(value, str) and series:
            value = value.split(" ")  # the format before per-row arrays
        aux[key] = value
    return aux


##################################################
#### HDF5 Support for FrameDescriptor ####
##################################################


def _frame_descriptor_to_hdf5(self, hdf5_handle):
    """Serialize a FrameDescriptor to HDF5, such as a state table's
    ``meta["frame"]``, with the same attributes as a state's frame.
    """
    hdf5_handle["type_tag"] = "tellurion.core.frame.FrameDescriptor"
    _write_frame_attrs(self, hdf5_handle)


FrameDescriptor.to_hdf5 = _frame_descriptor_to_hdf5


@subscribe_hdf5("tellurion.core.frame.FrameDescriptor", check_on_load=False)
class _FrameDescriptorDeserializer:
    """Deserializer for FrameDescriptor"""

    @classmethod
    def from_hdf5(cls, hdf5_handle):
        """Deserialize a FrameDescriptor from HDF5."""
        return _read_frame_descriptor(hdf5_handle)


##################################################
#### HDF5 Support for PositionT ####
##################################################


def _position_t_to_hdf5(self, hdf5_handle):
    """
    Serialize PositionT to HDF5.

    Parameters
    ----------
    hdf5_handle : HDF5 group
        HDF5 group to write data to
    """
    hdf5_handle["type_tag"] = "tellurion.core.posvel.PositionT"

    # Store the cartesian coordinates
    to_hdf5(self.cartesian, hdf5_handle.create_group("cartesian"))

    # Store time if present
    if self.time is not None:
        to_hdf5(self.time, hdf5_handle.create_group("time"))
        hdf5_handle.attrs["has_time"] = True
    else:
        hdf5_handle.attrs["has_time"] = False

    _write_aux(self, hdf5_handle)

    # Store the isscalar flag
    hdf5_handle.attrs["isscalar"] = self.isscalar
    _write_frame_descriptor(self, hdf5_handle)


# Monkey-patch the to_hdf5 method onto PositionT
PositionT.to_hdf5 = _position_t_to_hdf5


@subscribe_hdf5("tellurion.core.posvel.PositionT", check_on_load=False)
class _PositionTDeserializer:
    """Deserializer for PositionT"""

    @classmethod  # This is critical!
    def from_hdf5(cls, hdf5_handle):
        """
        Deserialize PositionT from HDF5.

        Parameters
        ----------
        hdf5_handle : HDF5 group
            HDF5 group to read data from

        Returns
        -------
        PositionT
            Reconstructed PositionT object
        """
        # Load cartesian coordinates
        cartesian = from_hdf5(hdf5_handle["cartesian"])

        # Load time if present
        if hdf5_handle.attrs["has_time"]:
            time = from_hdf5(hdf5_handle["time"])
        else:
            time = None

        aux = _read_aux(hdf5_handle)

        # Create the PositionT object
        return PositionT(
            time=time,
            cartesian=cartesian,
            aux=aux,
            frame=_read_frame_descriptor(hdf5_handle),
        )


##################################################
#### HDF5 Support for PositionVelocityT ####
##################################################


def _position_velocity_t_to_hdf5(self, hdf5_handle):
    """
    Serialize PositionVelocityT to HDF5.

    Parameters
    ----------
    hdf5_handle : HDF5 group
        HDF5 group to write data to
    """
    hdf5_handle["type_tag"] = "tellurion.core.posvel.PositionVelocityT"

    # Store the cartesian state vector (position + velocity)
    to_hdf5(self.cartesian, hdf5_handle.create_group("cartesian"))

    # Store time if present
    if self.time is not None:
        to_hdf5(self.time, hdf5_handle.create_group("time"))
        hdf5_handle.attrs["has_time"] = True
    else:
        hdf5_handle.attrs["has_time"] = False

    _write_aux(self, hdf5_handle)

    # Store the isscalar flag
    hdf5_handle.attrs["isscalar"] = self.isscalar
    _write_frame_descriptor(self, hdf5_handle)


# Monkey-patch the to_hdf5 method onto PositionVelocityT
PositionVelocityT.to_hdf5 = _position_velocity_t_to_hdf5


@subscribe_hdf5("tellurion.core.posvel.PositionVelocityT", check_on_load=False)
class _PositionVelocityTDeserializer:
    """Deserializer for PositionVelocityT"""

    @classmethod  # This is critical!
    def from_hdf5(cls, hdf5_handle):
        """
        Deserialize PositionVelocityT from HDF5.

        Parameters
        ----------
        hdf5_handle : HDF5 group
            HDF5 group to read data from

        Returns
        -------
        PositionVelocityT
            Reconstructed PositionVelocityT object
        """
        # Load cartesian state vector
        cartesian = from_hdf5(hdf5_handle["cartesian"])

        # Load time if present
        if hdf5_handle.attrs["has_time"]:
            time = from_hdf5(hdf5_handle["time"])
        else:
            time = None

        aux = _read_aux(hdf5_handle)

        # Create the PositionVelocityT object
        return PositionVelocityT(
            time=time,
            cartesian=cartesian,
            aux=aux,
            frame=_read_frame_descriptor(hdf5_handle),
        )
