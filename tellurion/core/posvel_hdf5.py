"""
HDF5 serialization support for PositionT and PositionVelocityT classes.

This module extends astropy-hdf5io to support the custom position/velocity classes.
Simply import this module after importing astropy_hdf5io to enable serialization.
"""

import h5py
import numpy as np
from fsc.hdf5_io import subscribe_hdf5

from tellurion.core.frame import FrameDescriptor, FrameKind
from tellurion.core.posvel import PositionT, PositionVelocityT


def _write_frame_descriptor(state, hdf5_handle):
    hdf5_handle.attrs["has_frame"] = state.frame is not None
    if state.frame is not None:
        hdf5_handle.attrs["frame_origin"] = state.frame.origin
        hdf5_handle.attrs["frame_axes"] = state.frame.axes
        hdf5_handle.attrs["frame_kind"] = state.frame.kind.value
        hdf5_handle.attrs["frame_reference"] = state.frame.reference or ""


def _read_frame_descriptor(hdf5_handle):
    if not hdf5_handle.attrs.get("has_frame", False):
        return None
    reference = hdf5_handle.attrs.get("frame_reference", "")
    if isinstance(reference, bytes):
        reference = reference.decode()
    return FrameDescriptor(
        origin=hdf5_handle.attrs["frame_origin"],
        axes=hdf5_handle.attrs["frame_axes"],
        kind=FrameKind(hdf5_handle.attrs["frame_kind"]),
        reference=reference or None,
    )


def _write_aux(state, hdf5_handle):
    """Store ``aux``: labels as string attributes, one per key (an array of
    strings for a series), and other values as HDF5 objects."""
    from fsc.hdf5_io import to_hdf5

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
                aux_group.attrs.create(str(key), data=array.astype(object),
                                       dtype=h5py.string_dtype())
            continue
        try:
            to_hdf5(value, aux_group.create_group(str(key)))
        except (TypeError, ValueError):
            aux_group.attrs[str(key)] = str(value)


def _read_aux(hdf5_handle):
    """Load ``aux``, including files written when a series stored its labels
    as one space-separated string per key."""
    from fsc.hdf5_io import from_hdf5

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
            value = np.array([item.decode() if isinstance(item, bytes) else item
                              for item in value], dtype=str)
        elif isinstance(value, str) and series:
            value = value.split(" ")  # the format before per-row arrays
        aux[key] = value
    return aux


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
    from fsc.hdf5_io import to_hdf5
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
        from fsc.hdf5_io import from_hdf5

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
    from fsc.hdf5_io import to_hdf5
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
        from fsc.hdf5_io import from_hdf5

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
