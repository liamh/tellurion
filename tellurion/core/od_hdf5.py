"""HDF5 serialization of orbit determination's types."""

import numpy as np
from fsc.hdf5_io import from_hdf5, subscribe_hdf5, to_hdf5

from tellurion.core.covariance import Covariance
from tellurion.core.frame import FrameDescriptor


def _covariance_to_hdf5(self, hdf5_handle):
    """Serialize a Covariance to HDF5."""
    hdf5_handle["type_tag"] = "tellurion.core.covariance.Covariance"
    to_hdf5(self._state, hdf5_handle.create_group("state"))
    hdf5_handle["own"] = self._own
    hdf5_handle["matrix"] = self._matrix
    hdf5_handle.attrs["parameters"] = " ".join(self._parameters)
    if isinstance(self._form, FrameDescriptor):
        to_hdf5(self._form, hdf5_handle.create_group("frame"))
    else:
        hdf5_handle.attrs["form"] = self._form or ""


Covariance.to_hdf5 = _covariance_to_hdf5


@subscribe_hdf5("tellurion.core.covariance.Covariance", check_on_load=False)
class _CovarianceDeserializer:
    """Deserializer for Covariance"""

    @classmethod
    def from_hdf5(cls, hdf5_handle):
        """Deserialize a Covariance from HDF5."""
        new = Covariance(
            from_hdf5(hdf5_handle["state"]),
            np.array(hdf5_handle["own"]),
            _parameters=tuple(hdf5_handle.attrs["parameters"].split()),
        )
        # Not computed again, so that it is the same to the last digit
        new._matrix = np.array(hdf5_handle["matrix"])
        new._form = (
            from_hdf5(hdf5_handle["frame"])
            if "frame" in hdf5_handle
            else hdf5_handle.attrs["form"] or None
        )
        return new
