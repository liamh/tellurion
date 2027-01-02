"""HDF5 serialization of orbit determination's types."""

import dataclasses
import json

import astropy.units as u
import h5py
import numpy as np
from fsc.hdf5_io import from_hdf5, subscribe_hdf5, to_hdf5

from tellurion.core.covariance import Covariance
from tellurion.core.force import DragOptions, ForceEnvironment
from tellurion.core.frame import FrameDescriptor
from tellurion.core.measurements import Measurements, _fields, _mask, _masked
from tellurion.core.posvel_hdf5 import _read_station_attrs, _write_station_attrs
from tellurion.core.space_observer import SpaceObserver


def _covariance_to_hdf5(self, hdf5_handle):
    """Serialize a Covariance to HDF5."""
    hdf5_handle["type_tag"] = "tellurion.core.covariance.Covariance"
    to_hdf5(self._state, hdf5_handle.create_group("state"))
    hdf5_handle["own"] = self._own
    hdf5_handle["matrix"] = self._matrix
    hdf5_handle.attrs["parameters"] = "\n".join(self._parameters)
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
            _parameters=tuple(hdf5_handle.attrs["parameters"].splitlines()),
        )
        # Not computed again, so that it is the same to the last digit
        new._matrix = np.array(hdf5_handle["matrix"])
        new._form = (
            from_hdf5(hdf5_handle["frame"])
            if "frame" in hdf5_handle
            else hdf5_handle.attrs["form"] or None
        )
        return new


def _write_observer(observer, hdf5_handle):
    """A station, or an observer in space."""
    if not isinstance(observer, SpaceObserver):
        _write_station_attrs(observer, hdf5_handle)
        return
    hdf5_handle.attrs["space_observer_name"] = observer.name
    to_hdf5(observer.state, hdf5_handle.create_group("state"))
    if observer.forceenv is not None:
        # Numbers, text and the options for drag
        hdf5_handle.attrs["forceenv"] = json.dumps(
            dataclasses.asdict(observer.forceenv)
        )


def _read_observer(hdf5_handle):
    """The observer written by `_write_observer`."""
    attrs = hdf5_handle.attrs
    if "space_observer_name" not in attrs:
        return _read_station_attrs(attrs)
    forceenv = None
    if "forceenv" in attrs:
        fields = json.loads(attrs["forceenv"])
        if fields["drag"] is not None:
            fields["drag"] = DragOptions(**fields["drag"])
        forceenv = ForceEnvironment(**fields)
    return SpaceObserver(
        from_hdf5(hdf5_handle["state"]), attrs["space_observer_name"], forceenv
    )


def _measurements_to_hdf5(self, hdf5_handle):
    """Serialize Measurements to HDF5."""
    hdf5_handle["type_tag"] = "tellurion.core.measurements.Measurements"
    to_hdf5(self._time, hdf5_handle.create_group("time"))
    hdf5_handle.create_dataset(
        "station", data=self._names.astype(object), dtype=h5py.string_dtype()
    )
    hdf5_handle.create_dataset(
        "second_station", data=self._second.astype(object), dtype=h5py.string_dtype()
    )
    if self._transmit_freq is not None:
        freq = self._transmit_freq
        hdf5_handle["transmit_freq"] = getattr(freq, "unmasked", freq).to_value(u.Hz)
    stations = hdf5_handle.create_group("stations")
    for index, station in enumerate(self._stations.values()):
        _write_observer(station, stations.create_group(str(index)))
    for key, quantity in (("obs", self._obs), ("sigma", self._sigma)):
        group = hdf5_handle.create_group(key)
        for name, column in _fields(quantity).items():
            value = group.create_dataset(
                name, data=getattr(column, "unmasked", column).value
            )
            value.attrs["unit"] = column.unit.to_string()
            group[f"{name}_mask"] = _mask(column)
    if self._frame is not None:
        to_hdf5(self._frame, hdf5_handle.create_group("frame"))


Measurements.to_hdf5 = _measurements_to_hdf5


@subscribe_hdf5("tellurion.core.measurements.Measurements", check_on_load=False)
class _MeasurementsDeserializer:
    """Deserializer for Measurements"""

    @classmethod
    def from_hdf5(cls, hdf5_handle):
        """Deserialize Measurements from HDF5."""
        stations = [_read_observer(group) for group in hdf5_handle["stations"].values()]
        obs, sigma = (
            {
                name: _masked(
                    np.array(value) * u.Unit(value.attrs["unit"]),
                    np.array(hdf5_handle[key][f"{name}_mask"]),
                )
                for name, value in hdf5_handle[key].items()
                if not name.endswith("_mask")
            }
            for key in ("obs", "sigma")
        )
        return Measurements._from_columns(
            from_hdf5(hdf5_handle["time"]),
            hdf5_handle["station"].asstr()[:],
            obs,
            sigma,
            {station.name: station for station in stations},
            from_hdf5(hdf5_handle["frame"]) if "frame" in hdf5_handle else None,
            hdf5_handle["second_station"].asstr()[:],
            np.array(hdf5_handle["transmit_freq"]) * u.Hz
            if "transmit_freq" in hdf5_handle
            else None,
        )
