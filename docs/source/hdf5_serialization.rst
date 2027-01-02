.. _hdf5-serialization:

HDF5 Serialization
==================

Tellurion objects can be saved to and loaded from
`HDF5 <https://www.hdfgroup.org/solutions/hdf5/>`_ files using the
`fsc.hdf5-io <https://fsc-hdf5-io.readthedocs.io/>`_ library, extended
with `astropy-hdf5io <https://github.com/liamh/astropy-hdf5io>`_ for
AstroPy type support.

This works identically for all Tellurion objects — ``PositionVelocityT``,
``ElementSetT``, spacetrack data, or any combination of them.

HDF5 is for keeping results. To pass them between processes or cache them,
use pickle instead (see :doc:`pickling`).

.. note::
   HDF5 serialization requires the optional ``[hdf5]`` extra. See
   :ref:`hdf5-installation` for installation instructions.

Basic Usage
-----------

Import Tellurion and the ``save``/``load`` functions from ``fsc.hdf5_io``.
The examples on this page write their files into a temporary folder,
``folder``, which is removed at the end:

.. jupyter-execute::

   import tempfile
   from pathlib import Path

   import astropy.units as u
   import numpy as np
   import tellurion as tell
   from fsc.hdf5_io import save, load

   scratch = tempfile.TemporaryDirectory()
   folder = Path(scratch.name)

Saving and loading a single object is the same regardless of type:
``save(obj, filename)`` writes it, and ``load(filename)`` reads it back.
A file name can be a string or a :class:`~pathlib.Path`.

Examples
--------

Position and Velocity
~~~~~~~~~~~~~~~~~~~~~

.. jupyter-execute::

   # Create a state vector
   pvt = tell.pvtcart([5740.1326835, 3314.06715, 0.0,
                       -2.7508268, 4.7645718, 5.5016537],
                      tell.abstime("2026-01-01T00:00:00"))

   # Save to HDF5
   save(pvt, folder / "orbit.hdf5")

   # Load back
   loaded_pvt = load(folder / "orbit.hdf5")
   print(loaded_pvt == pvt)

Orbital Elements
~~~~~~~~~~~~~~~~

.. jupyter-execute::

   est = tell.kepler(
       {"altper": 400*u.km, "altapo": 400*u.km,
        "inc": 51.6*u.deg, "argper": 0*u.deg,
        "raan": 0*u.deg, "ma": 0*u.deg},
       tell.abstime('2026-01-01 00:00:00'))

   save(est, folder / "elements.hdf5")
   loaded_est = load(folder / "elements.hdf5")
   print(loaded_est.elements["sma"], loaded_est.time)

Keplerian, equinoctial and circular element sets can be saved, single or
as a series, and each element keeps its units.

Measurements and Uncertainty
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`tellurion.od.Measurements` are saved with their stations and
uncertainties:

.. jupyter-execute::

   from tellurion import od

   maui = tell.Station(tell.lla(20.7*u.deg, -156.3*u.deg, 3*u.km), "Maui")
   tracking = od.simulate(tell.sample_orbit("leo2"), maui, 1*u.hour,
                          sigma={"range": 10*u.m})
   save(tracking, folder / "tracking.hdf5")
   print(load(folder / "tracking.hdf5") == tracking)

A :class:`tellurion.od.Covariance`, such as a fit gives, is saved with its state:

.. jupyter-execute::

   covariance = od.Covariance(pvt, np.diag([10, 10, 10, 0.01, 0.01, 0.01])**2)
   save(covariance, folder / "covariance.hdf5")
   print(load(folder / "covariance.hdf5") == covariance)

Nested Structures
~~~~~~~~~~~~~~~~~

Dicts and lists of Tellurion and AstroPy objects are saved and
reconstructed correctly:

.. jupyter-execute::

   from astropy.time import Time

   data = {
       'initial_state': pvt,
       'elements':      est,
       'epoch':         Time('2026-01-01'),
       'altitude':      408 * u.km,
   }

   save(data, folder / "mission.hdf5")
   loaded = load(folder / "mission.hdf5")

   # All types are preserved on load
   for key, value in loaded.items():
       print(f"{key:14} {type(value).__name__}")

Saving to Groups
----------------

For larger projects it is often useful to organize multiple objects
within a single HDF5 file using named groups. The
``save_to_group`` / ``load_from_group`` utilities from
``astropy-hdf5io`` provide this:

.. jupyter-execute::

   from astropy_hdf5io import save_to_group, load_from_group, print_tree

   # Save different objects to separate groups in one file
   grouped = folder / "grouped.hdf5"
   save_to_group(pvt,      grouped, "orbit/initial")
   save_to_group(est,      grouped, "orbit/elements")
   save_to_group(408*u.km, grouped, "orbit/altitude")

   # Load individual items
   loaded_pvt = load_from_group(grouped, "orbit/initial")
   print(loaded_pvt == pvt)

``print_tree`` shows the file's layout. ``max_depth`` limits how far down it
goes; without it, it lists every dataset each object is stored as:

.. jupyter-execute::

   print_tree(grouped, max_depth=2)

Saving Nested Structures Recursively
-------------------------------------

For study structures made of nested dicts, ``save_recursive`` walks the
hierarchy and saves each leaf object into a matching group path:

.. jupyter-execute::

   from astropy_hdf5io import save_recursive, load_recursive

   propagated_pvt = tell.propagate(pvt, np.arange(0, 60, 10)*u.min,
                                   propagator="keplerian", output="pvt").pvt()
   study = {
       "init": {"pvt": pvt, "est": est},
       "propn": {"pvt": propagated_pvt},
   }

   save_recursive(study, folder / "study.hdf5", "mission/sat1")

   # Reload as a nested dict
   loaded = load_recursive(folder / "study.hdf5", "mission/sat1")
   print(type(loaded["init"]["pvt"]).__name__)
   print(len(loaded["propn"]["pvt"]), "propagated states")

A `Munch <https://github.com/Infinidat/munch>`_ is a dict, so a Munch
structure saves the same way; ``munchify`` turns the loaded dicts back into
Munch objects.

How It Works
------------

Importing Tellurion automatically registers HDF5 serializers for all
Tellurion types (when the ``[hdf5]`` extra is installed). No additional
imports are required in user code beyond ``from fsc.hdf5_io import save, load``.

Under the hood:

* Tellurion's ``_hdf5`` modules monkey-patch ``to_hdf5()`` methods onto
  each class and register deserializers with ``@subscribe_hdf5``.
* ``astropy-hdf5io`` does the same for all AstroPy types
  (``Quantity``, ``Time``, ``SkyCoord``, ``Table``, etc.).
* ``fsc.hdf5-io`` drives the top-level ``save``/``load``, dispatching
  to these registered serializers automatically.

This means any object that Tellurion or AstroPy knows how to serialize
can be stored in a plain dict or list and saved in one call.

.. jupyter-execute::
   :hide-code:

   scratch.cleanup()  # remove the example files