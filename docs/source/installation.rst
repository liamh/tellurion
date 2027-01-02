Installation
============

Requirements
------------

**Required:**

* Orekit (orekit-jpype), which runs on Java (see `Java`_)
* Python 3.11 or later
* AstroPy 8.0 or later
* NumPy 1.20 or later

**Optional:**

* Matplotlib (for plotting)
* SciPy (for advanced analysis)
* astropy-hdf5io (for HDF5 serialization, see :ref:`hdf5-installation`)
* oem (for CCSDS OEM ephemeris reading, see :ref:`oem-reading`)
* astroquery (for JPL Horizons queries, see :ref:`horizons-query`)
* spacetrack (for space-track.org element sets, see :ref:`spacetrack-install`)

Installing with pip
-------------------

The easiest way to install is using pip:

.. code-block:: bash

   pip install tellurion

Java
----

Orekit is written in Java, so Tellurion needs a Java runtime, but you don't
have to install one: pip installs the ``jdk4py`` package with Tellurion,
which brings its own (Java 25). Tellurion uses, in order:

1. the Java named by the ``JAVA_HOME`` environment variable;
2. a Java installed on the system, where JPype finds it;
3. otherwise ``jdk4py``'s, as on a laptop or a cloud host with no Java.

Java 24 and later print a warning when Orekit starts, beginning "A
restricted method in java.lang.System has been called". Tellurion starts
``jdk4py``'s Java with ``--enable-native-access=ALL-UNNAMED``, which
prevents it. With your own Java 24 or later, start it yourself with that
option before using Tellurion:

.. not run: starts the JVM with an option, which only the first start can do

.. code-block:: python

    import orekit_jpype
    orekit_jpype.initVM(vmargs="--enable-native-access=ALL-UNNAMED")

    import tellurion as tell

Installing dependencies manually (optional)
-------------------------------------------

In most cases, ``pip install tellurion`` is sufficient. The commands below are
only needed if you want to install dependencies individually:

.. code-block:: bash

   pip install jdk4py # a Java runtime, used when none is installed
   pip install orekit-jpype
   pip install astropy
   pip install funcy
   pip install pandas
   pip install geocoder
   pip install "tellurion[spacetrack]" # for space-track.org element sets
   pip install "tellurion[oem]" # for CCSDS OEM reading
   pip install "tellurion[horizons]" # for JPL Horizons queries
   pip install "tellurion[plot]" # for tellurion.plot
   pip install "tellurion[maps]" # for tellurion.plot, with Cartopy maps
   pip install "tellurion[viz]" # for tellurion.viz, orbits in CesiumJS
   pip install "tellurion[webapp]" # for tellurion.webapp, Streamlit apps
   pip install sphinx sphinx-automodapi sphinx-astropy numpydoc # for documentation

Installing with conda
---------------------

If you use conda/mamba:

.. code-block:: bash

   conda install -c conda-forge tellurion

Data sources
------------

Tellurion uses the Orekit data, which is installed with it, and can read
states and element sets from three outside sources, each with an optional
dependency.

.. _orekit-data:

Orekit data
~~~~~~~~~~~

Orekit needs data files: Earth orientation parameters, leap seconds,
planetary ephemerides, gravity fields and space weather. A snapshot of the
`Orekit data <https://gitlab.orekit.org/orekit/orekit-data>`__, taken when
the release was prepared, is installed with Tellurion, so nothing needs to
be downloaded. If the snapshot is missing, Tellurion downloads the data once
into ``~/.cache/tellurion`` (or ``$XDG_CACHE_HOME/tellurion``).

Some of the data goes stale. The Earth orientation parameters include
predictions for about a year after the snapshot, and the space weather
used by the ``'msis'`` and ``'dtm'`` atmosphere models has observed values
only up to the snapshot. For dates well after a release, or when those
models matter, check the data in use:

.. jupyter-execute::

   import tellurion as tell

   info = tell.orekit_data_info()
   print(info["source"], info["path"])
   for name in ("eop", "space_weather", "leap_seconds"):
       print(name, info[name])

Pass a date such as ``"2028-01-01"`` to check another day. The report
gives the EOP end, the last *observed* space-weather day (later predictions
are available), and the last known leap second. The latter is not an
expiration date: a later date does not mean a leap second is missing.
Each ``past_end`` compares calendar dates. ``action`` says what to do when
past the end or when data is missing, and is ``None`` otherwise.
For space weather and leap seconds, ``past_end`` is normally ``True`` even
with current data. Check the EOP entry to see whether the data needs updating.
``snapshot_commit`` identifies the snapshot when one is present.

Past the EOP end, Orekit does not raise an error or hold the last values:
the tabulated corrections fall to zero, though modeled tidal corrections
remain when they are enabled. Earth-fixed frames and ground positions can
therefore be less accurate. For example, in the bundled snapshot at commit
``fb5f027``, UT1 - UTC is -0.274 s on 2027-12-03. Dropping that correction
to zero amounts to about 130 m of Earth rotation at the equator
(``0.274 s × 465 m/s``). Update the data to extend its coverage.

To download current data into Tellurion's cache, run the following with
network access:

.. not run: downloads the Orekit data, which needs network access

.. code-block:: python

   import tellurion as tell
   tell.update_orekit_data()

The function prints the ``TELLURION_OREKIT_DATA`` setting to use. Set it
before starting a new Python session: Orekit loads data once per session,
and the installed snapshot otherwise takes precedence over the cache. Pass
an alternate directory as ``path`` to download elsewhere. If the destination
is already in use by this session, choose another directory rather than
overwriting it.

The directory can also be a clone of the Orekit data repository, updated
with ``git pull``. Tellurion checks that it contains Orekit's leap-second
file and raises an error if it doesn't.

Leap seconds are in the data too. Times cross between Astropy and Orekit as
UTC, so the two libraries' leap-second tables must agree. When Orekit
starts, Tellurion compares them and warns if they differ, which can happen
after a new leap second is announced: Astropy downloads its new table when
the old one expires, but Orekit has it only in newer Orekit data.

.. _spacetrack-install:

space-track.org element sets
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Fetching mean element sets from space-track.org is optional and uses the
``spacetrack`` package. Install it with::

   pip install "tellurion[spacetrack]"

The dependency is loaded only when a space-track function is called. See
:ref:`spacetrack` for usage.

.. _oem-reading:

CCSDS OEM reading
~~~~~~~~~~~~~~~~~

CCSDS OEM support is optional and uses the ``oem`` package. Install it
alongside Tellurion with::

   pip install "tellurion[oem]"

The dependency is loaded only when :func:`tellurion.oempvt` is called, so
Tellurion can be imported without installing it. See :ref:`posvel` for the
reader's frame and multi-segment behavior.

.. _horizons-query:

JPL Horizons queries
~~~~~~~~~~~~~~~~~~~~

JPL Horizons state-vector queries are optional and use Astroquery. Install
them with::

   pip install "tellurion[horizons]"

Astroquery is loaded only when :func:`tellurion.horizons` is called. See
:ref:`posvel` for the returned PVT's units and frame metadata.

Installing from Source
----------------------

For the latest development version from source:

.. code-block:: bash

   git clone https://github.com/liamh/tellurion.git
   cd tellurion
   pip install -e .

.. note::
   The ``-e`` flag installs in "editable" mode, useful for development.

Quickstart (Fresh Install)
--------------------------

After a fresh install, run this minimal end-to-end check.

1) Install Tellurion:

.. code-block:: bash

   python -m pip install --upgrade pip
   python -m pip install tellurion

2) Run a quick sanity script:

.. jupyter-execute::

   import astropy.units as u
   import tellurion as tell

   # Core sanity check (no JVM required)
   t0 = tell.abstime("2025-01-01T00:00:00")
   pvt0 = tell.pvtcart(
       [5740.1326835, 3314.06715, 0.0, -2.7508268, 4.7645718, 5.5016537],
       t0,
   )
   print("Core objects OK:", type(pvt0).__name__)

   # Orekit-backed quickstart (explicitly starts JVM + Orekit data)
   tell.init_orekit()

   result = tell.propagate(pvt0, 30.0 * u.minute, propagator="keplerian")
   pvtf = result.final_state
   print("Propagation OK; final position [m]:", pvtf.position_vector.si.value)

This confirms both the core API and a first propagation run from a clean
environment.

Development Installation
------------------------

If you want to contribute or modify the code:

.. code-block:: bash

   git clone https://github.com/liamh/tellurion.git
   cd tellurion
   pip install -e ".[dev]"

This installs additional development dependencies like pytest, ruff and
pre-commit. Install the pre-commit hook so ruff checks your changes before
each commit:

.. code-block:: bash

   pre-commit install

Code style
~~~~~~~~~~

Tellurion follows Astropy's ruff configuration. ``pyproject.toml`` holds the
rules and the permanent exceptions, with the reason for each; ``.ruff.toml``
lists rules that are ignored only until their violations are fixed. Code is
formatted with ``ruff format``. CI runs the same checks as::

   ruff check tellurion tests
   ruff format --check tellurion tests

The pre-commit hook fixes what it can and formats the files you commit.
Formatting-only commits are listed in ``.git-blame-ignore-revs``; to have
``git blame`` skip them, as GitHub's blame view does, run once::

   git config blame.ignoreRevsFile .git-blame-ignore-revs

To find a rule worth fixing next, run
``ruff check --select ALL --statistics tellurion``, fix its violations and
remove it from ``.ruff.toml``.

.. _hdf5-installation:

HDF5 Serialization (Optional)
------------------------------

Tellurion can save and load its objects (such as ``PositionVelocityT``,
``ElementSetT``, and space-track data) to HDF5 files. This functionality
requires the optional ``hdf5`` extra, which pulls in
`astropy-hdf5io <https://github.com/liamh/astropy-hdf5io>`_,
`fsc.hdf5-io <https://fsc-hdf5-io.readthedocs.io/>`_, and
`h5py <https://www.h5py.org/>`_.

To install Tellurion with HDF5 support:

.. code-block:: bash

   pip install -e ".[hdf5]"

To install Tellurion with HDF5 support from PyPI:

.. code-block:: bash

   pip install tellurion[hdf5]

Once installed, HDF5 serialization is enabled automatically when you import
Tellurion — no extra import is needed in your code:

.. not run: writes a file in the current directory; the HDF5 Serialization page runs the same steps

.. code-block:: python

   import tellurion as tell
   from fsc.hdf5_io import save, load

   pvt = tell.sample_orbit("leo1").pvt()
   save(pvt, 'orbit.hdf5')

   loaded = load('orbit.hdf5')

.. note::
   If you try to use HDF5 functions without the ``[hdf5]`` extra installed,
   Tellurion will raise a clear ``ImportError`` with instructions on how to
   install it.

.. seealso::
   :ref:`hdf5-serialization` — saving and loading objects to an HDF5 file.

Verifying Your Installation
----------------------------

To verify the installation worked:

.. jupyter-execute::

   import tellurion
   print(tellurion.__version__)

Validate with Tests (Source/Dev Install)
----------------------------------------

If you installed from source (especially with ``-e ".[dev]"``), run the
repository tests to validate your environment:

.. code-block:: bash

   pytest tests/

If optional HDF5 dependencies are not installed, run the non-HDF5 subset:

.. code-block:: bash

   pytest tests/ -m "not hdf5"

To run only HDF5 tests:

.. code-block:: bash

   pytest tests/ -m hdf5

Expected outcome guidance:

* A successful installation should complete with no unexpected failures.
* ``skipped`` and ``xfailed`` tests can be normal, depending on optional
  dependencies and platform-specific behavior.
* Exact pass/skip/xfail counts can change over time, so use test status
  (pass/fail) rather than fixed numbers as the primary signal.

Orekit/JVM Initialization
-------------------------

Tellurion now initializes Java/Orekit lazily:

* ``import tellurion`` does **not** initialize the JVM
* the JVM starts automatically on first use of Orekit-backed functionality
  (including Orekit-backed instance conversion methods on an existing Tellurion
  object, e.g. ``some_pvt.kepler()`` or ``some_est.pvt()``)
* you can also initialize explicitly:

.. jupyter-execute::

   import tellurion as tell
   tell.init_orekit()

.. note::
   ``tell.init_orekit()`` raises ``RuntimeError`` if Java/Orekit setup fails.
   ``tell.orekit_available()`` is a non-invasive bridge-import check (it does
   not initialize JVM/Orekit). Use ``tell.init_orekit()`` to force runtime
   initialization and validate Java/Orekit setup.

To verify HDF5 support is available:

.. jupyter-execute::

   import tellurion as tell
   _ = tell.posvel_hdf5
   print("HDF5 serialization available")

Platform-Specific Notes
-----------------------

Windows
~~~~~~~

.. warning::
   Some dependencies may require Visual Studio Build Tools on Windows.

macOS
~~~~~

If using an M1/M2 Mac, ensure you're using native ARM Python or Rosetta.

Linux
~~~~~

Most Linux distributions work without additional setup.

Troubleshooting
---------------

**ImportError: No module named 'astropy'**

Make sure AstroPy is installed:

.. code-block:: bash

   pip install astropy

**ImportError: HDF5 support requires the optional 'hdf5' extra**

Install the HDF5 optional dependencies:

.. code-block:: bash

   pip install tellurion[hdf5]

**Installation fails with compiler errors**

Try installing pre-built wheels:

.. code-block:: bash

   pip install --only-binary :all: tellurion
