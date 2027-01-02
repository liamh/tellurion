.. _pickling:

Pickling and Parallel Processing
================================

Tellurion's objects can be pickled with Python's :mod:`pickle`: turned into
bytes and back. That is what lets them be passed between processes, as
:mod:`multiprocessing`, :mod:`concurrent.futures`, joblib and Dask do with
each task's arguments and results, and cached, for example with
``joblib.Memory`` or Streamlit's ``st.cache_data``.

Pickle is for passing work around and caching it, not for keeping it: a
pickle may not load in another version of Tellurion, Astropy or Python. To
keep results, save them as HDF5 (see :doc:`hdf5_serialization`).

.. warning::
   Unpickling can run arbitrary code. Only unpickle data you made yourself
   or otherwise trust.

What Pickles
------------

These pickle, and come back equal to the original:

- states and positions: :class:`~tellurion.PositionVelocityT`, single or a
  series, and :class:`~tellurion.PositionT`, with their frames
  (:class:`~tellurion.FrameDescriptor`);
- element sets: :class:`~tellurion.ElementSetT` of every type, and
  :class:`~tellurion.MeanElementSetT`;
- ground stations and observations: :class:`~tellurion.Station`, positions
  from :func:`~tellurion.lla`, :class:`tellurion.od.Measurements`, and
  orbits fitted to them (:class:`tellurion.od.Fit`,
  :class:`tellurion.od.Filtered`), and their uncertainty
  (:class:`tellurion.od.Covariance`);
- configuration: :class:`~tellurion.ForceEnvironment`,
  :class:`~tellurion.DragOptions`, :class:`~tellurion.IntegratorOptions` and
  :class:`~tellurion.MultibodyIntegratorOptions`;
- results: :class:`~tellurion.PropagationResult` from direct and ephemeris
  modes, :class:`~tellurion.PropagationSample`, and tables (TimeSeries) such
  as ``result.ephemeris()``.

.. jupyter-execute::

    import pickle

    import astropy.units as u
    import tellurion as tell

    initial = tell.pvtcart([5740.1326835, 3314.06715, 0.0,
                            -2.7508268, 4.7645718, 5.5016537],
                           tell.abstime("2026-01-01T00:00:00"))
    result = tell.propagate(initial, [0, 10, 20]*u.min, output="pvt")

    copy = pickle.loads(pickle.dumps(result))
    print(copy.pvt() == result.pvt())

Unpickling doesn't start Java: Orekit starts only when the copy is used for
something that needs it, such as propagating.

What Doesn't
------------

- **Orekit objects** can't be pickled, nor anything holding them. That
  includes the dictionary from :func:`~tellurion.prepare`, and the values of
  a force environment's legacy keys: pickle the results instead.
- **An ephemeris-mode trajectory** pickles, but the copy can't be
  evaluated, since evaluating it needs the Orekit propagator: its ``at``
  raises ``RuntimeError``. To send or cache states at other times, call
  ``at`` first and pickle the :class:`~tellurion.PropagationSample` it
  returns. See :ref:`prop-one-step-ephemeris`.

Parallel Processing
-------------------

Run Tellurion in parallel with **processes**, each with its own Java
virtual machine (JVM). Ask for the ``spawn`` start method, which starts each
worker as a new Python:

.. not run: a spawned pool needs its worker function in a module file, and starts a JVM in each worker

.. code-block:: python

    # orbits.py
    import multiprocessing

    import astropy.units as u
    import tellurion as tell


    def final_state(initial):
        """Runs in a worker: propagate one state for a day."""
        return tell.propagate(initial, 1*u.day, output="pvt").final_state


    if __name__ == "__main__":
        initials = [...]  # the states to propagate
        with multiprocessing.get_context("spawn").Pool(4) as pool:
            finals = pool.map(final_state, initials)

Or, with :mod:`concurrent.futures`:

.. not run: continues the module above, in a spawned pool

.. code-block:: python

    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn")) as pool:
        finals = list(pool.map(final_state, initials))

Cautions:

- **Don't use the** ``fork`` **start method once Java has started.** A
  forked worker inherits a copy of the parent's JVM that doesn't work, and
  can hang or fail at random. On Linux, ``fork`` is the default up to
  Python 3.13, so ask for ``spawn`` or ``forkserver`` as above. Python 3.14
  made ``forkserver`` the Linux default; macOS and Windows use ``spawn``.
- **Put worker functions in a module.** A spawned worker imports the
  function it runs, so it must be defined in a ``.py`` file, not in a
  notebook cell or typed at the prompt; otherwise the workers can't find
  it, and the pool can hang rather than fail. In a notebook, import it
  from a module next to the notebook. In a script, start the pool under
  ``if __name__ == "__main__":``, as above.
- **Each worker starts its own JVM and loads its own Orekit data.** That
  takes time and memory in every worker, so use a few workers, each given a
  batch of work, rather than many short tasks.
- **Send results back, not Orekit objects,** as listed under
  `What Doesn't`_.

.. warning::
   **Threads are untested and not recommended.** Threads, as in
   :class:`~concurrent.futures.ThreadPoolExecutor`, Dask's threaded
   scheduler or joblib's threading backend, share one JVM and the same
   Orekit objects, and not all of Orekit is safe to use from several
   threads at once. Tellurion also shares some Orekit objects between
   calls, such as the default force environment and the space-weather data
   used by drag. Use processes instead. Thread safety is to be evaluated in
   `issue #220 <https://github.com/liamh/tellurion/issues/220>`_.
