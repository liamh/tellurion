.. Tellurion documentation master file

Tellurion
=========

**Astrodynamics in Python, from a first orbit to a trip around the Moon.**

Describe an orbit, propagate it with realistic forces, and see where it goes,
in a few lines of Python. Every value carries its units, as
`AstroPy <https://www.astropy.org>`__ objects, and the orbit computations are
done by `Orekit <https://www.orekit.org/>`__, a mature, validated flight
dynamics library. Tellurion installs and starts Orekit for you, so there is
no Java to set up.

It's made for students learning orbital mechanics, and for engineers and
researchers who want Orekit's force models and propagators from Python.

.. grid:: 1 1 3 3
   :gutter: 2

   .. grid-item::

      .. button-ref:: tutorials/quickstart
         :ref-type: doc
         :color: primary
         :expand:

         Start in five minutes

   .. grid-item::

      .. button-link:: https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/quickstart.ipynb
         :color: primary
         :outline:
         :expand:

         Try it in Colab

   .. grid-item::

      .. button-ref:: installation
         :ref-type: doc
         :color: primary
         :outline:
         :expand:

         Install

A first orbit
-------------

An orbit like the International Space Station's, propagated for three
revolutions with the Earth's oblateness, and its track over the ground:

.. jupyter-execute::

    import astropy.units as u
    import numpy as np
    import tellurion as tell
    import tellurion.plot as tplot

    orbit = tell.kepler(
        {"altper": 410 * u.km, "altapo": 420 * u.km, "inc": 51.6 * u.deg,
         "raan": 0 * u.deg, "argper": 0 * u.deg, "ma": 0 * u.deg},
        tell.abstime("2027-01-01 00:00:00"),
    )
    result = tell.propagate(orbit, np.arange(0, 279) * u.min,
                            propagator="numerical",
                            forceenv=tell.setgravity(2, 0), output="pvt")
    tplot.plot_groundtrack(result);

What you can do
---------------

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: Describe orbits
      :link: tutorials/orbital_elements
      :link-type: doc

      Give an orbit as a position and velocity or as Keplerian, equinoctial
      or circular elements, and convert between them and between frames.

   .. grid-item-card:: Propagate them
      :link: tutorials/numerical_propagation
      :link-type: doc

      Go from two-body motion to a full gravity field and drag, with
      numerical, analytic, semianalytic (DSST) and SGP4 propagators.

   .. grid-item-card:: Go beyond the Earth
      :link: tutorials/multibody
      :link-type: doc

      Propagate with the Sun, Moon and planets, for trajectories such as
      Artemis II's flight around the Moon.

   .. grid-item-card:: See them
      :link: tutorials/visualizing_orbits
      :link-type: doc

      Fly along with an orbit on a Cesium globe, or draw ground tracks, sky
      tracks and animations.

   .. grid-item-card:: Watch from the ground
      :link: tutorials/station_geometry
      :link-type: doc

      Find when a satellite is in view of a station, and its azimuth,
      elevation, range and range rate.

   .. grid-item-card:: Find events
      :link: tutorials/events_lifetime
      :link-type: doc

      Stop at or record eclipses, altitude limits and station passes, and
      estimate how long an orbit lasts.

   .. grid-item-card:: Fly maneuvers
      :link: tutorials/maneuvers
      :link-type: doc

      Change an orbit with impulsive burns or a real engine, and hold it
      against the forces that pull it away.

   .. grid-item-card:: Plan transfers
      :link: tutorials/lambert1
      :link-type: doc

      Solve Lambert's problem for the orbit between two positions in a given
      time, and follow the relative motion of two spacecraft.

   .. grid-item-card:: Use real data
      :link: user_guide
      :link-type: doc

      Read TLEs from space-track.org, states from JPL Horizons and CCSDS OEM
      files, and save results in HDF5.

Where to go next
----------------

- :doc:`getting_started`: install Tellurion and take your first steps.
- :doc:`examples`: tutorials in order, each runnable in Google Colab.
- :doc:`howto`: short recipes, from a goal to the call that does it.
- :doc:`ai_assistants`: what to give an assistant so that it writes correct calls.
- :doc:`user_guide`: how each part works, page by page.
- :doc:`api`: every function and class.
- :doc:`Contributing <contributing>`: how changes are made, and how to write a tutorial.

.. toctree::
   :hidden:

   getting_started
   user_guide
   examples
   api
   Contributing <contributing>

Indices: :ref:`genindex`, :ref:`modindex` and :ref:`search`.
