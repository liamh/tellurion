Tutorials
=========

Follow these notebooks in the documentation, open them in Google Colab, or
download them to run locally. Each is independent; for local setup, see
:doc:`installation`.

The Colab and download links are built from the latest release, and install
that release in Colab. The development documentation may show tutorials that
use newer features.

To write a tutorial, see the
`contributor guide <https://github.com/liamh/tellurion/blob/develop/CONTRIBUTING.md>`__.

Getting started
---------------

:doc:`tutorials/quickstart`
   Five minutes with Tellurion: describe an orbit, propagate it, and plot its
   ground track and altitude. Start here.
   `Open in Colab <https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/quickstart.ipynb>`__ |
   `Download notebook <https://raw.githubusercontent.com/liamh/tellurion/colab-notebooks/quickstart.ipynb>`__

States and elements
-------------------

:doc:`tutorials/orbital_state`
   Represent a spacecraft's position, velocity and time, in Cartesian and
   spherical coordinates, and hold states at several times.
   `Open in Colab <https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/orbital_state.ipynb>`__ |
   `Download notebook <https://raw.githubusercontent.com/liamh/tellurion/colab-notebooks/orbital_state.ipynb>`__

:doc:`tutorials/orbital_elements`
   Describe an orbit by its elements: define Keplerian elements several ways,
   convert to and from states, and choose between Keplerian, equinoctial and
   circular elements.
   `Open in Colab <https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/orbital_elements.ipynb>`__ |
   `Download notebook <https://raw.githubusercontent.com/liamh/tellurion/colab-notebooks/orbital_elements.ipynb>`__

:doc:`tutorials/frames_time`
   Tag states with their frame, transform them to the Earth-fixed and other
   frames, convert to geodetic latitude, longitude and altitude, and use
   times, time scales and sidereal time.
   `Open in Colab <https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/frames_time.ipynb>`__ |
   `Download notebook <https://raw.githubusercontent.com/liamh/tellurion/colab-notebooks/frames_time.ipynb>`__

Propagation basics
------------------

:doc:`tutorials/propagation_basics`
   Propagate a two-body orbit: give the initial state and times, read the
   result, choose between direct, callback and ephemeris modes, propagate
   backward, and select states from the result.
   `Open in Colab <https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/propagation_basics.ipynb>`__ |
   `Download notebook <https://raw.githubusercontent.com/liamh/tellurion/colab-notebooks/propagation_basics.ipynb>`__

:doc:`tutorials/working_with_results`
   Slice and combine series of states, extend and plot tables, compare
   results, convert to arrays, and save and load results with HDF5.
   `Open in Colab <https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/working_with_results.ipynb>`__ |
   `Download notebook <https://raw.githubusercontent.com/liamh/tellurion/colab-notebooks/working_with_results.ipynb>`__

Motion and sensitivity
----------------------

:doc:`tutorials/relative_motion`
   Express one spacecraft's state relative to another in the LVLH and NTW
   frames, check it against a textbook example, convert back, and follow a
   leader–follower pair and a drifting pair over several orbits.
   `Open in Colab <https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/relative_motion.ipynb>`__ |
   `Download notebook <https://raw.githubusercontent.com/liamh/tellurion/colab-notebooks/relative_motion.ipynb>`__

:doc:`tutorials/state_transition_matrix`
   Request and read the state transition matrix, check its predictions,
   express it in LVLH coordinates where it matches the Clohessy–Wiltshire
   solution, and carry an uncertainty forward.
   `Open in Colab <https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/state_transition_matrix.ipynb>`__ |
   `Download notebook <https://raw.githubusercontent.com/liamh/tellurion/colab-notebooks/state_transition_matrix.ipynb>`__

Perturbations and events
------------------------

:doc:`tutorials/numerical_propagation`
   Add the Earth's gravity field and atmospheric drag to a propagation,
   compare propagators, check J2's secular rates and drag's effect in
   relative coordinates against formulas, and choose integrator tolerances.
   `Open in Colab <https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/numerical_propagation.ipynb>`__ |
   `Download notebook <https://raw.githubusercontent.com/liamh/tellurion/colab-notebooks/numerical_propagation.ipynb>`__

:doc:`tutorials/force_model_sensitivity`
   See how J2 changes the state transition matrix, request and check the
   drag-coefficient Jacobian, and carry an uncertain drag coefficient
   forward with an augmented covariance.
   `Open in Colab <https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/force_model_sensitivity.ipynb>`__ |
   `Download notebook <https://raw.githubusercontent.com/liamh/tellurion/colab-notebooks/force_model_sensitivity.ipynb>`__

:doc:`tutorials/events_lifetime`
   Record eclipse transitions, merge them with regular samples, check the
   umbra's duration against the beta-angle formula, and find how long a low
   orbit lasts under drag.
   `Open in Colab <https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/events_lifetime.ipynb>`__ |
   `Download notebook <https://raw.githubusercontent.com/liamh/tellurion/colab-notebooks/events_lifetime.ipynb>`__

Further propagation
-------------------

:doc:`tutorials/multibody`
   Read Orion's Artemis II trajectory from a CCSDS OEM file, view the lunar
   flyby from the Moon, propagate across it with Sun, Earth and Moon
   gravity, find the burns, and use the multibody state transition matrix.
   `Open in Colab <https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/multibody.ipynb>`__ |
   `Download notebook <https://raw.githubusercontent.com/liamh/tellurion/colab-notebooks/multibody.ipynb>`__

:doc:`tutorials/ground_tracks`
   Convert propagated states to the rotating Earth, plot ground tracks, and
   check their westward shift, highest latitude and varying altitude, and
   the tracks of geostationary and GPS-like orbits.
   `Open in Colab <https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/ground_tracks.ipynb>`__ |
   `Download notebook <https://raw.githubusercontent.com/liamh/tellurion/colab-notebooks/ground_tracks.ipynb>`__

:doc:`tutorials/visualizing_orbits`
   Show propagated orbits on a CesiumJS globe in the notebook: eclipses
   coloring an orbit, two-body and J2 orbits drifting apart on one clock,
   and Sentinel-3A passing over a ground station, read back from the
   viewer's clock, then save them as a web page and as CZML.
   `Open in Colab <https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/visualizing_orbits.ipynb>`__ |
   `Download notebook <https://raw.githubusercontent.com/liamh/tellurion/colab-notebooks/visualizing_orbits.ipynb>`__

:doc:`tutorials/sgp4`
   Propagate a published element set with SGP4, see why its mean elements
   aren't osculating ones, start a numerical propagation from it correctly,
   and check that Sentinel-3A's orbit is sun-synchronous.
   `Open in Colab <https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/sgp4.ipynb>`__ |
   `Download notebook <https://raw.githubusercontent.com/liamh/tellurion/colab-notebooks/sgp4.ipynb>`__

:doc:`tutorials/mean_osculating`
   Compare osculating and mean elements with DSST and Brouwer-Lyddane,
   check the mean node rate, see drag decay that oscillations hide, and
   handle a mean-element conversion that fails.
   `Open in Colab <https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/mean_osculating.ipynb>`__ |
   `Download notebook <https://raw.githubusercontent.com/liamh/tellurion/colab-notebooks/mean_osculating.ipynb>`__

Trajectory design
-----------------

:doc:`tutorials/lambert1`
   Solve a Lambert transfer and check its propagated endpoint.
   `Open in Colab <https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/lambert1.ipynb>`__ |
   `Download notebook <https://raw.githubusercontent.com/liamh/tellurion/colab-notebooks/lambert1.ipynb>`__

Orbit determination
-------------------

:doc:`tutorials/orbit_determination`
   Find an orbit from simulated tracking: a first estimate from three
   directions with Gauss's method, then least-squares fits with better
   forces and more data, each compared with the true orbit, and a check that
   the stated uncertainty is right.
   `Open in Colab <https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/orbit_determination.ipynb>`__ |
   `Download notebook <https://raw.githubusercontent.com/liamh/tellurion/colab-notebooks/orbit_determination.ipynb>`__

Applications
------------

:doc:`tutorials/pair_separation`
   How two spacecraft released together drift apart: a release push checked
   against the Clohessy-Wiltshire drift, the push for a chosen separation,
   differential drag growing with the square of time, and a payload and
   stage coming down.
   `Open in Colab <https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/pair_separation.ipynb>`__ |
   `Download notebook <https://raw.githubusercontent.com/liamh/tellurion/colab-notebooks/pair_separation.ipynb>`__

Teaching
--------

Tutorials built on :mod:`tellurion.teach`, Tellurion's teaching tools,
which show how something works rather than doing the work.

:doc:`tutorials/gravity_coefficients`
   Unnormalized and fully normalized gravity coefficients: J2 and the
   factor between the two forms checked, and why only the normalized form
   can hold a detailed gravity model in floating point.
   `Open in Colab <https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/gravity_coefficients.ipynb>`__ |
   `Download notebook <https://raw.githubusercontent.com/liamh/tellurion/colab-notebooks/gravity_coefficients.ipynb>`__

:doc:`tutorials/station_geometry`
   How a station's azimuth, elevation and range locate a satellite: the
   station's local frame, each measurement a surface drawn on the globe, a
   half-plane, a cone and a sphere, meeting in a line and a point checked
   against the satellite, and how an angle's error grows with range.
   `Open in Colab <https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/station_geometry.ipynb>`__ |
   `Download notebook <https://raw.githubusercontent.com/liamh/tellurion/colab-notebooks/station_geometry.ipynb>`__

.. toctree::
   :maxdepth: 1
   :hidden:
   :caption: Getting started

   tutorials/quickstart

.. toctree::
   :maxdepth: 1
   :hidden:
   :caption: States and elements

   tutorials/orbital_state
   tutorials/orbital_elements
   tutorials/frames_time

.. toctree::
   :maxdepth: 1
   :hidden:
   :caption: Propagation basics

   tutorials/propagation_basics
   tutorials/working_with_results

.. toctree::
   :maxdepth: 1
   :hidden:
   :caption: Motion and sensitivity

   tutorials/relative_motion
   tutorials/state_transition_matrix

.. toctree::
   :maxdepth: 1
   :hidden:
   :caption: Perturbations and events

   tutorials/numerical_propagation
   tutorials/force_model_sensitivity
   tutorials/events_lifetime

.. toctree::
   :maxdepth: 1
   :hidden:
   :caption: Further propagation

   tutorials/multibody
   tutorials/ground_tracks
   tutorials/visualizing_orbits
   tutorials/sgp4
   tutorials/mean_osculating

.. toctree::
   :maxdepth: 1
   :hidden:
   :caption: Trajectory design

   tutorials/lambert1

.. toctree::
   :maxdepth: 1
   :hidden:
   :caption: Orbit determination

   tutorials/orbit_determination

.. toctree::
   :maxdepth: 1
   :hidden:
   :caption: Applications

   tutorials/pair_separation

.. toctree::
   :maxdepth: 1
   :hidden:
   :caption: Teaching

   tutorials/gravity_coefficients
   tutorials/station_geometry
