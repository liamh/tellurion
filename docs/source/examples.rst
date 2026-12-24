Tutorials
=========

Follow these notebooks in the documentation, open them in Google Colab, or
download them to run locally. Each is independent; for local setup, see
:doc:`installation`.

The Colab and download links are built from the latest release, and install
that release in Colab. The development documentation may show tutorials that
use newer features.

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

Propagation
-----------

:doc:`tutorials/stm1`
   Compute an STM, check a sensitivity prediction, and transport a covariance.
   `Open in Colab <https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/stm1.ipynb>`__ |
   `Download notebook <https://raw.githubusercontent.com/liamh/tellurion/colab-notebooks/stm1.ipynb>`__

Trajectory design
-----------------

:doc:`tutorials/lambert1`
   Solve a Lambert transfer and check its propagated endpoint.
   `Open in Colab <https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/lambert1.ipynb>`__ |
   `Download notebook <https://raw.githubusercontent.com/liamh/tellurion/colab-notebooks/lambert1.ipynb>`__

.. toctree::
   :maxdepth: 1
   :hidden:

   tutorials/orbital_state
   tutorials/orbital_elements
   tutorials/stm1
   tutorials/lambert1
