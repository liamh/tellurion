# Tellurion

Tellurion is a Python package for astrodynamics and space navigation. You
work with [AstroPy](https://www.astropy.org) objects (quantities with units,
times and tables), and the orbit computations are done by
[Orekit](https://www.orekit.org/), a mature, validated flight dynamics
library. Tellurion installs and starts Orekit for you, and Orekit's data
comes with it, so there is no Java to set up.

**Who it is for:** students learning orbital mechanics, and engineers and
researchers who want Orekit's force models and propagators from Python,
in the units-aware style of AstroPy. Tellurion is in early development
(alpha): its interface may still change between releases.

## Features

- **Orbital states and elements:** positions and velocities in Cartesian or
  spherical coordinates, Keplerian and equinoctial elements, and conversions
  between them, in Earth-centered, Earth-fixed and other frames.
- **Propagation:** Keplerian, numerical, Brouwer-Lyddane, DSST, SGP4 and
  multibody propagators. Earth orbits use the Earth's gravity field,
  atmospheric drag and solar radiation pressure, in numerical and DSST
  propagation; multibody propagation treats the Sun, Moon and planets as point
  masses, for trajectories such as lunar transfers. Events such as eclipses, altitude
  limits and station visibility; results as states or tables, and in
  Earth-fixed coordinates for ground tracks.
- **Sensitivity:** state-transition matrices and Jacobians with respect to
  force-model parameters such as the drag coefficient.
- **Trajectory design:** Lambert's problem, and relative motion between two
  spacecraft.
- **Ground stations and observations:** azimuth, elevation, range and range
  rate from a station, and visibility during propagation.
- **Data sources and files:** TLEs and mean element sets from
  space-track.org, state vectors from JPL Horizons, CCSDS OEM ephemeris
  files, and saving and loading results in HDF5.
- **Plots and 3D views:** ground tracks on maps, sky tracks and passes over a
  station, orbits in 3D, animations, and orbits on a Cesium globe in Jupyter.

## Install

```shell
pip install tellurion
```

Optional extras add the data sources: `tellurion[spacetrack]`,
`tellurion[horizons]`, `tellurion[oem]` and `tellurion[hdf5]`, and plotting:
`tellurion[plot]`, or `tellurion[maps]` for ground tracks on maps. See the
[installation guide](https://tellurion.readthedocs.io/en/production/installation.html).

## Example

An orbit like the International Space Station's, propagated for three
orbits with the Earth's oblateness (J2), then converted to latitude,
longitude and altitude:

```python
import astropy.units as u
import numpy as np
import tellurion as tell

orbit = tell.kepler(
    {"altper": 410 * u.km, "altapo": 420 * u.km, "inc": 51.6 * u.deg,
     "raan": 0 * u.deg, "argper": 0 * u.deg, "ma": 0 * u.deg},
    tell.abstime("2027-01-01 00:00:00"),
)
print(orbit.elements["period"].to(u.min))  # 92.87 min

times = np.arange(0, 3 * 93, 1) * u.min
result = tell.propagate(orbit, times, propagator="numerical",
                        forceenv=tell.setgravity(2, 0))
track = tell.earth_fixed_to_geodetic(result.pvt())
print(track["latitude"].max(), track["altitude"].max().to(u.km))
```

## Learn more

- [Quickstart](https://tellurion.readthedocs.io/en/production/tutorials/quickstart.html):
  this example in five minutes, with plots;
  [open it in Colab](https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/quickstart.ipynb)
  to run it with nothing to install.
- [Tutorials](https://tellurion.readthedocs.io/en/production/examples.html):
  worked examples by topic, from orbital states to multibody propagation.
- [User guide](https://tellurion.readthedocs.io/en/production/user_guide.html)
  and [API reference](https://tellurion.readthedocs.io/en/production/api.html).

## Contributing

To contribute, including tutorials and examples, see
[CONTRIBUTING.md](https://github.com/liamh/tellurion/blob/develop/CONTRIBUTING.md).

Tellurion is released under the
[MIT License](https://github.com/liamh/tellurion/blob/develop/LICENSE.txt).
