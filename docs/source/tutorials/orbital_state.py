# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Orbital state
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/orbital_state.ipynb)
#
# An orbital state is where a spacecraft is and how it is moving at an
# instant: its position, velocity and time. This tutorial shows how Tellurion
# represents a state, in Cartesian and spherical coordinates, with units
# throughout, and how it holds states at several times.
#
# Run the cells in order. In Colab, use **File → Save a copy in Drive** to
# save changes; elsewhere, install Tellurion using the
# [installation guide](https://tellurion.readthedocs.io/en/production/installation.html).

# %% tags=["remove-cell"]
#@title Install Tellurion in Colab { display-mode: "form" }
import os
import sys
import subprocess

if "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "tellurion"],
        check=True,
    )

# %% [markdown]
# ## Setup
#
# Tellurion uses [Astropy units](https://docs.astropy.org/en/stable/units/)
# for every physical quantity, and NumPy for arrays.

# %%
import astropy.units as u
import numpy as np

import tellurion as tell

# %% [markdown]
# ## A state from Cartesian coordinates
#
# A state needs a time. {py:func}`~tellurion.abstime` makes an Astropy
# {py:class}`~astropy.time.Time`; a string is read as UTC. (Time scales and
# reference frames are the subject of the *Frames and time* tutorial.)

# %%
epoch = tell.abstime("2025-01-01T00:00:00")
epoch

# %% [markdown]
# {py:func}`~tellurion.pvtcart` makes a
# {py:class}`~tellurion.PositionVelocityT` from a position and velocity. A
# plain array of six numbers, `[x, y, z, vx, vy, vz]`, is read in kilometres
# and kilometres per second. This low Earth orbit is used again in later
# tutorials.

# %%
state = tell.pvtcart(
    np.array([5740.13268349, 3314.06715, 0.0, -2.75082684, 4.76457184, 5.50165367]),
    epoch,
)
state

# %% [markdown]
# Values with units can be given in any units, as a `(position, velocity)`
# pair: one Quantity can't hold both lengths and speeds. The same state in
# metres:

# %%
state_m = tell.pvtcart(
    (
        [5740132.68349, 3314067.15, 0.0] * u.m,
        [-2750.82684, 4764.57184, 5501.65367] * u.m / u.s,
    ),
    epoch,
)
np.testing.assert_allclose(
    state_m.position_vector.to_value(u.km), state.position_vector.to_value(u.km)
)
state_m

# %% [markdown]
# ## Reading the state
#
# `.cartesian` is a *structured* Quantity, with a `position` and a `velocity`
# field, each carrying its own unit.

# %%
state.cartesian

# %%
state.cartesian["position"]

# %% [markdown]
# `position_vector` and `velocity_vector` are ordinary Quantities, ready for
# NumPy. Here are the distance from the Earth's centre and the speed:

# %%
radius = np.linalg.norm(state.position_vector)
speed = np.linalg.norm(state.velocity_vector)
radius, speed

# %% [markdown]
# A structured Quantity can also be read as a dictionary, or as a plain
# array of numbers in its preferred units:

# %%
state.cartesian.to_dict()

# %%
state.cartesian.to_array()

# %% [markdown]
# ## Units
#
# Tellurion stores and shows values in its *preferred units*: kilometres,
# kilometres per second, degrees and so on. Any Quantity converts to other
# units with `.to()`, or to SI with `.si`.

# %%
tell.prefunits

# %%
radius.to(u.m)

# %%
state.cartesian.si

# %% [markdown]
# ## Spherical coordinates
#
# `.spherical` gives the same state as right ascension, declination and
# distance from the Earth's centre, with their rates of change (the `_r`
# fields). It is computed when first used.

# %%
state.spherical.to_dict()

# %% [markdown]
# This spacecraft is on the equator (declination 0°) at right ascension 30°.
# Its distance isn't changing (`distance_r` is zero), so it is at perigee or
# apogee. Its speed is above the speed of a circular orbit at this distance,
# $\sqrt{\mu/r}$, so it is at perigee.

# %%
assert abs(state.spherical["distance_r"]) < 1e-6 * u.km / u.s
circular_speed = np.sqrt(tell.DEFAULT_EARTH_MU / radius).to(u.km / u.s)
assert speed > circular_speed
circular_speed

# %% [markdown]
# A state can also be made from spherical coordinates; its Cartesian
# coordinates are then computed when needed, and agree with the original.

# %%
from_spherical = tell.PositionVelocityT(time=epoch, spherical=state.spherical)
np.testing.assert_allclose(
    from_spherical.position_vector.to_value(u.km),
    state.position_vector.to_value(u.km),
    atol=1e-9,
)
from_spherical.cartesian

# %% [markdown]
# The angle names depend on the kind of frame the state is in: right
# ascension and declination for an inertial frame, as here, and longitude and
# latitude otherwise. This state has no frame recorded (`frame=None`); the
# *Frames and time* tutorial shows how to tag one.

# %% [markdown]
# ## Position only
#
# Some data, such as a radar position fix, has no velocity. Three numbers
# make a {py:class}`~tellurion.PositionT`, which works the same way.

# %%
fix = tell.pvtcart(np.array([5740.13268349, 3314.06715, 0.0]), epoch)
fix, fix.has_velocity

# %%
fix.spherical.to_dict()

# %% [markdown]
# ## States at several times
#
# One object can hold a whole series of states. Each row of the array is a
# state, and `times` gives one time per row. These states are the orbit above
# every 15 minutes for an hour; the *Propagation basics* tutorial shows how to
# compute them.

# %%
times = tell.abstime(np.arange(5) * 15 * u.min, epoch)
series = tell.pvtcart(
    np.array(
        [
            [5740.1327, 3314.0672, 0.0, -2.7508, 4.7646, 5.5017],
            [801.2655, 5183.5367, 4088.4417, -7.1880, -0.9901, 2.7365],
            [-4956.7920, 1865.8682, 4094.2852, -4.4363, -5.6868, -2.7068],
            [-5848.9770, -3301.2156, 65.5519, 2.6219, -4.7547, -5.4287],
            [-1034.6459, -5247.7284, -4027.3431, 7.1126, 0.8306, -2.8370],
        ]
    ),
    times,
)
len(series)

# %% [markdown]
# A series indexes, slices and iterates like a sequence of states:

# %%
series[0]

# %%
series[1:3].time

# %%
for one in series:
    print(one.time, np.linalg.norm(one.position_vector).round(1))

# %% [markdown]
# The distance grows for the first 45 minutes, about half of this orbit's
# period, as the spacecraft climbs from perigee to apogee.

# %% [markdown]
# Its coordinates are arrays with one row per time:

# %%
series.spherical["decl"]

# %% [markdown]
# ### Ephemeris tables
#
# `.ephemeris()` puts a series into an Astropy
# {py:class}`~astropy.timeseries.TimeSeries` table, with the time, the time
# elapsed since the first state, and the coordinates. It can be printed,
# saved or worked on like any table.

# %%
table = series.ephemeris()
table

# %%
series.ephemeris(coordinate_type="spherical")

# %% [markdown]
# A table converts back to states with `.pvt()`, and so does a single row:

# %%
back = table.pvt()
np.testing.assert_allclose(
    back.position_vector.to_value(u.km), series.position_vector.to_value(u.km)
)
table[2].pvt()

# %% [markdown]
# ## Next
#
# - *Orbital elements and conversion*: describe the same orbit by its shape,
#   size and orientation instead of position and velocity.
# - *Frames and time*: tag states with their reference frame, transform
#   between frames, and use other time scales.
#
# The [Position, Velocity, and Time](https://tellurion.readthedocs.io/en/production/posvel.html)
# user guide covers everything here in more detail.
