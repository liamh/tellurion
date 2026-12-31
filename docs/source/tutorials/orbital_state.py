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
# reference frames are the subject of the {doc}`Frames and time <frames_time>`
# tutorial.)

# %%
epoch = tell.abstime("2026-01-01 08:05:00")
epoch

# %% [markdown]
# {py:func}`~tellurion.pvtcart` makes a
# {py:class}`~tellurion.PositionVelocityT` from a position and velocity. A
# plain array of six numbers, `[x, y, z, vx, vy, vz]`, is read in kilometers
# and kilometers per second. This is an elliptical orbit, 160 km by
# 20,250 km above the Earth; we'll see below why its position is so simple.

# %%
state = tell.pvtcart(
    np.array([6538.1366, 0.0, 0.0, 0.0, 8.6951573756, 4.7210852564]),
    epoch,
)
state

# %% [markdown]
# Values with units can be given in any units, as a `(position, velocity)`
# pair: one Quantity can't hold both lengths and speeds. The same state in
# meters:

# %%
state_m = tell.pvtcart(
    (
        [6538136.6, 0.0, 0.0] * u.m,
        [0.0, 8695.1573756, 4721.0852564] * u.m / u.s,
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
# NumPy. Here are the distance from the Earth's center and the speed:

# %%
radius = np.linalg.norm(state.position_vector)
speed = np.linalg.norm(state.velocity_vector)
radius, speed

# %% [markdown]
# A structured Quantity can also be read as a dictionary, or as a plain
# array of numbers in the quantity's own units:

# %%
state.cartesian.to_dict()

# %%
tell.quantity_to_array(state.cartesian)

# %% [markdown]
# ## Units
#
# Tellurion stores and shows values in its *preferred units*: kilometers,
# kilometers per second, degrees and so on. Any Quantity converts to other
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
# distance from the Earth's center, with their rates of change (the `_r`
# fields). It is computed when first used.

# %%
state.spherical.to_dict()

# %% [markdown]
# This spacecraft is on the equator (declination 0°) at right ascension 0°,
# the direction of the $x$ axis, which is why only $x$ is nonzero. Its
# declination is increasing, so it is crossing the equator northbound: it is
# at the orbit's ascending node. Its distance isn't changing (`distance_r` is
# zero), so it is also at perigee or apogee. Its speed is above the speed of
# a circular orbit at this distance, $\sqrt{\mu/r}$, so it is at perigee.

# %%
assert state.spherical["decl_r"] > 0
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
# {doc}`Frames and time <frames_time>` tutorial shows how to tag one.

# %% [markdown]
# ## Position only
#
# Some data, such as a radar position fix, has no velocity. Three numbers
# make a {py:class}`~tellurion.PositionT`, which works the same way. Here is
# a fix of the same spacecraft three hours later, near apogee:

# %%
fix = tell.pvtcart(
    np.array([-26619.6531, -370.8599, -201.3605]),
    tell.abstime(3 * u.hour, epoch),
)
fix, fix.has_velocity

# %%
fix.spherical.to_dict()

# %% [markdown]
# ## States at several times
#
# One object can hold a whole series of states. Each row of the array is a
# state, and `times` gives one time per row. These states are the orbit above
# every hour for five hours; the {doc}`Propagation basics <propagation_basics>`
# tutorial shows how to compute them.

# %%
times = tell.abstime(np.arange(6) * u.hour, epoch)
series = tell.pvtcart(
    np.array(
        [
            [6538.1366, 0.0, 0.0, 0.0, 8.6952, 4.7211],
            [-11641.8422, 11541.7862, 6266.6786, -4.6110, -0.3119, -0.1694],
            [-23271.0724, 6994.9443, 3797.9449, -1.9941, -1.8436, -1.0010],
            [-26619.6531, -370.8599, -201.3605, 0.0977, -2.1343, -1.1588],
            [-22540.2999, -7623.6246, -4139.2904, 2.2132, -1.7736, -0.9630],
            [-9987.4833, -11595.6013, -6295.8978, 4.9130, 0.0119, 0.0065],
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
# The distance grows for about three hours, half of this orbit's 5.9-hour
# period, as the spacecraft climbs from perigee to apogee, then falls again.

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
# ## Sample orbits
#
# The orbit in this tutorial is one of Tellurion's *sample orbits*, a fixed
# set of named orbits that the tutorials and Tellurion's own tests share:

# %%
for name, description in tell.SAMPLE_ORBITS.items():
    print(f"{name:6} {description}")

# %% [markdown]
# {py:func}`~tellurion.sample_orbit` gives a sample as orbital elements,
# which the next tutorial explains, and their `.pvt()` method converts them to
# a state. This is the state we started with:

# %%
ell2 = tell.sample_orbit("ell2").pvt()
np.testing.assert_allclose(
    ell2.position_vector.to_value(u.km), state.position_vector.to_value(u.km)
)
np.testing.assert_allclose(
    ell2.velocity_vector.to_value(u.km / u.s),
    state.velocity_vector.to_value(u.km / u.s),
    atol=1e-9,
)
ell2

# %% [markdown]
# ## Next
#
# - {doc}`Orbital elements and conversion <orbital_elements>`: describe the
#   same orbit by its shape, size and orientation instead of position and
#   velocity.
# - {doc}`Frames and time <frames_time>`: tag states with their reference
#   frame, transform between frames, and use other time scales.
#
# The [Position, Velocity, and Time](https://tellurion.readthedocs.io/en/production/posvel.html)
# user guide covers everything here in more detail.
