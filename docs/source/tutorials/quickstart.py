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
# # Quickstart
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/quickstart.ipynb)
#
# Five minutes with Tellurion: describe an orbit, propagate it, and plot
# where the spacecraft goes. Each step is covered in depth by a later
# tutorial, linked as you go.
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
        [sys.executable, "-m", "pip", "install", "-q", "tellurion[maps]"],
        check=True,
    )

# %% [markdown]
# ## Setup
#
# Tellurion is used through one import, `tell`. Values carry their units, as
# [AstroPy](https://www.astropy.org) quantities: `410 * u.km`.

# %%
import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np

import tellurion as tell
import tellurion.plot as tplot

# %% [markdown]
# ## Describe an orbit
#
# An orbit like the International Space Station's: 410 by 420 km above the
# Earth, inclined 51.6° to the equator. Give its orbital elements and the
# time they apply to, its *epoch*:

# %%
epoch = tell.abstime("2027-01-01 00:00:00")
orbit = tell.kepler(
    {
        "altper": 410 * u.km,  # altitude of perigee, the lowest point
        "altapo": 420 * u.km,  # altitude of apogee, the highest point
        "inc": 51.6 * u.deg,  # inclination
        "raan": 0 * u.deg,  # direction of its northward equator crossing
        "argper": 0 * u.deg,  # where perigee is
        "ma": 0 * u.deg,  # where the spacecraft is: here, at perigee
    },
    epoch,
)
orbit.elements["period"].to(u.min)

# %% [markdown]
# Tellurion computes the other elements, such as the period, from those you
# give. The period follows Kepler's third law, $T = 2\pi\sqrt{a^3/\mu}$, from
# the semimajor axis $a$ and the Earth's gravitational parameter $\mu$:

# %%
a = orbit.elements["sma"]
kepler_period = (2 * np.pi * np.sqrt(a**3 / tell.DEFAULT_EARTH_MU)).to(u.min)
np.testing.assert_allclose(orbit.elements["period"].to_value(u.min), kepler_period.value)
kepler_period

# %% [markdown]
# The same orbit as a position and velocity, in the Earth-centered frame
# EME2000:

# %%
state = orbit.pvt()
state

# %% [markdown]
# The {doc}`Orbital state <orbital_state>` and
# {doc}`Orbital elements and conversion <orbital_elements>` tutorials cover
# states, elements and the conversions between them.

# %% [markdown]
# ## Propagate it
#
# *Propagating* computes the state at other times. Ask for a state every
# minute for three orbits, with the numerical propagator and the Earth's
# oblateness, $J_2$, its largest departure from a sphere:

# %%
times = np.arange(0, 3 * orbit.elements["period"].to_value(u.min), 1) * u.min
result = tell.propagate(
    orbit, times, propagator="numerical", forceenv=tell.setgravity(2, 0), output="pvt"
)
states = result.pvt()
len(states), states[-1]

# %% [markdown]
# The result is also a table, with a row per time:

# %%
result.ephemeris()[:5]

# %% [markdown]
# {doc}`Propagation basics <propagation_basics>` and
# {doc}`Working with results <working_with_results>` cover propagation and its
# results, and
# {doc}`Numerical propagation and perturbations <numerical_propagation>` the
# forces.

# %% [markdown]
# ## Plot it
#
# Where on the Earth is the spacecraft? {py:mod}`tellurion.plot` plots the
# *ground track*, the path beneath it, from the result. With Cartopy installed,
# as `tellurion[maps]` installs it, the track is drawn on a map of the Earth;
# without it, on plain longitude and latitude axes:

# %%
ax = tplot.plot_groundtrack(result)
ax.set_title("Ground track, three orbits")
plt.show()

# %% [markdown]
# For the altitude, convert each state to latitude, longitude and altitude,
# and plot it against time:

# %%
track = tell.earth_fixed_to_geodetic(states)
latitude = track["latitude"].to_value(u.deg)
altitude = track["altitude"].to(u.km)

fig, ax = plt.subplots(figsize=(8, 3.2))
ax.plot(times.to_value(u.hour), altitude)
ax.set(xlabel="Hours", ylabel="Altitude (km)")
fig.tight_layout()
plt.show()

# %% [markdown]
# The track reaches the latitude of the inclination, 51.6°, and each orbit
# lies west of the one before, because the Earth turns beneath it. The
# altitude stays between about 410 and 420 km, varying a little more because
# the Earth isn't round:

# %%
print(f"highest latitude {latitude.max():.1f}°;"
      f" altitude {altitude.min():.1f} to {altitude.max():.1f}")
assert 51.5 < latitude.max() < 52.0
assert 400 * u.km < altitude.min() and altitude.max() < 430 * u.km

# %% [markdown]
# {doc}`Earth-fixed output and ground tracks <ground_tracks>` explains the
# track's shape.
#
# ## Next
#
# - {doc}`Orbital state <orbital_state>`: the first of the tutorials, which
#   go through each topic in depth.
# - The [tutorials](https://tellurion.readthedocs.io/en/production/examples.html)
#   page lists them all, grouped by topic.
#
# The [user guide](https://tellurion.readthedocs.io/en/production/user_guide.html)
# describes everything Tellurion does, page by page.
