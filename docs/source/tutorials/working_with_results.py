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
# # Working with results
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/working_with_results.ipynb)
#
# Propagation gives series of states. This tutorial shows what to do with them:
# slice and combine series, build and extend tables, plot them, compare two
# sets of states, convert to plain arrays, and save results to a file and load
# them again. It follows the {doc}`Propagation basics <propagation_basics>`
# tutorial.
#
# Run the cells in order. In Colab, use **File → Save a copy in Drive** to
# save changes; elsewhere, install Tellurion with its `hdf5` extra, which
# saving needs, using the
# [installation guide](https://tellurion.readthedocs.io/en/production/installation.html).

# %% tags=["remove-cell"]
#@title Install Tellurion in Colab { display-mode: "form" }
import os
import sys
import subprocess

if "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "tellurion[hdf5]"],
        check=True,
    )

# %% [markdown]
# ## Setup

# %%
import tempfile
from pathlib import Path

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from fsc.hdf5_io import load, save

import tellurion as tell

# %% [markdown]
# ## A series of states
#
# Start with the elliptical sample orbit `ell2`, propagated every hour for
# five hours as in the {doc}`Propagation basics <propagation_basics>` tutorial:

# %%
orbit = tell.sample_orbit("ell2")
states = tell.propagate(
    orbit, np.arange(1, 6) * u.hour, propagator="keplerian", output="pvt"
).pvt()
len(states), states.time

# %% [markdown]
# A series is indexed and sliced like an array, and can be looped over; each
# item is a single state.

# %%
states[1:3].time, states[::2].time

# %%
for state in states[:3]:
    print(state.time, np.linalg.norm(state.position_vector))

# %% [markdown]
# ## Combining series
#
# Results often come in pieces: different spans, or propagations run
# separately. Here are the first and second halves of the same five hours;
# the second leaves out its initial state, since the first already has it.

# %%
first = tell.propagate(
    orbit, np.arange(1, 3) * u.hour, propagator="keplerian", output="pvt"
).pvt()
second = tell.propagate(
    orbit,
    np.arange(3, 6) * u.hour,
    propagator="keplerian",
    include_init=False,
    output="pvt",
).pvt()
first.time, second.time

# %% [markdown]
# `.merge()` combines series into a new one in time order, whichever order
# they are given in:

# %%
merged = second.merge(first)
assert merged == states
merged.time

# %% [markdown]
# `.concatenate()` appends to a series in place, in the order given;
# `.timeorder()` then sorts it into a new series. Series being combined must
# be the same kind of state, in the same frame.

# %%
combined = second.copy()
combined.concatenate(first)
print(combined.time)
assert combined.timeorder() == states

# %% [markdown]
# `==` compares two states or series as a whole: the times, frame and
# coordinates must all match.
#
# ## Tables
#
# `.ephemeris()` makes an Astropy
# {py:class}`~astropy.timeseries.TimeSeries` table, with options for its
# layout. `elapsed=False` leaves out the time since the previous row, and
# `coordinate_type="spherical"` gives spherical coordinates instead of
# Cartesian:

# %%
states.ephemeris(elapsed=False, coordinate_type="spherical")

# %% [markdown]
# A table is easy to extend with Astropy. Here is a column of distances from
# the Earth's center, which can then select rows:

# %%
table = states.ephemeris()
table["distance"] = np.linalg.norm(table["position"], axis=-1)
table[table["distance"] > 20000 * u.km]

# %% [markdown]
# {py:func}`~tellurion.elementval` makes a table of orbital elements over the
# states, and {py:func}`~tellurion.hcat` joins two tables with the same times
# side by side:

# %%
elements = tell.elementval(table, ["altper", "altapo", "ta"])
with_elements = tell.hcat(table, elements)
with_elements.colnames

# %% [markdown]
# A table remembers its states' frame, so rows taken from it, even after
# adding columns, are states tagged with their frame:

# %%
with_elements[3].pvt()

# %% [markdown]
# Table columns plot directly with Matplotlib. Here are the distance and true
# anomaly over a whole orbit, every 5 minutes. The true anomaly races through
# perigee and creeps round apogee.

# %%
orbit_states = tell.propagate(
    orbit, np.arange(1, 72) * 5 * u.min, propagator="keplerian", output="pvt"
).pvt()
orbit_table = tell.hcat(
    orbit_states.ephemeris(), tell.elementval(orbit_states.ephemeris(), ["ta"])
)
hours = (orbit_table["time"] - orbit.time).to_value(u.hour)
fig, (top, bottom) = plt.subplots(2, 1, sharex=True)
top.plot(hours, np.linalg.norm(orbit_table["position"], axis=-1))
top.set_ylabel("Distance (km)")
bottom.plot(hours, orbit_table["ta"])
bottom.set_ylabel("True anomaly (deg)")
bottom.set_xlabel("Hours after epoch")
plt.show()

# %% [markdown]
# ## Comparing states
#
# NumPy's `norm` gives the size of the difference between pairs of vectors,
# along the last axis, such as the positions of two series at the same times. Here is
# the ISS-like sample orbit `leo1`, propagated for three hours three ways: with
# two-body motion, numerically with the same point-mass gravity, and
# numerically with the Earth's oblateness (the $J_2$ term) added. The
# {doc}`Numerical propagation and perturbations <numerical_propagation>`
# tutorial explains these.

# %%
leo = tell.sample_orbit("leo1")
half_hours = np.arange(1, 7) * 30 * u.min
two_body = tell.propagate(leo, half_hours, propagator="keplerian", output="pvt")
point_mass = tell.propagate(
    leo,
    half_hours,
    propagator="numerical",
    forceenv=tell.setgravity(0, 0),
    output="pvt",
)
oblate = tell.propagate(
    leo,
    half_hours,
    propagator="numerical",
    forceenv=tell.setgravity(2, 0),
    output="pvt",
)

# %% [markdown]
# The numerical point-mass orbit agrees with two-body motion to within
# millimeters, the integrator's error; the oblate Earth pulls the orbit tens
# of kilometers away in three hours.

# %%
same_model = np.linalg.norm(
    two_body.pvt().position_vector - point_mass.pvt().position_vector, axis=-1
)
with_j2 = np.linalg.norm(
    two_body.pvt().position_vector - oblate.pvt().position_vector, axis=-1
)
assert np.all(same_model < 1 * u.cm)
assert with_j2[-1] > 10 * u.km
same_model.to(u.mm), with_j2.to(u.km)

# %% [markdown]
# ## Plain arrays
#
# `.to_array()` gives a plain NumPy array, one row per state: position in km,
# velocity in km/s and the time as a modified Julian date (UTC).
# {py:func}`~tellurion.pvtcart` reads such an array back, for data from or to
# other software. The array has no units or frame, so the frame must be given
# again.

# %%
array = states.to_array()
print(array.shape)
print(array[0])
from_array = tell.pvtcart(array, None, frame=states.frame)

# %% [markdown]
# The coordinates come back exactly, but the times only to within a
# microsecond: one 64-bit number of days can't hold a time more precisely.
# Tellurion's own times, and saved files, keep full precision.

# %%
assert np.all(from_array.position_vector == states.position_vector)
time_error = np.abs((from_array.time - states.time).to(u.us))
assert np.all(time_error < 1 * u.us)
time_error.max()

# %% [markdown]
# `specunits=tell.siunits` and `time_scale=` give other units and time scales,
# as long as the same choices are passed both ways.

# %% [markdown]
# ## Saving and loading
#
# Tellurion's states, element sets and tables, and dictionaries and lists of
# them, save to [HDF5](https://www.hdfgroup.org/solutions/hdf5/) files with
# `save` and load again with `load`, from `fsc.hdf5_io`. Everything comes
# back as it was, with its units, times and frame. Here the files go in a
# temporary folder:

# %%
folder = tempfile.TemporaryDirectory()
path = Path(folder.name)

save(states, path / "states.hdf5")
assert load(path / "states.hdf5") == states

# %% [markdown]
# A saved table keeps its extra columns and its frame:

# %%
save(with_elements, path / "table.hdf5")
loaded_table = load(path / "table.hdf5")
assert loaded_table[3].pvt().frame == states.frame
loaded_table.colnames

# %% [markdown]
# A dictionary saves a whole set of related results in one file:

# %%
save(
    {"elements": leo, "two_body": two_body.pvt(), "oblate": oblate.pvt()},
    path / "comparison.hdf5",
)
comparison = load(path / "comparison.hdf5")
assert comparison["oblate"] == oblate.pvt()
{name: type(value).__name__ for name, value in comparison.items()}

# %%
folder.cleanup()

# %% [markdown]
# The [HDF5 Serialization](https://tellurion.readthedocs.io/en/production/hdf5_serialization.html)
# user guide also shows how to keep several results in named groups within one
# file.
#
# ## Next
#
# - {doc}`Relative motion <relative_motion>`: one spacecraft's motion seen from
#   another.
# - {doc}`State transition matrix <state_transition_matrix>`: how a small
#   change in the initial state changes later states.
#
# The [Position, Velocity, and Time](https://tellurion.readthedocs.io/en/production/posvel.html)
# and [Structured Quantities](https://tellurion.readthedocs.io/en/production/structured_quantities.html)
# user guides cover series, tables and arrays in more detail.
