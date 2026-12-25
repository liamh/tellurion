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
# # Propagation basics
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/propagation_basics.ipynb)
#
# *Propagation* computes a spacecraft's state at other times from its state
# at one time. This tutorial uses the simplest propagator, two-body
# (Keplerian) motion, to show how propagation works in Tellurion: giving the
# initial state and the times, reading the result, the three propagation modes
# and when to use each, propagating backward, and selecting states from the
# result. Everything here works the same way with the other propagators, which
# later tutorials introduce. It follows the
# {doc}`Orbital state <orbital_state>`,
# {doc}`Orbital elements and conversion <orbital_elements>` and
# {doc}`Frames and time <frames_time>` tutorials.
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

# %%
import astropy.units as u
import numpy as np

import tellurion as tell

# %% [markdown]
# ## A first propagation
#
# Start from the elliptical sample orbit `ell2`, 160 km by 20,250 km, used in
# the earlier tutorials:

# %%
orbit = tell.sample_orbit("ell2")
orbit.time

# %% [markdown]
# {py:func}`~tellurion.propagate` takes the initial state and the times to
# propagate to. Here they are every hour for five hours, given as durations
# after the initial epoch. `propagator="keplerian"` selects two-body motion,
# in which only the Earth's central gravity acts, and the orbit keeps the
# same size, shape and orientation for ever. `output="pvt"` asks for states
# as a {py:class}`~tellurion.PositionVelocityT`.

# %%
hours = np.arange(1, 6) * u.hour
result = tell.propagate(orbit, hours, propagator="keplerian", output="pvt")
result

# %% [markdown]
# The result is a {py:class}`~tellurion.PropagationResult`. `.pvt()` gives the
# states: the initial state, then one per requested time. These are the hourly
# states of the {doc}`Orbital state <orbital_state>` tutorial, which the
# {doc}`Orbital elements and conversion <orbital_elements>` tutorial computed
# by advancing the mean anomaly by hand.

# %%
states = result.pvt()
distances = np.linalg.norm(states.position_vector, axis=-1)
np.testing.assert_allclose(
    distances.to_value(u.km),
    [6538.1366, 17550.4012, 24594.6425, 26622.9978, 24151.9875, 16548.2967],
    atol=1e-4,
)
states.time, distances

# %% [markdown]
# Without `propagator=`, Tellurion chooses a numerical propagator, which can
# model many more forces; the
# {doc}`Numerical propagation and perturbations <numerical_propagation>`
# tutorial covers it. Two-body motion is exact for its simple model, very fast,
# and is a good first approximation for any orbit.
#
# ## Reading the result
#
# Besides the states, the result records the start and end of the
# propagation, why it ended, and the frame of the states:

# %%
result.initial_state

# %%
result.final_state.time, result.termination_reason, result.frame

# %% [markdown]
# `termination_reason` is `"completed"` here. Propagation can also end early,
# for instance when a decaying orbit reaches a low altitude; the
# {doc}`Events and lifetime <events_lifetime>` tutorial shows this, and
# `unreached_times` then lists the times not reached.
#
# `.ephemeris()` gives the states as an Astropy
# {py:class}`~astropy.timeseries.TimeSeries` table, with columns for the time
# from the first state and the time since the previous one:

# %%
table = result.ephemeris()
table

# %% [markdown]
# Without `output="pvt"`, `result.states` is this table straight away. A
# {py:class}`~tellurion.PositionVelocityT` is better for further calculation, a
# table for looking at and saving; the
# {doc}`Working with results <working_with_results>` tutorial covers tables in
# more detail.
#
# ## One time or several
#
# A sequence of times includes the initial state in the result, as above. A
# single time gives just the state at that time, as a single state:

# %%
three_hours = tell.propagate(orbit, 3 * u.hour, propagator="keplerian", output="pvt")
three_hours.states

# %% [markdown]
# `include_init` overrides either default: `include_init=True` adds the
# initial state to a single time, and `include_init=False` leaves it out of a
# sequence.

# %%
with_initial = tell.propagate(
    orbit, 3 * u.hour, propagator="keplerian", include_init=True, output="pvt"
)
without_initial = tell.propagate(
    orbit, hours, propagator="keplerian", include_init=False, output="pvt"
)
len(with_initial.pvt()), len(without_initial.pvt())

# %% [markdown]
# Times can also be absolute, as a {py:class}`~astropy.time.Time` or a date
# string, and need not be evenly spaced. They must run in one direction from
# the initial epoch. Being a sequence, these two include the initial state:

# %%
absolute = tell.propagate(
    orbit,
    tell.abstime(["2026-01-01 09:05:00", "2026-01-01 10:35:00"]),
    propagator="keplerian",
    output="pvt",
)
absolute.pvt().time

# %% [markdown]
# ## The initial state
#
# The initial state may be an element set of any kind, as above, or a
# Cartesian state. The same orbit given as a state propagates to the same
# states:

# %%
initial = tell.pvt(orbit)
from_state = tell.propagate(initial, hours, propagator="keplerian", output="pvt")
np.testing.assert_allclose(
    from_state.pvt().position_vector.to_value(u.km),
    states.position_vector.to_value(u.km),
    atol=1e-6,
)

# %% [markdown]
# A Cartesian state must be in the propagator's frame, EME2000 by default. A
# state in another frame, such as the Earth-fixed frame, is rejected; transform
# it first, as in the {doc}`Frames and time <frames_time>` tutorial.

# %%
itrf = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)
try:
    tell.propagate(initial.transform_to(itrf), hours, propagator="keplerian")
except ValueError as error:
    print(error)

# %% [markdown]
# ## Three ways to propagate
#
# `propagate` has three *modes*, for three ways of using the states.
#
# | Mode | Use it when | The result holds |
# | --- | --- | --- |
# | `"direct"` (the default) | you know the times in advance and want all the states | the states at those times |
# | `"callback"` | there are too many states to keep, and each can be used and discarded | no states; your function sees each one |
# | `"ephemeris"` | you want states at more times later, without propagating again | the states, and a trajectory to query |
#
# Everything above used direct mode.
#
# ### Callback mode
#
# In callback mode, `propagate` calls a function of yours with each state in
# turn, and keeps none of them. This suits long runs with many states, such
# as writing them to a file or keeping a running summary. Here the function
# keeps the greatest distance from the Earth's centre, over a whole orbit at
# one-minute steps. It comes out as the orbit's apogee radius, `radapo`, to
# within a few metres, since a one-minute step lands close to apogee.

# %%
farthest = {"distance": 0 * u.km}


def track_distance(state, derivatives):
    distance = np.linalg.norm(state.position_vector)
    farthest["distance"] = max(farthest["distance"], distance)


minutes = np.arange(1, 6 * 60) * u.min
tell.propagate(
    initial,
    minutes,
    propagator="keplerian",
    mode="callback",
    callback=track_distance,
    output="pvt",
)
np.testing.assert_allclose(
    farthest["distance"].to_value(u.km),
    orbit.elements["radapo"].to_value(u.km),
    atol=0.01,
)
farthest["distance"], orbit.elements["radapo"]

# %% [markdown]
# The second argument, `derivatives`, carries the state transition matrix when
# it is requested; the {doc}`State transition matrix <state_transition_matrix>`
# tutorial uses it. The result of a callback run has the initial and final
# states, but no others, so `.pvt()` raises an error.
#
# ### Ephemeris mode
#
# In ephemeris mode, the result also has a *trajectory* that gives the state
# at any time within its span, in any order, without propagating again. Here
# one six-hour propagation answers questions asked afterwards:

# %%
six_hours = tell.propagate(
    initial, 6 * u.hour, propagator="keplerian", mode="ephemeris", output="pvt"
)
trajectory = six_hours.trajectory
trajectory.start_time, trajectory.end_time

# %%
sample = trajectory.at([150, 30, 90] * u.min)
sample.states.time

# %% [markdown]
# Times outside the span raise `ValueError`:

# %%
try:
    trajectory.at(7 * u.hour)
except ValueError as error:
    print(error)

# %% [markdown]
# For a two-body or other analytic propagator, the trajectory just evaluates
# the formula at each time. For a numerical propagator it stores the
# integration steps, which can take a lot of memory on a long run; prefer
# direct mode when you know the times in advance.

# %% [markdown]
# ## Propagating backward
#
# Negative durations, or times before the epoch, propagate backward, with
# every propagator. Here is the orbit at the epoch and the three hours
# before it:

# %%
backward = tell.propagate(
    initial, -np.arange(1, 4) * u.hour, propagator="keplerian", output="pvt"
)
backward.pvt().time

# %% [markdown]
# Propagating back three hours and forward again returns to the starting
# state, to well under a millimetre:

# %%
earlier = backward.pvt()[-1]
again = tell.propagate(earlier, 3 * u.hour, propagator="keplerian", output="pvt")
offset = np.linalg.norm(again.states.position_vector - initial.position_vector)
assert offset < 1 * u.mm
offset.to(u.mm)

# %% [markdown]
# ## Selecting states from a result
#
# A series of states is indexed like an array: by position, from the start,
# or from the end with negative numbers. Each selected state is a single
# state, still tagged with its frame.

# %%
states[2]

# %%
states[-1].kepler().elements["ma"]

# %% [markdown]
# A row of the ephemeris table converts to a state with `.pvt()`. Rows can be
# selected by position, or by time with `.loc`, using a date string or a
# {py:class}`~astropy.time.Time`, such as one made from a duration after the
# epoch:

# %%
table[2].pvt()

# %%
table.loc["2026-01-01 11:05:00"].pvt()

# %%
at_four_hours = table.loc[tell.abstime(4 * u.hour, orbit.time)].pvt()
np.testing.assert_allclose(
    at_four_hours.position_vector.to_value(u.km),
    states[4].position_vector.to_value(u.km),
)
at_four_hours

# %% [markdown]
# The table records the frame in `table.meta["frame"]`, so states taken from
# it are tagged with their frame, just like `states[2]`.

# %%
assert at_four_hours.frame == result.frame
table.meta["frame"]

# %% [markdown]
# ## Next
#
# - {doc}`Working with results <working_with_results>`: tables of states and
#   elements, combining and plotting them, and saving to files.
# - {doc}`Relative motion <relative_motion>`: one spacecraft's motion seen from
#   another.
# - {doc}`Numerical propagation and perturbations <numerical_propagation>`: the
#   forces that two-body motion leaves out.
#
# The [Orbit Propagation](https://tellurion.readthedocs.io/en/production/prop.html)
# user guide covers everything here in more detail, including the two-step
# `prepare` and `propagate` workflow.
