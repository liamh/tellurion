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
# # Propagating published element sets (TLE and SGP4)
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/sgp4.ipynb)
#
# The orbits of most satellites are published as *element sets*, often in
# the two-line element (TLE) format, by the US Space Force through
# [space-track.org](https://www.space-track.org). They aren't ordinary
# orbital elements: they are mean elements of a particular theory, SGP4, in
# a particular frame, TEME, and they give good positions only through that
# theory. This tutorial propagates a published element set with SGP4, shows
# why its elements can't be used as ordinary ones, and how to start a
# numerical propagation from it correctly. It follows the
# {doc}`Orbital elements and conversion <orbital_elements>` and
# {doc}`Propagation basics <propagation_basics>` tutorials.
#
# Run the cells in order. In Colab, use **File → Save a copy in Drive** to
# save changes; elsewhere, install Tellurion with its `hdf5` extra, using the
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
from pathlib import Path
from urllib.request import urlretrieve

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from fsc.hdf5_io import load

import tellurion as tell

# %% [markdown]
# ## A published element set
#
# With a free space-track.org account and the `spacetrack` extra,
# {py:func}`~tellurion.spacetrack_latest` fetches the latest element set of
# any cataloged object; the
# [Space-Track data](https://tellurion.readthedocs.io/en/production/spacetrack.html)
# user guide describes it and the other queries:
#
# ```python
# sentinel = tell.spacetrack_latest(41335)[41335]  # asks for your login
# ```
#
# If you already have a TLE's text, `tell.MeanElementSetT(tle=text)` makes the
# same kind of element set from it, without an account.
#
# So that this tutorial runs without an account, it loads one such element
# set, for the Earth-observation satellite Sentinel-3A, saved with the HDF5
# support of the {doc}`Working with results <working_with_results>`
# tutorial:

# %%
recording = Path("data/sentinel3a.h5")
if not recording.exists():  # in Colab, download it from the repository
    recording.parent.mkdir(exist_ok=True)
    urlretrieve(
        "https://raw.githubusercontent.com/liamh/tellurion/production/"
        "docs/source/tutorials/data/sentinel3a.h5",
        recording,
    )

sentinel = load(recording)
sentinel

# %% [markdown]
# It is a {py:class}`~tellurion.MeanElementSetT`, with the epoch, the
# elements, the two lines of the TLE and some catalog data:

# %%
print(sentinel.scdata)
print(sentinel.time.isot, sentinel.model)
print("\n".join(sentinel.tle))

# %%
{name: sentinel.els[name] for name in ("sma", "ecc", "inc", "raan", "argper", "ma", "B")}

# %% [markdown]
# Besides the usual elements, `B` is SGP4's drag term, B*, converted to a
# ballistic coefficient in m²/kg. Sentinel-3A is in a near-circular orbit
# about 800 km up, inclined 98.6°: a sun-synchronous orbit, as the end of
# this tutorial checks.

# %% [markdown]
# ## Propagating with SGP4
#
# Give `propagate` the element set, and it selects SGP4:

# %%
period = sentinel.els["period"]
day = np.arange(0, 24 * 60 + 1, 2) * u.min
result = tell.propagate(sentinel, day, output="pvt")
states = result.pvt()
result.frame

# %% [markdown]
# SGP4 computes its states in TEME, the *true equator, mean equinox* frame
# of the element set's epoch. Tellurion converts them to EME2000, like the
# other propagators' states. The difference is not small: the Earth's
# equator and equinox have moved since 2000, and the two frames' positions
# differ by tens of kilometers:

# %%
teme = tell.FrameDescriptor("Earth", "TEME")
in_teme = states.transform_to(teme)
np.linalg.norm(in_teme.position_vector[0] - states.position_vector[0]).to(u.km)

# %% [markdown]
# ## Mean elements are not osculating elements
#
# The element set's semimajor axis is 7180.8 km. The osculating elements of
# SGP4's states, those of the two-body orbit through each state, aren't
# that, and they change around the orbit, with the Earth's oblateness:

# %%
one_orbit = states[: int(period.to_value(u.min) / 2) + 1]
osculating = one_orbit.kepler().elements
minutes = (one_orbit.time - sentinel.time).to_value(u.min)

fig, ax = plt.subplots()
ax.plot(minutes, osculating["sma"].to_value(u.km), label="osculating, from SGP4's states")
ax.axhline(sentinel.els["sma"].to_value(u.km), color="k", ls="--", label="element set (mean)")
ax.set_xlabel("Minutes from the epoch")
ax.set_ylabel("Semimajor axis (km)")
ax.legend()
plt.show()

# %%
print(f"osculating {osculating['sma'].min():.1f} to {osculating['sma'].max():.1f},"
      f" mean {sentinel.els['sma']:.1f}")
assert np.ptp(osculating["sma"]) > 10 * u.km

# %% [markdown]
# The angles differ too, for a second reason: the element set's angles are
# in TEME, while Tellurion's elements are always in EME2000, so `kepler()`
# converts to EME2000 first. Computed in TEME from the angular momentum
# vector $\mathbf{h} = \mathbf{r} \times \mathbf{v}$, the inclination,
# averaged over the orbit, is the element set's, which it isn't in EME2000:

# %%
def mean_inclination(states):
    """Inclination from the angular momentum, averaged over the states."""
    h = np.cross(states.position_vector, states.velocity_vector)
    return np.mean(np.arccos(h[:, 2] / np.linalg.norm(h, axis=1))).to(u.deg)


teme_inclination = mean_inclination(one_orbit.transform_to(teme))
eme2000_inclination = mean_inclination(one_orbit)
print(f"element set {sentinel.els['inc']:.4f}; TEME {teme_inclination:.4f};"
      f" EME2000 {eme2000_inclination:.4f}")
np.testing.assert_allclose(teme_inclination.value, sentinel.els["inc"].value, atol=0.002)

# %% [markdown]
# ## Starting a numerical propagation
#
# To propagate a published orbit with another propagator, with more forces
# or for longer, don't use the element set's elements as if they were
# osculating. Start from SGP4's state at the epoch instead, which is an
# ordinary position and velocity. Here are both, propagated numerically for
# a day with the gravity field and drag of the
# {doc}`Numerical propagation and perturbations <numerical_propagation>`
# tutorial, and compared with SGP4:

# %%
forces = tell.dragforce(tell.setgravity(20, 20), "hp")
later = day[1:]

as_if_osculating = tell.kepler(
    {name: sentinel.els[name] for name in ("sma", "ecc", "inc", "raan", "argper", "ma")},
    sentinel.time,
)
starts = {"elements as osculating": as_if_osculating, "SGP4 state": states[0]}
differences = {}
for label, start in starts.items():
    numerical = tell.propagate(
        start, later, forceenv=forces, propagator="numerical", output="pvt",
        include_init=False,
    ).pvt()
    differences[label] = np.linalg.norm(
        numerical.position_vector - states[1:].position_vector, axis=-1
    )

fig, ax = plt.subplots()
for label, difference in differences.items():
    ax.semilogy(later.to_value(u.hour), difference.to_value(u.km), label=f"starting from the {label}")
ax.set_xlabel("Hours from the epoch")
ax.set_ylabel("Difference from SGP4 (km)")
ax.legend()
plt.show()

# %%
for label, difference in differences.items():
    print(f"starting from the {label}: {difference.max():.1f} at most in a day")
assert differences["elements as osculating"].max() > 100 * u.km
assert differences["SGP4 state"].max() < 5 * u.km

# %% [markdown]
# Treating the mean elements as osculating puts the spacecraft hundreds of
# kilometers off within a day. Starting from SGP4's state, the two
# propagations agree to a kilometer or two, the difference between the two
# force models. Neither is the true orbit: an element set fitted to
# tracking typically gives positions good to about a kilometer at its epoch,
# getting worse by a kilometer or more a day, so the newest element set is
# usually the best.
#
# ## A sun-synchronous orbit
#
# Sentinel-3A's inclination is chosen so that the Earth's oblateness turns
# its orbit's plane once a year, eastward, keeping pace with the Sun: it
# crosses the equator at the same local time every day. The node, fitted
# over five days of SGP4 states, should advance 360° a year:

# %%
five_days = np.arange(0, 5 * 24 * 60 + 1, 30) * u.min
nodes = tell.propagate(sentinel, five_days, output="pvt").pvt().kepler().elements["raan"]
rate = np.polyfit(five_days.to_value(u.day), np.unwrap(nodes.to_value(u.rad)), 1)[0]
node_rate = (rate * u.rad / u.day).to(u.deg / u.day)
sun_rate = (360 * u.deg / (365.2422 * u.day)).to(u.deg / u.day)
print(f"node {node_rate:.4f}, Sun {sun_rate:.4f}")
np.testing.assert_allclose(node_rate.value, sun_rate.value, rtol=0.002)

# %% [markdown]
# The {doc}`Earth-fixed output and ground tracks <ground_tracks>` tutorial
# shows how to plot where on the Earth this takes it.
#
# ## In practice
#
# - SGP4 needs a {py:class}`~tellurion.MeanElementSetT`; Tellurion selects
#   it automatically, and other propagators reject one.
# - SGP4 models the Earth's oblateness and drag in its own way; it doesn't
#   use a force environment's gravity field or drag.
# - The events of the {doc}`Events and lifetime <events_lifetime>` tutorial
#   work with SGP4 too.
# - SGP4 doesn't give a state transition matrix.
# - Element sets from space-track.org can be saved and loaded with HDF5, as
#   here.
#
# ## Next
#
# - {doc}`Mean and osculating elements <mean_osculating>`: mean elements of
#   other theories, and the slow changes they reveal.
#
# The [Space-Track data](https://tellurion.readthedocs.io/en/production/spacetrack.html)
# user guide covers fetching and handling element sets in more detail.
