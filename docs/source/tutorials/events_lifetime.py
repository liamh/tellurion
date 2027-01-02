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
# # Events and lifetime
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/events_lifetime.ipynb)
#
# Some things happen at moments no one asks for in advance: a spacecraft
# enters the Earth's shadow, or drag brings it down to the top of the
# atmosphere. Tellurion finds these *events* during propagation. This
# tutorial records eclipse transitions, combines them with regular samples,
# checks their timing against a formula, and then uses the reentry stop to
# find how long a low orbit lasts. It follows the
# {doc}`Working with results <working_with_results>` and
# {doc}`Numerical propagation and perturbations <numerical_propagation>`
# tutorials.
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
import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import GCRS, get_body

import tellurion as tell

# %% [markdown]
# ## Requesting events
#
# Events are requested with the `events` dictionary of `propagate`. Its keys
# are:
#
# | Key | Value | Default |
# | --- | --- | --- |
# | `"altitude"` | crossings of a requested height | none |
# | `"reentry"` | stop when the altitude falls to this | 125 km |
# | `"collision"` | multibody only: stop at the surface of the Moon or another body | every body |
# | `"apsis"` | osculating perigees and apogees | none |
# | `"node"` | Earth-fixed equator crossings | none |
# | `"latitude"`, `"longitude"` | crossings of a value, or the limits of a range | none |
# | `"zone"` | passages over regions, polygons or circles | none |
# | `"beta angle"` | crossings of an angle between the Sun and the orbit's plane | none |
# | `"eclipse"` | `[umbra, penumbra]`: which shadow transitions to find | none |
# | `"moon eclipse"` | the same, for the Moon covering the Sun | none |
# | `"visibility"` | ground stations whose passes to find | none |
# | `"max elevation"` | ground stations whose elevation maxima to find | none |
# | `"visible by eye"` | ground stations in the dark, satellite in sunlight | none |
# | `"sun near"`, `"moon near"` | the Sun or Moon within an angle of the satellite, from ground stations | none |
# | `"condition"` | your own conditions, as functions of the state | none |
# | `"closest approach"` | other satellites, whose closest approaches to find | none |
# | `"line of sight"` | other satellites: when the Earth blocks the view | none |
# | `"distance"` | crossings of a distance from other satellites | none |
# | `"stm"` | whether to compute the state transition matrix | `False` |
#
# A missing key takes its default, so `{"eclipse": [True, True]}` adds
# eclipses to an otherwise default run. Every propagation already has the
# reentry limit: a spacecraft that reaches 125 km is coming down, and
# propagation stops there. Visibility of ground stations belongs with
# observations, in a later tutorial.

# %% [markdown]
# ## Eclipses
#
# Propagate the ISS-like sample orbit `leo1` for four orbits with two-body
# motion, sampled every minute, looking for both umbra and penumbra:

# %%
leo = tell.sample_orbit("leo1")
period = leo.elements["period"]
minutes = np.arange(1, 4 * period.to_value(u.min)) * u.min
result = tell.propagate(
    leo, minutes, propagator="keplerian", events={"eclipse": [True, True]},
    output="pvt", include_init=False,
)
samples = result.pvt()
samples.aux["eclipse"][:60]

# %% [markdown]
# Each sample is labeled with its lighting: `s` for sunlight, `p` for
# penumbra and `u` for umbra. The transitions themselves, found to a
# fraction of a second between the samples, are in `result.events`, as
# states with the change of label, such as `sp` for sunlight to penumbra:

# %%
transitions = result.events["sun transition"]
table = transitions.ephemeris()
table.pprint_exclude_names = ["position", "velocity"]
table[:8]

# %% [markdown]
# The spacecraft passes through the penumbra in about 10 seconds, then
# spends about 34 minutes in the umbra, each orbit. The durations are the
# gaps between transitions:

# %%
labels = transitions.aux["eclipse"]
entering = transitions.time[labels == "pu"]
leaving = transitions.time[labels == "up"]
umbra = (leaving - entering).to(u.min)
penumbra = (transitions.time[labels == "ps"] - leaving).to(u.s)
umbra, penumbra

# %% [markdown]
# ### Checking the umbra's duration
#
# Treating the Earth's shadow as a cylinder, a circular orbit at altitude
# $h$ spends a fraction
#
# $$f = \frac{1}{\pi} \arccos \frac{\sqrt{h^2 + 2Rh}}{(R + h)\cos\beta}$$
#
# of each orbit in it, where $\beta$, the *beta angle*, is the angle between
# the orbit's plane and the direction of the Sun. Astropy gives the Sun's
# direction:

# %%
initial = leo.pvt()
sun = get_body("sun", initial.time).transform_to(GCRS(obstime=initial.time))
sun_direction = sun.cartesian.xyz / np.linalg.norm(sun.cartesian.xyz)
normal = np.cross(initial.position_vector, initial.velocity_vector)
normal = normal / np.linalg.norm(normal)
beta = np.arcsin(np.dot(normal.value, sun_direction.value)) * u.rad

R = 6378.1363 * u.km
h = leo.elements["altper"]
fraction = np.arccos(np.sqrt(h**2 + 2 * R * h) / ((R + h) * np.cos(beta))) / (np.pi * u.rad)
predicted = (fraction * period).to(u.min)
print(f"beta angle {beta.to(u.deg):.1f}")
print(f"umbra: {umbra.mean():.2f} propagated, {predicted:.2f} predicted")
np.testing.assert_allclose(umbra.to_value(u.min), predicted.to_value(u.min), rtol=0.01)

# %% [markdown]
# The real shadow is a cone narrowing away from the Earth, which the formula
# ignores, so it agrees to half a percent. As the orbit's plane and the Sun
# move through the year, the beta angle changes; above
# $\beta = \arcsin(R / (R + h))$, about 71° here, the orbit sees no eclipse
# at all.

# %% [markdown]
# ### Merging transitions with samples
#
# To see the transitions in the order they happened among the samples,
# merge the two series. The result is time-ordered, with each state's label:

# %%
merged = transitions.merge(samples)
around = (merged.time > entering[0] - 3 * u.min) & (merged.time < entering[0] + 3 * u.min)
merged_table = merged[around].ephemeris()
merged_table.pprint_exclude_names = ["position", "velocity"]
merged_table

# %%
assert np.all(np.diff(merged.time.jd) >= 0)
assert len(merged) == len(samples) + len(transitions)

# %% [markdown]
# Eclipses matter for power, since solar arrays produce nothing in the
# umbra, and for temperature: a spacecraft in this orbit cools for over a
# third of every orbit.

# %% [markdown]
# ## Altitude crossings
#
# Request crossings independently of the reentry stop. Here `ab` means
# descending from above to below 5000 km; `ba` means rising:

# %%
crossings = tell.propagate(
    tell.sample_orbit("ell1"), [0, 24] * u.hour, propagator="keplerian",
    events={"altitude": {"at": 5000 * u.km}}, output="pvt",
)
assert set(crossings.events["altitude"].aux["altitude"]) == {"ab", "ba"}
crossings.events["altitude"].ephemeris()

# %% [markdown]
# ## Apsides and nodes
#
# Find both osculating apsides and ascending nodes:

# %%
orbit_events = tell.propagate(
    tell.sample_orbit("ell1"), [0, 24] * u.hour, propagator="keplerian",
    events={"apsis": True, "node": {"direction": "up"}}, output="pvt",
)
assert set(orbit_events.events["apsis"].aux["apsis"]) == {"perigee", "apogee"}
assert set(orbit_events.events["node"].aux["node"]) == {"sn"}
print(orbit_events.events["apsis"].aux["apsis"], orbit_events.events["node"].aux["node"])

# %% [markdown]
# Apsides are osculating: perturbations move them around on nearly circular
# orbits, which can have more or fewer than two per orbit. Set `"stop": True`
# in either event's options to stop at the first selected event.

# %% [markdown]
# ## Altitude and lifetime
#
# The reentry event stops propagation when the spacecraft comes down to the
# limit. With drag, that is how long the orbit lasts, its *lifetime*. The
# sample orbit `leo3` is a circular orbit at about 220 km, low enough for drag
# to bring it down within days. Ask for a sample every hour for 20 days, with
# the drag of the
# {doc}`Numerical propagation and perturbations <numerical_propagation>`
# tutorial:

# %%
low = tell.sample_orbit("leo3")
drag = tell.dragforce(tell.setgravity(8, 8), "hp")
hours = np.arange(1, 20 * 24 + 1) * u.hour
decay = tell.propagate(
    low, hours, forceenv=drag, propagator="numerical", output="pvt",
    include_init=False,
)
lifetime = decay.final_state.time - decay.initial_state.time
decay.termination_reason, tell.tc(lifetime.to(u.s))

# %% [markdown]
# Propagation stopped at the altitude limit after about six days. The
# result has the samples up to then; the requested times after the stop are
# in `unreached_times`, and the state at the stop itself is `final_state`:

# %%
assert decay.termination_reason == "reentry"
print(f"{len(decay.pvt())} samples reached, {len(decay.unreached_times)} not")
final_altitude = tell.earth_fixed_to_geodetic(
    decay.final_state.transform_to(
        tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)
    )
)["altitude"]
np.testing.assert_allclose(final_altitude.to_value(u.km), 125, atol=0.01)
final_altitude.to(u.km)

# %% [markdown]
# The decay starts slowly and accelerates, because a lower orbit meets
# denser air:

# %%
elements = decay.pvt().kepler().elements
days = (decay.pvt().time - decay.initial_state.time).to_value(u.day)

fig, ax = plt.subplots()
ax.plot(days, elements["altper"].to_value(u.km), label="perigee")
ax.plot(days, elements["altapo"].to_value(u.km), label="apogee")
ax.set_xlabel("Days")
ax.set_ylabel("Altitude (km)")
ax.legend()
plt.show()

# %% [markdown]
# ### Lifetime and the ballistic coefficient
#
# The drag acceleration is proportional to the ballistic coefficient
# $B = C_D A / m$, so the time to decay through the same altitudes is
# inversely proportional to it. With $C_D = 2.2$ instead of the default 1,
# the lifetime should be about 2.2 times shorter:

# %%
heavier_drag = tell.dragforce(tell.setgravity(8, 8), "hp", dragcoef=2.2)
faster = tell.propagate(
    low, hours, forceenv=heavier_drag, propagator="numerical", output="pvt",
    include_init=False,
)
shorter = faster.final_state.time - faster.initial_state.time
ratio = (lifetime / shorter).to(u.dimensionless_unscaled)
print(f"lifetime {tell.tc(shorter.to(u.s))} with C_D = 2.2; ratio {ratio:.2f}")
np.testing.assert_allclose(ratio, 2.2, rtol=0.02)

# %% [markdown]
# Real lifetime predictions are far less certain than this calculation
# suggests. The atmosphere's density varies with solar activity by a factor
# of ten or more, the density models disagree, and the drag coefficient is
# rarely known to better than 10%; the
# {doc}`Sensitivity to force-model parameters <force_model_sensitivity>`
# tutorial shows how fast that uncertainty grows. Predictions are usually
# given as a range, and refined as the spacecraft comes down.
#
# ## In practice
#
# - Crossings, eclipses, maximum elevations and your own conditions are checked at
#   least every 60 seconds, visibility, by eye or not, every 10 seconds, and
#   apsides, nodes and beta angles every 300 seconds.
#   The reentry check adapts to perigee.
#   A state lasting less than the check interval can be missed.
# - The altitude is geodetic, above the force environment's Earth model.
#   Set `"reentry"` to `None` to propagate without a limit; an initial
#   state already below the limit is an error.
# - Events work in every mode, with the Keplerian, Brouwer–Lyddane, DSST
#   and numerical propagators. The altitude limit stops an orbit only if
#   the propagator models what brings it down: two-body motion never
#   decays.
#
# ## Next
#
# - {doc}`Multibody propagation: Artemis II <multibody>`: propagation in the
#   Earth–Moon system.
# - {doc}`Earth-fixed output and ground tracks <ground_tracks>`: where on the
#   Earth the spacecraft is, including during these events.
#
# The [Discrete state and event](https://tellurion.readthedocs.io/en/production/prop.html#event)
# section of the user guide covers events in more detail.
