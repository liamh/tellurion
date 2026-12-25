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
# # Pair separation
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/pair_separation.ipynb)
#
# Spacecraft are often released in pairs: two small satellites from one
# deployer, or a payload and the upper stage that carried it. How quickly
# do they drift apart, and which way? This application answers that for
# the two things that separate them: the small push of the release, and the
# different drag on two objects of different shape. It brings together the
# {doc}`Relative motion <relative_motion>`,
# {doc}`Numerical propagation and perturbations <numerical_propagation>`
# and {doc}`Events and lifetime <events_lifetime>` tutorials.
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

import tellurion as tell

# %% [markdown]
# ## The release push
#
# A deployer pushes a satellite away at a fraction of a meter per second.
# Take the sample orbit `leo2`, 540 km up, and give one of a pair a push of
# 0.5 m/s straight ahead, along its velocity. The push is easiest to write
# as a relative state in the LVLH frame of the other satellite, which
# `inv_lvlh` turns into an inertial state:

# %%
leo = tell.sample_orbit("leo2")
release = tell.pvt(leo)
lvlh_frame = tell.FrameDescriptor("reference spacecraft", "LVLH", tell.FrameKind.LOCAL_ORBITAL)


def pushed(state, along_track):
    """The state after a push along the velocity, in the LVLH frame of `state`."""
    push = tell.pvtcart(
        ([0, 0, 0] * u.km, [0, along_track.to_value(u.km / u.s), 0] * u.km / u.s),
        state.time,
        frame=lvlh_frame,
    )
    return tell.inv_lvlh(push, state)


push = 0.5 * u.m / u.s
period = leo.elements["period"]
times = np.linspace(0, 5, 5 * 60 + 1)[1:] * period  # five orbits
gravity = tell.setgravity(8, 8)

stays = tell.propagate(release, times, propagator="numerical", forceenv=gravity, output="pvt")
moves = tell.propagate(
    pushed(release, push), times, propagator="numerical", forceenv=gravity, output="pvt"
)
relative = tell.lvlh(moves.pvt(), stays.pvt()).position_vector.to(u.km)

fig, ax = plt.subplots()
ax.plot(relative[:, 1], relative[:, 0])
ax.plot(0, 0, "ko")
ax.set_xlabel("Along-track (km)")
ax.set_ylabel("Radial (km)")
ax.set_title("The pushed satellite, relative to the other, for five orbits")
plt.show()

# %% [markdown]
# Pushed forward, the satellite ends up *behind*. The push raises its orbit, a
# higher orbit is slower, and each orbit it loops up and falls further back.
# The Clohessy-Wiltshire equations of the
# {doc}`Relative motion <relative_motion>` tutorial give the motion after an
# along-track push $\Delta v$ as
#
# $$
# x = \frac{2\Delta v}{n}(1 - \cos nt), \qquad
# y = \frac{4\Delta v}{n}\sin nt - 3\,\Delta v\,t,
# $$
#
# radially and along-track, with $n$ the mean motion. After a whole number
# of orbits the satellite is back at the other's altitude and
# $3\,\Delta v\,t$ behind:

# %%
n = ((tell.DEFAULT_EARTH_MU / leo.elements["sma"] ** 3) ** 0.5).to(1 / u.s)
seconds = times.to(u.s)
along_predicted = (4 * push / n * np.sin(n * seconds * u.rad) - 3 * push * seconds).to(u.km)
radial_predicted = (2 * push / n * (1 - np.cos(n * seconds * u.rad))).to(u.km)

after = relative[1:]  # row 0 is the release
for orbits in (1, 5):
    k = 60 * orbits - 1
    print(f"after {orbits} orbit(s): {after[k, 1]:.2f} along-track,"
          f" predicted {along_predicted[k]:.2f}")
print(f"highest above: {after[:, 0].max():.3f}, predicted {radial_predicted.max():.3f}")
np.testing.assert_allclose(after[:, 1].value, along_predicted.value, rtol=0.01, atol=0.02)

# %% [markdown]
# The Earth's gravity field changes this by well under 1% over five orbits;
# for planning a release, the formula is enough.
#
# ### Sizing the push
#
# The formula answers the design question: what push separates the pair by
# 100 km in a day? $\Delta v = d / 3t$:

# %%
target, day = 100 * u.km, 1 * u.day
needed = (target / (3 * day)).to(u.m / u.s)
one_day = [1] * u.day
reference_day = tell.propagate(
    release, one_day, propagator="numerical", forceenv=gravity, output="pvt", include_init=False
)
pushed_day = tell.propagate(
    pushed(release, needed), one_day, propagator="numerical", forceenv=gravity, output="pvt",
    include_init=False,
)
apart = np.linalg.norm(pushed_day.final_state.position_vector - reference_day.final_state.position_vector)
print(f"a push of {needed:.3f} gives {apart.to(u.km):.1f} after a day")
np.testing.assert_allclose(apart.to_value(u.km), 100, rtol=0.02)

# %% [markdown]
# ## Differential drag
#
# Now release the pair with no push, but make them different: the same mass,
# 100 kg, and drag coefficient, 2.2, but one with twice the frontal area of the
# other. As in the
# {doc}`Numerical propagation and perturbations <numerical_propagation>`
# tutorial, `setgravity` takes the mass and `dragforce` the area and drag
# coefficient, so each object has its own force environment:

# %%
def drag_on(area):
    """Gravity and drag for a 100 kg object with this frontal area."""
    return tell.dragforce(
        tell.setgravity(8, 8, 100.0), "hp", dragcoef=2.2, dragarea=area.to_value(u.m**2)
    )


days = np.linspace(0, 10, 241)[1:] * u.day  # hourly for ten days
small = tell.propagate(release, days, propagator="numerical", forceenv=drag_on(1 * u.m**2), output="pvt")
large = tell.propagate(release, days, propagator="numerical", forceenv=drag_on(2 * u.m**2), output="pvt")
drift = tell.lvlh(large.pvt(), small.pvt()).position_vector.to(u.km)[1:]

elapsed = days.to_value(u.day)
quadratic = np.polyfit(elapsed, drift[:, 1].value, 2)
fig, ax = plt.subplots()
ax.plot(elapsed, drift[:, 1], label="propagated")
ax.plot(elapsed, np.polyval([quadratic[0], 0, 0], elapsed), "--", label="$c\\,t^2$")
ax.set_xlabel("Days")
ax.set_ylabel("Larger object's lead (km)")
ax.legend()
plt.show()

# %%
at_5, at_10 = drift[119, 1], drift[239, 1]
print(f"lead after 5 days {at_5:.1f}, after 10 days {at_10:.1f}; ratio {at_10 / at_5:.2f}")
assert at_5 > 0 * u.km  # the object with more drag goes ahead
assert 3.6 < at_10 / at_5 < 4.4  # twice the time, four times the lead

# %% [markdown]
# The object with *more* drag goes ahead, by the same paradox as the push:
# drag lowers its orbit, and a lower orbit is faster. A steady difference in
# drag lowers it at a steady rate, so its speed advantage grows in
# proportion to time and the lead in proportion to the square of time:
# twice as long, four times as far. A push's drift grows only in proportion
# to time, so given long enough, a difference in drag overtakes any push.
#
# Differential drag is predictable enough that constellations use it on
# purpose, changing the attitude of satellites to space them out without
# fuel. It is also uncertain, since it depends on the atmosphere's
# density, so a real prediction needs the density's uncertainty too.

# %% [markdown]
# ## Down to reentry
#
# Released low, at 220 km in the sample orbit `leo3`, a payload with 1 m² and
# its spent stage with 4 m² come down within days. Propagation stops at the
# altitude limit, 125 km by default, as in the
# {doc}`Events and lifetime <events_lifetime>` tutorial:

# %%
low = tell.pvt(tell.sample_orbit("leo3"))
hours = np.arange(1, 20 * 24 + 1) * u.hour
lifetimes, decays = {}, {}
for name, area in (("payload", 1 * u.m**2), ("stage", 4 * u.m**2)):
    decays[name] = tell.propagate(
        low, hours, forceenv=drag_on(area), propagator="numerical", output="pvt",
        include_init=False,
    )
    assert decays[name].termination_reason == "altitude"
    lifetimes[name] = (decays[name].final_state.time - low.time).to(u.hour)
    print(f"{name}: reaches 125 km after {lifetimes[name]:.1f}")

ratio = lifetimes["payload"] / lifetimes["stage"]
print(f"lifetime ratio {ratio:.2f}, for four times the area")
assert 3.5 < ratio < 4.5

# %% [markdown]
# The lifetimes are in nearly the ratio of the ballistic coefficients
# $C_D A / m$, as the {doc}`Events and lifetime <events_lifetime>` tutorial
# found. When the stage comes down, the payload is far away:

# %%
stage_end = decays["stage"].final_state
payload_then = tell.propagate(
    low, stage_end.time, forceenv=drag_on(1 * u.m**2), propagator="numerical", output="pvt",
    include_init=False,
).final_state
distance = np.linalg.norm(stage_end.position_vector - payload_then.position_vector).to(u.km)
assert distance > 1000 * u.km
distance

# %% [markdown]
# ## In practice
#
# - Give each object its own force environment, with its own mass, area
#   and drag coefficient.
# - `inv_lvlh` writes a push in the other spacecraft's frame; `lvlh` gives
#   the separation in the same frame.
# - For a push, the Clohessy-Wiltshire drift $3\,\Delta v\,t$ is a good
#   first estimate; for drag, propagate, since the density varies.
#
# ## Next
#
# The [relative frames](https://tellurion.readthedocs.io/en/production/posvel.html#relative-frames)
# and [Force Environments](https://tellurion.readthedocs.io/en/production/prop.html#force-environments)
# sections of the user guide cover the functions used here.
