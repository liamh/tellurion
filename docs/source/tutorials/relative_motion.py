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
# # Relative motion
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/relative_motion.ipynb)
#
# For rendezvous, formation flying and close approaches, what matters is
# where one spacecraft is *relative to another*: ahead or behind, above or
# below, to one side. This tutorial expresses one spacecraft's state in a
# frame that moves with another, checks the result against a textbook
# example, converts back, and follows two pairs of spacecraft over several
# orbits. It follows the *Propagation basics* and *Working with results*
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

import tellurion as tell

# %% [markdown]
# ## Two spacecraft
#
# Curtis, *Orbital Mechanics for Engineering Students* (4th edition),
# Example 7.1, gives the states of two spacecraft, A and B, at the same time
# in an Earth-centred inertial frame:

# %%
epoch = tell.abstime("2026-01-01 00:00:00")
a = tell.pvtcart([-266.77, 3865.8, 5426.2, -6.4836, -3.6198, 2.4156], epoch)
b = tell.pvtcart([-5890.71, -2979.8, 1792.2, 0.93583, -5.2403, -5.5009], epoch)

# %% [markdown]
# The difference of their positions says how far apart they are, but not
# whether B is ahead of A, behind, above or below; the inertial axes have
# nothing to do with A's motion.

# %%
b.position_vector - a.position_vector, np.linalg.norm(
    b.position_vector - a.position_vector
)

# %% [markdown]
# ## The LVLH frame
#
# The *local vertical, local horizontal* (LVLH) frame, also called RSW,
# moves with the reference spacecraft, here A. Its origin is A, and its axes
# are:
#
# | Axis | Direction |
# | --- | --- |
# | R (radial) | from the Earth's centre out through A |
# | S (along-track) | in A's orbit plane, perpendicular to R, roughly along A's motion |
# | W (cross-track) | along A's orbital angular momentum, perpendicular to the orbit plane |
#
# {py:func}`~tellurion.lvlh` gives the state of a spacecraft (B) relative to a
# reference (A), in A's LVLH frame. The result is tagged with a
# *local-orbital* frame:

# %%
b_from_a = tell.lvlh(b, a)
b_from_a

# %% [markdown]
# Seen from A, B is about 6,700 km below (towards the Earth), 6,800 km ahead
# and 400 km to the side, opposite A's angular momentum. The velocity is B's
# velocity as seen by an observer riding with A and turning with the frame.
#
# ### Checking against Curtis
#
# Curtis's procedure makes the frame's axes from A's position and velocity,
# expresses B's relative position in them, and removes the frame's rotation
# from the relative velocity. Doing the same here with NumPy gives the same
# relative state:

# %%
r_a, v_a = a.position_vector.value, a.velocity_vector.value
r_b, v_b = b.position_vector.value, b.velocity_vector.value
radial = r_a / np.linalg.norm(r_a)
momentum = np.cross(r_a, v_a)
cross_track = momentum / np.linalg.norm(momentum)
along_track = np.cross(cross_track, radial)
axes = np.array([radial, along_track, cross_track])
frame_rate = momentum / np.linalg.norm(r_a) ** 2  # rad/s, about W
relative_position = axes @ (r_b - r_a)
relative_velocity = axes @ (v_b - v_a - np.cross(frame_rate, r_b - r_a))

np.testing.assert_allclose(
    b_from_a.position_vector.to_value(u.km), relative_position, atol=1e-6
)
np.testing.assert_allclose(
    b_from_a.velocity_vector.to_value(u.km / u.s), relative_velocity, atol=1e-9
)
relative_position, relative_velocity

# %% [markdown]
# Curtis's printed answer, rounded from rounded intermediate values, is
# (−6701.2, 6828.3, −406.26) km and (0.31667, 0.11199, 1.2470) km/s, which
# agrees to the figures shown.

# %%
np.testing.assert_allclose(
    b_from_a.position_vector.to_value(u.km), [-6701.2, 6828.3, -406.26], atol=0.05
)
np.testing.assert_allclose(
    b_from_a.velocity_vector.to_value(u.km / u.s),
    [0.31667, 0.11199, 1.2470],
    atol=5e-4,
)

# %% [markdown]
# ## The NTW frame
#
# The NTW frame also moves with the reference spacecraft and shares the W
# axis, but lines up its second axis with the velocity:
#
# | Axis | Direction |
# | --- | --- |
# | N (normal) | in the orbit plane, perpendicular to the velocity, outward |
# | T (tangential) | along A's velocity |
# | W (cross-track) | along A's orbital angular momentum, as in LVLH |
#
# On a circular orbit the velocity is horizontal and the two frames are the
# same. On an elliptical orbit they differ by a rotation about W through the
# *flight path angle*, the angle of the velocity above the horizontal.
# {py:func}`~tellurion.ntw` works just like `lvlh`:

# %%
b_ntw = tell.ntw(b, a)
b_ntw

# %% [markdown]
# The W components agree, and so do the in-plane distances, which are only
# rotated:

# %%
in_plane_lvlh = np.linalg.norm(b_from_a.position_vector[:2])
in_plane_ntw = np.linalg.norm(b_ntw.position_vector[:2])
np.testing.assert_allclose(
    b_ntw.position_vector[2].to_value(u.km), b_from_a.position_vector[2].to_value(u.km)
)
np.testing.assert_allclose(in_plane_ntw.to_value(u.km), in_plane_lvlh.to_value(u.km))

# %% [markdown]
# The rotation is A's flight path angle, here about 0.9°:

# %%
flight_path_angle = np.arcsin(
    np.dot(r_a, v_a) / (np.linalg.norm(r_a) * np.linalg.norm(v_a))
)
rotation = np.arctan2(
    b_ntw.position_vector[1].value, b_ntw.position_vector[0].value
) - np.arctan2(b_from_a.position_vector[1].value, b_from_a.position_vector[0].value)
np.testing.assert_allclose(rotation, flight_path_angle)
np.degrees(flight_path_angle) * u.deg

# %% [markdown]
# LVLH is the usual frame for rendezvous and formation flying; NTW suits
# effects tied to the direction of motion, such as drag and thrust along the
# velocity.
#
# ## Back to inertial
#
# {py:func}`~tellurion.inv_lvlh` and {py:func}`~tellurion.inv_ntw` reverse
# the transformations: given a relative state and the reference, they give
# the spacecraft's inertial state, tagged with the reference's frame.

# %%
b_again = tell.inv_lvlh(b_from_a, a)
np.testing.assert_allclose(
    b_again.position_vector.to_value(u.km), b.position_vector.to_value(u.km), atol=1e-9
)
np.testing.assert_allclose(
    tell.inv_ntw(b_ntw, a).velocity_vector.to_value(u.km / u.s),
    b.velocity_vector.to_value(u.km / u.s),
    atol=1e-12,
)
b_again

# %% [markdown]
# Each inverse checks that the relative state is in its own frame:

# %%
try:
    tell.inv_ntw(b_from_a, a)
except ValueError as error:
    print(error)

# %% [markdown]
# ## Relative motion over time
#
# The transformations work on series too, with one reference state per
# relative state at the same times. Take the ISS-like sample orbit `leo1` as
# the reference, propagated for three orbits:

# %%
leo = tell.sample_orbit("leo1")
period = leo.elements["period"]
times = np.linspace(0, 3, 3 * 60 + 1)[1:] * period  # 60 steps per orbit
reference = tell.propagate(leo, times, propagator="keplerian", output="pvt").pvt()
period.to(u.min)

# %% [markdown]
# ### A leader and a follower
#
# A second spacecraft on the same orbit, 0.05° of mean anomaly behind,
# follows the first round the orbit and stays at the same place relative to
# it, about 5.9 km behind:

# %%
orbit_elements = {
    name: leo.elements[name] for name in ("sma", "ecc", "inc", "argper", "raan")
}
follower = tell.kepler(
    orbit_elements | {"ma": leo.elements["ma"] - 0.05 * u.deg}, leo.time
)
follower_states = tell.propagate(
    follower, times, propagator="keplerian", output="pvt"
).pvt()
follower_relative = tell.lvlh(follower_states, reference)
start = follower_relative[0].position_vector.to_value(u.km)
np.testing.assert_allclose(
    follower_relative.position_vector.to_value(u.km),
    np.broadcast_to(start, (len(follower_relative), 3)),
    atol=1e-6,
)
follower_relative[0].position_vector, follower_relative[-1].position_vector

# %% [markdown]
# ### A small radial offset
#
# Now place a spacecraft 1 km directly above the reference, with no velocity
# relative to the rotating LVLH frame. The inverse transformation turns that
# relative state into an inertial initial state:

# %%
lvlh_frame = tell.FrameDescriptor(
    "reference spacecraft", "LVLH", tell.FrameKind.LOCAL_ORBITAL
)
above = tell.pvtcart(
    ([1.0, 0.0, 0.0] * u.km, [0.0, 0.0, 0.0] * u.km / u.s), leo.time, frame=lvlh_frame
)
above_initial = tell.inv_lvlh(above, tell.pvt(leo))
above_states = tell.propagate(
    above_initial, times, propagator="keplerian", output="pvt"
).pvt()
above_relative = tell.lvlh(above_states, reference)

# %% [markdown]
# It doesn't stay put. Being higher, it is moving too fast for a circular
# orbit there; its orbit is slightly larger and slower than the reference's,
# so it falls behind. The Clohessy–Wiltshire equations, the linear theory of
# motion near a circular orbit, predict that it drifts back $12\pi$ times its
# radial offset each orbit, about 37.7 km:

# %%
after_one_orbit = above_relative[60].position_vector  # row 0 is the epoch
np.testing.assert_allclose(
    after_one_orbit[1].to_value(u.km), -12 * np.pi * 1.0, rtol=0.002
)
after_one_orbit

# %% [markdown]
# Plotting along-track against radial position shows the loops of the drift:
# the spacecraft rises to about 7 km above the reference and returns, falling
# 37.7 km further behind each orbit.

# %%
fig, ax = plt.subplots()
ax.plot(
    above_relative.position_vector[:, 1].to_value(u.km),
    above_relative.position_vector[:, 0].to_value(u.km),
    label="1 km above",
)
ax.plot(
    follower_relative.position_vector[:, 1].to_value(u.km),
    follower_relative.position_vector[:, 0].to_value(u.km),
    "o",
    label="follower",
)
ax.plot(0, 0, "k+", markersize=12, label="reference")
ax.set_xlabel("Along-track S (km)")
ax.set_ylabel("Radial R (km)")
ax.legend()
plt.show()

# %% [markdown]
# At large separations the loops sink: after three orbits, 113 km behind,
# the spacecraft is back near R = 0 rather than at 1 km. LVLH coordinates are
# straight lines from the reference, but the orbit curves away below the S
# axis, by about $S^2/2a$, or 0.95 km at 113 km for this orbit's semimajor
# axis $a$.

# %%
S = above_relative[-1].position_vector[1]
curvature_drop = (S**2 / (2 * leo.elements["sma"])).to(u.km)
np.testing.assert_allclose(
    above_relative[-1].position_vector[0].to_value(u.km),
    1.0 - curvature_drop.to_value(u.km),
    atol=0.02,
)
S, curvature_drop

# %% [markdown]
# ## Next
#
# - *State transition matrix*: how a small change in the initial state, such
#   as this radial offset, changes later states.
# - *Numerical propagators and perturbations*: the relative effect of drag
#   between two spacecraft, in these frames.
#
# The [relative frames](https://tellurion.readthedocs.io/en/production/posvel.html#relative-frames)
# section of the user guide covers these functions in more detail.
