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
# For rendezvous, formation flying and close approaches, what matters is where
# one spacecraft is *relative to another*: ahead or behind, above or below, to
# one side. This tutorial expresses one spacecraft's state in a frame that
# moves with another, checks the result against a textbook example, converts
# back, and follows two pairs of spacecraft over several orbits. It follows the
# {doc}`Propagation basics <propagation_basics>` and
# {doc}`Working with results <working_with_results>` tutorials.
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
# ## The closest approach
#
# Curtis's Example 7.2 follows spacecraft A and B of Example 7.1 for 60 of
# A's orbits, and finds how close B comes to A. It starts from the orbital
# elements the example gives for each spacecraft: the specific angular
# momentum $h$, eccentricity, inclination, right ascension of the node,
# argument of perigee and true anomaly. The semimajor axis is
# $a = h^2 / \mu (1 - e^2)$.

# %%
mu = tell.DEFAULT_EARTH_MU.to(u.km**3 / u.s**2)
curtis_elements = {
    "A": (52059, 0.025724, 60, 40, 30, 40),
    "B": (52362, 0.0072696, 50, 40, 120, 40),
}


def from_curtis(h, ecc, inc, raan, argper, ta):
    """A Keplerian element set from Curtis's elements, at the epoch."""
    h = h * u.km**2 / u.s
    return tell.kepler(
        {
            "sma": (h**2 / mu / (1 - ecc**2)).to(u.km),
            "ecc": ecc,
            "inc": inc * u.deg,
            "argper": argper * u.deg,
            "raan": raan * u.deg,
            "ta": ta * u.deg,
        },
        epoch,
    )


orbit_a = from_curtis(*curtis_elements["A"])
orbit_b = from_curtis(*curtis_elements["B"])
period_a = orbit_a.elements["period"]
period_a.to(u.s)

# %% [markdown]
# These elements give the state vectors of Example 7.1 to within a unit in
# the last figure the book prints:

# %%
np.testing.assert_allclose(
    tell.pvt(orbit_a).position_vector.to_value(u.km),
    a.position_vector.to_value(u.km),
    atol=0.05,
)
np.testing.assert_allclose(
    tell.pvt(orbit_b).velocity_vector.to_value(u.km / u.s),
    b.velocity_vector.to_value(u.km / u.s),
    atol=1e-4,
)

# %% [markdown]
# Ephemeris mode suits this search: propagate each spacecraft once over the
# whole span, find the closest one-minute sample, then look again around it
# at a tenth of a second, without propagating again.

# %%
span = 60 * period_a
trajectory_a = tell.propagate(
    orbit_a, span, propagator="keplerian", mode="ephemeris", output="pvt"
).trajectory
trajectory_b = tell.propagate(
    orbit_b, span, propagator="keplerian", mode="ephemeris", output="pvt"
).trajectory


def b_relative_to_a(times):
    """B's state in A's LVLH frame at the given times."""
    return tell.lvlh(trajectory_b.at(times).states, trajectory_a.at(times).states)


minutes = tell.abstime(np.arange(0, span.to_value(u.min)) * u.min, epoch)
coarse = b_relative_to_a(minutes)
coarse_distance = np.linalg.norm(coarse.position_vector, axis=-1)
nearest_minute = minutes[np.argmin(coarse_distance)]

fine_times = tell.abstime(np.linspace(-1, 1, 1201) * u.min, nearest_minute)
fine = b_relative_to_a(fine_times)
fine_distance = np.linalg.norm(fine.position_vector, axis=-1)
closest = np.argmin(fine_distance)
closest_distance = fine_distance[closest]
closest_time = (fine_times[closest] - epoch).to(u.hour)
closest_distance, closest_time

# %% [markdown]
# Seen from A, B loops round it in a path about 14,000 km across, as the book
# describes; B's orbit is slightly larger, so the loops slowly shift.

# %%
fig, ax = plt.subplots()
ax.plot(
    coarse.position_vector[:, 1].to_value(u.km),
    coarse.position_vector[:, 0].to_value(u.km),
    linewidth=0.5,
)
ax.plot(0, 0, "k+", markersize=12, label="A")
ax.set_xlabel("Along-track S (km)")
ax.set_ylabel("Radial R (km)")
ax.set_aspect("equal")
ax.legend()
plt.show()

# %% [markdown]
# B comes within about 110 km of A, 23.74 hours after the start. That isn't
# what the book prints: it gives a closest approach of 105.5 km at
# 25.75 hours. To check Tellurion's answer independently of Tellurion and
# Orekit, here is the same calculation with NumPy alone, solving Kepler's
# equation for each spacecraft every second:

# %%
def numpy_positions(h, ecc, inc, raan, argper, ta, seconds):
    """Two-body positions (km) from Curtis's elements, by Kepler's equation."""
    mu_value = mu.value
    inc, raan, argper, ta = np.radians([inc, raan, argper, ta])
    sma = h**2 / mu_value / (1 - ecc**2)
    ecc_anomaly = 2 * np.arctan(np.sqrt((1 - ecc) / (1 + ecc)) * np.tan(ta / 2))
    mean_anomaly = ecc_anomaly - ecc * np.sin(ecc_anomaly)
    mean_anomaly = mean_anomaly + np.sqrt(mu_value / sma**3) * seconds
    ecc_anomaly = mean_anomaly.copy()
    for _ in range(20):  # Newton's method
        ecc_anomaly -= (ecc_anomaly - ecc * np.sin(ecc_anomaly) - mean_anomaly) / (
            1 - ecc * np.cos(ecc_anomaly)
        )
    p_axis = sma * (np.cos(ecc_anomaly) - ecc)  # perifocal coordinates
    q_axis = sma * np.sqrt(1 - ecc**2) * np.sin(ecc_anomaly)
    cos_o, sin_o = np.cos(raan), np.sin(raan)
    cos_w, sin_w = np.cos(argper), np.sin(argper)
    cos_i, sin_i = np.cos(inc), np.sin(inc)
    perigee = [
        cos_o * cos_w - sin_o * sin_w * cos_i,
        sin_o * cos_w + cos_o * sin_w * cos_i,
        sin_w * sin_i,
    ]
    semi_latus = [
        -cos_o * sin_w - sin_o * cos_w * cos_i,
        -sin_o * sin_w + cos_o * cos_w * cos_i,
        cos_w * sin_i,
    ]
    return np.outer(p_axis, perigee) + np.outer(q_axis, semi_latus)


seconds = np.arange(0, span.to_value(u.s))
separation = np.linalg.norm(
    numpy_positions(*curtis_elements["B"], seconds)
    - numpy_positions(*curtis_elements["A"], seconds),
    axis=-1,
)
numpy_closest = np.argmin(separation)
np.testing.assert_allclose(closest_distance.to_value(u.km), separation[numpy_closest], atol=0.01)
np.testing.assert_allclose(
    closest_time.to_value(u.s), seconds[numpy_closest], atol=1.0
)
separation[numpy_closest] * u.km, (seconds[numpy_closest] * u.s).to(u.hour)

# %% [markdown]
# The two agree to within 10 m and a second. At 25.75 hours the spacecraft
# are more than 1,000 km apart, and no time in the 60 orbits brings them
# within 105.5 km; sampling at coarser steps, as a plotting loop does, can
# only miss the true minimum and give a larger distance, never a smaller one.
# So the book's figure doesn't follow from exact two-body motion of these
# orbits. Using Curtis's value of $\mu$, 398,600 km³/s², instead of Orekit's
# changes the answer by only 0.02 km.

# %%
at_book_time = np.argmin(np.abs(seconds - 25.75 * 3600))
assert separation[at_book_time] > 1000
assert separation.min() > 105.5

# %% [markdown]
# ## Next
#
# - {doc}`State transition matrix <state_transition_matrix>`: how a small
#   change in the initial state, such as this radial offset, changes later
#   states.
# - {doc}`Numerical propagation and perturbations <numerical_propagation>`: the
#   relative effect of drag between two spacecraft, in these frames.
# - *Events and lifetime*: events such as closest approaches, found during
#   propagation rather than by searching samples afterwards.
#
# The [relative frames](https://tellurion.readthedocs.io/en/production/posvel.html#relative-frames)
# section of the user guide covers these functions in more detail.
