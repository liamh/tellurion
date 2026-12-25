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
# # Multibody propagation: Artemis II
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/multibody.ipynb)
#
# Between the Earth and the Moon, no single body dominates: a spacecraft
# feels the Earth, the Moon and the Sun all at once. This tutorial follows
# the Orion spacecraft of Artemis II, which flew around the Moon in April
# 2026. It reads Orion's published trajectory from a CCSDS OEM file, looks
# at it from the Moon, propagates it across the lunar flyby with the
# gravity of several bodies, and uses the comparison to find where Orion
# did something gravity doesn't explain. It follows the
# {doc}`Frames and time <frames_time>` and
# {doc}`Numerical propagation and perturbations <numerical_propagation>`
# tutorials.
#
# Run the cells in order. In Colab, use **File → Save a copy in Drive** to
# save changes; elsewhere, install Tellurion using the
# [installation guide](https://tellurion.readthedocs.io/en/production/installation.html),
# with the `oem` extra: `pip install "tellurion[oem]"`.

# %% tags=["remove-cell"]
#@title Install Tellurion in Colab { display-mode: "form" }
import os
import sys
import subprocess

if "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "tellurion[oem]"],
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
from astropy.time import Time

import tellurion as tell

# %% [markdown]
# ## Orion's trajectory
#
# JPL's [Horizons](https://ssd.jpl.nasa.gov/horizons/) system publishes
# Orion's trajectory. {py:func}`~tellurion.horizons` fetches it, with the
# `horizons` extra installed:
#
# ```python
# orion = tell.horizons("-1024", "@399", "2026-04-02T02:00:00",
#                       "2026-04-10T23:50:00", "10m")
# ```
#
# So that this tutorial runs anywhere, even offline, it reads a recording of
# that query instead: every 10 minutes for the whole published span, saved
# as a CCSDS Orbit Ephemeris Message (OEM), the standard file format for
# trajectories. {py:func}`~tellurion.oempvt` reads it as a series of states
# tagged with its frame:

# %%
recording = Path("data/artemis2_orion.oem")
if not recording.exists():  # in Colab, download it from the repository
    recording.parent.mkdir(exist_ok=True)
    urlretrieve(
        "https://raw.githubusercontent.com/liamh/tellurion/production/"
        "docs/source/tutorials/data/artemis2_orion.oem",
        recording,
    )

orion = tell.oempvt(recording)
len(orion), orion.time[[0, -1]].isot, orion.time.scale, orion.frame

# %% [markdown]
# The states are Earth-centred, with ICRF axes (GCRF), and in TDB, the time
# scale Horizons uses. Orion spent its first day in a high Earth orbit, then
# headed for the Moon and swung around it about four days later:

# %%
moon_frame = tell.FrameDescriptor("Moon", "ICRF")
from_moon = tell.transform_pvt(orion, moon_frame)
moon_distance = np.linalg.norm(from_moon.position_vector, axis=1)
earth_distance = np.linalg.norm(orion.position_vector, axis=1)
days = (orion.time - orion.time[0]).to_value(u.day)

fig, ax = plt.subplots()
ax.plot(days, earth_distance.to_value(u.km) / 1000, label="from the Earth")
ax.plot(days, moon_distance.to_value(u.km) / 1000, label="from the Moon")
ax.set_xlabel("Days from 2 April 2026")
ax.set_ylabel("Distance (thousand km)")
ax.legend()
plt.show()

# %% [markdown]
# The Moon-centred states come from {py:func}`~tellurion.transform_pvt`,
# which takes the Moon's position and velocity from the ephemerides Orekit
# uses. Orion's closest approach to the Moon:

# %%
closest = np.argmin(moon_distance)
lunar_radius = 1737.4 * u.km
print(f"{orion.time[closest].isot} TDB: {moon_distance[closest]:.1f} from the"
      f" Moon's centre, {moon_distance[closest] - lunar_radius:.1f} above its surface")
assert 8000 * u.km < moon_distance[closest] < 8500 * u.km

# %% [markdown]
# In the Moon's frame, the flyby is a hyperbola around the Moon:

# %%
near = moon_distance < 60000 * u.km
xyz = from_moon.position_vector[near].to_value(u.km) / 1000
fig, ax = plt.subplots()
ax.plot(xyz[:, 0], xyz[:, 1])
ax.add_patch(plt.Circle((0, 0), lunar_radius.to_value(u.km) / 1000, color="grey"))
ax.set_aspect("equal")
ax.set_xlabel("x (thousand km)")
ax.set_ylabel("y (thousand km)")
ax.set_title("Orion near the Moon, Moon-centred ICRF axes")
plt.show()

# %% [markdown]
# ## Propagating with several bodies
#
# Setting `point_mass_bodies` in a {py:class}`~tellurion.ForceEnvironment`
# selects the multibody propagator: the point-mass gravity of each listed
# body, with their positions from the ephemerides. It integrates in the
# solar system barycentric ICRF frame, which works near the Earth, near the
# Moon and in between; `frame=` asks for the results in another frame.
#
# Start from Orion's published state about five hours before closest
# approach, and propagate for 16 hours, across the flyby, to each of the
# published times:

# %%
start_time = Time("2026-04-06T17:41:09.186", scale="tdb")
start = int(np.argmin(np.abs((orion.time - start_time).to_value(u.s))))
end = start + 16 * 6  # 16 hours of 10-minute steps
gcrf = orion.frame
elapsed = (orion.time[start + 1 : end + 1] - orion.time[start]).to(u.s)
published = orion[start + 1 : end + 1]


def flyby(bodies):
    """Propagate Orion across the flyby with the given bodies' gravity."""
    return tell.propagate(
        orion[start], elapsed, forceenv=tell.ForceEnvironment(point_mass_bodies=bodies),
        frame=gcrf, output="pvt", include_init=False,
    ).pvt()


propagated = flyby(("Sun", "Earth", "Moon"))
error = tell.magdiff(propagated.position_vector, published.position_vector)
hours = elapsed.to_value(u.hour)

fig, ax = plt.subplots()
ax.plot(hours, error.to_value(u.km))
ax.axvline((orion.time[closest] - orion.time[start]).to_value(u.hour), color="grey", ls=":")
ax.set_xlabel("Hours from the start")
ax.set_ylabel("Difference from the published trajectory (km)")
plt.show()

# %%
assert error.max() < 2 * u.km
error[-1].to(u.km)

# %% [markdown]
# Sixteen hours later, after passing 8,000 km from the Moon's centre, the
# propagation is within about a kilometre of the published trajectory. Part
# of the remaining difference comes from bodies left out, as the next
# section shows; the rest from what point masses leave out: the Earth's and
# Moon's shapes, solar radiation pressure, and the small thrusts a crewed
# spacecraft makes.
#
# ### Which bodies?
#
# Leave out the Moon, and the propagation misses the flyby entirely:

# %%
without_moon = flyby(("Sun", "Earth"))
np.linalg.norm(without_moon[-1].position_vector - published[-1].position_vector).to(u.km)

# %% [markdown]
# Leave out the Sun, and the result is just as bad, although the Sun's
# *tidal* effect, the difference between its pull on the spacecraft and on
# the Earth, is small this close to the Earth:

# %%
without_sun = flyby(("Earth", "Moon"))
sunless = np.linalg.norm(without_sun[-1].position_vector - published[-1].position_vector)
assert sunless > 1000 * u.km
sunless.to(u.km)

# %% [markdown]
# The reason is the frame. The propagator integrates in barycentric
# coordinates, in which the Earth moves around the Sun, its motion taken from
# the ephemerides. Without the Sun in the force model, the spacecraft feels
# none of the Sun's pull, about 6 mm/s², while the Earth keeps
# accelerating around the Sun; after 16 hours they have separated by
# $\frac{1}{2} a t^2 \approx 10{,}000$ km. **Always include the Sun.**
#
# The same holds, on a smaller scale, for any body that accelerates the
# Earth noticeably. Jupiter pulls on the Earth with about
# $3 \times 10^{-7}$ m/s², which over 16 hours is about 500 m; including it
# halves the difference from the published trajectory. Venus adds about
# 15 m, and Mars less than a metre:

# %%
differences = {}
for extra in ("Venus", "Mars", "Jupiter"):
    final = flyby(("Sun", "Earth", "Moon", extra))[-1]
    differences[extra] = np.linalg.norm(final.position_vector - published[-1].position_vector)
lines = [f"Sun, Earth and Moon: {error[-1].to(u.km):.3f} from the published trajectory"]
lines += [f"  adding {name:8} {value.to(u.km):.3f}" for name, value in differences.items()]
print("\n".join(lines))
assert differences["Jupiter"] < 0.6 * error[-1]

# %% [markdown]
# ## Finding manoeuvres
#
# Gravity explains Orion's motion only while it coasts. To find where it
# didn't, propagate each published state 10 minutes to the next one and
# compare velocities. Any difference is a change of velocity that gravity
# doesn't account for:

# %%
environment = tell.ForceEnvironment(point_mass_bodies=("Sun", "Earth", "Moon"))
unexplained = []
for k in range(len(orion) - 1):
    step = (orion.time[k + 1] - orion.time[k]).to(u.s)
    next_state = tell.propagate(
        orion[k], step, forceenv=environment, frame=gcrf, output="pvt"
    ).final_state
    unexplained.append(orion[k + 1].velocity_vector - next_state.velocity_vector)
change = u.Quantity(unexplained).to(u.m / u.s)  # one vector per 10-minute step
unexplained = np.linalg.norm(change, axis=1)

fig, ax = plt.subplots()
ax.semilogy(days[1:], unexplained.value, ".", markersize=3)
ax.set_xlabel("Days from 2 April 2026")
ax.set_ylabel("Unexplained velocity change in 10 min (m/s)")
plt.show()

# %%
print(f"median {np.median(unexplained):.2g}")
largest = np.argsort(unexplained)[::-1][:6]
for k in sorted(largest):
    print(f"{orion.time[k].isot}: {unexplained[k]:9.3f}")
assert np.median(unexplained) < 0.01 * u.m / u.s

# %% [markdown]
# Most of the time the unexplained change is a fraction of a millimetre per
# second: Orion is coasting, and point-mass gravity describes it well. The
# exceptions are of three kinds:
#
# - **Burns.** The largest single step, 377 m/s late on 2 April as Orion
#   passed perigee, is most likely the translunar injection that sent it
#   towards the Moon. Smaller single steps, of tenths of a metre per second
#   to a few metres per second, look like trajectory-correction burns.
# - **The Earth's shape.** Near perigee, a few metres per second every 10
#   minutes come from the Earth's oblateness, which point masses leave out;
#   they show as the ramp of values on either side of that burn.
# - **Joins.** Pairs of neighbouring values of the same size but opposite
#   direction, some over a kilometre per second, are not burns: the
#   published trajectory itself jumps there, by up to about 100 km, where
#   separately computed pieces of it meet.
#
# The largest values are such a pair, pointing in opposite directions:

# %%
k = int(np.argmax(unexplained))
pair = change[k : k + 2] if unexplained[k + 1] > unexplained[k - 1] else change[k - 1 : k + 1]
cosine = np.dot(pair[0].value, pair[1].value) / np.prod(np.linalg.norm(pair.value, axis=1))
assert cosine < -0.99
print(f"cosine of the angle between them: {cosine:.6f}")

# %% [markdown]
# The flyby arc above was chosen between such points.

# %% [markdown]
# ## The STM between the Earth and the Moon
#
# The state transition matrix of the
# {doc}`State transition matrix <state_transition_matrix>` tutorial works
# the same way with the multibody propagator. How sensitive is the end of
# the flyby arc to Orion's velocity at the start?

# %%
result = tell.propagate(
    orion[start], elapsed[-1], forceenv=environment, frame=gcrf,
    events={"stm": True}, output="pvt",
)
phi = result.final_derivatives.stm
result.final_derivatives.frame, phi.shape

# %% [markdown]
# Its rows describe the final state and its columns the initial state, both
# in the requested frame, here Earth-centred GCRF, in SI units. A change of
# 1 cm/s along Orion's initial velocity moves its position 16 hours later
# by:

# %%
along = orion[start].velocity_vector / np.linalg.norm(orion[start].velocity_vector)
delta = np.concatenate([[0, 0, 0], 0.01 * along.value])  # m and m/s
predicted = phi @ delta
nudged = tell.pvtcart(
    (orion[start].position_vector, orion[start].velocity_vector + 0.01 * along * u.m / u.s),
    orion.time[start],
    frame=gcrf,
)
actual = (
    tell.propagate(nudged, elapsed[-1], forceenv=environment, frame=gcrf, output="pvt")
    .final_state.position_vector
    - result.final_state.position_vector
).to_value(u.m)
print(f"predicted {np.linalg.norm(predicted[:3]):.1f} m, actual {np.linalg.norm(actual):.1f} m")
np.testing.assert_allclose(predicted[:3], actual, rtol=1e-3, atol=0.1)

# %% [markdown]
# A centimetre per second before the flyby becomes a kilometre after it: the
# Moon's gravity amplifies small errors, which is why the burns above are
# needed, and why they are small when made early.
#
# ## In practice
#
# - Multibody propagation models point masses only: no gravity field,
#   drag or radiation pressure.
# - The initial state needs a frame: states from `oempvt` and `horizons` have
#   one; tag others with `frame=` (see the {doc}`Frames and time <frames_time>`
#   tutorial).
# - Eclipse, altitude and ground-station events work as in the
#   {doc}`Events and lifetime <events_lifetime>` tutorial.
# - {py:class}`~tellurion.MultibodyIntegratorOptions` sets the integrator's
#   tolerances and steps.
#
# ## Next
#
# - {doc}`Earth-fixed output and ground tracks <ground_tracks>`: where on the
#   Earth a spacecraft is.
#
# The [Multibody propagation](https://tellurion.readthedocs.io/en/production/prop.html#multibody)
# section of the user guide covers frames, events and limitations in more
# detail.
