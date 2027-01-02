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
# # Maneuvers: reaching geostationary orbit and staying there
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/maneuvers.ipynb)
#
# A communications satellite is launched into a low orbit tilted to the
# equator, and has to reach a circular orbit over the equator where it keeps
# pace with the Earth. Then the Sun and the Moon pull it away again. This
# tutorial plans the transfer with formulas, flies it with impulsive burns,
# sees what a real engine changes, compares an electric engine, and holds the
# final orbit for a year. It follows the
# {doc}`Numerical propagation and perturbations <numerical_propagation>` and
# {doc}`Events and lifetime <events_lifetime>` tutorials.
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
import tellurion.teach as teach

# %% [markdown]
# ## Planning the transfer
#
# The parking orbit is circular, with a radius of 6678 km, about 300 km above
# the ground. Its inclination is 28.5°, the latitude of Cape Canaveral, which
# is the lowest that a launch straight east from there can reach. The
# geostationary orbit is circular too, with a radius of 42,164 km.
#
# A *Hohmann transfer* joins two circular orbits in one plane with half an
# ellipse: one burn raises the apogee to the outer orbit, and a second one
# there makes the orbit circular. {py:func}`~tellurion.teach.hohmann` gives
# the two burns and the time between them:

# %%
r1, r2 = 6678 * u.km, 42164 * u.km
tilt = 28.5 * u.deg

plan = teach.hohmann(r1, r2)
print("burns", plan.burns.round(1))
print("total", plan.total.round(1))
print("time ", plan.time.to(u.hour).round(2))

# %% [markdown]
# ### Turning the plane
#
# The orbit must also turn by 28.5° into the plane of the equator. To turn a
# velocity of size $v_a$ by an angle $\Delta i$ and change its size to $v_b$,
# the law of cosines gives
#
# $$\Delta v = \sqrt{v_a^2 + v_b^2 - 2 v_a v_b \cos\Delta i}.$$
#
# {py:func}`~tellurion.teach.plane_change` works that out. The turn costs
# least where the satellite is slowest, at the apogee, and costs less still if
# the second burn does both jobs at once, because the two velocity changes are
# at right angles and add like the sides of a triangle:

# %%
mu = teach.gravity_coefficients(2).meta["mu"]
v1 = np.sqrt(mu / r1).to(u.m / u.s)  # in the parking orbit
v2 = np.sqrt(mu / r2).to(u.m / u.s)  # in the geostationary orbit
v_perigee = v1 + plan.burns[0]  # in the transfer orbit
v_apogee = v2 - plan.burns[1]

low_turn = teach.plane_change(v1, tilt) + plan.total
high_turn = plan.total + teach.plane_change(v2, tilt)
combined = plan.burns[0] + teach.plane_change(v_apogee, tilt, v2)
print("turn in the parking orbit first ", low_turn.round(0))
print("turn in the final orbit         ", high_turn.round(0))
print("turn during the second burn     ", combined.round(0))
assert combined < high_turn < low_turn

# %% [markdown]
# Is it best to leave the whole turn to the second burn? Try each way to share
# it between the two:

# %%
share = np.linspace(0, 8, 801) * u.deg
total = teach.plane_change(v1, share, v_perigee) + teach.plane_change(
    v_apogee, tilt - share, v2
)
best = np.argmin(total)

fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(share, total.to_value(u.km / u.s))
ax.plot(share[best], total[best].to_value(u.km / u.s), "o")
ax.set_xlabel("Turned by the first burn (deg)")
ax.set_ylabel("Total delta-v (km/s)")
plt.show()

saved = total[0] - total[best]
print(f"best: {share[best]:.1f} in the first burn, which saves {saved:.0f}")
assert 2 * u.deg < share[best] < 2.5 * u.deg
assert 20 * u.m / u.s < saved < 30 * u.m / u.s

# %% [markdown]
# A small turn in the first burn is nearly free, since it is almost at right
# angles to a much larger change of speed. The saving is under 1%, so the
# rest of this tutorial leaves the whole turn to the apogee.
#
# ## Flying it
#
# A {py:class}`~tellurion.Maneuver` says when a burn is, `at`, and how it
# changes the velocity, `dv`. Its three components are along the *NTW* axes of
# the orbit: normal to the velocity in the plane of the orbit, along the
# velocity (T), and along the angular momentum (W).
#
# For the second burn, the velocity must go from $v_a$ along T to $v_b$ at an
# angle $\Delta i$ from it, toward W:
#
# $$\Delta\mathbf{v} = \left[\,0,\; v_b\cos\Delta i - v_a,\; v_b\sin\Delta i\,\right].$$
#
# This only works where the two planes cross, which is at the nodes. So the
# first burn is at the ascending node, which puts the apogee half an orbit
# later, at the descending node. There, thrust toward +W lowers the
# inclination.

# %%
epoch = tell.abstime("2025-01-01T00:00:00")
parking = tell.kepler(
    {"sma": r1, "ecc": 0, "inc": tilt,
     "raan": 0 * u.deg, "argper": 0 * u.deg, "ma": 0 * u.deg},
    epoch,
)

raise_apogee = tell.Maneuver(
    at=0 * u.s, dv=[0, 1, 0] * plan.burns[0], isp=320 * u.s,
)
circularize = tell.Maneuver(
    at={"apsis": {"which": "apogee"}},
    dv=u.Quantity([0 * v2, v2 * np.cos(tilt) - v_apogee, v2 * np.sin(tilt)]),
    isp=320 * u.s,
)

# %% [markdown]
# The first burn is at a given time, and the second at an *event*, the first
# apogee after it, so its time doesn't have to be worked out. Give them to
# `propagate`, with point-mass gravity, which the formulas assume, and a
# satellite of 4000 kg:

# %%
result = tell.propagate(
    parking, np.arange(0, 30.01, 0.1) * u.hour, propagator="numerical",
    forceenv=tell.setgravity(0, 0, mass=4000 * u.kg),
    maneuvers=[raise_apogee, circularize], output="pvt",
)
burns = result.events["maneuver"]
burns.ephemeris()["time", "delta-v", "mass before", "mass after"]

# %% [markdown]
# The total is the one planned, and the time between the burns too. The orbit
# at the end is the geostationary one:

# %%
np.testing.assert_allclose(
    burns.aux["delta-v"].sum().to_value(u.m / u.s), combined.value, rtol=1e-6
)
coast = burns.time[1] - burns.time[0]
np.testing.assert_allclose(coast.to_value(u.s), plan.time.to_value(u.s), atol=0.01)


def describe(state):
    elements = state.kepler().elements
    sma, ecc = elements["sma"], elements["ecc"]
    print(f"perigee {(sma * (1 - ecc)).to(u.km):.0f}, "
          f"apogee {(sma * (1 + ecc)).to(u.km):.0f}, "
          f"inclination {elements['inc'].to(u.deg):.2f}")
    return sma.to_value(u.km), float(ecc), elements["inc"].to_value(u.deg)


sma, ecc, inc = describe(result.final_state)
np.testing.assert_allclose([sma, ecc, inc], [r2.value, 0, 0], atol=1e-3)

# %% [markdown]
# The transfer rises out of the plane of the equator, and comes back to it at the
# apogee, where the second burn turns the orbit into it:

# %%
x, y, z = result.pvt().position_vector.to_value(1000 * u.km).T
fig, (top, side) = plt.subplots(
    2, 1, figsize=(5.5, 6.8), sharex=True, height_ratios=[90, 16],
    layout="constrained",
)
for ax, other, name in ((top, y, "y"), (side, z, "z")):
    ax.plot(x, other)
    ax.plot(0, 0, "o", color="0.5", markersize=10)
    ax.set_ylabel(f"{name} (1000 km)")
    ax.set_aspect("equal")
    for burn, label in zip(burns.position_vector, ("burn 1", "burn 2")):
        point = burn.to_value(1000 * u.km)
        ax.plot(point[0], point[1] if name == "y" else point[2], "k.")
        ax.annotate(
            label, (point[0], point[1] if name == "y" else point[2]),
            xytext=(6, 8), textcoords="offset points",
        )
top.set_title("From above the North Pole, and from the side")
side.set_ylim(-4, 12)
side.set_xlabel("x (1000 km)")
plt.show()

# %% [markdown]
# ### The price in propellant
#
# The ideal rocket equation gives the mass left after a burn, $m_0
# e^{-\Delta v/(g_0 I_{sp})}$. With a specific impulse of 320 s, typical of
# chemical engines that can be stored for years, only about a quarter of the
# 4000 kg arrives:

# %%
arrived = burns.aux["mass after"][-1]
used = teach.propellant(combined, 4000 * u.kg, 320 * u.s)
print("arrived", arrived.round(0), "  used", used.to(u.kg).round(0))
np.testing.assert_allclose(arrived.value, 4000 - used.to_value(u.kg), rtol=1e-6)
assert 0.25 < arrived.value / 4000 < 0.27

# %% [markdown]
# That is why the launcher's upper stage usually does the first burn, and
# drops away. The satellite then starts from the transfer orbit, and only the
# apogee burn is its own.
#
# ## A real engine
#
# An impulsive burn is over at once. A satellite's own engine is small, and
# needs time. With thrust $F$ it takes
#
# $$t = \frac{m g_0 I_{sp}}{F}\left(1 - e^{-\Delta v/(g_0 I_{sp})}\right)$$
#
# to deliver $\Delta v$. Give the `thrust`, and the burn lasts that long. Start
# a 3000 kg satellite in the transfer orbit, and find the apogee:

# %%
transfer = tell.kepler(
    {"sma": (r1 + r2) / 2, "ecc": (r2 - r1) / (r1 + r2), "inc": tilt,
     "raan": 0 * u.deg, "argper": 0 * u.deg, "ma": 0 * u.deg},
    epoch,
).pvt()
ISP = 320 * u.s
G0 = 9.80665 * u.m / u.s**2


def point_mass(mass):
    return tell.setgravity(0, 0, mass=mass)


def next_apogee(state):
    found = tell.propagate(
        state, 30 * u.hour, propagator="numerical", output="pvt",
        forceenv=point_mass(3000 * u.kg),
        events={"apsis": {"which": "apogee", "stop": True}},
    )
    assert found.termination_reason == "apsis"
    return found.final_state


def to_geostationary(apogee):
    """The change from this velocity to the circular, equatorial one."""
    along = np.cross([0, 0, 1], apogee.position_vector.value)
    return v2 * along / np.linalg.norm(along) - apogee.velocity_vector


def apogee_burn(state, mass, thrust, fraction=1.0):
    """Do this fraction of the change, centered on the next apogee."""
    apogee = next_apogee(state)
    dv = (fraction * to_geostationary(apogee)).to(u.m / u.s)
    used = teach.propellant(np.linalg.norm(dv), mass, ISP)
    lasts = (used * G0 * ISP / thrust).to(u.s)
    burn = tell.Maneuver(
        at=apogee.time - lasts / 2, dv=dv, frame="inertial", isp=ISP,
        thrust=thrust,
    )
    result = tell.propagate(
        state, [apogee.time + 1 * u.hour + lasts / 2], propagator="numerical",
        forceenv=point_mass(mass), maneuvers=[burn], output="pvt",
    )
    done = result.events["maneuver"].aux
    np.testing.assert_allclose(
        done["duration"][0].to_value(u.s), lasts.value, rtol=1e-6
    )
    return result.final_state, done["mass after"][0], lasts


inclinations = {}
for thrust in [40000, 4000, 400] * u.N:
    state, mass, lasts = apogee_burn(transfer, 3000 * u.kg, thrust)
    print(f"{thrust:.0f} for {lasts.to(u.min):.1f}, {mass:.0f} left")
    inclinations[thrust.value] = describe(state)[2]
assert inclinations[40000] < 0.01 < inclinations[4000] < 0.1 < inclinations[400]

# %% [markdown]
# The burns here have `frame="inertial"`, so the thrust keeps its direction in
# space while the satellite moves around the Earth. Each uses the same
# propellant. But 400 N, the size of a real satellite's apogee engine, needs
# almost three hours. Over that time the satellite is away from the apogee and
# the node, where the burn was meant to be, and it misses the circular orbit by
# thousands of kilometers.
#
# The remedy is to split the burn. Do a third of the change at the first
# apogee, half of what is left at the next one, and the rest at the third:

# %%
state, mass = transfer, 3000 * u.kg
for fraction in (1 / 3, 1 / 2, 1):
    state, mass, lasts = apogee_burn(state, mass, 400 * u.N, fraction)
    print(f"{lasts.to(u.min):.0f}, {mass:.0f} left")
    sma, ecc, inc = describe(state)

# %% [markdown]
# Each burn is aimed from the orbit the one before it really reached, so the
# errors of the early burns are corrected, and the last one, the shortest, is
# the only one whose error stays.

# %%
assert inc < inclinations[400] / 3
print(f"inclination {inc:.2f} deg in three burns, {inclinations[400]:.2f} deg in one")

# %% [markdown]
# ## An electric engine
#
# Electric engines throw their propellant out several times faster, so they
# need much less of it. But their thrust is tiny, and the transfer becomes a
# long spiral. Each turn of it is nearly a circle, whose speed is
# $\sqrt{\mu/r}$, and the delta-v is the difference between the speeds of the
# first and the last circle:
#
# $$\Delta v = \sqrt{\frac{\mu}{r_1}} - \sqrt{\frac{\mu}{r_2}}.$$
#
# That is more than the Hohmann transfer needs, because most of the thrust is
# far from the perigee. Spiral out from a 1500 kg satellite's parking orbit,
# in the plane of the equator, until the semimajor axis is the geostationary
# one. The thrust here is 3 N. Real satellites have a few tenths of a newton,
# and take months; this keeps the run short.

# %%
equatorial = tell.kepler(
    {"sma": r1, "ecc": 0, "inc": 0 * u.deg,
     "raan": 0 * u.deg, "argper": 0 * u.deg, "ma": 0 * u.deg},
    epoch,
)
electric = tell.Maneuver(
    at=0 * u.s, direction=[0, 1, 0], isp=1600 * u.s,
    thrust=[(30 * u.day, [3] * u.N)],
)


def high_enough(state):
    r = np.linalg.norm(state.position_vector)
    v = np.linalg.norm(state.velocity_vector)
    return (1 / (2 / r - v**2 / mu) - r2).to_value(u.km)


spiral = tell.propagate(
    equatorial, np.arange(0, 30 * 24 * 60, 10) * u.min, propagator="numerical",
    forceenv=point_mass(1500 * u.kg), maneuvers=[electric],
    events={"condition": {"arrived": {"when": high_enough, "stop": True,
                                      "check every": 1 * u.hour}}},
    output="pvt",
)
assert spiral.termination_reason == "condition"
spent = spiral.events["maneuver"].aux
print("days         ", spent["duration"][0].to(u.day).round(1))
print("delta-v      ", spent["delta-v"][0].round(0))
print("difference in speeds", (v1 - v2).round(0))
np.testing.assert_allclose(
    spent["delta-v"][0].to_value(u.m / u.s), (v1 - v2).value, rtol=0.01
)

# %%
x, y, _ = spiral.pvt().position_vector.to_value(1000 * u.km).T
fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.plot(x, y, linewidth=0.6)
ax.set_aspect("equal")
ax.set_xlabel("x (1000 km)")
ax.set_ylabel("y (1000 km)")
plt.show()

# %% [markdown]
# It takes more delta-v than a chemical engine on a Hohmann transfer, but far
# less propellant:

# %%
chemical = teach.propellant(plan.total, 1500 * u.kg, ISP).to(u.kg)
ions = (spent["mass before"] - spent["mass after"])[0]
print(f"chemical: {plan.total:.0f}, {chemical:.0f} of 1500 kg")
print(f"electric: {spent['delta-v'][0]:.0f}, {ions:.0f} of 1500 kg")
assert ions < chemical / 2

# %% [markdown]
# A solar-powered engine stops in the Earth's shadow. Add `when="sunlight"` to
# the maneuver for that, as in
# [Low thrust, off and on](https://tellurion.readthedocs.io/en/production/prop.html#low-thrust-off-and-on)
# in the user guide.
#
# ## Staying there
#
# Nothing so far has pulled the satellite off its orbit. Now add the Sun and
# the Moon, and the Earth's gravity field to degree and order 4. Start exactly
# in the plane of the Earth's true equator, which is the `TOD` frame, and
# measure the tilt of the orbit from it:

# %%
true_equator = tell.FrameDescriptor("Earth", "TOD")
inertial = tell.FrameDescriptor("Earth", "EME2000")
geostationary = tell.pvtcart(
    ([42164.17, 0, 0] * u.km, [0, 3.07466, 0] * u.km / u.s), epoch,
    frame=true_equator,
).transform_to(inertial)
real_forces = tell.ForceEnvironment(
    4, 4, third_bodies=("Sun", "Moon"), mass=1700 * u.kg,
)
days = np.arange(0, 366, 3) * u.day


def inclination(states):
    states = states.transform_to(true_equator)
    normal = np.cross(states.position_vector.value, states.velocity_vector.value)
    across = np.linalg.norm(normal[..., :2], axis=-1)
    return np.degrees(np.arctan2(across, normal[..., 2]))


free = tell.propagate(
    geostationary, days, propagator="numerical", forceenv=real_forces,
    output="pvt",
)
drift = inclination(free.pvt())
print(f"after a year: {drift[-1]:.2f} deg")
assert 0.8 < drift[-1] < 1.0

# %% [markdown]
# The Sun and the Moon aren't in the plane of the equator, and turn the orbit
# by almost a degree a year. Seen from the ground, the satellite then moves
# north and south every day, and a fixed antenna loses it.
#
# The cure is a burn worked out from the orbit during the run: give a function
# as `dv`. It gets the state just before the burn, and returns the burn, or
# `None` for no burn. At the ascending node, all of the velocity across the
# equator comes from the tilt, so removing that component flattens the orbit.
# This one does so once the tilt is over 0.05°:

# %%
limit = 0.05 * u.deg


def flatten(state):
    velocity = state.transform_to(true_equator).velocity_vector
    if velocity[2] < np.linalg.norm(velocity) * np.sin(limit):
        return None
    return [0, 0, -1] * velocity[2]


keep = tell.Maneuver(
    at={"node": {"direction": "up"}}, dv=flatten, count=None, isp=300 * u.s,
)
held = tell.propagate(
    geostationary, days, propagator="numerical", forceenv=real_forces,
    maneuvers=[keep], output="pvt",
)

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(days, drift, label="without burns")
ax.plot(days, inclination(held.pvt()), label="with burns")
ax.set_xlabel("Days")
ax.set_ylabel("Inclination to the equator (deg)")
ax.legend()
plt.show()
assert inclination(held.pvt()).max() < 0.06

# %% [markdown]
# Here `count=None` checks at every ascending node to the end of the run, and
# the nodes where the function returned `None` aren't counted as burns.
#
# ### What a year costs
#
# Turning the velocity by a small angle costs the speed times the angle. So a
# year of burns should cost about the speed times the year's drift, however
# the burns divide it up:

# %%
year = held.events["maneuver"]
cost = year.aux["delta-v"].sum()
expected = (v2 * np.radians(drift[-1])).to(u.m / u.s)
print(f"{len(year)} burns, {cost:.1f} in all; speed times drift {expected:.1f}")
np.testing.assert_allclose(cost.value, expected.value, rtol=0.05)

# %% [markdown]
# Every year of service therefore has to be launched as propellant. For a
# satellite with 1700 kg at the start of its life:

# %%
for engine, isp in (("chemical", 300 * u.s), ("electric", 1600 * u.s)):
    fifteen = teach.propellant(15 * cost, 1700 * u.kg, isp).to(u.kg)
    print(f"15 years, {engine}: {fifteen:.0f}")

# %% [markdown]
# This holds only the north-south motion. The Earth's gravity also pushes the
# satellite east or west, which takes smaller burns along the velocity, not
# shown here.
#
# ## In practice
#
# - Plan with the formulas in {py:mod}`tellurion.teach`, then fly the burns in
#   `propagate` with the forces that matter.
# - Turn the plane where the satellite is slowest, together with another burn.
# - Give a burn at an event, `at={"apsis": ...}`, instead of working out its
#   time. A burn with `thrust` needs a time, and its middle belongs where the
#   impulsive burn would be.
# - Split a long burn over several orbits, and aim each from the orbit
#   the last one reached.
# - To hold an orbit, give a function as `dv`, and check at the same point of
#   every orbit.
# - `state.kepler()` gives the inclination to the equator of the year 2000. For
#   geostationary orbits, use the `TOD` frame, as above.
#
# ## Next
#
# - {doc}`Lambert transfer tutorial <lambert1>`: the orbit between two positions in a
#   given time.
# - {doc}`Multibody propagation: Artemis II <multibody>`: finding the burns of
#   a real flight in its trajectory.
#
# The [Maneuvers](https://tellurion.readthedocs.io/en/production/prop.html#maneuvers)
# section of the user guide covers every option, with thrust profiles and
# stationkeeping against drag.
