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
# # Sensitivity to force-model parameters
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/force_model_sensitivity.ipynb)
#
# The {doc}`State transition matrix <state_transition_matrix>` tutorial
# found how a small change in the initial state changes later states, for
# two-body motion. With the forces of the
# {doc}`Numerical propagation and perturbations <numerical_propagation>`
# tutorial, two things change: the STM itself, and a new question, how
# sensitive the trajectory is to the force model's own parameters, such as
# the drag coefficient. This tutorial looks at both, checks each against a
# perturbed propagation, and combines them to carry an uncertain drag
# coefficient forward.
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
#
# As in the {doc}`State transition matrix <state_transition_matrix>` tutorial,
# STMs are easiest to read in the LVLH frame of the reference trajectory:
# radial R, along-track S and cross-track W. `lvlh_matrix` gives the 6 × 6
# matrix $T(t)$ from inertial offsets to LVLH relative states, so that
# $\Phi_\text{LVLH} = T(t)\,\Phi\,T(t_0)^{-1}$.

# %%
import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np

import tellurion as tell


def lvlh_matrix(reference):
    """The 6 × 6 matrix from inertial offsets to LVLH relative states (SI)."""
    columns = []
    for k in range(6):
        offset = np.zeros(6)
        offset[k] = 1.0
        moved = tell.pvtcart(
            (
                reference.position_vector + offset[:3] * u.m,
                reference.velocity_vector + offset[3:] * u.m / u.s,
            ),
            reference.time,
            frame=reference.frame,
        )
        relative = tell.lvlh(moved, reference, tell.siunits)
        columns.append(
            np.concatenate(
                [
                    relative.position_vector.to_value(u.m),
                    relative.velocity_vector.to_value(u.m / u.s),
                ]
            )
        )
    return np.array(columns).T


leo = tell.sample_orbit("leo1")
initial = tell.pvt(leo)
T0_inverse = np.linalg.inv(lvlh_matrix(initial))

# %% [markdown]
# ## The STM with J2
#
# Request the STM from a numerical propagation with $J_2$ just as from a
# two-body one, with `events={"stm": True}`. Here are both for one day of
# the ISS-like sample orbit `leo1`, in LVLH coordinates:

# %%
def stm_lvlh(span, **options):
    """The LVLH STM of leo1 after span, for the given propagation options."""
    result = tell.propagate(leo, span, events={"stm": True}, output="pvt", **options)
    return lvlh_matrix(result.final_state) @ result.final_derivatives.stm @ T0_inverse


two_body = stm_lvlh(1 * u.day, propagator="keplerian")
j2 = stm_lvlh(1 * u.day, propagator="numerical", forceenv=tell.setgravity(2, 0))
np.set_printoptions(precision=3, suppress=True, linewidth=100)
j2 - two_body

# %% [markdown]
# The differences look large, but the entries themselves reach 260,000 m
# per m/s after a day: relative to them, most change little, since $J_2$ is
# a small force. The one to notice is
# in row 3, column 1, the cross-track position per meter of initial radial
# offset. In two-body motion, and in the Clohessy–Wiltshire solution,
# in-plane offsets never cause cross-track motion; with $J_2$ they do:

# %%
print(f"two-body: {two_body[2, 0]:.4f}, J2: {j2[2, 0]:.4f}")
assert abs(two_body[2, 0]) < 1e-6
assert abs(j2[2, 0]) > 0.1

# %% [markdown]
# The reason is the node regression of the
# {doc}`Numerical propagation and perturbations <numerical_propagation>`
# tutorial. Its rate, $\dot\Omega = -\frac{3}{2} n J_2 (R/p)^2 \cos i$, varies
# with the orbit's size as $a^{-7/2}$. A spacecraft starting 1 m higher has a
# semimajor axis 2 m larger, so its plane turns slightly more slowly, and the
# two planes drift apart. The cross-track offset oscillates once an orbit, with
# an amplitude that grows by about $a \sin i \,\Delta\dot\Omega\, t$:

# %%
three_days = np.arange(0, 3 * 1440 + 1, 10) * u.min
trajectory = tell.propagate(
    leo, three_days, forceenv=tell.setgravity(2, 0), propagator="numerical",
    events={"stm": True}, output="pvt",
)
cross_from_radial = np.array(
    [
        (lvlh_matrix(state) @ stm @ T0_inverse)[2, 0]
        for state, stm in zip(trajectory.pvt(), trajectory.derivatives.stm, strict=True)
    ]
)

R, J2 = 6378.1363 * u.km, 1.0826e-3
a, i = leo.elements["sma"], leo.elements["inc"]
n = ((tell.DEFAULT_EARTH_MU / a**3) ** 0.5).to(1 / u.s) * u.rad
node_rate = -1.5 * n * J2 * (R / a) ** 2 * np.cos(i)
node_rate_change = (-3.5 * node_rate / a * 2).to(u.rad / u.s / u.m)  # per meter radial
amplitude = (a * np.sin(i) * np.abs(node_rate_change) * three_days).to(
    u.dimensionless_unscaled, u.dimensionless_angles()
)

fig, ax = plt.subplots()
days = three_days.to_value(u.day)
ax.plot(days, cross_from_radial, label="STM: cross-track per meter radial")
ax.plot(days, amplitude, "k--", label=r"$a \sin i\, \Delta\dot\Omega\, t$")
ax.plot(days, -amplitude, "k--")
ax.set_xlabel("Days")
ax.set_ylabel("m per m")
ax.legend()
plt.show()

# %% [markdown]
# The formula accounts for most of the growth; the rest is $J_2$'s
# short-period motion, which the formula leaves out:

# %%
last_day = days > 2
growth = np.abs(cross_from_radial[last_day]).max() / amplitude[-1]
assert 1.0 < growth < 1.2
print(f"largest amplitude on day 3 / formula: {growth:.2f}")

# %% [markdown]
# To check the node-rate argument directly, propagate a spacecraft starting
# 1 km higher, and fit the difference in node between the two:

# %%
up = initial.position_vector / np.linalg.norm(initial.position_vector)
higher = tell.pvtcart(
    (initial.position_vector + 1 * u.km * up, initial.velocity_vector),
    initial.time,
    frame=initial.frame,
)
nodes = {}
for name, start in (("reference", initial), ("higher", higher)):
    states = tell.propagate(
        start, three_days, forceenv=tell.setgravity(2, 0), propagator="numerical",
        output="pvt",
    ).pvt()
    nodes[name] = np.unwrap(states.kepler().elements["raan"].to_value(u.rad))
fitted = np.polyfit(three_days.to_value(u.s), nodes["higher"] - nodes["reference"], 1)[0]
predicted = (node_rate_change * 1 * u.km).to_value(u.rad / u.s)
print(f"node rate change: fitted {fitted:.4e}, predicted {predicted:.4e} rad/s")
np.testing.assert_allclose(fitted, predicted, rtol=0.01)

# %% [markdown]
# ## Requesting a parameter Jacobian
#
# A *parameter Jacobian* is the derivative of the state with respect to a
# force-model parameter, $\partial x(t) / \partial p$: one column for each
# parameter. Select the parameters by giving `dragforce` a value and `True`
# instead of a value. Here are the drag coefficient $C_D = 2.2$ and the area
# $A = 0.5$ m², for the default 100 kg, so a ballistic coefficient of
# $C_D A / m = 0.011$ m²/kg, propagated for three days in ephemeris mode:

# %%
drag = tell.dragforce(
    tell.setgravity(8, 8), "hp", dragcoef=[2.2, True], dragarea=[0.5, True]
)
result = tell.propagate(
    leo, 3 * u.day, forceenv=drag, propagator="numerical", events={"stm": True},
    mode="ephemeris", output="pvt",
)
final = result.final_derivatives
final.parameter_names, final.parameter_jacobian.shape

# %% [markdown]
# Each column has the units of the state, meters and meters per second,
# divided by the parameter's: per unit of $C_D$, and per m² of area. The STM
# isn't needed for a parameter Jacobian, but this tutorial uses both.
#
# In LVLH coordinates, $T(t)$ times a column gives the radial, along-track
# and cross-track change. Raising $C_D$ by 1 puts the spacecraft over 100 km
# *ahead* after three days, the drag paradox again:

# %%
jacobian_lvlh = lvlh_matrix(result.final_state) @ final.parameter_jacobian
jacobian_lvlh[:3, 0] * u.m

# %% [markdown]
# Drag depends on $C_D$ and $A$ only through their product, so the two
# columns carry the same information: a fractional change in either has the
# same effect, $C_D\, \partial x / \partial C_D = A\, \partial x / \partial A$.

# %%
np.testing.assert_allclose(
    2.2 * final.parameter_jacobian[:, 0], 0.5 * final.parameter_jacobian[:, 1],
    rtol=1e-6,
)

# %% [markdown]
# ## Checking the prediction
#
# As with the STM, check the Jacobian against propagations with the
# parameter changed: $\Delta x \approx (\partial x / \partial C_D)\,\Delta
# C_D$, with an error that grows as $\Delta C_D^2$.

# %%
errors, lines = [], []
for change in (0.01, 0.1, 1.0):
    changed = tell.dragforce(tell.setgravity(8, 8), "hp", dragcoef=2.2 + change, dragarea=0.5)
    moved = tell.propagate(
        leo, 3 * u.day, forceenv=changed, propagator="numerical", output="pvt"
    ).final_state
    actual = (moved.position_vector - result.final_state.position_vector).to_value(u.m)
    predicted = final.parameter_jacobian[:3, 0] * change
    errors.append(np.linalg.norm(actual - predicted))
    lines.append(
        f"ΔC_D = {change:4}: moved {np.linalg.norm(actual) / 1000:8.2f} km,"
        f" prediction error {errors[-1]:9.3f} m"
    )
print("\n".join(lines))

np.testing.assert_allclose(np.diff(np.log10(errors)), 2, atol=0.05)

# %% [markdown]
# A change of 0.01 in $C_D$, under half a percent, moves the spacecraft over
# a kilometer in three days, and the Jacobian predicts it to about 10 cm.

# %% [markdown]
# ## Carrying an uncertain drag coefficient forward
#
# The drag coefficient is rarely known to better than 10%, and the
# atmosphere's density, which the coefficient multiplies, is just as
# uncertain. Treat $C_D$ as a seventh component of the state, with an
# *augmented* STM:
#
# $$\Phi_\text{aug} = \begin{bmatrix} \Phi & \partial x/\partial C_D \\ 0 & 1
# \end{bmatrix}, \qquad P(t) = \Phi_\text{aug}\, P_0\, \Phi_\text{aug}^\mathsf{T}.$$
#
# Start with the state known to 10 m and 1 mm/s in each LVLH direction, as a
# good orbit determination might give, and $C_D$ to 10%, and carry each part
# forward separately, every half hour:

# %%
sigma_state = np.array([10, 10, 10, 0.001, 0.001, 0.001])  # m and m/s
sigma_cd = 0.1 * 2.2

half_hours = np.arange(0, 3 * 48 + 1) * 30 * u.min
sample = result.trajectory.at(half_hours)
from_state, from_drag = [], []
for state, stm, jacobian in zip(
    sample.states, sample.derivatives.stm, sample.derivatives.parameter_jacobian,
    strict=True,
):
    T = lvlh_matrix(state)
    phi = T @ stm @ T0_inverse
    from_state.append(np.sqrt(np.diag(phi @ np.diag(sigma_state**2) @ phi.T)))
    from_drag.append(np.abs(T @ jacobian[:, 0]) * sigma_cd)
from_state, from_drag = np.array(from_state), np.array(from_drag)

fig, ax = plt.subplots()
hours = half_hours.to_value(u.day)
ax.semilogy(hours[1:], from_state[1:, 1] / 1000, label="from the initial state")
ax.semilogy(hours[1:], from_drag[1:, 1] / 1000, label=r"from $C_D$ (10%)")
ax.set_xlabel("Days")
ax.set_ylabel("Along-track standard deviation (km)")
ax.legend()
plt.show()

# %% [markdown]
# Both grow along-track, but the initial-state part grows in proportion to
# time, mostly because an uncertain radial position means an uncertain
# period, and the drag part with its square. From the first day to the
# third, one triples and the other grows ninefold, so drag eventually
# dominates whatever the initial uncertainty:

# %%
one_day = 48  # samples are half an hour apart
state_growth = from_state[-1, 1] / from_state[one_day, 1]
drag_growth = from_drag[-1, 1] / from_drag[one_day, 1]
np.testing.assert_allclose(state_growth, 3, rtol=0.05)
np.testing.assert_allclose(drag_growth, 9, rtol=0.05)
crossover = hours[np.argmax(from_drag[1:, 1] > from_state[1:, 1]) + 1]
print(f"from day 1 to day 3: ×{state_growth:.2f} from the state, ×{drag_growth:.2f} from C_D")
print(f"drag dominates after {crossover:.1f} days")
print(f"after three days: {from_state[-1, 1] / 1000:.1f} km from the state,"
      f" {from_drag[-1, 1] / 1000:.1f} km from C_D")

# %% [markdown]
# This is why low orbits need frequent tracking, and why orbit determination
# often estimates the drag coefficient along with the state: the column
# $\partial x / \partial C_D$ is what lets it do so.
#
# ## In practice
#
# Parameter Jacobians are available for the drag coefficient and area with
# the numerical propagator, in every mode, with or without the STM. In
# callback mode, each call's `derivatives` holds them too. As with the STM,
# they are for osculating states, and at an altitude stop they don't include
# the sensitivity of the stop time.
#
# ## Next
#
# - {doc}`Events and lifetime <events_lifetime>`: stopping when drag brings the
#   orbit down.
# - {doc}`Multibody propagation: Artemis II <multibody>`: STMs for cislunar
#   trajectories.
#
# The [Requesting Derivatives](https://tellurion.readthedocs.io/en/production/prop.html#prop-one-step-derivatives)
# section of the user guide covers parameter Jacobians in more detail.
