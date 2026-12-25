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
# # State transition matrix
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/state_transition_matrix.ipynb)
#
# How much does a small change in a spacecraft's initial state change its later
# states? The *state transition matrix* (STM) answers this to first order, and
# is the basis of orbit determination, covariance analysis and targeting. This
# tutorial requests the STM from a two-body propagation, reads it, checks its
# predictions, expresses it in the relative frame of the
# {doc}`Relative motion <relative_motion>` tutorial, where it matches a classic
# closed form, and uses it to carry an uncertainty forward. It follows the
# {doc}`Propagation basics <propagation_basics>` and
# {doc}`Relative motion <relative_motion>` tutorials.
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
# ## Requesting the STM
#
# For a state $x = [\mathbf{r}, \mathbf{v}]$, the STM is the matrix of
# derivatives
#
# $$\Phi(t, t_0) = \frac{\partial x(t)}{\partial x(t_0)},$$
#
# so that a small change $\delta x(t_0)$ in the initial state changes the
# state at time $t$ by approximately $\delta x(t) \approx \Phi(t, t_0)\,
# \delta x(t_0)$.
#
# `events={"stm": True}` asks `propagate` for it. Here is the ISS-like sample
# orbit `leo1`, propagated with two-body motion for one orbit, in sixths:

# %%
leo = tell.sample_orbit("leo1")
period = leo.elements["period"]
sixths = np.linspace(0, 1, 7)[1:] * period
result = tell.propagate(
    leo, sixths, propagator="keplerian", events={"stm": True}, output="pvt"
)
states = result.pvt()
derivatives = result.derivatives
derivatives.stm.shape

# %% [markdown]
# `result.derivatives` holds one 6 × 6 matrix per state, the initial state
# included, with their times, the reference time $t_0$ they are relative to,
# and their frame:

# %%
derivatives.reference_time, derivatives.frame

# %% [markdown]
# Every matrix is relative to the initial epoch, not to the previous sample,
# so the first is the identity:

# %%
np.testing.assert_allclose(derivatives.stm[0], np.eye(6), atol=1e-12)

# %% [markdown]
# ## Reading the STM
#
# Rows are the components of the later state and columns those of the
# initial state, both in the order $x, y, z, v_x, v_y, v_z$, in the
# propagation frame (EME2000) and in SI units: metres and metres per second.
# The arrays carry no units, so the four 3 × 3 blocks have these units:
#
# | | initial position | initial velocity |
# | --- | --- | --- |
# | **later position** | 1 | s |
# | **later velocity** | 1/s | 1 |
#
# Here is the STM after one orbit:

# %%
phi = derivatives.stm[-1]
np.set_printoptions(precision=3, suppress=True, linewidth=100)
phi

# %% [markdown]
# Its first column says what a 1 m change in the initial $x$ does after one
# orbit: the spacecraft ends up about 17 m away. The orbit's size, and so its
# period, has changed slightly, so the spacecraft gets ahead of or behind
# where it would have been, and the gap grows every orbit.

# %%
delta_x0 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # m and m/s
predicted = phi @ delta_x0
np.linalg.norm(predicted[:3]) * u.m

# %% [markdown]
# ## Checking the prediction
#
# The STM is a linear approximation. To check it, propagate again from an
# initial state moved by $d$ metres in $x$, and compare the actual change
# after one orbit with the STM's prediction. The error of a linear
# approximation should grow as $d^2$: ten times the perturbation, a hundred
# times the error.

# %%
initial = tell.pvt(leo)
final = states[-1]
errors = []
for d in (1, 10, 100, 1000, 10000):
    moved = tell.pvtcart(
        (initial.position_vector + [d, 0, 0] * u.m, initial.velocity_vector),
        initial.time,
        frame=initial.frame,
    )
    moved_final = tell.propagate(
        moved, period, propagator="keplerian", output="pvt"
    ).final_state
    actual = (moved_final.position_vector - final.position_vector).to_value(u.m)
    error = np.linalg.norm(actual - (phi @ (d * delta_x0))[:3])
    errors.append(error)
    print(f"d = {d:6} m: moved {np.linalg.norm(actual):10.3f} m, error {error:.2e} m")

np.testing.assert_allclose(np.diff(np.log10(errors)), 2, atol=0.01)

# %% [markdown]
# For a 1 m change the prediction is good to a few hundredths of a
# millimetre; for 10 km it is off by about 2 km in 170 km.

# %% [markdown]
# ## In relative coordinates
#
# In inertial coordinates the STM's entries are hard to interpret. In the LVLH
# frame of the reference trajectory, from the
# {doc}`Relative motion <relative_motion>` tutorial, they have direct meanings:
# radial, along-track and cross-track.
#
# The change from an inertial offset to an LVLH relative state is linear and
# depends only on the reference state, so it is a 6 × 6 matrix $T(t)$, which
# {py:func}`~tellurion.lvlh` gives one column at a time: the relative state
# of a spacecraft offset from the reference by 1 m or 1 m/s along each
# inertial axis. The STM in LVLH coordinates is then
# $\Phi_\text{LVLH}(t, t_0) = T(t)\,\Phi(t, t_0)\,T(t_0)^{-1}$.

# %%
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


T0_inverse = np.linalg.inv(lvlh_matrix(states[0]))
phi_lvlh = [
    lvlh_matrix(state) @ stm @ T0_inverse
    for state, stm in zip(states, derivatives.stm, strict=True)
]
phi_lvlh[-1]

# %% [markdown]
# Near a circular orbit, the linearized relative motion is described by the
# Clohessy–Wiltshire equations, whose STM has a closed form in terms of the
# mean motion $n$. `leo1` is circular, so Tellurion's STM, turned into LVLH
# coordinates, should be exactly this matrix:

# %%
def clohessy_wiltshire(n, t):
    """The Clohessy–Wiltshire STM for mean motion n (rad/s) after t (s)."""
    s, c, nt = np.sin(n * t), np.cos(n * t), n * t
    return np.array(
        [
            [4 - 3 * c, 0, 0, s / n, 2 * (1 - c) / n, 0],
            [6 * (s - nt), 1, 0, 2 * (c - 1) / n, (4 * s - 3 * nt) / n, 0],
            [0, 0, c, 0, 0, s / n],
            [3 * n * s, 0, 0, c, 2 * s, 0],
            [6 * n * (c - 1), 0, 0, -2 * s, 4 * c - 3, 0],
            [0, 0, -n * s, 0, 0, c],
        ]
    )


n = leo.elements["memo"].to_value(u.rad / u.s)
for state, matrix in zip(states, phi_lvlh, strict=True):
    elapsed = (state.time - states[0].time).to_value(u.s)
    expected = clohessy_wiltshire(n, elapsed)
    np.testing.assert_allclose(matrix, expected, atol=1e-9 * np.abs(expected).max())

# %% [markdown]
# They agree to about a part in $10^{10}$ at every sample. The entries now read
# directly. Row 2, column 1 is the along-track change per metre of initial
# radial offset: after one orbit it is $-12\pi$, the 37.7 km a 1 km radial
# offset drifts back each orbit in the {doc}`Relative motion <relative_motion>`
# tutorial. The cross-track motion (rows and columns 3 and 6) is separate from
# the in-plane motion, and simply oscillates.

# %%
np.testing.assert_allclose(phi_lvlh[-1][1, 0], -12 * np.pi)
print(f"{phi_lvlh[-1][1, 0]:.6f} = -12π = {-12 * np.pi:.6f}")

# %% [markdown]
# ## Carrying an uncertainty forward
#
# If the initial state is uncertain, with covariance matrix $P_0$, the STM
# carries that uncertainty forward to first order:
#
# $$P(t) = \Phi(t, t_0)\,P_0\,\Phi(t, t_0)^\mathsf{T}.$$
#
# Suppose the initial position is known to 100 m in each direction and the
# velocity to 0.1 m/s, independently, in LVLH coordinates. This uses the
# STM in LVLH coordinates, every minute for two orbits, from an ephemeris
# propagation that gives the STM at any time:

# %%
sigma0 = np.array([100, 100, 100, 0.1, 0.1, 0.1])  # m and m/s
P0 = np.diag(sigma0**2)

trajectory = tell.propagate(
    leo,
    2 * period,
    propagator="keplerian",
    events={"stm": True},
    mode="ephemeris",
    output="pvt",
).trajectory
minutes = np.arange(0, 2 * period.to_value(u.min)) * u.min
sample = trajectory.at(minutes)
sigma = []
for state, stm in zip(sample.states, sample.derivatives.stm, strict=True):
    phi_t = lvlh_matrix(state) @ stm @ T0_inverse  # this time's STM in LVLH
    sigma.append(np.sqrt(np.diag(phi_t @ P0 @ phi_t.T)))
sigma = np.array(sigma)

fig, ax = plt.subplots()
for k, label in enumerate(["radial R", "along-track S", "cross-track W"]):
    ax.plot(minutes.to_value(u.min), sigma[:, k] / 1000, label=label)
ax.set_xlabel("Minutes after epoch")
ax.set_ylabel("Position standard deviation (km)")
ax.legend()
plt.show()

# %% [markdown]
# The uncertainty grows almost entirely along-track, and keeps growing: an
# uncertain orbit size means an uncertain period, so the uncertainty in where
# the spacecraft is along its orbit increases every orbit. The radial and
# cross-track uncertainties only oscillate.

# %%
after_two_orbits = sigma[-1]
assert after_two_orbits[1] > 10 * after_two_orbits[0]
assert after_two_orbits[1] > 10 * after_two_orbits[2]
after_two_orbits[:3] * u.m

# %% [markdown]
# This is the linear part of the story only: it adds no uncertainty in the
# force model, and for large uncertainties the true distribution bends along
# the orbit, which a covariance can't represent.
#
# ## Other propagators
#
# Everything here works the same way with the numerical, Brouwer–Lyddane and
# multibody propagators: request the STM with `events={"stm": True}`, in any
# mode. In callback mode, each call's second argument, `derivatives`, holds the
# STM at that state. The DSST and SGP4 propagators don't provide one. Numerical
# propagation can also give a *parameter Jacobian*, the sensitivity to
# force-model parameters such as the drag coefficient, which the
# {doc}`Sensitivity to force-model parameters <force_model_sensitivity>`
# tutorial shows.
#
# ## Next
#
# - {doc}`Numerical propagation and perturbations <numerical_propagation>`:
#   force models beyond two-body motion.
# - {doc}`Sensitivity to force-model parameters <force_model_sensitivity>`: the
#   STM with those forces, and the drag-coefficient Jacobian.
# - {doc}`Multibody propagation: Artemis II <multibody>`: STMs for cislunar
#   trajectories.
#
# The [Requesting Derivatives](https://tellurion.readthedocs.io/en/production/prop.html#prop-one-step-derivatives)
# section of the user guide covers derivatives in more detail.
