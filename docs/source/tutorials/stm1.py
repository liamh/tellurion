# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Compute and use a state transition matrix
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/stm1.ipynb)
#
# In this tutorial you will propagate an orbit, use its state transition matrix
# (STM) to predict the effect of a small initial position change, and check
# that prediction with a second propagation. You will also transport a
# covariance and inspect a drag-parameter sensitivity.
#
# You need familiarity with Cartesian state vectors, NumPy arrays, and Astropy
# units. Run the cells in order. In Colab, use **File → Save a copy in Drive**
# to save your changes. The setup cell installs the Tellurion release used by
# this tutorial; elsewhere, install Tellurion using the
# [installation guide](https://tellurion.readthedocs.io/en/production/installation.html).

# %% tags=["remove-cell"]
#@title Install Tellurion in Colab { display-mode: "form" }
import os
import sys
import subprocess

if "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "tellurion==0.1.2"],
        check=True,
    )

# %% [markdown]
# ## Set up the state
#
# The state vector is `[x, y, z, vx, vy, vz]`. Bare Cartesian inputs use
# Tellurion's preferred units: kilometers and kilometers per second. The
# numerical propagator interprets these coordinates in its Earth-centered
# EME2000 frame. We use a fixed epoch and a gravity-only force model.

# %%
import numpy as np
import astropy.units as u
import tellurion as tell

initial = tell.pvtcart(
    [5740.1326835, 3314.06715, 0.0, -2.7508268, 4.7645718, 5.5016537],
    tell.abstime("2025-01-01T00:00:00"),
)
forceenv = tell.setgravity(20, 20)
events = {
    "altitude": 125.0 * u.km,
    "eclipse": [],
    "visibility": [],
    "stm": True,
}

# %% [markdown]
# ## Propagate and inspect the STM
#
# The STM is the derivative $\Phi(t, t_0) = \frac{\partial x(t)}{\partial x(t_0)}$. For a small
# initial-state change, `delta_x(t) ≈ Phi(t, t0) @ delta_x(t0)`. Orekit starts
# the STM at the identity matrix and computes it along the nominal trajectory.
# Request it with `events["stm"] = True`.
#
# We use ephemeris mode so we can query other times after propagation. Setting
# `include_init=False` makes the two returned samples correspond exactly to
# the two requested times.

# %%
result = tell.propagate(
    initial, [1, 2] * u.hour, events=events, forceenv=forceenv,
    propagator="numerical", mode="ephemeris", include_init=False, output="pvt",
)

print("Sample times:", result.derivatives.time)
print("Reference time:", result.derivatives.reference_time)
print("Frame:", result.derivatives.frame)
print("Sample STM shape:", result.derivatives.stm.shape)  # (2, 6, 6)
phi = result.final_derivatives.stm
print("Final STM shape:", phi.shape)  # (6, 6)

# %% [markdown]
# Rows and columns follow `[x, y, z, vx, vy, vz]` in SI coordinates: meters
# and meters per second. The arrays themselves have no attached units. The
# 3-by-3 blocks have units `[[1, s], [1/s, 1]]`. Use SI inputs when
# multiplying an STM by a state perturbation, even if the PVT displays km.
#
# Query times can be out of order. Each matrix is relative to the original
# initial epoch, not the previous sample. `final_derivatives` describes the
# actual final state; if an altitude event stops propagation early, it can
# differ from the last requested sample.

# %%
query = result.trajectory.at([90, 30] * u.min)
print("Query times:", query.derivatives.time)
print("Query STM shape:", query.derivatives.stm.shape)  # (2, 6, 6)

# %% [markdown]
# ## Check the linear prediction
#
# Increase the initial x-position by one meter, propagate again with the same
# force model, and compare the actual change with the STM prediction. Both
# final states must be compared at the same epoch. The STM is a local
# approximation, so agreement need not be exact and generally depends on
# perturbation size and numerical tolerances.

# %%
delta_x0 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # m and m/s
perturbed_initial = tell.pvtcart(
    (initial.position_vector + [1, 0, 0] * u.m, initial.velocity_vector),
    initial.time,
)
perturbed = tell.propagate(
    perturbed_initial, 2 * u.hour, forceenv=forceenv,
    propagator="numerical", output="pvt",
)
actual = np.concatenate([
    (perturbed.final_state.position_vector - result.final_state.position_vector).to_value(u.m),
    (perturbed.final_state.velocity_vector - result.final_state.velocity_vector).to_value(u.m / u.s),
])
predicted = phi @ delta_x0
print("Predicted change [m, m/s]:", predicted)
print("Actual change [m, m/s]:   ", actual)
print("Position prediction error [m]:", np.linalg.norm(actual[:3] - predicted[:3]))
print("Velocity prediction error [m/s]:", np.linalg.norm(actual[3:] - predicted[3:]))

# %% [markdown]
# ## Transport a covariance
#
# As an example, form an initial Cartesian covariance in SI coordinates and
# apply `P(t) = Phi @ P0 @ Phi.T` using NumPy. The diagonal entries below are
# variances: 100 m standard deviation in each position component and 0.1 m/s
# in each velocity component. This is a linearized calculation around the
# nominal trajectory; it adds no process noise or force-model uncertainty.
# Tellurion returns the STM, not a separate covariance-propagation object.

# %%
standard_deviations = np.array([100, 100, 100, 0.1, 0.1, 0.1])
P0 = np.diag(standard_deviations**2)
P = phi @ P0 @ phi.T
print("Final position standard deviations [m]:", np.sqrt(np.diag(P)[:3]))
print("Final velocity standard deviations [m/s]:", np.sqrt(np.diag(P)[3:]))

# %% [markdown]
# ## Compute a multibody STM
#
# For [multibody propagation](https://tellurion.readthedocs.io/en/production/prop.html#multibody-cislunar-and-interplanetary-propagation),
# give the initial state a frame descriptor and select the point-mass bodies.
# Here the input is Earth-centered EME2000 and the requested output frame is
# Earth-centered GCRF.
#
# The one-step STM's rows describe the output state and its columns the
# initial state, **both in the selected output frame**, at their respective
# epochs. With the two-step interface, the generator's final STM is instead
# in solar-system-barycentric ICRF, even if its sampled states are requested
# in another frame. Both matrices use SI Cartesian coordinates.

# %%
eme2000 = tell.FrameDescriptor("Earth", "EME2000")
gcrf = tell.FrameDescriptor("Earth", "GCRF")
multibody_initial = tell.pvtcart(
    (initial.position_vector, initial.velocity_vector), initial.time, frame=eme2000,
)
multibody_env = tell.ForceEnvironment(point_mass_bodies=("Sun", "Earth", "Moon"))
multibody = tell.propagate(
    multibody_initial, [30, 60] * u.min, forceenv=multibody_env,
    events={"stm": True}, mode="ephemeris", frame=gcrf,
    include_init=False, output="pvt",
)
print("One-step STM frame:", multibody.derivatives.frame)
print("One-step STM reference and sample times:",
      multibody.derivatives.reference_time, multibody.derivatives.time)
print("One-step STM shape:", multibody.derivatives.stm.shape)

gen = tell.prepare(multibody_initial, 1 * u.hour, forceenv=multibody_env,
                   events={"stm": True})
print("Two-step barycentric final STM shape:", gen["final"]["stm"].shape)

# %% [markdown]
# ## Inspect a force-parameter Jacobian
#
# A parameter Jacobian is different from the STM: its columns describe
# sensitivity to force-model parameters rather than initial-state components.
# Select the drag coefficient in a numerical force model with
# `dragcoef=[1.0, True]`. Parameter derivatives can be requested without an
# STM; column names and order are provided by Orekit. Each column has units
# of the state component divided by the parameter unit.

# %%
drag_env = tell.dragforce(
    tell.setgravity(2, 0), "hp", dragcoef=[1.0, True], dragarea=1.0,
)
drag_result = tell.propagate(
    initial, [30, 60] * u.min, forceenv=drag_env, propagator="numerical",
    mode="ephemeris", include_init=False, output="pvt",
)
print("Parameter names:", drag_result.derivatives.parameter_names)
print("Sample parameter Jacobian shape:", drag_result.derivatives.parameter_jacobian.shape)
drag_query = drag_result.trajectory.at(45 * u.min)
print("Queried parameter Jacobian:", drag_query.derivatives.parameter_jacobian)

# %% [markdown]
# ## In practice
#
# One-step Keplerian, numerical, Brouwer-Lyddane and multibody propagation
# support STMs; DSST and SGP4 reject derivative requests. Selected drag
# parameter Jacobians are supported for numerical propagation. Derivatives
# are for osculating states, including when Brouwer-Lyddane mean states are
# requested. At an altitude stop they are evaluated at a fixed stop time and
# do not include event-time sensitivity.
#
# Consult the [multibody propagation guide](https://tellurion.readthedocs.io/en/production/prop.html#multibody-cislunar-and-interplanetary-propagation)
# for supported frames, modes, and derivative limitations.
