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
# # Finding an orbit from tracking
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/orbit_determination.ipynb)
#
# Where is a satellite, and where will it be tomorrow? Ground stations
# measure its direction, or how fast its distance changes, each with a small
# error. Orbit determination turns those measurements into an orbit, and
# says how far to trust it. This tutorial does so one step at a time:
# simulate the tracking of a satellite whose orbit you know, find a first
# orbit from three directions, improve it with a pass of measurements, with
# better forces and with 12 hours of tracking, and compare each step with
# the true orbit. It builds on the
# {doc}`Propagation basics <propagation_basics>` and
# {doc}`Numerical propagation <numerical_propagation>` tutorials.
#
# Run the cells in order. In Colab, use **File → Save a copy in Drive** to
# save changes; elsewhere, install Tellurion with the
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
# The orbit determination tools are in a module of their own,
# `tellurion.od`:

# %%
import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np

import tellurion as tell
from tellurion import od

# %% [markdown]
# ## A satellite to track
#
# With real tracking, nobody knows the true orbit. To see how well each step
# works, simulate the tracking instead. The satellite is the sample orbit
# `leo2`, moving in the Earth's gravity field to degree and order 8. Three
# stations measure its azimuth and elevation, with a typical error of 20
# arcseconds, and its range rate, from the Doppler shift of its radio signal,
# with a typical error of 5 cm/s:

# %%
truth = tell.sample_orbit("leo2").pvt()
gravity = tell.setgravity(8, 8)
stations = [
    tell.Station(tell.lla(20.7 * u.deg, -156.3 * u.deg, 3 * u.km), "Maui"),
    tell.Station(tell.lla(-7.3 * u.deg, 72.4 * u.deg, 0 * u.km), "Diego Garcia"),
    tell.Station(tell.lla(28.5 * u.deg, -80.6 * u.deg, 0 * u.km), "Canaveral"),
]
tracking = od.simulate(
    truth, stations, 12 * u.hour, step=30 * u.s, forceenv=gravity, seed=1,
    sigma={"angles": 20 * u.arcsec, "rangerate": 5 * u.cm / u.s},
)
tracking

# %% [markdown]
# Each row is a *sighting*: one station at one time. A station sees the
# satellite only while it is higher in the sky than the station's
# `minimum_elevation`, 10° by default. That is a few minutes at a time:

# %%
passes = tracking.passes()
for one_pass in passes:
    highest = one_pass.obs["elev"].max()
    print(f"{one_pass.time[0].isot[11:19]}  {one_pass.station[0]:12} "
          f"{len(one_pass):3} sightings, up to {highest:.0f}")
seen = len(tracking) * 30 * u.s
print(f"in view for {(seen / (12 * u.hour)).to(u.percent):.0f} of the time")

# %% [markdown]
# From here on, the tracking is all there is to work with. The true orbit
# is only for checking. This function gives the error in position of a state,
# whenever it is:

# %%
def true_state(time):
    elapsed = (time - truth.time).to(u.s)
    return tell.propagate(truth, elapsed, forceenv=gravity, output="pvt").pvt()


def position_error(state):
    difference = state.position_vector - true_state(state.time).position_vector
    return np.linalg.norm(difference).to(u.m)


# %% [markdown]
# ## A first orbit, from three directions
#
# Start with the first pass. Gauss's method finds an orbit from three
# directions and their times, with nothing else known.
# {py:func}`~tellurion.od.gauss` uses the first and last sightings of a pass,
# and one from the middle:

# %%
first_pass = passes[0]
start = od.gauss(first_pass)
print(start)
print(f"position error: {position_error(start).to(u.km):.1f}")
assert 1 * u.km < position_error(start) < 30 * u.km

# %% [markdown]
# An error of about 12 km is a good start for three directions and no
# distances. The size and shape of the orbit are not as good:

# %%
for label, state in [("Gauss", start), ("true", true_state(start.time))]:
    semimajor, perigee = tell.elementval(state, ["sma", "altper"])
    print(f"{label:6} semimajor axis {semimajor:.0f}, perigee altitude {perigee:.0f}")
assert tell.elementval(start, "altper") < 125 * u.km

# %% [markdown]
# At that perigee, the satellite would fall into the atmosphere within one
# orbit. This is a place to start from, not an answer.
#
# ## Fitting one pass
#
# Gauss's method left most of the pass unused. A *least-squares fit* uses
# every measurement. From the starting state, it computes what each station
# should have measured, and compares that with what it did measure. The
# difference is a *residual*. Then it adjusts the state to make the residuals
# smaller, and repeats until they stop shrinking. Precisely, it finds the
# state that minimizes
#
# $$
# \sum_i \left(\frac{\text{measured}_i - \text{computed}_i}{\sigma_i}\right)^2
# $$
#
# where $\sigma_i$ is each measurement's uncertainty. Dividing by it lets
# angles and range rates count together, and makes the more precise ones count
# for more. {py:func}`~tellurion.od.fit` takes the measurements and the start:

# %%
fit1 = od.fit(first_pass, start)
print(fit1)
print(f"position error: {position_error(fit1.state):.0f}")
assert position_error(fit1.state) < position_error(start) / 10

# %% [markdown]
# The error fell from kilometers to about a hundred meters. The fit also gives
# two things that don't need the true orbit: an uncertainty, and the weighted
# RMS residual, `fit1.rms`. That is the square root of the average term in the
# sum above. If the residuals come only from the errors of the measurements,
# each is about as large as its $\sigma$, and the RMS is about 1. It is about
# twice that here:

# %%
print(f"weighted RMS residual: {fit1.rms:.2f}")
assert fit1.rms > 1.5

# %% [markdown]
# ## Better forces
#
# So there is something the measurements know and the orbit doesn't. By
# default the fit assumes two-body motion, as if the Earth were a perfect
# sphere. Give it the gravity field, and start from the last result:

# %%
fit2 = od.fit(first_pass, fit1.state, forceenv=gravity)
print(f"weighted RMS residual: {fit2.rms:.2f}")
print(f"position error: {position_error(fit2.state):.0f}")
assert fit2.rms < 1.2
assert position_error(fit2.state) < position_error(fit1.state)

# %% [markdown]
# Now the orbit agrees with the measurements as well as their errors allow.
# The measurements are the same ones. Only the forces changed.
#
# ## Where will it be next time?
#
# A state at one moment is of little use by itself. The point of an orbit is
# to predict. Take both fitted orbits to the middle of the last pass, several
# hours later, and compare them with where the satellite really is:

# %%
last_pass = passes[-1]
later = last_pass.time[len(last_pass) // 2]


def predict(state, time, forces):
    elapsed = (time - state.time).to(u.s)
    return tell.propagate(state, elapsed, forceenv=forces, output="pvt").pvt()


print(f"{(later - start.time).to(u.hour):.1f} later:")
two_body = tell.setgravity(0, 0)
predicted1 = position_error(predict(fit1.state, later, two_body))
predicted2 = position_error(predict(fit2.state, later, gravity))
print(f"two-body    {predicted1.to(u.km):7.1f}")
print(f"8x8 gravity {predicted2.to(u.km):7.1f}")
assert predicted1 > 10 * predicted2 > 100 * position_error(fit2.state)

# %% [markdown]
# Even the better one is much further off than it was during the pass. A few minutes
# of tracking leave a small error in the velocity, and it adds up, orbit
# after orbit. More tracking is the cure.
#
# ## All the tracking
#
# Use all 12 hours. The start must be good enough for the computed
# measurements to be somewhere near the real ones, all the way to the last
# pass, which is why it helps to fit one pass first:

# %%
fit3 = od.fit(tracking, fit2.state, forceenv=gravity)
print(f"weighted RMS residual: {fit3.rms:.2f}")
print(f"position error: {position_error(fit3.state):.1f}")
print(f"at the last pass: {position_error(predict(fit3.state, later, gravity)):.1f}")
assert 0.8 < fit3.rms < 1.2
assert position_error(fit3.state) < 20 * u.m
assert position_error(predict(fit3.state, later, gravity)) < 50 * u.m

# %% [markdown]
# A few meters. This is a best case: the simulated satellite moves under
# exactly the forces that the fit assumes, and a real one never does.
#
# ## More data can't fix the wrong forces
#
# What if you use all the tracking, but not the gravity field?

# %%
wrong = od.fit(tracking, fit2.state)
print(f"position error: {position_error(wrong.state).to(u.km):.1f}")
print(f"weighted RMS residual: {wrong.rms:.0f}")
assert position_error(wrong.state) > position_error(start)
assert wrong.rms > 100

# %% [markdown]
# That is worse than Gauss's method with three sightings, although it used
# every measurement. The Earth's bulge turns the plane of the orbit, which a
# two-body orbit can't do. This is how far it turns between the first pass and
# the last:

# %%
nodes = [tell.elementval(true_state(time), "raan").to_value(u.deg)
         for time in (start.time, later)]
print(f"right ascension of the node: {nodes[0]:.2f}°, then {nodes[1]:.2f}°")
assert abs(nodes[1] - nodes[0]) > 1

# %% [markdown]
# With real tracking you couldn't compute the position error, but the RMS
# would still tell you. So would a plot of the residuals. Here are the
# elevation residuals of both fits:

# %%
fig, axes = plt.subplots(2, 1, sharex=True, layout="constrained")
for ax, fit, title in [(axes[0], wrong, "Two-body"),
                       (axes[1], fit3, "8×8 gravity")]:
    hours = (fit.measurements.time - truth.time).to_value(u.hour)
    ax.plot(hours, fit.residuals["elev"].to_value(u.arcsec), ".")
    ax.set(title=title, ylabel="Elevation residual (arcsec)")
axes[1].axhspan(-20, 20, alpha=0.2)  # 1-sigma error of the measurements
axes[1].set_xlabel("Time (hours)");

# %% [markdown]
# Mind the scales. The shaded band in the second plot is the 1-sigma error of
# the measurements, 20 arcseconds either side of zero. With the right forces,
# the residuals look like noise: they scatter about zero, and about two thirds
# of them are inside the band. With the wrong ones, they are hundreds of times larger, and
# follow a pattern in each pass. A pattern in the residuals means that the
# model leaves something out.
#
# ## How far to trust it
#
# The fit's `sigma` is the 1-sigma uncertainty of each component of the state.
# It comes from the uncertainties of the measurements, and from how strongly
# each one depends on the state:

# %%
for name, fit in [("one pass", fit2), ("12 hours", fit3)]:
    print(f"{name}: {fit.sigma['position'].round(1)}, "
          f"{fit.sigma['velocity'].to(u.mm / u.s).round(1)}")
improvement = (fit2.sigma["velocity"] / fit3.sigma["velocity"]).to_value(u.one)
print(f"velocity better by factors of {improvement.min():.0f} to "
      f"{improvement.max():.0f}")
assert np.all(improvement > 10)

# %% [markdown]
# The velocity improves far more than the position, and that is what the
# predictions needed.
#
# Is the uncertainty right? Try it. Track the same pass 40 times, with
# different random errors each time, and fit each one. The errors in the
# fitted states should then have the spread that `sigma` says:

# %%
errors = []
for seed in range(40):
    again = od.simulate(
        truth, stations[0], 20 * u.min, step=30 * u.s, forceenv=gravity,
        seed=seed, sigma={"angles": 20 * u.arcsec, "rangerate": 5 * u.cm / u.s},
    )
    fit = od.fit(again, fit2.state, forceenv=gravity)
    difference = fit.state.position_vector - true_state(fit.state.time).position_vector
    errors.append(difference.to_value(u.m))
errors = np.array(errors)
spread = errors.std(axis=0)
stated = fit.sigma["position"].to_value(u.m)
for axis, actual, expected in zip("xyz", spread, stated):
    print(f"{axis}: errors spread by {actual:.1f} m; sigma is {expected:.1f} m")
np.testing.assert_allclose(spread, stated, rtol=0.4)

# %% [markdown]
# They agree, as closely as 40 tries can show. But the errors of the
# components aren't independent. The *covariance* matrix,
# `fit.covariance.matrix`, holds that too. In two dimensions it is an ellipse:

# %%
matrix = fit.covariance.matrix[1:3, 1:3]  # y and z, in square meters
angle = np.linspace(0, 2 * np.pi, 200)
circle = np.array([np.cos(angle), np.sin(angle)])
ellipse = np.linalg.cholesky(matrix) @ circle

fig, ax = plt.subplots(layout="constrained")
ax.plot(errors[:, 1], errors[:, 2], "o", label="40 fits")
for size in (1, 2):
    ax.plot(*(size * ellipse), "C1", label=f"{size} sigma", linestyle="-" if size == 1 else "--")
ax.set(xlabel="Error in y (m)", ylabel="Error in z (m)", aspect="equal")
ax.legend();

# %%
scaled = np.linalg.solve(np.linalg.cholesky(matrix), errors[:, 1:].T)
inside = np.mean(np.sum(scaled**2, axis=0) < 2**2)
print(f"{inside:.0%} of the fits are inside the 2-sigma ellipse")
assert inside > 0.7

# %% [markdown]
# For Gaussian errors in two dimensions, $1 - e^{-2}$, or 86%, should be
# inside the 2-sigma ellipse.
#
# This uncertainty includes only the errors of the measurements. It takes the
# forces to be right. The two-body fit of all the tracking shows what happens
# when they aren't:

# %%
claimed = np.linalg.norm(wrong.sigma["position"])
print(f"stated uncertainty {claimed:.0f}, "
      f"real error {position_error(wrong.state):.0f}")
assert position_error(wrong.state) > 1000 * claimed

# %% [markdown]
# So look at the RMS first. Only when it is near 1 does the uncertainty mean
# anything.
#
# ## In practice
#
# - Go one step at a time: a first orbit from
#   {py:func}`~tellurion.od.gauss`, a fit of one pass, then better forces,
#   then more data. Each result starts the next.
# - A weighted RMS residual near 1 means that the orbit explains the
#   measurements. If it is much more, look for a missing force, or for
#   measurements with larger errors than you said.
# - Plot the residuals. Noise is fine. A pattern isn't.
# - The longer the tracking, the better the prediction, and the better the
#   forces have to be.
# - Real measurements have more to correct for: the atmosphere bends and
#   delays signals, and instruments have biases. Neither the simulation nor
#   the fit includes these.
# - To use tracking of your own, put it in a
#   {py:class}`~tellurion.od.Measurements`.
#
# Things to try: leave out the range rate or the angles from `sigma`, track
# from one station only, or fit with `tell.setgravity(2, 0)`, which has only
# the Earth's bulge.
#
# ## Next
#
# - {doc}`Locating a satellite from one station <station_geometry>`: what
#   azimuth, elevation and range each say about where a satellite is.
# - {doc}`State transition matrix <state_transition_matrix>`: carry an
#   uncertainty forward in time.
# - {doc}`Force model sensitivity <force_model_sensitivity>`: how much an
#   uncertain drag coefficient matters.
#
# The [Orbit Determination](https://tellurion.readthedocs.io/en/production/od.html)
# user guide covers each function, and how to choose sightings for Gauss's
# method.
