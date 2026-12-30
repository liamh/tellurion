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
# # Mean and osculating elements
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/mean_osculating.ipynb)
#
# The orbital elements of a state, its *osculating* elements, describe the
# two-body orbit that touches the trajectory at that instant. Perturbations
# make them oscillate around each orbit, which hides the slow changes that
# matter over weeks and years. *Mean* elements average the oscillations
# away. This tutorial compares the two with the DSST and Brouwer-Lyddane
# propagators, uses mean elements to see a slow change, and shows where the
# conversion between them has trouble. It follows the
# {doc}`Orbital elements and conversion <orbital_elements>` and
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

import tellurion as tell
import tellurion.plot as tplot

# %% [markdown]
# ## Osculating and mean elements
#
# Propagate the sample orbit `leo2`, 540 km up and nearly circular, for a
# day with the Earth's zonal harmonics $J_2$ to $J_5$, using the
# semi-analytical DSST propagator. The `state_type` argument selects
# osculating or mean states:

# %%
leo = tell.sample_orbit("leo2")
zonal = tell.setgravity(5, 0)
day = np.arange(0, 24 * 60 + 1, 2) * u.min

results, elements = {}, {}
for state_type in ("osculating", "mean"):
    results[state_type] = tell.propagate(
        leo, day, propagator="dsst", forceenv=zonal, state_type=state_type, output="pvt"
    )
    elements[state_type] = results[state_type].pvt().kepler().elements

axes = None  # the first run makes the panels, and the second draws on them
for state_type, result in results.items():
    axes = tplot.plot_elements(result, ["sma", "ecc"], ax=axes, label=state_type)
axes[0].legend()
plt.show()

# %%
osculating, mean = elements["osculating"], elements["mean"]
print(f"semimajor axis: osculating {osculating['sma'].min():.1f} to"
      f" {osculating['sma'].max():.1f}, mean {mean['sma'].min():.3f} to"
      f" {mean['sma'].max():.3f}")
print(f"eccentricity: osculating {osculating['ecc'].min():.5f} to"
      f" {osculating['ecc'].max():.5f}, mean {mean['ecc'].min():.5f} to"
      f" {mean['ecc'].max():.5f}")
assert np.ptp(osculating["sma"]) > 3 * u.km
assert np.ptp(mean["sma"]) < 1 * u.m

# %% [markdown]
# The osculating semimajor axis swings by 4 km twice an orbit, mostly from
# $J_2$; the mean one doesn't
# change at all, since the zonal harmonics change the semimajor axis only
# periodically. The osculating eccentricity of this nearly circular orbit
# swings by more than its own mean value.
#
# A mean state is a position and velocity too, but it isn't where the
# spacecraft is: it is the state of an averaged orbit. Compare osculating
# states with other trajectories, and mean states with mean states of the
# same theory.

# %% [markdown]
# ## Secular rates
#
# What remains in the mean elements are the *secular* changes, steady drifts.
# The node regresses at the rate of the
# {doc}`Numerical propagation and perturbations <numerical_propagation>`
# tutorial, $\dot\Omega = -\tfrac32 n J_2 (R/p)^2 \cos i$, and the mean node
# shows it directly:

# %%
days = day.to_value(u.day)
node = np.unwrap(mean["raan"].to_value(u.rad)) * u.rad
fitted = (np.polyfit(days, node.to_value(u.deg), 1)[0] * u.deg / u.day)

R, J2 = 6378.1363 * u.km, 1.0826359e-3
a, e, i = mean["sma"][0], mean["ecc"][0], mean["inc"][0]
n = ((tell.DEFAULT_EARTH_MU / a**3) ** 0.5).to(1 / u.s) * u.rad
predicted = (-1.5 * n * J2 * (R / (a * (1 - e**2))) ** 2 * np.cos(i)).to(u.deg / u.day)
residual = node.to(u.deg) - (node[0] + fitted * day).to(u.deg)
print(f"node rate: mean elements {fitted:.4f}, J2 formula {predicted:.4f};"
      f" largest departure from a line {np.abs(residual).max().to(u.arcsec):.2f}")
np.testing.assert_allclose(fitted.value, predicted.value, rtol=1e-3)

# %% [markdown]
# The osculating node follows the same drift, with a wobble on top.
#
# The argument of perigee is a different story for this orbit. Its mean
# rate from $J_2$ alone would be $\tfrac32 n J_2 (R/p)^2 (2 - \tfrac52
# \sin^2 i)$, but for an eccentricity of 0.001, $J_3$ moves the perigee as
# much as $J_2$ does, and the perigee of a nearly circular orbit is barely
# defined. Mean elements are averaged, not simplified: they keep every
# long-term effect of the force model.

# %% [markdown]
# ## The eccentricity vector
#
# When the perigee is barely defined, follow the eccentricity vector
# instead: its components $e\cos\omega$ and $e\sin\omega$, the circular
# elements `cex` and `cey`, stay well defined however small $e$ is.
# {func}`~tellurion.plot.plot_parametric` plots one element against the
# other, with a tick across the curve every 10 days.
#
# Two months is long for a two-minute step, but DSST integrates the slowly
# changing mean elements, so it can take steps of hours rather than
# minutes. The step limits of `IntegratorOptions` are chosen for numerical
# propagation, a maximum of 1000 s, so give DSST longer ones:

# %%
long_steps = tell.IntegratorOptions(max_step=1 * u.day, initial_step=1 * u.hour, min_step=1 * u.min)
two_months = np.linspace(0, 60, 241) * u.day
vector = tell.propagate(
    leo, two_months, propagator="dsst", forceenv=zonal, state_type="mean", output="pvt",
    integrator_options=long_steps,
)
ax = tplot.plot_parametric(vector, "cex", "cey", time_ticks=10 * u.day)
ax.set_aspect("equal")
plt.show()

# %% [markdown]
# The vector goes round a circle at a steady rate, the $J_2$ rate of the
# argument of perigee, $\dot\omega = \tfrac34 n J_2 (R/p)^2 (5\cos^2 i - 1)$.
# But the circle isn't centered on the origin: $J_3$ moves its center to
# $\omega = 90°$, at an eccentricity of about
# $-\tfrac{J_3}{2 J_2} \tfrac{R}{a} \sin i$. The perigee is measured from the
# origin, so it turns unevenly, fast on the near side of the circle and
# slowly on the far side. That is the uneven perigee motion above. Fit a
# circle to the vector and compare:

# %%
rows = [tell.elementval(state, ["cex", "cey"]) for state in vector.pvt()]
cex, cey = (u.Quantity(column).value for column in zip(*rows))
# A circle x² + y² + Dx + Ey + F = 0, fitted by least squares
D, E, F = np.linalg.lstsq(np.column_stack([cex, cey, np.ones_like(cex)]),
                          -(cex**2 + cey**2), rcond=None)[0]
center = np.array([-D / 2, -E / 2])
radius = np.sqrt(center @ center - F)
turning = np.unwrap(np.arctan2(cey - center[1], cex - center[0])) * u.rad
rate = np.polyfit(two_months.to_value(u.day), turning.to_value(u.deg), 1)[0] * u.deg / u.day

J3 = -2.5327e-6
a, e, i = mean["sma"][0], mean["ecc"][0], mean["inc"][0]
predicted_rate = (0.75 * n * J2 * (R / (a * (1 - e**2))) ** 2
                  * (5 * np.cos(i) ** 2 - 1)).to(u.deg / u.day)
frozen = (-J3 / (2 * J2) * R / a * np.sin(i)).decompose()
print(f"rate: fitted {rate:.2f}, J2 formula {predicted_rate:.2f}")
print(f"center: ({center[0]:.1e}, {center[1]:.1e}), J3 formula (0, {frozen:.1e});"
      f" radius {radius:.1e}")
print(f"eccentricity: {np.hypot(cex, cey).min():.5f} to {np.hypot(cex, cey).max():.5f}")
np.testing.assert_allclose(rate.value, predicted_rate.value, rtol=0.01)
assert abs(center[0]) < 1e-5
np.testing.assert_allclose(center[1], frozen, rtol=0.15)

# %% [markdown]
# The rate agrees with the formula. The center is a little closer to the
# origin than the formula says, which is only the first-order effect of
# $J_3$; $J_5$ and higher-order terms move it a little.
#
# An orbit started at the center would keep its eccentricity and perigee:
# a *frozen orbit*, used for missions that want the same altitude over the
# same latitude on every pass. This orbit started well away from it, so its
# eccentricity, the vector's length, changes by a factor of three over each
# turn.
#
# Plotted from osculating elements, the vector would sweep a loop wider
# than this whole circle once every revolution, which is why the plot uses
# mean ones.

# %% [markdown]
# ## Mean elements depend on the theory
#
# Brouwer-Lyddane is an analytic theory with its own mean elements. For the
# same osculating state, here `leo1`, its mean elements are not DSST's:

# %%
leo1 = tell.sample_orbit("leo1")
theories = {}
for propagator in ("dsst", "brouwer-lyddane"):
    start = tell.propagate(
        leo1, [0, 1] * u.min, propagator=propagator, forceenv=zonal, state_type="mean",
        output="pvt",
    )
    theories[propagator] = start.pvt()[0].kepler().elements

print(f"osculating:           a = {leo1.elements['sma']:.3f}, e = {leo1.elements['ecc']:.5f}")
for propagator, values in theories.items():
    print(f"{propagator + ' mean:':21} a = {values['sma']:.3f}, e = {values['ecc']:.5f}")
difference = abs(theories["dsst"]["sma"] - theories["brouwer-lyddane"]["sma"])
assert 10 * u.m < difference < 1 * u.km

# %% [markdown]
# Both differ from the osculating semimajor axis by about 3 km, but by
# different amounts, and their mean eccentricities differ by a factor of four.
# Neither is wrong: each theory divides the motion into mean and periodic parts
# in its own way. Mean elements from one theory mean nothing to another, which
# is why the {doc}`Propagating published element sets (TLE and SGP4) <sgp4>`
# tutorial's element sets work only with SGP4.

# %% [markdown]
# ## A slow change hidden by oscillations
#
# Drag lowers an orbit slowly. Over 30 days, with the zonal harmonics to
# $J_8$ and drag, `leo2`'s osculating semimajor axis is dominated by its
# twice-an-orbit swing; the mean semimajor axis shows the decay.
#
# Propagate DSST with the long steps of the last section, and in ephemeris
# mode, which integrates once and then interpolates, for many output times:

# %%
month = np.arange(0, 30 * 24 + 1, 1) * u.hour
drag = tell.dragforce(tell.setgravity(8, 0), "hp")

numerical = tell.propagate(leo, month, propagator="numerical", forceenv=drag, output="pvt")
semianalytic = tell.propagate(
    leo, month, propagator="dsst", forceenv=drag, state_type="mean", mode="ephemeris",
    output="pvt", integrator_options=long_steps,
)
osculating_sma = numerical.pvt().kepler().elements["sma"]
mean_sma = semianalytic.pvt().kepler().elements["sma"]

ax = tplot.plot_elements(numerical, "sma", linestyle="none", marker=".", markersize=2,
                         label="osculating (numerical, hourly)")
tplot.plot_elements(semianalytic, "sma", ax=ax, label="mean (DSST)")
ax.legend()
plt.show()

# %%
decay = mean_sma[0] - mean_sma[-1]
print(f"mean semimajor axis fell {decay.to(u.m):.0f} in 30 days;"
      f" the osculating one swings by {np.ptp(osculating_sma[:25]):.1f} within a day")
assert 0.2 * u.km < decay < 2 * u.km
assert np.all(np.diff(mean_sma) <= 0 * u.m)

# %% [markdown]
# The decay is a sixth of the daily swing. In the hourly osculating values
# it is hard to measure; in the mean values it is a smooth curve. It is
# what ends an orbit, as in the
# {doc}`Events and lifetime <events_lifetime>` tutorial.
#
# How fast DSST is compared with numerical propagation depends on the force
# model: the tesseral harmonics, which depend on longitude, are expensive
# in DSST, and Tellurion's defaults weren't chosen for it. Time both for
# your own case.

# %% [markdown]
# ## When the conversion fails
#
# A mean state is found from an osculating one by iteration: guess mean
# elements, compute the osculating elements they give, and correct the
# guess. For some nearly circular orbits, the short-period change in
# eccentricity is as large as the eccentricity itself, and the iteration
# can fail. Asking Brouwer-Lyddane for `leo2`'s mean states over a day does:

# %%
try:
    tell.propagate(
        leo, day, propagator="brouwer-lyddane", forceenv=zonal, state_type="mean",
        output="pvt",
    )
except ValueError as error:
    failure = str(error)
print(failure)

# %% [markdown]
# The message lists what to try. The first, more iterations, works here:

# %%
more_iterations = tell.IntegratorOptions(mean_conversion_max_iterations=2000)
converged = tell.propagate(
    leo, day, propagator="brouwer-lyddane", forceenv=zonal, state_type="mean",
    output="pvt", integrator_options=more_iterations,
)
brouwer_mean = converged.pvt().kepler().elements
print(f"Brouwer-Lyddane mean semimajor axis {brouwer_mean['sma'].min():.3f} to"
      f" {brouwer_mean['sma'].max():.3f}")
assert np.ptp(brouwer_mean["sma"]) < 0.5 * u.km

# %% [markdown]
# Its mean semimajor axis isn't quite constant, but varies by about 20 m: for
# about a third of the samples, the conversion converges only at a looser
# tolerance, as the warning says, which leaves tens of meters; the user guide
# describes this.
# Where conversion fails whatever the settings, use DSST or numerical
# propagation.
#
# Brouwer-Lyddane's osculating states also differ from numerical
# propagation by kilometers within an orbit. That is a bug in Orekit, which
# also causes many of these conversion failures, and is not yet fixed
# ([#109](https://github.com/liamh/tellurion/issues/109)), so check
# Brouwer-Lyddane against numerical propagation before relying on it.
#
# ## In practice
#
# - `state_type="mean"` works with DSST and Brouwer-Lyddane; DSST returns
#   mean states by default, the other propagators osculating ones.
# - Events, state transition matrices and Jacobians always use osculating
#   states.
# - Compare osculating states with other trajectories; compare mean states
#   only with mean states of the same theory.
# - For DSST, set longer integration steps and use ephemeris mode for many
#   output times.
#
# ## Next
#
# This is the last of the propagation tutorials. The
# [Mean and Osculating States](https://tellurion.readthedocs.io/en/production/prop.html#mean-and-osculating-states)
# and [Brouwer-Lyddane mean conversion](https://tellurion.readthedocs.io/en/production/prop.html#brouwer-lyddane-mean-conversion)
# sections of the user guide cover these in more detail.
