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
# # Numerical propagation and perturbations
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/numerical_propagation.ipynb)
#
# Two-body motion is only the start: the Earth isn't a sphere, and a low orbit
# passes through the top of the atmosphere. This tutorial adds these forces to
# a propagation and measures what each one does, checking the results against
# textbook formulas. It then shows how to choose integrator tolerances. It
# follows the {doc}`Working with results <working_with_results>` and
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
# ## Force environments
#
# The forces on the spacecraft are described by a *force environment*,
# given to `propagate` as `forceenv`. {py:func}`~tellurion.setgravity`
# makes one with the Earth's gravity field up to a chosen degree and order;
# {py:func}`~tellurion.dragforce` adds atmospheric drag to one:

# %%
gravity = tell.setgravity(8, 8)
with_drag = tell.dragforce(gravity, "hp")
with_drag

# %% [markdown]
# A force environment needs a propagator that can use it:
#
# | Propagator | `propagator=` | Forces | Method |
# | --- | --- | --- | --- |
# | Keplerian | `"keplerian"` | two-body only | analytic |
# | Brouwer–Lyddane | `"brouwer-lyddane"` | zonal harmonics J2 to J5 | analytic |
# | DSST | `"dsst"` | gravity field, drag | semi-analytic, averaged |
# | Numerical | `"numerical"` | gravity field, drag | step-by-step integration |
#
# The numerical propagator integrates the equations of motion with all the
# forces, so it is the most general and the reference here. DSST integrates
# averaged equations with long steps and adds back the short-period motion,
# which suits long arcs; by default it returns *mean* states, the subject
# of the {doc}`Mean and osculating elements <mean_osculating>` tutorial, so pass
# `state_type="osculating"` to compare it with the others. Brouwer–Lyddane
# is a closed-form theory for the zonal harmonics; Orekit's version has a bug
# that puts it kilometers off within an orbit
# ([#109](https://github.com/liamh/tellurion/issues/109)), so it isn't
# compared here.
#
# Here are the other three for one day of the ISS-like sample orbit `leo1`,
# with the gravity field to degree 5 and no tesseral terms, against a
# numerical propagation with tight tolerances (see
# [Integrator tolerances](#integrator-tolerances) below):

# %%
leo = tell.sample_orbit("leo1")
zonal = tell.setgravity(5, 0)
day = np.arange(1, 1441) * u.min
tight = tell.IntegratorOptions(position_tolerance=1 * u.nm)

reference = tell.propagate(
    leo, day, forceenv=zonal, propagator="numerical", integrator_options=tight,
    include_init=False,
).ephemeris()
runs = {
    "keplerian": tell.propagate(leo, day, propagator="keplerian", include_init=False),
    "dsst": tell.propagate(
        leo, day, forceenv=zonal, propagator="dsst", state_type="osculating",
        include_init=False,
    ),
    "numerical": tell.propagate(
        leo, day, forceenv=zonal, propagator="numerical", include_init=False
    ),
}
largest = {
    name: np.linalg.norm(
        run.ephemeris()["position"] - reference["position"], axis=-1
    ).max()
    for name, run in runs.items()
}
for name, difference in largest.items():
    print(f"{name:10} {difference.to(u.m):14.3f}")

assert largest["keplerian"] > 500 * u.km
assert largest["dsst"] < 1 * u.km
assert largest["numerical"] < 1 * u.mm

# %% [markdown]
# Ignoring the Earth's shape puts the spacecraft over 600 km from where it
# really is after a day. DSST is within a few hundred meters, and the
# numerical propagator with its default tolerances within a millimeter.

# %% [markdown]
# ## The Earth's gravity field
#
# The gravity field is a series of spherical harmonics. Degree 2, order 0,
# the term $J_2$ for the Earth's equatorial bulge, is about a thousand times
# larger than any other. To see how much each further term matters,
# propagate `leo1` for a day with fields of increasing degree and order,
# and compare each with a field to degree 70:

# %%
def leo_day(degree):
    """One day of leo1, every minute, with a degree × degree field."""
    return tell.propagate(
        leo, day, forceenv=tell.setgravity(degree, degree),
        propagator="numerical", include_init=False,
    ).ephemeris()


field_reference = leo_day(70)["position"]
degrees = [0, 2, 4, 8, 12, 20, 30, 40, 60]
field_difference = u.Quantity(
    [
        np.linalg.norm(leo_day(d)["position"] - field_reference, axis=-1).max()
        for d in degrees
    ]
)

fig, ax = plt.subplots()
ax.semilogy(degrees, field_difference.to_value(u.m), "o-")
ax.set_xlabel("Degree and order of the gravity field")
ax.set_ylabel("Largest difference from degree 70 in a day (m)")
plt.show()

# %%
assert field_difference[0] > 500 * u.km  # two-body
assert field_difference[1] < 5 * u.km  # J2 alone
assert field_difference[-1] < 100 * u.m
dict(zip(degrees, field_difference.to(u.km).round(3)))

# %% [markdown]
# $J_2$ alone takes the difference from about 670 km to 2 km. The other terms
# bring it down, though not steadily, to tens of meters. How many terms a
# problem needs depends on the accuracy wanted and the time span: 8 × 8 or
# 20 × 20 is a common choice in low Earth orbit.

# %% [markdown]
# ### The secular effects of J2
#
# Over many orbits, $J_2$ turns the orbit's plane and its ellipse at steady
# rates. The node regresses and the perigee advances:
#
# $$\dot\Omega = -\frac{3}{2} n J_2 \left(\frac{R}{p}\right)^2 \cos i,
# \qquad
# \dot\omega = \frac{3}{4} n J_2 \left(\frac{R}{p}\right)^2 (5\cos^2 i - 1),$$
#
# with mean motion $n$, the Earth's equatorial radius $R$ and the
# semi-latus rectum $p = a(1 - e^2)$. Check them with ten days of `vang1`,
# an orbit like Vanguard 1's, propagated with $J_2$ alone:

# %%
vang = tell.sample_orbit("vang1")
ten_days = np.arange(0, 10 * 1440 + 1, 5) * u.min
j2_only = tell.propagate(
    vang, ten_days, forceenv=tell.setgravity(2, 0), propagator="numerical",
    output="pvt",
)
elements = j2_only.pvt().kepler().elements
elapsed = ten_days.to_value(u.day)
raan = np.unwrap(elements["raan"].to(u.rad)).to(u.deg)
argper = np.unwrap(elements["argper"].to(u.rad)).to(u.deg)

fig, ax = plt.subplots()
ax.plot(elapsed, raan - raan[0], label="node Ω")
ax.plot(elapsed, argper - argper[0], label="argument of perigee ω")
ax.set_xlabel("Days")
ax.set_ylabel("Change (degrees)")
ax.legend()
plt.show()

# %% [markdown]
# The short-period wiggles average out in a straight-line fit, whose slopes
# match the formulas:

# %%
R = 6378.1363 * u.km
J2 = 1.0826e-3
a, e, i = (vang.elements[k] for k in ("sma", "ecc", "inc"))
n = (tell.DEFAULT_EARTH_MU / a**3) ** 0.5 * u.rad
factor = n * J2 * (R / (a * (1 - e**2))) ** 2
predicted = {
    "node": (-1.5 * factor * np.cos(i)).to(u.deg / u.day),
    "perigee": (0.75 * factor * (5 * np.cos(i) ** 2 - 1)).to(u.deg / u.day),
}
fitted = {
    "node": np.polyfit(elapsed, raan.value, 1)[0] * u.deg / u.day,
    "perigee": np.polyfit(elapsed, argper.value, 1)[0] * u.deg / u.day,
}
for name in predicted:
    print(f"{name:8} fitted {fitted[name]:.4f}, predicted {predicted[name]:.4f}")
    np.testing.assert_allclose(fitted[name], predicted[name], rtol=0.002)

# %% [markdown]
# Sun-synchronous orbits use the node regression: their inclination is
# chosen so that the plane turns once a year, keeping pace with the Sun.

# %% [markdown]
# ## Atmospheric drag
#
# Drag depends on the atmosphere's density, which varies with altitude,
# solar activity and time of day, and on the spacecraft through its
# *ballistic coefficient* $B = C_D A / m$. `dragforce` takes the density
# model (`"hp"` for Harris–Priester, `"dtm"` for DTM2000 or `"msis"` for
# NRLMSISE-00), the drag coefficient $C_D$ and the area $A$ in m²; the mass
# comes from `setgravity`, 100 kg by default. The defaults give
# $B = 0.01$ m²/kg.
#
# Drag takes energy from the orbit, so it shrinks. Propagate `leo1` for
# three days with and without drag, and compare the semimajor axes. The
# difference removes most of $J_2$'s short-period wiggle and leaves the decay:

# %%
three_days = np.arange(0, 3 * 1440 + 1) * u.min
no_drag = tell.propagate(
    leo, three_days, forceenv=gravity, propagator="numerical", output="pvt"
).pvt()
dragged = tell.propagate(
    leo, three_days, forceenv=with_drag, propagator="numerical", output="pvt"
).pvt()
seconds = three_days.to_value(u.s)
sma_change = (dragged.kepler().elements["sma"] - no_drag.kepler().elements["sma"]).to(u.m)
decay = np.polyfit(seconds, sma_change.value, 1)[0] * u.m / u.s
decay.to(u.m / u.day)

# %% [markdown]
# The orbit shrinks by about 370 m a day. The density models disagree by
# tens of percent, a real uncertainty of drag predictions:

# %%
rates = {}
for model in ("hp", "dtm", "msis"):
    one_day = tell.propagate(
        leo, three_days[:1441], forceenv=tell.dragforce(gravity, model),
        propagator="numerical", output="pvt",
    ).pvt()
    change = (one_day.kepler().elements["sma"] - no_drag[:1441].kepler().elements["sma"]).to(u.m)
    rates[model] = (np.polyfit(seconds[:1441], change.value, 1)[0] * u.m / u.s).to(u.m / u.day)
print("\n".join(f"{model:5} {rate:.0f}" for model, rate in rates.items()))

# %% [markdown]
# ### Drag in relative coordinates
#
# Where does drag put the spacecraft? The LVLH frame of the
# {doc}`Relative motion <relative_motion>` tutorial answers this, with the
# drag-free spacecraft as the reference:

# %%
relative = tell.lvlh(dragged, no_drag, tell.siunits)
offset = relative.position_vector.to(u.km)

fig, ax = plt.subplots()
ax.plot(offset[:, 1], offset[:, 0])
ax.set_xlabel("Along-track S (km)")
ax.set_ylabel("Radial R (km)")
plt.show()
offset[-1]

# %% [markdown]
# The spacecraft with drag ends up about 250 km *ahead*, not behind. This is
# the drag paradox: drag lowers the orbit, and a lower orbit is faster. For
# a semimajor axis falling at a steady rate $\dot a$, the mean motion
# rises, and the along-track lead grows with the square of the time,
#
# $$S \approx -\tfrac{3}{4}\, n\, \dot a\, t^2.$$
#
# Radially, the spacecraft is lower by the decay $\dot a\,t$, plus the
# curvature of the LVLH coordinates, $S^2 / 2a$, from the
# {doc}`Relative motion <relative_motion>` tutorial:

# %%
t = seconds[-1] * u.s
n_leo = (2 * np.pi * u.rad / leo.elements["period"]).to(1 / u.s, u.dimensionless_angles())
a_leo = leo.elements["sma"]
along_track = (-0.75 * n_leo * decay * t**2).to(u.km)
radial = (decay * t - along_track**2 / (2 * a_leo)).to(u.km)
print(f"along-track: {offset[-1, 1]:.1f} propagated, {along_track:.1f} predicted")
print(f"radial:      {offset[-1, 0]:.2f} propagated, {radial:.2f} predicted")
np.testing.assert_allclose(offset[-1, 1], along_track, rtol=0.02)
np.testing.assert_allclose(offset[-1, 0], radial, rtol=0.05)

# %% [markdown]
# Spacecraft flying in formation, with different ballistic coefficients, drift
# apart this way; the
# {doc}`Sensitivity to force-model parameters <force_model_sensitivity>`
# tutorial shows how to predict it from the drag-coefficient Jacobian.

# %% [markdown]
# (integrator-tolerances)=
# ## Integrator tolerances
#
# The numerical and DSST propagators take adaptive steps, chosen to keep an
# estimate of the error at each step within a tolerance.
# {py:class}`~tellurion.IntegratorOptions` sets it through
# `position_tolerance`, along with the minimum, maximum and initial steps.
# The tolerance is a per-step setting, not a bound on the final error, so
# check what a choice gives: tighten it until the result stops changing.
# Here is one day of `leo1` with drag, compared with the default tolerance,
# 1 µm:

# %%
def one_day(tolerance):
    return tell.propagate(
        leo, 1 * u.day, forceenv=with_drag, propagator="numerical",
        integrator_options=tell.IntegratorOptions(position_tolerance=tolerance),
        output="pvt",
    ).final_state


finest = one_day(1 * u.um)
tolerances = [10, 1, 0.1, 0.01, 0.001, 0.0001, 0.00001] * u.m
errors = u.Quantity(
    [
        np.linalg.norm(one_day(tolerance).position_vector - finest.position_vector)
        for tolerance in tolerances
    ]
)
for tolerance, error in zip(tolerances, errors, strict=True):
    print(f"tolerance {tolerance.to(u.mm):>10}: error {error.to(u.m):.3g}")

# %%
assert errors[0] > 1 * u.km
assert np.all(np.diff(errors) < 0)
assert errors[-1] < 1 * u.cm

# %% [markdown]
# The error falls steadily as the tolerance tightens, at a little cost in
# run time. How much a tolerance leaves depends on the orbit, the forces and
# the time span: here 1 mm, the default before Tellurion 0.2.3, leaves a few
# centimeters after a day, and with a 20 × 20 field instead about a meter,
# where 1 µm leaves less than a tenth of a millimeter. With drag, though,
# tightening below about 0.1 mm stops helping: the results then differ by a
# few millimeters however tight the tolerance. So set the tolerance
# explicitly when the accuracy matters, and check it this way. A tighter
# tolerance reduces only the integration error: the force model, here the
# atmosphere's density, is usually far less certain.
#
# ## Next
#
# - {doc}`Sensitivity to force-model parameters <force_model_sensitivity>`: the
#   state transition matrix with these forces, and the sensitivity to the drag
#   coefficient.
# - {doc}`Events and lifetime <events_lifetime>`: stopping when drag brings the
#   orbit down.
# - {doc}`Mean and osculating elements <mean_osculating>`: DSST, mean elements
#   and the slow changes they reveal.
# - {doc}`Normalized gravity coefficients <gravity_coefficients>`: the
#   coefficients behind the gravity field's degree and order.
#
# The [Force Environments](https://tellurion.readthedocs.io/en/production/prop.html#force-environments)
# and [Numerical Controls](https://tellurion.readthedocs.io/en/production/prop.html#prop-numerical-controls)
# sections of the user guide cover these options in more detail.
