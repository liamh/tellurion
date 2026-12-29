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
# # Normalized gravity coefficients
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/gravity_coefficients.ipynb)
#
# Textbooks describe the Earth's gravity field with *unnormalized*
# coefficients, such as the famous $J_2$. Gravity models and propagators,
# Orekit among them, use *fully normalized* coefficients instead. This
# tutorial looks at both forms in the gravity model Tellurion propagates
# with, checks the factor that relates them, and shows why the normalized
# form is the only one that works for a detailed model: the unnormalized
# coefficients become too small for a computer to hold. It uses
# `tellurion.teach`, Tellurion's module of teaching tools, and goes with
# the {doc}`Numerical propagation <numerical_propagation>` tutorial, where
# the gravity field's degree and order are chosen.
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
import math

import astropy.units as u
import numpy as np

import tellurion.teach as teach

# %% [markdown]
# ## The coefficients
#
# The gravitational potential outside the Earth, at distance $r$, latitude
# $\phi$ and longitude $\lambda$, is a sum of spherical harmonics:
#
# $$
# U = \frac{\mu}{r} \left[ 1 + \sum_{n=2}^{\infty} \sum_{m=0}^{n}
#     \left( \frac{R}{r} \right)^n P_{nm}(\sin\phi)
#     \left( C_{nm} \cos m\lambda + S_{nm} \sin m\lambda \right) \right]
# $$
#
# where $\mu$ is the Earth's gravitational parameter, $R$ its equatorial
# radius and $P_{nm}$ the associated Legendre functions. Each degree $n$
# and order $m$ has a pair of coefficients, $C_{nm}$ and $S_{nm}$. The
# terms with $m = 0$, the *zonal* terms, depend only on latitude, and are
# often written $J_n = -C_{n0}$.
#
# {py:func}`~tellurion.teach.gravity_coefficients` gives the coefficients
# of the model Tellurion uses, EIGEN-6S, up to a chosen degree and order,
# in both forms: `C` and `S`, unnormalized, and `C_normalized` and
# `S_normalized`, as the model and Orekit store them:

# %%
table = teach.gravity_coefficients(4)
table

# %% [markdown]
# The table's `meta` holds the $\mu$ and $R$ that go with the
# coefficients:

# %%
print(table.meta["mu"].to(u.km**3 / u.s**2), table.meta["radius"].to(u.km))

# %% [markdown]
# The first row is $J_2$, the Earth's equatorial bulge, more than 400 times
# larger than any other coefficient:

# %%
j2 = -table["C"][0]
print(f"J2 = {j2:.6e}")
assert abs(j2 - 1.0826e-3) < 1e-7
others = np.abs(np.concatenate([table["C"][1:], table["S"]]))
assert j2 > 400 * others.max()

# %% [markdown]
# ## The normalization factor
#
# The two forms differ by a factor that depends only on the degree and
# order:
#
# $$
# N_{nm} = \sqrt{\frac{(2 - \delta_{0m})(2n + 1)(n - m)!}{(n + m)!}},
# \qquad C_{nm} = N_{nm} \bar C_{nm}, \quad S_{nm} = N_{nm} \bar S_{nm}
# $$
#
# where $\bar C_{nm}$ and $\bar S_{nm}$ are the normalized coefficients and
# $\delta_{0m}$ is 1 for zonal terms and 0 otherwise. It makes each
# normalized harmonic, $N_{nm}P_{nm}$, average to one in square over the
# sphere. For $J_2$, $N_{20} = \sqrt 5$, so $\bar C_{20} = -J_2/\sqrt 5$:

# %%
print(f"C20 normalized = {table['C_normalized'][0]:.6e}, "
      f"-J2/sqrt(5) = {-j2 / math.sqrt(5):.6e}")
assert math.isclose(table["C_normalized"][0], -j2 / math.sqrt(5), rel_tol=1e-14)

# %% [markdown]
# The table's `factor` column is $N_{nm}$. Compute it from the formula for
# every row, and check that it turns each normalized coefficient into the
# unnormalized one Orekit gives:

# %%
def factor(n, m):
    """N_nm, from the formula."""
    delta = 1 if m == 0 else 0
    return math.sqrt((2 - delta) * (2 * n + 1)
                     * math.factorial(n - m) / math.factorial(n + m))


by_formula = [factor(n, m) for n, m in zip(table["n"], table["m"])]
np.testing.assert_allclose(table["factor"], by_formula, rtol=1e-14)
np.testing.assert_allclose(table["C"], table["C_normalized"] * table["factor"],
                           rtol=1e-13)
np.testing.assert_allclose(table["S"], table["S_normalized"] * table["factor"],
                           rtol=1e-13, atol=1e-30)

# %% [markdown]
# ## Higher degrees
#
# The factor has $(n + m)!$ under a square root in its denominator, so at
# a high order it becomes very small. Take the model to degree 86, and
# compare, at each of a few degrees, the factor's range and the two forms
# of the coefficient at $m = n$:

# %%
table = teach.gravity_coefficients(86)
for n in (2, 10, 30, 60, 86):
    row = table[table["n"] == n]
    print(f"degree {n:2}: factor {row['factor'].min():.0e} to "
          f"{row['factor'].max():4.1f}; at m = n, C {abs(row['C'][-1]):.0e}, "
          f"C normalized {abs(row['C_normalized'][-1]):.0e}")

# %% [markdown]
# Over the whole table, the normalized coefficients span about 9 powers of
# ten, and the unnormalized ones about 160:

# %%
def decades(values):
    """How many powers of ten the nonzero values span."""
    values = np.abs(values[values != 0])
    return math.log10(values.max() / values.min())


spans = {name: decades(np.concatenate([table[name], table[name.replace("C", "S")]]))
         for name in ("C", "C_normalized")}
print(f"unnormalized: {spans['C']:.0f} powers of ten; "
      f"normalized: {spans['C_normalized']:.0f}")
assert spans["C_normalized"] < 10 < 150 < spans["C"]

# %% [markdown]
# The normalized coefficients all have about the size of the features
# they describe, while the unnormalized ones carry the factor's enormous
# range, which says nothing about the Earth.
#
# ## Too small for a float
#
# A double-precision float, the number type of NumPy, Java and Orekit,
# can't hold a number below about $10^{-308}$; below about $10^{-324}$
# it is zero:

# %%
print(np.finfo(float).tiny, np.nextafter(0, 1))

# %% [markdown]
# Already at degree 86 the unnormalized coefficients are near
# $10^{-164}$, and they lose precision in the steps that compute them:
# from degree 87, Orekit's unnormalized coefficients no longer match the
# normalized ones times the factor, and from degree 90 Orekit refuses to
# give them at all. `gravity_coefficients` stops at degree 86, the last at
# which the two forms agree to $10^{-12}$:

# %%
try:
    teach.gravity_coefficients(90)
except ValueError as error:
    print(error)

# %% [markdown]
# Further on, even the factor itself can't be held. The factorials alone
# overflow a float near $170!$, so compute $\log_{10} N_{nn}$ with the
# logarithm of the gamma function, $\ln n! = \ln\Gamma(n + 1)$:

# %%
def log10_factor(n, m):
    """log10 of N_nm, without computing the factorials."""
    delta = 1 if m == 0 else 0
    log_ratio = math.lgamma(n - m + 1) - math.lgamma(n + m + 1)
    return (math.log10((2 - delta) * (2 * n + 1)) + log_ratio / math.log(10)) / 2


for n in (86, 150, 180, 240):
    print(f"degree {n}: N_nn = 10^{log10_factor(n, n):.0f}")
assert math.isclose(log10_factor(86, 86), math.log10(table["factor"][-1]),
                    rel_tol=1e-12)
assert log10_factor(180, 180) < math.log10(np.finfo(float).tiny)

# %% [markdown]
# By degree 180 the factor is below the smallest float, so the
# unnormalized coefficients there would all be zero. The model Tellurion
# bundles goes to degree 240, and others, such as EGM2008, to degree 2190.
# Their coefficients exist only in normalized form, and propagators
# compute the field with normalized Legendre functions to match. The
# unnormalized form is the textbooks' for low degrees, where it gives
# simple formulas, such as those for $J_2$'s effects on an orbit.
#
# ## A slowly changing field
#
# The Earth's gravity field changes slowly, as mass moves within and on
# it, and EIGEN-6S includes some of those changes. Its
# coefficients are given at a reference epoch, and `time=` evaluates them
# at another:

# %%
print("reference epoch", teach.gravity_coefficients(2).meta["reference_epoch"].iso)
years = (2005, 2015, 2025)
j2s = [-teach.gravity_coefficients(2, time=f"{year}-01-01T00:00:00")["C"][0]
       for year in years]
for year, value in zip(years, j2s):
    print(f"{year}: J2 = {value:.10e}")
rate = (j2s[-1] - j2s[0]) / (years[-1] - years[0])
print(f"change: {rate:.1e} a year")
assert 0 < abs(rate) < 1e-10

# %% [markdown]
# The change is in the seventh significant digit over twenty years, too
# small to matter for most orbits, but measurable with satellites such as
# GRACE.
#
# ## In practice
#
# - Propagators, and the gravity models they read, use fully normalized
#   coefficients; the unnormalized ones of the textbooks follow from them
#   with $C_{nm} = N_{nm} \bar C_{nm}$.
# - $J_n = -C_{n0} = -\sqrt{2n + 1}\,\bar C_{n0}$.
# - Normalized coefficients stay near the size of the features they
#   describe. Unnormalized ones span a range set by the factorials, and
#   lose precision in floating point from degree 87, in Orekit.
# - When you choose a gravity field's degree and order for a propagation,
#   you choose how many of these coefficients it uses.
#
# ## Next
#
# - {doc}`Numerical propagation <numerical_propagation>`: propagate with
#   the gravity field, and check $J_2$'s effects on an orbit.
# - The [Teaching tools](https://tellurion.readthedocs.io/en/production/teach.html)
#   user guide page covers `tellurion.teach`.
