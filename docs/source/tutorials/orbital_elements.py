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
# # Orbital elements and conversion
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/orbital_elements.ipynb)
#
# A position and velocity say where a spacecraft is and how it is moving.
# *Orbital elements* describe the same thing as the orbit itself: its size,
# shape and orientation, and where on it the spacecraft is. This tutorial shows
# how to define element sets in Tellurion, convert them to and from states, and
# choose between the kinds of elements. It follows the
# {doc}`Orbital state <orbital_state>` tutorial.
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
import numpy as np

import tellurion as tell

# %% [markdown]
# ## Keplerian elements
#
# The classical, or Keplerian, elements are six numbers:
#
# | Name | Element | Describes |
# | --- | --- | --- |
# | `sma` | semimajor axis | size |
# | `ecc` | eccentricity | shape |
# | `inc` | inclination | tilt of the orbit plane to the equator |
# | `argper` | argument of perigee | where the perigee is, measured in the orbit plane from the ascending node |
# | `raan` | right ascension of the ascending node | where the orbit crosses the equator northbound |
# | `ma` | mean anomaly | where the spacecraft is on the orbit |
#
# {py:func}`~tellurion.kepler` makes an {py:class}`~tellurion.ElementSetT`
# from a dictionary of elements and an epoch. This is the elliptical orbit
# from the {doc}`Orbital state <orbital_state>` tutorial:

# %%
epoch = tell.abstime("2026-01-01 08:05:00")
orbit = tell.kepler(
    {
        "sma": 16583.1366 * u.km,
        "ecc": 0.6057358292519884,
        "inc": 28.5 * u.deg,
        "argper": 0.0 * u.deg,
        "raan": 0.0 * u.deg,
        "ma": 0.0 * u.deg,
    },
    epoch,
)
orbit

# %% [markdown]
# `.elements` is a structured Quantity, like a state's `.cartesian`, and
# `.time` is the epoch. Besides the six elements, it holds quantities derived
# from them: the radius and altitude of perigee and apogee, the mean motion
# and the period.

# %%
orbit.elements.to_dict()

# %%
orbit.elements["period"].to(u.hour)

# %% [markdown]
# ## Converting to and from a state
#
# `.pvt()` converts an element set to a
# {py:class}`~tellurion.PositionVelocityT`. Mean anomaly 0° is perigee, and
# with `raan` and `argper` both 0° the perigee is on the $x$ axis: this is the
# state the {doc}`Orbital state <orbital_state>` tutorial started with.

# %%
state = orbit.pvt()
np.testing.assert_allclose(
    state.position_vector.to_value(u.km), [6538.1366, 0.0, 0.0], atol=1e-6
)
state

# %% [markdown]
# The state is tagged with its frame, EME2000: element sets have no frame of
# their own, and are taken to be in that Earth-centred inertial frame. (The
# {doc}`Frames and time <frames_time>` tutorial covers frames.)

# %%
state.frame

# %% [markdown]
# `.kepler()` converts a state back to elements, and gives the orbit we
# started with.

# %%
back = state.kepler()
for name in ("sma", "ecc", "inc", "ma"):
    np.testing.assert_allclose(
        back.elements[name].value, orbit.elements[name].value, atol=1e-9
    )
back.elements.to_dict()

# %% [markdown]
# ## Other ways to give size and shape
#
# An orbit's size and shape can be given by any two independent quantities,
# whichever is most natural; {py:func}`~tellurion.kepler` computes the rest.
# The names it accepts are:

# %%
tell.plane_names

# %% [markdown]
# Altitudes are often the natural choice for a low orbit. Here is one like
# the Hubble Space Telescope's, from its perigee and apogee altitudes.
# (Altitude here is the distance from the center minus the Earth's equatorial
# radius.)

# %%
hst_like = tell.kepler(
    {
        "altper": 525.0 * u.km,
        "altapo": 555.0 * u.km,
        "inc": 28.5 * u.deg,
        "argper": 40.0 * u.deg,
        "raan": 40.0 * u.deg,
        "ma": -30.0 * u.deg,
    },
    tell.abstime("2026-01-01 09:30:00"),
)
hst_like.elements["sma"], hst_like.elements["ecc"], hst_like.elements["period"]

# %% [markdown]
# Mean motion, in revolutions per sidereal day, is the natural choice for a
# geostationary orbit, which turns with the Earth:

# %%
geo = tell.kepler(
    {
        "memo": 1.0 * u.rev / u.sday,
        "ecc": 0.0,
        "inc": 0.0 * u.deg,
        "argper": 120.0 * u.deg,
        "raan": 0.0 * u.deg,
        "ma": 0.0 * u.deg,
    },
    tell.abstime("2026-01-01 20:30:00"),
)
geo.elements["sma"]

# %% [markdown]
# {py:func}`~tellurion.sma` makes the same conversion on its own, to a
# semimajor axis or an altitude. A geostationary transfer orbit has its
# perigee low and its apogee at geostationary altitude:

# %%
geo_altitude = tell.sma(1.0, altitude=True)
gto = tell.kepler(
    {
        "altper": 350 * u.km,
        "altapo": geo_altitude,
        "inc": 0.0 * u.deg,
        "argper": 120.0 * u.deg,
        "raan": 0.0 * u.deg,
        "ma": 90.0 * u.deg,
    },
    tell.abstime("2026-01-01 05:55:00"),
)
geo_altitude, gto.elements["ecc"]

# %% [markdown]
# More than two may be given, but they must agree:

# %%
try:
    tell.kepler(
        {
            "sma": 7000 * u.km,
            "ecc": 0.01,
            "altper": 900 * u.km,
            "inc": 0 * u.deg,
            "argper": 0 * u.deg,
            "raan": 0 * u.deg,
            "ma": 0 * u.deg,
        }
    )
except ValueError as error:
    print(error)

# %% [markdown]
# ## Mean and true anomaly
#
# The last element says where the spacecraft is on the orbit. The *true
# anomaly* `ta` is the angle from perigee to the spacecraft, seen from the
# Earth's center. The *mean anomaly* `ma` is an angle that grows at a
# constant rate, once round per orbit, which makes it easy to step through
# time; for a circular orbit the two are equal. Either may be given:

# %%
quarter = tell.kepler(
    {
        "sma": 16583.1366 * u.km,
        "ecc": 0.6057358292519884,
        "inc": 28.5 * u.deg,
        "argper": 0.0 * u.deg,
        "raan": 0.0 * u.deg,
        "ta": 90.0 * u.deg,
    },
    epoch,
)
quarter.elements["ta"]

# %% [markdown]
# On this eccentric orbit the spacecraft moves fast near perigee, so it has
# swept 90° of true anomaly when only about 25° of mean anomaly, a fourteenth
# of the period, has passed. A state converts to elements with the mean
# anomaly by default; `mean_time_element=False` gives the true anomaly.

# %%
quarter_state = quarter.pvt()
quarter_state.kepler().elements["ma"], quarter_state.kepler(
    mean_time_element=False
).elements["ta"]

# %% [markdown]
# ## Angle ranges and checks
#
# Every angle except the inclination is returned in [0°, 360°), whatever it
# was given as. The HST-like orbit was given a mean anomaly of −30°:

# %%
hst_like.elements["ma"]

# %% [markdown]
# Element sets are checked when they are made: a missing or unknown element,
# a value in the wrong kind of unit, or an inclination outside [0°, 180°]
# raises `ValueError`.

# %%
for bad in ({"inc": 200 * u.deg}, {"inc": 28.5 * u.m}):
    try:
        tell.kepler(
            {
                "sma": 7000 * u.km,
                "ecc": 0.01,
                "argper": 0 * u.deg,
                "raan": 0 * u.deg,
                "ma": 0 * u.deg,
            }
            | bad
        )
    except ValueError as error:
        print(error)

# %% [markdown]
# ## Equinoctial and circular elements
#
# Keplerian elements break down in two common cases. On a circular orbit
# there is no perigee, so `argper` and the anomaly are undefined; on an
# equatorial orbit there is no ascending node, so `raan` is undefined. Small
# changes to a nearly circular or nearly equatorial orbit then make large
# jumps in those elements. Two other kinds of elements avoid this.
#
# **Equinoctial elements** have no singularity at zero eccentricity or zero
# inclination. `ex` and `ey` give the eccentricity and the direction of
# perigee, `hx` and `hy` the tilt and direction of the orbit plane, and the
# mean longitude `ml` the position. For the geostationary orbit, circular and
# equatorial, they are all well defined:

# %%
geo_equinoctial = geo.pvt().equinoctial()
geo_equinoctial.elements.to_dict()

# %% [markdown]
# **Circular elements** keep the familiar `inc` and `raan`, and replace the
# eccentricity, perigee and anomaly with `cex`, `cey` and the mean argument
# of latitude `mla`, measured from the ascending node. They suit orbits that
# are nearly circular but inclined, such as the ISS's:

# %%
iss_like = tell.kepler(
    {
        "altper": 350 * u.km,
        "altapo": 350 * u.km,
        "inc": 55.0 * u.deg,
        "argper": 120.0 * u.deg,
        "raan": 20.0 * u.deg,
        "ma": 30.0 * u.deg,
    },
    tell.abstime("2026-01-01 05:55:00"),
)
iss_circular = iss_like.pvt().circular()
iss_circular.elements.to_dict()

# %% [markdown]
# The ISS-like orbit's `argper` (120°) and `ma` (30°) can't be told apart on
# a circular orbit, but their sum can: the mean argument of latitude is
# 150°.

# %%
np.testing.assert_allclose(iss_circular.elements["mla"].to_value(u.deg), 150.0)

# %% [markdown]
# Every kind of element set converts to a state with `.pvt()`, and the
# predicates {py:func}`~tellurion.iskepels`, {py:func}`~tellurion.isequels`
# and {py:func}`~tellurion.iscircels` say which kind a set is:

# %%
for elements in (geo, geo_equinoctial, iss_circular):
    print(
        tell.iskepels(elements),
        tell.isequels(elements),
        tell.iscircels(elements),
    )

# %%
np.testing.assert_allclose(
    geo_equinoctial.pvt().position_vector.to_value(u.km),
    geo.pvt().position_vector.to_value(u.km),
    atol=1e-6,
)

# %% [markdown]
# **Choosing elements:**
#
# | Orbit | Elements |
# | --- | --- |
# | Any eccentricity and inclination, away from the special cases | Keplerian |
# | Nearly circular (`ecc` ≲ 0.01) and inclined | circular |
# | Nearly equatorial (`inc` ≲ 1°), or both | equinoctial |

# %% [markdown]
# ## Reading element values
#
# {py:func}`~tellurion.elementval` reads elements from any representation: an
# element set of any kind, or a state. With a list of names it returns a list.

# %%
tell.elementval(state, ["altper", "altapo", "period"])

# %%
tell.elementval(iss_circular, "sma")

# %% [markdown]
# ## Series of element sets
#
# Element values may be arrays, with one time per value. On a two-body orbit
# only the mean anomaly changes with time, growing at the mean motion, so a
# series of element sets with advancing mean anomaly traces the orbit. These
# are the hourly states of the {doc}`Orbital state <orbital_state>` tutorial:

# %%
times = tell.abstime(np.arange(6) * u.hour, epoch)
mean_anomaly = (orbit.elements["memo"] * (times - epoch)).to(u.deg)
orbit_series = tell.kepler(
    {
        "sma": orbit.elements["sma"],
        "ecc": orbit.elements["ecc"],
        "inc": orbit.elements["inc"],
        "argper": orbit.elements["argper"],
        "raan": orbit.elements["raan"],
        "ma": mean_anomaly,
    },
    times,
)
states = orbit_series.pvt()
np.linalg.norm(states.position_vector, axis=-1)

# %% [markdown]
# Advancing the mean anomaly like this is all that two-body (Keplerian)
# propagation does; the {doc}`Propagation basics <propagation_basics>` tutorial
# does it, and much more, with {py:func}`~tellurion.propagate`.
#
# {py:func}`~tellurion.tselements` computes elements over an ephemeris table.
# The perigee and apogee altitudes stay fixed while the true anomaly grows,
# fastest near perigee:

# %%
tell.tselements(states.ephemeris(), ["altper", "altapo", "ta"])

# %% [markdown]
# ## Sample orbits
#
# Several orbits in this tutorial are Tellurion's *sample orbits*, the fixed
# set of named orbits that the tutorials and tests share:
# the elliptical orbit is `ell2`, the HST-like orbit `leo2`, the
# geostationary orbit `geo1`, the transfer orbit `ell1` and the ISS-like
# orbit `leo1`. {py:func}`~tellurion.sample_orbit` gives each one:

# %%
for name, built in (
    ("ell2", orbit),
    ("leo2", hst_like),
    ("geo1", geo),
    ("ell1", gto),
    ("leo1", iss_like),
):
    sample = tell.sample_orbit(name)
    for field in sample.elements.dtype.names:
        np.testing.assert_allclose(
            sample.elements[field].value, built.elements[field].value, rtol=1e-9
        )
    assert sample.time == built.time
    print(f"{name:5} {tell.SAMPLE_ORBITS[name]}")

# %% [markdown]
# ## Next
#
# - {doc}`Frames and time <frames_time>`: tag states with their reference
#   frame, transform between frames, and use other time scales.
# - {doc}`Propagation basics <propagation_basics>`: propagate an orbit to other
#   times.
#
# The [Orbital Elements](https://tellurion.readthedocs.io/en/production/element.html)
# user guide covers everything here in more detail.
