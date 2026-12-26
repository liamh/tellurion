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
# # Earth-fixed output and ground tracks
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/ground_tracks.ipynb)
#
# Propagation works in an inertial frame, but people on the ground want to
# know where a spacecraft is over the Earth: the latitude and longitude
# beneath it, its *ground track*, and its altitude. This tutorial converts
# propagated states to the rotating Earth, plots ground tracks, and checks
# what they show against the Earth's rotation, its shape and the frames of
# the {doc}`Frames and time <frames_time>` tutorial. It follows that tutorial
# and {doc}`Propagation basics <propagation_basics>`.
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
# ## From inertial to Earth-fixed
#
# Propagate the ISS-like sample orbit `leo1` for three orbits, every 30
# seconds, with the Earth's $J_2$:

# %%
leo = tell.sample_orbit("leo1")
period = leo.elements["period"]
times = np.arange(0, 3 * period.to_value(u.s), 30) * u.s
result = tell.propagate(
    leo, times, forceenv=tell.setgravity(2, 0), propagator="numerical", output="pvt"
)
states = result.pvt()
states.frame

# %% [markdown]
# The states are in EME2000, an inertial frame. The Earth-fixed frame, ITRF,
# rotates with the Earth; `transform_to` rotates each state at its own
# epoch:

# %%
itrf = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)
earth_fixed = states.transform_to(itrf)
inertial_speed = np.linalg.norm(states.velocity_vector[0])
ground_speed = np.linalg.norm(earth_fixed.velocity_vector[0])
inertial_speed.to(u.km / u.s), ground_speed.to(u.km / u.s)

# %% [markdown]
# The position is the same point in space, written in rotating axes. The
# velocity is relative to the rotating Earth, so it differs from the
# inertial velocity: the Earth's surface moves eastward at up to 0.46 km/s,
# and `leo1` moves eastward too.

# %% [markdown]
# ## Latitude, longitude and altitude
#
# {py:func}`~tellurion.earth_fixed_to_geodetic` gives the geodetic latitude,
# longitude and altitude of each state, transforming to ITRF itself:

# %%
track = tell.earth_fixed_to_geodetic(states)
latitude, longitude, altitude = (
    track["latitude"].to(u.deg), track["longitude"].to(u.deg), track["altitude"].to(u.km)
)
track[:3]

# %% [markdown]
# These are *geodetic* coordinates, measured on the Earth's reference
# ellipsoid: latitude is the angle between the local vertical and the
# equator, and altitude is the height above the ellipsoid, along that
# vertical. They are what maps and GPS receivers use.

# %% [markdown]
# ## The ground track
#
# Plotting latitude against longitude gives the ground track. The longitude
# wraps from 180° to −180° as the track crosses the antimeridian, so a plain
# line plot would draw a line across the whole map there. The line has to be
# broken at each wrap: {py:func}`~tellurion.plot.plot_groundtrack` does that,
# with {py:func}`~tellurion.plot.split_at_antimeridian`. It marks the start
# with a circle and the end with a square, and `revolutions=True` draws each
# orbit in its own shade, from light for the first to dark for the last:

# %%
ax = tplot.plot_groundtrack(states, revolutions=True)
ax.set_title("leo1, three orbits")
plt.show()

# %% [markdown]
# Here are the first wrap's points from `split_at_antimeridian`: the last
# point before it, a point on the edge of the map, a NaN, where Matplotlib
# leaves a gap, a point on the other edge, and the first point after it. The
# latitude at the edges is interpolated:

# %%
lon, lat = tplot.split_at_antimeridian(longitude, latitude)
gap = np.flatnonzero(np.isnan(lon))[0]
np.column_stack([lon, lat])[gap - 2 : gap + 3]

# %% [markdown]
# Three things stand out, and each can be checked.
#
# ### The track moves west
#
# Each orbit's track, a shade darker, lies west of the one before, because
# the Earth turns eastward beneath the orbit. In one orbit the Earth turns
# through $\omega_E P$; meanwhile $J_2$ turns the orbit's plane westward, at the
# node rate $\dot\Omega$ of the
# {doc}`Numerical propagation and perturbations <numerical_propagation>`
# tutorial, so the shift is $(\omega_E - \dot\Omega) P$. Find where the
# track crosses the equator northward, the *ascending node*:

# %%
lat_deg, lon_deg = latitude.value, longitude.value
crossing = np.flatnonzero((lat_deg[:-1] < 0) & (lat_deg[1:] >= 0))
fraction = -lat_deg[crossing] / (lat_deg[crossing + 1] - lat_deg[crossing])
step = (lon_deg[crossing + 1] - lon_deg[crossing] + 180) % 360 - 180
node_longitudes = (lon_deg[crossing] + fraction * step) * u.deg
shift = np.diff(node_longitudes)

earth_rate = 7.2921150e-5 * u.rad / u.s
R, J2 = 6378.1363 * u.km, 1.0826e-3
a, i = leo.elements["sma"], leo.elements["inc"]
n = ((tell.DEFAULT_EARTH_MU / a**3) ** 0.5).to(1 / u.s) * u.rad
node_rate = -1.5 * n * J2 * (R / a) ** 2 * np.cos(i)
predicted = -((earth_rate - node_rate) * period).to(u.deg)
print(f"shift per orbit: {shift.mean():.3f} propagated, {predicted:.3f} predicted")
np.testing.assert_allclose(shift.to_value(u.deg), predicted.to_value(u.deg), rtol=0.002)

# %% [markdown]
# The small remaining difference is because $J_2$ also changes the time
# between ascending nodes slightly from the Keplerian period.
#
# ### The track reaches the inclination
#
# The track's highest latitude is the orbit's inclination, 55°, or slightly
# more: the inclination is measured from the Earth's center, while geodetic
# latitude is measured from the local vertical, which on the flattened Earth
# doesn't point at the center.

# %%
assert 55 * u.deg < latitude.max() < 55.2 * u.deg
latitude.max()

# %% [markdown]
# ### A circular orbit's altitude varies
#
# `leo1` is a circular orbit 350 km above the equator, yet its altitude
# isn't constant:

# %%
fig, ax = plt.subplots()
ax.plot(latitude.value, altitude.value, ".", markersize=2)
ax.set_xlabel("Latitude (degrees)")
ax.set_ylabel("Altitude (km)")
plt.show()

# %% [markdown]
# Most of the variation is the Earth's shape. The ellipsoid's radius falls
# from 6378 km at the equator by about $R f \sin^2\varphi$ toward the poles,
# where $f \approx 1/298$ is its flattening, so a spacecraft at a constant
# distance from the center is about 21 km higher over the poles than over
# the equator. Without $J_2$, which also makes the orbit's radius vary a
# little, the altitude follows this closely:

# %%
two_body = tell.propagate(leo, times, propagator="keplerian", output="pvt")
two_body_track = tell.earth_fixed_to_geodetic(two_body.pvt())
sin2 = np.sin(two_body_track["latitude"]) ** 2
slope, intercept = np.polyfit(sin2.value, two_body_track["altitude"].to_value(u.km), 1)
flattening_term = (R / 298.257).to_value(u.km)
print(f"altitude ≈ {intercept:.1f} + {slope:.1f} sin²(latitude) km;"
      f" R f = {flattening_term:.1f} km")
np.testing.assert_allclose(slope, flattening_term, rtol=0.05)

# %% [markdown]
# The {doc}`Events and lifetime <events_lifetime>` tutorial's altitude limit
# uses this same geodetic altitude.

# %% [markdown]
# ## Other orbits
#
# A geostationary satellite stays over one longitude, and a GPS-like
# satellite in a semisynchronous orbit, two revolutions per sidereal day,
# retraces the same track every sidereal day. Here are the sample orbits
# `geo1` and `gps1`, with two-body motion, for a day:

# %%
day = np.arange(0, 86401, 120) * u.s
tracks = {}
ax = None  # the first track makes the axes, and the second draws on them
# The circles mark the starts: geo1's whole track is close to one point.
# Both tracks end where they start, so there's no end marker.
for name in ("geo1", "gps1"):
    orbit = tell.propagate(
        tell.sample_orbit(name), day, propagator="keplerian", output="pvt"
    )
    tracks[name] = tell.earth_fixed_to_geodetic(orbit.pvt())

    ax = tplot.plot_groundtrack(orbit, ax=ax, end_marker=False, label=name)

ax.legend()
ax.set_title("geo1 and gps1, one day")
plt.show()

# %% [markdown]
# The GPS-like track repeats after one sidereal day, 23 h 56 min 4 s:

# %%
gps = tell.sample_orbit("gps1")
repeat = tell.propagate(gps, [0, 1] * u.sday, propagator="keplerian", output="pvt")
ends = tell.earth_fixed_to_geodetic(repeat.pvt())
drift = (ends["longitude"][1] - ends["longitude"][0]).to(u.deg)
assert abs(drift) < 0.01 * u.deg
drift

# %% [markdown]
# The geostationary satellite barely moves in longitude, but it does drift
# north and south of the equator, by about 0.15°:

# %%
geo = tracks["geo1"]
print(f"longitude {geo['longitude'].min():.4f} to {geo['longitude'].max():.4f},"
      f" latitude up to {np.abs(geo['latitude']).max():.3f}")
assert np.ptp(geo["longitude"]) < 0.01 * u.deg
assert 0.1 * u.deg < np.abs(geo["latitude"]).max() < 0.2 * u.deg

# %% [markdown]
# That is a matter of frames. `geo1` is equatorial in EME2000, whose equator
# is the Earth's equator of 1 January 2000. Precession has tilted the
# Earth's equator since, by about 0.15° by 2026, so an orbit in the old
# equator's plane is inclined to the new one. A real geostationary
# satellite is kept in the Earth's current equator by station-keeping.
#
# ## In practice
#
# - States must carry a frame, as propagated states do; an untagged state
#   is rejected rather than guessed.
# - Altitudes are above the IERS 2010 ellipsoid by default; pass
#   `earth_model="wgs84"` for WGS84, and match the force environment's
#   `earth_model` if it isn't the default. The two differ by about 0.4 m.
# - {py:func}`~tellurion.geoid_height` gives the height of the geoid, "sea
#   level", above the ellipsoid, for heights above sea level.
# - To keep the track with a table of states, add it as a column:
#   `table["lla"] = track`.
#
# ## Next
#
# - {doc}`Propagating published element sets (TLE and SGP4) <sgp4>`: ground
#   tracks of real satellites from their published elements.
#
# The [Earth-Fixed States and Ground Track](https://tellurion.readthedocs.io/en/production/prop.html#prop-earth-fixed)
# and [Geodetic Coordinates](https://tellurion.readthedocs.io/en/production/posvel.html#geodetic-coordinates)
# sections of the user guide cover these in more detail.
