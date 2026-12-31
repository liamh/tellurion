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
# # Locating a satellite from one station
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/station_geometry.ipynb)
#
# A ground station that tracks a satellite measures three things: the
# azimuth, the direction along the horizon; the elevation, the angle above
# it; and the range, the distance. Each measurement on its own leaves the
# satellite somewhere on a surface: a half-plane, a cone, a sphere. Two
# together narrow it to a line, and all three to a point. This application
# draws those surfaces on a CesiumJS globe, lets you switch them on and
# off, and checks that they meet where the satellite is. It uses
# `tellurion.teach`, Tellurion's teaching tools, which compute the geometry
# and draw it, the station and visibility events of the
# {doc}`Events and lifetime <events_lifetime>` tutorial, and the globe of
# the {doc}`Orbits on a 3D globe <visualizing_orbits>` tutorial.
#
# Run the cells in order. In Colab, use **File → Save a copy in Drive** to
# save changes; elsewhere, install Tellurion with its `viz` extra, using the
# [installation guide](https://tellurion.readthedocs.io/en/production/installation.html).

# %% tags=["remove-cell"]
#@title Install Tellurion in Colab { display-mode: "form" }
import os
import sys
import subprocess

if "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "tellurion[viz]"],
        check=True,
    )

# %% [markdown]
# ## Setup

# %%
import astropy.units as u
import numpy as np

import tellurion as tell
import tellurion.teach as teach

# %% [markdown]
# ## One observation
#
# Kokee Park, on Kauai, Hawaii, sees three passes of the sample orbit
# `leo2` in its first three revolutions. Propagate it in ephemeris mode,
# which keeps a trajectory to look up any time, recording when the station
# can see it:

# %%
kokee = tell.Station(
    tell.lla(22.13 * u.deg, -159.67 * u.deg, 1170 * u.m), "Kokee Park"
)
initial = tell.sample_orbit("leo2").pvt()
result = tell.propagate(
    initial, 290 * u.min, events={"visibility": [kokee]}, mode="ephemeris"
)
passes = result.events["visibility"]["Kokee Park"]
kinds = passes["Kokee Park visibility"]
rises, sets = passes.time[kinds == "ny"], passes.time[kinds == "yn"]
for up_, down in zip(rises, sets):
    print(up_.isot, "to", down.isot)
rise = rises[0]

# %% [markdown]
# Take a moment two minutes after the satellite first rises, low in the
# sky, and observe it from the station, as the station would measure it. The
# result has a row for each time, here only one, `[0]`:

# %%
when = rise + 2 * u.min
state = result.trajectory.at(when).states
observation = tell.state_to_observation(state, kokee)
azimuth, elevation, distance = (
    observation.obs[name][0] for name in ("azim", "elev", "range")
)
print(f"azimuth {azimuth:.2f}, elevation {elevation:.2f}, "
      f"range {distance.to(u.km):.1f}")

# %% [markdown]
# ## The station's frame
#
# A station given by latitude, longitude and altitude has a position only
# once it is placed on an ellipsoid, the Earth model, IERS 2010 by default,
# with its altitude read as height above the geoid ("above sea level", the
# default) or above the ellipsoid; see {ref}`earth-model` and
# {ref}`station-height`. The same ellipsoid then defines the station's
# frame.
#
# Azimuth is measured clockwise from north, and elevation up from the
# horizon, in the station's local frame: east $\hat e$ and north $\hat n$
# along the horizon, and up $\hat u$, perpendicular to the Earth's
# ellipsoid. At the station's geodetic latitude $\phi$ and longitude
# $\lambda$, in the Earth-fixed frame, ITRF:
#
# $$
# \hat e = (-\sin\lambda, \cos\lambda, 0), \quad
# \hat n = (-\sin\phi\cos\lambda, -\sin\phi\sin\lambda, \cos\phi), \quad
# \hat u = (\cos\phi\cos\lambda, \cos\phi\sin\lambda, \sin\phi)
# $$
#
# {py:func}`~tellurion.teach.station_axes` gives them, with the station's
# position:

# %%
axes = teach.station_axes(kokee)
print(f"latitude {axes.latitude:.4f}, longitude {axes.longitude:.4f}")
print("position", axes.position.to(u.km))
frame = np.array([axes.east, axes.north, axes.up])
np.testing.assert_allclose(frame @ frame.T, np.eye(3), atol=1e-15)

# %% [markdown]
# The station's frame is also a frame states can be transformed to,
# `kokee.frame`. There, the satellite's Cartesian coordinates are east,
# north and up from the station, and its spherical coordinates are the
# observation: azimuth, elevation and range, with the azimuth clockwise
# from north, 90° minus the spherical longitude:

# %%
local = state.transform_to(kokee.frame)
print(local.position_vector.to(u.km))
print(local.spherical)
for name in ("azim", "elev", "range"):
    assert abs(local.spherical[name] - observation.obs[name][0]) < 1e-9 * observation.obs[name].unit

# %% [markdown]
# Because the Earth is flattened, up isn't quite away from the Earth's
# center: the geodetic latitude, measured from the perpendicular to the
# ellipsoid, differs from the angle at the center:

# %%
outward = (axes.position / np.linalg.norm(axes.position)).value
tilt = np.degrees(np.arccos(axes.up @ outward)) * u.deg
print(f"up is {tilt.to(u.deg):.3f} from the direction away from the center")
assert 0.1 * u.deg < tilt < 0.2 * u.deg

# %% [markdown]
# ## Where the measurements meet
#
# Each measurement alone fixes a surface the satellite is on:
#
# - **Azimuth** fixes the vertical half-plane that rises from the station
#   toward that direction on the horizon.
# - **Elevation** fixes the cone around the station's zenith, with its tip
#   at the station, whose surface is at that angle above the horizon.
# - **Range** fixes the sphere around the station with that radius; only
#   the half above the station's horizon can hold a satellite the station
#   sees, so that's the half drawn.
#
# Azimuth $A$ and elevation $E$ together give a direction from the
# station, the line where the half-plane meets the cone:
#
# $$
# \hat d = \cos E \,(\sin A \,\hat e + \cos A \,\hat n) + \sin E \,\hat u
# $$
#
# Along it, the range $\rho$ picks out one point, where the line meets the
# sphere: the station's position plus $\rho \hat d$.
# {py:func}`~tellurion.teach.look_direction` gives $\hat d$:

# %%
line_of_sight = teach.look_direction(azimuth, elevation, axes)
point = axes.position + line_of_sight * distance.to(u.m)

# %% [markdown]
# That point is where the satellite is. Orekit's own conversion of the
# observation back to a position, {py:func}`~tellurion.observation_to_position`,
# agrees, and so does the satellite's state at that moment, to within a
# hundredth of a millimeter:

# %%
itrf = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)
from_orekit = tell.observation_to_position(observation).transform_to(itrf)
satellite = state.transform_to(itrf)
for label, position in (("observation_to_position", from_orekit),
                        ("satellite", satellite)):
    gap = np.linalg.norm(point - position.position_vector)
    print(f"{label}: {gap.to(u.mm):.2f}")
    assert gap < 1e-5 * u.m

# %% [markdown]
# ## Through the passes
#
# The station keeps measuring as the satellite crosses its sky, on each of
# its three passes. {py:func}`~tellurion.teach.station_geometry` observes it
# every 10 seconds from each rise to its set, and finds the direction and
# point at each time, as above:

# %%
geometry = teach.station_geometry(result, kokee)
for up_, down in geometry.passes:
    inside = (geometry.times >= up_) & (geometry.times <= down)
    print(f"{up_.isot[11:16]}: elevation up to "
          f"{geometry.elevation[inside].max():.1f}, range down to "
          f"{geometry.range[inside].min().to(u.km):.0f}")
# Never below the minimum elevation, but at the rises and sets, which
# Orekit finds to within a small time tolerance: there, to 2e-6°
assert geometry.elevation.min() >= kokee.minimum_elevation - 1e-5 * u.deg

# %% [markdown]
# The points are the satellite's positions through the passes:

# %%
truth = result.trajectory.at(geometry.times).states.transform_to(itrf).position_vector
worst = np.max(np.linalg.norm(geometry.points - truth, axis=1))
print(f"largest gap over the passes: {worst.to(u.mm):.3f}")
assert worst < 1e-5 * u.m

# %% [markdown]
# ## On the globe
#
# Each surface, and their meeting line and point, changes as the satellite
# moves: the half-plane swings around the station, the cone closes as the
# satellite climbs and opens as it sinks, and the sphere shrinks toward the
# closest approach and grows again. The geometry's `show` draws the orbit,
# the station, and all three surfaces with their intersections, in the
# Earth-fixed frame, where the station stays put. The clock starts at the
# observation above, two minutes into the pass:

# %%
geometry.show(start=when, name="leo2")

# %% [markdown]
# The blue half-plane, the green cone and the orange dome all pass
# through the satellite, at the yellow point; the white line is the
# direction where the plane and the cone meet. Press play: through the
# pass, the plane swings around the station, the cone narrows as the
# satellite climbs and widens as it sinks, and the sphere shrinks and
# grows, all meeting at the satellite until it sets and they disappear.
# They come back for the next two passes, about 1 h 40 min apart: drag the
# timeline to them. Turn the globe to see the station inside them.
#
# In a notebook, the tickboxes under the globe show and hide each surface,
# and their intersections appear as you add the second and third.
# With only one surface on, the satellite could be anywhere on it; that is
# what one measurement alone tells the station.
#
# The surfaces are CZML, sampled through the passes for CesiumJS to
# interpolate; `geometry.packets()` gives them, and the source of
# `tellurion.teach.station` shows how they're made.
#
# ## How errors move the point
#
# A real station measures each quantity with an error. An error in the
# range moves the point along the line of sight by the same amount, but an
# error in an angle moves it sideways by the range times the angle, in
# radians. At this range, a tenth of a degree in elevation moves it by
# almost two kilometers:

# %%
error = 0.1 * u.deg
moved = axes.position + teach.look_direction(azimuth, elevation + error, axes) * distance
shift = np.linalg.norm(moved - point)
expected = (distance * error.to_value(u.rad)).to(u.km)
print(f"0.1° of elevation moves the point {shift.to(u.km):.3f}; "
      f"range × angle {expected:.3f}")
np.testing.assert_allclose(shift.to_value(u.km), expected.value, rtol=1e-4)

# %% [markdown]
# That is why tracking stations that measure angles alone, such as optical
# telescopes, need several observations over a pass to find an orbit,
# while a radar's range pins the distance down at once.
#
# ## In practice
#
# - A station's azimuth and elevation are measured in its local frame of
#   east, north and up, with up perpendicular to the Earth's ellipsoid;
#   `station.frame` is that frame, whose spherical coordinates are azimuth,
#   elevation and range.
# - {py:func}`~tellurion.state_to_observation` and
#   {py:func}`~tellurion.observation_to_position` convert between states
#   and observations; the geometry here is what they compute.
# - Any shape CZML describes can join the viewer: make czml3 packets and
#   pass them to {py:func}`~tellurion.viz.show` or `viewer.add`, as
#   `tellurion.teach` does for these surfaces.
#
# ## Next
#
# - {doc}`Finding an orbit from tracking <orbit_determination>`: from a
#   station's measurements to an orbit.
# - {doc}`Orbits on a 3D globe <visualizing_orbits>`: more of the viewer.
# - {doc}`Normalized gravity coefficients <gravity_coefficients>`: another
#   tutorial built on `tellurion.teach`.
#
# The [Orbits in Cesium](https://tellurion.readthedocs.io/en/production/viz.html)
# user guide covers the viewer, and its stations' elevation masks; the
# [Teaching tools](https://tellurion.readthedocs.io/en/production/teach.html)
# page covers `tellurion.teach`.
