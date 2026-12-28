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
# off, and checks that they meet where the satellite is. It uses the
# station and visibility events of the
# {doc}`Events and lifetime <events_lifetime>` tutorial and the globe of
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
import czml3
import ipywidgets as widgets
import numpy as np
from astropy.time import Time
from IPython.display import display

import tellurion as tell
import tellurion.viz as viz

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
initial = tell.pvt(tell.sample_orbit("leo2"))
result = tell.propagate(
    initial, 290 * u.min, events={"visibility": [kokee]}, mode="ephemeris"
)
passes = result.events["visibility"]["Kokee Park"]
kinds = passes["Kokee Park visibility"]
rises, sets = passes.time[kinds == "ny"], passes.time[kinds == "yn"]
for up_, down in zip(rises, sets):
    print(up_.isot, "to", down.isot)
rise, set_ = rises[0], sets[0]

# %% [markdown]
# Take a moment two minutes after the satellite first rises, low in the
# sky, and observe it from the station, as the station would measure it:

# %%
when = rise + 2 * u.min
state = result.trajectory.at(when).states
observation = tell.state_to_observation(state, kokee)
azimuth, elevation, distance = (
    observation.obs[name] for name in ("azim", "elev", "range")
)
print(f"azimuth {azimuth:.2f}, elevation {elevation:.2f}, "
      f"range {distance.to(u.km):.1f}")

# %% [markdown]
# Azimuth is measured clockwise from north, and elevation up from the
# horizon, in the station's local frame: east, north and up, where up is
# perpendicular to the Earth's ellipsoid at the station. Here is that frame,
# and the station's position, in the Earth-fixed ITRF:

# %%
itrf = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)
site = tell.site_state(kokee, when).transform_to(itrf).position_vector.to_value(u.m)

geodetic = tell.earth_fixed_to_geodetic(site * u.m)
lat = geodetic["latitude"].to_value(u.rad)
lon = geodetic["longitude"].to_value(u.rad)
east = np.array([-np.sin(lon), np.cos(lon), 0])
north = np.array([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)])
up = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])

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
# Azimuth and elevation together give a direction from the station: the
# line where the half-plane meets the cone. Along it, the range picks out
# one point, where the line meets the sphere:

# %%
def direction(azimuth, elevation):
    """The unit vectors from the station toward azimuth and elevation."""
    az = np.asarray(azimuth.to_value(u.rad))[..., None]
    el = np.asarray(elevation.to_value(u.rad))[..., None]
    return np.cos(el) * (np.sin(az) * east + np.cos(az) * north) + np.sin(el) * up


line_of_sight = direction(azimuth, elevation)
point = site + line_of_sight * distance.to_value(u.m)

# %% [markdown]
# That point is where the satellite is. Orekit's own conversion of the
# observation back to a position, {py:func}`~tellurion.observation_to_position`,
# agrees, and so does the satellite's state at that moment, to within a
# hundredth of a millimeter:

# %%
from_orekit = tell.observation_to_position(observation).transform_to(itrf)
satellite = state.transform_to(itrf)
for label, position in (("observation_to_position", from_orekit),
                        ("satellite", satellite)):
    gap = np.linalg.norm(point - position.position_vector.to_value(u.m))
    print(f"{label}: {gap * 1000:.2f} mm")
    assert gap < 1e-5

# %% [markdown]
# ## Through the passes
#
# The station keeps measuring as the satellite crosses its sky, on each of
# its three passes. Observe it every 10 seconds from each rise to its set:

# %%
def pass_times(up_, down):
    length = (down - up_).to_value(u.s)
    return up_ + np.append(np.arange(0, length, 10), length) * u.s


times = Time(np.concatenate([pass_times(*p).utc.jd for p in zip(rises, sets)]),
             format="jd", scale="utc")
seen = tell.state_to_observation(result.trajectory.at(times).states, kokee).obs
azimuths, elevations, ranges = (seen[name] for name in ("azim", "elev", "range"))
for up_, down in zip(rises, sets):
    inside = (times >= up_) & (times <= down)
    print(f"{up_.isot[11:16]}: elevation up to {elevations[inside].max():.1f}, "
          f"range down to {ranges[inside].min().to(u.km):.0f}")
# Never below the minimum elevation, but at the rises and sets, which
# Orekit finds to within a small time tolerance: there, to 2e-6°
assert elevations.min() >= kokee.minimum_elevation - 1e-5 * u.deg

# %% [markdown]
# Each surface, and their meeting line and point, changes as the satellite
# moves: the half-plane swings around the station, the cone closes as the
# satellite climbs and opens as it sinks, and the sphere shrinks toward the
# closest approach and grows again. CZML describes a property that changes
# with time as samples, which CesiumJS interpolates between, as it does for
# the satellite's position. These functions make CZML packets for the
# surfaces from the samples, translucent, shown only during the passes:

# %%
epoch = rise.utc.isot + "Z"
seconds = (times - rise).to_value(u.s)
during = czml3.types.TimeIntervalCollection(values=[
    czml3.TimeInterval(start=up_.utc.isot + "Z", end=down.utc.isot + "Z")
    for up_, down in zip(rises, sets)
])


def samples(values):
    """[time, value, ...] or [time, x, y, z, ...] for CZML, from one value
    or one row of values for each time."""
    values = np.asarray(values).reshape(len(seconds), -1)
    return np.column_stack([seconds, values]).ravel().tolist()


def moving(xyz):
    """A position in the Earth-fixed frame, in meters, at each time."""
    return czml3.Position(
        referenceFrame=czml3.enums.ReferenceFrames.FIXED,
        epoch=epoch,
        cartesian=samples(xyz),
    )


def translucent(color, alpha=70):
    rgba = [int(color[k:k + 2], 16) for k in (1, 3, 5)]
    return czml3.Material(
        solidColor=czml3.SolidColorMaterial(color=czml3.Color(rgba=[*rgba, alpha]))
    )


def quaternion(x, y, z):
    """The rotation from the Earth-fixed axes to the axes x, y, z, as
    CZML's unit quaternion [x, y, z, w]."""
    m = np.column_stack([x, y, z])
    w = np.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    qx = np.copysign(np.sqrt(max(0.0, 1 + m[0, 0] - m[1, 1] - m[2, 2])) / 2, m[2, 1] - m[1, 2])
    qy = np.copysign(np.sqrt(max(0.0, 1 - m[0, 0] + m[1, 1] - m[2, 2])) / 2, m[0, 2] - m[2, 0])
    qz = np.copysign(np.sqrt(max(0.0, 1 - m[0, 0] - m[1, 1] + m[2, 2])) / 2, m[1, 0] - m[0, 1])
    return np.array([qx, qy, qz, w])


def azimuth_plane(azimuths, size):
    """The vertical half-plane toward each azimuth: a thin box, ``size``
    long and high, standing on the station and turning with the azimuth."""
    toward = direction(azimuths, np.zeros(len(azimuths)) * u.deg)
    rotations = [quaternion(t, np.cross(up, t), up) for t in toward]
    for k in range(1, len(rotations)):  # q and -q are one rotation: keep the
        if rotations[k] @ rotations[k - 1] < 0:  # nearer, to interpolate
            rotations[k] = -rotations[k]
    return czml3.Packet(
        id="azimuth",
        name="azimuth",
        availability=during,
        position=moving(site + toward * size / 2 + up * size / 2),
        orientation=czml3.Orientation(epoch=epoch, unitQuaternion=samples(rotations)),
        box=czml3.Box(
            dimensions=czml3.BoxDimensions(cartesian=[size, 1000.0, size]),
            material=translucent("#1f77b4"),
        ),
    )


def elevation_cone(elevations, heights):
    """The cone at each elevation above the horizon, of each height: a
    cylinder with no bottom radius, standing on the station's vertical."""
    radii = heights / np.tan(elevations.to_value(u.rad))
    return czml3.Packet(
        id="elevation",
        name="elevation",
        availability=during,
        position=moving(site + np.outer(heights / 2, up)),
        cylinder=czml3.properties.Cylinder(
            length=czml3.types.NumberValue(epoch=epoch, number=samples(heights)),
            bottomRadius=0.0,
            topRadius=czml3.types.NumberValue(epoch=epoch, number=samples(radii)),
            slices=128,
            material=translucent("#2ca02c"),
        ),
    )


def range_sphere(ranges):
    """The sphere of each range around the station: its half above the
    station's horizon, within 90° of the zenith, which CesiumJS takes as
    the ellipsoid's own up."""
    radii = ranges.to_value(u.m)
    return czml3.Packet(
        id="range",
        name="range",
        availability=during,
        position=czml3.Position(
            referenceFrame=czml3.enums.ReferenceFrames.FIXED, cartesian=list(site)
        ),
        ellipsoid=czml3.Ellipsoid(
            radii=czml3.properties.EllipsoidRadii(
                epoch=epoch, cartesian=samples(np.column_stack([radii] * 3))
            ),
            maximumCone=np.pi / 2,
            material=translucent("#ff7f0e", 50),
        ),
    )


# %% [markdown]
# And the intersections: the direction, drawn from the station to twice the
# range, and the point the range picks out on it:

# %%
directions = direction(azimuths, elevations)
points = site + directions * ranges.to_value(u.m)[:, None]


def ray(points):
    """A line from the station through each point, twice as far."""
    end = czml3.Packet(
        id="direction-end", availability=during, position=moving(2 * points - site)
    )
    line = czml3.Packet(
        id="direction",
        name="azimuth and elevation: a direction",
        availability=during,
        polyline=czml3.Polyline(
            positions=czml3.PositionList(
                references=["kokee-park#position", "direction-end#position"]
            ),
            arcType=czml3.enums.ArcTypes.NONE,
            width=3,
            material=czml3.PolylineMaterial(
                solidColor=czml3.SolidColorMaterial(
                    color=czml3.Color(rgba=[255, 255, 255, 255])
                )
            ),
        ),
    )
    return [end, line]


def fix(points):
    """The point that azimuth, elevation and range give, at each time."""
    return czml3.Packet(
        id="fix",
        name="azimuth, elevation and range: a position",
        availability=during,
        position=moving(points),
        point=czml3.Point(
            color=czml3.Color(rgba=[255, 255, 0, 255]),
            pixelSize=12,
            outlineColor=czml3.Color(rgba=[0, 0, 0, 255]),
            outlineWidth=2,
        ),
    )


# %% [markdown]
# The points are the satellite's positions through the passes, so the fix
# rides on the satellite:

# %%
truth = result.trajectory.at(times).states.transform_to(itrf).position_vector.to_value(u.m)
worst = np.max(np.linalg.norm(points - truth, axis=1))
print(f"largest gap over the passes: {worst * 1000:.3f} mm")
assert worst < 1e-5

# %% [markdown]
# ## On the globe
#
# Show the satellite's orbit, the station, and all three surfaces with
# their intersections, in the Earth-fixed frame, where the station stays
# put. The clock starts at the observation above, two minutes into the
# pass:

# %%
size = 1.5 * ranges.max().to_value(u.m)
heights = 1.5 * ranges.to_value(u.m) * np.sin(elevations.to_value(u.rad))
surfaces = {
    "azimuth": azimuth_plane(azimuths, size),
    "elevation": elevation_cone(elevations, heights),
    "range": range_sphere(ranges),
}
orbit = viz.czml(
    result,
    name="leo2",
    stations=[kokee],
    frame="fixed",
    trail_time=10 * u.min,
    lead_time=10 * u.min,
)


def shapes(shown):
    """The packets for the surfaces named in ``shown``, and their
    intersections: two give the direction, all three the point."""
    packets = [surfaces[name] for name in shown]
    if {"azimuth", "elevation"} <= set(shown):
        packets.extend(ray(points))
        if "range" in shown:
            packets.append(fix(points))
    return packets


boxes = {
    name: widgets.Checkbox(value=True, description=name) for name in surfaces
}


def update(_=None):
    """Show the surfaces whose tickboxes are ticked, at the same time."""
    shown = [name for name, box in boxes.items() if box.value]
    now = viewer.current_time
    viewer.clear()
    viewer.add(orbit)
    if shown:
        viewer.add(shapes(shown))
    viewer.goto(now)


for box in boxes.values():
    box.observe(update, names="value")

viewer = viz.show(orbit, shapes(surfaces), camera="fixed")
viewer.goto(when)
display(viewer)
# The tickboxes, under the globe; they work only in a notebook, so a static
# page, which can't show a widget, shows nothing in their place. The view is
# named by its model id, which works with ipywidgets 7, as on Colab, and 8.
controls = widgets.HBox(list(boxes.values()))
view = {"version_major": 2, "version_minor": 0, "model_id": controls.model_id}
widget_view = "application/vnd.jupyter.widget-view+json"
display({widget_view: view, "text/plain": "", "text/html": ""}, raw=True)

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
# ## How errors move the point
#
# A real station measures each quantity with an error. An error in the
# range moves the point along the line of sight by the same amount, but an
# error in an angle moves it sideways by the range times the angle, in
# radians. At this range, a tenth of a degree in elevation moves it by
# almost two kilometers:

# %%
error = 0.1 * u.deg
moved = site + direction(azimuth, elevation + error) * distance.to_value(u.m)
shift = np.linalg.norm(moved - point) * u.m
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
#   east, north and up, with up perpendicular to the Earth's ellipsoid.
# - {py:func}`~tellurion.state_to_observation` and
#   {py:func}`~tellurion.observation_to_position` convert between states
#   and observations; the geometry here is what they compute.
# - Any shape CZML describes can join the viewer: make czml3 packets and
#   pass them to {py:func}`~tellurion.viz.show` or `viewer.add`.
#
# ## Next
#
# - {doc}`Orbits on a 3D globe <visualizing_orbits>`: more of the viewer.
#
# The [Orbits in Cesium](https://tellurion.readthedocs.io/en/production/viz.html)
# user guide covers the viewer, and its stations' elevation masks.
