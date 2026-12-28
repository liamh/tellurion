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
# # Orbits on a 3D globe
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/visualizing_orbits.ipynb)
#
# A plot shows one view of an orbit; a globe you can turn, zoom and play
# shows all of them. This tutorial shows propagated orbits on a CesiumJS
# globe in the notebook: an orbit going in and out of the Earth's shadow,
# two orbits that drift apart under the Earth's oblateness, and a
# satellite passing over a ground station, then saves them to share. It
# uses the results of the
# {doc}`Events and lifetime <events_lifetime>`,
# {doc}`Numerical propagation and perturbations <numerical_propagation>`
# and {doc}`SGP4 and published element sets <sgp4>` tutorials.
#
# Each globe needs a browser with network access, to load CesiumJS, but no
# Cesium account. Drag to turn it, scroll to zoom, press play on the dial or
# drag the timeline to run the clock, and click an object for its details.
# Where no notebook kernel runs, as in these docs, each globe is a saved
# copy that still turns and plays.
#
# Run the cells in order. In Colab, use **File → Save a copy in Drive** to
# save changes; elsewhere, install Tellurion with its `viz` and `hdf5`
# extras, using the
# [installation guide](https://tellurion.readthedocs.io/en/production/installation.html).

# %% tags=["remove-cell"]
#@title Install Tellurion in Colab { display-mode: "form" }
import os
import sys
import subprocess

if "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "tellurion[viz,hdf5]"],
        check=True,
    )

# %% [markdown]
# ## Setup

# %%
import tempfile
from pathlib import Path
from urllib.request import urlretrieve

import astropy.units as u
import czml3
import numpy as np
from fsc.hdf5_io import load

import tellurion as tell
import tellurion.viz as viz

# %% [markdown]
# ## An orbit in and out of the Earth's shadow
#
# Propagate three revolutions of the sample orbit `leo2`, 540 km up, every
# minute, recording the eclipse events as in the
# {doc}`Events and lifetime <events_lifetime>` tutorial, and show the
# result:

# %%
initial = tell.pvt(tell.sample_orbit("leo2"))
three_orbits = np.arange(0, 290) * u.min
leo2 = tell.propagate(
    initial, three_orbits, events={"eclipse": [True, True]}, output="pvt"
)
viz.show(leo2, name="leo2")

# %% [markdown]
# The satellite's point is yellow in sunlight, orange in the Earth's
# penumbra and grey in its umbra. Press play: it changes color as it
# crosses the shadow's edges, at the times of the eclipse events. Each event
# starts a new color, so the colors change once for each event:

# %%
(packet,) = viz.czml(leo2, name="leo2")
colors = packet.point.color.values
transitions = leo2.events["sun transition"]
print(len(transitions), "eclipse events,", len(colors), "colors")
assert len(colors) == len(transitions) + 1

# %% [markdown]
# `leo2.plot.cesium(name="leo2")` shows the same globe, beside the result's
# other plots.
#
# ## Two orbits on one clock
#
# The Earth's oblateness, J2, turns an orbit's plane: the node moves west.
# Propagate `leo2` for a day twice, once with a point-mass Earth and once
# with J2, as in the
# {doc}`Numerical propagation and perturbations <numerical_propagation>`
# tutorial, and show both, each with its own name and color. Each draws
# only the last revolution behind it, so that you see the current orbits
# rather than a day of them:

# %%
day = np.arange(0, 24 * 60 + 1) * u.min
two_body = tell.propagate(initial, day, propagator="keplerian", output="pvt")
with_j2 = tell.propagate(initial, day, forceenv=tell.setgravity(2, 0), output="pvt")
period = tell.elementval(initial, "period")
recent = {"trail_time": period, "lead_time": 0 * u.s}
viz.show(
    viz.czml(two_body, name="two-body", color="#1f77b4", **recent),
    viz.czml(with_j2, name="J2", color="#d62728", **recent),
)

# %% [markdown]
# Both start on the same orbit. Press play, faster with the dial's arrows:
# the J2 orbit's plane slowly turns away from the two-body one, which stays
# fixed among the stars. Over the day, the difference in the node is the
# J2 rate of the
# {doc}`Numerical propagation and perturbations <numerical_propagation>`
# tutorial:

# %%
nodes = {
    label: result.pvt().kepler().elements["raan"]
    for label, result in (("two-body", two_body), ("J2", with_j2))
}
drift = np.unwrap((nodes["J2"] - nodes["two-body"]).to_value(u.rad))
rate = (np.polyfit(day.to_value(u.day), drift, 1)[0] * u.rad / u.day).to(u.deg / u.day)

J2 = 1.0826e-3
R = 6378.137 * u.km
a, e, i = (tell.elementval(initial, name) for name in ("sma", "ecc", "inc"))
n = (2 * np.pi * u.rad / period).to(u.rad / u.s)
expected = (-1.5 * n * J2 * (R / (a * (1 - e**2))) ** 2 * np.cos(i)).to(u.deg / u.day)
print(f"node drift {rate:.3f}, J2 formula {expected:.3f}")
np.testing.assert_allclose(rate.value, expected.value, rtol=0.01)

# %% [markdown]
# ## A pass over a ground station
#
# Sentinel-3A, from the {doc}`SGP4 and published element sets <sgp4>`
# tutorial, flies over College Park, Maryland, a few times a day. Load its
# element set and propagate it for a day with SGP4, recording when College
# Park can see it. Propagate in ephemeris mode, which keeps a trajectory to
# look up any time later:

# %%
recording = Path("data/sentinel3a.h5")
if not recording.exists():  # in Colab, download it from the repository
    recording.parent.mkdir(exist_ok=True)
    urlretrieve(
        "https://raw.githubusercontent.com/liamh/tellurion/production/"
        "docs/source/tutorials/data/sentinel3a.h5",
        recording,
    )
sentinel = load(recording)

college_park = tell.Station(
    tell.lla(38.99 * u.deg, -76.94 * u.deg, 50 * u.m), "College Park"
)
passes = tell.propagate(
    sentinel,
    24 * u.hour,
    events={"eclipse": [True, True], "visibility": [college_park]},
    mode="ephemeris",
)
rises = passes.events["visibility"]["College Park"]
print(rises.time.isot)
print([str(kind) for kind in rises["College Park visibility"]])

# %% [markdown]
# Each `ny` is a rise above College Park's minimum elevation, 10° by
# default, and each `yn` a set. Show the day in the Earth-fixed frame, with
# the ground track, the station and its line of sight, which is drawn
# while College Park can see the satellite. The camera turns with the
# Earth, and the clock starts five minutes into the first pass:

# %%
first_rise = rises.time[0]
viewer = viz.show(
    passes,
    name="Sentinel-3A",
    stations=[college_park],
    frame="fixed",
    ground_track=True,
    trail_time=15 * u.min,
    lead_time=15 * u.min,
    camera="fixed",
)
viewer.goto(first_rise + 5 * u.min)
viewer.track("sentinel-3a")
viewer

# %% [markdown]
# `frame="fixed"` writes the orbit in the Earth-fixed ITRF, turned with the
# Earth's orientation data, so that the satellite is exactly over the right
# place; the
# [Orbits in Cesium](https://tellurion.readthedocs.io/en/production/viz.html)
# user guide explains the choice. The view follows the satellite; press
# play to watch the line of sight disappear as it sets.
#
# The viewer shares its time with Python: `viewer.current_time` is the
# time on its clock, and follows the clock as it runs. Pause at a moment
# that interests you, then look up the state there in the trajectory and
# observe it from College Park:

# %%
when = viewer.current_time
state = passes.trajectory.at(when).states
seen = tell.state_to_observation(state, college_park).obs
print(when.isot, f"azimuth {seen['azim']:.1f}, elevation {seen['elev']:.1f}, "
      f"range {seen['range'].to(u.km):.0f}")
assert seen["elev"] > college_park.minimum_elevation

# %% [markdown]
# Five minutes after rising, the satellite is well above the station's
# minimum elevation.
#
# ## A view to show again
#
# For a class or a talk, set a view up once and start from it every time.
# Turn and zoom the globe by hand, drag the clock to the moment, and set
# the speed on the dial. The viewer reports where its camera is,
# `viewer.view`, and the clock's speed, `viewer.speed`, as it reports the
# time. Print them, in a cell of their own:
#
# ```python
# print(repr(viewer.current_time.isot))
# print(viewer.view)
# print(viewer.speed)
# ```
#
# Printed, they outlive the kernel: paste them into the notebook. Here is
# a view recorded that way, from the south-west of College Park, with the
# satellite and its line of sight, at 20 times real time. Pass it to
# `viz.show`, as `view=` and `speed=`, and go to the same time:

# %%
time = "2026-03-16T14:28:58.796"
view = {
    "position": [-501879.079, -9926602.901, 2689097.229],
    "direction": [0.295202762, 0.92562524, 0.236797898],
    "up": [0.373244096, -0.339872967, 0.863235316],
}
speed = 20

demo = viz.show(
    passes,
    name="Sentinel-3A",
    stations=[college_park],
    frame="fixed",
    ground_track=True,
    trail_time=15 * u.min,
    lead_time=15 * u.min,
    camera="fixed",
    view=view,
    speed=speed,
)
demo.goto(time)
demo

# %% [markdown]
# The view is the camera's position, in meters, and the direction it looks
# along and its up, in the Earth-fixed frame. In the inertial view the
# camera keeps still among the stars, so it moves in that frame as time
# passes: go to the same time as well. `playing=True` would start the clock
# running. A new name, `demo`, keeps the first globe as it was;
# `viewer.view = view` and `viewer.speed = speed` would move the first
# globe instead. A page saved with `demo.save_html` opens just like this.
#
# ## Saving the globe
#
# `viewer.save_html` writes the view as one web page that works without
# Python: open it from disk, or send it to someone. It opens where the view
# is now. `viz.write_czml` saves the orbits as CZML, the file format
# CesiumJS reads, for use in other CesiumJS applications; the user guide
# describes when you'd want it. Here both go in a temporary folder:

# %%
folder = tempfile.TemporaryDirectory()
path = Path(folder.name)

viewer.save_html(path / "sentinel3a_pass.html")
document = viz.czml_document(
    viz.czml(passes, name="Sentinel-3A", stations=[college_park], frame="fixed"),
    name="Sentinel-3A over College Park",
)
viz.write_czml(document, path / "sentinel3a_pass.czml")

saved = czml3.Document.model_validate_json(
    (path / "sentinel3a_pass.czml").read_text(encoding="utf-8")
)
print([packet.id for packet in saved.packets])
assert [packet.id for packet in saved.packets] == [
    "document",
    "sentinel-3a",
    "college-park",
    "sentinel-3a-college-park-line-of-sight",
]

# %% [markdown]
# Save them to a folder of your own instead, such as the current one, with
# `viewer.save_html("sentinel3a_pass.html")`.
#
# ## In practice
#
# - {py:func}`~tellurion.viz.show` takes what
#   {py:func}`~tellurion.propagate` returns: a result, a trajectory, an
#   element set, or states; several at once share one clock.
# - Results with eclipse or visibility events show them: the point's
#   color, and with `stations=`, the lines of sight.
# - Use `frame="fixed"` and `camera="fixed"` for anything tied to the
#   ground: ground tracks, stations and passes.
# - `viewer.goto`, `viewer.track` and `viewer.current_time` drive the view
#   from Python and read it back; `viewer.view` and `viewer.speed` read the
#   camera and the clock's speed, to pass to `viz.show` as `view=` and
#   `speed=` and start there again.
# - The globe needs network access to load CesiumJS, but no Cesium
#   account.
#
# ## Next
#
# - {doc}`Earth-fixed output and ground tracks <ground_tracks>`: ground
#   tracks plotted on a map.
# - {doc}`Locating a satellite from one station <station_geometry>`: a
#   station's azimuth, elevation and range drawn as surfaces on the globe.
#
# The [Orbits in Cesium](https://tellurion.readthedocs.io/en/production/viz.html)
# user guide covers the viewer and CZML in more detail, and the
# [Plotting](https://tellurion.readthedocs.io/en/production/plot.html)
# guide the plots of the same results.
