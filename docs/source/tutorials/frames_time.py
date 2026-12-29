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
# # Frames and time
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/frames_time.ipynb)
#
# A position and velocity mean nothing without the frame they are measured in
# and the time they apply to. This tutorial shows how Tellurion records a
# state's frame, transforms states between frames, including the Earth-fixed
# frame and geodetic latitude, longitude and altitude, and how to work with
# times and time scales. It follows the {doc}`Orbital state <orbital_state>`
# and {doc}`Orbital elements and conversion <orbital_elements>` tutorials.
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
# ## A state's frame
#
# Start with the elliptical sample orbit `ell2`, used in the earlier
# tutorials, as a state:

# %%
state = tell.pvt(tell.sample_orbit("ell2"))
state

# %% [markdown]
# The state is tagged with a {py:class}`~tellurion.FrameDescriptor`, which
# names the frame's *origin* (here the Earth's center), its *axes* (EME2000)
# and its *kind*:

# %%
state.frame

# %% [markdown]
# EME2000, also called J2000, is an *inertial* frame: its axes don't rotate.
# The $z$ axis is the Earth's mean rotation axis and the $x$ axis the mean
# vernal equinox, both as they were at the start of 2000. Orbits are usually
# described and propagated in an inertial frame like this, where Newton's
# laws apply without extra terms.

# %% [markdown]
# ## The Earth-fixed frame
#
# The Earth-fixed frame, ITRF (the International Terrestrial Reference
# Frame), rotates with the Earth: its $z$ axis is the Earth's rotation axis
# and its $x$ axis passes through the equator at the prime meridian. Ground
# stations sit still in it. A descriptor for it is a *body-fixed* frame:

# %%
itrf = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)

# %% [markdown]
# `.transform_to()` transforms a state to another frame at the state's own
# epoch:

# %%
state_fixed = state.transform_to(itrf)
state_fixed

# %% [markdown]
# The position is the same point, the same distance from the Earth's center,
# with different coordinates. In the Earth-fixed frame, `.spherical` gives
# longitude and latitude instead of right ascension and declination:

# %%
np.testing.assert_allclose(
    np.linalg.norm(state_fixed.position_vector.to_value(u.km)),
    np.linalg.norm(state.position_vector.to_value(u.km)),
)
state_fixed.spherical

# %% [markdown]
# So at the epoch, the spacecraft is over the equator at longitude 138° E.
#
# The velocity is different too: in the Earth-fixed frame it is relative to
# the rotating Earth, which carries the ground eastward at up to 465 m/s.
# This prograde orbit moves with the rotation, so it is slower relative to
# the ground:

# %%
speed = np.linalg.norm(state.velocity_vector)
speed_fixed = np.linalg.norm(state_fixed.velocity_vector)
assert speed_fixed < speed
speed, speed_fixed

# %% [markdown]
# ### A geostationary orbit stands still
#
# A geostationary orbit turns once per sidereal day, with the Earth, so in the
# Earth-fixed frame it should hardly move. Here is the `geo1` sample orbit
# every 6 hours for a day, built as in the
# {doc}`Orbital elements and conversion <orbital_elements>` tutorial by
# advancing the mean anomaly:

# %%
geo = tell.sample_orbit("geo1")
geo_times = tell.abstime(np.arange(5) * 6 * u.hour, geo.time)
geo_series = tell.kepler(
    {name: geo.elements[name] for name in ("sma", "ecc", "inc", "argper", "raan")}
    | {"ma": (geo.elements["memo"] * (geo_times - geo.time)).to(u.deg)},
    geo_times,
).pvt()
geo_series.spherical["rtasc"]

# %% [markdown]
# In EME2000 the right ascension goes once round the sky in a day, but in
# the Earth-fixed frame the longitude stays at 71.33° E, and the speed is a
# few meters per second instead of 3 km/s:

# %%
geo_fixed = geo_series.transform_to(itrf)
np.testing.assert_allclose(
    geo_fixed.spherical["lon"].to_value(u.deg), 71.33, atol=0.001
)
geo_fixed.spherical["lon"], np.linalg.norm(geo_fixed.velocity_vector, axis=-1)

# %% [markdown]
# The latitude wobbles by about ±0.13°:

# %%
assert np.all(np.abs(geo_fixed.spherical["lat"]) < 0.15 * u.deg)
geo_fixed.spherical["lat"]

# %% [markdown]
# The orbit has zero inclination to the equator of EME2000, the Earth's mean
# equator of 2000. But the Earth's axis precesses, and by 2026 the equator has
# tilted about 0.13° from where it was in 2000. Measured from today's equator,
# the orbit is inclined by that much, and swings north and south of it once a
# day. Frames matter even at this level.

# %% [markdown]
# ## Geodetic latitude, longitude and altitude
#
# The latitude and longitude in `.spherical` are *geocentric*: angles at the
# Earth's center. Maps and GPS use *geodetic* latitude, measured from the
# perpendicular to the reference ellipsoid, the slightly flattened shape that
# approximates the Earth, and altitude above it.
# {py:func}`~tellurion.earth_fixed_to_geodetic` converts a state, from any
# supported frame, to geodetic coordinates:

# %%
geo_geodetic = tell.earth_fixed_to_geodetic(geo_series)
geo_geodetic

# %% [markdown]
# The result is a structured Quantity with `latitude`, `longitude` and
# `altitude`. The geostationary altitude, about 35,786 km, matches the one in
# the {doc}`Orbital elements and conversion <orbital_elements>` tutorial.

# %%
np.testing.assert_allclose(geo_geodetic["altitude"].to_value(u.km), 35786.03, atol=0.2)

# %% [markdown]
# Going the other way, {py:func}`~tellurion.lla` makes geodetic coordinates
# and {py:func}`~tellurion.geodetic_to_earth_fixed` converts them to an
# Earth-fixed position. Here is a site at 39° N, 76.9° W, 50 m up:

# %%
site_lla = tell.lla(39.0 * u.deg, -76.9 * u.deg, 50 * u.m)
site_xyz = tell.geodetic_to_earth_fixed(site_lla)
site_xyz.to(u.km)

# %% [markdown]
# Tagged with the Earth-fixed frame and a time, it is a position-only state.
# Its geocentric latitude is about 0.19° less than its geodetic latitude:
# the flattening of the Earth makes the two differ by up to that much at
# middle latitudes, which is about 21 km on the ground.

# %%
site = tell.pvtcart(site_xyz.to_value(u.km), state.time, frame=itrf)
geodetic_back = tell.earth_fixed_to_geodetic(site)
np.testing.assert_allclose(geodetic_back["latitude"].to_value(u.deg), 39.0)
site.spherical["lat"], geodetic_back["latitude"]

# %% [markdown]
# ## Other frames
#
# Tellurion also transforms states to and from these Earth-centred inertial
# frames, as Orekit defines them:
#
# | Axes | What it is | Used by |
# | --- | --- | --- |
# | `EME2000` | Earth's mean equator and equinox of 2000 | the default for orbits and propagation |
# | `GCRF` | the modern celestial frame, aligned with ICRF; within milliarcseconds of EME2000 | precise work, IERS conventions |
# | `TEME` | true equator, mean equinox of date | TLEs and SGP4 |
# | `TOD`, `MOD` | true and mean equator and equinox of date | some older data |
#
# The differences between them are small angles, but on an orbit they can be
# large distances. At this state's position, GCRF differs from EME2000 by
# under a meter; TEME, which follows the equator and equinox of 2026, differs
# by about 40 km:

# %%
for axes in ("GCRF", "TEME"):
    other = state.transform_to(tell.FrameDescriptor("Earth", axes))
    offset = np.linalg.norm(other.position_vector - state.position_vector)
    print(f"{axes:5} {offset.to(u.m):10.2f}")

# %% [markdown]
# A frame may have a different origin. In the solar-system barycentric frame,
# the spacecraft is about 1 au from the origin and moving at about 30 km/s,
# with the Earth round the Sun. Transforming back recovers the state:

# %%
barycentric = state.transform_to(
    tell.FrameDescriptor("Solar System Barycenter", "ICRF")
)
print(np.linalg.norm(barycentric.position_vector).to(u.au))
print(np.linalg.norm(barycentric.velocity_vector))
again = tell.transform_state(barycentric, state.frame)
np.testing.assert_allclose(
    again.position_vector.to_value(u.km),
    state.position_vector.to_value(u.km),
    atol=1e-5,
)

# %% [markdown]
# There are Moon-centred frames as well, used in the
# {doc}`Multibody propagation: Artemis II <multibody>` tutorial.
# The [Position, Velocity, and Time](https://tellurion.readthedocs.io/en/production/posvel.html)
# user guide lists all the supported frames.
#
# ### Tagging is not transforming
#
# Giving a state a frame, as with `frame=` in {py:func}`~tellurion.pvtcart`,
# only says what frame the numbers are in; it doesn't change them. Use it for
# data you know to be in that frame, as with the site above. To change
# frames, use `.transform_to()` or {py:func}`~tellurion.transform_state`.
# A descriptor Tellurion doesn't support, such as an ITRF that isn't marked
# body-fixed, is rejected rather than guessed:

# %%
try:
    mislabelled = tell.pvtcart(
        site_xyz.to_value(u.km),
        state.time,
        frame=tell.FrameDescriptor("Earth", "ITRF"),
    )
    mislabelled.transform_to(state.frame)
except ValueError as error:
    print(error)

# %% [markdown]
# ## Time
#
# Tellurion's times are Astropy {py:class}`~astropy.time.Time` objects.
# {py:func}`~tellurion.abstime` makes them from a date string, a
# `datetime`, a `numpy.datetime64`, or a duration after a reference time:

# %%
epoch = tell.abstime("2026-01-01 08:05:00")
later = tell.abstime(90 * u.min, epoch)
hourly = tell.abstime(np.arange(3) * u.hour, epoch)
epoch, later, hourly

# %% [markdown]
# Adding a duration to a time and subtracting times work as you would
# expect:

# %%
assert epoch + 90 * u.min == later
(tell.abstime("2026-01-02") - epoch).to(u.hour)

# %% [markdown]
# {py:func}`~tellurion.tq` and {py:func}`~tellurion.tc` convert between
# durations and readable strings:

# %%
tell.tq("1d 2hr 3min"), tell.tc(123456 * u.s)

# %% [markdown]
# ### Time scales
#
# A time is given in a *time scale*. Times from date strings are in UTC,
# civil time, which inserts leap seconds to stay close to the Earth's
# rotation. Others are used in orbital work:
#
# | Scale | What it is |
# | --- | --- |
# | UTC | civil time, with leap seconds |
# | TAI | International Atomic Time: steady, with no leap seconds; 37 s ahead of UTC since 2017 |
# | TT | Terrestrial Time: TAI + 32.184 s; the time of ephemerides like the Moon's and planets' |
# | TDB | Barycentric Dynamical Time: within 2 ms of TT |
# | UT1 | the Earth's rotation angle, as a time; within 0.9 s of UTC |
#
# UT1 follows the Earth's irregular rotation, so it comes from measured Earth
# orientation data. Tellurion's frame transformations and sidereal time take
# that data from the files bundled with Tellurion for Orekit, so they need no
# network access and all agree with each other. Astropy's `Time.ut1` would
# download its own tables, whose predictions differ slightly. `tell.ut1_utc`
# gives Tellurion's UT1 − UTC, and `tell.with_ut1` a copy of a time that
# Astropy converts to UT1 with it:

# %%
print(tell.ut1_utc(epoch))
print("UT1 ", tell.with_ut1(epoch).ut1.iso)

# %% [markdown]
# With it, Astropy's own sidereal time agrees with `tell.siderealtime`:

# %%
gmst = tell.with_ut1(epoch).sidereal_time("mean", "greenwich")
print(gmst, tell.siderealtime(epoch))

# %%
assert abs((gmst - tell.siderealtime(epoch)).wrap_at(180 * u.deg)) < 1e-6 * u.arcsec

# %% [markdown]
# The same instant in the other scales:

# %%
print(
    "\n".join(
        f"{scale.upper():4} {getattr(epoch, scale).iso}"
        for scale in ("utc", "tai", "tt", "tdb")
    )
)

# %%
np.testing.assert_allclose(
    (epoch.tai.datetime - epoch.utc.datetime).total_seconds(), 37
)

# %% [markdown]
# GPS time is a fixed 19 s behind TAI. Astropy gives it as a *format*, the
# seconds since the GPS epoch of 6 January 1980, alongside others such as
# the Julian date, the modified Julian date and Unix time:

# %%
for time_format in ("gps", "jd", "mjd", "unix"):
    print(f"{time_format:4} {epoch.to_value(time_format):.6f}")

# %% [markdown]
# A date string can be read in another scale. This is the instant at
# 08:05:00 TAI, 37 seconds earlier than 08:05:00 UTC:

# %%
from astropy.time import Time

Time("2026-01-01 08:05:00", scale="tai").utc.iso

# %% [markdown]
# ### Sidereal time
#
# *Sidereal time* is the Earth's rotation angle measured from the vernal
# equinox, and links the inertial and Earth-fixed frames.
# {py:func}`~tellurion.siderealtime` gives Greenwich sidereal time, here
# every hour; it advances about 15.04° an hour, a full turn in a sidereal
# day of 23 h 56 min:

# %%
gmst = tell.siderealtime(hourly)
np.testing.assert_allclose(np.diff(gmst.to_value(u.deg)), 15.041, atol=0.001)
gmst.to_value(u.deg) * u.deg

# %% [markdown]
# The site's *local* sidereal time, Greenwich sidereal time minus its 76.9°
# west longitude, is about 145.3°: the right ascension of its meridian,
# measured from the equinox of date. In EME2000, measured from the equinox
# of 2000, the site's right ascension is about 0.4° less: the precession
# since 2000 again.

# %%
local = (gmst[0] - 76.9 * u.deg).wrap_at(360 * u.deg).to_value(u.deg) * u.deg
site_eme2000 = site.transform_to(state.frame)
local, site_eme2000.spherical["rtasc"]

# %% [markdown]
# ## Next
#
# - {doc}`Propagation basics <propagation_basics>`: propagate an orbit to other
#   times.
# - {doc}`Earth-fixed output and ground tracks <ground_tracks>`: Earth-fixed
#   positions and ground tracks along a propagated trajectory.
#
# The [Position, Velocity, and Time](https://tellurion.readthedocs.io/en/production/posvel.html)
# user guide covers frames in more detail, and Astropy's
# [Time documentation](https://docs.astropy.org/en/stable/time/) covers
# times and time scales.
