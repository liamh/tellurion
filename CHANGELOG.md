# Changelog

All notable changes to Tellurion are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0,
a release that breaks the public API increments the minor version.

Add a bullet under **[Unreleased]** with each change; at release time, rename
that heading to the version and date and start a new empty
**[Unreleased]** section.

## [Unreleased]

### Added

- `tellurion.od`, a module for orbit determination, with its first class:
  `od.Measurements`, a set of azimuth and elevation, range and range rate
  from ground stations. Values and uncertainties are structured quantities;
  sets can be selected from, joined, split into passes with `passes()`, and
  made into a time series with `ephemeris()` (#264).
- `od.simulate`: the measurements that ground stations would make of an orbit,
  with light time and random errors, to learn or test orbit determination with
  (#265).
- `od.gauss`: a first estimate of an orbit from the azimuth and elevation of
  three sightings, by Gauss's method (#266).
- `od.gooding` and `od.laplace` find a first orbit from three directions, and
  `od.gibbs` and `od.herrick_gibbs` from three positions or radar sightings.
  `spacing=` chooses how far apart the three are, for `od.gauss` too (#42).
- Documentation: an "Initial Orbit Determination" page compares these methods.
  It includes the former "Lambert solver" page (#42).
- Right ascension and declination, as a telescope measures, in
  `od.Measurements` (`rtasc`, `decl` and an optional `frame`), `od.simulate`
  (`sigma={"radec": ...}`), the methods from three directions, and `od.fit`
  (#38).
- `od.fit`: fit an orbit to measurements by batch least squares. Its result,
  `od.Fit`, has the state, its covariance and 1-sigma uncertainty, and the
  residuals (#267).
- `od.fit(..., estimate="dragcoef")` also fits the drag coefficient. The
  result has `dragcoef`, its uncertainty in `sigma`, and `forceenv`, the forces
  to predict the orbit with (#44).
- `od.simulate` and `od.fit` take `corrections`, the effects that measurements
  have in them: `"troposphere"`, `"refraction"` and `"aberration"`.
  `od.fit(..., reject=5)` leaves out measurements that are more than 5 sigma
  off, and `Fit.rejected` says which (#45).
- `od.kalman` follows an orbit one measurement at a time, with an extended or
  unscented Kalman filter and process noise, and can smooth the result. It
  returns `od.Filtered`, with the state and covariance at each sighting (#46).
- `od.Covariance`, the uncertainty of a state, which `od.fit` and `od.kalman`
  give. `to()` converts it to radial, along-track and cross-track axes, other
  frames or orbital elements, and `propagate()` carries it to other times, with
  the uncertainty of a fitted drag coefficient and with process noise. It can
  start a Kalman filter, and be saved with HDF5 or pickle (#43).
- `od.Measurements`, `od.simulate`, `od.fit` and `od.kalman` also take two-way
  range and range rate (`twoway_range`, `twoway_rangerate`), and a satellite's own
  `position` and `velocity`, as from a GPS receiver. Range rates can be given as
  Doppler shifts, with their `transmit_freq`. Measurements can be saved with
  HDF5 (#38).
- Measurements with two stations, in `od.Measurements`, `od.simulate`, `od.fit` and
  `od.kalman`: `turnaround_range`, `bistatic_range`, `bistatic_rangerate`, `tdoa`
  and `fdoa`, with the other station as `second_station` (#38).
- `od.SpaceObserver`, a satellite with a known orbit, can take the place of a station,
  as a space telescope does, or to measure the range between satellites. It can also
  be the relay of `fourway_range`, such as TDRS (#38, #39). The guide has a table
  of the names that Orekit, CCSDS, GMAT and ODTK use.
- `od.fit(..., estimate=...)` also finds the constant errors of stations
  (`"range_bias"`, `"angles_bias"` and so on, and `"clock_bias"`) and their
  locations (`"location"`). `Fit.parameters` has the values, and `Fit.bias` and
  `Fit.stations` what to use next. `od.simulate`, `od.fit` and `od.kalman` take known
  biases as `bias=` (#39, #41, #44, #45).
- The ionosphere, as `corrections={"ionosphere": 2.2*u.GHz}` with the signal's
  frequency, in `od.simulate`, `od.fit` and `od.kalman` (#45).
- `od.fit(..., propagator=...)` also fits an orbit that is propagated with DSST, or
  a TLE for SGP4, to measurements or to positions of another orbit.
  `Fit.mean_elements` has the TLE, and `estimate="bstar"` its drag term (#44).
- `od.fit` takes `tolerance`, `max_iterations` and `optimizer`
  (`"levenberg-marquardt"` or `"gauss-newton"`). `Fit.history` has the state and
  RMS residual of each iteration, and `Fit.residual_history` its residuals (#44).
- `od.Measurements.read` reads the observation files of ExoAnalytic Solutions'
  telescopes, EOD and EODC (#371).
- Tutorial: "Finding an orbit from tracking", from simulated tracking to a
  fitted orbit with its uncertainty (#268).

### Changed

- **Breaking:** `state_to_observation` and
  `tellurion.teach.astropy_way.state_to_observation` return
  `od.Measurements`, with a row for each state in time order, and
  `observation_to_position` takes it, from one or several stations. For a
  single state, each value in `obs` is now an array of one (#269).

### Removed

- **Breaking:** `EarthObservationT` and `azelrange`, replaced by
  `od.Measurements` (#269).

### Migration

| 0.3.0 | Now |
|---|---|
| `azelrange(az, el, rng, station, time)` | `od.Measurements(time, station, azim=az, elev=el, range=rng)` |
| `azelrange(None, None, None, station, time, rangerate=rr)` | `od.Measurements(time, station, rangerate=rr)` |
| `state_to_observation(state, station).obs["elev"]`, one state | `state_to_observation(state, station).obs["elev"][0]` |
| `observation.station` (a `Station`) | `observation.stations[name]`; `observation.station` has the names |
| `isinstance(x, EarthObservationT)` | `isinstance(x, od.Measurements)` |

### Fixed

- `lambert` raises `ValueError` and says why when there is no solution, for
  times out of order, positions in line with the Earth's center, or too many
  revolutions. It raised Java exceptions or `AttributeError` (#42).

## [0.3.0] - 2027-01-02

Tests: 2678 in all, of which 2624 are quick, 41 slow and 13 browser tests.

### Added

- `tellurion.teach.siderealtime(time, longitude=0)` gives Greenwich or local
  sidereal time from a longitude, without making a `Station` (#294).
- `tell.MeanElementSetT(tle=text)` makes an element set from a TLE you already
  have, with its epoch, elements and catalog data. Several TLEs of one object
  give a time series (#295).
- A PEP 561 typing marker and type annotations for selected public APIs (#141).
- Documentation: a "How do I…?" page of short recipes from a goal to a call; a
  "Using Tellurion with an AI Assistant" page with Tellurion's conventions and
  a prompt to paste into an assistant; and `llms.txt` and `llms-full.txt`,
  generated with the docs (#137).
- `tools/assistant_eval`: twelve goals with known answers, and a script that
  scores the Tellurion code an AI assistant writes for them (#142).
- `events["altitude"]` accepts a crossing height, direction and optional stop;
  `events["reentry"]` independently sets or disables the low-altitude stop
  (#305).
- `tellurion.teach.body_position(body, time, frame="GCRF")` gives the
  geometric position of the Sun, the Moon or a planet from the Earth's center,
  in the frame you choose (#302).
- `tellurion.teach.solar_illumination(state, station=None)` shows the
  cylindrical shadow test and, with a station, the solar phase angle (#303).
- `events["apsis"]` and `events["node"]` record or stop at osculating
  perigees and apogees and Earth-fixed equator crossings (#310).
- `events["max elevation"]` records elevation maxima above ground stations'
  minimum elevations (#320).
- `events["visible by eye"]` finds when a satellite can be seen from a station
  without instruments: the satellite sunlit, and the station and the air along
  the line of sight in the Earth's shadow (#186).
- `events["condition"]` records or stops at the transitions of conditions you
  write as Python functions of the state (#327). A condition that stays exactly
  zero, such as z on an equatorial orbit, counts as false.
- `events={"visibility": {"stations": stations, "sample every": 5 * u.s}}`
  adds close samples to the result during each pass, so that pass plots show
  the true peak (#174).
- `plot_skytrack` and `plot_access` take `by_eye=True` to show which parts of
  the passes can be seen by eye (#121).
- `events["closest approach"]`, `events["line of sight"]` and
  `events["distance"]` find events between two satellites: the least distance,
  when the Earth blocks the view, and crossings of a distance, optionally
  stopping there. Give the other satellite's orbit, or its result from
  `mode="ephemeris"` (#343).
- `events["latitude"]` and `events["longitude"]` record or stop at crossings of
  a latitude or longitude, or at the limits of a range (#349).
- `events["moon eclipse"]` finds when the Moon covers part or all of the Sun,
  seen from the satellite, and `events["beta angle"]` records or stops at an
  angle between the Sun and the orbit's plane. `True` means both umbra and
  penumbra in `events["eclipse"]` too (#353).
- `events["collision"]` stops a multibody run at the surface of any of its
  bodies but the Earth, or at an altitude you choose, such as
  `{"Moon": 50 * u.km}` (#247).
- `events["zone"]` finds when a satellite passes over a region: a polygon, with
  edges straight on a map or along great circles, or a circle around a point
  (#364).
- `events["sun near"]` and `events["moon near"]` find when the Sun or the Moon is
  within an angle of the satellite, seen from a station: Sun outages, transits,
  and when it isn't safe to point a telescope (#369).

### Changed

- Event handling uses a shared internal event-type path across propagation modes
  (#296).
- The multibody guide explains why runs near the Earth need the planets in
  `point_mass_bodies`, with an example.
- The position, velocity and time guide plots its example states with
  `tellurion.plot`, and links to the plotting guide (#333).
- Document all current Astropy extensions and correct the astro contributor
  note (#282).
- Internal code no longer relies on Tellurion's Astropy unit and method
  patches; they remain available to users (#283).
- Main-path argument errors explain the expected input and how to correct
  the call, including units where validated (#139).
- The docstrings of the core functions, such as `help(tell.propagate)`, give
  units, defaults, returned objects, errors and an example, which the tests
  now run (#138).
- The documentation's warning about Orekit's Brouwer-Lyddane propagator also
  covers its velocities, and says that Orekit 14.0 still has the bug (#109).
- `make_quantity` rejects existing quantities with incompatible requested
  units instead of silently ignoring the mismatch (#288).
- **Breaking:** the low-altitude stop's `termination_reason` is `"reentry"`,
  including when configured with the legacy scalar `"altitude"` option.
  Code comparing it with `"altitude"` must change (#305).
- `AGENTS.md`: an agent comments on its issue to claim it before it writes any
  code, so that two agents don't do the same work.
- **Breaking:** multibody propagation stops at 125 km above the Earth and at the
  surfaces of its other bodies by default. It used to pass through them. Runs that start
  below a limit raise `ValueError`. Use
  `events={"reentry": None, "collision": False}` for the old behavior (#247).
- The documentation's examples use `tell.propagate`'s default output, a table,
  and ask for `output="pvt"` only where they need it. `result.pvt()` gives the
  states either way (#334).

### Deprecated

- Six Astropy additions: `Quantity.to_array`, `Quantity.tovector`,
  `Time.to_array`, `TimeSeries.fromtime`, `TimeSeries.components` and `u.rev`;
  see the Astropy extensions guide for replacements (#300).
- Dictionaries as force environments, in `forceenv=` and `tell.dragforce`, and
  reading a `ForceEnvironment` as a dictionary, such as
  `forceenv["gravity-degree-order"]`. Make environments with `tell.setgravity`,
  `tell.dragforce` or `tell.ForceEnvironment`, and read their attributes. The
  Orekit objects that some keys gave have no public replacement (#218).

### Fixed

- Orekit event helpers support stopping handlers, detector wrappers, and fixed
  labels for filtered transitions (#296).
- `pvtcart` accepts lists and tuples within Cartesian position-velocity tuples
  and rejects tuple parts with invalid or mismatched shapes (#292).
- Structured quantity unit conversion and angle normalization handle nested
  fields; empty stacking inputs and empty value dictionaries give clear errors
  (#280).
- `pvtcart` rejects position and velocity Quantities with incompatible units
  instead of carrying the incorrect units into the state (#273).
- `abstime` accepts UTC date strings as reference times; time utility
  docstrings now include runnable examples and describe array precision (#281).
- Hyperbolic mean anomalies retain their sign and are no longer wrapped,
  preserving approaching orbits in element and state conversions (#314).

## [0.2.3] - 2026-12-30

Tests: 1846 in all, of which 1793 are quick, 40 slow and 13 browser tests.

### Added

- `tell.orekit_data_info()` reports the data in use and its Earth orientation,
  observed space-weather and leap-second dates; `tell.update_orekit_data()`
  downloads a current copy for a new session (#132).
- `tell.element_type(x)`: whether an element set is `"keplerian"`,
  `"equinoctial"` or `"circular"`, or None for anything else. It replaces
  `iskepels`, `isequels` and `iscircels` (#140).
- `tell.elementval` takes a series: states, element sets, a propagation
  result or an ephemeris table. A list of names gives a `TimeSeries`, as
  `tselements` did, and a single name gives a `Quantity` (#140).
- Run non-tutorial tests in GitHub Actions with Python 3.11 and 3.13; include
  OEM support in the development extra for the tests.
- `AGENTS.md`: rules for AI coding agents working on Tellurion, on claiming
  issues, avoiding overlap, testing and merging. Claude Code and GitHub
  Copilot both read it; `CLAUDE.md` only imports it.
- `Station.frame_on(earth_model)`: a station's topocentric frame on a given
  Earth model, by name or a force environment's. `FrameDescriptor` gains an
  `earth_model` field, for topocentric frames only, which HDF5 files keep;
  `station.frame` is the frame on the default, IERS 2010.
  `state_to_observation` and `observation_to_position` now use the frame on
  their force environment's model, so they agree with
  `state.transform_to(station.frame_on(forceenv))`; before, a station frame
  was always on IERS 2010, 0.4 m from where a WGS84 force environment put
  the station (#233).
- When Orekit starts, Tellurion checks that Astropy's and Orekit's
  leap-second tables agree, and warns if they don't. Times cross between the
  libraries as UTC, so after a leap second only one table has, the same UTC
  time would be different instants in the two (#224).
- `tellurion.teach.astropy_way.leap_seconds`: Astropy's and Orekit's
  leap-second tables side by side. Times cross between the libraries as UTC
  calendar fields, so the tables must agree; they do for every change since
  1961, and differ only in 1960, where Orekit takes TAI - UTC as 0 (#224).
- `tellurion.teach.astropy_way.transform_teme`: TEME states, as from SGP4,
  to the GCRF or ITRF with Astropy's `TEME` frame. Astropy defines TEME as
  Vallado et al. (2006) do, from Greenwich mean sidereal time and the
  IAU 2006/2000A models, and Orekit from the IAU 1976/1980 models; the two
  differ by 0.5 to 1.1 m in low Earth orbit, the older models' error (#224).
- `tellurion.teach.astropy_way.body_position` and `orekit_body_position`:
  the positions of the Sun, the Moon and the planets from the Earth's
  center, from Astropy (`get_body`, apparent by default, or geometric) and
  from Orekit's DE440. Astropy's apparent Sun is 20 arcseconds, about
  15,000 km, from the geometric one, from aberration; for the Moon, light
  time and aberration nearly cancel in direction (0.7 arcseconds). Over
  1995 to 2026, its built-in ephemeris is within 9 km of DE440 for the Sun,
  18 km for the Moon, and 1.4 to 88 arcseconds for the planets (#224).
- `tellurion.teach.astropy_way.state_to_observation` and
  `topocentric_radec`: azimuth, elevation and range, and topocentric right
  ascension and declination, with Astropy's `AltAz` and GCRS frames,
  geometric or, with `apparent=True`, with Astropy's corrections for a star.
  Geometric and bridged, they agree with Tellurion to about a centimeter.
  The apparent ones are hundreds of meters off, because Astropy applies
  annual aberration, which a satellite moving with the Earth doesn't have;
  the "Astropy and Orekit in Tellurion" page explains it (#224).
- `tellurion.teach.astropy_way`: Astropy's own versions of calculations
  Tellurion does with Orekit, to show how and why they differ. Each mirrors
  a Tellurion function, by default with Astropy's data and conventions, and
  with `bridged=True` with Orekit's Earth orientation data and Tellurion's
  station positions: `siderealtime` and `site_state` so far, with
  `station_location`, which also takes Astropy's ellipsoids. `orekit_earth_orientation` makes Orekit's Earth
  orientation data an Astropy IERS table, and `orekit_iers` sets it as
  Astropy's within a `with` block. Bridged, sidereal time agrees with
  Tellurion's to 1e-9 arcsecond on the data's days and 5e-4 between them,
  and station positions to a few centimeters. The new "Astropy and Orekit
  in Tellurion" page describes each (#224).
- A station's topocentric frame, `station.frame`: a `FrameDescriptor` of the
  new kind `FrameKind.TOPOCENTRIC`, carrying the station, with east, north
  and zenith axes. A state transformed to it has `azim`, `elev` and `range`
  as its spherical coordinates, azimuth clockwise from north, and with
  velocity their rates `azim_r`, `elev_r` and `range_r`, so azimuth and
  elevation rates are now available. `state_to_observation`,
  `observation_to_position` and `tellurion.teach`'s `station_axes` and
  `look_direction` all use this one definition of the frame and the
  azimuth, which was in three places. HDF5 saves the station with such a
  state (#230).
- `tellurion.teach`, a module of teaching tools: functions that show how
  something works, or how two representations relate, kept out of the main
  namespace. Like `tellurion.plot` and `tellurion.viz`, it's imported
  separately; its functions may change without a deprecation period. The
  new Teaching Tools page explains what belongs there (#227).
- `tellurion.teach.gravity_coefficients(degree, order, time)`: a table of
  the Earth's gravity coefficients, unnormalized and fully normalized, with
  the factor between them, from the gravity model Tellurion propagates
  with, through degree 86 (#73).
- `tellurion.teach.station_axes`, `look_direction` and `station_geometry`:
  a station's east, north and up axes, the direction toward an azimuth and
  elevation, and a station's measurements of a satellite through its
  passes, with the points they give and, with `show()`, their surfaces on
  a CesiumJS globe with tickboxes. They were local code in the "Locating a
  satellite from one station" tutorial, which is now about 200 lines
  shorter, has a new section on the station's frame, and moves to the
  Teaching group (#227).
- A Teaching group of tutorials, starting with "Normalized gravity
  coefficients": J2 and the factor between the two forms checked, and why
  only the normalized form can hold a detailed gravity model in floating
  point (#73, #227).
- `tell.ut1_utc(time)` gives UT1 - UTC from the Earth orientation data
  Tellurion uses, the files bundled for Orekit, and `tell.with_ut1(time)` a
  copy of a time with it set as `delta_ut1_utc`, so Astropy's `Time.ut1` and
  `Time.sidereal_time` agree with Tellurion, with no download: measured,
  Astropy's mean sidereal time then matches `tell.siderealtime` to 1e-8
  arcsec (#99). Both warn for times outside Orekit's tables, where UT1 - UTC
  is taken as 0. The observations page and the Frames and time tutorial
  show them. A first step of #224.
- One way to supply credentials for every online data provider:
  Space-Track, GeoNames and Cesium ion (#79). In order: an explicit
  argument, `with tell.credentials(...)` for the current context,
  `tell.set_credentials(...)` for the process, environment variables
  (`SPACETRACK_IDENTITY` and `SPACETRACK_PASSWORD` are new), then a prompt,
  but only in an interactive session. Elsewhere, as in a script, a server
  or a web app, `tell.CredentialsError` says how to supply them, instead of
  a prompt on the server's console or a hang on `input()`. The
  `credentials` context is per thread or async task, so a web app can use
  each user's own account; Space-Track clients are kept per account, not
  one per process. A new "Accounts and Credentials" page covers notebooks,
  scripts and web apps.
- A "Pickling and Parallel Processing" page in the user guide (#30): what
  pickles and what doesn't, pickle for passing work between processes and
  caching but HDF5 for keeping results, and how to run Tellurion in
  parallel with processes. It cautions against the `fork` start method once
  Java has started, says worker functions must be in a module, not a
  notebook cell, and that threads are untested and not recommended (#220).
- Pickle tests for every public class and for direct-mode results, and
  tests that unpickle in a fresh interpreter without starting Java and that
  propagate in a pool of spawned processes (#30).

### Changed

- DSST includes Orekit's second-order J2² secular terms (the Zeis model)
  whenever the gravity field has zonal terms. Without them, leo2's orbit
  plane drifted 14 km from numerical propagation's in 30 days, and its
  position 140 km along-track with a 2 × 0 field (44 km now). With tesseral
  terms the along-track drift had partly cancelled: for leo2 with 8 × 8 it
  is now +57 km after 30 days instead of −39 km, the error left from
  converting the osculating state to mean elements (#253).
- The documentation's front page shows what Tellurion does: a first orbit
  with its code and ground track, and a card for each main capability,
  linked to its tutorial (#165).
- Require Python 3.11 or later, as required by Astropy 8.
- The propagator guide's comparison of DSST with numerical propagation is
  remeasured: a run-time table, DSST rated by altitude (accurate at medium
  and high altitudes, drifting in LEO, #253), and numerical propagation
  recommended for arcs of any length.
- When DSST's osculating-to-mean conversion does not converge, `propagate`
  and `prepare` raise `ValueError` saying what to try, as for
  Brouwer-Lyddane, instead of Orekit's exception. The failures recorded in
  #119 and #169 no longer occur: they came from direct mode restarting DSST
  at each requested time, which #246 replaced with one run (#119).
- The altitude limit is checked every 60 s only while the osculating
  perigee is within 100 km of it, or the orbit is open, and otherwise about
  once an orbit. DSST computes its short-period terms at each check, so
  checking every minute made up 90 to 95% of its run time: over 30 days
  with an 8 × 8 field, DSST now takes 1.1 s for `leo2` instead of 6.9 s, and
  0.5 s for `gps1` instead of 6.7 s, ahead of numerical propagation. Other
  propagators and multibody propagation stop where they did (#119).
- DSST's direct and callback modes integrate once and take each requested
  time from the step that contains it, instead of restarting at each time.
  Each restart converted the osculating state to mean elements again: over
  30 days with drag, 721 samples took 10 s instead of 1.7 s in ephemeris
  mode, and with DSST's new one-day steps and the 1 µm tolerance, 121
  samples failed to converge. Both modes now cost about the same as
  ephemeris mode, and osculating states agree with it exactly (#119).
- DSST has its own integration step defaults: a maximum of one day and an
  initial step of one hour, where numerical propagation keeps 1000 s and
  60 s. `IntegratorOptions`' `min_step`, `max_step` and `initial_step` now
  default to `None`, the propagator's default; an unset initial step is
  brought within the steps that are set. Over 30 days with an 8 × 8 field,
  DSST runs two to three times faster, with positions changed by under
  0.1 mm (#119).
- `IntegratorOptions.position_tolerance` now defaults to 1 µm, not 1 mm.
  For numerical propagation over 30 days with an 8 × 8 field, 1 mm left
  110 m in low Earth orbit and 1.7 km for an orbit of 160 km by 20,250 km,
  compared with a 1 nm tolerance; 1 µm leaves 5 cm and 1.5 m, in 1.3 to
  1.7 times the run time. DSST, which uses the same option, is barely
  affected with its default steps (#72).
- The Brouwer-Lyddane mean conversion's default tolerance is now 1e-10, not
  1e-5. Across 282 orbits it reproduces the initial state to a median
  0.5 mm (8.7 mm at most), where 1e-5 left a median 36 m (637 m at most), at
  the same run time. `IntegratorOptions.mean_conversion_tolerance` now
  defaults to `None`: try 1e-10, then, for the few orbits that converge only
  there, 1e-5 with a warning giving the offset from the initial state. A
  number is used alone, so `mean_conversion_tolerance=1e-5` gives the old
  behavior (#72).

### Deprecated

- Public names that duplicate others, or that only Tellurion's own code
  uses (#140). They still work, with a `DeprecationWarning` that names the
  replacement, and will be removed in a later release:
  - `iskepels`, `isequels`, `iscircels`: use `tell.element_type`;
  - `tselements`: use `tell.elementval`;
  - `tell.pvt(orbit)`: use `orbit.pvt()`;
  - `transform_state`, `transform_pvt`: use `state.transform_to(frame)`;
  - `kepleranalytic`: use `propagator="keplerian"`, with
    `setgravity(0, 0, earth_model=...)` for another Earth model;
  - `magdiff(a, b)`: use `np.linalg.norm(a - b, axis=-1)`;
  - with no replacement: `location`, `elev`, `gnuserid`, `satdata`,
    `stscdata`, `sfdict`, `statefnval`, `obsdict1`, `timeelements`,
    `equtimeelements`, `circtimeelements`, and `kepeltma_names`,
    `kepeltta_names`, `equeltma_names`, `equeltta_names`, `circeltma_names`
    and `circeltta_names`.
- An `stclient` defined in `__main__` for Space-Track, and setting
  `tellurion.core.geonames.userid`: use the environment variables or
  `tell.set_credentials` (#79). `tell.userid` is deprecated too, and is no
  longer in `__all__`; setting it never changed the userid used.

### Removed

- `tellurion.ork.force.unnormcoef`, which was never public, failed on
  every call and had no documentation; `tellurion.teach.gravity_coefficients`
  replaces it (#73).

### Fixed

- DSST propagation no longer fails with "unable to compute DSST mean
  parameters after 201 iterations" depending on which Earth-fixed
  transforms the process made before (#169). A test covers the case that
  failed in 0.2.2, and the Plotting page's examples are tested in the same
  process as the others again.
- The README no longer says that DSST includes solar radiation pressure:
  no public function sets it (#74).
- The documentation now warns that Orekit's Brouwer-Lyddane propagator,
  from Orekit 12.2 through at least 13.1.10, puts osculating states
  kilometers from numerical propagation within an orbit, because of five
  wrong short-period coefficients (Orekit issue 2043, not yet fixed), which
  also cause many near-circular mean-conversion failures. A test notices
  when an Orekit upgrade fixes it (#109).
- Orekit starts on the bundled Java runtime (`jdk4py`'s Java 25) without
  printing Java's four-line warning that "a restricted method in
  java.lang.System has been called" and will be blocked in a future
  release: Tellurion now starts that runtime with
  `--enable-native-access=ALL-UNNAMED` (#146). A Java found on the system
  or through `JAVA_HOME` is started as before, since an older one won't
  accept the option. The installation guide now says where Java comes from.
- `tell.vstack` checks field names as well as units (#163). Quantities
  with different fields but the same units, such as `x, y` and `x, z` in
  meters, got past its check and failed inside Astropy with "lengths of
  units and field names must match"; they now raise a `ValueError` naming
  both sets of fields. Fields in different orders are matched by name, so
  they stack even when their units differ by position.
- A `PropagationResult` from `mode="ephemeris"` pickles, for example to
  return it from a `multiprocessing` worker or to cache it, with its
  samples, events and derivatives (#29). Its `trajectory` keeps its bounds
  but can't be evaluated after unpickling, since it needs the Orekit
  propagator: `at` then raises `RuntimeError`, saying to evaluate it before
  pickling. Both the Earth and multibody propagators are covered.
- `tell.kepler`, `tell.equinoctial` and `tell.circular` put an element
  set's fields in one standard order, the one the conversions from a state
  use, whatever order the dictionary gives them in (#97). The same orbit
  given in two orders made element sets that compared unequal, with no
  error, and whose arrays NumPy wouldn't compare or concatenate. The
  Elements page lists the orders.
- A `ForceEnvironment` pickles after it has been used with the geodetic
  functions, `iod`, DSST or the Cesium viewer, or a legacy key such as
  `env["gravity-degree-order"]` has been read (#28). Those cached Orekit
  objects on it, which can't be pickled; they're now left out and rebuilt
  when next used, so the copy propagates the same.
- The Cesium viewer draws the globe in Google Colab again: 0.2.2's fix
  depended on a test worker failing there, and once CesiumJS was cached
  it didn't, so the viewer kept CesiumJS's own workers, which draw
  nothing in Colab. The widget now tells the viewer when it's in Colab,
  and the workers always run in frames of the page there.
- In Colab, the viewer's clock no longer jumps after the page stalls
  while shapes are redrawn: playing backward, the jump went to the start,
  where CesiumJS stopped the clock. A stall now advances it by one frame.
- In Colab, toggling the station geometry tutorial's tickboxes during a
  pass sometimes paused a clock playing backward. A pause nobody asked
  for while CZML reloads is now undone. Not completely solved: it still
  happens in about one toggle in five playing backward; playing forward
  is unaffected.

### Known issues

- With drag in low Earth orbit, DSST's orbit decays less than numerical
  propagation's, and after a year the two can be on opposite sides of the
  orbit. The likely cause is in Orekit's short-period terms for drag
  (Orekit issues 2058 and 2059). Use numerical propagation there (#256).

## [0.2.2] - 2026-12-28

Tests: 1591 in all, of which 1546 are quick, 36 slow and 9 browser tests.

### Added

- `tellurion.viz.show` shows orbits on a CesiumJS globe in Jupyter, in a
  `CesiumViewer` widget built with anywidget, now in the `viz` extra (#25).
  It loads CesiumJS 1.148.1 from jsDelivr and needs no Cesium account: the
  imagery is Natural Earth II, shipped with CesiumJS, or OpenStreetMap, or
  Cesium ion's with a token that isn't saved with the notebook. `add()` and
  `clear()` change what's shown, keeping the view's time and camera, and
  the ICRF-to-fixed data is loaded before inertial CZML is shown. The view
  is driven from Python and read back: `camera` is `"inertial"` (still
  among the stars) or `"fixed"` (turning with the Earth), with a button on
  the view; `track(id)` follows an object, as a double click does; and
  `goto(time)` moves the clock, which `current_time` reads back as an
  Astropy `Time`. `save_html(path)` writes the view as one web page that
  works without Python, opened from disk or a web server; CesiumJS's web
  workers start from `data:` URLs in a page opened from a file, where
  `blob:` URLs can't start them and no globe was drawn.
  `result.plot.cesium()` shows a result with `viz.show`.
- `viz.czml` and `viz.show` take `frame="fixed"`, to write a trajectory in
  Earth's ITRF (CZML's `FIXED` frame), turned with the IERS data in Orekit
  rather than by CesiumJS without them, and `ground_track=True`, to add the
  point below the satellite on the WGS84 ellipsoid as a second packet (#25).
- An unsupported Earth-fixed frame descriptor now says which are supported.
- An application, "Locating a satellite from one station", draws a
  station's azimuth, elevation and range as a half-plane, a cone and a
  hemisphere on the Cesium globe, following the satellite through its passes,
  with tickboxes, and checks where they meet against the satellite (#25).
- The Cesium viewer shares its camera's view, its clock's speed and
  whether the clock runs with Python, as `view`, `speed` and `playing`,
  each way: read them from a view set up by hand and pass them to
  `viz.show(view=, speed=, playing=)` to start there again; `save_html`
  keeps them (#25).
- Browser tests for the Cesium viewer, `pytest -m browser`, open saved
  pages in headless Firefox with Playwright, now in the `dev` extra (#25).
- The Cesium viewer's inertial camera keeps still among the stars without
  being anchored to the Earth's center, so zooming and tilting keep what's
  looked at in view. Changing what's shown, as `clear()` and `add()` do,
  keeps the view's time, a time set meanwhile with `goto()`, and the play
  speed. Each viewer's animation dial draws with gradients of its own, so
  a viewer hidden elsewhere on the page, as in a notebook tab in the
  background, no longer blanks the others' rings and pointers (#25).
- A tutorial, "Orbits on a 3D globe", shows eclipses, two-body and J2
  orbits drifting apart, and a pass over a ground station on the CesiumJS
  globe (#25). Where no kernel runs the widget, as in the docs, nbviewer or
  a notebook opened without Jupyter, a `CesiumViewer` shows its saved page
  in a frame, from a `text/html` output beside the widget's; and
  `viz.czml` samples the trajectory of a result propagated for a duration
  in ephemeris mode.
- `viz.czml` and `viz.show` show a result's events (#25): the satellite's
  point is colored by sunlight (sunlit, penumbra, umbra) at the eclipse
  events' times, with `eclipse_colors=` or `eclipse=False`; `stations=`
  shows ground stations, with a line of sight to the satellite shown
  between each visibility event's rise and set; and a `Station` alone is
  shown as a point and label, where Orekit puts it. `elevation_mask=True`
  adds each station's elevation mask, a translucent cone opening down to
  its minimum elevation, `mask_height=` tall (1000 km by default).
- `tellurion.viz` writes trajectories as CZML for CesiumJS, with czml3, in a
  new `viz` extra (#25). `viz.czml` turns what `propagate` returns into
  packets in Earth's GCRF (CZML's inertial frame), transformed with Orekit:
  a result (ending at its stop when an event stopped it early), an
  ephemeris (sampled 120 times a period), an SGP4 element set (propagated
  for a period), or a series of states. Each is named after its propagator
  or object and described by its osculating elements, in Cesium's info box;
  `viz.czml_document` adds a clock and `viz.write_czml` saves the file.
  Sample times count SI seconds, so a trajectory across a leap second has
  no jump, and coarse sampling gets a warning. `import tellurion` doesn't
  import it.
- Propagation results and series of states have their plots as methods of
  a `plot` attribute, named without `plot_`: `result.plot.groundtrack()`
  is `tellurion.plot.plot_groundtrack(result)`, with the same arguments
  (#32). `import tellurion` still doesn't import Matplotlib; the first plot
  does.
- `tellurion.plot.animate_orbit3d` animates an orbit in 3D with Plotly: a
  marker flies along the faint orbit, drawing it as it goes, with a clock, a
  play button and a time slider (#32). In an inertial frame the Earth turns
  under the orbit, redrawn when it is more than `earth_refresh` (10 minutes)
  out of date; key frames hold each turned Earth, so the figure stays a few
  megabytes. It takes `plot_orbit3d`'s options and the 2D animations'
  `frames=`, `duration=`, `time_labels=` and `skip_gaps=`.
- `tellurion.plot.plot_orbit3d` draws an orbit around the Earth in 3D with
  Plotly, interactive in Jupyter and in exported HTML (#32). The orbit is in
  the states' own Earth-centered inertial frame by default, such as EME2000,
  or the GCRF for states in another frame, with the Earth turned as it
  stands at the first state; or in the Earth-fixed ITRF with
  `frame="earth-fixed"`. The Earth is an ellipsoid with a latitude and
  longitude grid; with Cartopy installed, it has coastlines and its land and
  water are filled in the filled ground-track maps' colors (`land=`,
  `water=`), with the orbit in their track's dark purple. `fig=` adds orbits
  to a figure. The figure stores its numbers as four-byte floats, keeping
  it about a megabyte. The `plot` extra now includes Plotly 6.0 or later,
  which writes arrays in binary (Plotly 5 makes pages about three times as
  large); `import tellurion.plot` doesn't import it.
- `plot_skytrack`, `animate_skytrack` and `animate_tracks` mark the Sun and
  the Moon with `sun=True` and `moon=True`, where they are when the RA/Dec
  grid is drawn, if above the horizon. In the animations they move by the
  grid's `grid_refresh` rule (#181).
- The sky view draws the stars with `stars=True`, or to a given magnitude,
  such as `stars=4`: the stars of the Yale Bright Star Catalogue brighter
  than magnitude 4, bundled with Tellurion, sized by brightness, with names
  from the IAU Catalog of Star Names for those brighter than magnitude 1.
  They turn with the sky in the animations by the `grid_refresh` rule
  (#181).
- The sky view draws the constellation figures with `constellations=True`:
  d3-celestial's (BSD 3-Clause), after the IAU's constellation charts,
  bundled with their licence, each line a great-circle arc between its
  stars. They turn with the sky in the animations as the stars do (#181).
- `FrameDescriptor("Sun", "ICRF")`, the Sun-centered frame with ICRF axes,
  alongside the Moon-centered one.
- `tellurion.plot.plot_parametric` plots one orbital element against
  another, such as the eccentricity vector's `cex` and `cey`, as the orbit
  evolves (#32). With `time_ticks`, ticks cross the curve at that interval,
  like the ties of a railroad track, labeled with elapsed or UTC time. The
  Plotting page shows a frozen orbit's eccentricity vector.
- The Mean and osculating elements tutorial plots `leo2`'s eccentricity
  vector over two months with `plot_parametric`: a circle at the J2 rate of
  the perigee, centered off the origin by J3, which explains the uneven
  perigee motion of a nearly circular orbit and shows a frozen orbit (#32).
- `tellurion.plot.animate_groundtrack` plays a ground track as a movie: the
  satellite moves along the track over the map, leaving the track flown,
  with a clock, and `duration` sets how long the orbit takes to play.
  `tellurion.plot.player` turns an animation into a player for notebooks and
  web pages, with a slider and buttons to play, pause and step. It stores
  PNG frames with a 64-color palette, a quarter of their full-color size.
  The Plotting page shows one.
- `tellurion.plot.plot_skytrack` draws a satellite's passes over a ground
  station on its sky: an azimuth-elevation disk seen looking up, as on a
  star chart, with north up, east to the left and the zenith at the center
  (#33). Passes are split where the elevation crosses the station's
  `minimum_elevation`, interpolated between states so they agree with the
  visibility events, and shaded from first to last, with start and end
  markers and time ticks. `radec_grid=True` adds dashed ochre right ascension and
  declination lines, computed with Tellurion's Earth orientation data, not
  Astropy's, so they line up with the track and need no network.
- `tellurion.plot.plot_access` draws a timeline of when each ground station
  can see a satellite, a bar per pass, labeled with the number of passes and
  the time in view; `tellurion.plot.plot_observations` plots azimuth,
  elevation, range and range rate against time, with the passes shaded and
  `pass_index=` to zoom to one (#32). Both take pass times from the
  visibility events when the result has them.
- `tellurion.plot.animate_skytrack` animates a station's sky, with the
  satellite's elevation and azimuth while it is in view and the time to its
  next rise otherwise; `tellurion.plot.animate_tracks` plays a ground track
  and the sky tracks of one or more stations together, on one clock. All
  three animations take `pass_slowdown=`, which runs time slower during
  passes so they get more frames, and the clock says so, and `skip_gaps=`,
  which gives no frames to long gaps between states, such as the one after
  a result's initial state.
  With `radec_grid=True`, the animated skies' RA/Dec grid turns with the
  sky: it is redrawn when more than `grid_refresh` (default 10 minutes) out
  of date.
- A `slow` test marker, for tests over about 5 s: the long DSST
  propagations, the tutorial runs, and the user guide's Plotting and
  Propagation pages. `pytest -m "not slow"` is a quick check, about 90 s
  instead of over 9 minutes.

### Changed

- `plot_groundtrack`'s `cartopy=` keyword is renamed `map=`, which says what
  it chooses, a map rather than plain longitude and latitude axes, rather
  than the library that draws it. `cartopy=` still works, with a
  `DeprecationWarning`. The new `animate_groundtrack` and `animate_tracks`
  take `map=` too.
- The Quickstart tutorial draws its ground track on a map when Cartopy is
  installed, as in the docs and in Colab, where its setup cell now installs
  `tellurion[maps]`; the altitude is plotted in its own figure.
- In the documentation, the section navigation nests the current page's
  headings under it, so a page's sections are in the sidebar where the page
  is listed, instead of in a separate "On this page" list below the
  navigation.
- A new Cartopy map from `plot_groundtrack` fills land in a subtle tan and
  water in pale blue, with the new `land=` and `water=` keywords to change
  or leave out either (#32). The track on it is dark purple unless a
  `color` is given, and the revolution shading starts closer to the full
  color. A test checks that every shade keeps 3:1 contrast against both
  fills, for normal vision and each common color-vision deficiency. Cartopy
  downloads the land outlines once, as it does the coastlines.
- The Plotting page's ground tracks are drawn on these maps, as the
  tutorials' are; they were on plain axes. The user-guide test hides
  Cartopy, so it still draws them on plain axes and needs no network.
- The examples on the "Position, Velocity, and Time" page run when the docs
  are built and in the test suite, and show their output (#123). The OEM
  example reads the Artemis II Orion trajectory that the Multibody tutorial
  uses. The Horizons example stays unrun, because it needs network access.
- The examples on the Elements, Ground Stations and Observations, Lambert
  solver, AstroPy Extensions and API Reference pages run when the docs are
  built and in the test suite, and show their output (#123). The visibility
  example propagates a sample orbit for a day, and the Lambert frames
  example shows the error for an Earth-fixed position before transforming
  it.
- The HDF5 Serialization page's examples run when the docs are built and in
  the test suite (#123). They write into a temporary folder that's removed
  afterwards. The recursive-save example uses nested dicts rather than
  Munch, which isn't a Tellurion dependency, and says a Munch saves the same
  way.
- The Structured Quantities page's `>>>` examples are executed blocks, run
  when the docs are built and in the test suite, so the page shows real
  output (#123). The error examples are checked to raise. The random
  examples use a seeded generator, so their output is repeatable.
- The Propagation and Installation pages' examples are executed blocks too,
  except those that need the network or a Space-Track account, so every
  user-guide page that can run its examples does (#123).
- A test fails on any Python example in the user guide that isn't executed,
  unless a `.. not run: <reason>` comment before it says why (#123). The
  examples that need the network, a Space-Track account or Cartopy's
  downloads carry one. CONTRIBUTING describes the marker.

### Fixed

- The Cesium viewer draws the globe in Google Colab. There, a web worker
  can't import CesiumJS's modules from the CDN, and CesiumJS, whose
  workers build the globe's surface and shapes, showed the timeline and
  dial but no globe. Where that's so, the workers now run in hidden frames
  of the page instead; elsewhere they stay workers.
- The station geometry tutorial's tickboxes show in Colab, whose
  ipywidgets 7 has no `_repr_mimebundle_` for them.
- On a computer with no Java installed, such as a typical Windows laptop,
  Orekit starts on the Java runtime that comes with Tellurion, through
  `jdk4py`: it failed with "Orekit support is not available or failed to
  initialize", since JPype doesn't look for that runtime. A Java installed
  on the system or named by `JAVA_HOME` is still used first.
- On Python 3.13 and later, the top-level functions that wrap
  `tellurion.ork`'s, such as `tell.lambert`, have exactly their
  implementations' docstrings: the compiler now strips docstrings'
  indentation, and the wrappers' docstrings, read from source, are cleaned
  the same way.
- With `oem` 1.0, an OEM file in GPS time is read on GPS time again, not
  Astropy's "local" scale, and an unsupported time system, such as MET,
  raises again: `oem` 1.0 gives epochs it has no scale for as "local"
  Times, where 0.4 gave datetimes.
- A state in the Moon-centered ICRF frame can be observed from a ground
  station: `state_to_observation` failed with a Java `NoSuchMethodError`,
  because Orekit asks the frame for a static transform, a default method
  that the frame's JPype proxy didn't provide.
- Examples on the "Position, Velocity, and Time" page that were wrong or
  couldn't run (#123):
  - the position-only example gave meter values in km;
  - the 3-D plot read meters as km, under a "(km, km/s, MJD)" comment;
  - the time-series example rendered as a quote, not as code;
  - the concatenation, time-series and event-label examples used names they
    didn't define, and the event labels shown weren't what propagation gives.
- Examples on the Elements, Ground Stations and Observations, and Lambert
  solver pages that couldn't run (#123): the predicates used `kep.els`, now
  `kep.elements`, and a state they didn't define, and the visibility and
  Lambert examples used names they didn't define. A broken paragraph on the
  Elements page rendered as a quote.
- The HDF5 Serialization page's examples couldn't run: they used `obj`,
  `state_array`, `time` and `propagated_pvt` without defining them, and the
  file tree shown wasn't what `print_tree` prints (#123).
- The Structured Quantities page's outputs were stale: Astropy now prints a
  unit for each field, `(deg, deg)` rather than `deg`, and an error message
  had changed. The "traditional" construction it compares with
  `make_quantity` built a one-row array, not the scalar `make_quantity`
  gives (#123).
- The Propagation page's parameter Jacobian example read a Jacobian from a
  prepared propagation without drag-parameter partials, so it raised
  `KeyError`; it now prepares one with the drag area selected. The
  Installation page's HDF5 example used undefined names (#123).
- A ground track's `time_labels="absolute"` labels, with ticks a day or more
  apart, all gave the same time of day after the first; they give the date
  (#32).
- The full test suite failed when `tests/test_plot.py` ran before the
  Plotting page's user-guide test: an Orekit cache made the page's DSST
  example fail after earlier propagations (#169). Until that is fixed, the
  user-guide test runs that page in a fresh process. Unplayed test
  animations are also cleaned up within the plot tests, so their warning no
  longer appears in later ones.

## [0.2.1] - 2026-12-25

### Added

- Time along a ground track (#34). `plot_groundtrack` marks the last
  state with a square, as well as the first with a circle, so the direction
  of travel shows (`end_marker=False` turns it off). `time_ticks=10*u.min`
  puts a dot on the track at that interval, labeled with the elapsed time,
  or with the UTC time with `time_labels="absolute"`. `revolutions=True`
  draws each orbital period, counted from the first state, in its own shade
  of the track's color. The "Earth-fixed output and ground tracks" tutorial
  uses it to show each orbit's westward shift.

- `plot_groundtrack(..., visibility=True)` draws each station's visibility
  circle: the satellite is above the station's minimum elevation while the
  track is inside it. `tellurion.plot.visibility_circle` computes the
  circle (#34).

- A `maps` extra: `tellurion[plot]` plus Cartopy, so that
  `plot_groundtrack` draws on maps with coastlines. The documentation is
  built with it, so the tutorials' ground tracks are maps, and the `dev`
  extra includes it (#34).

- `tellurion.plot`, an optional plotting module, installed with the `plot`
  extra (`pip install "tellurion[plot]"`), and a Plotting page in the user
  guide (#32). `plot_elements` draws orbital elements over time, one panel
  per element. `plot_groundtrack` draws a ground track, split at the ±180°
  meridian, with ground stations, on a Cartopy map with coastlines if
  Cartopy is installed. Both take a propagation result, a series of states
  or an ephemeris table, accept `ax=`, and return the axes.
  `import tellurion` doesn't import Matplotlib.

- The Quickstart, "Earth-fixed output and ground tracks" and "Mean and
  osculating elements" tutorials use `tellurion.plot` for their ground
  tracks and element plots, in place of their own plotting code (#32).
  `plot_groundtrack` sets up empty axes passed as `ax=` as a map.

- `tests/test_user_guide.py` runs the user guide's executed examples with
  the other tests, each page's blocks in order and offline, so a broken
  example fails a test, not only the documentation build. The contributor
  guide says how to write examples so that they run (#123).

### Fixed

- `elementval` and `tselements` give equinoctial or circular elements from
  a Cartesian state when the names need them, as the user guide said they
  did, instead of raising `KeyError`: for example
  `tselements(ephem, ["sma", "ex", "ey", "hx", "hy", "ml"])`. Names from
  more than one element type in one request raise `ValueError`; names the
  types share (`sma`, `inc`, `raan`) give Keplerian values as before (#147).

- Python no longer hangs at exit when Tellurion's first Orekit call ran in
  a worker thread, for example in a thread pool or in Streamlit's
  `AppTest`. The thread that starts the JVM is detached from Java right
  away, and re-attaches as a daemon thread on its next Java call (#144).

- Several user-guide examples that couldn't have run: the eclipse example
  called `ephemeris()` on the transitions, which are already a table with
  the default output (only a PVT has that method), the element workflow used
  NumPy without importing it, and `tselements` was given equinoctial
  element names, which it doesn't accept.

### Changed

- The release checklist, `RELEASE.md`, says to merge `develop` into
  `production` with a merge commit, never a squash, and to fast-forward
  `develop` to the release tag afterwards.
- The user guide's propagation examples use one-step propagation, and run
  when the docs are built, so they can't go stale (#23, #123). This covers
  the Propagation page, the installation quickstart, the element workflow
  and the Lambert example. Two-step propagation keeps its own section,
  which says when it's still useful and why one-step is the better default.
- The Propagation page no longer compares the propagators' speed. DSST's
  speed claims, including a 2–10× speed-up over numerical integration, are
  under review in #119.

## [0.2.0] - 2026-12-25

### Added

- A "Quickstart" tutorial, first on the tutorials page and linked from
  Getting Started: an ISS-like orbit from its elements, its period checked
  against Kepler's third law, three orbits propagated with J2, and its
  ground track and altitude plotted (#48).

- A contributor guide, `CONTRIBUTING.md`: branches, checks, where
  examples and tutorials go, and how to write and publish a tutorial (#49).

- A "Pair separation" tutorial, the first in a new Applications group,
  rewritten from `application/pairsep.py` for the current API: a 0.5 m/s
  release push for five orbits against the Clohessy-Wiltshire drift
  (within 0.3%), the push for 100 km in a day (0.386 m/s, 99.6 km
  propagated), differential drag between objects with 1 and 2 m² growing
  with the square of time (99 km after 5 days, 398 km after 10), and a
  payload and stage from 220 km reaching the altitude limit after 65.9 h
  and 16.7 h, close to the ratio of their areas (#89).

- A "Mean and osculating elements" tutorial: DSST osculating and mean
  elements of `leo2` over a day (the osculating semimajor axis swings
  4.4 km, the mean one is constant); the mean node rate against the J2
  formula; DSST and Brouwer-Lyddane mean elements of the same state
  differing; drag decay of 672 m in 30 days, visible in DSST mean
  elements and hidden in the osculating swing, with longer DSST steps and
  ephemeris mode; and a Brouwer-Lyddane mean conversion that fails for
  `leo2` and converges with more iterations (#89).

- A "Propagating published element sets (TLE and SGP4)" tutorial: a
  recorded Sentinel-3A element set (`sentinel3a.h5`, moved from `demos/`
  beside the tutorials) propagated with SGP4; the osculating semimajor
  axis varying by 18 km about the mean one; the inclination matching the
  element set's in TEME but not in EME2000; a numerical propagation from
  the element set's elements treated as osculating ending 800 km from
  SGP4 in a day, against 1.8 km from SGP4's state; and the node advancing
  at the Sun's rate (#89).

- An "Earth-fixed output and ground tracks" tutorial: transforming
  propagated states to ITRF, geodetic latitude, longitude and altitude,
  and plotting ground tracks with Matplotlib. It checks the track's
  westward shift per orbit against the Earth's rotation and J2's node
  regression, the highest latitude against the inclination, and the
  altitude of the circular `leo1` orbit against the Earth's flattening.
  The `geo1` and `gps1` tracks show a stationary longitude, a repeat
  after one sidereal day, and the 0.15° latitude wander that precession
  since J2000 gives an orbit equatorial in EME2000 (#89).

- A "Multibody propagation: Artemis II" tutorial, in a new "Further
  propagation" group: Orion's published trajectory read from a CCSDS OEM
  recording (`docs/source/tutorials/data/artemis2_orion.oem`, made from JPL
  Horizons by `tools/record_orion.py`), the lunar flyby in Moon-centred
  coordinates, a 16-hour propagation across the flyby within a kilometer of
  the published trajectory, why a barycentric propagation needs the Sun and
  Jupiter, finding burns and joins from unexplained velocity changes, and a
  checked multibody state transition matrix. It takes over `stm1`'s
  multibody section. The docs and Colab builds install the `oem` extra
  (#89).

- An "Events and lifetime" tutorial: the `events` dictionary; eclipse
  transitions for the `leo1` sample orbit, with the umbra's duration
  checked against the cylindrical-shadow formula and the beta angle;
  merging transitions with samples; and the lifetime of `leo3` under drag,
  with the altitude stop, `unreached_times`, and the lifetime's inverse
  proportion to the drag coefficient. The Relative motion tutorial no
  longer promises closest-approach events, which Tellurion doesn't detect
  (#89).

- A "Sensitivity to force-model parameters" tutorial: how J2 changes the
  state transition matrix of the `leo1` sample orbit, coupling a radial
  offset into cross-track motion through the node regression, checked
  against the differential nodal rate; the drag-coefficient and area
  Jacobians, checked against perturbed propagations (the error grows as
  the square of the change); and an augmented covariance, in which the
  drag coefficient's uncertainty grows as t² against the initial state's
  t. It takes over `stm1`'s force-parameter Jacobian section (#89).

- Tutorials link to each other: the first mention of another published
  tutorial, and each one in a "Next" list, is a `{doc}` link. The Colab
  build's `tools/rtd_links.py` turns these into links to the production
  docs, and a test checks that every link names a published tutorial
  (#89).

- A "Numerical propagation and perturbations" tutorial, in a new
  "Perturbations and events" group: force environments and propagators,
  compared over a day of the `leo1` sample orbit; how much each degree of
  the gravity field matters; J2's node and perigee rates for `vang1`,
  checked against the secular formulas; drag's decay, the density models,
  and the drag paradox in LVLH coordinates, checked against
  S ≈ −(3/4) n ȧ t²; and choosing integrator tolerances. Brouwer–Lyddane
  is left out of the comparison until #109 is settled (#89).

- A "State transition matrix" tutorial, replacing `stm1`: requesting and
  reading the two-body STM for the `leo1` sample orbit, checking its
  predictions (the error grows as the square of the perturbation), the STM
  in LVLH coordinates, checked against the closed-form Clohessy–Wiltshire
  STM, and carrying a covariance forward, with the along-track growth
  plotted. `stm1`'s drag-parameter Jacobian and multibody STM examples move
  to the planned *Numerical propagators and perturbations* and *Multibody*
  tutorials; meanwhile the user guide covers both (#89).

- A "Relative motion" tutorial: LVLH and NTW relative states, checked
  against Curtis example 7.1 both by recomputing his procedure and against
  his printed answer, the flight-path-angle rotation between the frames,
  the inverse transforms, and a leader–follower pair and a 1 km radial
  offset over three orbits of the `leo1` sample orbit, with the
  Clohessy–Wiltshire drift and the curvature of LVLH coordinates. The
  tutorials page's "Propagation" group is renamed "Motion and sensitivity"
  (#89). It also reproduces Curtis example 7.2's closest approach with
  ephemeris-mode searching, checked against an independent NumPy
  Kepler-equation calculation: 109.8 km at 23.74 h, not the 105.5 km at
  25.75 h the book prints.

- A "Working with results" tutorial: slicing, merging and concatenating
  series of states, extending, filtering, joining and plotting tables,
  comparing results with `magdiff`, plain arrays, and saving and loading
  states, tables and dictionaries with HDF5, with the frame kept. Its Colab
  setup installs the `hdf5` extra, so the tutorial build now keeps extras
  when it pins the install (#89).

- A "Propagation basics" tutorial: two-body propagation of the `ell2`
  sample orbit, reading a `PropagationResult`, single times and sequences
  and `include_init`, absolute times, element and Cartesian initial states
  and their frame, the direct, callback and ephemeris modes and when to use
  each, backward propagation, and selecting states by index and time (#89).

- A "Frames and time" tutorial: frame descriptors, transforming states to
  the Earth-fixed frame (a geostationary orbit standing still, and the
  precession that makes it wobble), geodetic coordinates both ways, the
  GCRF, TEME and barycentric frames, tagging versus transforming, and times,
  time scales and sidereal time. It uses the `ell2` and `geo1` sample
  orbits (#89).

- An "Orbital elements and conversion" tutorial: Keplerian elements given
  several ways (size and shape, altitudes, mean motion), conversion to and
  from states, mean and true anomaly, angle ranges and checks, equinoctial
  and circular elements and when to use them, `elementval`, and series of
  element sets. It uses the `ell2`, `leo2`, `geo1`, `ell1` and `leo1` sample
  orbits, and replaces the `orbital_state_conversion` tutorial (#89).

- An "Orbital state" tutorial: states in Cartesian and spherical
  coordinates, units, position-only states, and series of states with
  ephemeris tables, using the `ell2` sample orbit. It is the first of the
  tutorial sequence planned in #89, under a new "States and elements"
  heading on the tutorials page.

- Sample orbits: `tell.sample_orbit(name)` returns one of a fixed set of
  named orbits (`leo1`, `leo2`, `leo3`, `geo1`, `ell1`, `ell2`, `vang1`,
  `gps1`) as a Keplerian element set, and `tell.SAMPLE_ORBITS` describes
  them. The test fixtures are now built from them, and the tutorials will
  use them. `leo3` is new: a 222 km orbit that decays in about 6 days
  under drag, for lifetime estimates (#94).

- Every published tutorial runs in the tests (`tests/test_tutorials.py`),
  which also check its Colab setup cell and its `examples.rst` entry, and
  the docs build fails if a tutorial raises. `tools/tutorials.py` builds the
  Colab notebooks from every published tutorial instead of a fixed list, and
  pins their install to the released version. Colab notebooks are now synced
  from `production` only, and the unmaintained `cartprop1` tutorial is no
  longer published (#87).

- Astropy-style ruff configuration: Astropy's rule families and permanent
  exceptions in `pyproject.toml`, rules still to fix in `.ruff.toml`, and
  code formatted with `ruff format`. A pre-commit hook and a CI job run
  `ruff check` and `ruff format --check` on `tellurion` and `tests`; the
  formatting commit is listed in `.git-blame-ignore-revs`. The `dev` extra
  installs ruff and pre-commit instead of black and flake8.
  `tellurion/astro` is excluded until #24 (#53).

- `tell.lambert`, `tell.ntw`, `tell.inv_ntw`, `tell.lvlh`, `tell.inv_lvlh`
  and `tell.timerange` are top-level wrappers listed in `__all__`, with
  their implementations' signatures and docstrings (#64).
- A `spacetrack` extra, `pip install "tellurion[spacetrack]"` (#64).

- Frame descriptors for TEME, true-of-date `TOD` and mean-of-date `MOD`, and
  for named ITRF realizations such as `ITRF2014` or `ITRF-93`, resolve to
  Orekit frames. OEM states in these frames can now be transformed, and
  `earth_fixed_to_geodetic` accepts them (#62).
- One-step `propagate` propagates backward with every propagator, as it
  already did for multibody: times may be nonincreasing and at or before the
  initial epoch, in direct, callback and ephemeris modes, with events (#59).
- `IntegratorOptions.mean_conversion_damping` sets the damping of Orekit's
  fixed-point conversion from osculating to Brouwer-Lyddane mean elements.
  By default, `None`, the conversion is tried undamped and then with damping
  0.5.
- Earth-fixed frame `FrameDescriptor("Earth", "ITRF", FrameKind.BODY_FIXED)`
  (IERS 2010, the same frame as the force environment's Earth). Transform
  propagated states to Earth-centered, Earth-fixed coordinates with
  `state.transform_to(...)` or `transform_state`.
- `transform_state` and `PositionT`/`PositionVelocityT.transform_to`, which
  transform positions as well as full states.
- Geodetic coordinates: `lla`, `geodetic_to_earth_fixed` and
  `earth_fixed_to_geodetic`. `earth_fixed_to_geodetic` accepts states in any
  supported frame, transforming inertial ones to ITRF at each epoch, so a
  propagation result gives a ground track in one call; untagged states are
  rejected.
- `tell.Station(location, name, minimum_elevation, height)`, a validated
  ground station used by every observation and visibility function. The
  location is an LLA quantity or an Astropy `EarthLocation`.
- Orthometric (above sea level) and ellipsoidal station heights, and
  `geoid_height` to convert between them, using the Orekit gravity field
  (within about 1 m of EGM96).
- Range rate in `state_to_observation` when the state has a velocity.
- Range-rate-only and other partial observations in `azelrange`.
- `observation_to_position` for series of observations.
- `DEFAULT_EARTH_MODEL` constant.
- `DEFAULT_EARTH_MU` constant and `plane_names`, the element names
  describing an orbit's size and shape.
- States can be created from spherical coordinates: `PositionT` and
  `PositionVelocityT` with `spherical=` now convert to Cartesian, for single
  states and series, in any units (#35).
- `spherical_angle_names(frame)`, the spherical angle field names for a frame.
- "Ground Stations and Observations" documentation page, Earth-fixed state
  and ground-track section, and an Earth-model section.

### Changed
- The bundled Orekit data is refreshed to orekit-data commit `fb5f027`
  (December 2026): Earth orientation predictions now run to 2028-01-22,
  and observed space weather to the start of December 2026.
- The README, which is also the PyPI description, now says who Tellurion
  is for and what it does: a features list, installation with the
  optional extras, a short tested example, and links to the quickstart,
  tutorials, user guide, API reference and license (#48).
- The installation guide groups the Orekit data, space-track.org, CCSDS
  OEM and JPL Horizons under "Data sources". The Orekit data section is
  written for users: what is installed, what goes stale, and how to use
  newer data with `TELLURION_OREKIT_DATA`. Refreshing the bundled snapshot
  moves to the release checklist (#48).
- Documentation, comments and messages use US spelling throughout (*meter*,
  *center*, *behavior* and so on); the contributor guide says so (#117).
- The documentation's top bar has five entries instead of twelve: Getting
  Started, User Guide, Tutorials, API Reference and Contributing. The new
  User Guide page groups the user-guide pages under captions (States,
  frames and elements; Propagation and design; Observations; Data sources
  and files; AstroPy integration), which the sidebar also shows; the home
  page describes each section, and the contributor guide is included as a
  docs page (#48).
- Every mention of a published tutorial in another tutorial is now a link,
  not just the first; this also links State transition matrix's
  introductory mention of *Relative motion*, which was missed. The
  tutorials page's sidebar groups the tutorials under the same headings
  as the page (#49, #48).
- **Breaking:** `spacetrack` is an optional dependency, installed with
  `pip install "tellurion[spacetrack]"` and imported only when a
  space-track function is called, like `oem` and `horizons` (#64).
- `munch` is no longer a runtime dependency; it is in the `dev` extra,
  for `demos/obsdemo.py`, which now defines the state and propagation it
  used to import from `demos/propdemo.py` (#89).
- **Breaking:** `prefunits`, `siunits` and `orkunits` are read-only
  mappings. Changing `prefunits["length"]` used to leave its `gravconst`
  unit stale, and changing `siunits` changed `orkunits` too. To use other
  units, pass your own mapping, such as
  `tell.gravconstunits({**tell.prefunits, "length": u.m})`;
  `gravconstunits` now returns a copy instead of changing its argument
  (#64).
- **Breaking:** only the public Orekit-backed functions are reachable as
  `tell.X` and `tellurion.ork.X`, from an explicit list. A scan of the
  submodules used to export every module-level name, including internal
  ones such as `posvelsiu`, `unnormcoef`, `kaprep` and `SGP4prep`; these
  are still available from their submodules (#64).
- **Breaking:** removed dead code: the `tellurion.astro.quant` module,
  which nothing imported and which duplicated `quantity_utils`, and
  `force.celestial`, `prop.blprep_def`, `prop._moon_cartorb` and
  `PositionBase._make_instance`, which had no callers (#64).
- `Quantity.tovector` is defined once, in `tellurion.astro.units`, instead
  of three times (#64).
- `get_stclient` keeps a client it prompted for inside Tellurion, instead of
  setting `stclient` in the `__main__` namespace. An `stclient` you define
  in your session or startup file is still used (#64).
- `TELLURION_OREKIT_DATA` must name a directory of Orekit data; otherwise
  initialization says so, instead of failing later (#64).
- **Breaking:** element-set angles are in [0°, 360°): `raan`, `argper`,
  anomalies, longitudes and latitude arguments, whether built with
  `kepler`, `equinoctial` or `circular` or converted from a state, and from
  `elementval` and `tselements`. `kepler` wrapped `raan` and `argper` to
  [-180°, 180°) (so `raan=270°` became -90°), and converted elements had
  Orekit's mixed ranges, including unwrapped circular and equinoctial
  angles. Inclination is not wrapped (#61).
- **Breaking:** `kepler`, `equinoctial` and `circular` validate their input,
  raising `ValueError` for a missing element, both or neither time element
  (such as `ma` and `ta`), an unknown name, a value of the wrong physical
  type (such as an inclination in meters), an inclination outside
  [0°, 180°], or array lengths that don't match each other or the times.
  Scalars broadcast against arrays, and arrays without a time now have the
  same one-row-per-set layout as with a time (#61).
- **Breaking:** `pvt(elset, forceenv)` and `ElementSetT.pvt(forceenv=None)`
  take a force environment; the unused `dttm` parameter of `pvt` is removed
  (#61).
- `.kepler()`, `.equinoctial()` and `.circular()` of a state in another
  Earth-centered frame, such as GCRF or ITRF, transform it to the
  environment's frame first, as `earth_fixed_to_geodetic` does, instead of
  raising "state frame does not match". Element sets stay in the
  environment's frame (#61).
- **Breaking:** `aux` of a state series holds a NumPy array per key, with
  one entry per state, instead of one space-separated string; a single
  state holds one entry. Event labels are `array(['s', 'p', 'u'])` rather
  than `'s p u'`: drop any `.split()` on them. Labels may now contain spaces
  or be empty. `aux` checks the length of each entry, rejects a string for
  a series, and `==` between two `aux` dicts still returns one bool. HDF5
  files with the old string labels still load (#60).
- **Breaking:** `PositionT`, `PositionVelocityT` and `ElementSetT` reject a
  number of times that differs from the number of states, such as 2 times
  for 3 states, which were accepted before (#60).
- **Breaking:** `concatenate` and `merge` reject objects of a different type,
  and mixing objects with and without times; an `aux` key missing from some
  objects is filled with empty strings instead of misaligning rows (#60).
- `ephemeris(coordinate_type=...)` accepts only `"cartesian"` and
  `"spherical"`; a misspelt value gave spherical output before (#60).
- `timeorder` sorts with one stable `argsort` instead of building one object
  per row (#60).
- **Breaking:** spherical angle fields are named by frame kind. Inertial
  and untagged states keep `rtasc` and `decl`; Earth-fixed, local orbital
  and custom frames use `lon` and `lat` (with `lon_r`, `lat_r`), which are
  geocentric spherical angles, distinct from the geodetic `longitude` and
  `latitude` of `lla`. Ephemeris columns follow (#35).
- **Breaking:** observation functions take a `Station`, and are renamed:
  `state_to_observation` (was `aereci`), `observation_to_position` (was
  `eciaer`) and `site_state` (was `sitevec`). See [Migration](#migration).
- **Breaking:** a station given in LLA reads its height as orthometric (above
  sea level) by default. Pass `height="ellipsoidal"` for height above the
  ellipsoid, the previous meaning.
- **Breaking:** `EarthObservationT.loc` is renamed `station`.
- **Breaking:** `events["visibility"]` takes a sequence of `Station` objects,
  and station names must be unique.
- `earth_model` is the one way to choose the ellipsoid, in `ForceEnvironment`
  and in the geodetic functions. It accepts any letter case and is stored in
  lowercase.
- `observation_to_position` returns a `PositionT` tagged with the force
  environment's celestial frame.
- `kepler` accepts any two independent quantities for the orbit's size and
  shape (`sma`, `memo` or `period`; `ecc`; `radper` or `altper`; `radapo` or
  `altapo`), computes all of them, and stores them in the element set. More
  may be given if they agree; conflicting values raise `ValueError`. Element
  sets from `PositionVelocityT.kepler()` include them too. `kepler` takes a
  `forceenv` keyword for the Earth model used by altitudes.
- **Breaking:** `PositionT.to_array` and `PositionVelocityT.to_array` write
  km and km/s by default, the units `pvtcart` assumes, so
  `pvtcart(state.to_array(), None)` reads the state back unchanged. A new
  `specunits` keyword chooses the units (`tell.siunits` for the previous m
  and m/s). Times are written in UTC by default; a `time_scale` keyword
  chooses another, and `pvtcart` takes the same `time_format` and
  `time_scale` keywords to read them (#56).
- `from_array` and `to_array`/`Time.to_array` take a `scale` argument.
- The `events` dictionary for Earth propagation is validated as for
  multibody runs: missing keys take their defaults (altitude limit 125 km, no
  eclipse or visibility events, no STM), `"altitude": None` or `False` turns
  the limit off, and unknown keys or malformed values raise `ValueError`. The
  multibody message for an unknown key is now "unsupported event option"
  (#57).
- Event conditions are checked at least every 10 s for visibility and every
  60 s for eclipse and altitude, instead of Orekit's default 600 s (#57).
- **Breaking:** Earth propagation, like multibody, raises `ValueError` when
  the initial state is already below the altitude limit (125 km by default),
  since the run would never stop there. Set `events["altitude"]` to `None` to
  propagate without the limit (#57).

### Removed
- **Breaking:** `earthloc`, `observer_location`, `is_station`, `nullisland`,
  `GeodeticLocation` and `EarthLocationInput`.
- **Breaking:** the aliases `sitevec`, `eciaer`, `aereci`,
  `observation_to_state`, `lla_to_cartesian` and `cartesian_to_lla`.
- The unused `tellurion.ork.obs` module.
- **Breaking:** `allplane`; `kepler` now does its work (#8).
- The broken example notebooks in `tellurion/examples/` (their content
  moves into the docs tutorials, #89), the `docs/docexample.rst` and
  `docs/layout.text` templates, and the unused `application/unusedasp.py`
  and `application/oemdata.py`. The debugging helper
  `application/find_orekit.py` moved to `tools/` (#88).
- `demos/propdemo.py`, `application/pairsep.py` and the unpublished
  `cartprop1` and `cartprop2` tutorials, now covered by the tutorials
  (#89).

### Fixed
- An Orekit data directory that can't be used, such as a
  `TELLURION_OREKIT_DATA` without Orekit data, now says so in the error:
  "Orekit data could not be loaded: … is not an Orekit data directory …".
  Before, the message said to install Java and orekit-jpype, and the real
  reason was only in the chained exception. Other initialization failures
  keep the Java advice and now include their reason. The data errors are
  `OrekitDataError`, a `RuntimeError` subclass.
- Ephemeris tables keep their states' frame (#102). `ephemeris()` records
  it in `table.meta["frame"]`, and `.pvt()` on a table, row or slice tags
  the states with it, where before they had no frame. That made an
  Earth-fixed state taken from a table fail geodetic conversion and frame
  transforms, and `propagate` treat its coordinates as inertial without
  error. A `FrameDescriptor` HDF5 serializer carries the frame through
  saved tables.
- Pairing sequences of different lengths raises instead of silently
  dropping the extra items, in `tselements`, visibility events, station
  observations, `magdiff`, spherical coordinates and state functions (#53).
- `orekit_available` caught every exception from importing `tellurion.ork`;
  it catches only `ImportError`. Finding the geoid's gravity field caught
  every exception; it catches only `OrekitException` (#53).
- `location` and `elev` caught every exception, including
  `KeyboardInterrupt`, and the elevation request had no timeout. They catch
  only network and lookup failures, and give up after 30 seconds (#64).
- A timeout downloading Orekit data skipped the fallback URL; it now tries
  the next one, as other network errors did. An archive with a path outside
  the destination is refused (#64).
- DSST tesseral gravity used the WGS84 Earth angular velocity, unlike every
  other model, which uses the IERS 2010 value from the force environment.
  The two are equal today, so results don't change (#64).
- Element sets as series: `pvt()` of an array element set, and `.kepler()`,
  `.equinoctial()` and `.circular()` of a state series, raised errors; they
  now convert row by row (#61).
- HDF5 saved only single Keplerian element sets: an array set failed to
  save and an equinoctial or circular set failed to load. Any element set
  now round-trips with its units (#61).
- A `MeanElementSetT` loaded from HDF5 was not equal to the saved one,
  because its TLE came back as a tuple (#61).
- `statefnval` counted a getter's local variables as parameters, so a
  one-argument getter with a local variable was called with two (#61).
- `sma` treated Quantity subclasses, such as `Distance`, as plain numbers
  and raised (#61).
- Converting a state without an epoch to elements raised
  `UnboundLocalError`; it now raises `ValueError` (#61).
- Slicing a series with `aux` left lists in it, so `ephemeris()` and
  `concatenate` then failed (#60).
- Equality of state objects: `p == p.copy()` raised for a series, and for a
  single state the result changed once `.spherical` was computed. `==` now
  compares times, frame, coordinates and `aux`, and returns one bool;
  `ElementSetT ==` returns one bool for a series too. The state `repr`
  shows coordinates. State objects are unhashable, as mutable objects (#60).
- States without a time: `len`, indexing and `PositionVelocityT.copy()`
  crashed, and concatenating two such states left a two-row object marked
  scalar (#60).
- Concatenating two single `PositionT` states without structured
  coordinates gave a flat 6-vector instead of two rows (#60).
- `ntw` and `lvlh` paired secondary and reference states silently,
  truncating to the shorter series and ignoring their epochs. They and their
  inverses now require one reference per state at the same epoch, and raise
  `ValueError` otherwise, including for a single reference with a series,
  which crashed (#62).
- `inv_ntw` and `inv_lvlh` accepted states in the other local frame, giving
  wrong results, such as 130 m off for `inv_lvlh(ntw(...))`. They now raise
  `ValueError` for relative states tagged with other axes (#62).
- `lambert` ignored the frames of its positions, solving GCRF positions as
  EME2000 and Moon-centered ones about the Earth. It now solves in the frame
  of the first position, transforms the second into it, rejects frames that
  are not Earth-centered and inertial, and tags its result. Its return
  annotation is now one two-row `PositionVelocityT`, as it returns (#62).
- States converted from Orekit orbits and spacecraft states are tagged with
  their frame, so relative, Lambert and other results no longer come back
  without a frame. An untagged or Orekit reference in `inv_ntw` and
  `inv_lvlh` now gives a result tagged with its frame, EME2000 by default,
  instead of an untagged one (#62).
- `siderealtime` with a station subtracted the longitude instead of adding
  it, giving the wrong local sidereal time everywhere except Greenwich. It now
  matches Astropy's local mean sidereal time (#63).
- `pvtcart(state.to_array(), None)` returned positions and velocities 1000
  times too large, because `to_array` wrote meters and `pvtcart` read
  kilometers (#56).
- `from_array`, used by `pvtcart` for time columns, rounded times to the
  millisecond (430 µs lost on MJD 60310.123456789) and read them as UTC
  whatever scale they were written in, so a TT state came back 69.184 s off.
  It now keeps the values as given (#56).
- `pvtcart` ignored the units of `Quantity` input (7000 km given in meters
  became 7,000,000 km); they are now converted. A list of `Quantity` scalars
  no longer raises `UnboundLocalError`. A `Quantity` mixing position and
  velocity raises `ValueError` pointing to the `(position, velocity)` tuple
  form (#56).
- `pvtcart` with N×4 input (position and time) kept the time as a fourth
  position component; a list of 7-element rows lost its time column; and
  input of an unsupported width (5, more than 7, 0-d) raised
  `UnboundLocalError`. Unsupported shapes now raise `ValueError` (#56).
- Station visibility missed passes shorter than Orekit's default 600 s check
  interval: over 3 days of a 350 km orbit it found 10 of 20 transitions at a
  10° minimum elevation and none of 2 at 60° (#57).
- Penumbra-only eclipse detection (`"eclipse": [False, True]`) recorded no
  transitions (#57).
- `prepare` with a negative `proptime` ignored the altitude limit (#57).
- After `prepare` stopped at the altitude limit, Keplerian, Brouwer-Lyddane
  and SGP4 generators returned the stop state for any later requested time,
  and each query logged events again. Queries now use a view of the
  propagator without event detectors, and times past the stop raise
  `ValueError` (#57).
- An `events` dictionary missing `"altitude"`, `"eclipse"` or `"visibility"`
  raised `KeyError`, and `"altitude": None` crashed one-step propagation
  (#57).
- Times passed to Orekit ignored their time scale: an instant in TT, TDB or
  TAI was read as if its calendar fields were UTC, 69.184 s off for TT. This
  affected Horizons states (always TDB), OEM files and element sets in TT or
  TDB, frame transforms, `earth_fixed_to_geodetic`, observations and
  propagation. Times now cross between Astropy and Orekit as UTC calendar
  fields to the nanosecond, including inside a leap second, instead of
  through Python `datetime` (no scale, 1 µs, no leap seconds) (#55).
- `transform_state` returned Orekit's time, converted back to UTC, instead
  of the input's time (#55).
- `abstime` of a list, and `time_concat`, rebuilt times from their values in
  the first time's format and scale: times in other scales were relabelled
  (69 s off for TT among UTC), and precision was lost. They now keep full
  precision and convert to the first time's scale (#55).
- `abstime` returned `None` for NumPy integers and `float32`, and for any
  unrecognized input, and could not read timezone-aware `datetime` values.
  NumPy numbers are now seconds, aware datetimes are converted to UTC, and
  unrecognized input raises `TypeError` (#55).
- OEM files with `TIME_SYSTEM = GPS` were read as UTC, 18 s off; other time
  systems Astropy doesn't have were also read as UTC and now raise
  `ValueError` (#55).
- Horizons epochs were read from a single float64 Julian date, about 40 µs
  off; they now come from the calendar date Horizons prints (#55).
- `import tellurion` started the JVM and loaded Orekit data (downloading it
  if none was present), because copying docstrings and signatures onto the
  top-level functions imported their Orekit implementations. They are now
  read from source, so the JVM starts at the first Orekit call. Import takes
  about 0.5 s instead of 1.7 s, and Astropy-only work, including unpickling
  Tellurion objects, needs no Java. Initialization errors are no longer
  hidden at import (#27).
- The signature shown for `propagate` gave `forceenv=force.deffe`; its
  default is `None` (#27).
- The Brouwer-Lyddane state transition matrix was wrong: over 30 minutes its
  errors were comparable to the matrix itself. Tellurion built the
  propagator from a precomputed mean orbit, and Orekit's STM for such a
  propagator converts that orbit to mean elements a second time. The
  propagator is now built from the osculating orbit; the trajectory moves
  by a few µm, and the STM agrees with finite differences (#58).
- The drag-area derivative was the derivative with respect to Orekit's
  global drag factor, which is the area derivative times the area. It is
  now per m². Parameter Jacobian columns are named `'drag area'` and
  `'drag coefficient'` instead of Orekit's `'Spanglobal drag factor0'` and
  `'Spandrag coefficient0'`, and `prepare` stores them under
  `gen['final']['parameter names']` (#58).
- `prepare` returned a near-identity STM for DSST, failed with Java errors
  for an SGP4 STM or DSST drag derivatives, and silently ignored drag
  derivatives for the Keplerian propagator. Like one-step propagation, it
  now raises `ValueError` for derivatives a propagator cannot provide (#58).
- Brouwer-Lyddane propagation failed for some near-circular orbits, such as
  an HST-like orbit with e = 0.0022, with "unable to compute Brouwer-Lyddane
  mean parameters". Orekit's undamped conversion to mean elements cycles
  between two eccentricities there; the conversion now retries with damping
  0.5, which converges for many such orbits. If it still fails, a
  `ValueError` says so. An STM for such an orbit needs an undamped
  conversion inside Orekit that Tellurion cannot change; requesting one now
  raises `ValueError` before propagation instead of an Orekit error during
  it.
- Numerical and DSST propagation computed integrator tolerances for the type
  of the initial orbit rather than for what they integrate. Keplerian input
  with a circular orbit failed with "Jacobian matrix for type KEPLERIAN is
  singular", and other element sets gave results that differed from the same
  state given as a `PositionVelocityT` (by 98 m after 10 days in one test).
  Numerical propagation now uses Cartesian tolerances and DSST its own, so
  every input form gives the same trajectory to within micrometers (#59).
- Propagator and force environment pairs that cannot work now raise
  `ValueError` in `prepare` and one-step `propagate`, instead of Java errors:
  numerical and DSST without a gravity field (`kepleranalytic()`), and
  Brouwer-Lyddane with a gravity field of degree below 5 (#59).
- `prepare`'s `proptime` is now read by `abstime`, like `propagate`'s times,
  for single-body and multibody propagation: a duration, a number of
  seconds, a duration string such as `"1d 2hr"`, or an absolute time. An
  absolute `Time`, documented as accepted, raised `TypeError`. Invalid
  values raise clear errors, and a zero span for numerical or DSST
  `prepare` raises `ValueError` instead of a Java `NullPointerException`
  (#59).
- A state series without times was treated as a single state, so
  `.spherical` failed on it.
- Concatenating or merging a long list of states no longer hits the
  recursion limit (e.g. `lvlh` over more than about 1,000 epochs). All rows
  are joined in one pass, so the cost is linear rather than quadratic (#21).
- `concatenate` keeps full time precision when the times have different
  formats or scales, and merges `aux` even for states without times.
- `state_to_observation` uses the state's frame instead of always assuming
  the force environment's inertial frame.
- `state_to_observation` converts position units; positions in km were
  previously read as meters.
- `site_state` accepts a scalar time.

### Migration

| 0.1.2 | Now |
|---|---|
| `observer_location(loc, "Name", 10*u.deg)` | `Station(loc, "Name", 10*u.deg)` |
| `station["minelev"]`, `station["name"]` | `station.minimum_elevation`, `station.name` |
| `earthloc(lon=..., lat=..., elevation=...)` | `Station(lla(lat, lon, h), "Name")` (h above sea level) |
| `GeodeticLocation(lat, lon, h)` | `Station(lla(lat, lon, h), "Name", height="ellipsoidal")` |
| `EarthLocationInput(loc, conversion="cartesian")` | `Station(loc, "Name")` |
| `sitevec(loc, times, "Name")` | `site_state(station, times)` |
| `aereci(position, loc)` | `state_to_observation(position, station)` |
| `eciaer(observation)` | `observation_to_position(observation)` |
| `azelrange(az, el, rng, loc, time)` | `azelrange(az, el, rng, station, time)` |
| `observation.loc` | `observation.station` |
| `kepler(allplane({...}), time)` | `kepler({...}, time)` |
| `allplane(elements)["altper"]` | `kepler(elements)["altper"]` |
| `state.to_array()` (m, m/s) | `state.to_array(specunits=tell.siunits)` |
| `pvtcart(state.to_array(), None, tell.siunits)` | `pvtcart(state.to_array(), None)` |
| Propagating a state that starts below 125 km | `events={"altitude": None}` |

## [0.1.2] - 2026-12-01

### Added
- Multibody (cislunar and interplanetary) propagation with events and
  state-transition matrices.
- `ForceEnvironment` configuration.
- Frame metadata for states.
- Selectable Earth ellipsoid.
- Mean or osculating state selection.
- One-step propagation modes.

### Changed
- DSST with geopotential and drag is now tested.

## [0.1.1] - 2026-11-22

### Added
- Documentation for relative frames.

### Fixed
- Ephemeris column names are applied consistently.

## [0.1.0] - 2026-10-04

### Added
- Initial release.

[Unreleased]: https://github.com/liamh/tellurion/compare/v0.2.3...HEAD
[0.2.3]: https://github.com/liamh/tellurion/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/liamh/tellurion/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/liamh/tellurion/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/liamh/tellurion/compare/v0.1.2...v0.2.0
[0.1.2]: https://github.com/liamh/tellurion/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/liamh/tellurion/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/liamh/tellurion/releases/tag/v0.1.0
