.. _od:

Orbit Determination
===================

Orbit determination finds a satellite's orbit from measurements of it. The
tools are in a separate module, :mod:`tellurion.od`. ``import tellurion``
doesn't import it; import it when you want it. To work through an example
from start to finish, see the tutorial
:doc:`tutorials/orbit_determination`.

.. jupyter-execute::

    import astropy.units as u
    import numpy as np
    import tellurion as tell
    from tellurion import od

.. _od-measurements:

Measurements
------------

:class:`tellurion.od.Measurements` holds what was measured of one satellite,
usually by ground stations. Give it the times, the station, and any of these
quantities:

* **Azimuth and elevation** (``azim``, ``elev``), given together: the
  direction to the satellite, clockwise from north and above the horizon.
* **Right ascension and declination** (``rtasc``, ``decl``), given together:
  the direction among the stars, as a telescope measures it.
* **Range** (``range``): the one-way distance to the satellite.
* **Range rate** (``rangerate``): how fast the range grows, as a Doppler
  shift shows; negative while the satellite approaches.
* **Two-way range and range rate** (``twoway_range``, ``twoway_rangerate``): the
  same, from a signal that goes to the satellite and back.
* **Measurements with two stations**, such as bistatic range, or the difference
  between the times that a signal arrives; see :ref:`od-two-stations`.

A satellite can also measure its own **position** and **velocity**
(``position``, ``velocity``), without a station; see :ref:`od-positions`.

.. jupyter-execute::

    maui = tell.Station(tell.lla(20.7*u.deg, -156.3*u.deg, 3*u.km), "Maui")
    times = tell.abstime("2026-01-01T09:38:30") + np.arange(4) * 30*u.s

    angles = od.Measurements(
        times, maui,
        azim=[231.4, 228.0, 221.5, 207.1]*u.deg,
        elev=[15.2, 19.8, 26.3, 34.9]*u.deg,
        sigma={"angles": 20*u.arcsec},
    )
    angles

There is one row for each *sighting*, one station at one time, and rows are
in time order. The numbers above are made up, to show the layout.

The values
~~~~~~~~~~

``obs`` is the measured values, as a :doc:`structured quantity
<structured_quantities>`. Its fields are the quantities that were measured:

.. jupyter-execute::

    print(angles.obs)
    print(angles.obs["elev"].to(u.rad))

``time`` has the times and ``station`` the name of each sighting's station.

:meth:`~tellurion.od.Measurements.ephemeris` puts them all in an Astropy
:class:`~astropy.timeseries.TimeSeries`, as a state's ``ephemeris`` method
does:

.. jupyter-execute::

    angles.ephemeris()

Uncertainty
~~~~~~~~~~~

``sigma`` gives the 1-sigma uncertainty of each kind of measurement. An
orbit fit trusts a measurement more when its uncertainty is smaller, so it
matters as much as the measurement.

For angles, it is simplest to give the pointing error on the sky, as
``"angles"``. The uncertainty of elevation is that angle. The uncertainty
of azimuth is larger, by a factor of 1/cos(elevation), because lines of
azimuth converge at the zenith as meridians do at a pole: high in the sky,
a small change of direction is a large change of azimuth. The
``azim_sigma`` column above shows it growing as the satellite climbs. To
set the two yourself, use ``"azim"`` and ``"elev"`` instead.

``angles.sigma`` is the uncertainties, as a structured quantity with the
same field names as ``angles.obs``.

.. _od-radec:

Right ascension and declination
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A telescope finds a satellite's direction from the stars around it. That is a
right ascension and a declination, as seen from the station:

.. jupyter-execute::

    optical = od.Measurements(
        times, maui,
        rtasc=[52.311, 54.870, 57.402, 59.913]*u.deg,
        decl=[-8.204, -5.611, -3.020, -0.437]*u.deg,
        sigma={"radec": 1*u.arcsec},
    )
    optical

``"radec"`` is the pointing error on the sky, like ``"angles"`` for azimuth and
elevation. Right ascension here is an angle in degrees; multiply by
``u.hourangle`` if yours is in hours.

Their axes are those of the GCRF unless you say otherwise. Modern star catalogs
use the same ones, under the name ICRS. Older data may use others, such as
``frame="TOD"``, the true equator and equinox of date. ``optical.frame`` says
which.

Because the Earth moves around the Sun at 30 km/s, a satellite seen against the
stars is displaced from its real direction by up to 21 arcseconds. If your
measurements have this *aberration* in them, tell the fit, as in
:ref:`od-corrections`.

Two-way range and Doppler shifts
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A radar times a signal from the station to the satellite and back. So do most
stations that measure range with a radio, because it takes only one clock. Give
``twoway_range`` half the length of the round trip, as Orekit does. Other software
and data files may have the whole round trip, so check, and divide by two if they
do. Half of it isn't quite equal to the one-way ``range``, because the
satellite and the station move while the signal is on its way:

.. jupyter-execute::

    both_ways = od.simulate(
        tell.sample_orbit("leo2"), maui, 20*u.min, step=2*u.min,
        sigma={"range": 1*u.mm, "twoway_range": 1*u.mm},
    )
    print((both_ways.obs["range"] - both_ways.obs["twoway_range"]).to(u.m).round(2))

Range rate is found from the *Doppler shift* of a radio signal. If you have the
shift itself, the received frequency minus the transmitted one, give it as
``rangerate``, or ``twoway_rangerate`` for two ways, with the frequency that was
transmitted, ``transmit_freq``. It is stored as a speed:

.. jupyter-execute::

    beacon = od.Measurements(
        times, maui, rangerate=[9.1, 7.8, 5.0, 0.4]*u.kHz, transmit_freq=437*u.MHz,
        sigma={"rangerate": 50*u.Hz},
    )
    beacon

The frequency is higher while the satellite approaches, when its range rate is
negative.

.. _od-two-stations:

Two stations at once
~~~~~~~~~~~~~~~~~~~~

Some measurements take two stations. One sends a signal and the other receives it,
or both listen to the satellite:

.. list-table::
   :header-rows: 1
   :widths: 24 42 34

   * - Measurement
     - Path of the signal
     - Value
   * - ``bistatic_range``
     - ``second_station``, satellite, ``station``
     - The **whole** distance
   * - ``bistatic_rangerate``
     - The same
     - The rate of change of the whole distance
   * - ``turnaround_range``
     - ``station``, satellite, ``second_station``, satellite, ``station``
     - **Half** of the distance
   * - ``tdoa``
     - From the satellite to each station
     - Time of arrival at ``station`` minus that at ``second_station``
   * - ``fdoa``
     - The same
     - Frequency received at ``station`` minus that at ``second_station``

The time is always when the signal arrives at ``station``. Bistatic range is the
whole distance from one station to the satellite and on to the other, the sum of
the two ranges. It isn't halved, as two-way range is, because the two parts are
different distances. Turn-around range covers each part twice, so half of it is
about the same sum.

:func:`~tellurion.od.simulate` can make them, whenever both stations see the
satellite. TDOA and FDOA, the *time* and *frequency difference of arrival*, need
only a satellite that sends some signal. Its frequency, ``transmit_freq``, turns
the difference of the two range rates into one of frequencies:

.. jupyter-execute::

    kauai = tell.Station(tell.lla(22.1*u.deg, -159.7*u.deg, 0*u.km), "Kauai")
    listening = od.simulate(
        tell.sample_orbit("leo2"), maui, 20*u.min, step=1*u.min, seed=1,
        second_station=kauai, transmit_freq=1.5*u.GHz,
        sigma={"tdoa": 100*u.ns, "fdoa": 1*u.Hz},
    )
    listening

The satellite comes from the west, over Kauai first. Its signal arrives there
before it gets to Maui, so ``tdoa`` starts out positive, and it changes sign when
the satellite is equally far from both. Multiplied by the speed of light, it is how
much farther Maui is:

.. jupyter-execute::

    from astropy import constants

    print((listening.obs["tdoa"] * constants.c).to(u.km).round(1))

.. note::

   Tellurion subtracts as Orekit does: the first station minus the second. Ansys
   ODTK, and the CCSDS standard for tracking data files, subtract the other way,
   the second minus the first. Change the sign of TDOA and FDOA from those, or
   exchange the stations. :ref:`od-terms` compares the names and conventions.

One TDOA places the satellite somewhere on a hyperboloid, a surface with a fixed
difference of distances from the two stations. It takes many of them, as the
satellite moves, to find an orbit.

.. _od-space:

Observers and relays in space
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The observer can be another satellite. :class:`tellurion.od.SpaceObserver` is one
whose orbit is known: give it a state and a name, and use it in place of a station.
This telescope in a geosynchronous orbit measures right ascension and declination:

.. jupyter-execute::

    telescope = od.SpaceObserver(tell.sample_orbit("geo1"), "Telescope")
    from_space = od.simulate(
        tell.sample_orbit("leo2"), telescope, 2*u.hour, step=10*u.min, seed=1,
        sigma={"radec": 1*u.arcsec},
    )
    from_space

The gap is when the satellite is behind the Earth. A space observer can measure
all that a station does but azimuth and elevation, since it has no horizon. Its
``range`` is the distance between the two satellites.

Its orbit is taken as exact. A fit doesn't change it, and doesn't count its
uncertainty, so an error in it is an error in the result.

.. note::

   A fit finds the orbit of one satellite. It can't yet find two orbits together
   from the range between them, when neither is well known (`#378
   <https://github.com/liamh/tellurion/issues/378>`_). Satellites
   that only ground stations track can be fitted one at a time.

A satellite can also be a *relay*. NASA's TDRS satellites, in geosynchronous
orbits, pass signals between a station and a low satellite. ``fourway_range`` is
measured from a signal that goes through the relay to the satellite, and back
through the relay. It is half of the distance that the signal goes, as two-way
range is. The relay is ``second_station``:

.. jupyter-execute::

    ground = tell.Station(tell.lla(-7.3*u.deg, 72.4*u.deg, 0*u.km), "Diego Garcia")
    relay = od.SpaceObserver(tell.sample_orbit("geo1"), "Relay")
    day = dict(duration=24*u.hour, step=1*u.min, seed=1)

    direct = od.simulate(tell.sample_orbit("leo2"), ground,
                         sigma={"twoway_range": 5*u.m}, **day)
    relayed = od.simulate(tell.sample_orbit("leo2"), ground, second_station=relay,
                          sigma={"fourway_range": 5*u.m}, **day)
    for name, tracking in [("direct", direct), ("relayed", relayed)]:
        print(f"{name:8} {len(tracking) / 60:4.1f} hours of the day")

That is why relays are used: from so high up, a relay sees more than half of a low
orbit, and the station sees the relay all the time.

.. _od-positions:

Positions
~~~~~~~~~

Many satellites have a GPS receiver, which finds the satellite's position, and
often its velocity. They go in ``position`` and ``velocity``, with a row of three
components for each time, and ``frame`` says which axes they are in. ``sigma``
is the uncertainty of each component:

.. jupyter-execute::

    receiver = od.Measurements(
        times[:2],
        position=[[3182.1, 5933.7, 1363.5], [3012.6, 6006.5, 1454.1]]*u.km,
        frame="GCRF", sigma={"position": 10*u.m},
    )
    receiver

The frame can be one that turns with the Earth, ``"ITRF"``, which receivers
usually use. Then ``velocity`` must be relative to the turning Earth too, as a
receiver gives it.

Selecting and joining
~~~~~~~~~~~~~~~~~~~~~

An integer, a slice or a condition gives the sightings it selects, as
another :class:`~tellurion.od.Measurements`:

.. jupyter-execute::

    angles[angles.obs["elev"] > 25*u.deg]

Adding two sets joins them in time order. Stations need not measure the same
things: a dash marks what a sighting doesn't have. Here a second station
measures only range rate, one revolution later:

.. jupyter-execute::

    kwajalein = tell.Station(tell.lla(9.4*u.deg, 167.5*u.deg, 0*u.km), "Kwajalein")
    doppler = od.Measurements(
        times + 95*u.min, kwajalein,
        rangerate=[-6.1, -5.8, -5.2, -4.1]*u.km/u.s,
        sigma={"rangerate": 5*u.cm/u.s},
    )
    tracking = angles + doppler
    tracking

``tracking.stations`` is a dictionary of the stations by name, so two
different stations can't share a name.

.. _od-files:

Reading a tracking file
~~~~~~~~~~~~~~~~~~~~~~~

Tracking also comes in files. What a file looks like, its *format*, is one question,
and where to get it, its *provider*, is another: many providers can use one format.
:meth:`Measurements.read <tellurion.od.Measurements.read>` reads these formats, from
files that you already have:

.. list-table::
   :header-rows: 1
   :widths: 18 42 40

   * - ``format``
     - Contents
     - Where the files come from
   * - ``"eod"``, ``"eodc"``
     - Right ascension and declination, from telescopes
     - ExoAnalytic Solutions supplies them. They are not public

The end of the file's name says which format it has, such as ``.eodc``::

    tracking = od.Measurements.read("night.eodc", target=99999)

``target`` is the satellite's number in the file. You can leave it out if the file
has only one. Here are two lines of a made-up file, given as text instead of a file's
name, so ``format`` must say what they are:

.. jupyter-execute::

    from io import StringIO

    lines = """
    101 99999 2461041.9017361111 20.7 -156.3 3050 0 0 52.311 -8.204 0 0 0 0 0 0 5 12.5 0.2
    101 99999 2461041.9020833333 20.7 -156.3 3050 0 0 54.870 -5.611 0 0 0 0 0 0 5 12.6 0.2
    """
    od.Measurements.read(StringIO(lines), format="eodc")

EOD and EODC files differ in one way that matters to a fit:

* ``.eod``: the directions were measured against the stars, and have
  :ref:`aberration <od-corrections>` in them. Use ``corrections="aberration"`` in
  :func:`~tellurion.od.fit`.
* ``.eodc``: aberration was already removed. Don't correct for it again.

Get this right, because the residuals may not warn you. In a test with six simulated
hours of a geostationary satellite, seen from one telescope, the wrong choice moved
the fitted orbit by 4.5 km and left the residuals about as small as before.

The file's uncertainty becomes that of the direction on the sky, ``"radec"``.
ExoAnalytic describes it as an upper bound, and says to judge the accuracy from the
residuals of a fit. Each station is named by the number of its sensor. The
magnitudes, which say how bright the satellite was, are not read.

Passes
~~~~~~

:meth:`~tellurion.od.Measurements.passes` splits the measurements into
passes over each station, in time order. A new pass begins after 30 minutes
without a sighting from that station, or another ``gap`` you choose:

.. jupyter-execute::

    for one_pass in tracking.passes():
        print(*one_pass.stations, len(one_pass), one_pass.time[0])

.. _od-terms:

Names used elsewhere
~~~~~~~~~~~~~~~~~~~~

Other software and standards have their own names for these measurements. Here are
those of Orekit, which Tellurion uses; the Tracking Data Message, a standard file
format from CCSDS, the space agencies' standards committee; NASA's GMAT; and
Ansys ODTK:

.. list-table::
   :header-rows: 1
   :widths: 22 20 24 14 20

   * - Tellurion
     - Orekit
     - CCSDS
     - GMAT
     - ODTK
   * - ``azim``, ``elev``
     - ``AngularAzEl``
     - ``ANGLE_1``, ``ANGLE_2`` of type ``AZEL``
     -
     - Azimuth, Elevation
   * - ``rtasc``, ``decl``
     - ``AngularRaDec``
     - ``ANGLE_1``, ``ANGLE_2`` of type ``RADEC``
     -
     - Right Ascension, Declination
   * - ``range``
     - ``Range``, one-way
     - ``RANGE``, one-way
     -
     - 1W Range
   * - ``twoway_range``
     - ``Range``, two-way
     - ``RANGE``, two-way
     - ``Range``
     - Range
   * - ``rangerate``
     - ``RangeRate``, one-way
     - ``DOPPLER_INSTANTANEOUS``, one-way
     -
     - 1W Doppler
   * - ``twoway_rangerate``
     - ``RangeRate``, two-way
     - ``DOPPLER_INSTANTANEOUS``, two-way
     - ``RangeRate``
     - Doppler
   * - ``turnaround_range``
     - ``TurnAroundRange``
     - ``RANGE``, path 1,2,3,2,1
     -
     -
   * - ``fourway_range``
     -
     - ``RANGE``, path 1,2,3,2,1
     -
     - 4L Range
   * - ``range``, ``twoway_range`` from space
     - ``InterSatellitesRange``
     - ``RANGE``
     -
     - SB 1W Range, SB Range
   * - ``rtasc``, ``decl`` from space
     -
     - ``ANGLE_1``, ``ANGLE_2`` of type ``RADEC``
     -
     - SB Right Ascension, SB Declination
   * - ``bistatic_range``
     - ``BistaticRange``
     - ``RANGE``, three-way
     -
     - 1W Bistatic Range
   * - ``bistatic_rangerate``
     - ``BistaticRangeRate``
     - ``DOPPLER_INSTANTANEOUS``, three-way
     -
     - 1W Bistatic Doppler
   * - ``tdoa``
     - ``TDOA``
     -
     -
     - Ground TDOA
   * - ``fdoa``
     - ``FDOA``
     -
     -
     - Ground FDOA
   * - ``position``
     - ``Position``
     -
     - ``GPS_PosVec``
     - CA Nav Sol, DF Nav Sol
   * - ``position`` and ``velocity``
     - ``PV``
     -
     -
     -
   * - ``transmit_freq``
     -
     - ``TRANSMIT_FREQ_1``
     -
     -

A blank means that we found no such name in the documents listed below, and not
that the software can't do it. Be careful with three of these:

* **Range** alone often means two-way range, as in GMAT and ODTK. In Tellurion it is
  one-way.
* **The value of a two-way range** is half the round trip in Tellurion and Orekit, and
  the whole of it in GMAT. ODTK lets you choose, and CCSDS leaves it to those who
  exchange the data.
* **The sign of TDOA and FDOA** is the first station minus the second in Tellurion and
  Orekit. In ODTK it is the second minus the first, and so are the differences between
  two signal paths in CCSDS files. Change the sign, or exchange the stations.

The Doppler measurements also differ in detail. Tellurion and Orekit have the range
rate at one moment. GMAT's is the average over an interval, and ODTK counts the
cycles of the signal over one, unless told otherwise.

Four-way range is half of the signal's path in Tellurion, for the same reason as
two-way range. ODTK's 4L Range, named for its four legs, is the time for the whole
path. In CCSDS files, the path 1,2,3,2,1 is four-way: participant 2 is the relay, or,
for turn-around range, the satellite. Orekit has no four-way range, so Tellurion
makes one from its two-way range between the relay and the satellite.

The names are from the source code of Orekit 13.1.9, and these documents, read in
January 2027: the CCSDS `Tracking Data Message
<https://public.ccsds.org/Lists/CCSDS%205030P11/503x0p11.pdf>`_ (a draft of its
second issue), GMAT's `Tracking Data Types for OD
<https://documentation.help/GMAT/TrackingDataTypes.html>`_, and ODTK's `Measurement
Types and Statistics
<https://help.agi.com/odtk/Content/od/ODObjectsSharedAttributesMeasurementStatistics.htm>`_.

.. _od-simulate:

Simulated Tracking
------------------

:func:`tellurion.od.simulate` makes measurements of an orbit you already
know. That is how to learn orbit determination, and to test it: you can
compare the orbit you find with the true one.

Give it the orbit, the stations and how long to track. ``sigma`` says what
the stations measure and how well. Here two stations measure angles and range
rate for 12 hours:

.. jupyter-execute::

    truth = tell.sample_orbit("leo2")
    diego = tell.Station(tell.lla(-7.3*u.deg, 72.4*u.deg, 0*u.km), "Diego Garcia")

    tracking = od.simulate(
        truth, [maui, diego], 12*u.hour, step=30*u.s, seed=1,
        sigma={"angles": 20*u.arcsec, "rangerate": 5*u.cm/u.s},
    )
    tracking

Each station measures the satellite every ``step`` while it is above the
station's ``minimum_elevation``. The result is the same kind of object as
real measurements would be, so you can select from it and split it into
passes:

.. jupyter-execute::

    first = tracking.passes()[0]
    print(len(tracking.passes()), "passes; the first has", len(first), "sightings")

The errors are random, with the uncertainties you give. ``seed`` makes them
the same each time, so that everyone in a class gets the same numbers.

The satellite moves under two-body gravity unless you give a ``forceenv``,
such as ``tell.setgravity(8, 8)``, as in :func:`tellurion.propagate`.

What the measurements include
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A signal takes a few milliseconds to come down from a low satellite, which
moves tens of meters in that time. A station therefore sees the satellite
where it was when the signal left it. Simulated measurements include this
*light time*, and :func:`tellurion.state_to_observation` doesn't. Here is the
difference in elevation, using uncertainties too small to matter:

.. jupyter-execute::

    exact = od.simulate(truth, maui, 1*u.hour,
                        sigma={"angles": 1e-6*u.arcsec, "range": 1*u.um})
    states = tell.propagate(truth, exact.time, include_init=False,
                            output="pvt").pvt()
    geometric = tell.state_to_observation(states, maui).obs
    difference = exact.obs["elev"] - geometric["elev"]
    print(np.abs(difference).max().to(u.arcsec))

With ``sigma={"position": 10*u.m}`` and None for the stations,
:func:`~tellurion.od.simulate` gives the positions from a receiver on the
satellite instead:

.. jupyter-execute::

    gps = od.simulate(truth, None, 2*u.hour, step=10*u.min, seed=1,
                      sigma={"position": 10*u.m})
    print(len(gps), "positions, in", gps.frame.axes)

The atmosphere also bends and delays real signals. That is included only if you
ask for it; see :ref:`od-corrections`. So are biases, which are errors that stay
the same from one measurement to the next; see :ref:`od-biases`.

.. _od-initial:

A First Estimate of the Orbit
-----------------------------

A telescope measures the direction to a satellite, but not its distance.
Three directions at known times are still enough to find an orbit. That is
*initial orbit determination*, and :func:`tellurion.od.gauss` is one way to do
it. Give it one pass, and it uses the first and last sightings and the one
nearest the middle:

.. jupyter-execute::

    start = od.gauss(first)
    print(start)

The result is the state at the middle sighting, an ordinary
:class:`~tellurion.PositionVelocityT`. Since the tracking was simulated, it
can be compared with the true orbit:

.. jupyter-execute::

    def position_error(state):
        true = tell.propagate(truth, state.time, output="pvt").pvt()
        return np.linalg.norm(state.position_vector - true.position_vector)

    print(position_error(start).to(u.km))
    print(tell.elementval(start, ["sma", "ecc", "inc"]))
    print(tell.elementval(truth, ["sma", "ecc", "inc"]))

The position is close, but the semimajor axis is off by more than 200 km. After
one more orbit, that puts the satellite thousands of kilometers from where it
is predicted to be. So this is only a first estimate, to be improved with more
measurements.

:doc:`iod` explains how to do better, with other methods and a good choice of
sightings, and what to use when the range is measured too.

.. _od-fit:

Fitting an Orbit to the Measurements
------------------------------------

Gauss's method uses three sightings and ignores the rest. A *least-squares
fit* uses every measurement. It adjusts the starting state until the
measurements computed from the orbit are as close as possible to the real
ones. "Close" is relative to each measurement's uncertainty, so precise
measurements count for more.

Here the satellite moves in a gravity field that includes the Earth's shape,
to degree and order 8, and three stations track it for 12 hours:

.. jupyter-execute::

    gravity = tell.setgravity(8, 8)
    canaveral = tell.Station(tell.lla(28.5*u.deg, -80.6*u.deg, 0*u.km), "Canaveral")
    tracking = od.simulate(
        truth, [maui, diego, canaveral], 12*u.hour, forceenv=gravity, seed=1,
        sigma={"angles": 20*u.arcsec, "rangerate": 5*u.cm/u.s},
    )

Start with one pass. :func:`tellurion.od.fit` takes the measurements and a
first estimate of the orbit:

.. jupyter-execute::

    one_pass = tracking.passes()[0]
    start = od.gauss(one_pass)
    fit1 = od.fit(one_pass, start)
    fit1

The result is an :class:`od.Fit <tellurion.od.Fit>`. Its ``state`` is an
ordinary state, at the time of the starting one, and ``rms`` says how well the
orbit agrees with the measurements. It is the root-mean-square *residual*,
where a residual is a measured value minus the computed one, divided by the
measurement's uncertainty. Near 1, the orbit agrees as well as the errors
allow. Here it is about 2, so something is missing.

What is missing is the shape of the Earth. The fit assumes two-body motion
unless you give it a ``forceenv``. Add the gravity field, starting from the
last result, and then use all the tracking:

.. jupyter-execute::

    fit2 = od.fit(one_pass, fit1.state, forceenv=gravity)
    fit3 = od.fit(tracking, fit2.state, forceenv=gravity)

    def true_error(state):
        elapsed = (state.time - truth.time).to(u.s)
        true = tell.propagate(truth, elapsed, forceenv=gravity, output="pvt").pvt()
        return np.linalg.norm(state.position_vector - true.position_vector).to(u.m)

    print(f"Gauss                       {true_error(start):8.1f}")
    for name, fit in [("one pass, two-body", fit1), ("one pass, 8x8 gravity", fit2),
                      ("12 hours, 8x8 gravity", fit3)]:
        print(f"{name:27} {true_error(fit.state):8.1f}   rms {fit.rms:.2f}")

The last two are a best case, because the simulated satellite moves under the
same forces as the fit assumes. A real one doesn't quite.

Positions from a receiver on board are fitted in the same way, and can be added to
the tracking from stations. Two hours of them, ten minutes apart, do about as well
as the stations did in 12 hours:

.. jupyter-execute::

    gps = od.simulate(truth, None, 2*u.hour, step=10*u.min, forceenv=gravity,
                      seed=1, sigma={"position": 10*u.m})
    for name, data in [("receiver", gps), ("both", gps + tracking)]:
        fit = od.fit(data, fit2.state, forceenv=gravity)
        print(f"{name:9} error {true_error(fit.state):.1f}, 1 sigma "
              f"{np.linalg.norm(fit.sigma['position']):.1f}")

More data can't fix the wrong forces
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Now fit the 12 hours with two-body motion:

.. jupyter-execute::

    wrong = od.fit(tracking, fit2.state)
    print(f"{true_error(wrong.state).to(u.km):.1f}, rms {wrong.rms:.0f}")

That is worse than Gauss's method did with three sightings. Over one pass the
Earth's shape hardly matters, but over 12 hours it moves the orbit a long
way, and no two-body orbit passes near all the measurements. The ``rms`` shows
it. With real tracking there is no true orbit to compare with, so the
residuals are how you tell.

``residuals`` has them as a structured quantity, with the same field names as
the measurements. :meth:`~tellurion.od.Fit.ephemeris` puts them in a table,
with the uncertainties:

.. jupyter-execute::

    fit3.ephemeris(elapsed=False)[:5]

Plot them. When the orbit and forces are right, they scatter around zero by
about their uncertainty. The shaded band in the second plot is that
uncertainty, 20 arcseconds either side of zero, and about two thirds of the
residuals should be inside it. Any pattern means that something is missing:

.. jupyter-execute::

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, sharex=True, layout="constrained")
    for ax, fit, title in [(axes[0], wrong, "Two-body"),
                           (axes[1], fit3, "8x8 gravity")]:
        hours = (fit.measurements.time - truth.time).to_value(u.hour)
        ax.plot(hours, fit.residuals["elev"].to_value(u.arcsec), ".")
        ax.set(title=title, ylabel="Elevation residual (arcsec)")
    axes[1].axhspan(-20, 20, alpha=0.2)  # 1-sigma error of the measurements
    axes[1].set_xlabel("Time (hours)");

How good is the answer?
~~~~~~~~~~~~~~~~~~~~~~~

The uncertainty of the measurements makes the fitted state uncertain too.
``sigma`` is the 1-sigma uncertainty of each component of position and
velocity:

.. jupyter-execute::

    for fit in fit2, fit3:
        print(fit.sigma["position"].round(1), fit.sigma["velocity"].round(4))

All the tracking gives a better position than one pass, and a much better
velocity: a small error in velocity grows into a large distance in 12 hours,
so the later passes show it.

``covariance`` also says how the errors of the components go together, and how
they grow with time; see :ref:`od-covariance`. Both assume that the forces are
right. When ``rms``
is much more than 1, as for the two-body fit above, the real error is much
larger than ``sigma``:

.. jupyter-execute::

    print(np.linalg.norm(wrong.sigma["position"]).round(1),
          true_error(wrong.state).round(0))

.. _od-drag:

Estimating drag
~~~~~~~~~~~~~~~

Some forces aren't known well beforehand. For a low satellite the main one is
drag, which depends on the satellite's drag coefficient and on the density of
the upper atmosphere. But drag changes the orbit, so the tracking shows how
strong it is. With ``estimate="dragcoef"``, the fit solves for the drag
coefficient as a seventh unknown.

Here is a satellite 400 km up, tracked for a day. Its true drag coefficient is
2.5, and our first guess is 2.2:

.. jupyter-execute::

    low = tell.kepler({"altper": 400*u.km, "ecc": 0.002, "inc": 51.6*u.deg,
                       "raan": 30*u.deg, "argper": 0*u.deg, "ta": 0*u.deg},
                      tell.abstime("2026-01-01T00:00:00"))

    def drag(coefficient, density="hp"):
        return tell.dragforce(tell.setgravity(8, 8, mass=500*u.kg), density,
                              dragcoef=coefficient, dragarea=4*u.m**2)

    day = od.simulate(low, [maui, diego, canaveral], 24*u.hour, step=60*u.s,
                      forceenv=drag(2.5), seed=1,
                      sigma={"angles": 20*u.arcsec, "rangerate": 5*u.cm/u.s})
    guessed = od.fit(day, low, forceenv=drag(2.2))
    solved = od.fit(day, low, forceenv=drag(2.2), estimate="dragcoef")
    print(f"guessed: rms {guessed.rms:.2f}")
    print(f"solved:  rms {solved.rms:.2f}, drag coefficient {solved.dragcoef:.3f} "
          f"± {solved.sigma['dragcoef']:.3f}")

The difference matters most when you predict where the satellite will be.
``forceenv`` has the forces of the fit, with the fitted coefficient, ready for
:func:`tellurion.propagate`. This is the error a day after the last tracking:

.. jupyter-execute::

    true = tell.propagate(low, 48*u.hour, forceenv=drag(2.5), output="pvt").pvt()
    for name, fit in [("guessed", guessed), ("solved", solved)]:
        later = tell.propagate(fit.state, 48*u.hour, forceenv=fit.forceenv,
                               output="pvt").pvt()
        error = np.linalg.norm(later.position_vector - true.position_vector)
        print(f"{name}: {error.to(u.km):.1f}")

The fitted coefficient also makes up for errors in the density of the
atmosphere, because only their product matters. Here the same tracking is fitted
with a different model of the atmosphere, NRLMSISE-00:

.. jupyter-execute::

    other = od.fit(day, low, forceenv=drag(2.2, "msis"), estimate="dragcoef")
    print(f"rms {other.rms:.2f}, drag coefficient {other.dragcoef:.2f}")

So a fitted drag coefficient belongs with the model it was fitted with, and
isn't a measurement of the satellite alone. Look at its uncertainty too. High
up there is hardly any drag, so the tracking can't determine it, and the fit gives
a large uncertainty or fails.

.. _od-corrections:

Effects on the signal
~~~~~~~~~~~~~~~~~~~~~

Real measurements are not pure geometry. What reaches the station was changed
on the way:

* ``"troposphere"``: the lower atmosphere slows a radio signal. The satellite
  seems 2.4 m farther away when it is straight overhead, for a station at sea
  level, and more than 10 m when it is low in the sky. Range rate changes too,
  and so does ``tdoa``, by the difference between the two stations. ``fdoa`` isn't
  corrected, because Orekit has no model for it.
* ``"ionosphere"``: higher up, the Sun's ultraviolet light frees electrons, which
  affect radio signals too; see :ref:`od-ionosphere`.
* ``"refraction"``: the atmosphere bends the signal, so the satellite looks
  higher than it is, by about 1 arcminute at 45° elevation and 5 arcminutes at
  10°.
* ``"aberration"``: right ascension and declination come from the stars around
  the satellite. The Earth's motion around the Sun displaces the stars in the
  sky, by up to 21 arcseconds, but not the satellite, which shares that motion.

Name them in ``corrections``, and :func:`~tellurion.od.simulate` puts them in the
measurements. Here are two stations with two of them:

.. jupyter-execute::

    effects = ["troposphere", "refraction"]
    real = od.simulate(
        truth, [diego, canaveral], 12*u.hour, forceenv=gravity, seed=1,
        sigma={"angles": 20*u.arcsec, "range": 5*u.m}, corrections=effects,
    )

:func:`~tellurion.od.fit` takes the same names. It then allows for the effects
when it computes what the stations should measure:

.. jupyter-execute::

    ignored = od.fit(real, truth, forceenv=gravity)
    allowed = od.fit(real, truth, forceenv=gravity, corrections=effects)
    for name, fit in [("ignored", ignored), ("allowed for", allowed)]:
        print(f"{name:12} rms {fit.rms:.2f}, error {true_error(fit.state):.1f}")

When they are ignored, the residuals have a pattern. Plot them against elevation,
and refraction is plain to see:

.. jupyter-execute::

    fig, ax = plt.subplots(layout="constrained")
    for name, fit in [("ignored", ignored), ("allowed for", allowed)]:
        ax.plot(real.obs["elev"].to_value(u.deg),
                fit.residuals["elev"].to_value(u.arcsec), ".", label=name)
    ax.set(xlabel="Elevation (degrees)", ylabel="Elevation residual (arcsec)")
    ax.legend();

The models are for a standard atmosphere at the station's height. The real one
changes with the weather, so a few percent of the effect remains in real
measurements. That is why many stations don't use measurements from low in the
sky.

Light time, the time the signal takes to arrive, isn't in the list, because it is
always included.

.. _od-ionosphere:

The ionosphere
~~~~~~~~~~~~~~

The ionosphere delays a radio signal in proportion to the number of electrons on
its way, and inversely to the square of its frequency. So give the frequency with
the name, in a dictionary. Here is the delay for a low satellite at two
frequencies, as it passes over Maui:

.. jupyter-execute::

    def ranges(corrections):
        return od.simulate(truth, maui, 20*u.min, sigma={"range": 1*u.um},
                           corrections=corrections, seed=1).obs["range"]

    elev = od.simulate(truth, maui, 20*u.min, sigma={"angles": 1*u.uas}).obs["elev"]
    fig, ax = plt.subplots(layout="constrained")
    for frequency in (0.4, 1.5)*u.GHz:
        delay = ranges({"ionosphere": frequency}) - ranges(None)
        ax.semilogy(elev, delay.to(u.m), "o-", label=str(frequency))
    ax.set(xlabel="Elevation (degrees)", ylabel="Delay (m)")
    ax.legend();

To have the troposphere too, use ``{"troposphere": True, "ionosphere": 1.5*u.GHz}``.

The model is NeQuick 2, which the ITU recommends. It depends on the time of day, the
season, the place and the Sun's radio flux, and it counts only the electrons below
the satellite. The ionosphere changes from day to day, so the model removes only
part of the delay in real measurements. Stations that need better measure at two
frequencies, and find the delay from the difference.

.. note::

   The ionosphere delays the modulation of a signal, which measures range. It
   *advances* the carrier by as much, and a Doppler shift is that of the carrier. So
   as the delay grows, a range rate from a Doppler shift gets smaller. Tellurion
   takes ``rangerate``, ``twoway_rangerate``, ``bistatic_rangerate`` and ``fdoa``
   to be from the Doppler shift. Orekit's own correction of range rate has the
   opposite sign, as for a range rate found from successive ranges.

.. _od-biases:

Biases
~~~~~~

Random errors average out, as more measurements are made. A *bias* doesn't: it is an
error that stays the same. A cable whose delay wasn't measured adds the same
distance to every range, and an antenna that isn't quite level is always off in
the same direction. :func:`~tellurion.od.simulate` adds biases that you give it, for
every station, or by the name of a station:

.. jupyter-execute::

    off = {"Canaveral": {"twoway_range": 60*u.m, "elev": -0.02*u.deg}}
    biased = od.simulate(
        truth, [diego, canaveral], 24*u.hour, forceenv=gravity, seed=1, bias=off,
        sigma={"angles": 20*u.arcsec, "twoway_range": 5*u.m},
    )
    ignored = od.fit(biased, truth, forceenv=gravity)
    print(f"rms {ignored.rms:.2f}, error {true_error(ignored.state):.1f}")

The fit can estimate them, as it does the drag coefficient. ``"twoway_range_bias"``
is the bias of ``twoway_range``, and ``"angles_bias"`` those of azimuth and
elevation:

.. jupyter-execute::

    found = od.fit(biased, truth, forceenv=gravity,
                   estimate=["twoway_range_bias", "angles_bias"])
    print(f"rms {found.rms:.2f}, error {true_error(found.state):.1f}")
    for name, value in found.parameters.items():
        print(f"{name:31} {value:7.1f} ± {found.sigma[name]:.1f}")

That found those of every station, since we didn't say which to look for. Diego
Garcia has none, and the fit agrees, within the uncertainty. ``parameters`` has all that
was estimated besides the orbit, by the names that ``sigma`` and ``covariance``
use. To estimate the biases of one station, name it, as in
``estimate={"angles_bias": "Canaveral"}``.

Once biases are known, they can be used for other measurements. ``found.bias`` has
them, for ``od.fit(..., bias=found.bias)``. :func:`~tellurion.od.kalman` uses those of
the fit that it starts from.

.. note::

   A bias is what was measured minus the true value, as in Orekit and GMAT: a
   positive one makes a range too long. The corrections in a CCSDS Tracking Data
   Message, such as ``CORRECTION_RANGE``, are to be added to the data, so they have
   the opposite sign.

A station's clock can be off too. ``"clock"`` is the time that it shows minus the
true time, and ``"clock_bias"`` estimates it. The satellite then seems to be
where it is a little earlier or later, which is 7.5 m for each millisecond in a
low orbit. A one-way ``range`` is the time from the satellite's clock to the
station's, times the speed of light, so a millisecond is 300 km there. That is why
one-way ranges need such good clocks, and two-way ranges don't.

.. _od-location:

Where is the station?
~~~~~~~~~~~~~~~~~~~~~

If the location of a station isn't known well, the satellites that it tracks can
tell. Suppose someone wrote Canaveral's longitude with a wrong digit:

.. jupyter-execute::

    place = canaveral.location.copy()
    place["longitude"] += 0.003*u.deg
    misplaced = tell.Station(place, "Canaveral")
    seen = od.simulate(
        truth, [diego, canaveral], 24*u.hour, forceenv=gravity, seed=1,
        sigma={"angles": 20*u.arcsec, "twoway_range": 5*u.m},
    )
    said = seen.stations | {"Canaveral": misplaced}
    wrong_place = od.Measurements(
        seen.time, [said[name] for name in seen.station],
        azim=seen.obs["azim"], elev=seen.obs["elev"],
        twoway_range=seen.obs["twoway_range"],
        sigma={"angles": 20*u.arcsec, "twoway_range": 5*u.m},
    )
    print(f"rms {od.fit(wrong_place, truth, forceenv=gravity).rms:.2f}")
    located = od.fit(wrong_place, truth, forceenv=gravity,
                     estimate={"location": "Canaveral"})
    print(f"rms {located.rms:.2f}")
    for name, value in located.parameters.items():
        print(f"{name:15} {value:7.1f} ± {located.sigma[name]:.1f}")

The fit moved it west, by the 0.003° that it was off. ``located.stations`` has the
stations with the locations that were found:

.. jupyter-execute::

    moved = located.stations["Canaveral"].location["longitude"]
    print((moved - canaveral.location["longitude"]).to(u.arcsec).round(2))

At least one station must be known. Otherwise all of them, and the orbit, could be
turned together around the Earth's axis, and every measurement would be the same.
Right ascensions, and positions from the satellite, do say how the orbit is turned.

Don't estimate everything at once. Each unknown makes the others less certain, and
some can't be told apart: an error in a station's longitude looks much like one in
its clock. Start with the orbit, look at the residuals, and add what would explain
them.

.. _od-outliers:

Bad measurements
~~~~~~~~~~~~~~~~

Real tracking also has measurements that are simply wrong: another satellite, a
reflection, a typing mistake. Least squares is easily misled by them, because a
measurement that is 1000 sigma off counts as much as a million that are 1 sigma
off. Put an error of 2° in one elevation:

.. jupyter-execute::

    elev = tracking.obs["elev"]
    elev[10] += 2*u.deg
    spoiled = od.Measurements(
        tracking.time, [tracking.stations[name] for name in tracking.station],
        azim=tracking.obs["azim"], elev=elev, rangerate=tracking.obs["rangerate"],
        sigma={"angles": 20*u.arcsec, "rangerate": 5*u.cm/u.s},
    )
    misled = od.fit(spoiled, fit2.state, forceenv=gravity)
    print(f"rms {misled.rms:.1f}, error {true_error(misled.state):.1f}")

With ``reject=5``, the fit leaves out measurements that are more than 5 sigma
from the orbit, and fits the rest again:

.. jupyter-execute::

    cleaned = od.fit(spoiled, fit2.state, forceenv=gravity, reject=5)
    print(f"rms {cleaned.rms:.1f}, error {true_error(cleaned.state):.1f}")
    print("rejected elevations:", np.flatnonzero(cleaned.rejected["elev"]))

Gaussian errors are more than 5 sigma only about once in two million times, so
little that is good gets lost. A limit of 3 would lose about one good measurement
in 370.

``rejected`` has the same field names as the measurements. Look at what was
rejected before you trust the result. One bad point here and there is normal. If
all of them are in one pass, the cause may be real: the satellite may have
maneuvered.

.. _od-propagators:

Other propagators
~~~~~~~~~~~~~~~~~

The fit has to propagate the orbit to each measurement, many times. By default it
does so as :func:`tellurion.propagate` does: numerically if there is a gravity
field, and with two-body motion if not. ``propagator`` chooses another. Each finds the
orbit that makes its own predictions agree best with the measurements:

.. jupyter-execute::

    for name in ["keplerian", "sgp4", "dsst", "numerical"]:
        fit = od.fit(tracking, fit2.state, forceenv=gravity, propagator=name)
        print(f"{name:10} rms {fit.rms:6.2f}, error {true_error(fit.state):8.1f}")

The simulated satellite was propagated numerically, with the same forces, so that one
is best here. DSST is a semianalytic theory. It computes mean elements, which change
slowly, and adds the short-period changes, leaving out small ones. SGP4 is the theory
of TLEs, with a simpler gravity field of its own, so it doesn't use ``forceenv``.

To predict the orbit, use the propagator that it was fitted with, as in
``tell.propagate(fit.state, times, forceenv=fit.forceenv,
propagator=fit.propagator)``. With another one, the errors that the fit
made up for come back.

.. note::

   DSST's drag is less exact than numerical drag, so it fits a different drag
   coefficient to the same measurements. The Brouwer-Lyddane propagator can't be used
   for a fit, because Orekit's derivatives for it are wrong there.

.. _od-tle:

Fitting a TLE
~~~~~~~~~~~~~

The elements in a TLE are made for SGP4. Those of a state, written as a TLE, give
wrong predictions, because they aren't SGP4's mean elements. To make a TLE, fit one. The
measurements can be real ones, or positions from a better propagator. Here they
are those of the true orbit for a day:

.. jupyter-execute::

    day = tell.propagate(truth, np.arange(0, 24*60 + 1, 10)*u.min,
                         forceenv=gravity, output="pvt").pvt()
    positions = od.Measurements(day.time, position=day.position_vector,
                                frame=day.frame, sigma={"position": 1*u.km})
    fitted = od.fit(positions, truth, propagator="sgp4")
    print("\n".join(fitted.mean_elements.tle))

``mean_elements`` is a :class:`~tellurion.MeanElementSetT`, which
:func:`tellurion.propagate` takes. Starting from a state, the catalog number is
99999, which is no satellite's. To keep a satellite's own number, start from
an earlier TLE of it: ``od.fit(tracking, satellite)`` uses SGP4 by itself.

How good is the TLE, over that day and the two after it?

.. jupyter-execute::

    import matplotlib.pyplot as plt

    times = np.arange(0, 3*24*60 + 1, 10)*u.min
    true = tell.propagate(truth, times, forceenv=gravity, output="pvt").pvt()
    sgp4 = tell.propagate(fitted.mean_elements, times, output="pvt").pvt()
    off = np.linalg.norm(sgp4.position_vector - true.position_vector, axis=1)

    fig, ax = plt.subplots(layout="constrained")
    ax.plot(times.to(u.day), off.to(u.km))
    ax.axvspan(0, 1, alpha=0.2)  # the day that it was fitted to
    ax.set(xlabel="Time (days)", ylabel="Error of the TLE (km)");

It is off by about a kilometer at most in the shaded day, which is how well SGP4 can
follow this orbit, and not an error of the fit. The ``sigma`` of the fit doesn't
know that: it follows from the uncertainties you give.

``estimate="bstar"`` also fits B*, the drag term of SGP4, in units of 1 over the
Earth's radius, as in a TLE. It makes up for whatever else speeds the satellite up or
slows it down, so it can be negative. It takes days of measurements of a low orbit.

.. note::

   A TLE has few digits: its angles are rounded to 0.0001°, which is 12 m in a low
   orbit. The result is that of the TLE as written, so its ``rms`` can be
   slightly more than the last one in ``history``. The state is at the TLE's
   epoch, which can differ from the start's by 0.5 ms.

.. _od-convergence:

How the fit gets there
~~~~~~~~~~~~~~~~~~~~~~

A fit starts from the state you give and improves it step by step. At each step, or
*iteration*, it computes how the measurements would change with the state, and
solves for the change that would make the residuals smallest if that were linear. It isn't,
so it does the same again from the new state. ``history`` has each
iteration's state and ``rms``, beginning with the start:

.. jupyter-execute::

    near = truth.pvt()
    far = tell.pvtcart((near.position_vector + 50*u.km, near.velocity_vector),
                       near.time, frame=near.frame)
    fit = od.fit(one_pass, far, forceenv=gravity)
    for number, step in enumerate(fit.history):
        off = np.linalg.norm(step["position"] - fit.state.position_vector)
        print(f"{number}  rms {step['rms']:10.3f}   {off.to(u.m):12.3f} from the result")

The closer it is, the faster it gets closer. ``residual_history`` has
the residuals of each iteration, such as ``fit.residual_history["elev"][0]`` for
those of the start.

It stops when an iteration changes no component of the position by more than
``tolerance``, 1 mm by default, and the velocity by no more than has the same effect on
the orbit's energy. After ``max_iterations`` it gives up. ``optimizer`` chooses between two
methods. ``"gauss-newton"`` always takes the whole step. ``"levenberg-marquardt"``, the
default, tries a shorter one if the residuals got larger, so it is safer far from the
answer.

When a fit fails
~~~~~~~~~~~~~~~~

If the starting state is too far from the real orbit, the steps may not converge,
which is an error, or may lead to a wrong orbit, which has a large ``rms``. Fitting one
pass first, as above, is the usual remedy.

The measurements must also determine the orbit. They need at least six values,
and enough variety: the same direction measured many times is still one
direction.

.. _od-covariance:

The Uncertainty of an Orbit
---------------------------

A fit's ``covariance`` is an :class:`od.Covariance <tellurion.od.Covariance>`. Its
``matrix`` is the 6×6 covariance matrix, in meters and seconds, with a row and a
column for each of x, y, z, vx, vy and vz. The diagonal has the squares of the
uncertainties in ``sigma``. The other entries say how the errors go together.
``correlation`` shows that more plainly, as numbers between -1 and 1:

.. jupyter-execute::

    print(fit2.covariance.correlation.round(2))

Entries far from zero mean that the measurements fix a combination of two
components better than either one alone.

Along the track and across it
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Uncertainties in x, y and z say little about an orbit. It is more useful to know
them along axes that move with the satellite: *radial*, away from the Earth;
*along-track*, the way it is going; and *cross-track*, out of the plane of the
orbit. :meth:`~tellurion.od.Covariance.to` converts the covariance to them, under the
name ``"LVLH"``, which are the axes of :func:`tellurion.lvlh`:

.. jupyter-execute::

    print(fit2.covariance.to("LVLH"))

It converts to other forms too, such as another frame, or orbital elements:

.. jupyter-execute::

    print(fit2.covariance.to("kepler"))

The perigee and the mean anomaly are far less certain than the inclination. This
orbit is nearly circular, so a small error moves its perigee a long way. Their
errors nearly cancel, because the satellite's position is known well. The
correlation between them is almost -1:

.. jupyter-execute::

    elements = fit2.covariance.to("kepler")
    row, column = elements.names.index("argper"), elements.names.index("ma")
    print(elements.correlation[row, column])

For such orbits, ``"circular"`` and ``"equinoctial"`` elements are a better choice.

How it grows
~~~~~~~~~~~~

:meth:`~tellurion.od.Covariance.propagate` carries the covariance forward along the
orbit. Here is what one pass of tracking says about the next 12 hours, and what all
12 hours of tracking say about them:

.. jupyter-execute::

    hours = np.linspace(0, 12, 145)
    names = ["Radial", "Along-track", "Cross-track"]
    fig, axes = plt.subplots(1, 2, sharey=True, layout="constrained")
    for ax, fit, title in [(axes[0], fit2, "One pass"), (axes[1], fit3, "12 hours")]:
        ahead = fit.covariance.propagate(hours*u.hour, forceenv=gravity).to("LVLH")
        for name, line in zip(names, ahead.sigma["position"].to_value(u.m).T):
            ax.semilogy(hours, line, label=name)
        ax.set(title=title, xlabel="Time (hours)")
    axes[0].set_ylabel("1-sigma uncertainty (m)")
    axes[0].legend();

The along-track uncertainty after one pass grows with every revolution, while the
others only swing up and down. The reason is the semimajor axis. If it is a little too large, so is
the period, and the satellite falls farther behind its prediction on each
revolution. So tracking has to go on for as long as you want to know where the
satellite is.

Compare that with the real error of the prediction after 12 hours, which
:func:`tellurion.lvlh` gives in the same axes:

.. jupyter-execute::

    last = fit2.covariance.propagate(12*u.hour, forceenv=gravity).to("LVLH")
    real = tell.propagate(truth, last.time, forceenv=gravity, output="pvt").pvt()
    print("expected:", last.sigma["position"].round())
    print("real:    ", tell.lvlh(real, last.state).position_vector.to(u.m).round())

The real errors should be of about the size expected. They are only one sample,
so they can be a few times smaller, and sometimes twice as large.

If the fit also solved for the drag coefficient, as in :ref:`od-drag`, the
covariance includes it. The uncertain drag then adds to the uncertainty of the
prediction. Give ``propagate`` the fit's own forces:

.. jupyter-execute::

    tomorrow = solved.covariance.propagate(48*u.hour, forceenv=solved.forceenv)
    print(tomorrow.to("LVLH"))

All of this is for errors small enough for the motion to be linear around the
estimate, and it still assumes that the forces are right. ``noise`` allows for
forces that aren't, as the next section explains.

From a matrix of your own
~~~~~~~~~~~~~~~~~~~~~~~~~

Make an :class:`od.Covariance <tellurion.od.Covariance>` from a state and a matrix
in any of these forms. Here is a satellite known to 10 m radially, 100 m along the
track and 10 m across it:

.. jupyter-execute::

    sizes = np.array([10, 100, 10, 0.1, 0.01, 0.01])  # m and m/s
    mine = od.Covariance(truth.pvt(), np.diag(sizes**2), "LVLH")
    print(mine.to("EME2000"))

.. _od-kalman:

Following an Orbit with a Kalman Filter
---------------------------------------

The fit above needs all of the measurements at once. A *Kalman filter* takes them
one at a time. It keeps an estimate of the state, and a covariance that says how
uncertain it is. For each measurement, it:

1. **predicts**: it propagates the state and the covariance to the time of the
   measurement;
2. **compares** the measurement with what the predicted state would give. The
   difference is the *innovation*;
3. **corrects** the state, by more when the prediction is uncertain and by less
   when the measurement is.

So there is always an up-to-date orbit, as a control center needs. Filters also
have a way to live with forces that aren't quite right, as we'll see.

:func:`tellurion.od.kalman` starts from a state and its uncertainty. A fit to
the first pass has both, and its forces too. (An
:class:`od.Covariance <tellurion.od.Covariance>` has both as well.) The filter then takes the rest of the
12 hours of tracking:

.. jupyter-execute::

    later = tracking[tracking.time > one_pass.time[-1]]
    filtered = od.kalman(later, fit2)
    filtered

The result is an :class:`od.Filtered <tellurion.od.Filtered>`. ``states`` has the
estimated state at each sighting, and ``sigmas`` its uncertainty. ``state`` and
``sigma`` are the last ones, and ``covariances`` and ``covariance`` go with them. This is how uncertain the position is after each of
the next four passes:

.. jupyter-execute::

    for one in later.passes()[:4]:
        row = np.flatnonzero(filtered.states.time == one.time[-1])[-1]
        size = np.linalg.norm(filtered.sigmas["position"][row])
        print(f"{one.time[-1]}  {size:6.1f}")

Measurements make the orbit more certain. Between them the uncertainty grows
again, because an error in velocity carries the satellite away from where it is
expected.

Here the filter finds the same orbit as the batch fit of all the tracking did.
With the right forces, they are two ways to solve the same problem:

.. jupyter-execute::

    def position_errors(states):
        elapsed = (states.time - truth.time).to(u.s)
        true = tell.propagate(truth, elapsed, forceenv=gravity,
                              include_init=False, output="pvt").pvt()
        return np.linalg.norm(
            states.position_vector - true.position_vector, axis=1).to(u.m)

    end = (later.time[-1:] - fit3.state.time).to(u.s)
    batch = tell.propagate(fit3.state, end, forceenv=gravity, include_init=False,
                           output="pvt").pvt()
    print("batch: ", position_errors(batch)[0].round(1))
    print("filter:", position_errors(filtered.states)[-1].round(1))

When the forces are wrong
~~~~~~~~~~~~~~~~~~~~~~~~~

No model of the forces is perfect. Suppose that ours has only the Earth's
flattening, while the satellite also feels the rest of the gravity field:

.. jupyter-execute::

    flattening = tell.setgravity(2, 0)
    begin = od.fit(one_pass, start, forceenv=flattening)
    sure = od.kalman(later, begin)
    print(f"rms {sure.rms:.1f}")
    print("expected error:", np.linalg.norm(sure.sigma["position"]).round(1))
    print("real error:    ", position_errors(sure.states)[-1].round(1))

The filter is sure of itself, and wrong. It thinks that its predictions are nearly
perfect, so it hardly listens to new measurements. ``rms`` is the sign: it
compares the innovations with what the filter expects of them, and should be near
1.

The remedy is *process noise*. It tells the filter that the satellite also feels
small random accelerations, so that the prediction gets less certain with time:

.. jupyter-execute::

    noise = 1e-6 * u.m**2/u.s**3
    careful = od.kalman(later, begin, noise=noise)
    print(f"rms {careful.rms:.2f}")
    print("expected error:", np.linalg.norm(careful.sigma["position"]).round(1))
    print("real error:    ", position_errors(careful.states)[-1].round(1))

Its units are those of an acceleration squared times a time. In a time *t*, the
uncertainty of each component of velocity grows by the square root of
``noise * t``, which is 6 cm/s in an hour here. Choosing it takes some trial. With
too little, ``rms`` is much more than 1. With too much, the filter throws away
what it has learned, and its uncertainty is larger than it needs to be.

Plot the innovations with the uncertainty the filter expects. Without process
noise, they leave the band:

.. jupyter-execute::

    fig, axes = plt.subplots(2, 1, sharex=True, layout="constrained")
    hours = (later.time - truth.time).to_value(u.hour)
    for ax, run, title in [(axes[0], sure, "No process noise"),
                           (axes[1], careful, "With process noise")]:
        band = 3 * run.innovation_sigma["rangerate"].to_value(u.m/u.s)
        ax.fill_between(hours, -band, band, alpha=0.2)
        ax.plot(hours, run.innovations["rangerate"].to_value(u.m/u.s), ".")
        ax.set(title=title, ylabel="Innovation (m/s)")
    axes[1].set_xlabel("Time (hours)");

The shaded band is 3 sigma either side of zero, so nearly all the points should be
inside it.

Smoothing
~~~~~~~~~

The filter's first states use few measurements. Once all the tracking is in, a
*smoother* goes back from the last state to the first, and improves each one with
the measurements that came after it. Ask for it with ``smooth=True``:

.. jupyter-execute::

    smoothed = od.kalman(later, begin, noise=noise, smooth=True)
    for name, run in [("filtered", careful), ("smoothed", smoothed)]:
        print(f"{name}: {np.median(position_errors(run.states)):.1f}")

These are the median errors over all the sightings. The last state is the same in
both.

A poor start
~~~~~~~~~~~~

If ``start`` is a state and not a fit, say how uncertain it is:

.. jupyter-execute::

    guess = {"position": 10*u.km, "velocity": 10*u.m/u.s}
    rough = od.kalman(tracking, truth, sigma=guess, forceenv=gravity)
    print(f"rms {rough.rms:.2f}")

The filter assumes that the errors are small enough for the motion to be linear
around the estimate. When the start is off by 100 km or so, they aren't, and the
filter usually goes wrong. ``method="unscented"`` doesn't make that assumption, and
usually finds the orbit from there.

``corrections`` and ``reject`` work as they do for :func:`~tellurion.od.fit`.

API Reference
-------------

The methods for a first estimate are in :ref:`iod-api`.

.. autofunction:: tellurion.od.simulate

.. autoclass:: tellurion.od.Measurements
   :members:
   :special-members: __getitem__, __add__

.. autoclass:: tellurion.od.SpaceObserver

.. autofunction:: tellurion.od.fit

.. autoclass:: tellurion.od.Fit
   :members:

.. autoclass:: tellurion.od.Covariance
   :members:
   :special-members: __getitem__

.. autofunction:: tellurion.od.kalman

.. autoclass:: tellurion.od.Filtered
   :members:
