"""CZML export of Tellurion states, with czml3."""

import html
import math
import re
import warnings

import astropy.units as u
import czml3
import numpy as np
from astropy.time import Time

import tellurion as tell
from tellurion.astro.units import rev as _rev
from tellurion.core.geog import Station
from tellurion.core.posvel import PositionVelocityT
from tellurion.core.propagation import PropagationEphemeris, PropagationResult
from tellurion.core.spacetrack import MeanElementSetT

EME2000 = tell.FrameDescriptor("Earth", "EME2000")
GCRF = tell.FrameDescriptor("Earth", "GCRF")
ITRF = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)

# The satellite point's colors by sunlight, with eclipse events
ECLIPSE_COLORS = {"sunlit": "#ffd400", "penumbra": "#ff8c00", "umbra": "#7f7f7f"}

# Ground stations, and the height of their elevation masks
STATION_COLOR = "#e41a1c"
MASK_HEIGHT = 1000 * u.km

# The frames to write a trajectory in, by name: CZML's two
FRAMES = {"inertial": GCRF, "fixed": ITRF}

# Lagrange interpolation through six samples, as Cesium's own examples use
INTERPOLATION_DEGREE = 5

# Warn when samples are farther apart than this fraction of the period:
# coarser than this, interpolation cuts the corners of the orbit
COARSEST_STEP = 1 / 20

# A document's clock plays the shortest orbit in about this long
PLAY_TIME = 30 * u.s

DEFAULT_COLOR = "#1f77b4"

# Sampling an ephemeris or an element set: this many samples a period
SAMPLES_PER_PERIOD = 120

# The elements in the default description: name, unit, format
DESCRIPTION_ELEMENTS = (
    ("sma", "semi-major axis", u.km, "{:.3f} km"),
    ("ecc", "eccentricity", u.one, "{:.6f}"),
    ("inc", "inclination", u.deg, "{:.4f}°"),
    ("raan", "right ascension of the node", u.deg, "{:.4f}°"),
    ("argper", "argument of perigee", u.deg, "{:.4f}°"),
    ("period", "period", u.min, "{:.3f} min"),
)


def _iso(time, edge="start"):
    """An ISO 8601 UTC string for CZML, at microsecond precision.

    czml3 rejects a time inside a leap second (23:59:60), which a Python
    datetime can't hold; such a time moves to the neighboring whole second,
    the one before at the ``"start"`` of an interval and the one after at
    its ``"end"``. Sample offsets are unaffected: they count elapsed seconds
    from the epoch.
    """
    text = Time(time, precision=6).utc.isot
    if text[17:19] == "60":
        if edge == "start":
            text = text[:17] + "59.000000"
        else:
            whole = Time(text[:17] + "59.000000", scale="utc", precision=6)
            text = (whole + 2 * u.s).utc.isot
    return text + "Z"


def _rgba(color):
    """A color as CZML's [r, g, b, a], 0 to 255, from a hex string or a tuple.

    Tuples of three or four numbers are 0 to 1 if all are at most 1, as in
    Matplotlib, and 0 to 255 otherwise.
    """
    if isinstance(color, str):
        match = re.fullmatch(r"#?([0-9a-fA-F]{6})([0-9a-fA-F]{2})?", color.strip())
        if match is None:
            raise ValueError(f"color must be '#rrggbb' or '#rrggbbaa', not {color!r}")
        digits = match.group(1) + (match.group(2) or "ff")
        return [int(digits[k : k + 2], 16) for k in range(0, 8, 2)]
    values = [float(v) for v in color]
    if len(values) not in (3, 4):
        raise ValueError("a color tuple has three or four numbers")
    if all(v <= 1 for v in values):
        values = [v * 255 for v in values]
    if len(values) == 3:
        values.append(255)
    return [round(v) for v in values]


def _slug(name):
    """An id from a name: lower case, words joined by hyphens."""
    slug = re.sub(r"[^0-9a-z]+", "-", name.lower()).strip("-")
    return slug or "orbit"


class Packets(list):
    """CZML packets of one object, as `czml` returns them.

    A list of `czml3.Packet`, with the span of time they cover and the
    object's orbital period, which `czml_document` uses to set the clock.
    """

    def __init__(self, packets, start, end, period=None):
        super().__init__(packets)
        self.start = start
        self.end = end
        self.period = period


def czml(
    source,
    *,
    name=None,
    id=None,
    color=None,
    path=True,
    lead_time=None,
    trail_time=None,
    description=None,
    use_velocity=False,
    assume_frame=None,
    step=None,
    duration=None,
    frame="inertial",
    ground_track=False,
    stations=(),
    eclipse=None,
    eclipse_colors=None,
    elevation_mask=False,
    mask_height=None,
):
    """CZML packets that show a satellite's trajectory in CesiumJS.

    The trajectory is written in Earth's GCRF, CZML's ``INERTIAL`` frame, or
    with ``frame="fixed"`` in Earth's ITRF, CZML's ``FIXED`` frame,
    transformed with Orekit from the states' own frame. CesiumJS shows a
    point and a label moving along it, drawing the orbit as a path, between
    the first state and the last.

    Which frame to choose: CesiumJS turns inertial positions to the rotating
    Earth itself, with no Earth orientation parameters, so it takes UT1 to
    be UTC and ignores polar motion. UT1-UTC is up to 0.9 s, during which
    the Earth turns by up to about 400 m at the equator. Fixed positions are
    turned in Orekit, with the IERS data, so each sample's place over the
    Earth is exact, as for a ground track or a pass over a station. The
    path drawn is the same orbit either way, in the frame it's written in:
    inertial, an ellipse; fixed, a curve that winds around the Earth as it
    turns.

    Parameters
    ----------
    source : states, result, ephemeris or element set
        What to show:

        - a `~tellurion.PositionVelocityT` series, with a frame and in time
          order, or an ephemeris table;
        - a `~tellurion.PropagationResult`: its samples, and, when it
          stopped early, its final state, so the trajectory ends where it
          stopped; one propagated for a duration in ephemeris mode, its
          trajectory, sampled as an ephemeris is;
        - a `~tellurion.PropagationEphemeris` (``result.trajectory``),
          sampled evenly from its start to its end;
        - a single `~tellurion.MeanElementSetT`, propagated with SGP4 from
          its epoch for ``duration``.

        Sample often enough for the orbit to look smooth: every minute or
        so in low Earth orbit.
    name : str, optional
        The label, and the name in Cesium's info box. Default: the
        propagator of a result, the name of an element set, or
        ``"orbit"``.
    id : str, optional
        The packet's id, unique in a document. Default: ``name`` in lower
        case, with hyphens between words.
    color : str or tuple, optional
        The point's and path's color: ``"#rrggbb"``, ``"#rrggbbaa"``, or
        three or four numbers, 0 to 1 or 0 to 255.
    path : bool, default True
        Draw the orbit as a path.
    lead_time, trail_time : `~astropy.units.Quantity`, optional
        How much of the path to draw ahead of the satellite and behind it.
        Default: all of it.
    description : str, optional
        HTML shown in Cesium's info box. Default: a table of the frame, the
        propagator and the osculating elements at the first state.
    use_velocity : bool, default False
        Write the velocities too, and interpolate with Hermite polynomials
        through position and velocity rather than Lagrange through
        position alone. Smoother between coarse samples, at twice the size.
    assume_frame : `~tellurion.FrameDescriptor`, optional
        The frame of states that have none.
    step : `~astropy.units.Quantity`, optional
        For an ephemeris or an element set, the time between samples.
        Default: 1/120 of the period.
    duration : `~astropy.units.Quantity`, optional
        For an element set, how long to propagate. Default: one period.
    frame : {"inertial", "fixed"}, default "inertial"
        The frame to write the trajectory in: Earth's GCRF, or its ITRF.
    ground_track : bool, default False
        Add a packet for the ground track: the point below the satellite on
        the WGS84 ellipsoid, CesiumJS's Earth, as geodetic latitude and
        longitude computed in ITRF at the same times, whatever ``frame``,
        drawing its path on the ground. Its id is the satellite's with
        ``-ground-track`` added.
    stations : sequence of `~tellurion.Station`, optional
        Ground stations to show with the trajectory. For each one the
        result has visibility events for, a line of sight joins the
        station and the satellite while the station can see it, from the
        events' rise and set times; its id is the satellite's, then the
        station's, then ``-line-of-sight``.
    eclipse : bool, optional
        Color the satellite's point by its sunlight, from the result's
        eclipse events: sunlit, penumbra or umbra, changing at the event
        times. Default: when the result has eclipse events. ``True``
        without them raises an error.
    eclipse_colors : dict, optional
        The colors for ``eclipse``, by ``"sunlit"``, ``"penumbra"`` and
        ``"umbra"``, replacing any of the defaults: yellow, orange and
        grey.
    elevation_mask : bool, default False
        Show each station's elevation mask: a translucent cone from the
        station, around its zenith, opening down to its
        ``minimum_elevation`` above the horizon. A satellite inside the
        cone is in view. Its id is the station's with ``-elevation-mask``
        added.
    mask_height : `~astropy.units.Quantity`, optional
        The height of the cone above the station. Default 1000 km. The
        cone is straight, as elevation is measured: it doesn't follow the
        Earth's curve.

    A `~tellurion.Station` alone, as ``source``, gives its own packet: a
    point and a label at the station, in Earth's ITRF, where Orekit puts it
    for visibility; ``name=``, ``id=``, ``color=``, ``description=``,
    ``elevation_mask=`` and ``mask_height=`` apply.

    Returns
    -------
    Packets
        A list of `czml3.Packet`, to pass to `czml_document`: the
        satellite's, then the ground track's.

    Warns
    -----
    UserWarning
        When samples are more than 1/20 of the osculating period apart.
    """
    if isinstance(source, Station):
        packet = _station(
            source, name=name, id=id, color=color, description=description
        )
        packets = [packet]
        if elevation_mask:
            packets.append(_elevation_mask(source, packet, mask_height))
        return Packets(packets, None, None)
    if frame not in FRAMES:
        raise ValueError(f"frame must be one of {', '.join(FRAMES)}, not {frame!r}")
    states, final, default_name, propagator = _trajectory(source, step, duration)
    if states.frame is None:
        if assume_frame is None:
            raise ValueError(
                "the states have no frame: set states.frame or pass assume_frame="
            )
        states = states.copy()
        states.frame = assume_frame
    if len(states) < 2:
        raise ValueError("a trajectory needs at least two states")
    start, end = states.time[0], (states.time[-1] if final is None else final.time)
    # SI seconds from the epoch as written, which moves out of a leap
    # second: counted in TAI, since a difference of TDB times is in TDB
    # seconds; to the nanosecond, so that whole seconds come out whole
    epoch = _iso(start)
    zero = Time(epoch[:-1], scale="utc").tai
    seconds = np.round((states.time.tai - zero).to_value(u.s), 9)
    if final is not None:
        seconds = np.append(seconds, np.round((final.time.tai - zero).to_value(u.s), 9))
    if np.any(np.diff(seconds) <= 0):
        raise ValueError("the states must be in increasing time order")

    # Elements about the Earth, in EME2000 where tellurion computes them,
    # whatever the frame: a multibody result is barycentric
    earth = states if states.frame == EME2000 else states.transform_to(EME2000)
    period = _period(earth)
    if period is not None and np.max(np.diff(seconds)) > COARSEST_STEP * period:
        warnings.warn(
            f"states are up to {np.max(np.diff(seconds)) / 60:.1f} min apart, more "
            f"than 1/20 of the {period / 60:.1f} min period; Cesium's interpolation "
            "will cut the corners of the orbit",
            UserWarning,
            stacklevel=2,
        )

    if final is not None and final.frame is None:
        final = final.copy()
        final.frame = states.frame
    target = FRAMES[frame]
    xyz, vxyz = _positions(states, final, target)
    if use_velocity:
        samples = np.column_stack([seconds, xyz, vxyz])
        coordinates = {"cartesianVelocity": samples.ravel().tolist()}
        algorithm = czml3.enums.InterpolationAlgorithms.HERMITE
    else:
        samples = np.column_stack([seconds, xyz])
        coordinates = {"cartesian": samples.ravel().tolist()}
        algorithm = czml3.enums.InterpolationAlgorithms.LAGRANGE

    if name is None:
        name = default_name
    if description is None:
        description = _description(name, states, earth, propagator)
    if id is None:
        id = _slug(name)
    rgba = _rgba(DEFAULT_COLOR if color is None else color)
    packet = czml3.Packet(
        id=id,
        name=name,
        description=description,
        availability=czml3.TimeInterval(start=epoch, end=_iso(end, "end")),
        position=czml3.Position(
            epoch=epoch,
            referenceFrame=getattr(czml3.enums.ReferenceFrames, frame.upper()),
            interpolationAlgorithm=algorithm,
            interpolationDegree=INTERPOLATION_DEGREE,
            **coordinates,
        ),
        point=czml3.Point(
            color=czml3.Color(rgba=rgba),
            pixelSize=8,
            outlineColor=czml3.Color(rgba=[255, 255, 255, 255]),
            outlineWidth=1,
        ),
        label=czml3.Label(
            text=name,
            font="12pt sans-serif",
            fillColor=czml3.Color(rgba=rgba),
            horizontalOrigin=czml3.enums.HorizontalOrigins.LEFT,
            pixelOffset={"cartesian2": [10, 0]},
        ),
        path=czml3.Path(
            show=bool(path),
            width=2,
            leadTime=None if lead_time is None else u.Quantity(lead_time).to_value(u.s),
            trailTime=None
            if trail_time is None
            else u.Quantity(trail_time).to_value(u.s),
            resolution=max(1, round(float(np.median(np.diff(seconds))))),
            material=czml3.PolylineMaterial(
                solidColor=czml3.SolidColorMaterial(color=czml3.Color(rgba=rgba))
            ),
        ),
    )
    events = source.events if isinstance(source, PropagationResult) else None
    if eclipse is None:
        eclipse = bool(events and _has_transitions(events.get("sun transition")))
    if eclipse:
        packet.point.color = _eclipse_colors(
            events, eclipse_colors, start, end, epoch, _iso(end, "end")
        )
    packets = [packet]
    if ground_track:
        if frame == "fixed":
            fixed = xyz
        else:
            fixed, _ = _positions(states, final, ITRF)
        packets.append(_ground_track(packet, fixed, seconds, epoch, rgba))
    visibility = (events or {}).get("visibility") or {}
    for station in stations:
        station_packet = _station(station)
        packets.append(station_packet)
        if elevation_mask:
            packets.append(_elevation_mask(station, station_packet, mask_height))
        transitions = visibility.get(station.name)
        if _has_transitions(transitions):
            packets.append(
                _line_of_sight(packet, station_packet, station, transitions, start, end)
            )
    return Packets(packets, start, end, period)


def _has_transitions(transitions):
    return transitions is not None and len(transitions) > 0


def _transitions(transitions, column):
    """The times and kinds of event transitions, from states or a table."""
    if hasattr(transitions, "colnames"):  # an ephemeris table
        kinds = np.asarray(transitions[column])
    else:  # states, with the transitions in their aux data
        kinds = np.asarray(transitions.aux[column])
    return transitions.time, [str(k) for k in kinds]


def _intervals(start, end, times, values, first):
    """Consecutive (start, end, value) spans from ``start`` to ``end``,
    changing to each of ``values`` at each of ``times``, starting with
    ``first``; as CZML times, the end rounded up as for availability.
    """
    edges = [_iso(start)]
    current = [first]
    for when, value in zip(times, values, strict=True):
        if when <= start or when >= end:
            if when <= start:
                current[-1] = value
            continue
        edges.append(_iso(when))
        current.append(value)
    edges.append(_iso(end, "end"))
    return [
        (edges[k], edges[k + 1], current[k])
        for k in range(len(current))
        if edges[k] != edges[k + 1]
    ]


def _eclipse_colors(events, colors, start, end, epoch, stop):
    """The satellite point's color over time, from eclipse transitions."""
    if not events or not _has_transitions(events.get("sun transition")):
        raise ValueError(
            "eclipse=True needs a result with eclipse events: propagate with "
            "events={'eclipse': [True, True]}"
        )
    unknown = set(colors or {}) - set(ECLIPSE_COLORS)
    if unknown:
        raise ValueError(
            f"eclipse_colors takes {', '.join(ECLIPSE_COLORS)}, not "
            f"{', '.join(sorted(unknown))}"
        )
    palette = {**ECLIPSE_COLORS, **(colors or {})}
    times, kinds = _transitions(events["sun transition"], "eclipse")
    # Each kind is two letters, from and to: s sunlit, p penumbra, u umbra
    names = {"s": "sunlit", "p": "penumbra", "u": "umbra"}
    spans = _intervals(
        start, end, times, [names[k[1]] for k in kinds], names[kinds[0][0]]
    )
    return czml3.types.TimeIntervalCollection(
        values=[
            czml3.types.IntervalValue(
                start=a, end=b, value=czml3.Color(rgba=_rgba(palette[light]))
            )
            for a, b, light in spans
        ]
    )


def _station_xyz(station):
    """A station's ITRF position in meters, where Orekit puts it."""
    from tellurion.ork import force  # noqa: PLC0415 (starts the JVM)
    from tellurion.ork.geog import _geodetic_point  # noqa: PLC0415

    earth = force._view_environment(force.deffe).earth
    point = earth.transform(_geodetic_point(station, earth))
    return [point.getX(), point.getY(), point.getZ()]


def _station(station, *, name=None, id=None, color=None, description=None):
    """The packet of a ground station: a point and a label."""
    name = station.name if name is None else name
    rgba = _rgba(STATION_COLOR if color is None else color)
    minimum = station.minimum_elevation.to_value(u.deg)
    if description is None:
        description = (
            f"<p><b>{html.escape(name)}</b></p><p>Ground station; minimum "
            f"elevation {minimum:g}°.</p>"
        )
    return czml3.Packet(
        id=_slug(name) if id is None else id,
        name=name,
        description=description,
        position=czml3.Position(
            referenceFrame=czml3.enums.ReferenceFrames.FIXED,
            cartesian=_station_xyz(station),
        ),
        point=czml3.Point(
            color=czml3.Color(rgba=rgba),
            pixelSize=7,
            outlineColor=czml3.Color(rgba=[0, 0, 0, 255]),
            outlineWidth=1,
        ),
        label=czml3.Label(
            text=name,
            font="11pt sans-serif",
            fillColor=czml3.Color(rgba=rgba),
            horizontalOrigin=czml3.enums.HorizontalOrigins.LEFT,
            pixelOffset={"cartesian2": [8, 0]},
        ),
    )


def _elevation_mask(station, station_packet, height=None):
    """A translucent cone from a station, opening down to its minimum
    elevation, along its WGS84 vertical, as CesiumJS draws a cylinder.
    """
    height = (MASK_HEIGHT if height is None else u.Quantity(height)).to_value(u.m)
    if not height > 0:
        raise ValueError(f"mask_height must be positive, not {height} m")
    minimum = station.minimum_elevation.to(u.rad)
    if not minimum > 0:
        raise ValueError(
            f"{station.name}'s minimum elevation, {minimum.to(u.deg):g}, isn't "
            "above the horizon, so its mask isn't a cone"
        )
    xyz = np.array(station_packet.position.cartesian.values)
    # CesiumJS stands a cylinder on the ellipsoid's normal through its
    # center, which is the station's: centered half the height up it
    geodetic = tell.earth_fixed_to_geodetic(xyz * u.m, earth_model="wgs84")
    latitude = geodetic["latitude"].to_value(u.rad)
    longitude = geodetic["longitude"].to_value(u.rad)
    up = np.array(
        [
            np.cos(latitude) * np.cos(longitude),
            np.cos(latitude) * np.sin(longitude),
            np.sin(latitude),
        ]
    )
    rgba = station_packet.point.color.rgba.values
    return czml3.Packet(
        id=f"{station_packet.id}-elevation-mask",
        name=f"{station_packet.name} elevation mask",
        description=(
            f"<p><b>{html.escape(station_packet.name)} elevation mask</b></p><p>"
            f"Above {minimum.to_value(u.deg):g}° elevation, up to "
            f"{height / 1e3:g} km.</p>"
        ),
        position=czml3.Position(
            referenceFrame=czml3.enums.ReferenceFrames.FIXED,
            cartesian=(xyz + up * height / 2).tolist(),
        ),
        cylinder=czml3.properties.Cylinder(
            length=height,
            bottomRadius=0.0,
            topRadius=height / np.tan(minimum.value),
            slices=128,
            outline=False,
            material=czml3.properties.Material(
                solidColor=czml3.SolidColorMaterial(
                    color=czml3.Color(rgba=[*rgba[:3], 60])
                )
            ),
        ),
    )


def _line_of_sight(satellite, station_packet, station, transitions, start, end):
    """A line from a station to a satellite, shown while it's in view."""
    times, kinds = _transitions(transitions, f"{station.name} visibility")
    # ny: rises into view; yn: sets
    spans = _intervals(start, end, times, [k == "ny" for k in kinds], kinds[0] == "yn")
    return czml3.Packet(
        id=f"{satellite.id}-{station_packet.id}-line-of-sight",
        name=f"{station_packet.name} to {satellite.name}",
        availability=satellite.availability,
        polyline=czml3.Polyline(
            positions=czml3.PositionList(
                references=[f"{station_packet.id}#position", f"{satellite.id}#position"]
            ),
            arcType=czml3.enums.ArcTypes.NONE,
            width=1.5,
            show=czml3.types.TimeIntervalCollection(
                values=[
                    czml3.types.IntervalValue(start=a, end=b, value=bool(seen))
                    for a, b, seen in spans
                ]
            ),
            material=czml3.PolylineMaterial(
                solidColor=czml3.SolidColorMaterial(
                    color=czml3.Color(rgba=[255, 255, 255, 200])
                )
            ),
        ),
    )


def _positions(states, final, target):
    """Positions and velocities in ``target``, in SI units, with the final
    state's appended when there is one.
    """
    xyz, vxyz = [], []
    for part in (states, final):
        if part is None:
            continue
        moved = part if part.frame == target else part.transform_to(target)
        xyz.append(np.reshape(moved.position_vector.to_value(u.m), (-1, 3)))
        vxyz.append(np.reshape(moved.velocity_vector.to_value(u.m / u.s), (-1, 3)))
    return np.vstack(xyz), np.vstack(vxyz)


def _ground_track(satellite, fixed, seconds, epoch, rgba):
    """The packet of a satellite's ground track, from its ITRF positions."""
    geodetic = tell.earth_fixed_to_geodetic(fixed * u.m, earth_model="wgs84")
    latitude = geodetic["latitude"].to_value(u.deg)
    longitude = geodetic["longitude"].to_value(u.deg)
    samples = np.column_stack([seconds, longitude, latitude, np.zeros_like(seconds)])
    name = f"{satellite.name} ground track"
    path = satellite.path
    return czml3.Packet(
        id=f"{satellite.id}-ground-track",
        name=name,
        description=(
            f"<p><b>{html.escape(name)}</b></p><p>The point below "
            f"{html.escape(satellite.name)} on the WGS84 ellipsoid, computed "
            "in ITRF.</p>"
        ),
        availability=satellite.availability,
        position=czml3.Position(
            epoch=epoch,
            referenceFrame=czml3.enums.ReferenceFrames.FIXED,
            interpolationAlgorithm=czml3.enums.InterpolationAlgorithms.LAGRANGE,
            interpolationDegree=INTERPOLATION_DEGREE,
            cartographicDegrees=samples.ravel().tolist(),
        ),
        point=czml3.Point(
            color=czml3.Color(rgba=rgba),
            pixelSize=5,
        ),
        path=czml3.Path(
            show=path.show,
            width=2,
            leadTime=path.leadTime,
            trailTime=path.trailTime,
            resolution=path.resolution,
            material=czml3.PolylineMaterial(
                solidColor=czml3.SolidColorMaterial(
                    color=czml3.Color(rgba=[*rgba[:3], 160])
                ),
            ),
        ),
    )


def _trajectory(source, step=None, duration=None):
    """The states to show, a final state to append, a name and a propagator.

    The final state is a result's, when it stopped before its last sample.
    """
    if isinstance(source, PropagationResult):
        if source.mode == "callback":
            raise ValueError(
                "a callback-mode result keeps no samples to show; propagate "
                "with mode='direct' or 'ephemeris'"
            )
        states = source.pvt()
        if states.isscalar and source.trajectory is not None:
            # Propagated for a duration in ephemeris mode: sample the
            # trajectory, as for an ephemeris
            states, _, _, _ = _trajectory(source.trajectory, step, duration)
            return states, None, source.propagator, source.propagator
        final = None
        stopped = source.final_state.time
        if len(source.unreached_times) and stopped > states.time[-1]:
            final = source.final_state
        return _series(states), final, source.propagator, source.propagator
    if isinstance(source, PropagationEphemeris):
        first = source.at(source.start_time).states
        span = (source.end_time - source.start_time).to(u.s)
        states = source.at(_sample_times(source.start_time, span, first, step)).states
        return _series(states), None, "orbit", None
    if isinstance(source, MeanElementSetT):
        if not source.time.isscalar:
            raise ValueError("a series of element sets: pass one, such as elsets[-1]")
        period = (1 * _rev / _mean_motion(source)).to(u.s)
        span = period if duration is None else u.Quantity(duration).to(u.s)
        offsets = _offsets(span, period, step)
        result = tell.propagate(source, offsets, output="pvt")
        name = source.scdata.get("name") or source.scdata.get("OBJECT_NAME")
        if not name:
            name = "NORAD " + source.tle[0][2:7].strip()
        return _series(result.pvt()), None, name, "sgp4"
    if isinstance(source, PositionVelocityT):
        return _series(source), None, "orbit", None
    if hasattr(source, "pvt") and hasattr(source, "time"):
        return _series(source.pvt()), None, "orbit", None
    raise TypeError(
        "expected states, a propagation result, an ephemeris or an element "
        f"set, not {type(source).__name__}"
    )


def _is_source(item):
    """Whether ``czml`` makes packets of the item: states, a result, an
    ephemeris, an element set, or a table with states.
    """
    return isinstance(
        item,
        (
            PositionVelocityT,
            PropagationResult,
            PropagationEphemeris,
            MeanElementSetT,
            Station,
        ),
    ) or (hasattr(item, "pvt") and hasattr(item, "time"))


def _series(states):
    if states.isscalar:
        raise ValueError(
            "a single state has no trajectory to show; propagate to a "
            "sequence of times with tell.propagate"
        )
    return states


def _mean_motion(elset):
    """An element set's mean motion: from its elements, or its TLE."""
    memo = elset.els.get("memo") if elset.els else None
    if memo is not None and np.isfinite(u.Quantity(memo).value):
        return u.Quantity(memo).to(_rev / u.day)
    return float(elset.tle[1][52:63]) * _rev / u.day


def _offsets(span, period, step):
    """Times from 0 to ``span`` inclusive, about ``step`` apart."""
    step = period / SAMPLES_PER_PERIOD if step is None else u.Quantity(step).to(u.s)
    count = max(2, math.ceil((span / step).to_value(u.one) - 1e-9) + 1)
    return np.linspace(0, span.to_value(u.s), count) * u.s


def _sample_times(start, span, first, step):
    period = _period(first)
    period = (span if period is None else period * u.s).to(u.s)
    return start + _offsets(span, period, step)


def _description(name, states, earth, propagator):
    """HTML for Cesium's info box: the frame, propagator and elements.

    The elements are osculating, about the Earth, in EME2000.
    """
    rows = [("frame", f"{states.frame.origin} {states.frame.axes}")]
    if propagator:
        rows.append(("propagator", propagator))
    rows.append(("first state", states.time[0].utc.isot[:19] + " UTC"))
    rows.append(("elements", "osculating, Earth EME2000"))
    try:
        values = tell.elementval(earth[0], [key for key, *_ in DESCRIPTION_ELEMENTS])
        for (_key, label, unit, form), value in zip(
            DESCRIPTION_ELEMENTS, values, strict=True
        ):
            rows.append((label, form.format(u.Quantity(value).to_value(unit))))
    except Exception:  # noqa: BLE001, S110 - elements are a courtesy
        pass
    cells = "".join(
        f"<tr><th>{html.escape(k)}</th><td>{html.escape(v)}</td></tr>" for k, v in rows
    )
    return f"<p><b>{html.escape(name)}</b></p><table>{cells}</table>"


def _period(states):
    """The osculating period at the first state, in seconds, or None."""
    try:
        first = states if states.isscalar else states[0]
        period = tell.elementval(first, "period").to_value(u.s)
    except Exception:  # noqa: BLE001 - not every state has a period
        return None
    return float(period) if math.isfinite(period) and period > 0 else None


def czml_document(*packet_lists, clock=None, name=None):
    """A CZML document of the given packets, with a clock.

    Parameters
    ----------
    *packet_lists : list of `czml3.Packet`
        Packets from `czml`, one list per object, or any other packets.
    clock : `czml3.Clock` or dict, optional
        The clock. Default: from the earliest start to the latest end of the
        packets from `czml`, looping, fast enough that the shortest orbit
        plays in about 30 seconds.
    name : str, optional
        The document's name.

    Returns
    -------
    `czml3.Document`
    """
    packets = []
    for packet in (packet for packets in packet_lists for packet in packets):
        # The same timeless packet twice, such as a station shown with two
        # orbits, once; the same orbit twice is an error, below
        if packet.availability is not None or not any(
            packet == other for other in packets
        ):
            packets.append(packet)
    ids = [packet.id for packet in packets]
    repeated = sorted({i for i in ids if ids.count(i) > 1})
    if repeated:
        raise ValueError(
            "packet ids must be unique in a document; repeated: "
            f"{', '.join(repeated)}; pass name= or id= to czml"
        )
    if clock is None:
        clock = _default_clock(
            [p for p in packet_lists if isinstance(p, Packets) and p.start is not None]
        )
    elif isinstance(clock, dict):
        clock = czml3.Clock(**clock)
    preamble = czml3.Packet(
        id="document", name=name or "document", version=czml3.CZML_VERSION, clock=clock
    )
    return czml3.Document(packets=[preamble, *packets])


def _default_clock(objects):
    if not objects:
        return None
    start = min((p.start for p in objects), key=lambda t: t.tai.jd)
    end = max((p.end for p in objects), key=lambda t: t.tai.jd)
    periods = [p.period for p in objects if p.period is not None]
    shortest = min(periods) if periods else (end - start).to_value(u.s)
    return czml3.Clock(
        interval=czml3.TimeInterval(start=_iso(start), end=_iso(end, "end")),
        currentTime=_iso(start),
        multiplier=max(1.0, shortest / PLAY_TIME.to_value(u.s)),
        range=czml3.enums.ClockRanges.LOOP_STOP,
        step=czml3.enums.ClockSteps.SYSTEM_CLOCK_MULTIPLIER,
    )


def write_czml(document, path):
    """Write a CZML document, or packets from `czml`, as a JSON file."""
    if not isinstance(document, czml3.Document):
        document = czml_document(document)
    with open(path, "w", encoding="utf-8") as file:
        file.write(document.dumps())
