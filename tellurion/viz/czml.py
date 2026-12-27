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
from tellurion.core.posvel import PositionVelocityT
from tellurion.core.propagation import PropagationEphemeris, PropagationResult
from tellurion.core.spacetrack import MeanElementSetT

EME2000 = tell.FrameDescriptor("Earth", "EME2000")
GCRF = tell.FrameDescriptor("Earth", "GCRF")
ITRF = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)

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
          stopped;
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
    earth = states if states.frame == EME2000 else tell.transform_state(states, EME2000)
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
    packets = [packet]
    if ground_track:
        if frame == "fixed":
            fixed = xyz
        else:
            fixed, _ = _positions(states, final, ITRF)
        packets.append(_ground_track(packet, fixed, seconds, epoch, rgba))
    return Packets(packets, start, end, period)


def _positions(states, final, target):
    """Positions and velocities in ``target``, in SI units, with the final
    state's appended when there is one.
    """
    xyz, vxyz = [], []
    for part in (states, final):
        if part is None:
            continue
        moved = part if part.frame == target else tell.transform_state(part, target)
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
        period = (1 * u.rev / _mean_motion(source)).to(u.s)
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
        (PositionVelocityT, PropagationResult, PropagationEphemeris, MeanElementSetT),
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
        return u.Quantity(memo).to(u.rev / u.day)
    return float(elset.tle[1][52:63]) * u.rev / u.day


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
    packets = [packet for packets in packet_lists for packet in packets]
    ids = [packet.id for packet in packets]
    repeated = sorted({i for i in ids if ids.count(i) > 1})
    if repeated:
        raise ValueError(
            "packet ids must be unique in a document; repeated: "
            f"{', '.join(repeated)}; pass name= or id= to czml"
        )
    if clock is None:
        clock = _default_clock([p for p in packet_lists if isinstance(p, Packets)])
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
