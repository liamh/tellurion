"""CZML export of Tellurion states, with czml3."""

import math
import re
import warnings

import astropy.units as u
import czml3
import numpy as np
from astropy.time import Time

import tellurion as tell
from tellurion.core.posvel import PositionVelocityT

GCRF = tell.FrameDescriptor("Earth", "GCRF")

# Lagrange interpolation through six samples, as Cesium's own examples use
INTERPOLATION_DEGREE = 5

# Warn when samples are farther apart than this fraction of the period:
# coarser than this, interpolation cuts the corners of the orbit
COARSEST_STEP = 1 / 20

# A document's clock plays the shortest orbit in about this long
PLAY_TIME = 30 * u.s

DEFAULT_COLOR = "#1f77b4"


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
):
    """CZML packets that show a satellite's trajectory in CesiumJS.

    The trajectory is written in Earth's GCRF, CZML's ``INERTIAL`` frame,
    transformed with Orekit from the states' own frame. CesiumJS shows a
    point and a label moving along it, drawing the orbit as a path, between
    the first state and the last.

    Parameters
    ----------
    source : `~tellurion.PositionVelocityT`
        A series of states, with a frame and in time order. Sample often
        enough for the orbit to look smooth: every minute or so in low
        Earth orbit.
    name : str, optional
        The label, and the name in Cesium's info box. Default ``"orbit"``.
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
        HTML shown in Cesium's info box.
    use_velocity : bool, default False
        Write the velocities too, and interpolate with Hermite polynomials
        through position and velocity rather than Lagrange through
        position alone. Smoother between coarse samples, at twice the size.
    assume_frame : `~tellurion.FrameDescriptor`, optional
        The frame of states that have none.

    Returns
    -------
    Packets
        A list of `czml3.Packet`, to pass to `czml_document`.

    Warns
    -----
    UserWarning
        When samples are more than 1/20 of the osculating period apart.
    """
    if not isinstance(source, PositionVelocityT):
        raise TypeError(
            f"expected a PositionVelocityT series, not {type(source).__name__}; "
            "for a propagation result, pass result.pvt()"
        )
    states = source
    if states.isscalar:
        raise ValueError(
            "a single state has no trajectory to show; propagate to a "
            "sequence of times with tell.propagate"
        )
    if states.frame is None:
        if assume_frame is None:
            raise ValueError(
                "the states have no frame: set states.frame or pass assume_frame="
            )
        states = states.copy()
        states.frame = assume_frame
    if len(states) < 2:
        raise ValueError("a trajectory needs at least two states")
    start, end = states.time[0], states.time[-1]
    # SI seconds from the epoch as written, which moves out of a leap
    # second: counted in TAI, since a difference of TDB times is in TDB
    # seconds; to the nanosecond, so that whole seconds come out whole
    epoch = _iso(start)
    elapsed = states.time.tai - Time(epoch[:-1], scale="utc").tai
    seconds = np.round(elapsed.to_value(u.s), 9)
    if np.any(np.diff(seconds) <= 0):
        raise ValueError("the states must be in increasing time order")

    period = _period(states)
    if period is not None and np.max(np.diff(seconds)) > COARSEST_STEP * period:
        warnings.warn(
            f"states are up to {np.max(np.diff(seconds)) / 60:.1f} min apart, more "
            f"than 1/20 of the {period / 60:.1f} min period; Cesium's interpolation "
            "will cut the corners of the orbit",
            UserWarning,
            stacklevel=2,
        )

    gcrf = states if states.frame == GCRF else tell.transform_state(states, GCRF)
    xyz = gcrf.position_vector.to_value(u.m)
    if use_velocity:
        vxyz = gcrf.velocity_vector.to_value(u.m / u.s)
        samples = np.column_stack([seconds, xyz, vxyz])
        coordinates = {"cartesianVelocity": samples.ravel().tolist()}
        algorithm = czml3.enums.InterpolationAlgorithms.HERMITE
    else:
        samples = np.column_stack([seconds, xyz])
        coordinates = {"cartesian": samples.ravel().tolist()}
        algorithm = czml3.enums.InterpolationAlgorithms.LAGRANGE

    if name is None:
        name = "orbit"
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
            referenceFrame=czml3.enums.ReferenceFrames.INERTIAL,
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
    return Packets([packet], start, end, period)


def _period(states):
    """The osculating period at the first state, in seconds, or None."""
    try:
        period = tell.elementval(states[0], "period").to_value(u.s)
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
