"""How a station's azimuth, elevation and range locate a satellite.

Each measurement alone puts the satellite on a surface: azimuth on a
vertical half-plane, elevation on a cone around the station's zenith,
range on a sphere around the station. Two together give a line, and all
three a point. These functions compute that geometry, and draw it on a
CesiumJS globe with `tellurion.viz`.
"""

from typing import NamedTuple

import astropy.coordinates as coord
import astropy.units as u
import numpy as np
from astropy.time import Time

#: The surfaces, in drawing order, and their colors
SURFACES = {"azimuth": "#1f77b4", "elevation": "#2ca02c", "range": "#ff7f0e"}


class StationAxes(NamedTuple):
    """A station's position and local axes in the Earth-fixed frame, ITRF."""

    #: The station's position, in meters
    position: u.Quantity
    #: Unit vector toward the east, along the horizon
    east: np.ndarray
    #: Unit vector toward the north, along the horizon
    north: np.ndarray
    #: Unit vector up, perpendicular to the Earth's ellipsoid
    up: np.ndarray
    #: The station's geodetic latitude
    latitude: coord.Angle
    #: The station's longitude
    longitude: coord.Angle
    #: The station, whose frame, ``station.frame``, has these axes
    station: object


def station_axes(station):
    r"""A station's position and its east, north and up axes.

    A station measures azimuth and elevation in its local frame: east and
    north along the horizon, and up perpendicular to the Earth's ellipsoid,
    which isn't quite away from the Earth's center. This is the frame
    ``station.frame`` describes, which Tellurion's observations use; here
    are its axes in the Earth-fixed frame. At geodetic latitude
    :math:`\phi` and longitude :math:`\lambda`, in the Earth-fixed frame,

    .. math::

        \hat e = (-\sin\lambda, \cos\lambda, 0), \quad
        \hat n = (-\sin\phi\cos\lambda, -\sin\phi\sin\lambda, \cos\phi), \quad
        \hat u = (\cos\phi\cos\lambda, \cos\phi\sin\lambda, \sin\phi).

    The ellipsoid matters twice: it places a station given by latitude,
    longitude and altitude, and it defines up. Here the station is placed
    on the default Earth model, IERS 2010, as ``station.frame`` places it
    (``station.frame_on`` gives another), with an altitude read as height
    above the geoid unless the station was made with
    ``height="ellipsoidal"``; see the user guide's sections on the Earth
    model and station height.

    Parameters
    ----------
    station : `~tellurion.Station`

    Returns
    -------
    StationAxes
        The station's ``position`` in the Earth-fixed ITRF, in meters, the
        unit vectors ``east``, ``north`` and ``up`` in that frame, and its
        geodetic ``latitude`` and ``longitude``.

    Examples
    --------
    >>> import astropy.units as u
    >>> import tellurion as tell
    >>> import tellurion.teach as teach
    >>> kokee = tell.Station(tell.lla(22.13 * u.deg, -159.67 * u.deg, 1170 * u.m))
    >>> axes = teach.station_axes(kokee)
    """
    # Starts the JVM
    from tellurion.ork.frame import resolve_orekit_frame  # noqa: PLC0415

    # The station's frame, as Tellurion's observations resolve it: Orekit's
    # topocentric frame, whose axes the formulas above give
    topocentric = resolve_orekit_frame(station.frame)
    point = topocentric.getPoint()
    xyz = topocentric.getParentShape().transform(point)

    def array(vector):
        return np.array([vector.getX(), vector.getY(), vector.getZ()])

    return StationAxes(
        position=array(xyz) * u.m,
        east=array(topocentric.getEast()),
        north=array(topocentric.getNorth()),
        up=array(topocentric.getZenith()),
        latitude=coord.Angle(point.getLatitude() * u.rad).to(u.deg),
        longitude=coord.Angle(point.getLongitude() * u.rad).to(u.deg),
        station=station,
    )


def look_direction(azimuth, elevation, axes):
    r"""The unit vector from a station toward an azimuth and elevation.

    Azimuth :math:`A` is measured clockwise from north, and elevation
    :math:`E` up from the horizon, so the direction is

    .. math::

        \hat d = \cos E \,(\sin A \,\hat e + \cos A \,\hat n) + \sin E \,\hat u.

    These are the spherical coordinates of the station's frame: a position
    in ``station.frame`` has ``azim``, ``elev`` and ``range`` as its
    spherical coordinates, and this direction is that of range 1.

    Parameters
    ----------
    azimuth, elevation : `~astropy.units.Quantity`
        Angles, scalars or arrays of the same shape.
    axes : StationAxes
        The station's axes, from `station_axes`.

    Returns
    -------
    numpy.ndarray
        Unit vectors in the Earth-fixed frame, with shape ``(3,)``, or the
        angles' shape followed by 3.
    """
    from tellurion.astro import quantity_utils as quant  # noqa: PLC0415
    from tellurion.core.posvel import PositionT  # noqa: PLC0415

    azimuth, elevation = np.broadcast_arrays(azimuth, elevation, subok=True)
    shape = azimuth.shape
    # East, north and up components: the station frame's Cartesian
    # coordinates at range 1, from its spherical ones
    local = PositionT(
        time=None,
        spherical=quant.make_quantity(
            {
                "azim": azimuth.ravel(),
                "elev": elevation.ravel(),
                "range": np.ones(azimuth.size) * u.m,
            },
            {"azim": "angle", "elev": "angle", "range": "length"},
            False,
        ),
        frame=axes.station.frame,
    )
    enu = local.position_vector.to_value(u.m).reshape(len(local), 3)
    directions = enu @ np.array([axes.east, axes.north, axes.up])
    return directions.reshape((*shape, 3))


def station_geometry(result, station, step=10 * u.s):
    """A station's measurements of a satellite through its passes.

    Parameters
    ----------
    result : `~tellurion.PropagationResult`
        A propagation in ephemeris mode that recorded the station's
        visibility: ``tell.propagate(..., events={"visibility": [station]},
        mode="ephemeris")``.
    station : `~tellurion.Station`
    step : `~astropy.units.Quantity`
        The time between measurements in each pass.

    Returns
    -------
    StationGeometry
        The measurements, and the points they give; its
        `~StationGeometry.show` draws them on a globe.

    Raises
    ------
    ValueError
        If the result has no trajectory or no visibility events for the
        station, or if no pass both starts and ends within it.
    """
    return StationGeometry(result, station, step)


class StationGeometry:
    """A station's azimuth, elevation and range of a satellite, and where
    they meet, through each pass; made by `station_geometry`.

    Attributes
    ----------
    station : `~tellurion.Station`
    axes : StationAxes
    passes : list of (`~astropy.time.Time`, `~astropy.time.Time`)
        Each pass's rise and set.
    times : `~astropy.time.Time`
        The measurement times, every ``step`` from each rise to its set.
    azimuth, elevation, range : `~astropy.units.Quantity`
        The measurements at those times.
    directions : numpy.ndarray
        The unit vectors toward each azimuth and elevation, in the
        Earth-fixed frame: where the azimuth half-plane meets the elevation
        cone.
    points : `~astropy.units.Quantity`
        The positions, in the Earth-fixed frame, that the three
        measurements give: where the range sphere meets the direction.
    """

    def __init__(self, result, station, step=10 * u.s):
        import tellurion as tell  # noqa: PLC0415

        trajectory = getattr(result, "trajectory", None)
        if trajectory is None:
            raise ValueError("propagate with mode='ephemeris', to look up any time")
        events = (getattr(result, "events", None) or {}).get("visibility", {})
        if station.name not in events:
            raise ValueError(
                f"the result has no visibility events for {station.name!r}:"
                " propagate with events={'visibility': [station]}"
            )
        table = events[station.name]
        kinds = np.asarray(table[f"{station.name} visibility"])
        times = table.time
        passes = []
        for k in np.flatnonzero(kinds == "ny"):
            later = np.flatnonzero((kinds == "yn") & (np.arange(len(kinds)) > k))
            if len(later):
                passes.append((times[k], times[later[0]]))
        if not passes:
            raise ValueError(
                f"no pass of {station.name!r} starts and ends in the result"
            )

        step = step.to_value(u.s)
        jd = []
        for rise, set_ in passes:
            length = (set_ - rise).to_value(u.s)
            jd.append(
                (rise + np.append(np.arange(0, length, step), length) * u.s).utc.jd
            )
        self.station = station
        self.passes = passes
        self.times = Time(np.concatenate(jd), format="jd", scale="utc")
        self._result = result
        seen = tell.state_to_observation(trajectory.at(self.times).states, station).obs
        self.azimuth, self.elevation, self.range = (
            seen[name] for name in ("azim", "elev", "range")
        )
        self.axes = station_axes(station)
        self.directions = look_direction(self.azimuth, self.elevation, self.axes)
        self.points = self.axes.position + self.directions * self.range.to(u.m)[:, None]

    def packets(self, shown=tuple(SURFACES)):
        """CZML packets for the surfaces named in ``shown``, and where they
        meet: azimuth and elevation give the direction, a line, and all
        three give the point.

        Each surface changes through the passes, and is shown only during
        them. Needs the ``viz`` extra (czml3).
        """
        unknown = set(shown) - set(SURFACES)
        if unknown:
            raise ValueError(
                f"unknown surfaces {sorted(unknown)}; choose from {list(SURFACES)}"
            )
        czml = _Czml(self)
        packets = [getattr(czml, name)() for name in SURFACES if name in shown]
        if {"azimuth", "elevation"} <= set(shown):
            packets.extend(czml.ray())
            if "range" in shown:
                packets.append(czml.fix())
        return packets

    def show(self, start=None, name=None):
        """Draw the orbit, the station and the surfaces on a globe, with
        tickboxes to show and hide each surface.

        The globe is in the Earth-fixed frame, where the station stays put.
        The tickboxes work only in a running notebook. Needs the ``viz``
        extra.

        Parameters
        ----------
        start : `~astropy.time.Time`, optional
            The time to start the clock at; by default, the first rise.
        name : str, optional
            The orbit's label.

        Returns
        -------
        StationGlobe
            Displays as the globe and the tickboxes; its ``viewer`` is the
            `~tellurion.viz.CesiumViewer`.
        """
        return StationGlobe(self, self.passes[0][0] if start is None else start, name)


class StationGlobe:
    """A globe with a station's surfaces and tickboxes; from
    `StationGeometry.show`.
    """

    def __init__(self, geometry, start, name):
        import ipywidgets as widgets  # noqa: PLC0415

        import tellurion.viz as viz  # noqa: PLC0415

        self.geometry = geometry
        self.orbit = viz.czml(
            geometry._result,
            name=name,
            stations=[geometry.station],
            frame="fixed",
            trail_time=10 * u.min,
            lead_time=10 * u.min,
        )
        self.boxes = {
            name: widgets.Checkbox(value=True, description=name) for name in SURFACES
        }
        for box in self.boxes.values():
            box.observe(self._update, names="value")
        self.viewer = viz.show(self.orbit, geometry.packets(), camera="fixed")
        self.viewer.goto(start)
        self.controls = widgets.HBox(list(self.boxes.values()))

    def _update(self, _=None):
        """Show the surfaces whose tickboxes are ticked, at the same time."""
        shown = [name for name, box in self.boxes.items() if box.value]
        now = self.viewer.current_time
        self.viewer.clear()
        self.viewer.add(self.orbit)
        if shown:
            self.viewer.add(self.geometry.packets(shown))
        self.viewer.goto(now)

    def _ipython_display_(self):
        from IPython.display import display  # noqa: PLC0415

        display(self.viewer)
        # The tickboxes, under the globe. A static page, which can't show a
        # widget, shows nothing in their place. The view is named by its
        # model id, which works with ipywidgets 7, as on Colab, and 8.
        view = {
            "version_major": 2,
            "version_minor": 0,
            "model_id": self.controls.model_id,
        }
        display(
            {
                "application/vnd.jupyter.widget-view+json": view,
                "text/plain": "",
                "text/html": "",
            },
            raw=True,
        )


class _Czml:
    """The CZML for a StationGeometry: sampled, translucent shapes."""

    def __init__(self, geometry):
        import czml3  # noqa: PLC0415

        from tellurion.viz.czml import _slug  # noqa: PLC0415

        self.czml3 = czml3
        self.g = geometry
        self.site = geometry.axes.position.to_value(u.m)
        self.station_id = _slug(geometry.station.name)
        rise = geometry.passes[0][0]
        self.epoch = rise.utc.isot + "Z"
        self.seconds = (geometry.times - rise).to_value(u.s)
        self.during = czml3.types.TimeIntervalCollection(
            values=[
                czml3.TimeInterval(start=up.utc.isot + "Z", end=down.utc.isot + "Z")
                for up, down in geometry.passes
            ]
        )
        ranges = geometry.range.to_value(u.m)
        self.size = 1.5 * ranges.max()
        self.heights = 1.5 * ranges * np.sin(geometry.elevation.to_value(u.rad))

    def samples(self, values):
        """[time, value, ...] or [time, x, y, z, ...], from one value or one
        row of values for each time.
        """
        values = np.asarray(values).reshape(len(self.seconds), -1)
        return np.column_stack([self.seconds, values]).ravel().tolist()

    def moving(self, xyz):
        """A position in the Earth-fixed frame, in meters, at each time."""
        return self.czml3.Position(
            referenceFrame=self.czml3.enums.ReferenceFrames.FIXED,
            epoch=self.epoch,
            cartesian=self.samples(xyz),
        )

    def translucent(self, color, alpha=70):
        c = self.czml3
        rgba = [int(color[k : k + 2], 16) for k in (1, 3, 5)]
        return c.Material(
            solidColor=c.SolidColorMaterial(color=c.Color(rgba=[*rgba, alpha]))
        )

    def azimuth(self):
        """The vertical half-plane toward each azimuth: a thin box standing
        on the station and turning with the azimuth.
        """
        c, axes, size = self.czml3, self.g.axes, self.size
        toward = look_direction(
            self.g.azimuth, np.zeros(len(self.seconds)) * u.deg, axes
        )
        rotations = [_quaternion(t, np.cross(axes.up, t), axes.up) for t in toward]
        for k in range(1, len(rotations)):
            # q and -q are one rotation: keep the nearer, to interpolate
            if rotations[k] @ rotations[k - 1] < 0:
                rotations[k] = -rotations[k]
        return c.Packet(
            id="azimuth",
            name="azimuth",
            availability=self.during,
            position=self.moving(self.site + toward * size / 2 + axes.up * size / 2),
            orientation=c.Orientation(
                epoch=self.epoch, unitQuaternion=self.samples(rotations)
            ),
            box=c.Box(
                dimensions=c.BoxDimensions(cartesian=[size, 1000.0, size]),
                material=self.translucent(SURFACES["azimuth"]),
            ),
        )

    def elevation(self):
        """The cone at each elevation: a cylinder with no bottom radius,
        standing on the station's vertical.
        """
        c, heights = self.czml3, self.heights
        radii = heights / np.tan(self.g.elevation.to_value(u.rad))
        return c.Packet(
            id="elevation",
            name="elevation",
            availability=self.during,
            position=self.moving(self.site + np.outer(heights / 2, self.g.axes.up)),
            cylinder=c.properties.Cylinder(
                length=c.types.NumberValue(
                    epoch=self.epoch, number=self.samples(heights)
                ),
                bottomRadius=0.0,
                topRadius=c.types.NumberValue(
                    epoch=self.epoch, number=self.samples(radii)
                ),
                slices=128,
                material=self.translucent(SURFACES["elevation"]),
            ),
        )

    def range(self):
        """The sphere of each range around the station: its half above the
        station's horizon, which CesiumJS takes as the ellipsoid's own up.
        """
        c = self.czml3
        radii = self.g.range.to_value(u.m)
        return c.Packet(
            id="range",
            name="range",
            availability=self.during,
            position=c.Position(
                referenceFrame=c.enums.ReferenceFrames.FIXED, cartesian=list(self.site)
            ),
            ellipsoid=c.Ellipsoid(
                radii=c.properties.EllipsoidRadii(
                    epoch=self.epoch,
                    cartesian=self.samples(np.column_stack([radii] * 3)),
                ),
                maximumCone=np.pi / 2,
                material=self.translucent(SURFACES["range"], 50),
            ),
        )

    def ray(self):
        """A line from the station through each point, twice as far."""
        c = self.czml3
        points = self.g.points.to_value(u.m)
        end = c.Packet(
            id="direction-end",
            availability=self.during,
            position=self.moving(2 * points - self.site),
        )
        line = c.Packet(
            id="direction",
            name="azimuth and elevation: a direction",
            availability=self.during,
            polyline=c.Polyline(
                positions=c.PositionList(
                    references=[f"{self.station_id}#position", "direction-end#position"]
                ),
                arcType=c.enums.ArcTypes.NONE,
                width=3,
                material=c.PolylineMaterial(
                    solidColor=c.SolidColorMaterial(
                        color=c.Color(rgba=[255, 255, 255, 255])
                    )
                ),
            ),
        )
        return [end, line]

    def fix(self):
        """The point that azimuth, elevation and range give, at each time."""
        c = self.czml3
        return c.Packet(
            id="fix",
            name="azimuth, elevation and range: a position",
            availability=self.during,
            position=self.moving(self.g.points.to_value(u.m)),
            point=c.Point(
                color=c.Color(rgba=[255, 255, 0, 255]),
                pixelSize=12,
                outlineColor=c.Color(rgba=[0, 0, 0, 255]),
                outlineWidth=2,
            ),
        )


def _quaternion(x, y, z):
    """The rotation from the Earth-fixed axes to the axes x, y, z, as
    CZML's unit quaternion [x, y, z, w].
    """
    m = np.column_stack([x, y, z])
    w = np.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    qx = np.copysign(
        np.sqrt(max(0.0, 1 + m[0, 0] - m[1, 1] - m[2, 2])) / 2, m[2, 1] - m[1, 2]
    )
    qy = np.copysign(
        np.sqrt(max(0.0, 1 - m[0, 0] + m[1, 1] - m[2, 2])) / 2, m[0, 2] - m[2, 0]
    )
    qz = np.copysign(
        np.sqrt(max(0.0, 1 - m[0, 0] - m[1, 1] + m[2, 2])) / 2, m[1, 0] - m[0, 1]
    )
    return np.array([qx, qy, qz, w])
