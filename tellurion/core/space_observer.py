"""An observer on a satellite whose orbit is known."""

import dataclasses

from tellurion.core.element import ElementSetT
from tellurion.core.force import ForceEnvironment
from tellurion.core.posvel import PositionVelocityT


@dataclasses.dataclass(frozen=True)
class SpaceObserver:
    """A satellite with a known orbit, which observes or relays to another.

    Use it in place of a `~tellurion.Station` in `Measurements` and `simulate`: a
    space telescope, for example, or a satellite that measures its range to
    another. As the ``second_station`` of ``fourway_range``, it is a relay, such as
    NASA's TDRS satellites.

    Parameters
    ----------
    state : `~tellurion.PositionVelocityT` or `~tellurion.ElementSetT`
        The observer's state at one time. Its orbit is propagated from there to
        the times of the measurements.
    name : str
        A name, which must differ from those of the other observers and stations.
    forceenv : `~tellurion.ForceEnvironment`, optional
        The forces on the observer, as for `tellurion.propagate`. The default is
        two-body motion. Point-mass bodies are not supported.

    See Also
    --------
    tellurion.Station : An observer on the ground.

    Notes
    -----
    The observer's orbit is taken as exact: `fit` doesn't change it, and its
    uncertainty isn't counted. If it comes from a fit, use ``fit.state`` and
    ``fit.forceenv``.

    It sees another satellite whenever the Earth isn't between them. For that, the
    Earth is a sphere with its equatorial radius.

    Examples
    --------
    >>> import astropy.units as u
    >>> import tellurion as tell
    >>> from tellurion import od
    >>> telescope = od.SpaceObserver(tell.sample_orbit("geo1"), "Telescope")
    >>> tracking = od.simulate(
    ...     tell.sample_orbit("leo2"),
    ...     telescope,
    ...     1 * u.hour,
    ...     step=10 * u.min,
    ...     sigma={"radec": 1 * u.arcsec},
    ... )
    >>> tracking.obs.dtype.names
    ('rtasc', 'decl')
    """

    state: PositionVelocityT | ElementSetT
    name: str
    forceenv: ForceEnvironment | None = None

    def __post_init__(self):
        if not isinstance(self.state, (PositionVelocityT, ElementSetT)):
            raise TypeError(
                "state must be a PositionVelocityT or an ElementSetT, such as "
                "tell.sample_orbit gives"
            )
        if self.state.time is None or not self.state.time.isscalar:
            raise ValueError("state must be at a single time")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a nonempty string, such as 'TDRS'")
        if self.forceenv is not None:
            if not isinstance(self.forceenv, ForceEnvironment):
                raise TypeError(
                    "forceenv must be a tell.ForceEnvironment, such as "
                    "tell.setgravity gives"
                )
            if self.forceenv.point_mass_bodies is not None:
                raise ValueError(
                    "point_mass_bodies are not supported; use a force environment "
                    "from tell.setgravity"
                )
