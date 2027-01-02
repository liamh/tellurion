"""The orbit selector: any number of orbits, each given in one of several ways."""

import dataclasses
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import astropy.units as u
import pandas as pd
import streamlit as st

import tellurion as tell
from tellurion.core import _credentials

from .collection import TELLURION_LOCK, FormError, collection, on_own_computer

__all__ = ["SOURCES", "TABLES", "Orbit", "Satellite", "orbit_selector"]

#: The ways to give an orbit, as the caller names them and as the user sees them.
SOURCES = {
    "elements": "Elements",
    "state": "State",
    "file": "File",
    "provider": "Provider",
    "sample": "Sample",
}

#: The tables of results, as the caller names them and as the user sees them.
TABLES = {
    "keplerian": "Keplerian",
    "equinoctial": "Equinoctial",
    "circular": "Circular",
    "mean": "Mean (TLE)",
    "state": "State",
}

# Tellurion propagates in this frame by default, and takes only states in it
EME2000 = tell.FrameDescriptor("Earth", "EME2000")
FRAMES = {
    "EME2000": EME2000,
    "GCRF": tell.FrameDescriptor("Earth", "GCRF"),
    "TEME": tell.FrameDescriptor("Earth", "TEME"),
    "ITRF (Earth-fixed)": tell.FrameDescriptor("Earth", "ITRF", kind="body-fixed"),
}


@dataclasses.dataclass(frozen=True)
class Satellite:
    """Properties of the satellite that forces depend on; None where not given."""

    mass: u.Quantity | None = None
    area: u.Quantity | None = None
    drag_coefficient: float | None = None


@dataclasses.dataclass(frozen=True, eq=False)
class Orbit:
    """An orbit made with `orbit_selector`.

    Attributes
    ----------
    name : str
        The user's name for it.
    given : ElementSetT, PositionVelocityT or MeanElementSetT
        The orbit as it was given, for `tellurion.propagate`. A TLE is a
        `~tellurion.MeanElementSetT`, which propagates with SGP4.
    state : PositionVelocityT
        Its osculating state at its epoch, in EME2000. Start from this one
        to propagate an orbit from a TLE with another propagator.
    satellite : Satellite
        The satellite's properties.
    source : str
        Where it came from, in a few words.
    code : str
        An expression that makes ``given``, for showing to the user. It uses
        the names ``tell`` and ``u``.
    inputs : dict
        What was entered in the form, for editing it.
    """

    name: str
    given: Any
    state: tell.PositionVelocityT
    satellite: Satellite = Satellite()
    source: str = ""
    code: str = ""
    inputs: dict = dataclasses.field(default_factory=dict, repr=False)


def orbit_selector(
    key: str = "orbits",
    *,
    limit: int | None = None,
    sources: Sequence[str] = tuple(SOURCES),
    satellite: bool = True,
    tables: Sequence[str] = ("keplerian", "state"),
    choose_tables: bool = True,
    default: Sequence[str] = (),
) -> list[Orbit]:
    """Let the user make orbits, show them, and return them.

    Parameters
    ----------
    key : str, optional
        Tells this selector from others in the app. Pages that use the same
        key share their orbits.
    limit : int, optional
        The most orbits the user may have. By default, any number.
    sources : sequence of str, optional
        The ways the user may give an orbit, from `SOURCES`. All by default.
    satellite : bool, optional
        Whether to offer the satellite's mass, area and drag coefficient.
    tables : sequence of str, optional
        The tables to show below the orbits at first, from `TABLES`: elements
        of each type, the mean elements of orbits from TLEs, and the position
        and velocity. Empty for none.
    choose_tables : bool, optional
        Whether the user can show and hide tables, including those not in
        ``tables``. By default, yes.
    default : sequence of str, optional
        Names of sample orbits (`tellurion.SAMPLE_ORBITS`) to start with.

    Returns
    -------
    list of Orbit
        The orbits, in the order they were added. A list even if ``limit`` is 1.
    """
    _check_names("sources", sources, SOURCES)
    _check_names("tables", tables, TABLES)
    if not sources:
        raise ValueError("sources must have at least one source")

    def form(fields, orbit):
        return _orbit_form(fields, orbit, sources, satellite)

    def start():
        with TELLURION_LOCK:
            return [
                dataclasses.replace(
                    _from_sample(name),
                    name=name,
                    inputs={"name": name, "source": "sample", "sample": name},
                )
                for name in default
            ]

    orbits = collection(
        key, "orbit", form, default=start, limit=limit, summary=_summary
    )
    if orbits and choose_tables:
        chosen = st.pills(
            "Show",
            list(TABLES),
            selection_mode="multi",
            default=list(tables),
            format_func=TABLES.get,
            # A new widget if the caller's choice changes, to start from that
            key=".".join((key, "tables", *tables)),
        )
        tables = [table for table in TABLES if table in chosen]
    if orbits and tables:
        show_orbits(orbits, tables)
    return orbits


def _check_names(argument, names, known):
    unknown = [name for name in names if name not in known]
    if isinstance(names, str) or unknown:
        raise ValueError(
            f"{argument} must be a sequence of names from {list(known)}, not {names!r}"
        )


def _summary(orbit):
    parts = [orbit.source]
    satellite = orbit.satellite
    if satellite.mass is not None:
        parts.append(f"{satellite.mass:g}")
    if satellite.area is not None:
        parts.append(f"{satellite.area.to_value(u.m**2):g} m²")
    if satellite.drag_coefficient is not None:
        parts.append(f"drag coefficient {satellite.drag_coefficient:g}")
    return " · ".join(parts)


# --- The form ---------------------------------------------------------------


def _orbit_form(fields, orbit, sources, satellite):
    # An uploaded file or a fetched orbit is kept when its name or satellite is
    # edited, rather than asked for again
    fixed = orbit is not None and orbit.inputs["source"] in ("file", "provider")
    if fixed:
        st.caption(f"{orbit.source}. To change where it comes from, add a new orbit.")
        fields.inputs["source"] = orbit.inputs["source"]

        def make():
            return orbit
    else:
        source = fields.switch(
            "source", "Give the orbit as", sources, format_func=SOURCES.get
        )
        make = _SOURCE_FORMS[source](fields)
    properties = _satellite_form(fields) if satellite else Satellite
    return lambda: dataclasses.replace(make(), satellite=properties())


def _satellite_form(fields):
    with st.expander("Satellite (optional)"):
        columns = st.columns(3)
        options = {"min_value": 0.0, "placeholder": "Not set", "format": "%.10g"}
        mass = fields.number("mass", "Mass (kg)", None, where=columns[0], **options)
        area = fields.number(
            "area",
            "Area (m²)",
            None,
            where=columns[1],
            help="The cross-sectional area that drag acts on.",
            **options,
        )
        coefficient = fields.number(
            "cd", "Drag coefficient", None, where=columns[2], **options
        )

    def make():
        for value, label in (
            (mass, "mass"),
            (area, "area"),
            (coefficient, "drag coefficient"),
        ):
            if value == 0:
                raise FormError(f"The {label} must be more than 0, or left empty.")
        return Satellite(
            None if mass is None else mass * u.kg,
            None if area is None else area * u.m**2,
            coefficient,
        )

    return make


def _epoch(fields):
    return fields.text(
        "epoch",
        "Epoch (UTC)",
        "2027-01-01 00:00:00",
        help="The date and time of the orbit, such as 2027-01-01 12:30:00.5",
    )


def _time(text):
    try:
        return tell.abstime(text.strip())
    except ValueError:
        raise FormError(
            f"Can't read the time {text!r}. Write it like 2027-01-01 12:30:00."
        ) from None


# --- Elements ---

_KM = (u.km, "u.km", "km", {"step": 10.0})
_DEG = (u.deg, "u.deg", "°", {"step": 1.0})
_ONE = (u.dimensionless_unscaled, None, "", {"step": 0.001})
_MINUTES = (u.min, "u.min", "min", {"step": 1.0})
_REV_PER_DAY = (
    tell.rev / u.day,
    "tell.rev / u.day",
    "rev/day",
    {"step": 0.1},
)

# Field: label, unit, default
_ELEMENTS = {
    "sma": ("Semimajor axis", _KM, 7000.0),
    "ecc": ("Eccentricity", _ONE, 0.001),
    "altper": ("Perigee altitude", _KM, 500.0),
    "altapo": ("Apogee altitude", _KM, 500.0),
    "radper": ("Perigee radius", _KM, 7000.0),
    "radapo": ("Apogee radius", _KM, 7000.0),
    "period": ("Period", _MINUTES, 95.0),
    "memo": ("Mean motion", _REV_PER_DAY, 15.0),
    "inc": ("Inclination", _DEG, 51.6),
    "raan": ("RAAN", _DEG, 0.0),
    "argper": ("Argument of perigee", _DEG, 0.0),
    "ma": ("Mean anomaly", _DEG, 0.0),
    "ta": ("True anomaly", _DEG, 0.0),
    "ex": ("Eccentricity, ex", _ONE, 0.0),
    "ey": ("Eccentricity, ey", _ONE, 0.0),
    "hx": ("Inclination, hx", _ONE, 0.0),
    "hy": ("Inclination, hy", _ONE, 0.0),
    "ml": ("Mean longitude", _DEG, 0.0),
    "tl": ("True longitude", _DEG, 0.0),
    "cex": ("Eccentricity, ex", _ONE, 0.0),
    "cey": ("Eccentricity, ey", _ONE, 0.0),
    "mla": ("Mean argument of latitude", _DEG, 0.0),
    "tla": ("True argument of latitude", _DEG, 0.0),
}

_SHAPES = {
    "Perigee and apogee altitude": ("altper", "altapo"),
    "Semimajor axis and eccentricity": ("sma", "ecc"),
    "Period and eccentricity": ("period", "ecc"),
    "Mean motion and eccentricity": ("memo", "ecc"),
    "Perigee and apogee radius": ("radper", "radapo"),
}

# Type: function, elements but the last, and the last as a mean and a true angle
_TYPES = {
    "keplerian": (tell.kepler, ("inc", "raan", "argper"), ("ma", "ta")),
    "equinoctial": (tell.equinoctial, ("sma", "ex", "ey", "hx", "hy"), ("ml", "tl")),
    "circular": (tell.circular, ("sma", "cex", "cey", "inc", "raan"), ("mla", "tla")),
}


def _label(name):
    label, (_, _, symbol, _), _ = _ELEMENTS[name]
    return f"{label} ({symbol})" if symbol else label


def _elements_form(fields):
    kind = fields.switch("kind", "Type", _TYPES, format_func=TABLES.get)
    function, names, angles = _TYPES[kind]
    if kind == "keplerian":
        names = (*_SHAPES[fields.choice("shape", "Size and shape by", _SHAPES)], *names)
    angle = fields.switch(
        "angle",
        "Place in the orbit by",
        ("mean", "true"),
        format_func=lambda which: _ELEMENTS[angles[which == "true"]][0],
    )
    names = (*names, angles[angle == "true"])
    columns = st.columns(2)
    values = {}
    for number, name in enumerate(names):
        _, (*_, options), default = _ELEMENTS[name]
        values[name] = fields.number(
            name, _label(name), default, where=columns[number % 2], **options
        )
    epoch = _epoch(fields)

    def make():
        time = _time(epoch)
        given = function({n: v * _ELEMENTS[n][1][0] for n, v in values.items()}, time)
        lines = []
        for name, value in values.items():
            unit = _ELEMENTS[name][1][1]
            lines.append(
                f'        "{name}": {value!r}{f" * {unit}" if unit else ""},\n'
            )
        return Orbit(
            name="",
            given=given,
            state=given.pvt(),
            source=f"{TABLES[kind]} elements",
            code=f"tell.{kind.removesuffix('ian')}(\n    {{\n{''.join(lines)}    }},\n"
            f'    tell.abstime("{time.utc.isot}"),\n)',
        )

    return make


# --- State ---

_STATE = {"x": 7000.0, "y": 0.0, "z": 0.0, "vx": 0.0, "vy": 7.5, "vz": 0.0}


def _state_form(fields):
    frame = fields.choice("frame", "Frame", FRAMES)
    columns = st.columns(3)
    values = []
    for number, (name, default) in enumerate(_STATE.items()):
        speed = name.startswith("v")
        values.append(
            fields.number(
                name,
                f"{name} ({'km/s' if speed else 'km'})",
                default,
                where=columns[number % 3],
                step=0.1 if speed else 10.0,
            )
        )
    epoch = _epoch(fields)

    def make():
        if not any(values[:3]):
            raise FormError("The position can't be at the Earth's center.")
        time = _time(epoch)
        descriptor = FRAMES[frame]
        given = tell.pvtcart(values, time, frame=descriptor)
        code = (
            f'tell.pvtcart(\n    {values!r},\n    tell.abstime("{time.utc.isot}"),\n'
            f"    frame={_frame_code(descriptor)},\n)"
        )
        return _from_state(given, f"State in {descriptor.axes}", code)

    return make


def _frame_code(frame):
    kind = "" if frame.kind == "inertial" else f', kind="{frame.kind.value}"'
    return f'tell.FrameDescriptor("{frame.origin}", "{frame.axes}"{kind})'


def _from_state(given, source, code):
    """An orbit from a state in any Earth frame, converted to EME2000."""
    if given.frame is None or given.frame.origin != "Earth":
        origin = "an unknown place" if given.frame is None else given.frame.origin
        raise FormError(
            f"These states are relative to {origin}. An orbit needs states "
            "relative to the Earth's center."
        )
    if given.frame != EME2000:
        given = given.transform_to(EME2000)
        code += f".transform_to({_frame_code(EME2000)})"
    given.kepler()  # raises now, rather than in a table, if it isn't an orbit
    return Orbit(name="", given=given, state=given, source=source, code=code)


# --- File ---


def _file_form(fields):
    upload = st.file_uploader(
        "TLE or CCSDS OEM file",
        type=["tle", "txt", "oem", "xml"],
        key=fields.key("file"),
    )
    pasted = st.text_area(
        "Or paste a TLE",
        key=fields.key("tle"),
        height=100,
        disabled=upload is not None,
        placeholder="The two lines, with or without a name line above them",
    )
    if upload is None:
        if not pasted.strip():
            return _missing("Choose a file, or paste a TLE.")
        return _tle_maker(fields, pasted, "pasted")
    content = upload.getvalue()
    if b"CCSDS_OEM_VERS" in content or b"<oem" in content:
        return _oem_maker(fields, content, upload.name)
    try:
        text = content.decode()
    except UnicodeDecodeError:
        return _missing(f"{upload.name} isn't a TLE or an OEM file.")
    return _tle_maker(fields, text, f"from {upload.name}")


def _missing(message):
    def make():
        raise FormError(message)

    return make


def _tle_maker(fields, text, source):
    text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    try:
        elset = tell.MeanElementSetT(tle=text)
    except (ValueError, TypeError) as error:
        return _missing(f"Can't read the TLE: {error}")
    code = f'tell.MeanElementSetT(tle="""{text}""")'
    if not elset.time.isscalar:
        index = _pick(fields, elset.time, last=True)
        elset = elset[index]
        code += f"[{index}]"
    name = elset.scdata.get("name") or f"object {elset.scdata['catid']}"
    return lambda: _from_tle(elset, f"TLE of {name}, {source}", code)


def _from_tle(elset, source, code):
    state = tell.propagate(elset, 0 * u.s).pvt()
    state = state if state.time.isscalar else state[0]
    return Orbit(name="", given=elset, state=state, source=source, code=code)


@st.cache_data(max_entries=8, show_spinner="Reading the file…")
def _read_oem(content):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "uploaded.oem"
        path.write_bytes(content)
        states = tell.oempvt(path)
    return states if isinstance(states, tuple) else (states,)


def _oem_maker(fields, content, filename):
    try:
        series = _read_oem(content)
    except Exception as error:  # noqa: BLE001 (whatever the oem package raises)
        return _missing(f"Can't read {filename}: {error}")
    code = f"tell.oempvt({filename!r})"
    if len(series) > 1:
        part = st.selectbox(
            "Frame",
            range(len(series)),
            format_func=lambda n: (
                f"{series[n].frame.origin}, {series[n].frame.axes}"
                f", from {series[n].time[0].utc.iso}"
            ),
            key=fields.key("part"),
        )
        code += f"[{part}]"
    else:
        part = 0
    states = series[part]
    index = _pick(fields, states.time)
    return lambda: _from_state(
        states[index], f"State {index + 1} of {filename}", f"{code}[{index}]"
    )


def _pick(fields, times, *, last=False):
    """The index of one of several epochs in a file."""
    number = st.number_input(
        f"Which of the {len(times)} epochs",
        1,
        len(times),
        len(times) if last else 1,
        key=fields.key("epoch number"),
    )
    st.caption(f"{times[number - 1].utc.iso} UTC")
    return number - 1


# --- Provider ---

_PROVIDERS = {"spacetrack": "Space-Track", "horizons": "JPL Horizons"}


def _provider_form(fields):
    provider = fields.switch(
        "provider", "Provider", _PROVIDERS, format_func=_PROVIDERS.get
    )
    return {"spacetrack": _spacetrack_form, "horizons": _horizons_form}[provider](
        fields
    )


def _spacetrack_form(fields):
    st.caption(
        "The latest TLE of a cataloged object, from "
        "[space-track.org](https://www.space-track.org)."
    )
    number = fields.number(
        "catalog number", "Catalog number", 25544, min_value=1, step=1, format="%d"
    )
    # Not through `fields`, so that the password isn't kept with the orbit
    # The account from the environment, or set by the app, if there is one
    try:
        account = _credentials.lookup("spacetrack")["identity"]
    except tell.CredentialsError:
        account = None
    if on_own_computer():
        # A password that is already set up is shown only as dots that stand for
        # it: as the field's value, it would be sent to the browser
        columns = st.columns(2)
        identity = columns[0].text_input(
            "Username or email", key=fields.key("identity"), placeholder=account
        )
        password = columns[1].text_input(
            "Password",
            type="password",
            key=fields.key("password"),
            placeholder="••••••••" if account else None,
        )
        st.caption(
            "An account is already set up. Leave both empty to use it, or enter "
            "another for this request only."
            if account
            else "What you enter is used for this request only. To be able to leave "
            "these empty, set SPACETRACK_IDENTITY and SPACETRACK_PASSWORD before "
            "starting the app."
        )
    else:
        identity = password = ""
        st.info(
            "This uses the app's own Space-Track account. It doesn't ask for "
            "yours, because it isn't running on your own computer."
            if account
            else "This app has no Space-Track account, and doesn't ask for yours, "
            "because it isn't running on your own computer. You can paste the TLE "
            "instead, under File."
        )

    def make():
        if bool(identity) != bool(password):
            raise FormError("Enter both the username and the password, or neither.")
        try:
            if identity:
                with tell.credentials(
                    "spacetrack", identity=identity, password=password
                ):
                    found = tell.spacetrack_latest(number)
            else:
                found = tell.spacetrack_latest(number)
        except tell.CredentialsError:
            raise FormError(
                "There is no Space-Track account to use. You can paste the TLE "
                "instead, under File."
            ) from None
        if number not in found:
            raise FormError(f"Space-Track has no elements for object {number}.")
        elset = found[number]
        name = elset.scdata.get("name") or f"object {number}"
        return _from_tle(
            elset,
            f"{name}, from Space-Track",
            f"tell.spacetrack_latest({number})[{number}]",
        )

    return make


def _horizons_form(fields):
    st.caption(
        "The state of a spacecraft, relative to the Earth, from "
        "[JPL Horizons](https://ssd.jpl.nasa.gov/horizons/)."
    )
    target = fields.text(
        "target",
        "Horizons ID",
        "-48",
        help="Spacecraft have negative numbers: -48 is the Hubble Space Telescope.",
    )
    epoch = _epoch(fields)

    def make():
        if not target.strip():
            raise FormError("Enter a Horizons ID.")
        start = _time(epoch)
        # Horizons gives a series; its first state is the one at the epoch
        start, stop = start.utc.isot, (start + 1 * u.min).utc.isot
        states = tell.horizons(
            target.strip(), start_time=start, stop_time=stop, step="1m"
        )
        name = getattr(states, "name", None) or target.strip()
        return _from_state(
            states[0],
            f"{name}, from JPL Horizons",
            f"tell.horizons(\n    {target.strip()!r},\n"
            f'    start_time="{start}",\n    stop_time="{stop}",\n    step="1m",\n)[0]',
        )

    return make


# --- Sample ---


def _sample_form(fields):
    name = fields.choice(
        "sample",
        "Sample orbit",
        tell.SAMPLE_ORBITS,
        format_func=lambda sample: f"{sample}: {tell.SAMPLE_ORBITS[sample]}",
    )
    return lambda: _from_sample(name)


def _from_sample(name):
    given = tell.sample_orbit(name)
    return Orbit(
        name="",
        given=given,
        state=given.pvt(),
        source=f"Sample orbit {name}",
        code=f'tell.sample_orbit("{name}")',
    )


_SOURCE_FORMS = {
    "elements": _elements_form,
    "state": _state_form,
    "file": _file_form,
    "provider": _provider_form,
    "sample": _sample_form,
}


# --- Results ----------------------------------------------------------------

_COLUMNS = {
    "keplerian": (
        *("sma", "ecc", "inc", "raan", "argper", "ma", "ta"),
        *("altper", "altapo", "period"),
    ),
    "equinoctial": ("sma", "ex", "ey", "hx", "hy", "ml"),
    "circular": ("sma", "cex", "cey", "inc", "raan", "mla"),
    "mean": ("sma", "ecc", "inc", "raan", "argper", "ma", "memo", "period"),
}


def orbit_table(orbits: Sequence[Orbit], table: str) -> pd.DataFrame:
    """The orbits' elements of one type, or their states, a row for each.

    The mean elements have rows only for the orbits from TLEs.

    Parameters
    ----------
    orbits : sequence of Orbit
        The orbits.
    table : str
        The table, from `TABLES`.
    """
    rows = []
    for orbit in orbits:
        if table == "mean" and not _is_mean(orbit):
            continue
        row = {"Orbit": orbit.name, "Epoch (UTC)": orbit.state.time.utc.iso}
        if table == "state":
            position = orbit.state.position_vector.to_value(u.km)
            velocity = orbit.state.velocity_vector.to_value(u.km / u.s)
            row |= {f"{name} (km)": x for name, x in zip("xyz", position, strict=True)}
            row |= {
                f"v{name} (km/s)": v for name, v in zip("xyz", velocity, strict=True)
            }
        else:
            if table == "mean":
                elements = orbit.given.els
            else:
                elements = getattr(orbit.state, _METHODS[table])().elements
            for name in _COLUMNS[table]:
                if name == "ta":
                    true = orbit.state.kepler(mean_time_element=False).elements
                    value = true["ta"]
                else:
                    value = elements[name]
                row[_label(name)] = u.Quantity(value).to_value(_ELEMENTS[name][1][0])
        rows.append(row)
    return pd.DataFrame(rows)


def _is_mean(orbit):
    return isinstance(orbit.given, tell.MeanElementSetT)


_HEADINGS = {
    "keplerian": "Keplerian elements",
    "equinoctial": "Equinoctial elements",
    "circular": "Circular elements",
    "mean": "Mean elements",
    "state": "Position and velocity",
}
_METHODS = {"keplerian": "kepler", "equinoctial": "equinoctial", "circular": "circular"}


def show_orbits(
    orbits: Sequence[Orbit], tables: Sequence[str] = ("keplerian", "state")
) -> None:
    """Show tables of the orbits, one below the other.

    Parameters
    ----------
    orbits : sequence of Orbit
        The orbits.
    tables : sequence of str, optional
        The tables to show, from `TABLES`.
    """
    for table in tables:
        with TELLURION_LOCK:
            frame = orbit_table(orbits, table)
        st.markdown(f"**{_HEADINGS[table]}**")
        if frame.empty:
            st.caption("Only orbits from TLEs have these, and there are none here.")
            continue
        digits = {
            column: st.column_config.NumberColumn(
                format="%.6f" if "(" not in column or "km/s" in column else "%.3f"
            )
            for column in frame.columns[2:]
        }
        st.dataframe(frame, hide_index=True, column_config=digits)
    notes = ["At each orbit's epoch, in EME2000."]
    if any(_is_mean(orbit) for orbit in orbits):
        if "mean" in tables:
            notes = [
                (
                    "At each orbit's epoch. The mean elements are the TLE's own, for "
                    "SGP4, in TEME. The other tables are in EME2000, and for a TLE "
                    "have the osculating values that SGP4 gives."
                )
            ]
        else:
            notes.append(
                "For a TLE, these are the osculating values that SGP4 gives, not "
                "the TLE's mean elements."
            )
    st.caption(" ".join(notes))
    for orbit in orbits:
        with TELLURION_LOCK:
            perigee = orbit.state.kepler().elements["altper"]
        if perigee < 0 * u.km:
            st.warning(
                f"{orbit.name} passes below the Earth's surface: its perigee "
                f"altitude is {perigee.to_value(u.km):,.0f} km."
            )
