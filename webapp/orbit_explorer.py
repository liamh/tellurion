"""Tellurion orbit explorer: an experimental Streamlit app.

Run from the repository root with

    streamlit run webapp/orbit_explorer.py

Pick a sample orbit or enter elements, choose how to propagate it, and see
its ground track, altitude and states, with the Tellurion code that
produces them.
"""

import datetime as dt

import altair as alt
import astropy.units as u
import numpy as np
import pandas as pd
import streamlit as st

import tellurion as tell

st.set_page_config(page_title="Tellurion orbit explorer", page_icon="🛰️", layout="wide")

ELEMENT_FIELDS = ("altper", "altapo", "inc", "raan", "argper", "ma")
DRAG_MODELS = {"hp": "Harris-Priester", "dtm": "DTM2000", "msis": "NRLMSISE-00"}


# --- Inputs -----------------------------------------------------------------


def orbit_inputs():
    """Sidebar inputs for the orbit; return a hashable description of it."""
    st.sidebar.header("Orbit")
    source = st.sidebar.radio(
        "Define the orbit by", ["Sample orbit", "Elements"], horizontal=True
    )
    if source == "Sample orbit":
        names = list(tell.SAMPLE_ORBITS)
        name = st.sidebar.selectbox(
            "Sample",
            names,
            index=names.index("leo2"),
            format_func=lambda n: f"{n}: {tell.SAMPLE_ORBITS[n]}",
        )
        return ("sample", name)

    col1, col2 = st.sidebar.columns(2)
    altper = col1.number_input("Perigee altitude (km)", 100.0, 100_000.0, 410.0, 10.0)
    altapo = col2.number_input("Apogee altitude (km)", 100.0, 400_000.0, 420.0, 10.0)
    if altapo < altper:
        st.sidebar.error("Apogee must be at or above perigee.")
        st.stop()
    inc = col1.number_input("Inclination (°)", 0.0, 180.0, 51.6, 0.1)
    raan = col2.number_input("RAAN (°)", 0.0, 360.0, 0.0, 1.0)
    argper = col1.number_input("Argument of perigee (°)", 0.0, 360.0, 0.0, 1.0)
    ma = col2.number_input("Mean anomaly (°)", 0.0, 360.0, 0.0, 1.0)
    date = st.sidebar.date_input("Epoch date (UTC)", dt.date(2027, 1, 1))
    time = st.sidebar.time_input("Epoch time (UTC)", dt.time(0, 0), step=60)
    epoch = dt.datetime.combine(date, time).strftime("%Y-%m-%d %H:%M:%S")
    return ("elements", (altper, altapo, inc, raan, argper, ma), epoch)


def propagation_inputs():
    """Sidebar inputs for the propagation; return a hashable description."""
    st.sidebar.header("Propagation")
    propagator = st.sidebar.selectbox(
        "Propagator",
        ["numerical", "keplerian"],
        help="Keplerian is two-body motion; numerical integrates the forces "
        "chosen below.",
    )
    gravity = drag = None
    if propagator == "numerical":
        col1, col2 = st.sidebar.columns(2)
        degree = col1.number_input(
            "Gravity degree",
            0,
            70,
            2,
            help="2 with order 0 is J2, the Earth's oblateness.",
        )
        order = col2.number_input("Gravity order", 0, int(degree), 0)
        mass = st.sidebar.number_input("Mass (kg)", 1.0, 100_000.0, 100.0, 10.0)
        gravity = (int(degree), int(order), mass)
        if st.sidebar.checkbox("Atmospheric drag"):
            model = st.sidebar.selectbox(
                "Density model", list(DRAG_MODELS), format_func=DRAG_MODELS.get
            )
            col1, col2 = st.sidebar.columns(2)
            cd = col1.number_input("Drag coefficient", 0.1, 5.0, 2.2, 0.1)
            area = col2.number_input("Area (m²)", 0.01, 1000.0, 1.0, 0.1)
            drag = (model, cd, area)
    orbits = st.sidebar.slider("Duration (orbits)", 0.5, 30.0, 3.0, 0.5)
    step = st.sidebar.select_slider("Step (s)", [10, 30, 60, 120, 300, 600], value=60)
    return (propagator, gravity, drag, orbits, step)


# --- Computation ------------------------------------------------------------


def make_orbit(orbit):
    if orbit[0] == "sample":
        return tell.sample_orbit(orbit[1])
    _, values, epoch = orbit
    units = (u.km, u.km, u.deg, u.deg, u.deg, u.deg)
    elements = {
        f: v * un for f, v, un in zip(ELEMENT_FIELDS, values, units, strict=True)
    }
    return tell.kepler(elements, tell.abstime(epoch))


def make_forceenv(gravity, drag):
    if gravity is None:
        return None
    degree, order, mass = gravity
    env = tell.setgravity(degree, order, mass)
    if drag is not None:
        model, cd, area = drag
        env = tell.dragforce(env, model, dragcoef=cd, dragarea=area)
    return env


@st.cache_data(show_spinner="Propagating…", max_entries=32)
def propagate(orbit, propagation):
    """Propagate and return plain data (cached on the inputs)."""
    propagator, gravity, drag, orbits, step = propagation
    initial = make_orbit(orbit)
    elements = initial.elements
    summary = {
        f: elements[f] for f in ("sma", "ecc", "inc", "altper", "altapo", "period")
    }
    summary = {k: (v.value, str(v.unit)) for k, v in summary.items()}
    summary["epoch"] = initial.time.utc.iso

    duration = orbits * elements["period"].to_value(u.s)
    times = np.arange(0, duration + step / 2, step) * u.s
    result = tell.propagate(
        initial,
        times,
        propagator=propagator,
        forceenv=make_forceenv(gravity, drag),
        output="pvt",
    )
    states = result.pvt()
    track = tell.earth_fixed_to_geodetic(states)

    position = states.position_vector.to_value(u.km)
    velocity = states.velocity_vector.to_value(u.km / u.s)
    table = pd.DataFrame(
        {
            "time (UTC)": states.time.utc.isot,
            "elapsed (min)": (states.time - initial.time).to_value(u.min),
            "latitude (°)": track["latitude"].to_value(u.deg),
            "longitude (°)": track["longitude"].to_value(u.deg),
            "altitude (km)": track["altitude"].to_value(u.km),
            "x (km)": position[..., 0],
            "y (km)": position[..., 1],
            "z (km)": position[..., 2],
            "vx (km/s)": velocity[..., 0],
            "vy (km/s)": velocity[..., 1],
            "vz (km/s)": velocity[..., 2],
        }
    )
    status = {
        "termination": result.termination_reason,
        "unreached": len(result.unreached_times or []),
        "requested": len(times),
    }
    return summary, table, status


def code_for(orbit, propagation):
    """The Tellurion code that the current inputs correspond to."""
    propagator, gravity, drag, orbits, step = propagation
    lines = [
        "import astropy.units as u",
        "import numpy as np",
        "import tellurion as tell",
        "",
    ]
    if orbit[0] == "sample":
        lines.append(f'orbit = tell.sample_orbit("{orbit[1]}")')
    else:
        _, values, epoch = orbit
        units = ("u.km", "u.km", "u.deg", "u.deg", "u.deg", "u.deg")
        body = ",\n".join(
            f'        "{f}": {v:g} * {un}'
            for f, v, un in zip(ELEMENT_FIELDS, values, units, strict=True)
        )
        lines += [
            "orbit = tell.kepler(",
            "    {",
            body + ",",
            "    },",
            f'    tell.abstime("{epoch}"),',
            ")",
        ]
    lines += [
        "",
        'period = orbit.elements["period"].to_value(u.s)',
        f"times = np.arange(0, {orbits:g} * period + {step / 2:g}, {step}) * u.s",
    ]
    args = [f'propagator="{propagator}"']
    if gravity is not None:
        degree, order, mass = gravity
        env = f"tell.setgravity({degree}, {order}, {mass:g})"
        if drag is not None:
            model, cd, area = drag
            env = (
                f'tell.dragforce({env}, "{model}", dragcoef={cd:g}, dragarea={area:g})'
            )
        lines.append(f"forceenv = {env}")
        args.append("forceenv=forceenv")
    lines += [
        "result = tell.propagate(orbit, times, " + ", ".join(args) + ', output="pvt")',
        "track = tell.earth_fixed_to_geodetic(result.pvt())",
    ]
    return "\n".join(lines)


# --- Display ----------------------------------------------------------------


WORLD_URL = "https://cdn.jsdelivr.net/npm/vega-datasets@v1.29.0/data/world-110m.json"


def track_points(table):
    """Ground track points, with a segment number that changes at each
    crossing of the antimeridian, so the line isn't drawn across the map.
    """
    lon = table["longitude (°)"].to_numpy()
    segment = np.concatenate([[0], np.cumsum(np.abs(np.diff(lon)) > 180)])
    return pd.DataFrame(
        {
            "lon": lon,
            "lat": table["latitude (°)"].to_numpy(),
            "segment": segment,
            "order": np.arange(len(lon)),
            "elapsed": table["elapsed (min)"].round(1),
        }
    )


def ground_track_map(table):
    """One world, -180° to 180°, in an equirectangular projection."""
    points = track_points(table)
    land = alt.topo_feature(WORLD_URL, "countries")
    base = alt.Chart(alt.sphere()).mark_geoshape(fill="#eef3f8", stroke="#b8c4d0")
    grid = alt.Chart(alt.graticule(step=[30, 30])).mark_geoshape(
        stroke="#d5dde5", strokeWidth=0.5
    )
    countries = alt.Chart(land).mark_geoshape(
        fill="#d9d9d9", stroke="white", strokeWidth=0.4
    )
    track = (
        alt.Chart(points)
        .mark_line(color="#1f77b4", strokeWidth=2)
        .encode(
            longitude="lon:Q", latitude="lat:Q", detail="segment:N", order="order:Q"
        )
    )
    start = (
        alt.Chart(points.iloc[[0]])
        .mark_circle(color="#d62728", size=80, opacity=1)
        .encode(
            longitude="lon:Q",
            latitude="lat:Q",
            tooltip=[
                alt.Tooltip("lon:Q", title="Longitude (°)", format=".2f"),
                alt.Tooltip("lat:Q", title="Latitude (°)", format=".2f"),
            ],
        )
    )
    return (
        alt.layer(base, grid, countries, track, start)
        .project(type="equirectangular")
        .properties(height=420)
    )


def main():
    st.title("Tellurion orbit explorer")
    st.caption("An experiment: Tellurion propagates the orbit, Streamlit shows it.")

    orbit = orbit_inputs()
    propagation = propagation_inputs()
    try:
        summary, table, status = propagate(orbit, propagation)
    # Show Tellurion's message rather than a traceback
    except Exception as error:  # noqa: BLE001
        st.error(f"{type(error).__name__}: {error}")
        st.stop()

    cols = st.columns(6)
    cols[0].metric("Period", f"{summary['period'][0] / 60:.2f} min")
    cols[1].metric("Semimajor axis", f"{summary['sma'][0]:,.1f} km")
    cols[2].metric("Eccentricity", f"{summary['ecc'][0]:.4f}")
    cols[3].metric("Inclination", f"{summary['inc'][0]:.2f}°")
    cols[4].metric("Perigee altitude", f"{summary['altper'][0]:,.0f} km")
    cols[5].metric("Apogee altitude", f"{summary['altapo'][0]:,.0f} km")
    st.caption(f"Epoch {summary['epoch']} UTC")

    if status["termination"] not in (None, "completed"):
        st.warning(
            f"Propagation stopped early ({status['termination']}): "
            f"{status['unreached']} of {status['requested']} requested times "
            "were not reached."
        )

    track_tab, altitude_tab, table_tab, code_tab = st.tabs(
        ["Ground track", "Altitude", "States", "Code"]
    )
    with track_tab:
        st.altair_chart(ground_track_map(table))
        st.caption(
            "The red dot is the start. The track shifts west each orbit as "
            "the Earth turns beneath it."
        )
    with altitude_tab:
        st.line_chart(table, x="elapsed (min)", y="altitude (km)")
    with table_tab:
        st.dataframe(table, hide_index=True)
        st.download_button(
            "Download CSV",
            table.to_csv(index=False),
            file_name="tellurion_states.csv",
            mime="text/csv",
        )
    with code_tab:
        st.write("The Tellurion calls behind these results:")
        st.code(code_for(orbit, propagation), language="python")


main()
