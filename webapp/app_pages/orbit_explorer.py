"""Getting started: describe an orbit, propagate it, and see where it goes.

Follows the Quickstart tutorial.
"""

import astropy.units as u
import common
import numpy as np
import streamlit as st

import tellurion as tell

st.title("Orbit explorer")
st.markdown(
    "Describe an orbit, propagate it, and see where the spacecraft goes. "
    "Choose an orbit and how to propagate it in the sidebar."
)

orbit = common.orbit_inputs()
propagation = common.propagation_inputs()
summary, table, status = common.run_propagation(orbit, propagation)

common.element_metrics(summary)
common.termination_warning(status)

track_tab, altitude_tab, table_tab, code_tab = st.tabs(
    ["Ground track", "Altitude", "States", "Code"]
)
with track_tab:
    st.altair_chart(common.ground_track_map(table))
    period = summary["period"][0] * u.s
    shift = (360 * u.deg * (period / common.SIDEREAL_DAY)).decompose()
    st.caption(
        f"The red dot is the start. In one orbit ({period.to_value(u.min):.1f} min) "
        f"the Earth turns {shift.to_value(u.deg):.1f}° beneath the spacecraft, so "
        "each orbit's track lies about that far west of the one before. The "
        "Earth's oblateness (J2) changes this slightly, by turning the orbit's "
        "plane."
    )
with altitude_tab:
    st.line_chart(table, x="elapsed (min)", y="altitude (km)")
    st.caption(
        "Altitude is measured above the Earth's ellipsoid, which is flattened at "
        "the poles, so even a circular orbit's altitude varies a little."
    )
with table_tab:
    common.states_table(table)
with code_tab:
    st.write("The Tellurion calls behind these results:")
    st.code(common.code_for(orbit, propagation), language="python")

st.header("Check: Kepler's third law")
st.markdown(
    r"The period follows from the semimajor axis $a$ and the Earth's "
    r"gravitational parameter $\mu$:"
)
st.latex(r"T = 2\pi\sqrt{\frac{a^3}{\mu}}")
sma = summary["sma"][0] * u.km
kepler_period = (2 * np.pi * np.sqrt(sma**3 / tell.DEFAULT_EARTH_MU)).to(u.min)
common.show_check(
    "Period",
    summary["period"][0] / 60,
    kepler_period.to_value(u.min),
    rtol=1e-7,
    unit="min",
)

st.header("Things to try")
st.markdown(
    """
- **Inclination:** choose *Elements* and set the inclination to 0°. The track
  stays within a fraction of a degree of the equator. (Not exactly on it: the
  elements are given in the EME2000 frame, whose equator is the Earth's in the
  year 2000, and precession has tilted the equator slightly since.) At 51.6°
  the track reaches about 51.6° north and south; at 98° (a retrograde orbit)
  it reaches about 82°, since 180° - 98° = 82°.
- **Size:** raise the apogee and watch the period grow as $a^{3/2}$; the check
  above still agrees.
- **Repeating tracks:** the sample *gps1* goes around twice per sidereal day,
  so its track nearly repeats after two orbits. *geo1* turns with the Earth,
  so its track stays near one point.
- **Drag:** choose *leo3*, turn on atmospheric drag, and propagate 30 orbits.
  The altitude falls as the atmosphere slows the spacecraft.
"""
)

common.tutorial_links("quickstart", "Quickstart")
