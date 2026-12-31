"""Reference solutions of the goals in ``goals.toml`` (#142).

``python tools/assistant_eval/references.py`` prints each goal's answers, to
compare with the values recorded there. Don't show this file or ``goals.toml``
to the assistant being tested.
"""

import astropy.units as u
import numpy as np

import tellurion as tell

EPOCH = "2027-03-20T12:00:00"
EME2000 = tell.FrameDescriptor("Earth", "EME2000")
J2 = tell.setgravity(2, 0)


def orbit(altper, altapo, inc, raan=0, argper=0, ma=0):
    return tell.kepler(
        {
            "altper": altper * u.km,
            "altapo": altapo * u.km,
            "inc": inc * u.deg,
            "raan": raan * u.deg,
            "argper": argper * u.deg,
            "ma": ma * u.deg,
        },
        tell.abstime(EPOCH),
    )


def run(start, times, forceenv=J2, **kwargs):
    return tell.propagate(
        start, times, propagator="numerical", forceenv=forceenv, output="pvt", **kwargs
    )


def ground_track():
    final = run(orbit(412, 422, 51.6, 40, 30, 10), 1 * u.day).final_state
    point = tell.earth_fixed_to_geodetic(final)
    return {
        "latitude": point["latitude"].to_value(u.deg),
        "longitude": point["longitude"].to_value(u.deg),
    }


def reentry():
    forces = tell.dragforce(
        tell.setgravity(2, 0, mass=300 * u.kg), "hp", dragcoef=2.2, dragarea=3 * u.m**2
    )
    result = run(orbit(240, 270, 45), 60 * u.day, forces)
    if result.termination_reason != "altitude":
        raise RuntimeError("the orbit outlasted the run")
    span = result.final_state.time - tell.abstime(EPOCH)
    return {"days": span.to_value(u.day)}


def look_angles():
    state = tell.pvtcart(
        [-4400, -4100, 3250, 5.6, -4.9, 1.4], tell.abstime(EPOCH), frame=EME2000
    )
    station = tell.Station(tell.lla(26 * u.deg, -132 * u.deg, 10 * u.m), "site")
    obs = tell.state_to_observation(state, station).obs[0]
    return {
        "azimuth": obs["azim"].to_value(u.deg),
        "elevation": obs["elev"].to_value(u.deg),
        "range": obs["range"].to_value(u.km),
    }


def transfer():
    start = tell.abstime(EPOCH)
    p1 = tell.pvtcart([7200, 0, 0] * u.km, start, frame=EME2000)
    p2 = tell.pvtcart([-3000, 9000, 2000] * u.km, start + 50 * u.min, frame=EME2000)
    leave, arrive = tell.lambert(p1, p2)
    return {
        "departure_speed": np.linalg.norm(leave.velocity_vector).to_value(u.km / u.s),
        "arrival_speed": np.linalg.norm(arrive.velocity_vector).to_value(u.km / u.s),
    }


def passes():
    station = tell.Station(
        tell.lla(40.0 * u.deg, -105.3 * u.deg, 1650 * u.m),
        "Boulder",
        minimum_elevation=10 * u.deg,
    )
    result = run(
        orbit(550, 550, 60, 100),
        np.linspace(0, 1, 1441) * u.day,
        events={"visibility": [station]},
    )
    seen = result.events["visibility"]["Boulder"]
    labels = np.array(seen.aux["Boulder visibility"])
    rises = seen.time[labels == "ny"]
    return {
        "passes": len(rises),
        "first_rise": (rises[0] - tell.abstime(EPOCH)).to_value(u.min),
    }


def eclipse():
    result = run(
        orbit(600, 600, 28.5),
        np.arange(0, 201) * u.min,
        events={"eclipse": [True, False]},
    )
    shadow = result.events["sun transition"]
    minutes = (shadow.time - tell.abstime(EPOCH)).to_value(u.min)
    labels = list(shadow.aux["eclipse"])
    entry = next(i for i, label in enumerate(labels) if label.endswith("u"))
    return {"entry": minutes[entry], "duration": minutes[entry + 1] - minutes[entry]}


def tle():
    lines = [
        "1 41335U 16011A   26075.29441245  .00000119  00000-0  67121-4 0  9998",
        "2 41335  98.6216 143.9843 0001241  96.1282 264.0040 14.26736471524815",
    ]
    epoch = tell.abstime("2026-01-01") + (75.29441245 - 1) * u.day
    satellite = tell.MeanElementSetT(
        els={}, time=epoch, tle=lines, model="SGP4", scdata={}
    )
    when = tell.abstime("2026-03-17T00:00:00")
    state = tell.propagate(satellite, when, output="pvt").final_state
    point = tell.earth_fixed_to_geodetic(state)
    return {
        "latitude": point["latitude"].to_value(u.deg),
        "longitude": point["longitude"].to_value(u.deg),
    }


def node_drift():
    states = run(orbit(700, 700, 98.2), [0, 10] * u.day).pvt()
    raan = states.kepler().elements["raan"].to_value(u.deg)
    return {"drift": ((raan[-1] - raan[0] + 180) % 360 - 180) / 10}


def formation():
    start = tell.abstime(EPOCH)
    chief = tell.pvtcart([4500, 5200, 1000, -4.0, 2.5, 6.0], start, frame=EME2000)
    deputy = tell.pvtcart([4503, 5198, 1004, -4.001, 2.502, 6.0], start, frame=EME2000)
    radial, along, cross = tell.lvlh(deputy, chief).position_vector.to_value(u.km)
    return {"radial": radial, "along": along, "cross": cross}


def elements():
    start = tell.kepler(
        {
            "altper": 500 * u.km,
            "period": 8 * u.hour,
            "inc": 63.4 * u.deg,
            "raan": 0 * u.deg,
            "argper": 270 * u.deg,
            "ta": 90 * u.deg,
        },
        tell.abstime(EPOCH),
    )
    return {
        "eccentricity": float(start.elements["ecc"]),
        "apogee_altitude": start.elements["altapo"].to_value(u.km),
        "speed": np.linalg.norm(start.pvt().velocity_vector).to_value(u.km / u.s),
    }


def earth_fixed():
    state = tell.pvtcart(
        [-2436.45, -2436.45, 6891.037, 5.088, -5.088, 0.0],
        tell.abstime(EPOCH),
        frame=EME2000,
    )
    itrf = tell.FrameDescriptor("Earth", "ITRF", tell.FrameKind.BODY_FIXED)
    fixed = state.transform_to(itrf)
    x, y, z = fixed.position_vector.to_value(u.km)
    point = tell.earth_fixed_to_geodetic(state)
    return {"x": x, "y": y, "z": z, "altitude": point["altitude"].to_value(u.km)}


def velocity_error():
    start = orbit(500, 520, 97.4, 20).pvt()
    speed = np.linalg.norm(start.velocity_vector)
    along = start.velocity_vector / speed
    nudged = tell.pvtcart(
        (start.position_vector, start.velocity_vector + along * 1 * u.cm / u.s),
        start.time,
        frame=start.frame,
    )
    ends = [run(state, 1 * u.day).final_state for state in (start, nudged)]
    miss = ends[1].position_vector - ends[0].position_vector
    return {"miss": np.linalg.norm(miss).to_value(u.km)}


GOALS = [
    ground_track,
    reentry,
    look_angles,
    transfer,
    passes,
    eclipse,
    tle,
    node_drift,
    formation,
    elements,
    earth_fixed,
    velocity_error,
]

if __name__ == "__main__":
    for goal in GOALS:
        values = ", ".join(f"{k} = {float(v):.6g}" for k, v in goal().items())
        print(f"{goal.__name__}: {values}")
