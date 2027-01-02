"""Tests of tellurion.webapp, its selectors in Streamlit's test harness (#381)."""

import subprocess
import sys
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest

import tellurion as tell

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
WEBAPP = ROOT / "webapp"
OEM = ROOT / "docs/source/tutorials/data/artemis2_orion.oem"
TLE = """SENTINEL 3A
1 41335U 16011A   26075.29441245  .00000119  00000-0  67121-4 0  9998
2 41335  98.6216 143.9843 0001241  96.1282 264.0040 14.26736471524815"""


def run_python(code):
    run = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    return run.stdout.strip().splitlines()[-1]


def test_not_imported_with_tellurion():
    code = "import sys, tellurion; print('streamlit' in sys.modules)"
    assert run_python(code) == "False"


def test_import_does_not_start_java():
    code = "import jpype, tellurion.webapp; print(jpype.isJVMStarted())"
    assert run_python(code) == "False"


def test_missing_streamlit_names_the_extra():
    code = (
        "import sys; sys.modules['streamlit'] = None\n"
        "try:\n"
        "    import tellurion.webapp\n"
        "except ImportError as e:\n"
        "    print(e)\n"
    )
    message = 'needs streamlit: python -m pip install "tellurion[webapp]"'
    assert message in run_python(code)


def selector(**options):
    """An app with only an orbit selector, called with ``options``."""

    def script(options):
        import streamlit as st

        from tellurion.webapp import orbit_selector

        st.session_state["returned"] = orbit_selector(**options)

    return ok(AppTest.from_function(script, default_timeout=60, args=(options,)).run())


def ok(app):
    assert not app.exception, [error.value for error in app.exception]
    return app


def field(app, name):
    """The open form's widget for a field."""
    groups = (app.text_input, app.number_input, app.selectbox, app.button_group)
    groups += (app.text_area, app.button, app.file_uploader)
    found = [w for group in groups for w in group if w.key and w.key.endswith(name)]
    assert len(found) == 1, (name, [w.key for w in found])
    return found[0]


def choose(app, name, value):
    ok(field(app, name).set_value(value).run())


def add(app, source, **values):
    ok(app.button(key="orbits.add").click().run())
    choose(app, ".source", source)
    for name, value in values.items():
        choose(app, f".{name}", value)
    return submit(app)


def submit(app):
    return ok(field(app, ".submit").click().run())


def returned(app):
    return app.session_state["returned"]


def errors(app):
    return [error.value for error in app.error]


def remade(orbit):
    """What the code shown for an orbit makes."""
    return eval(orbit.code, {"tell": tell, "u": u})  # noqa: S307 (our own code)


def same_state(one, other, rtol=1e-12):
    assert one.frame == other.frame
    assert abs((one.time - other.time).to_value(u.s)) < 1e-6
    for name in ("position_vector", "velocity_vector"):
        a, b = getattr(one, name), getattr(other, name)
        assert np.allclose(a, b, rtol=rtol, atol=1e-9 * a.unit)


# --- The list of items ---


def test_starts_empty_or_with_samples():
    assert returned(selector()) == []
    app = selector(default=["leo2", "geo1"])
    assert [orbit.name for orbit in returned(app)] == ["leo2", "geo1"]


def test_add_rename_and_delete():
    app = selector()
    add(app, "sample", sample="leo1")
    add(app, "sample", sample="gps1", name="Navigation")
    assert [orbit.name for orbit in returned(app)] == ["Orbit 1", "Navigation"]

    ok(app.button(key="orbits.edit.0").click().run())
    assert field(app, ".sample").value == "leo1"
    choose(app, ".name", "Station")
    submit(app)
    assert [orbit.name for orbit in returned(app)] == ["Station", "Navigation"]

    ok(app.button(key="orbits.delete.0").click().run())
    assert [orbit.name for orbit in returned(app)] == ["Navigation"]


def test_delete_from_the_edit_form():
    app = selector(default=["leo2", "geo1"])
    ok(app.button(key="orbits.edit.0").click().run())
    ok(field(app, ".form1.delete").click().run())
    assert [orbit.name for orbit in returned(app)] == ["geo1"]
    # There is nothing to delete yet when adding
    ok(app.button(key="orbits.add").click().run())
    assert not [b for b in app.button if b.key.endswith(".form2.delete")]


def test_names_are_needed_and_differ():
    app = selector(default=["leo2"])
    add(app, "sample", name="leo2")
    assert errors(app) == ["Another orbit is already called leo2."]
    choose(app, ".name", "  ")
    submit(app)
    assert errors(app) == ["Give the orbit a name."]
    assert len(returned(app)) == 1


def test_limit():
    app = selector(limit=1)
    assert not app.button(key="orbits.add").disabled
    add(app, "sample")
    assert app.button(key="orbits.add").disabled
    ok(app.button(key="orbits.delete.0").click().run())
    assert not app.button(key="orbits.add").disabled


def test_two_selectors_are_independent():
    def script():
        import streamlit as st

        from tellurion.webapp import orbit_selector

        first = orbit_selector("first", default=["leo1"])
        second = orbit_selector("second", default=["geo1"])
        st.session_state["returned"] = [first, second]

    app = ok(AppTest.from_function(script, default_timeout=60).run())
    ok(app.button(key="first.delete.0").click().run())
    first, second = returned(app)
    assert first == []
    assert [orbit.name for orbit in second] == ["geo1"]


@pytest.mark.parametrize(
    "options",
    [{"limit": 0}, {"sources": ["tle"]}, {"sources": []}, {"tables": "state"}],
)
def test_caller_mistakes(options):
    def script(options):
        from tellurion.webapp import orbit_selector

        orbit_selector(**options)

    app = AppTest.from_function(script, args=(options,), default_timeout=60).run()
    assert len(app.exception) == 1


# --- The ways to give an orbit ---

ANGLES = {"inc": 60.0, "raan": 20.0, "argper": 30.0}
ORBITS = [
    (
        {"kind": "keplerian", "altper": 400.0, "altapo": 800.0, **ANGLES, "ma": 40.0},
        lambda t: tell.kepler(
            {
                "altper": 400 * u.km,
                "altapo": 800 * u.km,
                **{name: value * u.deg for name, value in ANGLES.items()},
                "ma": 40 * u.deg,
            },
            t,
        ),
    ),
    (
        {
            "kind": "keplerian",
            "shape": "Mean motion and eccentricity",
            "angle": "true",
            "memo": 14.0,
            "ecc": 0.02,
            "ta": 40.0,
        },
        lambda t: tell.kepler(
            {
                "memo": 14 * tell.rev / u.day,
                "ecc": 0.02,
                "inc": 51.6 * u.deg,
                "raan": 0 * u.deg,
                "argper": 0 * u.deg,
                "ta": 40 * u.deg,
            },
            t,
        ),
    ),
    (
        {"kind": "equinoctial", "ex": 0.01, "hy": 0.2, "ml": 50.0},
        lambda t: tell.equinoctial(
            {
                "sma": 7000 * u.km,
                "ex": 0.01,
                "ey": 0.0,
                "hx": 0.0,
                "hy": 0.2,
                "ml": 50 * u.deg,
            },
            t,
        ),
    ),
    (
        {"kind": "circular", "cey": 0.01, "angle": "true", "tla": 50.0},
        lambda t: tell.circular(
            {
                "sma": 7000 * u.km,
                "cex": 0.0,
                "cey": 0.01,
                "inc": 51.6 * u.deg,
                "raan": 0 * u.deg,
                "tla": 50 * u.deg,
            },
            t,
        ),
    ),
]


@pytest.mark.parametrize(("values", "expected"), ORBITS)
def test_elements(values, expected):
    app = selector()
    add(app, "elements", epoch="2027-03-01 12:30:00.5", **values)
    assert errors(app) == []
    (orbit,) = returned(app)
    expected = expected(tell.abstime("2027-03-01T12:30:00.5"))
    assert orbit.given == expected
    assert remade(orbit) == expected
    same_state(orbit.state, expected.pvt())


@pytest.mark.parametrize(
    ("frame", "axes", "kind"),
    [("EME2000", "EME2000", "inertial"), ("ITRF (Earth-fixed)", "ITRF", "body-fixed")],
)
def test_state_is_converted_to_eme2000(frame, axes, kind):
    app = selector()
    add(app, "state", frame=frame, x=6900.0, z=100.5, vy=7.4)
    (orbit,) = returned(app)
    expected = tell.pvtcart(
        [6900, 0, 100.5, 0, 7.4, 0],
        tell.abstime("2027-01-01"),
        frame=tell.FrameDescriptor("Earth", axes, kind=kind),
    ).transform_to(tell.FrameDescriptor("Earth", "EME2000"))
    same_state(orbit.state, expected)
    same_state(remade(orbit), expected)
    # It can be propagated as it is
    assert tell.propagate(orbit.given, 60 * u.s).termination_reason == "completed"


def test_tle():
    app = selector()
    add(app, "file", tle=f"\n{TLE}\n")
    (orbit,) = returned(app)
    assert isinstance(orbit.given, tell.MeanElementSetT)
    assert remade(orbit) == orbit.given
    assert orbit.source == "TLE of SENTINEL 3A, pasted"
    expected = tell.propagate(tell.MeanElementSetT(tle=TLE), 0 * u.s).pvt()
    same_state(orbit.state, expected)
    assert any("osculating" in caption.value for caption in app.caption)


def test_oem(monkeypatch):
    app = selector()
    ok(app.button(key="orbits.add").click().run())
    choose(app, ".source", "file")
    choose(app, ".file", (OEM.name, OEM.read_bytes(), "text/plain"))
    choose(app, ".epoch number", 11)
    submit(app)
    (orbit,) = returned(app)
    eme2000 = tell.FrameDescriptor("Earth", "EME2000")
    same_state(orbit.state, tell.oempvt(OEM)[10].transform_to(eme2000))
    monkeypatch.chdir(OEM.parent)
    same_state(remade(orbit), orbit.state)

    # Its name can change without the file
    ok(app.button(key="orbits.edit.0").click().run())
    choose(app, ".name", "Orion")
    submit(app)
    assert returned(app)[0].name == "Orion"
    same_state(returned(app)[0].state, orbit.state)


@pytest.fixture
def address(monkeypatch):
    """Sets the address of the app in the user's browser."""
    from streamlit.runtime.context import ContextProxy

    def set_address(url):
        monkeypatch.setattr(ContextProxy, "url", url)

    return set_address


@pytest.mark.parametrize(
    ("url", "local"),
    [
        ("http://localhost:8501", True),
        ("http://127.0.0.1:8501/page", True),
        ("http://[::1]:8501", True),
        ("http://192.168.1.20:8501", False),
        ("http://0.0.0.0:8501", False),
        ("https://tellurion.streamlit.app", False),
        ("https://localhost.example.com", False),
        ("https://example.com/?localhost", False),
        (None, False),
    ],
)
def test_password_is_asked_for_only_on_own_computer(address, url, local):
    address(url)
    app = selector()
    ok(app.button(key="orbits.add").click().run())
    choose(app, ".source", "provider")
    keys = [widget.key.rpartition(".")[2] for widget in app.text_input]
    assert ("password" in keys) == ("identity" in keys) == local
    assert len(app.info) == (0 if local else 1)


def test_spacetrack_elsewhere_without_an_account(address, monkeypatch):
    def latest(number):
        raise tell.CredentialsError("set SPACETRACK_PASSWORD")

    monkeypatch.setattr(tell, "spacetrack_latest", latest)
    address("https://tellurion.streamlit.app")
    app = selector()
    add(app, "provider")
    (error,) = errors(app)
    assert "no Space-Track account to use" in error
    assert "doesn't ask for yours" in app.info[0].value
    assert returned(app) == []


def test_an_account_already_set_up(address, monkeypatch):
    used = []

    def latest(number):
        from tellurion.core import _credentials

        used.append(_credentials.lookup("spacetrack")["identity"])
        return {number: tell.MeanElementSetT(tle=TLE)}

    monkeypatch.setattr(tell, "spacetrack_latest", latest)
    monkeypatch.setenv("SPACETRACK_IDENTITY", "teacher")
    monkeypatch.setenv("SPACETRACK_PASSWORD", "hunter2")
    address("http://localhost:8501")
    app = selector()
    ok(app.button(key="orbits.add").click().run())
    choose(app, ".source", "provider")
    assert field(app, ".identity").placeholder == "teacher"
    password = field(app, ".password")
    assert set(password.placeholder) == {"•"}
    # Nothing sent to the browser has the password
    assert "hunter2" not in str([widget.proto for widget in app.text_input])
    assert password.value == ""
    submit(app)
    assert used == ["teacher"]

    # Elsewhere, the app uses it without saying whose it is
    address("https://tellurion.streamlit.app")
    app = selector()
    ok(app.button(key="orbits.add").click().run())
    choose(app, ".source", "provider")
    assert "the app's own Space-Track account" in app.info[0].value
    assert "teacher" not in app.info[0].value
    submit(app)
    assert used == ["teacher", "teacher"]


@pytest.fixture(autouse=True)
def _no_account(monkeypatch):
    monkeypatch.delenv("SPACETRACK_IDENTITY", raising=False)
    monkeypatch.delenv("SPACETRACK_PASSWORD", raising=False)


def test_spacetrack_credentials_are_used_and_not_kept(address, monkeypatch):
    address("http://localhost:8501")
    seen = []

    def latest(number):
        from tellurion.core import _credentials

        seen.append(_credentials.lookup("spacetrack"))
        return {number: tell.MeanElementSetT(tle=TLE)}

    monkeypatch.setattr(tell, "spacetrack_latest", latest)
    app = selector()
    ok(app.button(key="orbits.add").click().run())
    choose(app, ".source", "provider")
    choose(app, ".catalog number", 41335)
    choose(app, ".identity", "student")
    submit(app)
    assert errors(app) == ["Enter both the username and the password, or neither."]
    choose(app, ".password", "a secret")
    submit(app)
    (orbit,) = returned(app)
    assert seen == [{"identity": "student", "password": "a secret"}]
    assert orbit.source == "SENTINEL 3A, from Space-Track"
    assert "a secret" not in repr(orbit) + repr(orbit.inputs) + orbit.code
    with tell.credentials("spacetrack", identity="student", password="other"):  # noqa: S106
        assert remade(orbit) == orbit.given


def test_horizons(monkeypatch):
    queries = []
    state = tell.sample_orbit("leo2").pvt()

    def horizons(target, **query):
        queries.append((target, query))
        gcrf = state.transform_to(tell.FrameDescriptor("Earth", "GCRF"))
        series = tell.pvtcart(
            np.array([[*gcrf.position_vector.value, *gcrf.velocity_vector.value]] * 2),
            gcrf.time + [0, 1] * u.min,
            frame=gcrf.frame,
        )
        series.name = "Hubble"
        return series

    monkeypatch.setattr(tell, "horizons", horizons)
    app = selector()
    ok(app.button(key="orbits.add").click().run())
    choose(app, ".source", "provider")
    choose(app, ".provider", "horizons")
    choose(app, ".epoch", "2026-01-01 09:30:00")
    submit(app)
    (orbit,) = returned(app)
    same_state(orbit.state, state)
    same_state(remade(orbit), state)
    assert orbit.source == "Hubble, from JPL Horizons"
    assert queries[0] == queries[1]
    assert queries[0][1]["start_time"] == "2026-01-01T09:30:00.000"


# --- Mistakes in the form ---


@pytest.mark.parametrize(
    ("source", "values", "message"),
    [
        ("elements", {"epoch": "soon"}, "Can't read the time 'soon'"),
        ("elements", {"inc": 200.0}, "inclination"),
        ("state", {"x": 0.0}, "can't be at the Earth's center"),
        ("file", {}, "Choose a file, or paste a TLE"),
        ("file", {"tle": TLE.replace("143.9843", "143.9844")}, "checksum"),
        ("sample", {"mass": 0.0}, "mass must be more than 0"),
    ],
)
def test_form_errors_keep_the_form_open(source, values, message):
    app = selector()
    add(app, source, **values)
    (error,) = errors(app)
    assert message in error
    assert returned(app) == []
    assert field(app, ".submit")


# --- Satellite and tables ---


def test_satellite():
    app = selector()
    add(app, "sample", mass=500.0, cd=2.2)
    satellite = returned(app)[0].satellite
    assert satellite.mass == 500 * u.kg
    assert satellite.area is None
    assert satellite.drag_coefficient == 2.2

    # Editing starts from what was entered
    ok(app.button(key="orbits.edit.0").click().run())
    choose(app, ".area", 4.0)
    submit(app)
    satellite = returned(app)[0].satellite
    assert (satellite.mass, satellite.area) == (500 * u.kg, 4 * u.m**2)


def test_tables():
    tables = ["keplerian", "equinoctial", "circular", "state"]
    app = selector(default=["leo2", "gps1"], tables=tables)
    kepler, equinoctial, circular, state = [table.value for table in app.dataframe]
    assert list(kepler["Orbit"]) == ["leo2", "gps1"]
    leo2 = tell.sample_orbit("leo2")
    assert np.isclose(kepler["Perigee altitude (km)"][0], 525)
    assert np.isclose(
        kepler["Period (min)"][0], leo2.elements["period"].to_value("min")
    )
    assert np.isclose(state["x (km)"][0], leo2.pvt().position_vector[0].to_value(u.km))
    assert np.isclose(circular["Inclination (°)"][1], 55)
    hx = np.tan(np.radians(28.5 / 2)) * np.cos(np.radians(40))
    assert np.isclose(equinoctial["Inclination, hx"][0], hx)


def test_mean_elements():
    app = selector(default=["leo2"], tables=["mean"])
    assert len(app.dataframe) == 0
    assert "Only orbits from TLEs have these, and there are none here." in [
        caption.value for caption in app.caption
    ]
    add(app, "file", tle=TLE)
    table = app.dataframe[0].value
    assert list(table["Orbit"]) == ["Orbit 1"]
    # As they are in the TLE
    assert table["Inclination (°)"][0] == 98.6216
    assert table["RAAN (°)"][0] == 143.9843
    assert table["Eccentricity"][0] == 0.0001241
    assert np.isclose(table["Mean motion (rev/day)"][0], 14.26736471, rtol=1e-9)
    assert any("in TEME" in caption.value for caption in app.caption)


def test_user_chooses_tables():
    app = selector(default=["leo2"])
    assert len(app.dataframe) == 2
    (show,) = app.button_group
    ok(show.set_value(["circular", "equinoctial"]).run())
    equinoctial, circular = [table.value for table in app.dataframe]
    assert "Mean longitude (°)" in equinoctial
    assert "Mean argument of latitude (°)" in circular
    (show,) = app.button_group
    ok(show.set_value([]).run())
    assert len(app.dataframe) == 0


def test_caller_fixes_the_tables():
    app = selector(default=["leo2"], tables=["state"], choose_tables=False)
    assert len(app.dataframe) == 1
    assert len(app.button_group) == 0
    app = selector(default=["leo2"], tables=[], choose_tables=False)
    assert len(app.dataframe) == 0


def test_warns_of_an_orbit_through_the_earth():
    app = selector()
    add(app, "elements", altper=-100.0)
    (warning,) = app.warning
    assert "perigee altitude is -100 km" in warning.value


def test_page(monkeypatch):
    # Streamlit puts the entrypoint's folder on the path
    monkeypatch.syspath_prepend(str(WEBAPP))
    script = str(WEBAPP / "streamlit_app.py")
    app = ok(AppTest.from_file(script, default_timeout=60).run())
    ok(app.switch_page("app_pages/toolkit_orbits.py").run())
    assert app.title[0].value == "Orbit selector"
    assert 'tell.sample_orbit("leo2")' in [code.value for code in app.code]
