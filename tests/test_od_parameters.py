"""Biases, station locations and the ionosphere, in orbit determination."""

import astropy.coordinates as coord
import astropy.units as u
import numpy as np
import pytest
from astropy import constants

import tellurion as tell
from tellurion import od

TRUTH = tell.sample_orbit("leo2")
MAUI = tell.Station(tell.lla(20.7 * u.deg, -156.3 * u.deg, 3 * u.km), "Maui")
KAUAI = tell.Station(tell.lla(22.1 * u.deg, -159.7 * u.deg, 0.1 * u.km), "Kauai")
DIEGO = tell.Station(tell.lla(-7.3 * u.deg, 72.4 * u.deg, 0 * u.km), "Diego")
SIGMA = {"angles": 20 * u.arcsec, "twoway_range": 10 * u.m}
BIAS = {
    "Maui": {"twoway_range": 80 * u.m, "azim": 200 * u.arcsec, "elev": -90 * u.arcsec}
}
EXACT = {"twoway_range": 1 * u.nm, "twoway_rangerate": 1 * u.nm / u.s}
L_BAND = {"ionosphere": 1.5 * u.GHz}


def _simulate(**options):
    given = {"sigma": SIGMA, "seed": 1}
    return od.simulate(TRUTH, [MAUI, DIEGO], 12 * u.hour, **given | options)


def _change(quantity, duration=0.5 * u.hour, station=MAUI, **options):
    """What the ionosphere does to a quantity."""
    unit = {"rate": u.m / u.s, "range": u.m, "tdoa": u.s, "fdoa": u.Hz}
    unit = next(unit[end] for end in unit if quantity.endswith(end))
    with_it, without = (
        od.simulate(
            TRUTH,
            station,
            duration,
            sigma={quantity: 1e-12 * unit},
            corrections=corrections,
            seed=1,
            **options,
        ).obs[quantity]
        for corrections in (L_BAND, None)
    )
    return (with_it - without).to_value(unit)


@pytest.fixture(scope="module")
def clean():
    return _simulate()


@pytest.fixture(scope="module")
def biased():
    return _simulate(bias=BIAS)


@pytest.fixture(scope="module")
def misplaced(clean):
    """Measurements said to be from a station that is some way off."""
    place = tell.lla(20.702 * u.deg, -156.299 * u.deg, 2.95 * u.km)
    wrong = tell.Station(place, "Maui")
    obs, sigma = clean.obs, clean.sigma
    return od.Measurements(
        clean.time,
        [{"Maui": wrong, "Diego": DIEGO}[name] for name in clean.station],
        **{name: obs[name] for name in obs.dtype.names},
        sigma={name: sigma[name] for name in sigma.dtype.names},
    )


def _within(fit, name, true, sigmas=4):
    off = abs((fit.parameters[name] - true) / fit.sigma[name]).to_value(u.one)
    return off < sigmas


def _error(state):
    return np.linalg.norm(state.position_vector - TRUTH.pvt().position_vector)


def test_bias_is_measured_minus_true(clean, biased):
    here = clean.station == "Maui"
    difference = biased.obs["twoway_range"] - clean.obs["twoway_range"]
    np.testing.assert_allclose(difference[here].to_value(u.m), 80, atol=1e-5)
    np.testing.assert_allclose(difference[~here].to_value(u.m), 0, atol=1e-5)
    difference = (biased.obs["elev"] - clean.obs["elev"]).to_value(u.arcsec)
    np.testing.assert_allclose(difference[here], -90, atol=1e-5)
    # For every station
    everywhere = _simulate(bias={"twoway_range": 80 * u.m})
    difference = everywhere.obs["twoway_range"] - clean.obs["twoway_range"]
    np.testing.assert_allclose(difference.to_value(u.m), 80, atol=1e-5)


def test_bias_past_the_zenith_stays_in_the_sky():
    tracking = _simulate(bias={"elev": 60 * u.deg})
    assert np.all(tracking.obs["elev"] <= 90 * u.deg)


def test_clock_bias_is_the_time_shown_minus_the_true_time():
    exact = _simulate(sigma=EXACT)
    late = _simulate(sigma=EXACT, bias={"clock": 10 * u.ms})
    # The clock is fast, so the satellite was measured earlier than it says
    change = (late.obs["twoway_range"] - exact.obs["twoway_range"]).to_value(u.m)
    expected = (-exact.obs["twoway_rangerate"] * 10 * u.ms).to_value(u.m)
    np.testing.assert_allclose(change, expected, atol=0.02)
    assert np.max(abs(expected)) > 50
    # The time a signal took on one way is by that clock
    one_way = {"range": 1 * u.nm}
    difference = (
        _simulate(sigma=one_way, bias={"clock": 1 * u.ms}).obs["range"]
        - _simulate(sigma=one_way).obs["range"]
    )
    np.testing.assert_allclose(
        difference.to_value(u.m), constants.c.value * 1e-3, atol=10
    )


def test_fit_finds_the_biases(biased):
    ignored = od.fit(biased, TRUTH)
    assert ignored.rms > 2
    assert ignored.parameters == {}
    fit = od.fit(
        biased, TRUTH, estimate={"twoway_range_bias": "Maui", "angles_bias": "Maui"}
    )
    assert fit.rms < 1.1
    assert _within(fit, "Maui twoway_range_bias", 80 * u.m)
    assert _within(fit, "Maui azim_bias", 200 * u.arcsec)
    assert _within(fit, "Maui elev_bias", -90 * u.arcsec)
    assert fit.sigma["Maui azim_bias"] < 10 * u.arcsec
    assert fit.bias["Maui"]["azim"] == fit.parameters["Maui azim_bias"]
    assert set(fit.bias) == {"Maui"}
    assert fit.covariance.names[6:] == tuple(fit.parameters)
    assert _error(fit.state) < _error(ignored.state) / 3
    assert "Maui azim_bias" in repr(fit)
    # Those are known in another fit
    again = od.fit(biased, TRUTH, bias=fit.bias)
    assert again.rms == pytest.approx(fit.rms, rel=1e-6)
    # To rounding, from the change of units
    for name, value in fit.bias["Maui"].items():
        assert u.isclose(again.bias["Maui"][name], value, rtol=1e-12)
    assert again.parameters == {}


def test_every_station_by_default(biased):
    fit = od.fit(biased, TRUTH, estimate="twoway_range_bias")
    assert list(fit.parameters) == ["Maui twoway_range_bias", "Diego twoway_range_bias"]


@pytest.mark.slow
def test_bias_uncertainty_is_right():
    """The spread of results from different noise, in units of their sigma."""
    off = []
    for seed in range(12):
        fit = od.fit(
            _simulate(bias=BIAS, seed=seed),
            TRUTH,
            estimate={"twoway_range_bias": "Maui", "angles_bias": "Maui"},
        )
        for name, true in BIAS["Maui"].items():
            name = f"Maui {name}_bias"
            off.append((fit.parameters[name] - true) / fit.sigma[name])
    assert 0.7 < np.std(u.Quantity(off).to_value(u.one)) < 1.3


def test_fit_finds_a_clock_error():
    tracking = _simulate(bias={"Maui": {"clock": 40 * u.ms}})
    fit = od.fit(tracking, TRUTH, estimate={"clock_bias": "Maui"})
    assert _within(fit, "Maui clock_bias", 40 * u.ms)
    assert fit.sigma["Maui clock_bias"] < 5 * u.ms
    assert fit.rms < 1.1


def test_fit_finds_the_location(misplaced):
    assert od.fit(misplaced, TRUTH).rms > 2
    fit = od.fit(misplaced, TRUTH, estimate={"location": "Maui"})
    assert fit.rms < 1.1
    true = MAUI.location
    # 0.002 degrees to the south, 0.001 to the west, and 50 m up
    assert _within(fit, "Maui north", -0.002 * 110.7 * u.km)
    assert _within(fit, "Maui east", -0.001 * 111.3 * np.cos(20.7 * u.deg) * u.km)
    assert _within(fit, "Maui up", 50 * u.m)
    found = fit.stations["Maui"]
    assert found.height == "orthometric"
    for name, size in (("latitude", 2e-4), ("longitude", 3e-4)):
        assert abs(found.location[name] - true[name]) < size * u.deg
    assert abs(found.location["altitude"] - true["altitude"]) < 15 * u.m
    assert fit.stations["Diego"] == DIEGO
    assert fit.measurements == misplaced
    # With the location it found, nothing is left to find
    settled = od.fit(
        fit.measurements._at_stations(fit.stations),
        fit.state,
        estimate={"location": "Maui"},
    )
    for axis in ("east", "north", "up"):
        assert abs(settled.parameters[f"Maui {axis}"]) < 0.1 * u.m


def test_location_as_an_earth_location():
    place = coord.EarthLocation.from_geodetic(-156.3 * u.deg, 20.7 * u.deg, 3 * u.km)
    right = tell.Station(place, "Maui")
    wrong = tell.Station(
        coord.EarthLocation.from_geocentric(
            *(part + 100 * u.m for part in place.to_geocentric())
        ),
        "Maui",
    )
    clean = od.simulate(TRUTH, [right, DIEGO], 12 * u.hour, sigma=SIGMA, seed=1)
    fit = od.fit(
        clean._at_stations({"Maui": wrong}), TRUTH, estimate={"location": "Maui"}
    )
    moved = [
        fit.parameters[f"Maui {axis}"].to_value(u.m) for axis in ("east", "north", "up")
    ]
    assert np.linalg.norm(moved) == pytest.approx(100 * np.sqrt(3), abs=40)
    found = fit.stations["Maui"].location
    assert isinstance(found, coord.EarthLocation)
    off = [
        (a - b).to_value(u.m)
        for a, b in zip(found.geocentric, place.geocentric, strict=True)
    ]
    assert np.linalg.norm(off) < 40


@pytest.mark.slow
def test_drag_with_biases():
    forces = tell.dragforce(tell.setgravity(4, 4), "hp", 2.0, 4 * u.m**2)
    state = TRUTH.pvt()
    low = tell.pvtcart(
        (state.position_vector * 0.965, state.velocity_vector * 1.018),
        state.time,
        frame=state.frame,
    )
    tracking = od.simulate(
        low,
        [MAUI, DIEGO],
        24 * u.hour,
        sigma=SIGMA,
        forceenv=forces,
        bias=BIAS,
        seed=1,
    )
    wrong = tell.dragforce(tell.setgravity(4, 4), "hp", 1.5, 4 * u.m**2)
    fit = od.fit(
        tracking,
        low,
        forceenv=wrong,
        estimate={
            "angles_bias": "Maui",
            "dragcoef": None,
            "twoway_range_bias": "Maui",
        },
    )
    assert fit.covariance.names[6] == "dragcoef"
    assert fit.parameters["dragcoef"] == fit.dragcoef
    assert _within(fit, "dragcoef", 2.0)
    assert _within(fit, "Maui twoway_range_bias", 80 * u.m)
    # Only drag matters for the motion
    later = fit.covariance.propagate(3 * u.hour, forceenv=fit.forceenv)
    assert later.sigma["Maui twoway_range_bias"] == fit.sigma["Maui twoway_range_bias"]
    alone = od.Covariance(
        fit.state, fit.covariance.matrix[:7, :7], _parameters=("dragcoef",)
    ).propagate(3 * u.hour, forceenv=fit.forceenv)
    np.testing.assert_allclose(later.matrix[:7, :7], alone.matrix, rtol=1e-6)


def test_covariance_with_biases_in_hdf5(tmp_path, biased):
    hdf5 = pytest.importorskip("fsc.hdf5_io")
    fit = od.fit(biased, TRUTH, estimate={"angles_bias": "Maui"})
    hdf5.save(fit.covariance, tmp_path / "fit.hdf5")
    back = hdf5.load(tmp_path / "fit.hdf5")
    assert back.names[-1] == "Maui elev_bias"
    assert back.sigma["Maui elev_bias"] == fit.sigma["Maui elev_bias"]


def test_rejects_with_a_location(misplaced):
    obs = misplaced.obs
    values = {name: obs[name] for name in obs.dtype.names}
    values["twoway_range"][5] += 1 * u.km
    sigma = misplaced.sigma
    bad = od.Measurements(
        misplaced.time,
        [misplaced.stations[name] for name in misplaced.station],
        **values,
        sigma={name: sigma[name] for name in sigma.dtype.names},
    )
    fit = od.fit(bad, TRUTH, estimate={"location": "Maui"}, reject=5)
    assert np.flatnonzero(fit.rejected["twoway_range"]).tolist() == [5]
    assert _within(fit, "Maui north", -0.002 * 110.7 * u.km)


def test_kalman_uses_what_the_fit_found(biased):
    passes = biased.passes()
    first = passes[0] + passes[1] + passes[2] + passes[3]
    fit = od.fit(
        first, TRUTH, estimate={"twoway_range_bias": "Maui", "angles_bias": "Maui"}
    )
    rest = biased[biased.time > first.time[-1]]
    filtered = od.kalman(rest, fit)
    assert filtered.rms < 1.3
    assert filtered.bias == fit.bias
    assert od.kalman(rest, fit, bias={}).rms > 2
    # Pass by pass, with one that isn't from Maui
    step = fit
    for each in rest.passes():
        step = od.kalman(each, step)
    np.testing.assert_allclose(
        step.state.position_vector.to_value(u.m),
        filtered.state.position_vector.to_value(u.m),
        atol=0.1,
    )


def test_kalman_uses_the_location(misplaced):
    fit = od.fit(misplaced[:60], TRUTH, estimate={"location": "Maui"})
    filtered = od.kalman(misplaced[60:], fit)
    assert filtered.rms < 1.3
    again = od.kalman(misplaced[80:], od.kalman(misplaced[60:80], fit))
    np.testing.assert_allclose(
        again.state.position_vector.to_value(u.m),
        filtered.state.position_vector.to_value(u.m),
        atol=0.1,
    )


@pytest.mark.parametrize(
    "bias, message",
    [
        (80 * u.m, "must be a dictionary"),
        ({"Maui": {"twoway_range": 1 * u.m}, "azim": 1 * u.deg}, "by quantity"),
        ({"Oahu": {"twoway_range": 1 * u.m}}, "'Oahu', which isn't a station"),
        ({"Maui": {"range": 1 * u.m}}, "'Maui' doesn't measure range"),
        ({"range": 1 * u.m}, "no station measures range"),
        ({"angles": 1 * u.deg}, "'angles' can't have a bias; use 'azim'"),
        ({"twoway_range": 80}, "with units"),
        ({"twoway_range": [80, 90] * u.m}, "one finite value"),
        ({"twoway_range": np.nan * u.m}, "one finite value"),
    ],
)
def test_bias_errors(bias, message):
    with pytest.raises((TypeError, ValueError), match=message):
        _simulate(bias=bias)


@pytest.mark.parametrize(
    "estimate, message",
    [
        ("bias", "'bias' can't be estimated; use 'dragcoef'"),
        ("range_bias", "no station has measurements to estimate 'range_bias'"),
        ({"range_bias": "Maui"}, "for 'Maui', from what it measures"),
        ({"location": ["Oahu"]}, "not 'Oahu'"),
        ("location", "turned together around the Earth's axis"),
        ("clock_bias", "no station's clock is known"),
    ],
)
def test_estimate_errors(clean, estimate, message):
    with pytest.raises(ValueError, match=message):
        od.fit(clean, TRUTH, estimate=estimate)


def test_right_ascension_needs_no_known_location():
    tracking = _simulate(sigma={"radec": 2 * u.arcsec, "twoway_range": 10 * u.m})
    fit = od.fit(tracking, TRUTH, estimate="location")
    assert len(fit.parameters) == 6
    assert fit.sigma["Maui east"] < 1 * u.km


def test_too_few_measurements_for_the_biases(clean):
    with pytest.raises(ValueError, match="estimate adds 2.*at least eight"):
        od.fit(clean[[0, 1]], TRUTH, estimate={"angles_bias": str(clean.station[0])})


def test_space_observers_have_no_clock_or_location():
    chaser = od.SpaceObserver(tell.sample_orbit("geo1").pvt(), "Chaser")
    options = {"sigma": {"twoway_range": 1 * u.m}, "seed": 1}
    with pytest.raises(ValueError, match="clock bias is for a station on the ground"):
        od.simulate(TRUTH, chaser, 1 * u.hour, bias={"clock": 1 * u.ms}, **options)
    tracking = od.simulate(
        TRUTH, chaser, 2 * u.hour, bias={"twoway_range": 9 * u.m}, **options
    )
    with pytest.raises(ValueError, match="'location' can't be estimated for 'Chaser'"):
        od.fit(tracking, TRUTH, estimate={"location": "Chaser"})
    both = tracking + _simulate()
    fit = od.fit(both, TRUTH, estimate={"twoway_range_bias": "Chaser"})
    assert _within(fit, "Chaser twoway_range_bias", 9 * u.m)


def test_ionosphere_is_as_orekit_has_it():
    """The same model through Orekit's own correction of range."""
    change = _change("range")
    from org.orekit.estimation.measurements.modifiers import (
        RangeIonosphericDelayModifier,
    )

    from tellurion.ork import corrections, force, prop
    from tellurion.ork.measurements import _to_orekit

    tracking = od.simulate(
        TRUTH, MAUI, 0.5 * u.hour, sigma={"range": 1e-12 * u.m}, seed=1
    )
    forces = force._resolve_environment(force.deffe)
    states = tell.propagate(
        TRUTH, tracking.time, include_init=False, output="pvt"
    ).pvt()
    for row, _, measurement in _to_orekit(tracking, forces):
        state = prop._to_spacecraft_state(states[row], forces)
        flux = float(force._swdata.getAverageFlux(state.getDate()))
        before = measurement.estimateWithoutDerivatives([state]).getEstimatedValue()[0]
        measurement.addModifier(
            RangeIonosphericDelayModifier(corrections._nequick(round(flux)), 1.5e9)
        )
        after = measurement.estimateWithoutDerivatives([state]).getEstimatedValue()[0]
        assert change[row] == pytest.approx(after - before, rel=1e-3)
    assert 0.5 < np.min(change) < np.max(change) < 50


def test_ionosphere_depends_on_frequency():
    exact = {"range": 1 * u.nm}
    low, high, none = (
        _simulate(sigma=exact, corrections=corrections).obs["range"]
        for corrections in (
            {"ionosphere": 1 * u.GHz},
            {"ionosphere": 2 * u.GHz, "troposphere": False},
            None,
        )
    )
    np.testing.assert_allclose(
        (low - none).to_value(u.m), 4 * (high - none).to_value(u.m), rtol=1e-4
    )


def test_ionosphere_with_two_stations():
    options = {"second_station": KAUAI}
    there_and_here = _change("bistatic_range", **options)
    np.testing.assert_allclose(
        _change("turnaround_range", **options), there_and_here, rtol=1e-3
    )
    difference = _change("tdoa", **options) * constants.c.value
    maui = (there_and_here + difference) / 2
    alone = dict(zip(_times(MAUI), _change("range"), strict=True))
    shared = [alone[time] for time in _times(MAUI, **options)]
    np.testing.assert_allclose(maui, shared, rtol=1e-3, atol=1e-3)


def _times(station, **options):
    quantity = "bistatic_range" if options else "range"
    return od.simulate(
        TRUTH, station, 0.5 * u.hour, sigma={quantity: 1 * u.m}, **options
    ).time.isot.tolist()


def test_ionosphere_makes_the_doppler_range_rate_smaller_as_the_delay_grows():
    delay = _change("twoway_range", step=5 * u.s)
    rate = _change("twoway_rangerate", step=5 * u.s)
    np.testing.assert_allclose(
        rate[1:-1], -(delay[2:] - delay[:-2]) / 10, atol=0.03 * np.max(abs(rate))
    )
    options = {"second_station": KAUAI, "step": 5 * u.s}
    both = _change("bistatic_rangerate", **options)
    frequency = 2 * u.GHz
    shift = _change("fdoa", transmit_freq=frequency, **options)
    difference = -shift * (constants.c / frequency).to_value(u.m)
    maui = (both + difference) / 2
    np.testing.assert_allclose(maui, rate[: len(maui)], atol=0.03 * np.max(abs(rate)))


def test_fit_allows_for_the_ionosphere():
    real = _simulate(sigma=SIGMA | {"twoway_range": 1 * u.m}, corrections=L_BAND)
    ignored = od.fit(real, TRUTH)
    fit = od.fit(real, TRUTH, corrections=L_BAND)
    assert fit.rms < 1.1 < ignored.rms
    filtered = od.kalman(
        real,
        TRUTH,
        sigma={"position": 1 * u.km, "velocity": 1 * u.m / u.s},
        corrections=L_BAND,
    )
    assert filtered.rms < 1.2


def test_ionosphere_on_the_way_to_a_relay():
    relay = od.SpaceObserver(tell.sample_orbit("geo1").pvt(), "Relay")
    options = {"station": DIEGO, "second_station": relay, "duration": 3 * u.hour}
    change = _change("fourway_range", **options)
    # Most of it is a few meters at a high elevation
    assert np.all((change > 0.3) & (change < 30))


def test_ionosphere_errors(clean):
    with pytest.raises(ValueError, match="depends on the signal's frequency"):
        od.fit(clean, TRUTH, corrections="ionosphere")
    with pytest.raises(ValueError, match="depends on the signal's frequency"):
        od.fit(clean, TRUTH, corrections={"ionosphere": 20 * u.m})
    with pytest.raises(ValueError, match="'troposphere' correction is True or False"):
        od.fit(clean, TRUTH, corrections={"troposphere": 2 * u.GHz})
    with pytest.raises(ValueError, match="'ionosphere' correction is for range"):
        _simulate(sigma={"angles": 1 * u.deg}, corrections=L_BAND)
    chaser = od.SpaceObserver(tell.sample_orbit("geo1").pvt(), "Chaser")
    with pytest.raises(ValueError, match="can't be used for tdoa with an observer"):
        od.fit(
            od.Measurements(
                clean.time,
                MAUI,
                second_station=chaser,
                tdoa=1 * u.ms,
                sigma={"tdoa": 1 * u.ns},
            ),
            TRUTH,
            corrections=L_BAND,
        )
