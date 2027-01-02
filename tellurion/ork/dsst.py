from tellurion.core import IntegratorOptions
from tellurion.ork import convert, ensure_orekit_initialized, force
from tellurion.ork.prop import (
    _additional,
    _build_integrator,
    _convert_to_orbit,
    _make_generator,
)

ensure_orekit_initialized()

from org.orekit.bodies import CelestialBodyFactory
from org.orekit.propagation import PropagationType, SpacecraftState
from org.orekit.propagation.semianalytical.dsst import DSSTPropagator
from org.orekit.propagation.semianalytical.dsst.forces import (
    DSSTAtmosphericDrag,
    DSSTJ2SquaredClosedForm,
    DSSTSolarRadiationPressure,
    DSSTTesseral,
    DSSTThirdBody,
    DSSTZonal,
    ZeisModel,
)


def _build_dsst(initstate, forceenv, options, propagation_type):
    """Construct a DSST propagator without propagating it."""
    forceenv = force._view_environment(forceenv)
    ork0 = _convert_to_orbit(initstate, forceenv)
    integrator = _build_integrator(ork0, options, "dsst")
    initial_state = SpacecraftState(ork0, forceenv.mass)
    propagator = DSSTPropagator(integrator, propagation_type)
    propagator.setInitialState(initial_state)

    degree, order = forceenv.gravity_degree_order or (0, 0)
    if degree >= 2:
        propagator.addForceModel(
            DSSTZonal(forceenv.earth_frame, forceenv.gravity_unnormalized)
        )
        # DSST's zonal terms are first order in J2. Without the second-order
        # secular terms, leo2's node drifted 14 km and its position 140 km
        # along-track in 30 days from numerical propagation (#253).
        propagator.addForceModel(
            DSSTJ2SquaredClosedForm(ZeisModel(), forceenv.gravity_unnormalized)
        )
        if order > 0:
            propagator.addForceModel(
                DSSTTesseral(
                    forceenv.earth_frame,
                    forceenv.earth_angular_speed,
                    forceenv.gravity_unnormalized,
                )
            )

    if forceenv.drag_force is not None:
        propagator.addForceModel(
            DSSTAtmosphericDrag(forceenv.drag_force, forceenv.earth_mu.si.value)
        )

    for name in forceenv.third_bodies or ():
        propagator.addForceModel(
            DSSTThirdBody(
                CelestialBodyFactory.getBody(name), forceenv.earth_mu.si.value
            )
        )

    if forceenv.srp_model is not None:
        srp = DSSTSolarRadiationPressure(
            forceenv.srp_model, forceenv.crp, forceenv.area, forceenv.mass
        )
        propagator.addForceModel(srp)
    return ork0, propagator


def dsstprep(
    initstate,
    proptime,
    events,
    forceenv,
    reftime,
    output,
    state_type="mean",
    integrator_options=None,
):
    """Prepare the DSST propagator."""
    options = integrator_options or IntegratorOptions()

    # Event detectors must see osculating states, independently of output.
    ork0, propagator = _build_dsst(
        initstate, forceenv, options, PropagationType.OSCULATING
    )

    # Get ephemeris generator BEFORE creating the main generator
    ephgen = propagator.getEphemerisGenerator()

    # Create generator with lambda using generator["epoch"] (will be
    # populated by _make_generator)
    generator = _make_generator(
        ork0, lambda propto: propagator.propagate(generator["epoch"], propto)
    )

    # Perform initial propagation and additional calculations
    _additional(events, propagator, generator, proptime, forceenv, reftime, output)

    # NOW get the generated ephemeris (after _additional has run)
    gge = ephgen.getGeneratedEphemeris()

    # Replace propfn to use interpolation for subsequent queries
    generator["propfn"] = gge.propagate
    generator["mindate"] = gge.getMinDate()
    generator["maxdate"] = gge.getMaxDate()

    if state_type == "mean":
        _, mean_propagator = _build_dsst(
            initstate, forceenv, options, PropagationType.MEAN
        )
        mean_ephgen = mean_propagator.getEphemerisGenerator()
        final_date = generator["final"]["state"].getDate()
        mean_propagator.propagate(generator["epoch"], final_date)
        mean_eph = mean_ephgen.getGeneratedEphemeris()
        generator["osculating propfn"] = generator["propfn"]
        generator["propfn"] = mean_eph.propagate
        generator["mindate"] = mean_eph.getMinDate()
        generator["maxdate"] = mean_eph.getMaxDate()
        generator["pvt0"] = convert._pvt(generator["propfn"](generator["epoch"]))
        generator["final"]["state"] = generator["propfn"](final_date)
        generator["final"]["pvt"] = convert._pvt(generator["final"]["state"])

    return generator
