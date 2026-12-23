# Geographic locations and observations

import pathlib
import astropy.coordinates as coord
from demos.propdemo import *
from importlib.resources import files
from fsc.hdf5_io import save, load
import astropy_hdf5io  # registers all serializers including MeanElementSetT

_MODULE_DIR = pathlib.Path(__file__).parent # To find pre-recorded file sentinel3a.h5 in this directory

############################################################
## Observation demos
############################################################

############### Earth locations

eloc = Munch()

eloc.mcd = coord.EarthLocation.of_site('McDonald Observatory')
eloc.mcdsv = tell.site_state(eloc.mcd, demoa.propn.ephem.time, "McDonald")
eloc.mcdsvts = eloc.mcdsv.ephemeris(False, None)   # Time series of site vectors for McDonald
eloc.cmcd = tell.hcat(demoa.propn.ephem, eloc.mcdsvts) # Ephemeris table with additional columns for McDonald site vector

eloc.kickapoo = tell.earthloc(
    tell.lla(33.552361*u.deg, -98.763839*u.deg, 0*u.m)
)
carbarn_lla = tell.lla(38.87206*u.deg, -77.01748*u.deg, 13.0*u.m)
eloc.carbarn = tell.earthloc(carbarn_lla, ellipsoid="iers2010")
eloc.carbarn_lst_newyear = tell.siderealtime(newyear, eloc.carbarn)

# A location is not a visibility station until it has a name and threshold.
eloc.mcd_station = tell.observer_location(eloc.mcd, "McDonald")
eloc.kickapoo_station = tell.observer_location(eloc.kickapoo, "Kickapoo", 30*u.deg)
eloc.carbarn_station = tell.observer_location(eloc.carbarn, "Carbarn", 30*u.deg)

############### Earth observations

eobs = Munch()

# A simulated observation from carbarn
eobs.ob = tell.azelrange(255*u.deg, 80*u.deg, 1455*u.km, eloc.carbarn, newyear)
eobs.obpt = tell.observation_to_position(eobs.ob) # PositionT tagged Earth/EME2000
eobs.obret = tell.state_to_observation(eobs.obpt, eloc.carbarn)

# A full state also yields range rate; its frame is respected.
demoa.propn.obs_carbarn = tell.state_to_observation(demoa.propn.pvt, eloc.carbarn)

############### Satellite visibility from ground observers

demod = Munch() # Example with SGP4 propagation
demod.sentinel3A = load(_MODULE_DIR / 'sentinel3a.h5')
demod.mcd_cb_vis = Munch() # Visibility from McDonald and Carbarn
demod.mcd_cb_vis.ev = {'altitude': 125.0*u.km, 'eclipse': [], \
                       'visibility': [eloc.mcd_station, eloc.carbarn_station]}
demod.mcd_cb_vis.prep = tell.prepare(demod.sentinel3A, 1*u.day, demod.mcd_cb_vis.ev)
demod.mcd_cb_vis.mcdonald = demod.mcd_cb_vis.prep['visibility']['McDonald'] # McDonald visibility transitions
demod.mcd_cb_vis.carbarn = demod.mcd_cb_vis.prep['visibility']['Carbarn'] # Carbarn visibility transitions
demod.mcd_cb_vis.ephempvt = tell.propagate(demod.mcd_cb_vis.prep, np.linspace(0.25*u.hour, 8*u.hour, 32), output='pvt')
demod.mcd_cb_vis.ephem = tell.propagate(demod.mcd_cb_vis.prep, np.linspace(0.25*u.hour, 8*u.hour, 32))
demod.mcd_ecl = Munch()  # Visibility from McDonald and eclipses
demod.mcd_ecl.ev = {'altitude': 125.0*u.km, 'eclipse': [True, True], \
                    'visibility': [eloc.mcd_station]}
demod.mcd_ecl.prep = tell.prepare(demod.sentinel3A, 1*u.day, demod.mcd_ecl.ev)
demod.mcd_ecl.mcdonald = demod.mcd_ecl.prep['visibility']['McDonald'] # McDonald visibility transitions
demod.mcd_ecl.suntrans = demod.mcd_ecl.prep['sun transition']
demod.mcd_ecl.ephem = tell.propagate(demod.mcd_ecl.prep, np.linspace(0.25*u.hour, 8*u.hour, 32))

############ Upward transitions not present

demoa.propn.vis = Munch() # Example with numerical propagation defined in demoa
demoa.propn.vis.events = {'altitude': 125.0*u.km, 'eclipse': [], \
                         'visibility': [eloc.mcd_station]}
demoa.propn.vis.result = tell.propagate(
    demoa.init.pvt, np.linspace(0.25*u.hour, 8*u.hour, 32),
    events=demoa.propn.vis.events, propagator='numerical', output='pvt')
demoa.propn.vis.ephem = demoa.propn.vis.result.ephemeris()
demoa.propn.vis.mcdonald = demoa.propn.vis.result.events['visibility']['McDonald']
