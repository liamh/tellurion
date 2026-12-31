# Geographic locations and observations

import pathlib
import astropy.coordinates as coord
import numpy as np
import astropy.units as u
from munch import Munch

import tellurion as tell
from tellurion import od
from importlib.resources import files
from fsc.hdf5_io import save, load
import astropy_hdf5io  # registers all serializers including MeanElementSetT

_MODULE_DIR = pathlib.Path(__file__).parent.parent / 'docs' / 'source' / 'tutorials' / 'data' # pre-recorded sentinel3a.h5, shared with the SGP4 tutorial

# The initial state and numerical propagation the observation demos use,
# formerly defined in demos/propdemo.py
newyear = tell.abstime('2025-01-01T00:00:00')
prop5m1h = np.linspace(5.0*u.minute, 60.0*u.minute, 12)  # Step every 5 minutes for an hour

demoa = Munch()
demoa.init = Munch()
demoa.init.pvt = tell.pvtcart(np.array([5740.13268349, 3314.06715, 0.,
                                        -2.75082684, 4.76457184, 5.50165367]), newyear)
demoa.propn = Munch()
demoa.propn.gen = tell.prepare(demoa.init.pvt, 1*u.day)
demoa.propn.ephem = tell.propagate(demoa.propn.gen, prop5m1h, True)  # Include the initial state
demoa.propn.pvt = tell.propagate(demoa.propn.gen, prop5m1h, True, output='pvt')

############################################################
## Observation demos
############################################################

############### Ground stations

eloc = Munch()

eloc.mcd = tell.Station(coord.EarthLocation.of_site('McDonald Observatory'), "McDonald")
eloc.mcdsv = tell.site_state(eloc.mcd, demoa.propn.ephem.time)
eloc.mcdsvts = eloc.mcdsv.ephemeris(False, None)   # Time series of site vectors for McDonald
eloc.cmcd = tell.hcat(demoa.propn.ephem, eloc.mcdsvts) # Ephemeris table with additional columns for McDonald site vector

eloc.kickapoo = tell.Station(tell.lla(33.552361*u.deg, -98.763839*u.deg, 0*u.m),
                             "Kickapoo", 30*u.deg)
eloc.carbarn = tell.Station(tell.lla(38.87206*u.deg, -77.01748*u.deg, 13.0*u.m),
                            "Carbarn", 30*u.deg)
eloc.carbarn_lst_newyear = tell.siderealtime(newyear, eloc.carbarn)

############### Earth observations

eobs = Munch()

# A simulated observation from carbarn
eobs.ob = od.Measurements(newyear, eloc.carbarn, azim=255*u.deg, elev=80*u.deg, range=1455*u.km)
eobs.obpt = tell.observation_to_position(eobs.ob) # PositionT tagged Earth/EME2000
eobs.obret = tell.state_to_observation(eobs.obpt, eloc.carbarn)

# A full state also yields range rate; its frame is respected.
demoa.propn.obs_carbarn = tell.state_to_observation(demoa.propn.pvt, eloc.carbarn)

############### Satellite visibility from ground observers

demod = Munch() # Example with SGP4 propagation
demod.sentinel3A = load(_MODULE_DIR / 'sentinel3a.h5')
demod.mcd_cb_vis = Munch() # Visibility from McDonald and Carbarn
demod.mcd_cb_vis.ev = {'altitude': 125.0*u.km, 'eclipse': [], \
                       'visibility': [eloc.mcd, eloc.carbarn]}
demod.mcd_cb_vis.prep = tell.prepare(demod.sentinel3A, 1*u.day, demod.mcd_cb_vis.ev)
demod.mcd_cb_vis.mcdonald = demod.mcd_cb_vis.prep['visibility']['McDonald'] # McDonald visibility transitions
demod.mcd_cb_vis.carbarn = demod.mcd_cb_vis.prep['visibility']['Carbarn'] # Carbarn visibility transitions
demod.mcd_cb_vis.ephempvt = tell.propagate(demod.mcd_cb_vis.prep, np.linspace(0.25*u.hour, 8*u.hour, 32), output='pvt')
demod.mcd_cb_vis.ephem = tell.propagate(demod.mcd_cb_vis.prep, np.linspace(0.25*u.hour, 8*u.hour, 32))
demod.mcd_ecl = Munch()  # Visibility from McDonald and eclipses
demod.mcd_ecl.ev = {'altitude': 125.0*u.km, 'eclipse': [True, True], \
                    'visibility': [eloc.mcd]}
demod.mcd_ecl.prep = tell.prepare(demod.sentinel3A, 1*u.day, demod.mcd_ecl.ev)
demod.mcd_ecl.mcdonald = demod.mcd_ecl.prep['visibility']['McDonald'] # McDonald visibility transitions
demod.mcd_ecl.suntrans = demod.mcd_ecl.prep['sun transition']
demod.mcd_ecl.ephem = tell.propagate(demod.mcd_ecl.prep, np.linspace(0.25*u.hour, 8*u.hour, 32))

############ Upward transitions not present

demoa.propn.vis = Munch() # Example with numerical propagation defined in demoa
demoa.propn.vis.events = {'altitude': 125.0*u.km, 'eclipse': [], \
                         'visibility': [eloc.mcd]}
demoa.propn.vis.result = tell.propagate(
    demoa.init.pvt, np.linspace(0.25*u.hour, 8*u.hour, 32),
    events=demoa.propn.vis.events, propagator='numerical', output='pvt')
demoa.propn.vis.ephem = demoa.propn.vis.result.ephemeris()
demoa.propn.vis.mcdonald = demoa.propn.vis.result.events['visibility']['McDonald']
