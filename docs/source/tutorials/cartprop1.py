# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown] editable=true slideshow={"slide_type": ""}
# # Demonstration 

# %% [markdown] editable=true slideshow={"slide_type": ""}
# ## Setup

# %% [markdown] editable=true slideshow={"slide_type": ""}
# First, it is necessary to import packages. A `Munch` is a `Dict` that acts like a structure, so we can use dot notation. We'll use this to demonstrate different functions and keep the results organized.

# %% editable=true slideshow={"slide_type": ""}
import numpy as np
import astropy.units as u
from munch import Munch

import tellurion as tell
# Orekit-backed functions are available on tell.*

# %% [markdown] editable=true slideshow={"slide_type": ""}
# Next we define a specific epoch time `newyear` and a sequence of time steps every 5 minutes for one hour `prop5m1h`

# %% editable=true slideshow={"slide_type": ""}
newyear = tell.abstime('2025-01-01T00:00:00')
prop5m1h = np.linspace(5.0*u.minute, 60.0*u.minute, 12) # Step every 5 minutes for an hour

# %% [markdown] editable=true slideshow={"slide_type": ""}
# ## State and elements
#

# %% [markdown] editable=true slideshow={"slide_type": ""}
# Create the tree structure `demoa` to hold values; `demoa.init` will hold initial values.

# %% editable=true slideshow={"slide_type": ""}
demoa = Munch()
demoa.init = Munch()

# %% [markdown] editable=true slideshow={"slide_type": ""}
# Create a position, velocity and time, representing the __[orbital state vector](https://en.wikipedia.org/wiki/Orbital_state_vectors)__

# %% editable=true slideshow={"slide_type": ""}
demoa.init.pv = [5740.13268349, 3314.06715, 0., -2.75082684, 4.76457184, 5.50165367]
demoa.init.pvt = tell.pvtcart(demoa.init.pv, newyear)
demoa.init.pvt

# %% [markdown] editable=true slideshow={"slide_type": ""}
# Transform this into a Kepler element set and display it as a dictionary of dimensioned quantities

# %% editable=true slideshow={"slide_type": ""}
demoa.init.kep = demoa.init.pvt.kepler()  # Convert PVT to Kepler elements
demoa.init.kep.elements.to_dict()

# %% [markdown] editable=true slideshow={"slide_type": ""}
# It is often more useful to know the altitudes of perigee and apogee than just the semimajor axis and inclination; this is accomplished with the function `allplane()`, which includes other useful information such as the mean motion

# %% editable=true slideshow={"slide_type": ""}
tell.allplane(demoa.init.kep.elements.to_dict())

# %% [markdown] editable=true slideshow={"slide_type": ""}
# ## Propagation

# %% [markdown] editable=true slideshow={"slide_type": ""}
# ### Analytical Kepler propagator

# %% [markdown] editable=true slideshow={"slide_type": ""}
# Propagate the previous state using an analytical two-body propagator. A
# sequence of requested times includes the initial state by default.

# %% editable=true slideshow={"slide_type": ""}
demoa.propa = Munch()
demoa.propa.result = tell.propagate(
    demoa.init.pvt, prop5m1h, propagator='keplerian', output='pvt')
demoa.propa.pvt = demoa.propa.result.pvt()
demoa.propa.ephem = demoa.propa.result.ephemeris()
demoa.propa.ephem

# %% [markdown]
# `result.initial_state` is always available. Scalar requests omit it from the
# samples by default; `include_init=True` includes it, while
# `include_init=False` excludes it for a sequence.

# %%
scalar = tell.propagate(demoa.init.pvt, 1*u.hour, propagator='keplerian', output='pvt')
scalar_with_initial = tell.propagate(
    demoa.init.pvt, 1*u.hour, propagator='keplerian', include_init=True, output='pvt')
series_without_initial = tell.propagate(
    demoa.init.pvt, prop5m1h, propagator='keplerian', include_init=False, output='pvt')
print(scalar.initial_state.time, scalar.final_state.time)
print(len(scalar_with_initial.pvt().time), len(series_without_initial.pvt().time))

# %% [markdown] editable=true slideshow={"slide_type": ""}
# To get the full vectors, get the `'position'` or `'velocity'` columns explicitly (the suppression of the middle component of the vectors is a limitation of AstroPy that will [fixed soon](https://github.com/astropy/astropy/pull/19123)).

# %% editable=true slideshow={"slide_type": ""}
demoa.propa.ephem[3]['position']

# %% [markdown]
# Find the altitudes of perigee and apogee; because a two-body propagator is used, they only change due to the slow rotation of the coordinate system.

# %%
demoa.propa.altperapo = tell.tselements(demoa.propa.ephem, ["altper","altapo"])
demoa.propa.altperapo

# %% [markdown]
# ### Discrete states and events

# %% [markdown]
# *Discrete states* have a discrete number of values (usually two or three), usually non-numeric, that are functions of the state. For example, whether a spacecraft is eclipsed or sunlit. *Events* are transitions between states. In the example of eclipsing, there are three states, designated `u` for umbra (completely eclipsed), `p` for penumbra (partially eclipsed), and `s` for sunlit. Transitions are designated with two letters, for example, `pu` means going from penumbra into umbra. 

# %%
demoa.propa.eclipse = Munch()
demoa.propa.eclipse.events = {'altitude': 125.0*u.km, 'eclipse': [True, True], 'visibility': []}
demoa.propa.eclipse.result = tell.propagate(
    demoa.init.pvt, 8*u.hour, events=demoa.propa.eclipse.events,
    propagator='keplerian', output='pvt')
demoa.propa.eclipse.suntrans = demoa.propa.eclipse.result.events['sun transition'].ephemeris()
demoa.propa.eclipse.suntrans

# %% [markdown]
# The `[True, True]` value for `'eclipse'` requests both umbra and penumbra transitions.

# %% [markdown]
# ### Numerical propagator

# %% [markdown] editable=true slideshow={"slide_type": ""}
# The previous examples, in `demoa.propa`, used an analytic two-body (Kepler) propagator. To do propagation with perturbations, we usually need a numerical propagator. First, we start with with just the two-body force; propagation results will be saved in `demoa.propn`.

# %% editable=true slideshow={"slide_type": ""}
demoa.propn = Munch()

# %% [markdown] editable=true slideshow={"slide_type": ""}
# Direct mode returns the requested samples without keeping numerical
# interpolation steps. The table is created only when requested.

# %%
demoa.propn.result = tell.propagate(
    demoa.init.pvt, prop5m1h, propagator='numerical', mode='direct', output='pvt')

# %% [markdown]
# Propagate for 1 hour in 5 minute steps, and include the initial state in the ephemeris table; note the middle (`Y`) value for the position and velocity vectors has been elided, but it is present 

# %%
demoa.propn.ephem = demoa.propn.result.ephemeris()
demoa.propn.ephem

# %% [markdown]
# For large sample series, callback mode processes each reached sample without
# retaining the series. Use ephemeris mode instead for repeated queries at
# additional times, at the cost of storing numerical interpolation data.
# Callback mode cannot subsequently return a sample table.

# %%
def consume(state, derivatives):
    print(state.time, state.position_vector)

callback_result = tell.propagate(
    demoa.init.pvt, prop5m1h, propagator='numerical', mode='callback',
    callback=consume, include_init=False, output='pvt')
print(callback_result.final_state.time, callback_result.termination_reason)

trajectory_result = tell.propagate(
    demoa.init.pvt, prop5m1h, propagator='numerical', mode='ephemeris',
    output='pvt')
sample = trajectory_result.trajectory.at([12, 3]*u.min)
print(sample.states.time)

# %% [markdown]
# Let's look at the difference between the and numerical results using the function `magdiff()` that computes the magnitude of the difference between two vectors.

# %%
demoa.propa.andiff = tell.magdiff(demoa.propa.ephem['position'], demoa.propn.ephem['position'])
demoa.propa.andiff


# %% [markdown]
# At each of the 13 time steps, the position difference is a maximum of about 5 microns, which is very good agreement.

# %% [markdown]
# ## Data at single points

# %% [markdown]
# This section shows how to get individual states from the sampled series.

# %% [markdown]
# Find the state at step 5. The function `.pvt()` converts the ephemeris table into a `PositionVelocityT` object, and `.to_dict()` in the last step is to make the elements result easier to read.

# %%
pvt5 = demoa.propa.ephem.pvt()[5] # demoa.propa.ephem[5].pvt() would work equally well
pvt5.cartesian.to_dict()

# %% [markdown]
# Find the state at 45 minutes using the `loc` attribute of tables

# %%
demoa.propa.ephem.loc[newyear+45*u.min]

# %%
demoa.propa.at45min = demoa.propa.ephem.loc[newyear+45*u.min]
(demoa.propa.at45min['time'], demoa.propa.at45min['position'], demoa.propa.at45min['velocity'])


# %% [markdown]
# Or, you could make a `PositionVelocityT` at that time

# %%
demoa.propa.at45min.pvt().cartesian

# %% [markdown]
# ### Time series selection at a single time point

# %% [markdown]
# This section shows different ways of getting single points from time series

# %%
demoa.tssel = Munch()
demoa.tssel.pvt15m = demoa.propn.ephem[3].pvt() # PVT for 15min by index
demoa.tssel.pvt35m = demoa.propn.ephem.loc['2025-01-01 00:35:00']
demoa.tssel.pvt45m = demoa.propn.ephem.loc[tell.abstime(45*u.min, newyear)].pvt() # PVT for 45min by relative time
demoa.tssel.pvt1h = demoa.propn.ephem[-1].pvt() # PVT at the end of the ephemeris
demoa.tssel.kep1h = demoa.tssel.pvt1h.kepler()  # Convert PVT to Kepler elements


# %%
demoa.tssel.pvt15m.cartesian

# %%
demoa.tssel.pvt35m

# %%
demoa.tssel.pvt45m.cartesian

# %%
demoa.tssel.pvt1h.time

# %%
demoa.tssel.kep1h.elements.to_dict()
