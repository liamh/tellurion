.. _api:

#############
API Reference
#############

Tellurion is intended to be used from a single top-level import::

   import tellurion as tell

The public interface is exposed on ``tell.*``.

Core State and Time
===================

* :func:`tellurion.abstime`
* :func:`tellurion.pvtcart`
* :class:`tellurion.PositionT`
* :class:`tellurion.PositionVelocityT`
* :func:`tellurion.lla`
* :func:`tellurion.geodetic_to_earth_fixed`
* :func:`tellurion.earth_fixed_to_geodetic`
* :func:`tellurion.transform_state`
  
      
Orbital Elements
================

* :func:`tellurion.kepler`
* :func:`tellurion.equinoctial`
* :func:`tellurion.circular`
* :func:`tellurion.elementval`

Propagation and Force Models
=============================

* :func:`tellurion.prepare`
* :func:`tellurion.propagate`
* :class:`tellurion.ForceEnvironment`
* :class:`tellurion.DragOptions`
* :func:`tellurion.setgravity`
* :func:`tellurion.dragforce`

Earth Observations
==================

* :func:`tellurion.azelrange`
* :func:`tellurion.state_to_observation`
* :func:`tellurion.observation_to_position`
* :func:`tellurion.observation_to_state`
* :func:`tellurion.site_state`
* :func:`tellurion.observer_location`
* :func:`tellurion.is_station`

Lambert and Transfer Analysis
=============================

* :func:`tellurion.lambert`

Structured Quantity Utilities
=============================

* :func:`tellurion.make_quantity`
* :func:`tellurion.change_units`
* :func:`tellurion.hstack`
* :func:`tellurion.vstack`
* :func:`tellurion.quantity_to_dict`
* :func:`tellurion.quantity_to_array`
