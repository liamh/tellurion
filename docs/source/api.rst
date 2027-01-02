.. _api:

#############
API Reference
#############

Tellurion is intended to be used from a single top-level import:

.. jupyter-execute::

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
  
      
Orbital Elements
================

* :func:`tellurion.kepler`
* :func:`tellurion.equinoctial`
* :func:`tellurion.circular`
* :func:`tellurion.elementval`
* :func:`tellurion.element_type`
* :func:`tellurion.sample_orbit`
* :data:`tellurion.SAMPLE_ORBITS`

Propagation and Force Models
=============================

* :func:`tellurion.prepare`
* :func:`tellurion.propagate`
* :class:`tellurion.ForceEnvironment`
* :class:`tellurion.DragOptions`
* :func:`tellurion.setgravity`
* :func:`tellurion.dragforce`

Ground Stations and Observations
================================

* :class:`tellurion.Station`
* :func:`tellurion.geoid_height`
* :func:`tellurion.site_state`
* :func:`tellurion.siderealtime`
* :func:`tellurion.ut1_utc`
* :func:`tellurion.with_ut1`
* :func:`tellurion.state_to_observation`
* :func:`tellurion.observation_to_position`

Orbit Determination
===================

Import :mod:`tellurion.od` separately (see :doc:`od` and
:doc:`iod`).

* :class:`tellurion.od.Measurements`
* :func:`tellurion.od.simulate`
* :func:`tellurion.od.fit`
* :class:`tellurion.od.Fit`
* :class:`tellurion.od.Covariance`
* :func:`tellurion.od.kalman`
* :class:`tellurion.od.Filtered`
* :func:`tellurion.od.gauss`
* :func:`tellurion.od.gooding`
* :func:`tellurion.od.laplace`
* :func:`tellurion.od.gibbs`
* :func:`tellurion.od.herrick_gibbs`

Online Data and Credentials
===========================

* :func:`tellurion.orekit_data_info`
* :func:`tellurion.update_orekit_data`
* :func:`tellurion.spacetrack_latest`
* :func:`tellurion.spacetrack_history`
* :func:`tellurion.spacetrack_query`
* :func:`tellurion.set_credentials`
* :func:`tellurion.credentials`
* :class:`tellurion.CredentialsError`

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

Plotting
========

Optional; import :mod:`tellurion.plot` separately (see :doc:`plot`).

* :func:`tellurion.plot.plot_elements`
* :func:`tellurion.plot.plot_groundtrack`
* :func:`tellurion.plot.plot_parametric`
* :func:`tellurion.plot.plot_skytrack`
* :func:`tellurion.plot.plot_observations`
* :func:`tellurion.plot.plot_access`
* :func:`tellurion.plot.animate_groundtrack`
* :func:`tellurion.plot.animate_skytrack`
* :func:`tellurion.plot.animate_tracks`
* :func:`tellurion.plot.plot_orbit3d`
* :func:`tellurion.plot.animate_orbit3d`
* :func:`tellurion.plot.player`
* :func:`tellurion.plot.split_at_antimeridian`
* :func:`tellurion.plot.visibility_circle`

Cesium
======

Optional; import :mod:`tellurion.viz` separately (see :doc:`viz`).

* :func:`tellurion.viz.show`
* :class:`tellurion.viz.CesiumViewer`
* :func:`tellurion.viz.czml`
* :func:`tellurion.viz.czml_document`
* :func:`tellurion.viz.write_czml`

Teaching Tools
==============

Optional; import :mod:`tellurion.teach` separately (see :doc:`teach`).
Functions that show how something works, rather than ones to build on.

* :func:`tellurion.teach.gravity_coefficients`
* :func:`tellurion.teach.siderealtime`
* :func:`tellurion.teach.body_position`
* :func:`tellurion.teach.solar_illumination`
* :func:`tellurion.teach.station_axes`
* :class:`tellurion.teach.StationAxes`
* :func:`tellurion.teach.look_direction`
* :func:`tellurion.teach.station_geometry`
* :class:`tellurion.teach.StationGeometry`
* :class:`tellurion.teach.StationGlobe`

The Astropy way, :mod:`tellurion.teach.astropy_way` (see :doc:`astropy_way`):

* :func:`tellurion.teach.astropy_way.orekit_earth_orientation`
* :func:`tellurion.teach.astropy_way.orekit_iers`
* :func:`tellurion.teach.astropy_way.siderealtime`
* :func:`tellurion.teach.astropy_way.station_location`
* :func:`tellurion.teach.astropy_way.site_state`
* :func:`tellurion.teach.astropy_way.state_to_observation`
* :func:`tellurion.teach.astropy_way.topocentric_radec`
* :func:`tellurion.teach.astropy_way.body_position`
* :func:`tellurion.teach.astropy_way.orekit_body_position`
* :func:`tellurion.teach.astropy_way.transform_teme`
* :func:`tellurion.teach.astropy_way.leap_seconds`
