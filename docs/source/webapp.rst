.. _webapp:

****************************
Web Apps with Streamlit
****************************

:mod:`tellurion.webapp` has standard selectors for web apps that use Tellurion,
built on `Streamlit <https://streamlit.io>`_. A selector is an input to an app:
it draws itself where it is called, lets the app's user build any number of
named items, and returns them. There is one so far, for orbits. Install it with
the ``webapp`` extra:

.. code-block:: bash

   python -m pip install "tellurion[webapp]"

``import tellurion`` doesn't import :mod:`tellurion.webapp` or Streamlit.

Choosing orbits
===============

This app lets its user make orbits, and says how high each one is an hour and a
half later. Save it as ``app.py``, and start it with ``streamlit run app.py``:

.. not run: a Streamlit app, which runs in a Streamlit server

.. code-block:: python

    import astropy.units as u
    import streamlit as st
    import tellurion as tell
    from tellurion.webapp import TELLURION_LOCK, orbit_selector

    for orbit in orbit_selector(default=["leo2"]):
        with TELLURION_LOCK:
            result = tell.propagate(orbit.given, 90 * u.min)
            altitude = tell.earth_fixed_to_geodetic(result.pvt())["altitude"]
        st.write(f"{orbit.name}: {altitude.to(u.km):.0f}")

The user can give an orbit as:

* Keplerian, equinoctial or circular elements;
* a position and velocity, in EME2000, GCRF, TEME or the Earth-fixed ITRF;
* a file: a TLE, which can also be pasted, or a CCSDS OEM;
* a request to Space-Track or JPL Horizons;
* one of the :ref:`sample orbits <sample-orbits>`.

The orbits are listed with buttons to edit and delete them, above tables of
their elements and states. The tables have osculating values; for orbits from
TLEs, the user can also show the TLE's mean elements, to compare. The arguments of
:func:`~tellurion.webapp.orbit_selector` limit the number of orbits and the ways
to give them, and choose the tables.

Each orbit returned is an :class:`~tellurion.webapp.Orbit`. Propagate its
``given``. From a TLE, that is a :class:`~tellurion.MeanElementSetT`, which
propagates with SGP4; to use another propagator, start from ``state``, its
osculating state. Its ``code`` is the Tellurion code that makes the orbit, to
show to students.

Several users at once
=====================

Streamlit runs each user's session in a thread of its own, and all of them share
one Java runtime. Tellurion is untested with threads (`#220
<https://github.com/liamh/tellurion/issues/220>`__), so hold
``tellurion.webapp.TELLURION_LOCK`` while calling it, as in the example.
Selectors hold it for their own calls. Calls then take turns, so cache slow ones
with ``st.cache_data``.

Passwords
=========

Space-Track needs an account. The selector asks for the user's own only when the
app runs on the user's computer: when the address in their browser is
``localhost``, or another loopback address such as ``127.0.0.1``. What they
enter is used for that request and not kept. If an account is already set up,
such as with the ``SPACETRACK_IDENTITY`` and ``SPACETRACK_PASSWORD`` environment
variables, the form shows its username, with dots for its password, and uses it
if they leave both empty. The password itself isn't sent to the browser.

Anywhere else, the selector doesn't fetch from Space-Track, and suggests pasting
the TLE. Whoever runs the app could read a password typed into it, and so could
others on the network if the address isn't HTTPS. Nor does it use an account
that is set up where the app runs: each user needs an account of their own, and
the app's users would be sharing that one.

API Reference
=============

.. autofunction:: tellurion.webapp.orbit_selector

.. autoclass:: tellurion.webapp.Orbit

.. autoclass:: tellurion.webapp.Satellite

.. data:: tellurion.webapp.TELLURION_LOCK

   A :class:`threading.RLock` to hold while calling Tellurion in an app.
