.. _credentials:

Accounts and Credentials
========================

Some online data providers need an account:

.. list-table::
   :header-rows: 1

   * - Provider
     - Used by
     - Credentials
     - Environment variables
   * - ``"spacetrack"``: `Space-Track <https://www.space-track.org>`_
     - :doc:`spacetrack`
     - ``identity`` (username or email) and ``password``
     - ``SPACETRACK_IDENTITY``, ``SPACETRACK_PASSWORD``
   * - ``"geonames"``: `GeoNames <https://www.geonames.org>`_
     - ``tell.location`` (deprecated)
     - ``userid``
     - ``GEONAMES_USERID``
   * - ``"cesium_ion"``: `Cesium ion <https://ion.cesium.com>`_
     - :doc:`viz`, with ``imagery="ion"``
     - ``token``
     - ``CESIUM_ION_TOKEN``

All of them find their credentials the same way, in this order:

1. an explicit argument, such as ``stclient=`` for Space-Track or
   ``ion_token=`` for the Cesium viewer;
2. credentials set for the current context with :func:`tellurion.credentials`;
3. credentials set for the process with :func:`tellurion.set_credentials`;
4. the environment variables;
5. a prompt, but only in an interactive session: a Jupyter, IPython or Colab
   kernel, or a script's main thread reading from a terminal;
6. otherwise :class:`~tellurion.CredentialsError`, which says how to supply
   them, instead of waiting for an answer no one can give.

Which to use depends on where Tellurion runs.

In a Notebook or at a Terminal
------------------------------

Nothing needs setting up. The first call that needs an account asks for
it, and the answer is kept for the rest of the session; a password or token
is read without being shown. To avoid being asked in every session, set the
environment variables, for example in your shell's profile:

.. code-block:: bash

    export SPACETRACK_IDENTITY=me@example.edu
    export SPACETRACK_PASSWORD=...

Don't type a password into a notebook cell: notebooks are easily shared.

In a Script, Scheduled Job or CI Run
------------------------------------

A process with no one to answer a prompt reads the environment variables,
for example from a CI system's secrets. If they're missing, the call raises
:class:`~tellurion.CredentialsError` at once, naming the variables to set.

In a Web App Using One Account
------------------------------

A web app, such as a Streamlit app, isn't interactive: its users can't
answer a prompt on the server, and Tellurion doesn't ask. Set the
environment variables on the server, or pass the credentials from the
app's own secrets store once, at startup:

.. not run: needs a Cesium ion account and a Streamlit app

.. code-block:: python

    import streamlit as st
    import tellurion as tell

    tell.set_credentials("cesium_ion", **st.secrets["cesium_ion"])

Every user of the app then shares that account, so check that the provider's
terms allow it. They differ:

- **Space-Track** accounts aren't to be shared: each user needs their own. Use
  the next section's way instead. To share one, such as with a class, ask
  `Space-Track <https://www.space-track.org>`_ for permission first.
- **Cesium ion** tokens reach each user's browser, and those with only public
  scopes are safe there. Make one for the app alone, and limit it to the app's
  address; see `Cesium's guide to tokens
  <https://cesium.com/learn/ion/cesium-ion-access-tokens/>`_.

In a Web App Where Each User Has an Account
-------------------------------------------

When each user signs in with their own account, collect the credentials in
the app's own form, and use them for that user's calls only:

.. not run: needs a Space-Track account

.. code-block:: python

    with tell.credentials("spacetrack", identity=user_id, password=user_password):
        elsets = tell.spacetrack_latest([25544])

The credentials apply only inside the ``with`` block, in the thread or
async task running it, so users whose requests run at the same time each
use their own. Space-Track clients are kept per account, so users never
share a login.

Deprecated
----------

These still work, with a ``DeprecationWarning``:

- an ``stclient`` defined in the ``__main__`` module, such as in a Python
  startup file: set the environment variables, or call
  :func:`tellurion.set_credentials`;
- setting ``tellurion.core.geonames.userid``: the same. ``tell.userid``
  never changed the userid used.

API Reference
-------------

.. autofunction:: tellurion.set_credentials

.. autofunction:: tellurion.credentials

.. autoexception:: tellurion.CredentialsError
