.. _teach:

Teaching Tools
==============

Most of Tellurion is for doing work: propagating orbits, converting
elements and frames, computing observations. A few functions exist instead
to show how something works, or how two representations relate. They are
in a separate module, :mod:`tellurion.teach`, so that they don't crowd the
main API. ``import tellurion`` doesn't import it; import it when you want
it:

.. jupyter-execute::

    import numpy as np
    import tellurion.teach as teach

A function belongs here when:

1. its purpose is to show how something works, or how two representations
   relate, rather than to produce results other code builds on;
2. it returns something to look at, such as a table;
3. nothing else in Tellurion depends on it;
4. it may trade generality or speed for clarity.

Teaching tools may change as course material does. Changes are listed in
the changelog, but without the deprecation period the main namespace gives.

Gravity Coefficients
--------------------

The Earth's gravitational potential is written as a sum of spherical
harmonics, with a coefficient pair :math:`C_{nm}`, :math:`S_{nm}` for each
degree :math:`n` and order :math:`m`. Textbooks use the *unnormalized*
coefficients, with the zonal terms given as :math:`J_n = -C_{n0}`; the
largest, :math:`J_2`, is the Earth's equatorial bulge. Gravity models and
propagators, Orekit among them, use *fully normalized* coefficients,
:math:`\bar C_{nm}` and :math:`\bar S_{nm}`. The two differ by a factor that
depends only on :math:`n` and :math:`m`:

.. math::

    N_{nm} = \sqrt{\frac{(2 - \delta_{0m})(2n + 1)(n - m)!}{(n + m)!}},
    \qquad C_{nm} = N_{nm} \bar C_{nm}, \quad S_{nm} = N_{nm} \bar S_{nm},

where :math:`\delta_{0m}` is 1 for :math:`m = 0` and 0 otherwise.

:func:`~tellurion.teach.gravity_coefficients` gives both forms, and the
factor, from the gravity model Tellurion propagates with (EIGEN-6S, in the
bundled Orekit data), up to the degree and order you choose:

.. jupyter-execute::

    table = teach.gravity_coefficients(4)
    table

The first row is :math:`J_2` and :math:`\bar C_{20} = -J_2 / \sqrt{5}`:

.. jupyter-execute::

    j2 = -table["C"][0]
    print(f"J2 = {j2:.7e}, C20 normalized = {table['C_normalized'][0]:.7e}, "
          f"-J2/sqrt(5) = {-j2 / np.sqrt(5):.7e}")

The table's ``meta`` gives the model's gravitational parameter and
equatorial radius, which go with its coefficients, its tide system, and
the time it was evaluated at; the model's coefficients drift slowly, and
``time=`` evaluates them at another time:

.. jupyter-execute::

    table.meta

Why Propagators Normalize
~~~~~~~~~~~~~~~~~~~~~~~~~

The factor :math:`N_{nm}` shrinks enormously as the order rises, because of
the factorials: at degree 86 it reaches about :math:`10^{-154}`. The
normalized coefficients stay near the size of the features they describe,
but the unnormalized ones carry the factor's range, until they lose
precision in floating point. ``gravity_coefficients`` stops at degree 86,
the last at which the two forms agree to :math:`10^{-12}`:

.. jupyter-execute::

    try:
        teach.gravity_coefficients(90)
    except ValueError as error:
        print(error)

The :doc:`tutorials/gravity_coefficients` tutorial works this through,
up to the degrees where even the factor is too small for a float, and why
gravity models are published, and propagators work, in normalized form.

Reference
---------

.. automodule:: tellurion.teach
   :no-members:

.. autofunction:: tellurion.teach.gravity_coefficients
