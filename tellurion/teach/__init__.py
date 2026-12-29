"""Teaching tools: functions that show how something works.

``import tellurion`` does not import this module; import it when you need
it::

    import tellurion.teach as teach

    teach.gravity_coefficients(4)

The main namespace, ``tellurion``, holds what you build on. A function is
here instead when its purpose is to show how something works, or how two
representations relate; when it returns something to look at, such as a
table; when nothing else in Tellurion depends on it; and when it may trade
generality or speed for clarity.

These functions may change as course material does: changes are listed in
the changelog, but without the deprecation period the main namespace
gives.
"""

from .gravity import gravity_coefficients

__all__ = ["gravity_coefficients"]
