# Web app toolkit

Standard selectors for Tellurion web apps, built on Streamlit ([#381](https://github.com/liamh/tellurion/issues/381)). It isn't part of the `tellurion` package.

| Selector | State |
|---|---|
| `orbit_selector` | Built |
| Stations, forces, output | To come |

## Using a selector

Call it where it should appear. It returns what the user has made so far:

```python
import astropy.units as u
import numpy as np
import tellurion as tell
from toolkit import TELLURION_LOCK, orbit_selector

for orbit in orbit_selector(default=["leo2"]):
    with TELLURION_LOCK:
        result = tell.propagate(orbit.given, np.arange(0, 90, 1) * u.min)
```

| `orbit_selector` option | Effect |
|---|---|
| `key` | Tells two selectors apart. Pages that use the same key share their orbits. |
| `limit` | The most orbits allowed. Any number by default. |
| `sources` | Which of `"elements"`, `"state"`, `"file"`, `"provider"` and `"sample"` to offer |
| `satellite` | Whether to offer mass, area and drag coefficient |
| `tables` | Which of `"keplerian"`, `"equinoctial"`, `"circular"` and `"state"` to show at first |
| `choose_tables` | Whether the user can show and hide those tables. Yes by default. |
| `default` | Sample orbits to start with |

Each `Orbit` has its `name`; the orbit as it was `given`, to propagate; its osculating `state` at epoch, in EME2000; the `satellite`; and the `code` that makes it. A TLE's `given` propagates with SGP4; use `state` to start another propagator from it.

## What the selectors share

- **`collection`** keeps the list of named items, with the buttons to add, edit and delete them. A new selector supplies only the form for one item and the function that makes it.
- **The form opens in a dialog,** so that a selector fits in a sidebar or a narrow column. Mistakes are shown in the form, which stays open.
- **`TELLURION_LOCK`:** Streamlit runs each user's session in a thread, all sharing one Java runtime, and Tellurion is untested with threads (#220). Hold the lock while calling Tellurion.
- **Passwords** aren't kept with an item, and don't appear in its code.
