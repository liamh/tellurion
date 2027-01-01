# Astropy utilities

This folder is under review for a possible contribution to Astropy
([#24](https://github.com/liamh/tellurion/issues/24)); its current modules are:

- `quantity_utils.py`: construction, conversion, unit changes and stacking of
  quantities, including structured quantities (`hstack` and `vstack`).
- `units.py`: the revolution unit, unit mappings and angle normalization.
- `time.py`: absolute and relative time conversion and time-series utilities.
- `__init__.py`: public exports from these modules.

Importing Tellurion patches convenience methods onto Astropy classes; see the
[Astropy extensions guide](../../docs/source/astropy_extensions.rst) for the
methods and their standalone equivalents where available.

From the repository root, run the tests with:

```bash
pytest tests/test_quantity_utils.py tests/test_units.py tests/test_time.py tests/test_time_scales.py
```
