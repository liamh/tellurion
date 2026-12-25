# Tellurion web app experiments

Experimental [Streamlit](https://streamlit.io) apps built on Tellurion. Not part of the package, its tests or its documentation.

## Orbit explorer

`orbit_explorer.py` is a single page:

- **Sidebar:** pick a sample orbit, or enter Keplerian elements and an epoch. Then choose the propagator (numerical or Keplerian), the gravity field, optional drag, the duration and the step.
- **Main area:**
  - the orbit's period, size and shape;
  - a ground track on a world map;
  - altitude over time;
  - the states as a table, downloadable as CSV;
  - the Tellurion code that produces these results.

Run it from the repository root, in an environment with Tellurion and Streamlit installed:

```shell
python webapp/run.py
```

Streamlit options go after it, for example `python webapp/run.py --server.port 8600`. By default Streamlit listens on every network interface. To keep the app on this computer only, add `--server.address localhost`.

### Why `run.py` instead of `streamlit run`
Streamlit runs each session's script in a worker thread.

- **The problem:** if the first Orekit call happens there, the JVM starts in that thread, and the thread then keeps the process from exiting. The server hangs on Ctrl+C.
- **The fix:** `run.py` starts Orekit in the main thread before handing over to Streamlit. Worker threads then attach to the JVM as daemon threads, and Ctrl+C stops the server.

`streamlit run webapp/orbit_explorer.py` also works, but may need a second Ctrl+C or a kill to stop.

### Notes
- Propagations are cached on their inputs (`st.cache_data`), so going back to an earlier choice is instant.
- The ground track is drawn with Altair in an equirectangular projection: one world, from −180° to 180°. The land outlines are loaded from the vega-datasets CDN, so the map needs an internet connection.
