# Tellurion teaching app (experimental)

A [Streamlit](https://streamlit.io) app that teaches orbital mechanics with Tellurion, using the tutorials as its guide. The design plan is in issue [#144](https://github.com/liamh/tellurion/issues/144). The app is not part of the package, its tests or its documentation.

## Run it

From the repository root, in an environment with this checkout installed, with `pip install -e ".[webapp]"`:

```shell
streamlit run webapp/streamlit_app.py --server.address localhost
```

`--server.address localhost` keeps the app on this computer. Without it, Streamlit also listens on the network.

## Layout

| File | Role |
|---|---|
| `streamlit_app.py` | Entrypoint: page settings and navigation. The sidebar sections follow the tutorials page. |
| `app_pages/` | One file per page. |
| `common.py` | Shared pieces: orbit and propagation inputs, cached propagation, the code shown in each page's Code tab, the ground-track map, and checks. |

Streamlit puts the entrypoint's directory on `sys.path`, so pages import the shared module as `import common`.

## Pages

| Section | Page | From tutorial |
|---|---|---|
| Getting started | Orbit explorer | Quickstart |
| Toolkit | Orbit selector | None: a page to try the selector on |

Each teaching page has:
- a short explanation and the key equation;
- the results, with a Code tab showing the Tellurion calls behind them;
- a check against a formula, as the tutorial does;
- "things to try" prompts;
- links to the tutorial and its Colab notebook.

## Notes

- Selectors that any app can use, such as the orbit selector, are in the package, in `tellurion.webapp`; see `docs/source/webapp.rst`.
- Propagations are cached on their inputs (`st.cache_data`), so going back to an earlier choice is instant.
- The ground track uses Altair in an equirectangular projection: one world, from −180° to 180°. The land outlines load from the vega-datasets CDN, so the map needs an internet connection.
- **Testing with `AppTest`:** with a Tellurion older than the fix in #145, a script that runs the app through `streamlit.testing.v1.AppTest` hangs at exit, unless it calls `tell.init_orekit()` in the main thread first. A Streamlit server isn't affected.
