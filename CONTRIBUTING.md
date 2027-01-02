# Contributing to Tellurion

This guide covers how changes are made and checked, and where examples and
tutorials go. For installing Tellurion itself, see the
[installation guide](https://tellurion.readthedocs.io/en/production/installation.html).

## Branches and pull requests

- Work on a branch from `develop`, and open pull requests against `develop`.
  `production` holds releases;
  [RELEASE.md](https://github.com/liamh/tellurion/blob/develop/RELEASE.md)
  describes how a release is made.
- Refer to the issue a pull request works on. Use a closing keyword
  (`Closes #N`) only if it finishes the issue.
- Add a bullet to `CHANGELOG.md` under **[Unreleased]**, in the right
  section (Added, Changed, Removed, Fixed). Mark a change that breaks the
  public API as **Breaking**.

## Setting up and checking

Install from a checkout with the development extra, and the pre-commit
hooks:

```bash
pip install -e ".[dev]"
pre-commit install
```

Before opening a pull request, run:

```bash
ruff check tellurion tests
ruff format --check tellurion tests
pytest                       # everything, including the tutorials
pytest -m "not slow"         # a quick check, under 2 minutes: no tests over about 5 s
pytest -m "not tutorials"    # without the slow tutorial runs
pytest tests/test_user_guide.py   # only the user guide's examples
pytest -m browser            # the Cesium viewer in headless Firefox (see below)
cd docs && python -m sphinx -M html source build -E   # the documentation
```

GitHub Actions runs Ruff and the tests marked `not tutorials` on pull requests
and on pushes to `develop`, with Python 3.11 and 3.13. The Read the Docs build
executes the published tutorials.

The browser tests (`tests/test_viz_browser.py`) open pages saved from
the Cesium viewer in headless Firefox and check that the globe loads with
no errors, shows every object, and moves the satellite as the clock runs.
They're skipped unless run with `-m browser`, need network access to
download CesiumJS, and need Playwright's Firefox once:
`python -m playwright install firefox` (about 330 MB). Run them after
changing `tellurion/viz/static/`, which no other test exercises in a
browser.

Ruff checks only `tellurion/` and `tests/`, as the `lint` workflow does.
Don't run `ruff format` on the tutorials: it rewrites their Colab
`#@title` line. The documentation build runs every tutorial; it should
finish without warnings.

Write documentation, comments and messages in US English: *meter*,
*center*, *behavior*, *maneuver*, *organize*.

## Conventions that vary

Astrodynamics software, standards and books often differ in a sign, a factor,
a frame or a name. Where they do:

- **Follow Orekit's convention.**
- **Document how others differ**, in the user guide, where the quantity is
  explained. Say which convention Tellurion uses, which ones others use, such as
  CCSDS, GMAT or ODTK, and how to convert from them. Check each against its
  source.

For example, two-way range is half of the round trip in Orekit, and so in
Tellurion, but the whole of it in GMAT. A student who doesn't know that is wrong
by a factor of two.

## Where examples go

Everything runnable is a Jupytext percent-format `.py` file, or code in the
documentation. No notebook (`.ipynb`) is committed, and nothing runnable
goes inside the `tellurion/` package.

| What | Where |
|---|---|
| A tutorial or application: a topic worked through with explanation | `docs/source/tutorials/<topic>.py` |
| Data a tutorial reads | `docs/source/tutorials/data/` |
| A short illustration of a function or option | the user-guide page in `docs/source/` that documents it |
| A check of behavior | a test in `tests/` |
| A script that records tutorial data | `tools/` |

`demos/obsdemo.py` is the last of the old demos and stays until its
tutorials are written (#92); don't add to `demos/`.

### User-guide examples

Write a user-guide example as a `.. jupyter-execute::` block, so that it
runs. The documentation build runs it and shows its output, and
`tests/test_user_guide.py` runs it with the other tests. Both fail if it
raises.

- **One namespace per page:** a page's executed blocks run in order and
  share their variables, so a block can use what an earlier one defined.
  Define what the examples need in the first block, or in a short setup
  block, rather than relying on names the page never defines.
- **Offline:** the test blocks network access. An example that can't run,
  because it needs the network, credentials or a file the repository doesn't
  have, is a `.. code-block:: python` directly after a comment giving the
  reason:

  ```rst
  .. not run: queries JPL Horizons, which needs network access

  .. code-block:: python

      pvt = tell.horizons(...)
  ```

  The comment doesn't appear on the page, so say in the text too what the
  example needs. A test fails on any other Python example that isn't
  executed, including a `::` literal block that uses Tellurion.
- **Quick:** keep each example to a few seconds. Use a short span, a few
  samples or a smaller gravity field to show an option, rather than a run
  that takes minutes.
- **Errors on purpose:** an example that shows an error gets the `:raises:`
  option, and the test then expects it to raise.

## Writing a tutorial

Start from an existing tutorial, such as
`docs/source/tutorials/pair_separation.py`, and keep its layout:

1. **The Jupytext header**, then a Markdown cell with the title, the Colab
   badge and an introduction. The badge links to
   `https://colab.research.google.com/github/liamh/tellurion/blob/colab-notebooks/<topic>.ipynb`.
   The introduction says what the tutorial does and which tutorials it
   follows, and ends with the paragraph on running the cells.
2. **The Colab setup cell**, exactly as in the other tutorials: tagged
   `remove-cell`, so it doesn't appear in the documentation, starting with
   `#@title Install Tellurion in Colab { display-mode: "form" }`, and
   installing `"tellurion"` only when running in Colab. If the tutorial
   needs an extra, install `"tellurion[<extra>]"` instead, and add the
   extra to `.readthedocs.yaml` and `.github/workflows/ipynb-sync.yaml`.
3. **A Setup cell** with the imports, then the sections.
4. **"In practice"** with points to remember, and **"Next"** with the
   tutorials to read next and links to the user guide.

Conventions:

- **It runs as a plain script**, offline, in under a minute or so. Data
  from an online service is recorded in `data/`, with the call that
  fetched it shown in a Markdown code block and the script that recorded
  it in `tools/`. In Colab, the tutorial downloads the file from the
  `production` branch if it is missing.
- **Results are checked.** Follow a printed result with an `assert` on it,
  or compare it with a formula or a published value. These assertions
  are what make the tutorial a regression test. Don't state a number or a
  claim in the text that the code doesn't show.
- **Use the sample orbits** (`tell.sample_orbit`) when a standard orbit
  will do, and the one-step propagation API where it is clearer.
- **Link to other tutorials** with `` {doc}`Title <topic>` ``, with the
  whole link on one line, at every mention of a published tutorial,
  including "Next". Write a tutorial that isn't published yet in
  italics, and turn its mentions into links when it is published. Link
  to functions with `` {py:func}`~tellurion.name` ``, and to user-guide
  pages with full `https://tellurion.readthedocs.io/en/production/...`
  URLs. The Colab build turns the roles into links.
- **Known problems** are linked to their issue rather than worked around
  silently.

## Publishing a tutorial

- **List it in `docs/source/examples.rst`**, in its group, with its
  description and Colab and download links, and add it to the toctree.
  The tests check that every published tutorial is listed.
- **Link to it** from the user-guide page it illustrates, and from
  earlier tutorials that mention it.
- **To keep a draft unpublished**, add it to `exclude_patterns` in
  `docs/source/conf.py`. Excluded files aren't built, synced to Colab or
  tested.

`tests/test_tutorials.py` checks the setup cell, the listing and the
links, and runs each tutorial. The Colab notebooks are built from
`production` when a release is merged, so a new tutorial's Colab link
works from the next release.
