# Configuration file for the Sphinx documentation builder.
# pip install sphinx sphinx-rtd-theme sphinx-astropy sphinx-automodapi \
#             sphinx-changelog sphinx-design sphinxcontrib-globalsubs \
#             myst-nb jupytext matplotlib ipython pydata-sphinx-theme

import os
import sys
from sphinx_astropy.conf.v2 import *
from importlib.metadata import version as _distribution_version

# Compute project root relative to this conf.py file (docs/source/ -> project_root)
project_root = os.path.abspath("../..")

if project_root not in sys.path:
    sys.path.insert(0, project_root)

# -- Project information -----------------------------------------------------
project = 'Tellurion'
copyright = '2026, Liam M. Healy'
author = 'Liam M. Healy'
release = _distribution_version("tellurion")
version = release

# -- General configuration ---------------------------------------------------
extensions = [
    'sphinx.ext.autodoc',        # Auto-generate docs from docstrings
    'sphinx.ext.napoleon',       # Support for numpy-style docstrings
    'sphinx.ext.intersphinx',    # Link to other project docs (like AstroPy)
    'sphinx.ext.viewcode',       # Add links to source code
    'sphinx.ext.mathjax',        # Render math equations
    'sphinx.ext.todo',
    'sphinx.ext.coverage',
    'sphinx_automodapi.automodapi',  # AstroPy's API doc generator
    'sphinx_automodapi.smart_resolver',
    'sphinx_changelog',
    'sphinx_llms_txt',           # llms.txt and llms-full.txt, for AI assistants
    'sphinx_copybutton',
    'sphinx_design',
    'sphinxcontrib.globalsubs',
    'jupyter_sphinx',            # Create in-doc example outputs
    'myst_nb',                   # Replaced nbsphinx
    'matplotlib.sphinxext.plot_directive',
    'IPython.sphinxext.ipython_console_highlighting',  # For better syntax highlighting
]

autodoc_typehints = "none"

suppress_warnings = [
    'app.add_directive',
    'app.add_node',
    'ref.python',
    'autosummary.import_cycle',
    'automodapi',
    'toc.not_included',
    'ref.ref',
    'autosummary',
    'autodoc',  # Suppress "don't know which module" warnings
    'docutils',  # Suppress the "Explicit markup ends without blank line" warning
]

# Strip Python prompts (>>> and ...) and IPy/Jupyter prompts (In [1]:) when copying
copybutton_prompt_text = r">>> |\.\.\. |\:\:\: |In \[\d*\]\: |\[\d*\]\: "
copybutton_prompt_is_regexp = True

plot_rcparams = {
    'axes.labelsize': 'large',
    'figure.figsize': (6, 6),
    'savefig.bbox': 'tight',
}
plot_apply_rcparams = True
plot_html_show_source_link = False
plot_formats = ['png', 'svg', 'pdf']

numpydoc_xref_param_type = True
numpydoc_xref_aliases = {
    'Quantity': ':class:`~astropy.units.Quantity`',
}

intersphinx_mapping = {
    'python': ('https://docs.python.org/3/', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
    'scipy': ('https://docs.scipy.org/doc/scipy/', None),
    'matplotlib': ('https://matplotlib.org/stable/', None),
    'astropy': ('https://docs.astropy.org/en/stable/', None),
}

# -- myst-nb & Jupytext Configuration ----------------------------------------
source_suffix = {
    '.rst': 'restructuredtext',
    '.ipynb': 'myst-nb',
    '.md': 'myst-nb',
    '.py': 'myst-nb',
}

myst_heading_anchors = 3  # Automatically creates anchors for h1, h2, and h3 headers
myst_enable_extensions = ["dollarmath"]

jupytext_custom_formats = {
    ".py": "jupytext.reads(RST_TEXT, format_name='percent')",
}

# Ensure MyST-NB recognizes jupytext percent files
nb_custom_formats = {
    ".py": ["jupytext.reads", {"fmt": "py:percent"}]
}

nb_kernel_args = ["--transport=ipc"]
nb_execution_mode = 'auto'
# Widgets need a kernel, which the built pages don't have: show their HTML
# instead, such as a Cesium viewer's page in a frame
nb_mime_priority_overrides = [
    ('html', 'application/vnd.jupyter.widget-view+json', None),
]
nb_execution_timeout = 180
# Fail the build when a tutorial raises (#87)
nb_execution_raise_on_error = True

# Napoleon settings for numpy-style docstrings
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_param = False
napoleon_use_ivar = True

# Automodapi settings
numpydoc_show_class_members = False

# llms.txt lists the pages, and llms-full.txt holds the source of all of them in
# one file, for AI assistants (see ai_assistants.rst). Links in llms.txt are
# absolute, built on html_baseurl, which Read the Docs gives for each version.
html_baseurl = os.environ.get(
    'READTHEDOCS_CANONICAL_URL',
    'https://tellurion.readthedocs.io/en/production/',
)
llms_txt_exclude = ['conf', 'contributing']  # not about using Tellurion
llms_txt_title = 'Tellurion'
llms_txt_summary = (
    'Tellurion is a Python package for astrodynamics: orbits, propagation, '
    'ground stations and transfers, computed by Orekit, with AstroPy units and '
    'times. Read "Using Tellurion with an AI Assistant" first for the '
    'conventions, then "How do I…?" for the call that meets a goal.'
)

templates_path = ['_templates']
# Tutorials listed here are not published: not built, not synced to Colab and
# not run by tests/test_tutorials.py (see tools/tutorials.py). Use it for a
# tutorial kept in the repository while it is rewritten.
exclude_patterns = []

# -- Options for HTML output -------------------------------------------------
html_theme = 'pydata_sphinx_theme'
html_static_path = ['_static']
# Pages that the examples write while the docs build, such as the Cesium
# page's live viewer, saved with CesiumViewer.save_html into _pages beside
# this file; copied to the root of the built site. The examples' kernels
# run from wherever Sphinx was started, so they find the folder through the
# environment, which they inherit; run anywhere else, they write to a
# temporary folder. myst-nb also runs this file as a notebook, without
# __file__, from this folder.
_here = os.path.dirname(os.path.abspath(globals().get('__file__', 'conf.py')))
os.makedirs(os.path.join(_here, '_pages'), exist_ok=True)
os.environ['TELLURION_DOCS_PAGES'] = os.path.join(_here, '_pages')
html_extra_path = ['_pages']
html_theme_options = dict(globals().get('html_theme_options', {}))
html_theme_options['secondary_sidebar_items'] = []
html_theme_options['show_toc_level'] = 4
# The section navigation nests the current page's headings under it
# (_templates/sidebar-nav-bs.html), so there is no separate page TOC
html_sidebars = {
    '**': ['sidebar-nav-bs'],
}

autodoc_default_options = {
    'members': True,
    'undoc-members': True,
    'show-inheritance': True,
}

autodoc_mock_imports = []

# Configure automodapi
automodapi_toctreedirnm = 'api'
automodsumm_writereprocessed = False
automodapi_writereprocessed = False
autosummary_generate = False

nitpicky = False


def _nest_page_toc(app, pagename, templatename, context, doctree):
    """Nest the current page's headings under it in the section navigation.

    pydata-sphinx-theme's sidebar lists page titles only: it removes links to
    headings on a page. This wraps its generate_toctree_html, which the
    sidebar template calls, to put the page's own table of contents (Sphinx's
    ``toc``) under the page's entry, which the theme links as ``href="#"``.
    """
    generate = context.get("generate_toctree_html")
    local = context.get("toc")
    if generate is None or not local:
        return

    def generate_with_page_toc(kind, *args, **kwargs):
        html = generate(kind, *args, **kwargs)
        if kind != "sidebar":
            return html
        from bs4 import BeautifulSoup  # a pydata-sphinx-theme dependency

        soup = BeautifulSoup(str(html), "html.parser")
        current = soup.find("a", href="#")
        top = BeautifulSoup(local, "html.parser").find("li")
        sections = top.find("ul") if top is not None else None
        if current is None or sections is None:
            return html
        entry = current.find_parent("li")
        level = next(
            (int(c[len("toctree-l"):]) for c in entry.get("class", [])
             if c.startswith("toctree-l") and c[len("toctree-l"):].isdigit()),
            1,
        )

        # Give the headings the theme's classes for their depth, so they are
        # indented and styled like the entries above them
        def classify(ul, depth):
            for li in ul.find_all("li", recursive=False):
                li["class"] = [f"toctree-l{depth}"]
                for child in li.find_all("ul", recursive=False):
                    classify(child, depth + 1)

        classify(sections, level + 1)
        entry.append(sections)
        return str(soup)

    context["generate_toctree_html"] = generate_with_page_toc


def setup(app):
    # After the theme's own html-page-context handler, which adds
    # generate_toctree_html to the context
    app.connect("html-page-context", _nest_page_toc, priority=900)
