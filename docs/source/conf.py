"""Sphinx configuration for findiff documentation."""

import datetime
import os
import sys

from findiff import __version__

sys.path.insert(0, os.path.abspath("../.."))

# -- General configuration ------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.doctest",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx_reredirects",
]

# Pages that moved. GitHub Pages cannot redirect on the server, so a small
# page that forwards the browser is written at the old address.
redirects = {
    "examples": "gallery.html",
    "examples-basic": "guides/basic-derivatives.html",
    "examples-non-uniform-grids": "guides/grids.html#non-uniform-grids",
    "examples-periodic": "guides/grids.html#periodic-grids",
    "examples-polar": "guides/polar-coordinates.html",
    "examples-stencils": "guides/coefficients-and-stencils.html",
    "examples-vector-calculus": "guides/vector-calculus.html",
    "symbolic": "guides/symbolic-schemes.html",
    "guides/cookbook": "../gallery.html#differential-equations",
    "guides/non-uniform-grids": "grids.html#non-uniform-grids",
    "guides/periodic-bc": "grids.html#periodic-grids",
    "guides/boundary-conditions": "solving-pdes.html#boundary-conditions",
}

templates_path = ["_templates"]
source_suffix = ".rst"
master_doc = "index"

project = "findiff"
copyright = f"2018-{datetime.datetime.now().year}, Matthias Baer"
author = "Matthias Baer"

version = __version__
release = __version__

language = "en"

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

pygments_style = "sphinx"
highlight_language = "python"

autoclass_content = "both"

# Suppress warnings from informal type annotations in docstrings
nitpicky = False

# -- Options for HTML output ----------------------------------------------

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_css_files = ["gallery.css"]

# -- Options for LaTeX output ---------------------------------------------

latex_documents = [
    (master_doc, "findiff.tex", "findiff Documentation", "Matthias Baer", "manual"),
]

# -- Options for manual page output ---------------------------------------

man_pages = [(master_doc, "findiff", "findiff Documentation", [author], 1)]

# -- Options for Texinfo output -------------------------------------------

texinfo_documents = [
    (
        master_doc,
        "findiff",
        "findiff Documentation",
        author,
        "findiff",
        "A Python package for finite difference numerical derivatives and partial differential equations.",
        "Scientific/Engineering",
    ),
]
