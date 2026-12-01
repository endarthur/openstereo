"""Sphinx configuration of the OpenStereo developer guide.

Build:  python -m sphinx -b html docs/devguide docs/devguide/_build/html
PDF:    python -m sphinx -M latexpdf docs/devguide docs/devguide/_build
"""
import os
import sys
from pathlib import Path

# autodoc imports the package, including the Qt modules: no display needed
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import openstereo  # noqa: E402

project = "OpenStereo 3 developer guide"
author = "OpenStereo authors"
copyright = "OpenStereo authors, GPL-3.0-or-later"
release = openstereo.__version__
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
]
autosummary_generate = False
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_default_options = {"members": True, "show-inheritance": True}
napoleon_google_docstring = False
napoleon_numpy_docstring = True
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "matplotlib": ("https://matplotlib.org/stable", None),
}
intersphinx_timeout = 5

html_theme = "furo"
html_title = f"OpenStereo {release} developer guide"
html_static_path = ["_static"]
html_theme_options = {"source_repository": "https://github.com/spamlab-usp/openstereo/",
                      "source_branch": "main", "source_directory": "docs/devguide/"}
exclude_patterns = ["_build"]
pygments_style = "sphinx"
pygments_dark_style = "monokai"

latex_engine = "xelatex"
latex_documents = [("index", "openstereo-devguide.tex", "OpenStereo 3 developer guide", author, "manual")]
latex_use_xindy = False  # xindy is not installed everywhere; makeindex is
latex_domain_indices = False
latex_elements = {"papersize": "a4paper", "pointsize": "10pt"}


# The docstrings of the code are plain text, not reStructuredText: "|u . v|"
# would be read as a substitution. Escape the pipes, and keep the docutils
# complaints about docstring layout out of the build output (the text is
# still rendered); warnings about the .rst files of this guide are kept.
import logging  # noqa: E402


def _escape_pipes(app, what, name, obj, options, lines):
    lines[:] = [line.replace("|", "\\|") for line in lines]


class _DocstringNoise(logging.Filter):
    def filter(self, record):
        loc = str(getattr(record, "location", "") or "")
        return "docstring of" not in loc and "docstring of" not in record.getMessage()


def setup(app):
    app.connect("autodoc-process-docstring", _escape_pipes)
    logging.getLogger("sphinx").addFilter(_DocstringNoise())
