Getting started
===============

Requirements
------------

* Python 3.10 or newer (the CI tests 3.10, 3.12 and 3.13 on Linux, Windows
  and macOS; the portable packages ship Python 3.12).
* numpy, matplotlib and PySide6-Essentials. Nothing else: no SciPy, GDAL or
  openpyxl. Their jobs are done by small modules of the program itself
  (:mod:`openstereo.core.distributions`, :mod:`openstereo.core.vector_io`,
  :mod:`openstereo.core.xlsx`). A new dependency is a significant decision:
  the portable packages have no pip, so every library must be bundled.

Setting up
----------

.. code-block:: bash

   git clone https://github.com/spamlab-usp/openstereo.git
   cd openstereo
   python -m venv .venv && source .venv/bin/activate      # or a conda env
   pip install -e ".[test]"
   openstereo                                             # starts the program
   python -m openstereo                                   # same thing

``pip install -e`` installs the package in *editable* mode: changes to
``src/openstereo`` take effect at the next start. The versions used by the
portable packages are pinned in ``packaging/requirements-bundle.txt``; use
them if you need to reproduce a package problem.

Running the tests
-----------------

.. code-block:: bash

   python -m pytest                          # whole suite
   python -m pytest tests/test_paleostress.py -k angelier

The interface tests run without a screen (``QT_QPA_PLATFORM=offscreen`` is
set by the tests). ``tests/test_gui.py`` shares one main window between
tests, so a test may depend on the state left by the previous ones: if one
fails alone, run the whole file. See :doc:`testing-release`.

Building this guide
-------------------

.. code-block:: bash

   pip install -e ".[docs]"          # sphinx and the furo theme
   python -m sphinx -b html docs/devguide docs/devguide/_build/html
   python -m sphinx -M latexpdf docs/devguide docs/devguide/_build   # PDF

Layout of the repository
------------------------

.. code-block:: text

   src/openstereo/
     core/             numerical code: no Qt, no matplotlib
     plotting/         matplotlib renderers: no Qt
     gui/              PySide6 interface
     plugins/          built-in plugins (seismology, paleomag, kinematics, openstereo2_import)
     project.py        project model: datasets, layers, style dataclasses, file format
     registry.py       registries of types (data, layers, imports, panels, menus)
     plugin_loader.py  finds and loads plugins; the PluginAPI
     importers.py      tables -> datasets (column mapping)
     report.py         the Statistics report (HTML)
     i18n.py           translations (gettext .po files read directly)
     locale/           openstereo.pot, pt_BR.po
     resources/        icon, sample data (copy of sample_data/ for the pip package)
   tests/              pytest suite (one file per area)
   sample_data/        example files used by the tests
   docs/               guides: PLUGINS.md, CONVENTIONS.md, TRANSLATING.md, this guide
   docs/plugin_example/beta_diagram.py    the small example plugin
   packaging/          scripts that build the portable Linux, Windows and macOS packages
   tools/              update_translations.py

Sample data exist in two places with the same content: ``sample_data/``
(used by the tests and the Linux package) and
``src/openstereo/resources/sample_data/`` (shipped in the pip package). A new
or changed file goes in both, and a new extension must be added to
``[tool.setuptools.package-data]`` in ``pyproject.toml``. Plugins keep their
own data in ``plugins/<name>/sample_data/``.

Working rules
-------------

These are the rules the existing code follows; patches that follow them are
easy to review.

* **Science without a GUI.** Anything that computes a result lives in
  ``core/`` (or in the science module of a plugin) and imports neither Qt
  nor matplotlib. It can then be tested and used from a script.
* **Defaults live in the style dataclasses**, in :mod:`openstereo.project`,
  never inside numerical functions.
* **Fail loudly.** Bad data or parameters raise ``ValueError`` with a message
  the user can act on. No bare ``except``, no silent default.
* **Datasets are immutable.** An operation makes a new dataset. See
  :ref:`immutability`.
* **Seeds are explicit** in every bootstrap, simulation or random sample.
* **Cross-platform code.** Use ``pathlib``; no fixed paths or shell commands
  outside ``packaging/``.
* **Validate against external references** (SG2PS, GCMT, PROJ, PmagPy, ...)
  and keep the reference values in the tests.
* **Every user-visible text is translatable**: see :doc:`i18n`.
