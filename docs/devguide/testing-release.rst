Testing, CI and releases
========================

Tests
-----

The suite uses pytest and lives in ``tests/``, one file per area:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - File
     - Covers
   * - ``test_core.py``
     - orientation, projections, statistics, density, datasets; analytic
       cases (uniform distribution = 1 MUD, perfect cluster/girdle, Fisher
       *k* recovery) and equivalence with the 2010 ``EigenStat.py``
   * - ``test_paleostress.py``, ``test_dihedra.py``
     - inversion methods against SG2PS reference results; bootstrap
   * - ``test_io.py``, ``test_vector_io.py``
     - tables (delimiters, encodings, quadrant notation), Excel,
       Shapefile/GeoPackage against PROJ values
   * - ``test_density_*.py``, ``test_spherecontour.py``
     - density algorithms and the sphere-contour engine
   * - ``test_sets.py``, ``test_clustering.py``, ``test_terzaghi.py``
     - set windows, automatic sets, weighting
   * - ``test_focal.py``, ``test_paleomag.py``, ``test_kinematics.py``, ``test_os2_import.py``
     - the built-in plugins (``conftest.py`` loads them before the tests)
   * - ``test_plugins.py``
     - plugin loading, isolation of broken plugins, registry, projects saved
       with an absent plugin; loads ``docs/plugin_example/beta_diagram.py``
   * - ``test_i18n.py``
     - catalogs and extraction tool
   * - ``test_gui.py``
     - the interface, headless (``QT_QPA_PLATFORM=offscreen``): window,
       controller, panels, mouse modes by calling the handlers, undo/redo
   * - ``test_desktop.py``, ``test_figure_labels.py``, ``test_eigen_layer.py``
     - desktop integration and figure details

Practical points:

* Run the tests of what you changed (``pytest tests/test_x.py -k name``);
  the whole suite runs in the release script and in CI.
* ``test_gui.py`` uses a module-scoped main window, so tests can depend on
  the state left by earlier ones. If one fails alone, run the file.
* Tests of numerical code should compare with an independent result (a
  published value, another program, an analytic case) and say where the
  value comes from.
* A plugin test must unregister the plugin afterwards
  (``registry.unregister_plugin``) so as not to disturb other tests.
* A bug fix comes with a test that fails without the fix.

Continuous integration
----------------------

``.github/workflows/tests.yml`` runs on every push and pull request: Linux,
Windows and macOS × Python 3.10, 3.12 and 3.13, with ``pip install -e
".[test]"`` and ``pytest -q`` under ``QT_QPA_PLATFORM=offscreen``. On Linux
the Qt runtime libraries (``libegl1``, ``libxkbcommon0``, ``libfontconfig1``,
``libdbus-1-3``) are installed first. Code outside ``packaging/`` must not
depend on the platform.

Versions
--------

The version is in two places that must agree: ``src/openstereo/__init__.py``
and ``pyproject.toml`` (format ``3.0.0aNN`` while in alpha). The repository
always holds the version of the *next* package. ``CITATION.cff`` gets the
version and date from the release script.

Releases and packages
---------------------

``packaging/release.sh <version> "<commit message>" [--windows] [--macos]
[--all]`` does everything in one command; it stops at the first error and
never overwrites an existing tag, zip or package. It (1) sets the version in
both files if needed, (2) runs the whole test suite, (3) commits, (4) builds
the packages (Linux; Windows with ``--windows``; macOS arm64 and x86_64 with
``--macos``), (5) writes version and date to ``CITATION.cff``, (6) creates the
tag ``v<version>``, (7) archives the source zip of the tag and moves the
packages out, (8) bumps the version to the next alpha and commits.

The portable packages are built on Linux, including the Windows and macOS
ones, from python-build-standalone plus wheels pinned in
``packaging/requirements-bundle.txt``. ``prune_bundle.py`` removes what is not
used (Qt modules are kept by dependency closure) and **fails** when a
referenced library is neither in the package nor a system library. If you
change a dependency in ``pyproject.toml``, check
``requirements-bundle.in/.txt`` too, and make sure it works from a package
that has no pip.

Documentation
-------------

* ``docs/PLUGINS.md`` is the short plugin reference (for plugin authors);
  this guide is the developer manual. When the plugin API changes, update
  both, the example plugin and ``registry.API_VERSION`` (only for changes that
  break existing plugins).
* Docstrings are in NumPy style (``napoleon``) and feed :doc:`api/index`. A
  public function needs a docstring that says what it computes, the units and
  conventions of the arguments, what it returns and what it raises.
