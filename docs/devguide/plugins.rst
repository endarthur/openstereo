The plugin system
=================

Why plugins
-----------

The base program has the stereonets, rose and fabric diagrams, the 3-D view,
statistics, fault analysis and paleostress. Everything else is a plugin, in
``src/openstereo/plugins/``: **seismology** (focal mechanisms),
**paleomag** (paleomagnetism and AMS), **kinematics** (slope stability),
**figures** (publication figures, :doc:`figures`) and
**openstereo2_import** (projects of OpenStereo 2). Their science, drawing,
interface and sample data live inside each plugin and the base program does
not import them. A new optional feature should be a plugin: it can be
installed, disabled and shared without touching the program.

A plugin is a Python file ``name.py`` or a folder ``name/`` with an
``__init__.py``. The module-level names ``NAME``, ``VERSION``,
``API_VERSION`` and ``DESCRIPTION`` describe it (shown in Help ▸ Plugins),
and a function ``register(api)`` adds its features.

.. code-block:: python

   NAME = "Beta diagram"
   VERSION = "1.0"
   API_VERSION = 1            # version of the plugin API it was written for
   DESCRIPTION = "Intersections of all pairs of planes and their principal axis."

   def register(api):
       api.layer_type("beta", "Beta diagram", BetaStyle, draw=draw, draw3d=draw3d)
       api.add_default_layer("planes", "beta", visible=False)
       api.report_section(report_rows, classes=[PlaneSet])

A step-by-step build of this plugin is in :doc:`plugin-tutorial`.

Where plugins are found
-----------------------

:func:`openstereo.plugin_loader.plugin_dirs` returns the folders searched, in
order; **the first plugin of a given name wins** (a later one is listed as
``shadowed``), which also lets you test a modified copy of a built-in plugin.

1. every folder in the environment variable ``OPENSTEREO_PLUGIN_PATH``
   (separated by ``os.pathsep``). The portable packages set it to the
   ``plugins`` folder next to the executable;
2. the user's folder: ``~/.local/share/OpenStereo/plugins`` (Linux),
   ``%APPDATA%\OpenStereo\plugins`` (Windows),
   ``~/Library/Application Support/OpenStereo/plugins`` (macOS). The button
   *Open my plugin folder* in Help ▸ Plugins creates and opens it;
3. the plugins inside the package (``openstereo/plugins``).

Names starting with ``_`` or ``.`` are ignored, and the name must be a valid
Python identifier.

Lifecycle
---------

``load_plugins(disabled)`` runs once per process, from ``MainWindow`` (and
from ``Project.load``, so that scripts can open projects). For each
candidate, in the order above:

#. plugins in the *disabled* list (``QSettings`` key ``plugins/disabled``,
   edited in Help ▸ Plugins, effective at the next start) are not imported;
#. the plugin is imported as ``openstereo_plugins.<name>`` (a synthetic
   package, so **relative imports work in a folder plugin**);
#. ``API_VERSION`` is compared with ``registry.API_VERSION``; a plugin that
   needs a newer API is refused with a clear message;
#. ``register(api)`` is called with a :class:`~openstereo.plugin_loader.PluginAPI`
   that stamps the plugin's name on everything it registers;
#. if the plugin has a ``locale/`` folder, its translations are merged.

**A failing plugin never stops the program.** Any exception during import or
``register`` (even ``SystemExit``) removes everything the plugin registered
(``registry.unregister_plugin``), forgets its modules, records the traceback
and the program starts without it; the traceback is shown in Help ▸ Plugins.
Errors in callbacks at run time are shown in a "Plugin error" box
(``MainWindow._run_plugin``).

The registry
------------

:mod:`openstereo.registry` has no Qt. It defines one dataclass for each
thing that can be registered and the dictionaries that hold them. The base
program registers its own types there (``project._register_base_types``,
``importers._register_base_types``), and ``LAYER_KINDS``, ``STYLE_TYPES``,
``DEFAULT_LAYERS`` and ``IMPORT_TYPES`` in other modules are the very same
dictionaries. Registering a key that exists raises ``RegistryError``.

.. list-table:: ``register(api)`` methods
   :header-rows: 1
   :widths: 34 66

   * - Method
     - Registers
   * - ``api.dataset_type(cls, key, label, **fields)``
     - ``DatasetType``: a new kind of data. ``key`` names it in project files;
       optional callables: ``to_dict``, ``from_dict``, ``selection_vectors``,
       ``plot_xy``, ``describe``, ``export_columns``, ``merge``,
       ``correct_declination``, ``can_correct_declination``, ``setup_item``;
       ``default_layers``; ``show_panel``.
   * - ``api.layer_type(kind, label, style, target="stereonet", zbase, draw, draw3d, display_label, legend)``
     - ``LayerType``: a layer with its style dataclass (the style is
       registered too) and the functions that draw it.
   * - ``api.add_default_layer(data_kind, layer_kind, visible)``
     - a layer that new datasets of an existing ``kind`` receive.
   * - ``api.style(cls)``
     - a style dataclass not tied to a layer type.
   * - ``api.import_type(key, label, fields, build, guess, priority)``
     - a column layout of the import dialog; ``build(table, columns)``
       returns a dataset; ``guess(table)`` may propose it.
   * - ``api.file_reader(name, sniff, open, filter, priority)``
     - a file format of File ▸ Open data; ``sniff(path, head)`` decides,
       ``open(window, path)`` loads.
   * - ``api.table_handler(name, sniff, open)``
     - a table that bypasses the import dialog (``sniff(table)``,
       ``open(window, table, name, path)``).
   * - ``api.report_section(rows, classes, first)``
     - rows of the Statistics report: ``rows(item) -> [(label, html)]``.
   * - ``api.panel(key, title, factory, order)``
     - a plot tab; ``factory(controller) -> QWidget``.
   * - ``api.menu_action(menu, text, callback, shortcut, order)``
     - an entry of File, Data, Analysis or View; ``callback(window)``.
   * - ``api.context_action(key, text, when, callback, order)``
     - an entry of the layer-tree context menu; ``when(item, layer)``;
       ``callback(window, item, layer)``. ``layer`` is ``None`` on a dataset
       row. The key is prefixed with the plugin name.
   * - ``api.sample_folder(title, path)``
     - example files listed in Help ▸ Sample data.
   * - ``api.figure_source(key, title, draw, keys_option, data_options, targets)``
     - a plot that figures (pages of several plots) can show:
       ``draw(target, project, options)`` draws on ``target``, a matplotlib
       ``Figure`` or ``SubFigure``; ``targets(project) -> [(label, value)]``
       lists what ``options["target"]`` may name. (API 2)
   * - ``api.project_data(key, default, save, load)``
     - data the plugin keeps in the project, outside the datasets:
       ``project.extra(key)`` (see below). (API 2)
   * - ``api.cli_command(name, help, configure, run)``
     - ``openstereo NAME ...`` without a window: ``configure(parser)`` adds
       ``argparse`` arguments, ``run(args)`` returns the exit status. (API 2)
   * - ``api.folder``
     - the folder of the plugin, for files that ship with it.

``PluginAPI`` methods only fill dataclasses of ``registry.py``: that file is
the reference for every field and every callable signature.

Drawing functions
-----------------

``draw(renderer, item, layer, view, z, fs)`` is called by
``StereonetRenderer`` when ``layer.type.draw`` is set.

* ``renderer.ax`` is the matplotlib axes; ``view`` is the ``View``; ``z`` is
  the z-order to use; ``fs`` the font size.
* Project data with ``view.project_axes(v)`` (axial data, such as poles and
  lines) or ``view.project_directions(v)`` (true vectors, as in
  paleomagnetism). Never do the trigonometry yourself.
* Return a list of legend handles, or ``(handles, contour_set)`` to get a
  colour bar. ``renderer.label(X, Y, text, fs, z)`` writes a label;
  ``renderer.contour(nodes, values, style, view, z)`` draws contours.
* To report a problem with data or parameters, **raise ``ValueError``** with
  a clear message: the renderer prints it on the plot and continues with the
  other layers.
* To take part in fast rotation, register ``renderer.mover(artist, update)``
  for each artist that depends on the view, and ``renderer.draft(factory)``
  for a map that cannot be moved. Artists with no mover are hidden during a
  drag and come back after the release (see :doc:`plotting`).

``draw3d(renderer, item, layer)`` uses the helpers of
``Sphere3DRenderer``: ``points``, ``directions``, ``planes``, ``arrows``,
``ends``.

Plot panels
-----------

A tab is a ``QWidget``. Subclass ``openstereo.gui.plot_widgets.PlotPanel``:
it gives you ``self.ctl`` (the controller), ``self.canvas``, ``self.toolbar``
and redraw-on-change with lazy redraw when hidden; implement ``redraw()``.
Import Qt lazily inside the factory function so that the science modules of
the plugin stay importable without Qt (the seismology plugin loads ``gui.py``
and ``panel.py`` on demand). Layers drawn on a plugin panel have
``target=<panel key>``; the layer tree shows the target next to the name.

Dataset classes
---------------

A dataset class of a plugin follows the base datasets: a frozen dataclass,
read-only arrays (``openstereo.core.datasets.frozen``), derived values
cached, a class attribute ``kind`` (str), ``__len__`` and ``subset(index)``.
Subsets keep the parent rows with ``compose_index``. A subclass may keep the
``kind`` of its parent (focal mechanisms are ``"faults"``) so that the
parent's tools work on it, and still be saved under its own ``key``.

Rules for plugins
-----------------

* Science in modules without Qt or matplotlib; Qt only in interface modules,
  imported when used.
* Defaults in style dataclasses; fail loudly with ``ValueError``; explicit
  seeds; axes x = E, y = N, z = up.
* **Only** numpy, matplotlib, PySide6 and pure-Python code the plugin
  carries: the portable packages have no pip.
* Style class names are saved in project files and must be unique across all
  plugins: prefix them (``BetaStyle``, not ``Style``).
* Texts shown to the user are English and go through ``_()`` / ``N_()``
  (:doc:`i18n`).
* Plugins are ordinary code that runs with the user's permissions. Say so in
  your README and tell users to install only trusted plugins.

Projects and missing plugins
----------------------------

Projects save each dataset under its type ``key`` and each layer under its
``kind`` and style class name. If a plugin is absent when a project is
opened, those datasets and layers are kept as read, the user is warned, and
they are written back unchanged on save; installing the plugin brings them
back. Keep ``key``, layer ``kind`` and style class names stable across the
releases of your plugin, and follow the compatibility rules in
:doc:`project-model` when you rename style fields.

Data that is not a dataset (a plugin's figures, notes, the settings of an
analysis) is registered with ``api.project_data(key, default, save, load)``
and reached with ``project.extra(key)``, which creates ``default()`` the
first time. It is saved under ``"extras"`` (``save(value)`` must return
something JSON can write; a value equal to the default is not written), it
is part of undo and redo (copied with ``copy.deepcopy``; a list or
dictionary is refilled in place, so a panel may keep a reference to it), and
a project opened without the plugin keeps it as read and writes it back.
Keep the key stable, as for dataset types.

Commands
--------

``api.cli_command(name, help, configure, run)`` adds ``openstereo NAME``.
The program checks for a command before it creates a window: a first
argument that is an existing file is always opened instead, and
``openstereo --commands`` lists the commands of the loaded plugins (those
disabled in Help ▸ Plugins are not loaded). A command must not import Qt's
widgets; use matplotlib's ``Agg`` backend to draw.

The built-in plugins as models
------------------------------

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Plugin
     - Good example of
   * - ``kinematics``
     - the smallest complete case: a menu entry, a context action, a dialog,
       one layer with a large style, a report section. Science in
       ``analysis.py``, drawing in ``draw.py``.
   * - ``seismology``
     - a new dataset type that inherits the tools of ``faults``; file
       readers (NDK, ISC), a table handler, import types, a plot panel,
       several context actions, sample data, translations.
   * - ``paleomag``
     - vector data with true directions, layers on a plugin panel, MagIC
       readers, report and tests against PmagPy.
   * - ``openstereo2_import``
     - a file reader that builds projects from another program's format and
       reports what could not be converted.
   * - ``figures``
     - a large interface plugin: a tab, data of its own in the project
       (``api.project_data``), command-line commands (``api.cli_command``)
       and figure sources for the base program's plots.
