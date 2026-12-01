Architecture
============

Three layers, one direction
---------------------------

.. code-block:: text

   core/                      numpy only: conversions, projections, statistics,
      ^                       density, faults, paleostress, I/O
      |
   project.py, plotting/,     project model, style dataclasses, matplotlib
   report.py, registry.py     renderers, HTML report. No Qt.
      ^
      |
   gui/                       PySide6: window, layer tree, property panel,
                              plot panels, dialogs, controller

A module may import from the layers below it, never from the ones above.
The core does not know that a project exists; ``plotting`` does not know that
a controller exists. This is what lets the tests draw complete figures
without a window (``StereonetRenderer(Figure()).draw(project)``) and lets
scripts use the numerical code directly.

The plugin system sits across the layers (see :doc:`plugins`): the base
program registers its own types in :mod:`openstereo.registry` and plugins add
theirs. The base program **never imports a plugin and never tests for the
``kind`` of a plugin's data**; whatever is specific to a feature goes through
a registry.

Data flow
---------

.. code-block:: text

   file / pasted text
        |  core.io.read_table       delimiter, encoding, quadrant notation, xlsx
        v
   Table  --importers.build_dataset(table, ImportSpec)-->  dataset (core.datasets)
        |
        |  ProjectController.add_item(name, data, source)
        v
   Project.items[i] = DatasetItem(name, data, layers=[Layer(kind, style), ...])
        |
        |  controller.notify()  ->  ctl.changed  (coalesced by a 0 ms timer)
        v
   each visible panel.redraw()
        |  StereonetRenderer.draw(project, selection)
        v
   for each visible layer, by LayerType.zbase:
        base layer   -> drawn by the renderer
        plugin layer -> LayerType.draw(renderer, item, layer, view, z, fs)

``Table`` and the column mapping are described in :doc:`core`; the model in
:doc:`project-model`; the renderers in :doc:`plotting`; the signals in
:doc:`gui`.

.. _immutability:

Immutable datasets and caches
-----------------------------

Raw data are never modified. A dataset is a frozen dataclass whose arrays
are read-only (:func:`openstereo.core.datasets.frozen`). Everything derived
from it (eigenvectors, Fisher statistics, density grids, P/T axes, ...) is
computed lazily and cached on the dataset, with ``functools.cached_property``
or a per-parameter cache. Because the inputs cannot change, a cache cannot
become stale: this is the whole invalidation strategy.

Consequences for code you write:

* an operation (rotation, merge, subset, declination correction, split)
  returns a **new** dataset and the controller adds it as a new item;
* a subset keeps the indices of its parent rows
  (:func:`openstereo.core.datasets.compose_index`), so it can be traced back;
* never write into a dataset array, not even "just to fix a value";
* undo/redo relies on this (see :ref:`undo`): a snapshot of the project
  shares the dataset objects, with their caches.

One path for projections
------------------------

Every curve is generated in 3-D and projected by a
:class:`~openstereo.core.projection.View`, which holds the projection
(equal-area or equal-angle), the hemisphere and a rotation matrix. Lower or
upper hemisphere, Schmidt or Wulff, and an arbitrarily rotated sphere all use
the same code. Curves that cross the primitive are cut exactly there.
Drawing code should call ``view.project_axes(v)`` (axial data: the vector is
flipped to the visible hemisphere) or ``view.project_directions(v)`` (true
vectors, such as paleomagnetic directions, where "up" is a different symbol)
and never do its own trigonometry.

Density is computed once, on a nearly uniform Fibonacci grid of the sphere
and independent of the rotation. Rotating the net only reprojects the nodes,
which is why the contours follow the mouse (see :doc:`plotting`).

Communication: signals, not messages
------------------------------------

One :class:`~openstereo.gui.controller.ProjectController` owns the project
and emits Qt signals. Panels connect to the ones they need. Redraw requests
from many edits in one event-loop pass are merged into one redraw by a
zero-delay timer. Details are in :doc:`gui`.

Where does my change go?
------------------------

.. list-table::
   :widths: 40 60
   :header-rows: 1

   * - I want to...
     - Change
   * - add a statistical or geometric computation
     - a module of ``core/`` (new file or an existing one) with a test
   * - add an option to an existing layer
     - one field in its style dataclass in ``project.py``; the property panel
       is generated; use the value in the renderer
   * - add a default value or limit
     - ``project.py`` (module constants or the style)
   * - support a new file format or column layout
     - ``core/io.py`` / ``importers.py``, or a plugin with ``api.file_reader``
       / ``api.import_type``
   * - add a new kind of layer or data
     - a **plugin** (:doc:`plugins`); touch the base only if the feature
       belongs to every user
   * - add a mouse tool to the stereonet
     - ``StereonetPanel.MODES`` / ``TOOLS`` in ``gui/plot_widgets.py``
   * - add a menu entry or dialog
     - ``MainWindow._build_menus`` (base) or ``api.menu_action`` (plugin)
   * - add a row to the report
     - ``report.item_report`` (base) or ``api.report_section`` (plugin)
