The graphical interface (``openstereo.gui``)
============================================

.. figure:: _static/stereonet.png
   :alt: The OpenStereo main window with a stereonet
   :width: 90%

   The main window: Layers and Properties docks on the left, plot tabs in
   the centre.

Startup
-------

``openstereo`` runs ``gui.app.main``:

#. ``gui.desktop.configure_cursor`` sets the mouse-cursor size from the
   desktop settings *before* the ``QApplication`` exists (Qt reads
   ``XCURSOR_*`` once, at start-up);
#. matplotlib is switched to the ``QtAgg`` backend;
#. the language is installed (``i18n.choose``, from the saved setting or the
   system) and the icon is set;
#. ``MainWindow()`` is created and shown; command-line arguments are opened
   as data files.

Settings (theme, language, rotation mode, window geometry, disabled plugins,
cursor size) are stored with ``QSettings("OpenStereo", "OpenStereo")``.

The main window
---------------

``MainWindow.__init__`` builds, in this order:

#. the **controller** (``self.ctl``) and the plugins
   (``plugin_loader.load_plugins``). Plugins load *before* the tabs, because
   a plugin may add tabs and menu entries;
#. the **tabs** (central ``QTabWidget``). The base tabs have a fixed
   ``order``: Stereonet 10, Rose 20, Fabric 30, 3D 40, Paleostress 50,
   Statistics 1000. Panels registered with ``api.panel`` are merged and the
   whole list is sorted by ``order``. ``self.panels[key]`` maps each key to
   its widget; ``show_panel(key)`` selects a tab;
#. the **docks** on the left: *Layers* (``LayerTree`` with its toolbar),
   *Properties* (``PropertyPanel``) and *Projection* (``ViewPanel``), the
   last two tabbed;
#. the **menus** (``_build_menus``); plugin entries are inserted by
   ``_plugin_actions`` from ``registry.MENU_ACTIONS``.

.. code-block:: text

   ┌ File  Edit  Data  Analysis  View  Help ─────────────────────────────┐
   │ ┌ Layers ─────┐ ┌ Stereonet │ Rose │ Fabric │ 3D │ Paleostress │ … ┐│
   │ │ ☑ tocher    │ │ [toolbar: Info Rotate … Lasso Polygon Cone …]     ││
   │ │   ☑ poles   │ │ ┌──────────────────────────────────────────────┐ ││
   │ │   ☐ contours│ │ │          matplotlib canvas                   │ ││
   │ ├ Properties ─┤ │ │                                              │ ││
   │ │ [form built │ │ └──────────────────────────────────────────────┘ ││
   │ │ from style] │ └───────────────────────────────────────────────────┘│
   │ └ Projection ─┘                                                      │
   │ status bar: messages · x = E, y = N, z = up                          │
   └──────────────────────────────────────────────────────────────────────┘

``MainWindow`` is also the place for the actions that need dialogs and several
subsystems: opening and pasting data, the import dialog, export, merge,
intersections, automatic sets, declination correction, project open/save,
theme, language, restart. When such an action creates data it calls
``self.ctl.add_item(...)``; it never touches the project directly.

Errors inside plugin callbacks are caught by ``_run_plugin`` and shown with
the traceback (re-raised when ``raise_plugin_errors`` is true, which the
tests set).

The controller
--------------

:class:`openstereo.gui.controller.ProjectController` is a ``QObject`` that
owns the ``Project``, the **selection** (``dict`` uid → row indices), the
**current item and layer**, the modified flag and the undo history. Panels
never talk to each other; they talk to the controller.

.. list-table:: Signals
   :header-rows: 1
   :widths: 25 75

   * - Signal
     - Emitted when
   * - ``changed``
     - data, style or view changed: **plots must redraw**. Emitted by a
       zero-delay timer, so many ``notify()`` calls in one event-loop pass
       give one redraw.
   * - ``structure_changed``
     - items or layers added, removed, renamed or reordered: the layer tree
       and property panel rebuild.
   * - ``selection_changed``
     - the selection of measurements changed.
   * - ``current_changed``
     - another item or layer became current.
   * - ``status(str)``
     - a message for the status bar.
   * - ``error(str)``
     - a message for a warning box.

The contract for code that edits the project:

* finish every edit with ``ctl.notify()`` (style or view changes) or
  ``ctl.notify_structure()`` (items or layers added/removed/renamed). The
  controller methods (``add_item``, ``remove_item``, ``rename``,
  ``add_layer``, ``remove_layer``, ``move_item``, ``subset_from_selection``,
  ``digitize``, ``split_item``, ``cluster_to_datasets``, ...) already do it;
* never modify a dataset in place: make a new one and ``add_item`` it
  (or ``replace_data`` for an edit that must keep the item);
* the undo history depends on this contract (see :ref:`undo`).

The controller also runs the slow work off the interface thread:

* **bootstrap** of paleostress inversions runs in a separate low-priority
  *process* (``core.bootstrap_worker``) with one BLAS thread, one job at a
  time (``request_bootstrap``, ``bootstrap_busy``);
* **density** of large data sets runs in *threads* (numpy releases the GIL in
  the heavy parts) (``request_density``, ``density_busy``). Results go into
  the dataset's cache and trigger a redraw;
* ``shutdown()`` stops them when the window closes.

The Layers dock
---------------

``LayerTree`` (a ``QTreeWidget``) shows each dataset with its layers as
checkable children, in GIS style: the check box is ``visible``; dragging
reorders datasets and layers (order = stacking order); clicking a layer makes
it current and opens its page in Properties; double-click opens Properties.
It rebuilds on ``structure_changed``.

The right-click menu depends on what is under the cursor and on the dataset
``kind``: Properties, Rename, Rotate dataset, Add set window, Automatic
sets, Intersections, Add paleostress, Split by counting deviation, Add rose
diagram, Correct magnetic declination, Export data, Remove dataset... Plugin
entries registered with ``api.context_action`` are added when their
``when(item, layer)`` is true. The tree does not do the work: it emits
``request_action(name)`` (``"plugin:<key>"`` for plugin entries) and
``MainWindow._tree_action`` handles it.

The Properties dock
-------------------

``PropertyPanel`` builds one collapsible section per layer of the current
dataset, plus dataset information, name and colour at the top.
``properties.build_form(obj, on_change)`` creates the editors from the field
metadata of the style (:doc:`project-model`). It is rebuilt on
``current_changed`` and ``structure_changed``; when the same item and layer
are rebuilt (for example after a method choice that shows other fields) the
scroll position and open sections are kept. ``ViewPanel`` (Projection dock) does the same for ``project.view``
(projection, hemisphere, grid, font size).

Plot panels
-----------

All plot panels derive from ``PlotPanel`` (``_PlotPanel`` in
``plot_widgets.py``): an ``IconToolbar`` above a matplotlib
``FigureCanvasQTAgg``. The base class connects ``ctl.changed``; a hidden
panel only marks itself dirty and redraws when it is shown. A subclass
implements ``redraw()``, usually one line:

.. code-block:: python

   class RosePanel(_PlotPanel):
       def redraw(self):
           self._dirty = False
           self.renderer.draw(self.ctl.project)
           self.canvas.draw_idle()

``toolbar.add_tool(icon, text, tooltip, slot, checkable=False)`` adds an
icon button; icons are small SVG strings in ``gui.icons.SVG`` coloured by the
theme.

The interactive stereonet
~~~~~~~~~~~~~~~~~~~~~~~~~

``StereonetPanel`` is the largest panel. It owns a ``StereonetRenderer``
and a **mouse mode**, one of ``StereonetPanel.MODES``. Switching mode
(``set_mode``) clears any pending gesture, creates or removes the matplotlib
selectors and shows the tool's tip in the status bar.

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Mode
     - Gesture
   * - ``info``
     - Hover: attitude under the cursor; click: nearest measurement.
   * - ``rotate``
     - Drag rotates the sphere; Shift+drag spins about the view axis. The
       result is stored in ``project.view.rotation``.
   * - ``measure``
     - Drag between two points: angle and the plane containing both.
   * - ``digitize``, ``digitize_gc``
     - Click a pole / drag along a great circle to add a measurement to a
       digitized dataset (``ctl.digitize``); right-click removes the last.
   * - ``intersect``
     - Click two great circles; their intersection line is added to a
       digitized lines dataset (``INTERSECT_PICK_TOLERANCE`` = 3°).
   * - ``lasso``, ``polygon``, ``cone``
     - Select measurements of the current dataset (Shift adds, Ctrl removes);
       the result goes to ``ctl.set_selection(item, index, mode)``.
   * - ``set``
     - Drag between opposite corners to add a set window.

Events come from matplotlib (``mpl_connect`` for motion, press and release;
``LassoSelector`` and ``PolygonSelector``), not from Qt, so the coordinates
are the plot's. To go from a click to a direction use
``view.unproject(X, Y)``: it already undoes the hemisphere and the display
rotation and returns a geographic lower-hemisphere axis that can be compared
with the data.

Other panels: ``RosePanel`` and ``FabricPanel`` (renderers of the same
names), ``View3DPanel`` (camera by mouse, wheel zoom, and a form for ``project.view3d``), ``PaleostressPanel``
(list of inversion layers, tensor results, Mohr diagram, ANG/RUP histograms,
dihedra page) and ``ReportPanel`` (the Statistics HTML in a text browser,
with *Save HTML*).

.. figure:: _static/paleostress.png
   :alt: The Paleostress tab
   :width: 90%

   The Paleostress tab.

.. _undo:

Undo and redo
-------------

``gui/undo.py`` implements the history with **snapshots**, not one command
class per action. ``ProjectController.notify`` schedules, for the end of the
event-loop pass, a comparison of the project with the last snapshot
(``UndoHistory.record``). If it differs, one ``QUndoCommand`` with both
states is pushed to a ``QUndoStack`` (limit 200).

A ``ProjectState`` copies what is editable (the list of items, with names,
visibility, layers, copies of the styles, and the view settings) and
*shares* the datasets, caches included, so a snapshot costs about half a
millisecond. Consecutive changes to the same layer or the view less than a
second apart merge into one step (scrolling a spin box is one undo), and a
drag-rotation is one step. Opening or creating a project clears the history;
the selection is not part of it.

For you this means: put every edit behind ``notify()``, do not keep project
state elsewhere, and do not mutate datasets. Anything stored outside the
project (a cache in a panel) will not be undone.

Dialogs
-------

``gui/dialogs.py`` holds the import dialog (``ImportDialog``: table preview,
delimiter and header choice, column mapping built from the *fields* of the
chosen ``ImportType``), the paste dialog, rotation, merge, intersections and
automatic sets. The theme (``gui/theme.py``) switches a light/dark palette
for the whole application independently of the operating system.
``plugins_dialog.py`` is Help ▸ Plugins.

Adding to the interface: recipes
--------------------------------

*A new option for a layer:* add a field to its style; nothing else in the
GUI. Use the value in the renderer.

*A new menu command (base program):* add ``self._act(menu, _("Text…"),
self.method, shortcut)`` in ``_build_menus`` and a method that gathers input,
calls ``core`` and ends with ``self.ctl.add_item(...)``. In a plugin use
``api.menu_action``.

*A new mouse mode:* add the key to ``StereonetPanel.MODES``, an entry to
``TOOLS`` (with an icon in ``gui.icons.SVG``), handle it in the press / motion
/ release handlers and, if it needs a matplotlib selector, in
``_reset_selector``. Make the gesture end in a controller call, not in a
direct change to the project.

*A new tab:* make a ``PlotPanel`` subclass and register it with
``api.panel`` (see :doc:`plugin-tutorial`), or add it to the ``tabs`` list in
``MainWindow.__init__`` for a base tab.
