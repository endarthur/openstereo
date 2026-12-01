Tutorial: writing a plugin
==========================

We build the *Beta diagram* plugin, a complete example of about 120 lines
that ships in ``docs/plugin_example/beta_diagram.py`` and is loaded by the
test suite (``tests/test_plugins.py``). A beta diagram plots the
intersection line of every pair of planes; the principal axis of those lines
(V1 of their orientation tensor) estimates the axis of a cylindrical fold.

The goal: datasets of planes get a hidden layer **Beta diagram** with its own
options in Properties, drawn on the stereonet and in the 3-D view, and a row
in the Statistics report.

Step 1: the science, with no GUI
--------------------------------

.. literalinclude:: ../plugin_example/beta_diagram.py
   :language: python
   :lines: 14-44
   :caption: imports, plugin metadata and the numerical function

``intersections`` takes the poles and returns unit vectors. It imports only
numpy and ``openstereo.core``. It raises no errors of its own because
``draw`` handles the empty case; it uses an explicit ``seed`` when it has to
sample pairs. It could be imported by a notebook and tested alone.

Step 2: the style dataclass
---------------------------

.. literalinclude:: ../plugin_example/beta_diagram.py
   :language: python
   :lines: 46-61

Every field declared with ``opt(default, label, widget, **limits)`` becomes a
row in the Properties panel, and the whole dataclass is saved in the project
file. ``DATASET_COLOR = ()`` says that the layer keeps its own colour when the
user changes the colour of the dataset; list field names there if they should
follow it (as ``("color",)`` does in the base styles). The class name is
saved in projects, so ``BetaStyle`` must be unique among plugins.

Step 3: drawing on the stereonet
--------------------------------

.. literalinclude:: ../plugin_example/beta_diagram.py
   :language: python
   :lines: 63-85

Notes:

* ``item.data.vectors`` are the poles of the planes; ``item.name`` is the
  dataset name; ``layer.style`` is the ``BetaStyle`` instance being edited.
* ``view.project_axes(v)`` projects unit vectors for the current projection,
  hemisphere and rotation. Draw with ``zorder=z`` so the layer stacks
  correctly (it comes from ``zbase`` below).
* The function returns **legend handles**; the renderer assembles the legend.
* A situation the user can fix (too few planes) raises ``ValueError``: the
  message appears on the figure.
* The layer is not registered as a *mover*, so during a fast rotation drag it
  is hidden and returns at the release. To keep it visible, register the
  artist: ``renderer.mover(h, lambda vw: h.set_data(*vw.project_axes(v)))``.

Step 4: the 3-D view and the report
-----------------------------------

.. literalinclude:: ../plugin_example/beta_diagram.py
   :language: python
   :lines: 87-112

``Sphere3DRenderer.points`` reads the fields ``marker``, ``size``, ``color``,
``edgecolor``, ``edgewidth`` and ``alpha`` of a style object; the small
``_PointLike`` adapter provides them from ``BetaStyle``.

``report_rows`` is called for the datasets whose class matches the
``classes`` given at registration, and returns ``(label, html)`` pairs. It
returns ``[]`` when the layer is absent or hidden, so nothing appears unless
the user turned the layer on.

Step 5: register
----------------

.. literalinclude:: ../plugin_example/beta_diagram.py
   :language: python
   :lines: 114-

``zbase=320`` puts the layer among the point layers (300-399) and above the
base points. ``add_default_layer("planes", "beta", visible=False)`` gives
every dataset of planes created after the plugin is loaded a hidden Beta
layer. Datasets that already exist in a project keep the layers they were
saved with; to add the layer to them, register a ``context_action`` that
calls ``window.ctl.add_layer(item, Layer("beta", BetaStyle(), True))`` (the
kinematics plugin does this).

Step 6: try it
--------------

#. Copy the file to the user plugin folder (Help ▸ Plugins ▸ *Open my plugin
   folder*), restart OpenStereo and open ``sample_data/tocher.txt`` (or any
   planes).
#. Help ▸ Plugins should list *Beta diagram* as **loaded** and show what it
   contributes (a layer type and a report section). If it shows an error, the
   traceback is there.
#. Tick the Beta diagram layer; edit its options; switch to the 3D tab; open
   Statistics.

For development, set the plugin folder without copying anything:

.. code-block:: bash

   OPENSTEREO_PLUGIN_PATH=$PWD/docs/plugin_example openstereo

Step 7: test it
---------------

.. code-block:: python

   from pathlib import Path
   from matplotlib.figure import Figure
   from openstereo import registry as R
   from openstereo.core.datasets import PlaneSet
   from openstereo.plugin_loader import PluginInfo, load
   from openstereo.plotting.stereonet import StereonetRenderer
   from openstereo.project import Project, default_layers

   def test_beta_draws():
       info = load(PluginInfo("beta_diagram", Path("beta_diagram.py"), "test"))
       assert info.status == "loaded", info.error     # the traceback if it failed
       try:
           project = Project()
           item = project.add("planes", PlaneSet([10, 100, 190, 280], [30, 40, 50, 60]))
           item.layers = default_layers("planes", 4, "#1f4e79")
           item.layer("beta").visible = True
           r = StereonetRenderer(Figure())
           r.draw(project)
           assert r.errors == []
       finally:
           R.unregister_plugin(info.name)        # leave the registry as it was

``tests/test_plugins.py`` has fixtures for this, and also checks that a
broken plugin is isolated and that a project saved with a plugin opens
without it.

Going further
-------------

* **A menu command and a dialog.** ``api.menu_action("Analysis", "My
  analysis…", callback)`` with ``callback(window)``; build a ``QDialog``
  (import Qt inside the function), call your science function, and finish
  with ``window.ctl.add_item(name, data, source)`` or
  ``window.ctl.add_layer(item, Layer(...))``. See ``plugins/kinematics``.
* **A context-menu action.** ``api.context_action("key", "Do it", when,
  callback)`` with ``when(item, layer)`` returning ``True`` for the rows
  where it applies.
* **A new kind of data.** Write the dataset class (frozen dataclass,
  ``kind``, ``__len__``, ``subset``), then ``api.dataset_type(cls, key, label,
  to_dict=..., from_dict=..., selection_vectors=...)``. Add import types and
  a file reader so users can load it. See ``plugins/seismology/datasets.py``.
* **A file format.** ``api.file_reader("Name", sniff, open, filter=...)``;
  ``sniff(path, head)`` must be cheap and must not raise on foreign files.
* **A tab.** Subclass ``PlotPanel``, implement ``redraw``, register with
  ``api.panel("key", "Title", factory, order=60)``. Layers with
  ``target="key"`` are drawn by your panel.
* **A package plugin.** Move the file to ``name/__init__.py`` and split it:
  science modules without Qt, ``gui.py`` and ``panel.py`` imported on demand,
  ``sample_data/``, ``locale/``. Relative imports (``from .analysis import
  ...``) work.
