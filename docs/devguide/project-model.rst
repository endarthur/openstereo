The project model (``openstereo.project``)
==========================================

:mod:`openstereo.project` has no GUI dependency. A
:class:`~openstereo.project.Project` is a list of
:class:`~openstereo.project.DatasetItem` plus the view settings:

.. code-block:: text

   Project
    ├─ items: [DatasetItem, ...]
    │    ├─ name, visible, uid, source (dict: file, operation, ...)
    │    ├─ data              an immutable dataset (core.datasets or a plugin's)
    │    ├─ layers: [Layer, ...]
    │    │    ├─ kind         key of a registry.LayerType ("poles", "contours", ...)
    │    │    ├─ style        a dataclass instance
    │    │    └─ visible
    │    ├─ traverse          Terzaghi sampling settings
    │    └─ set_overlap       policy for overlapping set windows
    ├─ view:   ViewSettings    projection, hemisphere, grid, rotation, ...
    ├─ view3d: View3DSettings
    └─ unavailable             items of types whose plugin is not loaded

A dataset can have many layers of the same kind (two contour layers with
different methods, several paleostress methods); layers have identity
semantics, so two layers that look the same are still distinct.

Style dataclasses: how the property panel is generated
-------------------------------------------------------

A style is a plain ``dataclass``. Each field is declared with
:func:`openstereo.project.opt`, which attaches the information the interface
needs:

.. code-block:: python

   @dataclass
   class PointStyle:
       DATASET_COLOR: ClassVar[tuple] = ("color",)   # fields that follow the dataset colour
       marker: str   = opt("o", "Marker", "choice", choices=MARKERS)
       size: float   = opt(4.0, "Size", "float", min=0.5, max=30.0, step=0.5)
       color: str    = opt("#1f4e79", "Fill colour", "color")
       alpha: float  = opt(1.0, "Opacity", "float", min=0.05, max=1.0, step=0.05)

``opt(default, label, widget, **meta)`` is ``dataclasses.field`` with a
``metadata`` dictionary. The ``widget`` is one of:

================== =================================== ==============================
widget             Qt control                          metadata used
================== =================================== ==============================
``float``          ``QDoubleSpinBox``                  ``min``, ``max``, ``step``
``int``            ``QSpinBox``                        ``min``, ``max``
``bool``           ``QCheckBox``                       --
``color``          colour button (``ColorButton``)     --
``choice``         ``QComboBox`` (keys are stored)     ``choices`` (key -> label)
``choice_float``   ``QComboBox`` with float values     ``choices``
``text``           ``QLineEdit``                       --
================== =================================== ==============================

A field with ``metadata={"widget": None}`` is saved but not shown (for
example the rotation matrix). Labels and choice texts are marked for
translation by ``opt`` and translated where the panel is built, so they are
written in English, without ``_()``.

:func:`openstereo.gui.properties.build_form` walks ``dataclasses.fields`` of
the style and builds a form; each edit sets the attribute and calls
``controller.notify()``. **To add an option to a layer, add one field to its
style.** There is no GUI code to write. Styles may also carry methods that
translate the settings into arguments of numerical functions
(``ContourStyle.density_kwargs``, ``PaleostressStyle.inversion_kwargs``):
this is where defaults and parameter names meet the ``core`` API.

Style class names are saved in project files (``style_type``), so they must
be unique across the program and its plugins; every style is registered in
``registry.STYLE_TYPES`` (layer types register theirs automatically;
``api.style`` registers one that is not tied to a layer).

Layer kinds of the base program
-------------------------------

The base layer types are registered by ``project._register_base_types``. A
layer's **target** says where it is drawn: the stereonet (default), ``rose``,
``fabric`` or the key of a plugin panel. ``DEFAULT_LAYERS`` lists the layers
a new dataset of each ``kind`` receives (poles, great circles, contours,
eigenvectors, Fisher mean, ...); ``default_layers(kind, n, color)`` builds
them: ``DEFAULT_LAYERS[kind]`` is a list of ``(layer kind, visible)``, so a
new dataset starts with some layers shown and others (contours, eigenvectors,
...) hidden until the user turns them on. The dataset colour is applied to
the layers that follow it; plugin styles list those fields in
``DATASET_COLOR`` (an empty tuple keeps the layer's own colours).

Project files
-------------

``Project.save`` writes JSON (``.osproj``)::

   {"format": "openstereo-project", "version": 1,
    "view": {...}, "view3d": {...},
    "items": [{"name": ..., "visible": ..., "source": {...},
               "set_overlap": ..., "traverse": {...},
               "data":   {"kind": "<dataset type key>", ...},
               "layers": [{"kind": ..., "visible": ..., "style_type": "ContourStyle",
                           "style": {<dataclass fields>}}, ...]}]}

Rules that keep old projects readable:

* ``Layer.from_dict`` ignores style fields that no longer exist and uses the
  default for fields that are new. Renaming a field needs an explicit
  conversion (see the ``girdle`` -> ``plane_v3`` and ``stress`` ->
  ``paleostress`` cases in ``project.py``).
* ``FILE_VERSION`` changes only when the structure itself changes; a file
  with a newer version is refused with a clear message.
* A dataset whose type is not registered, or a layer whose kind or style is
  unknown (typically: a plugin that is not loaded), is **kept as read** in
  ``Project.unavailable`` / ``DatasetItem.unavailable_layers``, reported to
  the user and written back unchanged on save.

Dataset types: how data are saved and described
-----------------------------------------------

``registry.DatasetType`` associates a dataset class with its ``key`` in
project files and the callables the program needs: ``to_dict`` /
``from_dict``, ``selection_vectors`` (what a lasso selects),
``plot_xy`` (where each row is plotted), ``describe`` (status-bar text),
``export_columns``, ``merge``, ``correct_declination`` and ``setup_item``.
``project.data_to_dict`` and ``data_from_dict`` dispatch through the
registry. Arrays containing NaN are saved with ``nan_list`` /
``from_nan_list`` (JSON has no NaN).

The report
----------

:mod:`openstereo.report` builds the HTML of the Statistics tab
(``item_report(item)``, ``project_report(project, items)``) from the same
objects, with no GUI: dataset statistics, set statistics, paleostress
results, and the rows added by registered ``ReportSection`` callbacks.
