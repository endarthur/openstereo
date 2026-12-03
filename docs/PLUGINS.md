# Writing OpenStereo plugins

A plugin adds features to OpenStereo without changing the program: new
kinds of data, new layers on the stereonet and in the 3-D view, import
formats, plot tabs, menu entries, context-menu actions and sections of the
Statistics report. Seismology (focal mechanisms), paleomagnetism, the
kinematic analysis of slopes and the Figures tab are themselves plugins, in
`src/openstereo/plugins/` (`kinematics/` is a compact model: a menu entry, a
context-menu action, a dialog, one layer and a report section). The base
program keeps the stereonets, rose and fabric diagrams, the 3-D view,
statistics, fault analysis and paleostress.

## Where plugins live

A plugin is a Python file `name.py`, or a folder `name/` with an
`__init__.py` for larger plugins. OpenStereo looks for plugins in these
folders, in this order:

1. the folders in the environment variable `OPENSTEREO_PLUGIN_PATH`. The
   portable Linux and Windows packages set it to the `plugins` folder next to
   the program, which holds the plugins that come with the package;
2. the user's plugin folder:
   * Linux: `~/.local/share/OpenStereo/plugins`
   * Windows: `%APPDATA%\OpenStereo\plugins`
   * macOS: `~/Library/Application Support/OpenStereo/plugins`

   The **Open my plugin folder** button in Help → Plugins creates and opens
   this folder;
3. the plugins inside the installed package (`openstereo/plugins`).

If two folders hold a plugin with the same name, the first one found is
loaded. You can use this to try a changed copy of a built-in plugin.
Help → Plugins lists every plugin with what it adds and the traceback of
any that failed to load. Untick a plugin there to stop loading it (this
applies from the next start).

Plugins are ordinary Python code that runs with your permissions. Install
only plugins from sources you trust.

## A complete example

[`plugin_example/beta_diagram.py`](plugin_example/beta_diagram.py) is a
plugin of about 120 lines. It adds a *Beta diagram* layer to datasets of
planes: the intersections of all pairs of planes and their principal axis,
on the stereonet and in the 3-D view, plus a row in the Statistics report.
Copy it to your plugin folder and restart OpenStereo to see it. The tests in
`tests/test_plugins.py` load this exact file.

The skeleton:

```python
NAME = "Beta diagram"          # shown in Help > Plugins (default: file name)
VERSION = "1.0"
API_VERSION = 1                # plugin API the plugin was written for
DESCRIPTION = "Intersections of all pairs of planes and their principal axis."

def register(api):
    from openstereo.core.datasets import PlaneSet
    api.layer_type("beta", "Beta diagram", BetaStyle, target="stereonet", zbase=320,
                   draw=draw, draw3d=draw3d)
    api.add_default_layer("planes", "beta", visible=False)
    api.report_section(report_rows, classes=[PlaneSet])
```

OpenStereo imports the plugin as `openstereo_plugins.<name>` and calls
`register(api)` once, at start-up. If the import or `register` raises an
error, OpenStereo removes everything the plugin had registered, reports the
error in Help → Plugins and starts without the plugin.

## What `register(api)` can add

Every method below records the plugin as the owner of what it registers.
The fields are documented in `src/openstereo/registry.py`.

| Method | Adds |
|---|---|
| `api.dataset_type(cls, key, label, ...)` | a kind of data: how it is saved in projects (`to_dict`/`from_dict`), selected, described in the status bar, exported to CSV, merged, corrected for magnetic declination; its default layers |
| `api.layer_type(kind, label, style, target, zbase, draw, draw3d)` | a layer: its style dataclass (the Properties panel is generated from its fields), how it is drawn on the stereonet (`draw`) and in 3-D (`draw3d`), or the plugin panel that draws it (`target`) |
| `api.add_default_layer(data_kind, layer_kind, visible)` | a layer that new datasets of an existing kind get (e.g. `"planes"`) |
| `api.import_type(key, label, fields, build, guess, priority)` | a column layout in the import dialog (Open data, Paste data, New dataset); `guess(table)` can propose it for a table |
| `api.file_reader(name, sniff, open, filter, priority)` | a file format recognised by File → Open data |
| `api.table_handler(name, sniff, open)` | a text table that is handled without the import dialog |
| `api.report_section(rows, classes, first)` | rows in the Statistics report: `rows(item)` returns `[(label, html), ...]` |
| `api.panel(key, title, factory, order)` | a plot tab; `factory(controller)` returns a widget, usually a subclass of `openstereo.gui.plot_widgets.PlotPanel`, whose `toolbar.add_tool(icon, text, tooltip, slot)` adds icon buttons (icons in `openstereo.gui.icons.SVG`) |
| `api.menu_action(menu, text, callback, shortcut, order)` | an entry in the File, Data, Analysis or View menu; `callback(window)` |
| `api.context_action(key, text, when, callback, order)` | an entry in the layer-tree context menu: shown when `when(item, layer)` is true (`layer` is `None` on a dataset row); `callback(window, item, layer)` |
| `api.sample_folder(title, path)` | example files, listed under Help → Sample data |
| `api.style(cls)` | a style dataclass that is not tied to a layer type |
| `api.figure_source(key, title, draw, keys_option, data_options, targets)` | a plot that figures (pages of several plots) can show: `draw(target, project, options)` draws on a matplotlib `Figure` or `SubFigure` (API 2) |
| `api.project_data(key, default, save, load)` | data kept in the project outside the datasets, `project.extra(key)`: saved under `"extras"`, part of undo, kept when the plugin is missing (API 2) |
| `api.cli_command(name, help, configure, run)` | `openstereo NAME ...` without a window: `configure(parser)` adds `argparse` arguments, `run(args)` returns the exit status (API 2) |

`api.folder` is the plugin's own folder. Use it to find files that ship
with the plugin.

### Drawing functions

`draw(renderer, item, layer, view, z, fs)` draws on `renderer.ax`
(matplotlib) and returns the legend handles. It may instead return
`(handles, contour_set)` to get a colour bar. Project vectors with
`view.project_axes(v)` (axes) or `view.project_directions(v)` (vectors, as
in paleomagnetism), and add labels with `renderer.label(...)` and contours
with `renderer.contour(...)`. To show a problem with the data or the
parameters, raise `ValueError("message")`. The message then appears on the
plot, as it does for the base layers.

While the user drags to rotate the net (fast rotation mode), only artists
registered with `renderer.mover(artist, update)` are redrawn; the layer's
other artists are hidden until the mouse is released. `update(view)` moves
the artist to a new view, e.g.
`renderer.mover(h, lambda vw: h.set_data(*vw.project_axes(v)))`. Contours
drawn with `renderer.contour(...)` are registered automatically. For a map
that cannot be moved cheaply, `renderer.draft(factory)` registers a draft:
`factory()` is called only when a drag starts, adds simplified artists to
`renderer.ax` and returns `[(artist, update), ...]`; they are shown instead
of the hidden artists while dragging and removed by the full draw after it.

`draw3d(renderer, item, layer)` uses the helpers of
`plotting.view3d.Sphere3DRenderer`: `points`, `directions`, `planes`,
`arrows` and `ends`.

### Data classes

A dataset class must have a class attribute `kind` (a string), `__len__`
and `subset(index)`. The base datasets are frozen dataclasses with
read-only arrays (`openstereo.core.datasets.frozen`) and cached derived
quantities. Subsets keep the rows of their parent
(`openstereo.core.datasets.compose_index`). A subclass can keep the `kind`
of its parent so that the parent's tools apply: focal mechanisms are
`"faults"`, so P/T axes, right dihedra and paleostress work on them. It is
still saved under its own `key` ("focal").

## Conventions (as in the base program)

* Keep the science in modules without Qt or matplotlib, so that it can be
  tested and used in scripts. Import Qt only in the interface modules, and
  only when they are used (see `seismology/__init__.py`, which loads
  `gui.py` and `panel.py` on demand).
* Put default values of parameters in the style dataclasses, never in the
  numerical functions.
* Fail loudly. Raise `ValueError` with a clear message for bad data or
  parameters. Do not use a bare `except` and do not return a hidden default.
* Axes are x = E, y = N, z = up, with lower-hemisphere projection.
* Use explicit seeds for random sampling and bootstraps.
* Validate against external references and keep the reference values in
  the tests.
* Plugins can use only the libraries of the base program (numpy,
  matplotlib, PySide6) and pure-Python code they carry. The portable
  packages have no pip.
* Style class names are saved in project files, so they must be unique
  across plugins. Prefix them if needed (`BetaStyle`, not `Style`).

## Translations

Write the texts of a plugin in English and wrap them in `_()` from
`openstereo.i18n`, as in the base program (rules in
[TRANSLATING.md](TRANSLATING.md)). A plugin that is a folder can carry its
own translations in `name/locale/<code>.po`: the folder is found and merged
with the program's translations when the plugin loads. Texts the plugin
passes to `api.menu_action`, `api.context_action`, `api.panel` and
`api.sample_folder` are translated when shown, so mark them with `_()` or
`N_()` too; the same goes for `NAME` and `DESCRIPTION` (`N_()`), layer and
dataset type labels, import-type field names and file filters. Texts drawn
on figures and report rows are built with `_()` at drawing time. For the built-in plugins, `python tools/update_translations.py`
writes the template `name/locale/name.pot` once the `locale/` folder exists.

## Projects and missing plugins

Projects save each dataset under its type `key` and each layer under its
`kind` and style class. When a project is opened without the plugin that
made some of its datasets or layers, OpenStereo keeps them as they were
read, warns the user, and writes them back unchanged when the project is
saved. They come back when the plugin is installed again.

## Testing a plugin

```python
from openstereo.plugin_loader import PluginInfo, load
info = load(PluginInfo("my_plugin", Path("my_plugin.py"), "test"))
assert info.status == "loaded", info.error
```

Headless code can draw a project with
`openstereo.plotting.stereonet.StereonetRenderer(Figure()).draw(project)`.
See `tests/test_plugins.py`.
