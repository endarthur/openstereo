"""Registries of what OpenStereo can handle: dataset types, layer types,
import types, file readers, report sections, data that plugins keep in the
project, command-line commands and - for the interface - plot panels,
figure sources, menu entries and context-menu actions.

The base program registers its own types here (project.py) and plugins add
theirs through :class:`openstereo.plugin_loader.PluginAPI`, which calls the
``register_*`` functions below and records which plugin registered what.
Nothing in this module imports Qt; GUI entries only store callables that the
interface calls later.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from .i18n import N_  # labels translated where shown

API_VERSION = 2  # 2: figure_source, project_data, cli_command
BASE = "OpenStereo"  # owner of the types registered by the base program


# ====================================================================== data and layers
@dataclass
class DatasetType:
    """A dataset class and how the program handles it.

    ``key`` names the type in project files (``{"kind": key, ...}``); the
    class attribute ``cls.kind`` is what layers and tools test (a subclass,
    e.g. focal mechanisms, can keep the ``kind`` of its parent, "faults", and
    still be saved under its own key).

    Optional callables (``data`` is an instance of ``cls``):
      to_dict(data) -> dict, from_dict(dict) -> data   project files
      selection_vectors(data) -> (n, 3) or None          interactive selection
      plot_xy(data, view, index) -> (X, Y)               where rows plot (default: view.project_axes)
      describe(data, i) -> str                           status-bar text of one row
      export_columns(data) -> (header, columns)          Data > Export data (CSV)
      merge(list_of_data) -> data                        Data > Merge datasets
      correct_declination(data, east_deg) -> data        magnetic -> true north
      can_correct_declination(data) -> bool
      setup_item(item)                                   adjust a new item (layers, visibility)
    ``default_layers``: [(layer kind, visible)] for a new ``kind``.
    ``show_panel``: key of the plot panel to show after importing.
    """
    key: str
    cls: type
    label: str
    to_dict: Callable | None = None
    from_dict: Callable | None = None
    selection_vectors: Callable | None = None
    plot_xy: Callable | None = None
    describe: Callable | None = None
    export_columns: Callable | None = None
    export_float_format: str = ".2f"
    merge: Callable | None = None
    correct_declination: Callable | None = None
    can_correct_declination: Callable | None = None
    setup_item: Callable | None = None
    default_layers: list | None = None
    show_panel: str | None = None
    plugin: str = BASE

    @property
    def kind(self) -> str:
        return self.cls.kind


@dataclass
class LayerType:
    """A kind of layer: label, style dataclass and the plot it is drawn on.

    ``target``: "stereonet", "rose", "fabric", or the key of a plugin panel
    that draws it. Drawing functions (plugin layers; the base layers are drawn
    by the renderers themselves):
      draw(renderer, item, layer, view, z, fs) -> handles | (handles, contour set)
          on the stereonet (renderer: plotting.stereonet.StereonetRenderer)
      draw3d(renderer, item, layer) -> handles
          in the 3-D view (renderer: plotting.view3d.Sphere3DRenderer)
    ``zbase``: drawing order on the stereonet (100 density maps, 200 curves,
    300 points, 400 statistics). ``display_label(layer) -> str`` overrides the
    label in the layer tree. ``legend``: short text after the dataset name in
    plot legends, "<dataset> (<legend>)" (default: the label in lower case).
    """
    kind: str
    label: str
    style: type
    target: str = "stereonet"
    zbase: float = 300.0
    draw: Callable | None = None
    draw3d: Callable | None = None
    display_label: Callable | None = None
    plugin: str = BASE
    legend: str | None = None


@dataclass
class ImportType:
    """A column layout of the import dialog (File > Open data, Paste data,
    New dataset). ``build(table, columns) -> data``; ``guess(table) -> columns
    or None`` proposes this type for a table (higher ``priority`` first)."""
    key: str
    label: str
    fields: list
    build: Callable
    guess: Callable | None = None
    priority: int = 0
    plugin: str = BASE


@dataclass
class FileReader:
    """A file format opened by File > Open data. ``sniff(path, head) -> bool``
    (head: the first 4000 characters, '' for binary files) decides; the GUI
    then calls ``open(window, path)``. ``filter`` is a file-dialog filter, e.g.
    "Focal mechanisms, GCMT NDK (*.ndk)". ``priority``: higher first."""
    name: str
    sniff: Callable
    open: Callable
    filter: str = ""
    priority: int = 0
    plugin: str = BASE


@dataclass
class TableHandler:
    """A text table that is not opened with the import dialog, e.g. first-motion
    polarities. ``sniff(table) -> bool``; ``open(window, table, name, path)``."""
    name: str
    sniff: Callable
    open: Callable
    plugin: str = BASE


@dataclass
class ReportSection:
    """Rows added to the Statistics report of an item: ``rows(item) -> list of
    (label, html value)``, for datasets whose class is (a subclass of) one of
    ``classes`` (None: every dataset). ``first``: before the base statistics."""
    rows: Callable
    classes: tuple | None = None
    first: bool = False
    plugin: str = BASE


# ====================================================================== interface (callables only)
@dataclass
class PanelType:
    """A plot tab. ``factory(controller) -> QWidget`` (a plotting.gui panel);
    ``order``: tabs are sorted by it (base: Stereonet 10, Rose 20, Fabric 30,
    3D 40, Paleostress 50, Statistics 1000)."""
    key: str
    title: str
    factory: Callable
    order: int = 500
    plugin: str = BASE


@dataclass
class FigureSource:
    """A plot that figures (a page of several plots, such as the Figures
    tab's) can show. ``draw(target, project, options)`` draws ``project`` on
    ``target``, a matplotlib ``Figure`` or ``SubFigure`` covering exactly the
    frame (stay inside it: what falls outside is clipped on screen and runs
    over the neighbouring frames on the page); ``options`` is the frame's
    content. ``keys_option``: offers drawing the plot alone or with its legend
    beside it (``options["keys"]`` "none"/"beside"). ``data_options``: the
    frame may choose its datasets, layers and view. ``targets``:
    ``targets(project) -> [(label, value)]``, the choices of
    ``options["target"]`` (a dataset, an analysis)."""
    key: str
    title: str
    draw: Callable
    keys_option: bool = False
    data_options: bool = True
    targets: Callable | None = None
    plugin: str = BASE


@dataclass
class MenuAction:
    """Main-menu entry: ``callback(window)``. ``menu``: "File", "Data",
    "Analysis" or "View"; in the File menu entries go to the import section."""
    menu: str
    text: str
    callback: Callable
    shortcut: str | None = None
    order: int = 500
    plugin: str = BASE


@dataclass
class ContextAction:
    """Layer-tree context-menu entry: ``when(item, layer) -> bool`` (layer is
    None for the dataset row) and ``callback(window, item, layer)``."""
    key: str
    text: str
    when: Callable
    callback: Callable
    order: int = 500
    plugin: str = BASE


@dataclass
class SampleFolder:
    """A folder of example files listed in Help > Sample data."""
    title: str
    path: Any  # pathlib.Path
    plugin: str = BASE


# ====================================================================== project data, command line
@dataclass
class ProjectData:
    """Data a plugin keeps in the project (``project.extra(key)``), outside
    the datasets: figures, notes, settings of an analysis. ``default()``
    makes the value of a project that has none; ``save(value)`` returns
    something JSON can write and ``load(saved)`` reads it back. The value is
    saved under ``"extras": {key: ...}`` and is part of undo (it is copied
    with ``copy.deepcopy``). A project whose plugin is not loaded keeps the
    saved value as read and writes it back unchanged."""
    key: str
    default: Callable
    save: Callable = lambda v: v
    load: Callable = lambda d: d
    plugin: str = BASE


@dataclass
class CliCommand:
    """``openstereo NAME ...``: a command run without a window.
    ``configure(parser)`` adds the arguments to an ``argparse`` sub-parser and
    ``run(args) -> int`` runs it (the exit status). Nothing should import Qt."""
    name: str
    help: str
    configure: Callable
    run: Callable
    plugin: str = BASE


# ====================================================================== the registries
DATASET_TYPES: dict[str, DatasetType] = {}
LAYER_TYPES: dict[str, LayerType] = {}
STYLE_TYPES: dict[str, type] = {}
DEFAULT_LAYERS: dict[str, list] = {}
IMPORT_TYPES: dict[str, ImportType] = {}
FILE_READERS: list[FileReader] = []
TABLE_HANDLERS: list[TableHandler] = []
REPORT_SECTIONS: list[ReportSection] = []
PANELS: dict[str, PanelType] = {}
FIGURE_SOURCES: dict[str, FigureSource] = {}
PROJECT_DATA: dict[str, ProjectData] = {}
CLI_COMMANDS: dict[str, CliCommand] = {}
MENU_ACTIONS: list[MenuAction] = []
CONTEXT_ACTIONS: dict[str, ContextAction] = {}
SAMPLE_FOLDERS: list[SampleFolder] = []


class RegistryError(ValueError):
    pass


def _unique(registry: dict, key: str, what: str, new_owner: str):
    if key in registry:
        old = registry[key]
        owner = getattr(old, "plugin", BASE)
        raise RegistryError(f"{what} {key!r} is already registered by {owner} (registering {new_owner})")


def register_style(cls: type, plugin: str = BASE) -> type:
    """Style dataclasses are saved by class name: names must be unique."""
    old = STYLE_TYPES.get(cls.__name__)
    if old is not None and old is not cls:
        raise RegistryError(f"style class name {cls.__name__!r} is already used ({old.__module__}); "
                            f"rename the style of {plugin}")
    if cls.__name__ not in STYLE_TYPES:
        cls._os_plugin = plugin
    STYLE_TYPES[cls.__name__] = cls
    return cls


def register_dataset_type(t: DatasetType) -> DatasetType:
    _unique(DATASET_TYPES, t.key, "dataset type", t.plugin)
    if not isinstance(getattr(t.cls, "kind", None), str):
        raise RegistryError(f"{t.cls.__name__} needs a class attribute 'kind' (str)")
    if t.default_layers is not None:
        if t.kind in DEFAULT_LAYERS:
            raise RegistryError(f"default layers of kind {t.kind!r} are already defined; "
                                "use add_default_layer to add to them")
        DEFAULT_LAYERS[t.kind] = list(t.default_layers)
    DATASET_TYPES[t.key] = t
    return t


def register_layer_type(t: LayerType) -> LayerType:
    _unique(LAYER_TYPES, t.kind, "layer kind", t.plugin)
    register_style(t.style, t.plugin)
    LAYER_TYPES[t.kind] = t
    return t


def add_default_layer(data_kind: str, layer_kind: str, visible: bool = False) -> None:
    """Give new datasets of ``data_kind`` (e.g. "planes") a layer of ``layer_kind``."""
    if layer_kind not in LAYER_TYPES:
        raise RegistryError(f"unknown layer kind {layer_kind!r}: register it first")
    DEFAULT_LAYERS.setdefault(data_kind, []).append((layer_kind, bool(visible)))


def register_import_type(t: ImportType) -> ImportType:
    _unique(IMPORT_TYPES, t.key, "import type", t.plugin)
    IMPORT_TYPES[t.key] = t
    return t


def register_file_reader(r: FileReader) -> FileReader:
    FILE_READERS.append(r)
    FILE_READERS.sort(key=lambda x: -x.priority)
    return r


def register_table_handler(h: TableHandler) -> TableHandler:
    TABLE_HANDLERS.append(h)
    return h


def register_report_section(s: ReportSection) -> ReportSection:
    REPORT_SECTIONS.append(s)
    return s


def register_panel(p: PanelType) -> PanelType:
    _unique(PANELS, p.key, "panel", p.plugin)
    PANELS[p.key] = p
    return p


def register_figure_source(s: FigureSource) -> FigureSource:
    _unique(FIGURE_SOURCES, s.key, "figure source", s.plugin)
    FIGURE_SOURCES[s.key] = s
    return s


def register_project_data(d: ProjectData) -> ProjectData:
    _unique(PROJECT_DATA, d.key, "project data", d.plugin)
    PROJECT_DATA[d.key] = d
    return d


def register_cli_command(c: CliCommand) -> CliCommand:
    if c.name.startswith("-") or "." in c.name or "/" in c.name or "\\" in c.name:
        raise RegistryError(f"command name {c.name!r}: a plain word (it must not look like a file or an option)")
    _unique(CLI_COMMANDS, c.name, "command", c.plugin)
    CLI_COMMANDS[c.name] = c
    return c


def register_menu_action(a: MenuAction) -> MenuAction:
    if a.menu not in ("File", "Data", "Analysis", "View"):
        raise RegistryError(f"menu must be File, Data, Analysis or View, not {a.menu!r}")
    MENU_ACTIONS.append(a)
    return a


def register_context_action(a: ContextAction) -> ContextAction:
    _unique(CONTEXT_ACTIONS, a.key, "context action", a.plugin)
    CONTEXT_ACTIONS[a.key] = a
    return a


def register_sample_folder(s: SampleFolder) -> SampleFolder:
    SAMPLE_FOLDERS.append(s)
    return s


# ====================================================================== lookups
def dataset_type(data) -> DatasetType:
    """Registered type of a dataset (most specific class first)."""
    by_cls = {t.cls: t for t in DATASET_TYPES.values()}
    for c in type(data).__mro__:
        if c in by_cls:
            return by_cls[c]
    raise KeyError(f"{type(data).__name__} is not a registered dataset type")


def layer_type(kind: str) -> LayerType:
    try:
        return LAYER_TYPES[kind]
    except KeyError:
        raise KeyError(f"unknown layer kind {kind!r} (is the plugin that provides it installed?)") from None


def report_sections(data, first: bool) -> list[ReportSection]:
    return [s for s in REPORT_SECTIONS
            if s.first == first and (s.classes is None or isinstance(data, tuple(s.classes)))]


def context_actions(item, layer) -> list[ContextAction]:
    out = []
    for a in sorted(CONTEXT_ACTIONS.values(), key=lambda a: a.order):
        if a.when(item, layer):
            out.append(a)
    return out


def owned_by(plugin: str) -> dict[str, list[str]]:
    """What a plugin registered (for the Plugins dialog)."""
    out = {
        N_("dataset types"): [t.label for t in DATASET_TYPES.values() if t.plugin == plugin],
        N_("layers"): [t.label for t in LAYER_TYPES.values() if t.plugin == plugin],
        N_("import types"): [t.label for t in IMPORT_TYPES.values() if t.plugin == plugin],
        N_("file formats"): [r.name for r in FILE_READERS if r.plugin == plugin]
                        + [h.name for h in TABLE_HANDLERS if h.plugin == plugin],
        N_("plot tabs"): [p.title for p in PANELS.values() if p.plugin == plugin],
        N_("figure sources"): [f.title for f in FIGURE_SOURCES.values() if f.plugin == plugin],
        N_("project data"): [d.key for d in PROJECT_DATA.values() if d.plugin == plugin],
        N_("commands"): ["openstereo " + c.name for c in CLI_COMMANDS.values() if c.plugin == plugin],
        N_("menu entries"): [a.text.replace("&", "") for a in MENU_ACTIONS if a.plugin == plugin],
        N_("context actions"): [a.text for a in CONTEXT_ACTIONS.values() if a.plugin == plugin],
        N_("report sections"): [", ".join(c.__name__ for c in s.classes) if s.classes else N_("all datasets")
                            for s in REPORT_SECTIONS if s.plugin == plugin],
    }
    return {k: v for k, v in out.items() if v}


def unregister_plugin(plugin: str) -> None:
    """Remove everything a plugin registered (used when its register() fails
    half-way, so that a broken plugin leaves nothing behind)."""
    own_kinds = {t.kind for t in DATASET_TYPES.values() if t.plugin == plugin and t.default_layers is not None}
    for k in own_kinds:  # S20: defined by register_dataset_type, so it must go with the type
        DEFAULT_LAYERS.pop(k, None)
    for reg in (DATASET_TYPES, LAYER_TYPES, IMPORT_TYPES, PANELS, CONTEXT_ACTIONS, FIGURE_SOURCES,
                PROJECT_DATA, CLI_COMMANDS):
        for k in [k for k, v in reg.items() if v.plugin == plugin]:
            del reg[k]
    for lst in (FILE_READERS, TABLE_HANDLERS, REPORT_SECTIONS, MENU_ACTIONS, SAMPLE_FOLDERS):
        lst[:] = [x for x in lst if x.plugin != plugin]
    for name in [n for n, c in STYLE_TYPES.items() if getattr(c, "_os_plugin", None) == plugin]:
        del STYLE_TYPES[name]
    kinds = {t.kind for t in DATASET_TYPES.values()}
    for k in list(DEFAULT_LAYERS):
        DEFAULT_LAYERS[k] = [(lk, v) for lk, v in DEFAULT_LAYERS[k] if lk in LAYER_TYPES]
        if not DEFAULT_LAYERS[k] and k not in kinds:
            del DEFAULT_LAYERS[k]
