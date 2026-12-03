"""Finds and loads plugins.

A plugin is a Python file ``<name>.py`` - or a folder ``<name>/`` with an
``__init__.py``, for larger plugins - in one of the plugin folders, searched
in this order (the first plugin of a given name wins):

1. the folders in the environment variable ``OPENSTEREO_PLUGIN_PATH``
   (separated by ``os.pathsep``; the portable packages set it to their
   ``plugins`` folder);
2. the user's plugin folder (:func:`user_plugin_dir`);
3. the plugins shipped inside the package (``openstereo/plugins``).

The module must define ``register(api)``; it may define ``NAME``,
``VERSION``, ``DESCRIPTION`` and ``API_VERSION`` (the plugin API it was
written for; default 1). ``register`` receives a :class:`PluginAPI` and adds
dataset types, layers, readers, panels... to :mod:`openstereo.registry`.

A plugin that fails to import or to register is reported (with its
traceback) and everything it had registered is removed: it never stops the
program. Plugins are modules named ``openstereo_plugins.<name>``, so a
folder plugin can use relative imports between its files.

Plugins are ordinary Python code running with the user's permissions:
install only plugins from sources you trust.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import traceback
import types
from dataclasses import dataclass, field
from pathlib import Path

from . import registry as R

NAMESPACE = "openstereo_plugins"
ENV_VAR = "OPENSTEREO_PLUGIN_PATH"


def user_plugin_dir() -> Path:
    """Per-user plugin folder: %APPDATA%\\OpenStereo\\plugins (Windows),
    ~/Library/Application Support/OpenStereo/plugins (macOS),
    $XDG_DATA_HOME/OpenStereo/plugins or ~/.local/share/OpenStereo/plugins."""
    if sys.platform.startswith("win"):
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "OpenStereo" / "plugins"


def builtin_plugin_dir() -> Path:
    return Path(__file__).resolve().parent / "plugins"


def plugin_dirs() -> list[tuple[Path, str]]:
    """[(folder, origin)] in search order (folders that do not exist included)."""
    out = [(Path(p), ENV_VAR) for p in os.environ.get(ENV_VAR, "").split(os.pathsep) if p.strip()]
    out.append((user_plugin_dir(), "user folder"))
    out.append((builtin_plugin_dir(), "built-in"))
    return out


@dataclass
class PluginInfo:
    name: str  # file or folder name: the plugin's identity
    path: Path
    origin: str
    status: str = "found"  # loaded | disabled | error | shadowed
    title: str = ""
    version: str = ""
    description: str = ""
    error: str = ""
    module: types.ModuleType | None = field(default=None, repr=False)

    @property
    def contributes(self) -> dict:
        return R.owned_by(self.name) if self.status == "loaded" else {}


class PluginAPI:
    """What ``register(api)`` receives. Every method registers one thing on
    behalf of the plugin (see :mod:`openstereo.registry` for the fields)."""

    API_VERSION = R.API_VERSION

    def __init__(self, name: str, folder: Path):
        self.name = name
        self.folder = folder  # folder of the plugin file (or the plugin folder)

    # data and layers
    def dataset_type(self, cls, key: str, label: str, **kw) -> R.DatasetType:
        return R.register_dataset_type(R.DatasetType(key, cls, label, plugin=self.name, **kw))

    def layer_type(self, kind: str, label: str, style, target: str = "stereonet", **kw) -> R.LayerType:
        return R.register_layer_type(R.LayerType(kind, label, style, target, plugin=self.name, **kw))

    def style(self, cls):
        return R.register_style(cls, self.name)

    def add_default_layer(self, data_kind: str, layer_kind: str, visible: bool = False) -> None:
        R.add_default_layer(data_kind, layer_kind, visible)

    def import_type(self, key: str, label: str, fields: list, build, guess=None, priority: int = 0):
        return R.register_import_type(R.ImportType(key, label, list(fields), build, guess, priority, self.name))

    def file_reader(self, name: str, sniff, open, filter: str = "", priority: int = 0):
        return R.register_file_reader(R.FileReader(name, sniff, open, filter, priority, self.name))

    def table_handler(self, name: str, sniff, open):
        return R.register_table_handler(R.TableHandler(name, sniff, open, self.name))

    def report_section(self, rows, classes=None, first: bool = False):
        return R.register_report_section(R.ReportSection(rows, tuple(classes) if classes else None, first,
                                                         self.name))

    # interface
    def panel(self, key: str, title: str, factory, order: int = 500):
        return R.register_panel(R.PanelType(key, title, factory, order, self.name))

    def figure_source(self, key: str, title: str, draw, **kw) -> R.FigureSource:
        """A plot that figures can show (see :class:`openstereo.registry.FigureSource`)."""
        return R.register_figure_source(R.FigureSource(key, title, draw, plugin=self.name, **kw))

    def menu_action(self, menu: str, text: str, callback, shortcut: str | None = None, order: int = 500):
        return R.register_menu_action(R.MenuAction(menu, text, callback, shortcut, order, self.name))

    def context_action(self, key: str, text: str, when, callback, order: int = 500):
        return R.register_context_action(R.ContextAction(f"{self.name}.{key}", text, when, callback, order,
                                                         self.name))

    def sample_folder(self, title: str, path) -> R.SampleFolder:
        return R.register_sample_folder(R.SampleFolder(title, Path(path), self.name))

    # project and command line
    def project_data(self, key: str, default, save=None, load=None) -> R.ProjectData:
        """Data kept in the project, ``project.extra(key)`` (see
        :class:`openstereo.registry.ProjectData`)."""
        kw = {k: v for k, v in (("save", save), ("load", load)) if v is not None}
        return R.register_project_data(R.ProjectData(key, default, plugin=self.name, **kw))

    def cli_command(self, name: str, help: str, configure, run) -> R.CliCommand:
        """``openstereo NAME ...`` without a window (see
        :class:`openstereo.registry.CliCommand`)."""
        return R.register_cli_command(R.CliCommand(name, help, configure, run, plugin=self.name))


_loaded: list[PluginInfo] | None = None


def candidates(dirs=None) -> list[PluginInfo]:
    """Plugins found in the plugin folders (not imported)."""
    found: list[PluginInfo] = []
    seen: set[str] = set()
    for folder, origin in (plugin_dirs() if dirs is None else dirs):
        folder = Path(folder)
        if not folder.is_dir():
            continue
        for p in sorted(folder.iterdir()):
            if p.name.startswith(("_", ".")):
                continue
            if p.is_file() and p.suffix == ".py":
                name, entry = p.stem, p
            elif p.is_dir() and (p / "__init__.py").is_file():
                name, entry = p.name, p / "__init__.py"
            else:
                continue
            info = PluginInfo(name, entry, origin)
            if not name.isidentifier():
                info.status, info.error = "error", f"'{name}' is not a valid Python module name"
            elif name in seen:
                info.status = "shadowed"
                info.error = "a plugin with the same name was found earlier in the search path"
            seen.add(name)
            found.append(info)
    return found


def _namespace() -> types.ModuleType:
    ns = sys.modules.get(NAMESPACE)
    if ns is None:
        ns = types.ModuleType(NAMESPACE)
        ns.__path__ = []  # a package without files: submodules are added by the loader
        sys.modules[NAMESPACE] = ns
    return ns


def _import(info: PluginInfo) -> types.ModuleType:
    ns = _namespace()
    modname = f"{NAMESPACE}.{info.name}"
    is_pkg = info.path.name == "__init__.py"
    spec = importlib.util.spec_from_file_location(
        modname, info.path, submodule_search_locations=[str(info.path.parent)] if is_pkg else None)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {info.path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        _forget(info.name)
        raise
    setattr(ns, info.name, mod)
    return mod


def _forget(name: str) -> None:
    prefix = f"{NAMESPACE}.{name}"
    for k in [k for k in sys.modules if k == prefix or k.startswith(prefix + ".")]:
        del sys.modules[k]


def load(info: PluginInfo) -> PluginInfo:
    """Import one plugin and call its register(); errors are recorded in ``info``."""
    try:
        mod = _import(info)
        info.module = mod
        info.title = str(getattr(mod, "NAME", info.name))
        info.version = str(getattr(mod, "VERSION", ""))
        info.description = str(getattr(mod, "DESCRIPTION", (mod.__doc__ or "").strip().split("\n")[0]))
        need = int(getattr(mod, "API_VERSION", 1))
        if need > R.API_VERSION:
            raise RuntimeError(f"needs plugin API {need}; this OpenStereo provides {R.API_VERSION} - "
                               "update OpenStereo")
        reg = getattr(mod, "register", None)
        if not callable(reg):
            raise RuntimeError("the plugin has no register(api) function")
        folder = info.path.parent
        reg(PluginAPI(info.name, folder))
        if info.path.name == "__init__.py" and (folder / "locale").is_dir():
            from . import i18n  # translations of a package plugin (see docs/TRANSLATING.md)
            i18n.add_catalog_dir(folder / "locale")
    except (Exception, SystemExit):  # noqa: BLE001 - a broken plugin (even one calling sys.exit) is reported, never fatal
        R.unregister_plugin(info.name)
        _forget(info.name)
        info.module = None
        info.status = "error"
        info.error = traceback.format_exc()
        return info
    info.status = "loaded"
    return info


def load_plugins(disabled=(), dirs=None, reload: bool = False) -> list[PluginInfo]:
    """Load every plugin found (once per process; ``reload`` is for tests).
    ``disabled``: names not to load."""
    global _loaded
    if _loaded is not None and not reload:
        return _loaded
    from . import importers, project  # noqa: F401 - the base types are registered first (dialog order)
    if reload and _loaded is not None:
        for info in _loaded:
            if info.status == "loaded":
                R.unregister_plugin(info.name)
                _forget(info.name)
    out = []
    for info in candidates(dirs):
        if info.status in ("error", "shadowed"):
            out.append(info)
            continue
        if info.name in disabled:
            info.status = "disabled"
            out.append(info)
            continue
        out.append(load(info))
    _loaded = out
    return out


def loaded_plugins() -> list[PluginInfo]:
    return list(_loaded or [])


def plugin_module(name: str) -> types.ModuleType:
    """The module of a loaded plugin (e.g. to call its functions from a script)."""
    for info in loaded_plugins():
        if info.name == name and info.status == "loaded":
            return info.module
    raise KeyError(f"plugin {name!r} is not loaded")
