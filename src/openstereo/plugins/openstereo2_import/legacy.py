"""Reading OpenStereo 2 project files (``.openstereo``, PyQt5 version, 2017-2021).

A project is a zip with ``project_data.json`` (global settings and the item
tree) plus one ``.os_lyr`` JSON per item (its plot settings). Data files are
either linked (path relative to the project folder, often with Windows
separators) or packed (stored flat inside the zip; see :func:`packed_members`).

Settings are merged over OpenStereo 2's own defaults (``os2_defaults.json``,
dumped from the OS2 classes) exactly as OS2 did when it opened a project
(``DataItem.item_settings`` setter, a ChainMap per settings group), so keys
that older OS2 versions did not write get the value OS2 would have used.
No Qt, no numpy here.
"""
from __future__ import annotations

import json
import os.path
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath

from openstereo.i18n import _

_DEFAULTS = None


class LegacyProjectError(ValueError):
    """The file cannot be read as an OpenStereo 2 project (message for the user)."""


def defaults() -> dict:
    global _DEFAULTS
    if _DEFAULTS is None:
        _DEFAULTS = json.loads((Path(__file__).with_name("os2_defaults.json")).read_text(encoding="utf-8"))
    return _DEFAULTS


def merge_settings(data_type: str, stored: dict) -> dict:
    """OS2's item_settings setter: stored groups over the defaults of the type."""
    base = defaults().get(data_type, {}).get("settings", {})
    out = {k: dict(v) if isinstance(v, dict) else v for k, v in base.items()}
    for name, val in (stored or {}).items():
        if isinstance(val, dict) and isinstance(out.get(name), dict):
            out[name] = {**out[name], **val}
        else:
            out[name] = val
    return out


def merge_checked(data_type: str, stored: dict) -> dict:
    """OS2: default_checked of the class, then the stored check states."""
    out = dict(defaults().get(data_type, {}).get("checked", {}))
    out.update(stored or {})
    return out


def merge_global(stored: dict) -> dict:
    out = {k: dict(v) for k, v in defaults()["_global"].items()}
    for name, val in (stored or {}).items():
        if isinstance(val, dict) and isinstance(out.get(name), dict):
            out[name] = {**out[name], **val}
        else:
            out[name] = val
    return out


@dataclass
class LegacyItem:
    name: str
    data_type: str  # key of the .os_lyr file: plane_data, line_data, fault_data...
    settings: dict  # merged with the OS2 defaults
    raw_settings: dict  # as stored in the .os_lyr (to tell what an old OS2 did not write)
    path: str | None  # data source as stored (None for single items and faults)
    id: int | None
    checked: bool  # the item and all its groups were checked
    checked_plots: dict  # merged with the OS2 defaults
    kwargs: dict  # import options of OpenStereo 2 (columns, header, dialect...)
    group: tuple = ()  # names of the enclosing groups (flattened in 3.0)
    index: int = 0

    @property
    def display_name(self) -> str:
        return " / ".join((*self.group, self.name))

    def plot(self, *names, default=False) -> bool:
        """Check state of a plot under any of its names (they changed between OS2 versions)."""
        for n in names:
            if n in self.checked_plots:
                return bool(self.checked_plots[n])
        return default


@dataclass
class LegacyProject:
    path: Path
    version: str
    settings: dict  # global_settings merged with the OS2 defaults
    items: list[LegacyItem]
    packed: bool
    members: set
    problems: list[tuple[str, str]] = field(default_factory=list)  # (item, message)
    n_groups: int = 0

    def read_member(self, name: str) -> bytes:
        with zipfile.ZipFile(self.path) as z:
            return z.read(name)


def is_legacy_project(path) -> bool:
    """True for a zip holding project_data.json."""
    try:
        with zipfile.ZipFile(path) as z:
            return "project_data.json" in z.namelist()
    except (zipfile.BadZipFile, OSError):  # not a zip (or unreadable): not a project
        return False


def stored_parts(stored: str) -> tuple:
    stored = str(stored)
    return PureWindowsPath(stored).parts if "\\" in stored else Path(stored).parts


def stored_name(stored: str) -> str:
    parts = stored_parts(stored)
    return parts[-1] if parts else str(stored)


def packed_members(items) -> dict:
    """item index -> zip member of its data, replaying OS2's save_project_item
    (os_base.py 1571-1583): data are stored flat under their file name, a
    second *different* file with the same name as ``name(1).ext``, while the
    item keeps its original path. Items come in save (depth-first) order."""
    out, used = {}, {}
    for i, it in enumerate(items):
        if not it.path:
            continue
        fname = stored_name(it.path)  # os.path.basename on the machine that saved
        stem, ext = os.path.splitext(fname)
        k = 1
        while fname in used and used[fname] != it.path:
            fname = f"{stem}({k}){ext}"
            k += 1
        used[fname] = it.path
        out[i] = fname
    return out


def _load_json(z: zipfile.ZipFile, name: str):
    raw = z.read(name)
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return json.loads(raw.decode(enc))
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot decode {name}")


def read_project(path) -> LegacyProject:
    """Raises LegacyProjectError with a message for the user."""
    path = Path(path)
    try:
        z = zipfile.ZipFile(path)
    except FileNotFoundError:
        raise LegacyProjectError(_("{file}: file not found").format(file=path.name)) from None
    except (zipfile.BadZipFile, OSError) as exc:
        raise LegacyProjectError(_("{file} is not an OpenStereo 2 project: the file is damaged or is not a "
                                   "zip archive ({error})").format(file=path.name, error=exc)) from None
    with z:
        members = set(z.namelist())
        if "project_data.json" not in members:
            raise LegacyProjectError(_("{file} is not an OpenStereo 2 project: it has no project_data.json").format(
                file=path.name))
        try:
            data = _load_json(z, "project_data.json")
        except (ValueError, zipfile.BadZipFile, OSError, EOFError) as exc:
            raise LegacyProjectError(_("{file}: project_data.json cannot be read ({error})").format(
                file=path.name, error=exc)) from None
        if not isinstance(data, dict) or not isinstance(data.get("items", []), list):
            raise LegacyProjectError(_("{file}: project_data.json is not an OpenStereo 2 project description").format(
                file=path.name))
        gs = merge_global(data.get("global_settings") if isinstance(data.get("global_settings"), dict) else {})
        packed = str(gs.get("general_settings", {}).get("packeddata", "no")).lower() == "yes"
        items: list[LegacyItem] = []
        problems: list[tuple[str, str]] = []
        n_groups = 0

        def walk(entries, group, group_checked):
            nonlocal n_groups
            for d in entries:
                if not isinstance(d, dict):
                    continue
                name = str(d.get("name", "item"))
                if d.get("items") is not None:  # a group
                    n_groups += 1
                    walk(d["items"], (*group, name), group_checked and bool(d.get("checked", True)))
                    continue
                shown = " / ".join((*group, name))
                lyr = d.get("layer_settings_file") or name + ".os_lyr"
                if lyr not in members:
                    problems.append((shown, f"its settings file {lyr!r} is missing from the project"))
                    continue
                try:
                    s = _load_json(z, lyr)
                except (ValueError, zipfile.BadZipFile, OSError, EOFError) as exc:
                    problems.append((shown, f"its settings file {lyr!r} cannot be read ({exc})"))
                    continue
                if not isinstance(s, dict) or not s:
                    problems.append((shown, "empty settings file"))
                    continue
                data_type = next(iter(s))
                raw = s[data_type] if isinstance(s[data_type], dict) else {}
                items.append(LegacyItem(
                    name=name,
                    data_type=data_type,
                    settings=merge_settings(data_type, raw),
                    raw_settings=raw,
                    path=d.get("path") or None,
                    id=d.get("id"),
                    checked=group_checked and bool(d.get("checked", True)),
                    checked_plots=merge_checked(data_type, d.get("checked_plots")
                                                if isinstance(d.get("checked_plots"), dict) else {}),
                    kwargs=d.get("kwargs") if isinstance(d.get("kwargs"), dict) else {},
                    group=group,
                    index=len(items),
                ))

        walk(data.get("items") or [], (), True)
    return LegacyProject(path, str(data.get("version", "?")), gs, items, packed, members, problems, n_groups)
