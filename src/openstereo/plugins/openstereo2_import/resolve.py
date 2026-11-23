"""Finding the data files of linked OpenStereo 2 projects.

OS2 stored paths relative to the project folder (``os.path.relpath`` on the
machine that saved, so often with Windows separators and ``..``); packed
projects and some old ones keep absolute paths. Tried in order: relative to
the project, as absolute, the same file name next to the project, then extra
folders (the sample data of 3.0, folders the user pointed at)."""
from __future__ import annotations

from pathlib import Path

from .legacy import stored_name, stored_parts

__all__ = ["candidates", "resolve", "search_folder", "stored_name"]


def candidates(stored: str, project_dir: Path, extra_dirs=()) -> list[Path]:
    parts = stored_parts(stored)
    name = parts[-1] if parts else stored
    out = []
    try:
        out.append(project_dir.joinpath(*parts))  # an absolute first part (C:\, /) replaces project_dir
    except (TypeError, ValueError):
        pass
    p = Path(stored)
    if p.is_absolute():
        out.append(p)
    out.append(project_dir / name)
    for d in extra_dirs:
        out.append(Path(d) / name)
    return out


def resolve(stored: str, project_dir: Path, extra_dirs=()) -> Path | None:
    for c in candidates(stored, project_dir, extra_dirs):
        try:
            if c.is_file():
                return c.resolve()
        except (OSError, ValueError):
            continue
    return None


def search_folder(folder: Path, names: set[str], max_files: int = 50_000) -> dict[str, Path]:
    """Recursive search of ``folder`` for files called one of ``names`` (case-insensitive)."""
    found: dict[str, Path] = {}
    lower = {n.lower(): n for n in names}
    try:
        for i, p in enumerate(Path(folder).rglob("*")):
            if i > max_files or len(found) == len(names):
                break
            n = lower.get(p.name.lower())
            if n and n not in found and p.is_file():
                found[n] = p
    except OSError:
        pass
    return found
