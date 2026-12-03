"""Watch a project file and redraw its figures when it is saved.

``openstereo watch PROJECT -o figs/`` keeps running beside the program:
each time the project is saved, it writes the figures again (and, with
``--fields stats.tex``, the LaTeX macros). With ``latexmk -pvc`` running on
the paper, the paper's PDF follows every save: change a figure in
OpenStereo, press Ctrl+S, and the paper shows it.

It polls the file's size and time (no extra packages, the same on every
system) once a ``interval``; a change is acted on once the file has stopped
changing for ``settle`` seconds, so a save still being written is not read
half-way. A rebuild that fails is reported and the watch goes on: the next
save tries again.
"""
# Written for OpenStereo by Arthur Endlein and contributors, 2026.
# The OpenStereo authors may use, change and redistribute this code under any
# licence they choose (for example GPL-3.0-or-later, like OpenStereo itself).
from __future__ import annotations

import time
import traceback
from pathlib import Path
from typing import Callable

__all__ = ["stamp", "watch"]


def stamp(path: Path) -> tuple[int, int] | None:
    """(modification time in ns, size) of a file; None if it is not there."""
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return st.st_mtime_ns, st.st_size


def watch(path, rebuild: Callable[[], object], interval: float = 1.0, settle: float = 0.3, stop=None,
          log: Callable[[str], object] = print) -> int:
    """Call ``rebuild()`` now and after each change of the file at ``path``
    until ``stop`` (a ``threading.Event``) is set or Ctrl+C. Returns the
    number of rebuilds. ``rebuild`` raising is logged; the watch goes on."""
    path = Path(path)
    last = None
    count = 0

    def wait(seconds):
        if stop is not None:
            return stop.wait(seconds)
        time.sleep(seconds)
        return False

    try:
        while stop is None or not stop.is_set():
            now = stamp(path)
            if now is not None and now != last:
                if wait(settle):
                    break
                if stamp(path) != now:  # still being written: look again
                    continue
                try:
                    rebuild()
                    count += 1
                except Exception as exc:  # a bad save is reported, the next one is tried
                    log(f"{time.strftime('%H:%M:%S')}  could not redraw: {exc}")
                    if not isinstance(exc, (ValueError, OSError, KeyError)):
                        log(traceback.format_exc().rstrip())
                last = now
            if wait(interval):
                break
    except KeyboardInterrupt:
        log("stopped")
    return count
