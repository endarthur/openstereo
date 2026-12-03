"""OpenStereo without a window: the commands plugins register
(:func:`openstereo.plugin_loader.PluginAPI.cli_command`).

::

    openstereo NAME [arguments]     a registered command
    openstereo --commands           list them

``openstereo`` alone, or followed by files, opens the program. A first
argument that is an existing file is always opened, never taken as a
command. The plugins disabled in Help > Plugins are not loaded here either.
Exit status: what the command returns, 2 for a usage error.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import registry as R

__all__ = ["is_command", "main", "parser"]


def is_command(argv: list[str]) -> bool:
    """Whether ``argv`` (without the program name) asks for a command rather
    than the window. Cheap: plugins are loaded only when it may be one."""
    if not argv or argv[0].startswith("-") and argv[0] not in ("--commands", "-h", "--help"):
        return False
    if argv[0] in ("--commands", "-h", "--help"):
        return True
    if Path(argv[0]).exists():
        return False
    load()
    return argv[0] in R.CLI_COMMANDS


def load(disabled=None) -> None:
    from .plugin_loader import load_plugins
    load_plugins(disabled=_disabled() if disabled is None else disabled)


def _disabled() -> list:
    """The plugins unticked in Help > Plugins (QtCore's settings only: no window)."""
    try:
        from PySide6.QtCore import QSettings
    except ImportError:
        return []
    v = QSettings("OpenStereo", "OpenStereo").value("plugins/disabled", [])
    return [v] if isinstance(v, str) else list(v or [])


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="openstereo", description="OpenStereo without a window (run without "
                                "arguments, or with files, for the program).")
    p.add_argument("--commands", action="store_true", help="list the commands and stop")
    sub = p.add_subparsers(dest="command", metavar="COMMAND")
    for c in sorted(R.CLI_COMMANDS.values(), key=lambda c: c.name):
        sp = sub.add_parser(c.name, help=c.help, description=c.help)
        c.configure(sp)
        sp.set_defaults(_run=c.run)
    return p


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    load()
    p = parser()
    args = p.parse_args(argv)
    if args.commands or args.command is None:
        if not R.CLI_COMMANDS:
            print("no commands (no loaded plugin registers one)")
        for c in sorted(R.CLI_COMMANDS.values(), key=lambda c: c.name):
            print(f"{c.name:12s} {c.help}  [{c.plugin}]")
        return 0 if args.commands else 2
    return int(args._run(args) or 0)
