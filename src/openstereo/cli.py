"""OpenStereo without a window: figures and numbers for scripts, Makefiles
and LaTeX papers.

::

    openstereo figures PROJECT [--list] [-f TITLE ...] [-o OUT] [--format pdf] [--dpi 300]
    openstereo fields  PROJECT [-o stats.tex] [--prefix os] [-f TITLE ...]
    openstereo watch   PROJECT [-o figs/] [--fields stats.tex] [figures' options]

``figures`` draws the figures of a project (the Figures tab) to files:
``-o`` is a folder (one file per figure, named from its title: "Figure 2"
-> ``figure-2.pdf``) or, for one figure, a file. Formats: pdf (vectors; the
PDF carries its figure), svg, eps, png, tif, pgf (for ``\\input`` in LaTeX:
the document's fonts typeset the text) and compo.json. ``--list`` prints the
figures.

``fields`` writes the statistics of the project's datasets and the captions
of its figures as LaTeX macros (:mod:`openstereo.latex`); ``-o -`` (the
default) prints them.

``watch`` keeps running and does what ``figures`` (and, with ``--fields``,
``fields``) does each time the project is saved (:mod:`openstereo.watch`).

Nothing here imports Qt. Exit status 0 on success, 2 for a usage error, 1
when a figure or the project cannot be read.
"""
# Written for OpenStereo by Arthur Endlein and contributors, 2026.
# The OpenStereo authors may use, change and redistribute this code under any
# licence they choose (for example GPL-3.0-or-later, like OpenStereo itself).
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

__all__ = ["COMMANDS", "main"]

COMMANDS = ("figures", "fields", "watch")
FORMATS = ("pdf", "svg", "eps", "png", "tif", "pgf", "compo.json")


def _project(path: str):
    import matplotlib
    matplotlib.use("Agg")
    from .project import Project
    return Project.load(path)


def _pick(project, titles):
    """The figures named (by title, or by number from 1), in that order."""
    if not titles:
        return list(project.figures)
    out = []
    for t in titles:
        hit = [f for f in project.figures if f.title == t]
        if not hit and t.isdigit() and 1 <= int(t) <= len(project.figures):
            hit = [project.figures[int(t) - 1]]
        if not hit:
            raise LookupError(f"no figure {t!r} (the project has: "
                              + ", ".join(repr(f.title) for f in project.figures) + ")")
        out.append(hit[0])
    return out


def slug(title: str) -> str:
    """A file name from a figure's title: "Figure 2 (sets)" -> "figure-2-sets"."""
    s = re.sub(r"[^\w]+", "-", title.lower(), flags=re.UNICODE).strip("-")
    return s or "figure"


def _figures(args) -> int:
    from .plotting.composition import export_figure, host_fields
    project = _project(args.project)
    if args.list:
        for k, f in enumerate(project.figures, 1):
            w, h = f.page.mm
            print(f"{k}\t{f.title}\t{w:g} x {h:g} mm\t{len(f.frames)} frames")
        return 0
    figs = _pick(project, args.figure)
    if not figs:
        print("the project has no figures (make them in the Figures tab)", file=sys.stderr)
        return 1
    if args.check:
        from .plotting.composition import check_figure
        errors = 0
        for fig in figs:
            for iss in check_figure(fig, {"project": project, "fields": host_fields(project, fig)}):
                errors += iss["level"] == "error"
                print(f"{fig.title}\t{iss['level']}\t{iss['frame'] or 'page'}\t{iss['message']}")
        return 1 if errors else 0
    if args.atlas:
        from .plotting.composition import export_atlas
        export_atlas(figs, project, args.atlas, header=args.header or "", footer=args.footer,
                     without_caption=args.no_caption)
        if not args.quiet:
            print(args.atlas)
        return 0
    out = Path(args.output) if args.output else Path(".")
    ext = args.format
    single = len(figs) == 1 and out.suffix and not out.is_dir()
    if not single:
        out.mkdir(parents=True, exist_ok=True)
    written = []
    for fig in figs:
        path = out if single else out / f"{slug(fig.title)}.{ext}"
        env = {"project": project, "fields": host_fields(project, fig)}
        export_figure(fig, env, path, dpi=args.dpi, without_caption=args.no_caption)
        written.append(path)
        if not args.quiet:
            print(path)
    return 0


def _fields(args) -> int:
    from .latex import latex_macros
    project = _project(args.project)
    figs = _pick(project, args.figure) if args.figure else None
    text = latex_macros(project, figs, prefix=args.prefix)
    if args.output in (None, "-"):
        sys.stdout.write(text)
    else:
        Path(args.output).write_text(text, encoding="utf-8")
        if not args.quiet:
            print(args.output)
    return 0


def _watch(args) -> int:
    """Redraw the figures (and the macros) each time the project is saved."""
    import time

    from .watch import watch
    _project(args.project)  # fails now (exit 1) if the project cannot be read at all

    def rebuild():
        project = _project(args.project)
        figs = _pick(project, args.figure)
        out = Path(args.output) if args.output else Path(".")
        out.mkdir(parents=True, exist_ok=True)
        from .plotting.composition import export_figure, host_fields
        written = []
        for fig in figs:
            path = out / f"{slug(fig.title)}.{args.format}"
            export_figure(fig, {"project": project, "fields": host_fields(project, fig)}, path, dpi=args.dpi,
                          without_caption=args.no_caption)
            written.append(path)
        if args.fields:
            from .latex import latex_macros
            Path(args.fields).write_text(latex_macros(project, prefix=args.prefix), encoding="utf-8")
            written.append(Path(args.fields))
        if not args.quiet:
            print(f"{time.strftime('%H:%M:%S')}  " + ", ".join(str(p) for p in written), flush=True)

    if not args.quiet:
        print(f"watching {args.project} (Ctrl+C stops)", flush=True)
    watch(args.project, rebuild, interval=args.interval, log=lambda s: print(s, file=sys.stderr, flush=True))
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="openstereo", description="OpenStereo without a window: figures and "
                                "LaTeX macros from a project (run without arguments for the program).")
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("figures", help="draw the project's figures to files")
    f.add_argument("project")
    f.add_argument("-f", "--figure", action="append", help="a figure's title or number (repeatable; "
                   "default: all)")
    f.add_argument("-o", "--output", help="a folder (default: here), or a file for one figure")
    f.add_argument("--format", choices=FORMATS, default="pdf", help="when writing to a folder (default: pdf)")
    f.add_argument("--dpi", type=float, default=300.0, help="for png and tif (default: 300)")
    f.add_argument("--no-caption", action="store_true", help="leave out the caption frame (the document "
                   "typesets it: \\caption{\\oscaption{title}} from 'openstereo fields')")
    f.add_argument("--list", action="store_true", help="list the figures and stop")
    f.add_argument("--check", action="store_true", help="check the figures for their journal (text and line "
                   "sizes, resolution, frames off the page...): one problem a line; exit 1 on errors")
    f.add_argument("--atlas", metavar="PDF", help="all the figures (or those of -f) as the pages of one PDF")
    f.add_argument("--header", help="atlas: text above each page (fields: {page}, {pages}, {title}...)")
    f.add_argument("--footer", default="{page} / {pages}", help="atlas: text below each page "
                   "(default: '{page} / {pages}')")
    f.add_argument("-q", "--quiet", action="store_true")
    f.set_defaults(run=_figures)
    m = sub.add_parser("fields", help="statistics and captions as LaTeX macros")
    m.add_argument("project")
    m.add_argument("-o", "--output", default="-", help="a .tex file (default: standard output)")
    m.add_argument("-f", "--figure", action="append", help="captions of these figures only")
    m.add_argument("--prefix", default="os", help="letters starting every command (default: os)")
    m.add_argument("-q", "--quiet", action="store_true")
    m.set_defaults(run=_fields)
    w = sub.add_parser("watch", help="redraw the figures (and the macros) each time the project is saved")
    w.add_argument("project")
    w.add_argument("-o", "--output", help="the folder of the figures (default: here)")
    w.add_argument("-f", "--figure", action="append", help="a figure's title or number (repeatable; default: all)")
    w.add_argument("--format", choices=FORMATS, default="pdf")
    w.add_argument("--dpi", type=float, default=300.0)
    w.add_argument("--no-caption", action="store_true")
    w.add_argument("--fields", metavar="TEX", help="also write the LaTeX macros to this file")
    w.add_argument("--prefix", default="os")
    w.add_argument("--interval", type=float, default=1.0, help="seconds between looks at the file (default: 1)")
    w.add_argument("-q", "--quiet", action="store_true")
    w.set_defaults(run=_watch)
    return p


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    args = parser().parse_args(argv)
    if args.command in ("fields", "watch") and not re.fullmatch(r"[A-Za-z]+", args.prefix):
        print("--prefix: letters only (it starts LaTeX command names)", file=sys.stderr)
        return 2
    try:
        return args.run(args)
    except (LookupError, ValueError, OSError) as exc:
        print(f"openstereo: {exc}", file=sys.stderr)
        return 1
