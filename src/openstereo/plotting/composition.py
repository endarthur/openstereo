"""Drawing figure compositions (:mod:`openstereo.composition`) with matplotlib.

One drawing path for the screen and the files: every frame kind draws into
a matplotlib figure-like object (a ``Figure`` for one frame alone, as the
editor shows it, or a ``SubFigure`` placed at the frame's box on the page
for export). The page keeps vectors and text as text in PDF, SVG and EPS.

Plots come from **figure sources**: a key ("stereonet", "rose", ...) and a
function ``draw(target, project, options)`` that draws the project on the
figure-like ``target``. The base plots are registered here;
:func:`register_figure_source` adds more (a plugin's panel).
"""
# Written for OpenStereo by Arthur Endlein and contributors, 2026.
# The OpenStereo authors may use, change and redistribute this code under any
# licence they choose (for example GPL-3.0-or-later, like OpenStereo itself).
from __future__ import annotations

import copy
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

from matplotlib.figure import Figure as MplFigure
from matplotlib.patches import Rectangle

from ..composition import Figure, Frame, fill_fields
from ..i18n import N_, _
from .stereonet import StereonetRenderer

__all__ = ["FIGURE_SOURCES", "FigureSource", "draw_frame", "export_figure", "frame_figure", "host_fields",
           "page_figure", "register_figure_source"]

MM = 1 / 25.4  # inches per mm
PT_PER_MM = 72 / 25.4


# ====================================================================== figure sources
@dataclass
class FigureSource:
    key: str
    title: str
    draw: Callable  # draw(target, project, options: dict)
    keys_option: bool = False  # offers "keys beside the plot" / "the plot alone"


FIGURE_SOURCES: dict[str, FigureSource] = {}


def register_figure_source(src: FigureSource) -> FigureSource:
    FIGURE_SOURCES[src.key] = src
    return src


def _project_for(project, options: dict):
    """The project as a frame draws it: its own font size and legend."""
    p = copy.copy(project)
    changes = {}
    if options.get("font_size"):
        changes["font_size"] = float(options["font_size"])
    if "keys" in options:
        changes["legend"] = options["keys"] == "beside"
    p.view = replace(project.view, **changes) if changes else project.view
    return p


class FrameStereonetRenderer(StereonetRenderer):
    """The stereonet renderer for a frame: with ``keys="none"`` the net fills
    the frame and neither the legend nor the colour bars are drawn (a "key"
    frame draws them where the page wants them); the colour bars it would
    have drawn are kept in ``mappables``."""

    def __init__(self, figure, keys: str = "beside"):
        super().__init__(figure)
        self.keys = keys
        self.mappables: list = []

    def setup_axes(self, vs):
        if self.keys == "beside":
            super().setup_axes(vs)
            return
        self.fig.clear()
        self.ax = self.fig.add_axes([0.01, 0.01, 0.98, 0.98])
        self.ax.set_aspect("equal", adjustable="box", anchor="C")
        self.ax.set_xlim(-1.12, 1.12)
        self.ax.set_ylim(-1.10, 1.20)  # room for the cardinal letter N above the primitive
        self.ax.set_axis_off()
        self.cax = None

    def _colorbar(self, cs, layer, item, fs):
        self.mappables.append((cs, layer, item))
        if self.keys == "beside":
            super()._colorbar(cs, layer, item, fs)


def _draw_stereonet(target, project, options):
    r = FrameStereonetRenderer(target, keys=options.get("keys", "none"))
    r.draw(_project_for(project, options))
    return r


def _draw_rose(target, project, options):
    """With ``keys="none"`` the rose fills the frame: no legend, no notes and
    no dip quadrant beside it."""
    from .rose import RoseRenderer
    r = RoseRenderer(target)
    r.draw(_project_for(project, options))
    if options.get("keys", "none") == "none":
        if r.ax.get_legend() is not None:
            r.ax.get_legend().remove()
        for t in list(target.texts):
            t.remove()
        for a in list(target.axes):
            if a is not r.ax:
                a.remove()
        r.ax.set_position([0.15, 0.1, 0.7, 0.8])


def _target_mm(target) -> tuple[float, float]:
    """Width and height of a figure-like target in mm."""
    root = target.figure if getattr(target, "figure", None) is not None else target
    return target.bbox.width / root.dpi * 25.4, target.bbox.height / root.dpi * 25.4


def _draw_fabric(target, project, options):
    """The two diagrams side by side, with room above them for their titles
    whatever the frame's height (the panel's layout assumes a tall window)."""
    from .fabric import FabricRenderer
    FabricRenderer(target).draw(_project_for(project, options))
    _w, h = _target_mm(target)
    top = 1.0 - min(11.0 / max(h, 1.0), 0.3)  # 11 mm for a title and the apex label
    bottom = min(12.0 / max(h, 1.0), 0.3)  # the tick labels and the axis label below
    for a in target.axes:
        x0, _y0, w, _h = a.get_position().bounds
        a.set_position([x0, bottom, w, top - bottom])


def _draw_3d(target, project, options):
    from .view3d import Sphere3DRenderer
    Sphere3DRenderer(target).draw(_project_for(project, options))


register_figure_source(FigureSource("stereonet", N_("Stereonet"), _draw_stereonet, keys_option=True))
register_figure_source(FigureSource("rose", N_("Rose diagram"), _draw_rose, keys_option=True))
register_figure_source(FigureSource("fabric", N_("Fabric diagrams"), _draw_fabric))
register_figure_source(FigureSource("3d", N_("3D"), _draw_3d))


# ====================================================================== host fields
def host_fields(project) -> dict:
    """The program's fields for text frames: {n} (measurements of the visible
    datasets, or {n:name} of one), {datasets}, {projection}, {hemisphere}."""
    def visible():
        return [it for it in project.items if it.visible]

    def n(arg, _frame):
        its = [it for it in project.items if it.name == arg] if arg else visible()
        return sum(len(it.data) for it in its) if its else None

    proj = {"equal-area": _("equal-area"), "equal-angle": _("equal-angle")}
    hemi = {"lower": _("lower hemisphere"), "upper": _("upper hemisphere")}
    return {
        "n": n,
        "datasets": lambda arg, f: ", ".join(it.name for it in visible()),
        "projection": lambda arg, f: proj.get(project.view.projection, project.view.projection),
        "hemisphere": lambda arg, f: hemi.get(project.view.hemisphere, project.view.hemisphere),
    }


# ====================================================================== text
_BOLD = re.compile(r"(\*\*)")


def _runs(line: str) -> list[tuple[str, bool]]:
    """``**bold**`` markup of one line -> [(text, bold), ...]."""
    out, bold = [], False
    for part in _BOLD.split(line):
        if part == "**":
            bold = not bold
        elif part:
            out.append((part, bold))
    return out


def _draw_text(target, frame: Frame, fig: Figure, env: dict):
    """A text frame: ``md`` with **bold**, newlines and fields, wrapped to the
    box; ``size`` (pt), ``align`` (left/center/right), ``color``."""
    c = frame.content
    size = float(c.get("size", 9.0))
    align = c.get("align", "left")
    color = c.get("color", "black")
    text = fill_fields(str(c.get("md", "")), fig, frame, env.get("fields"))
    w_pt = frame.box[2] * PT_PER_MM
    h_pt = frame.box[3] * PT_PER_MM
    pad = float(c.get("pad", 0.0)) * PT_PER_MM
    mpl_fig = target.figure if hasattr(target, "figure") and target.figure is not None else target
    renderer = mpl_fig.canvas.get_renderer()
    dpi = mpl_fig.dpi
    probe = target.text(0, 0, "", fontsize=size)

    def width(s: str, bold: bool) -> float:
        probe.set_text(s)
        probe.set_fontweight("bold" if bold else "normal")
        return probe.get_window_extent(renderer).width * 72.0 / dpi

    space = width("a a", False) - width("aa", False)
    lines: list[list[list]] = []  # per line: [text, bold, x] runs (words of one weight joined)
    for raw in text.split("\n"):
        tokens: list[tuple[str, bool, bool]] = []  # (word, bold, a space before it)
        pending_space = False
        for chunk, bold in _runs(raw):
            for k, word in enumerate(chunk.split(" ")):
                if k > 0:
                    pending_space = True
                if word:
                    tokens.append((word, bold, pending_space))
                    pending_space = False
        line: list[list] = []
        used = 0.0
        for word, bold, spaced in tokens:
            wd = width(word, bold)
            gap = space if (line and spaced) else 0.0
            if line and spaced and used + gap + wd > w_pt - 2 * pad:
                lines.append(line)
                line, used, gap = [], 0.0, 0.0
            if line and line[-1][1] == bold:  # same weight: the run goes on (one text object)
                line[-1][0] += (" " if gap else "") + word
            else:
                line.append([(" " if gap and line else "") + word, bold, used])
            used += gap + wd
        lines.append(line)
    totals = [line[-1][2] + width(line[-1][0], line[-1][1]) if line else 0.0 for line in lines]
    probe.remove()
    lead = size * 1.25
    for k, (line, total) in enumerate(zip(lines, totals)):
        if not line:
            continue
        shift = {"left": pad, "center": (w_pt - total) / 2, "right": w_pt - pad - total}.get(align, pad)
        y = 1.0 - (pad + size + k * lead) / h_pt
        for run, bold, x in line:
            target.text((shift + x) / w_pt, y, run, fontsize=size, fontweight="bold" if bold else "normal",
                        color=color, ha="left", va="baseline", transform=target.transSubfigure)


# ====================================================================== keys (legend and colour bars)
def _ref_plot(fig: Figure, frame: Frame) -> Frame | None:
    """The plot frame a key or caption is about: ``content.of``, else the
    nearest stereonet plot."""
    of = frame.content.get("of")
    if of:
        try:
            return fig.frame(of)
        except KeyError:
            pass
    plots = [f for f in fig.frames if f.kind == "plot" and f.content.get("source") == "stereonet"]
    if not plots:
        return None
    cx, cy = frame.box[0] + frame.box[2] / 2, frame.box[1] + frame.box[3] / 2
    return min(plots, key=lambda f: (f.box[0] + f.box[2] / 2 - cx) ** 2 + (f.box[1] + f.box[3] / 2 - cy) ** 2)


def _draw_key(target, frame: Frame, fig: Figure, env: dict):
    """The legend and colour bars of a stereonet frame, drawn on their own."""
    project = env["project"]
    plot = _ref_plot(fig, frame)
    opts = dict(plot.content) if plot is not None else {}
    opts["keys"] = "beside"
    if frame.content.get("size"):
        opts["font_size"] = frame.content["size"]
    scratch = MplFigure(figsize=(4, 4))
    r = FrameStereonetRenderer(scratch, keys="beside")
    r.draw(_project_for(project, opts))
    legend = r.ax.get_legend()
    fs = float(frame.content.get("size") or project.view.font_size - 1)
    w_mm, h_mm = frame.box[2], frame.box[3]
    top = 1.0
    if legend is not None and frame.content.get("legend", True):
        handles = legend.legend_handles
        labels = [t.get_text() for t in legend.get_texts()]
        leg = target.legend(handles, labels, loc="upper left", bbox_to_anchor=(0, 1), fontsize=fs,
                            frameon=False, borderaxespad=0.0, handletextpad=0.4, labelspacing=0.3)
        mpl_fig = target.figure if target.figure is not None else target
        bb = leg.get_window_extent(mpl_fig.canvas.get_renderer())
        top = 1.0 - bb.height / max(target.bbox.height, 1.0) - 3.0 / h_mm
    bars = r.mappables if frame.content.get("bars", True) else []
    if bars and top > 0.15:
        bar_w = min(3.0 / w_mm, 0.12)  # 3 mm wide
        step = 1.0 / len(bars)
        for k, (cs, layer, item) in enumerate(bars):
            cax = target.add_axes([k * step + 0.02, 0.03, bar_w, top - 0.05])
            cb = target.colorbar(cs, cax=cax)
            cb.ax.tick_params(labelsize=fs - 1, length=2, pad=1)
            units = "σ (Kamb)" if getattr(layer.style, "method", "") == "kamb" else "MUD"
            cb.set_label(f"{item.name}, {units}", fontsize=fs - 1, labelpad=2)


# ====================================================================== frames and pages
def draw_frame(target, frame: Frame, fig: Figure, env: dict) -> None:
    """Draw one frame on a figure-like ``target`` covering exactly its box.
    ``env``: {"project": Project, "fields": host fields}."""
    kind = frame.kind
    if kind == "plot":
        src = FIGURE_SOURCES.get(frame.content.get("source", ""))
        if src is None:
            target.text(0.5, 0.5, _("unknown plot {key!r}").format(key=frame.content.get("source")),
                        ha="center", va="center", color="#b2182b")
        else:
            src.draw(target, env["project"], frame.content)
    elif kind == "text":
        _draw_text(target, frame, fig, env)
    elif kind == "key":
        _draw_key(target, frame, fig, env)
    else:  # a kind of another compo host: kept, shown as such
        target.text(0.5, 0.5, _("{kind} (not drawn by OpenStereo)").format(kind=kind), ha="center",
                    va="center", color="#737373", fontsize=7)
    if frame.style.get("border"):
        target.add_artist(Rectangle((0, 0), 1, 1, transform=target.transSubfigure, fill=False, lw=0.6,
                                    ec="black", clip_on=False))


def frame_figure(frame: Frame, fig: Figure, env: dict, dpi: float = 100.0) -> MplFigure:
    """One frame alone, at its size in mm (the editor's preview)."""
    w, h = max(frame.box[2], 1.0), max(frame.box[3], 1.0)
    out = MplFigure(figsize=(w * MM, h * MM), dpi=dpi)
    out.patch.set_alpha(0.0)
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    FigureCanvasAgg(out)
    draw_frame(out, frame, fig, env)
    return out


def _place(page: MplFigure, box, pw: float, ph: float):
    """A SubFigure at ``box`` (mm, top-left origin). Subfigures follow the
    width and height ratios of their grid, not its margins, so the box is the
    middle cell of a 3 x 3 grid."""
    x, y, w, h = box
    eps = 1e-9
    gs = page.add_gridspec(3, 3, left=0, right=1, top=1, bottom=0, wspace=0, hspace=0,
                           width_ratios=[max(x, eps), max(w, eps), max(pw - x - w, eps)],
                           height_ratios=[max(y, eps), max(h, eps), max(ph - y - h, eps)])
    sub = page.add_subfigure(gs[1, 1])
    sub.patch.set_alpha(0.0)
    return sub


def page_figure(fig: Figure, env: dict, dpi: float = 100.0) -> MplFigure:
    """The whole page: every visible frame at its box, back to front."""
    pw, ph = fig.page.mm
    page = MplFigure(figsize=(pw * MM, ph * MM), dpi=dpi)
    page.patch.set_facecolor("white")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    FigureCanvasAgg(page)
    for f in fig.frames:
        if f.hidden:
            continue
        x, y, w, h = f.box
        # frames may reach past the page edge; clip them to it
        x0, y0 = max(x, 0.0), max(y, 0.0)
        x1, y1 = min(x + w, pw), min(y + h, ph)
        if x1 - x0 < 0.5 or y1 - y0 < 0.5:
            continue
        sub = _place(page, [x, y, w, h] if (x0, y0, x1, y1) == (x, y, x + w, y + h) else [x0, y0, x1 - x0, y1 - y0],
                     pw, ph)
        draw_frame(sub, f, fig, env)
    return page


def export_figure(fig: Figure, env: dict, path: str | Path, dpi: float = 300.0) -> Path:
    """Write the page to PDF, SVG, EPS (vectors, text as text) or PNG/TIFF
    (``dpi``), by the file's extension."""
    path = Path(path)
    page = page_figure(fig, env, dpi=dpi if path.suffix.lower() in (".png", ".tif", ".tiff") else 72.0)
    meta = {"Title": fig.title} if path.suffix.lower() in (".pdf", ".svg") else None
    if path.suffix.lower() == ".svg":
        import matplotlib
        with matplotlib.rc_context({"svg.fonttype": "none"}):  # text stays text in Inkscape/Illustrator
            page.savefig(path, metadata=meta)
    else:
        page.savefig(path, dpi=dpi, metadata=meta)
    return path
