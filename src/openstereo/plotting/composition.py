"""Drawing figure compositions (:mod:`openstereo.composition`) with matplotlib.

One drawing path for the screen and the files: every frame kind draws into
a matplotlib figure-like object (a ``Figure`` for one frame alone, as the
editor shows it, or a ``SubFigure`` placed at the frame's box on the page
for export). The page keeps vectors and text as text in PDF, SVG and EPS,
and a PDF carries its figure as an attachment, so it opens again as an
editable figure (:func:`figure_from_pdf`).

Plots come from **figure sources**: a key ("stereonet", "rose", ...) and a
function ``draw(target, project, options)`` that draws the project on the
figure-like ``target``. ``options`` is the frame's content: besides the
source's own options, every plot frame may choose its datasets, their
layers and the view (projection, hemisphere, rotation, grid), so frames of
one page can show different data (:func:`project_for`).
"""
# Written for OpenStereo by Arthur Endlein and contributors, 2026.
# The OpenStereo authors may use, change and redistribute this code under any
# licence they choose (for example GPL-3.0-or-later, like OpenStereo itself).
from __future__ import annotations

import base64
import copy
import io
import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Callable

import numpy as np
from matplotlib.figure import Figure as MplFigure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from .. import registry as R
from ..composition import Figure, Frame, fill_fields
from ..i18n import N_, _
from .stereonet import StereonetRenderer

__all__ = ["FIGURE_SOURCES", "TABLES", "FigureSource", "draw_frame", "embed_in_pdf", "export_figure",
           "figure_from_pdf", "fit_radius", "frame_figure", "host_fields", "page_figure", "project_for",
           "register_figure_source", "table_rows"]

MM = 1 / 25.4  # inches per mm
PT_PER_MM = 72 / 25.4
NET_W, NET_H = 2.24, 2.30  # the stereonet's axes, in primitive radii (room for the letter N above)


# ====================================================================== the project as a frame sees it
def project_for(project, options: dict):
    """The project as a frame draws it, without changing the project:

    * ``datasets``: names of the datasets shown, in that order (default: the
      visible ones);
    * ``layers``: kinds of the layers shown on them (default: as in the
      project);
    * ``projection``, ``hemisphere``: the net's (default: the project's);
      ``rotation``: ``"none"`` draws the net unrotated; ``grid``: True/False;
    * ``font_size``; ``keys`` ("none" hides the legend).
    """
    p = copy.copy(project)
    names = options.get("datasets")
    kinds = options.get("layers")
    if names or kinds is not None:
        items = []
        for it in project.items:
            if names:
                if it.name not in names:
                    continue
            elif not it.visible:
                continue
            c = copy.copy(it)
            c.visible = True
            if kinds is not None:
                layers = []
                for lyr in it.layers:
                    lc = copy.copy(lyr)
                    lc.visible = lyr.kind in kinds
                    layers.append(lc)
                c.layers = layers
            items.append(c)
        if names:
            items.sort(key=lambda c: names.index(c.name))
        p.items = items
    levels = options.get("contour_levels")
    if levels:  # a scale shared with other frames: the same levels (and so the same colours) in all
        text = ", ".join(f"{v:.6g}" for v in levels)
        items = []
        for it in p.items:
            c = copy.copy(it)
            c.layers = []
            for lyr in it.layers:
                if lyr.kind == "contours":
                    lyr = copy.copy(lyr)
                    lyr.style = replace(lyr.style, levels="custom", custom_levels=text)
                c.layers.append(lyr)
            items.append(c)
        p.items = items
    changes = {}
    for k in ("cardinal", "ticks", "cardinal_ticks", "center_cross", "legend"):
        if options.get(k) is not None:
            changes[k] = bool(options[k])
    if options.get("font_size"):
        changes["font_size"] = float(options["font_size"])
    if "keys" in options:
        changes["legend"] = options["keys"] == "beside"
    for k in ("projection", "hemisphere"):
        if options.get(k):
            changes[k] = options[k]
    if options.get("rotation") == "none":
        changes["rotation"] = np.eye(3).tolist()
    if options.get("grid") is not None:
        changes["grid"] = bool(options["grid"])
    p.view = replace(project.view, **changes) if changes else project.view
    return p


# ====================================================================== figure sources
# (the registry is in registry.py, beside the panels; plugins add theirs with api.figure_source)
FigureSource = R.FigureSource
FIGURE_SOURCES = R.FIGURE_SOURCES


def register_figure_source(src: FigureSource) -> FigureSource:
    """Register a figure source of the base program (plugins: ``api.figure_source``)."""
    if FIGURE_SOURCES.get(src.key) is src:
        return src
    return R.register_figure_source(src)


def _target_mm(target) -> tuple[float, float]:
    """Width and height of a figure-like target in mm."""
    root = target.figure if getattr(target, "figure", None) is not None else target
    return target.bbox.width / root.dpi * 25.4, target.bbox.height / root.dpi * 25.4


def fit_radius(box) -> float:
    """The largest net radius (mm) a frame of this box holds."""
    return min(box[2] / NET_W, box[3] / NET_H)


class FrameStereonetRenderer(StereonetRenderer):
    """The stereonet renderer for a frame: with ``keys="none"`` the net fills
    the frame (or has the radius ``radius`` mm, centred) and neither the
    legend nor the colour bars are drawn (a "key" frame draws them where the
    page wants them); the colour bars it would have drawn are kept in
    ``mappables``."""

    def __init__(self, figure, keys: str = "beside", radius: float = 0.0):
        super().__init__(figure)
        self.keys = keys
        self.radius = float(radius or 0.0)
        self.mappables: list = []

    def setup_axes(self, vs):
        if self.keys == "beside":
            super().setup_axes(vs)
            return
        self.fig.clear()
        rect = [0.01, 0.01, 0.98, 0.98]
        if self.radius > 0:
            w, h = _target_mm(self.fig)
            fw, fh = NET_W * self.radius / w, NET_H * self.radius / h
            rect = [(1 - fw) / 2, (1 - fh) / 2, fw, fh]
        self.ax = self.fig.add_axes(rect)
        self.ax.set_aspect("equal", adjustable="box", anchor="C")
        self.ax.set_xlim(-NET_W / 2, NET_W / 2)
        self.ax.set_ylim(-1.10, NET_H - 1.10)  # room for the cardinal letter N above the primitive
        self.ax.set_axis_off()
        self.cax = None

    def _colorbar(self, cs, layer, item, fs):
        self.mappables.append((cs, layer, item))
        if self.keys == "beside":
            super()._colorbar(cs, layer, item, fs)


def _deferring(renderer, options) -> None:
    """Interactive drawing (the editor): large densities are left to the
    background (``options["_pending"]`` collects the jobs), as the stereonet
    panel does."""
    if options.get("_defer"):
        renderer.defer_density = True


def _collect(renderer, target, options) -> None:
    pending = getattr(renderer, "pending_density", [])
    if pending and options.get("_pending") is not None:
        options["_pending"].extend(pending)
        target.text(0.5, 0.01, _("counting the density…"), ha="center", va="bottom", fontsize=7,
                    color="#737373", transform=target.transSubfigure)


def _draw_stereonet(target, project, options):
    r = FrameStereonetRenderer(target, keys=options.get("keys", "none"), radius=options.get("radius", 0.0))
    _deferring(r, options)
    p = project_for(project, options)
    r.draw(p)
    _collect(r, target, options)
    if options.get("marks"):
        _draw_marks(r, parse_marks(str(options["marks"])), p.view.font_size)
    return r


def _draw_rose(target, project, options):
    """With ``keys="none"`` the rose fills the frame: no legend, no notes and
    no dip quadrant beside it."""
    from .rose import RoseRenderer
    r = RoseRenderer(target)
    r.draw(project_for(project, options))
    if options.get("keys", "none") == "none":
        if r.ax.get_legend() is not None:
            r.ax.get_legend().remove()
        for t in list(target.texts):
            t.remove()
        for a in list(target.axes):
            if a is not r.ax:
                a.remove()
        r.ax.set_position([0.15, 0.1, 0.7, 0.8])


def _draw_fabric(target, project, options):
    """The two diagrams side by side, with room above them for their titles
    whatever the frame's height (the panel's layout assumes a tall window)."""
    from .fabric import FabricRenderer
    FabricRenderer(target).draw(project_for(project, options))
    _w, h = _target_mm(target)
    top = 1.0 - min(11.0 / max(h, 1.0), 0.3)  # 11 mm for a title and the apex label
    bottom = min(12.0 / max(h, 1.0), 0.3)  # the tick labels and the axis label below
    for a in target.axes:
        x0, _y0, w, _h = a.get_position().bounds
        a.set_position([x0, bottom, w, top - bottom])


def _draw_3d(target, project, options):
    from .view3d import Sphere3DRenderer
    Sphere3DRenderer(target).draw(project_for(project, options))


def _paleostress_targets(project) -> list:
    from .paleostress_plot import paleostress_targets
    out = []
    for item, lyr in paleostress_targets(project):
        kind = _("right dihedra") if lyr.kind == "dihedra" else _("inversion")
        out.append((f"{item.name} — {kind}", f"{item.name}|{lyr.kind}"))
    return out


def _draw_paleostress(target, project, options):
    """The paleostress panel's figure (Mohr circle, stress axes, Φ) of one
    inversion or right-dihedra layer: ``target`` = "dataset|kind" (default:
    the first one)."""
    from .paleostress_plot import PaleostressRenderer, paleostress_targets
    name, _sep, kind = str(options.get("target", "")).partition("|")
    if name and not options.get("datasets"):  # the frame shows its target even when the project hides it
        options = {**options, "datasets": [name]}
    p = project_for(project, options)
    targets = paleostress_targets(p)
    chosen = None
    if name:
        chosen = next(((it, lyr) for it, lyr in targets if it.name == name and lyr.kind == kind), None)
    if chosen is None and targets:
        chosen = targets[0]
    PaleostressRenderer(target).draw(p, chosen)


register_figure_source(FigureSource("stereonet", N_("Stereonet"), _draw_stereonet, keys_option=True))
register_figure_source(FigureSource("rose", N_("Rose diagram"), _draw_rose, keys_option=True))
register_figure_source(FigureSource("fabric", N_("Fabric diagrams"), _draw_fabric))
register_figure_source(FigureSource("3d", N_("3D"), _draw_3d))
register_figure_source(FigureSource("paleostress", N_("Paleostress"), _draw_paleostress,
                                    targets=_paleostress_targets))


# ====================================================================== host fields
def _subject_plot(fig: Figure | None, frame: Frame | None) -> Frame | None:
    """The plot a field is about: the frame itself (``@id``), else the plot
    its text frame refers to (``content.of``); None: the whole project."""
    if frame is None or fig is None:
        return None
    if frame.kind == "plot":
        return frame
    of = frame.content.get("of")
    if of:
        try:
            f = fig.frame(of)
            return f if f.kind == "plot" else None
        except KeyError:
            return None
    return None


def host_fields(project, fig: Figure | None = None) -> dict:
    """The program's fields for text frames, about the plot the field names
    (``@id``) or its text frame refers to (``of``), else the whole project:
    {n} (measurements, or {n:name} of one dataset), {datasets},
    {projection}, {hemisphere}, and per dataset ({stat:name}, or about the
    plot's first dataset) {mean}, {kappa}, {a95}, {v1}, {s1} … {s3}, {K}, {C}."""
    def scope(frame):
        plot = _subject_plot(fig, frame)
        return project_for(project, plot.content) if plot is not None else project_for(project, {})

    def items(frame, arg):
        p = scope(frame)
        if arg:
            return [it for it in p.items if it.name == arg]
        return [it for it in p.items if it.visible]

    def n(arg, frame):
        its = items(frame, arg) if arg else items(frame, "")
        if arg and not its:
            its = [it for it in project.items if it.name == arg]
        return sum(len(it.data) for it in its) if its else None

    proj = {"equal-area": _("equal-area"), "equal-angle": _("equal-angle")}
    hemi = {"lower": _("lower hemisphere"), "upper": _("upper hemisphere")}

    def stat(fn):
        def field(arg, frame):
            its = items(frame, arg) or ([it for it in project.items if it.name == arg] if arg else [])
            for it in its:
                try:
                    return fn(it)
                except (ValueError, AttributeError, IndexError):
                    continue
            return None
        return field

    def vec(it):
        d = it.data
        return d.planes if d.kind == "faults" else d

    from ..report import att
    fields = {
        "n": n,
        "datasets": lambda arg, f: ", ".join(it.name for it in items(f, "")),
        "projection": lambda arg, f: proj.get(scope(f).view.projection, scope(f).view.projection),
        "hemisphere": lambda arg, f: hemi.get(scope(f).view.hemisphere, scope(f).view.hemisphere),
        "mean": stat(lambda it: att(vec(it).fisher(0.95).mean)),
        "kappa": stat(lambda it: float(vec(it).fisher(0.95).kappa)),
        "a95": stat(lambda it: float(vec(it).fisher(0.95).alpha)),
        "K": stat(lambda it: float(vec(it).eigen.K)),
        "C": stat(lambda it: float(vec(it).eigen.C)),
    }
    for i in range(3):
        fields[f"v{i + 1}"] = stat(lambda it, i=i: att(vec(it).eigen.eigenvectors[i]))
        fields[f"s{i + 1}"] = stat(lambda it, i=i: float(vec(it).eigen.eigenvalues[i]))
    return fields


# ====================================================================== shared contour scales
def _too_large(data, n_nodes: int, params: dict) -> bool:
    """A density the editor leaves to the background (the stereonet panel's rule)."""
    return (len(data) * n_nodes > StereonetRenderer.DEFER_MIN_PAIRS
            or (params.get("k") == "diggle_fisher" and len(data) > StereonetRenderer.DEFER_DIGGLE_FISHER_N))


def shared_levels(fig: Figure, project, pending: list | None = None) -> dict[str, list]:
    """The contour levels of each shared scale of the figure: plot frames
    whose ``share`` names the same scale get levels covering all their
    densities (from the first contour layer's settings: zero or minimum to
    the largest maximum), so equal colours mean equal densities in all of
    them. A scale whose frames count densities by different methods is left
    out (``shared_problems`` says why). With a ``pending`` list (the editor),
    large densities not computed yet are not computed here: their jobs go to
    the list and the scale waits (it is left out until they are ready)."""
    from ..project import GRID_DETAIL
    from .stereonet import contour_levels
    groups: dict[str, list] = {}
    for f in fig.frames:
        if f.kind == "plot" and f.content.get("share") and not f.hidden:
            groups.setdefault(str(f.content["share"]), []).append(f)
    out = {}
    for name, frames in groups.items():
        found = []  # (style, values)
        waiting = False
        for f in frames:
            p = project_for(project, {k: v for k, v in f.content.items() if k != "contour_levels"})
            for it in p.items:
                if not it.visible or it.data.kind not in ("planes", "lines"):
                    continue
                for lyr in it.layers:
                    if lyr.kind == "contours" and lyr.visible:
                        st = lyr.style
                        n_nodes, kw, tw = GRID_DETAIL[st.grid], st.density_kwargs(), it.terzaghi_weights()
                        later = pending is not None and _too_large(it.data, n_nodes, kw)
                        res = it.data.density(st.method, n_nodes, weights=tw, compute=not later, **kw)
                        if res is None:
                            pending.append((it, st.method, n_nodes, tw, kw))
                            waiting = True
                            continue
                        found.append((st, res.values))
        if waiting or not found or len({st.method for st, _v in found}) > 1:
            continue
        st0 = found[0][0]
        lo = min(float(np.min(v)) for _s, v in found)
        hi = max(float(np.max(v)) for _s, v in found)
        out[name] = [float(x) for x in contour_levels(np.array([lo, hi]), st0)]
    return out


def shared_problems(fig: Figure, project) -> list[str]:
    """Why a shared scale could not be made (the frames count by different methods)."""
    have = shared_levels(fig, project)
    names = {str(f.content["share"]) for f in fig.frames if f.kind == "plot" and f.content.get("share")}
    return [name for name in sorted(names - set(have))]


# ====================================================================== marks pinned to the sphere
MARK_KINDS = ("plane", "pole", "line", "cone")


def parse_marks(text: str) -> list[dict]:
    """Marks of a stereonet frame, one a line::

        plane 120/40 Bedding S0          a great circle (dip direction/dip), labelled
        pole 120/40 #c0392b pole to S0   the pole of a plane, in a colour
        line 30/090 Fold axis            a line (plunge/trend; also 090->30, trend->plunge)
        cone 30/090 15 Cone of 15°       a small circle about a line

    Attitudes may use quadrant notation (N30E/40SE). A token starting with #
    is the colour. Raises ValueError naming the line that cannot be read."""
    from ..core.notation import translate_attitude
    out = []
    for k, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("%"):
            continue
        parts = line.split()
        kind = parts[0].lower()
        if kind not in MARK_KINDS or len(parts) < 2:
            raise ValueError(f"mark line {k}: start with one of {', '.join(MARK_KINDS)} and an attitude: {raw!r}")
        att = parts[1]
        rest = parts[2:]
        half = None
        if kind == "cone":
            if not rest:
                raise ValueError(f"mark line {k}: a cone needs its half-angle after the axis: {raw!r}")
            half = float(rest.pop(0).rstrip("°"))
        color = None
        if rest and rest[0].startswith("#"):
            color = rest.pop(0)
        try:
            if "->" in att:  # trend->plunge
                a, b = att.split("->")
                trend, plunge = translate_attitude(a, b)
            else:
                a, b = att.split("/")
                if kind in ("line", "cone"):  # plunge/trend, as OpenStereo writes lines
                    trend, plunge = translate_attitude(b, a)
                else:  # dip direction/dip; with a dip quadrant (N30E/40SE) the direction is a strike
                    trend, plunge = translate_attitude(a, b, strike=bool(re.search(r"[NSEWnsew]", b)))
        except (ValueError, TypeError):
            raise ValueError(f"mark line {k}: cannot read the attitude {att!r}") from None
        out.append({"kind": kind, "a": float(trend), "b": float(plunge), "half": half, "color": color,
                    "label": " ".join(rest)})
    return out


def _draw_marks(r, marks: list[dict], fs: float):
    """Draw marks on a drawn stereonet (renderer ``r``), in its view."""
    from ..core.geometry import lower_great_circles, small_circle_points, project_polylines
    from ..core.orientation import line_to_vector, plane_to_pole
    ax, view = r.ax, r.view
    for m in marks:
        color = m["color"] or "#111111"
        if m["kind"] in ("plane", "pole"):
            n = plane_to_pole(np.array([m["a"]]), np.array([m["b"]]))
        else:
            n = line_to_vector(np.array([m["a"]]), np.array([m["b"]]))
        n = np.atleast_2d(n)
        if m["kind"] == "plane":
            X, Y = lower_great_circles(n, view)
            ax.plot(X, Y, color=color, lw=1.2, zorder=650)
            # the label at the plane's steepest line (its dip direction), where the trace is easy to find
            v = line_to_vector(np.array([m["a"]]), np.array([m["b"]]))
            x, y = (float(np.atleast_1d(c)[0]) for c in view.project_axes(np.atleast_2d(v)))
        elif m["kind"] == "cone":
            pts = small_circle_points(n, [m["half"]])
            X, Y = project_polylines(pts, view)
            ax.plot(X, Y, color=color, lw=1.0, ls="--", zorder=650)
            x, y = (float(np.atleast_1d(c)[0]) for c in view.project_axes(n))
            ax.plot([x], [y], marker="+", color=color, ms=7, mew=1.2, zorder=651)
        else:
            x, y = (float(np.atleast_1d(c)[0]) for c in view.project_axes(n))
            ax.plot([x], [y], ls="none", marker="o" if m["kind"] == "pole" else "^", ms=6, mfc=color, mec="white",
                    mew=0.8, zorder=651)
        if m["label"]:
            t = ax.annotate(m["label"], (x, y), xytext=(4, 4), textcoords="offset points", fontsize=fs - 1,
                            color=color, zorder=652, clip_on=False)
            from matplotlib import patheffects
            t.set_path_effects([patheffects.withStroke(linewidth=2.5, foreground="white")])


# ====================================================================== text
_MARK = re.compile(r"(\$[^$]+\$|\*\*|\*)")


def parse_markup(line: str) -> list[tuple[str, bool, bool, bool]]:
    """One line of text frame markup -> words [(text, bold, italic, spaced)]:
    ``**bold**``, ``*italic*``, ``$math$`` (matplotlib mathtext, never split
    and never wrapped inside). ``spaced``: a space before the word. A lone
    ``$`` stays a dollar sign."""
    if line.count("$") % 2:
        line = line.replace("$", r"\$")
    words: list[list] = []
    bold = italic = False
    pending_space = False
    glue = False  # the next chunk continues the current word (no space between)
    for part in _MARK.split(line):
        if part == "**":
            bold = not bold
            glue = bool(words) and not pending_space
            continue
        if part == "*":
            italic = not italic
            glue = bool(words) and not pending_space
            continue
        if not part:
            continue
        if part.startswith("$") and part.endswith("$") and len(part) > 1 and not part.startswith(r"\$"):
            pieces = [part]
        else:
            pieces = part.split(" ")
        for k, piece in enumerate(pieces):
            if k > 0:
                pending_space = True
                glue = False
            if not piece:
                continue
            if words and not pending_space and (glue or k == 0) and words[-1][1:3] == [bold, italic]:
                words[-1][0] += piece
            else:
                words.append([piece, bold, italic, pending_space and bool(words)])
            pending_space = False
            glue = True
        if part.endswith(" ") and not part.startswith("$"):
            pending_space = True
    return [tuple(w) for w in words]


def _draw_text(target, frame: Frame, fig: Figure, env: dict):
    """A text frame: ``md`` with **bold**, *italic*, $math$, new lines and
    fields, wrapped to the box; ``size`` (pt; default the figure's type
    size), ``align`` (left/center/right), ``color``, ``pad`` (mm)."""
    c = frame.content
    size = float(c.get("size") or env.get("font_size") or 9.0)
    align = c.get("align", "left")
    color = c.get("color", "black")
    text = fill_fields(str(c.get("md", "")), fig, frame, env.get("fields"))
    w_pt = frame.box[2] * PT_PER_MM
    h_pt = frame.box[3] * PT_PER_MM
    pad = float(c.get("pad", 0.0)) * PT_PER_MM
    mpl_fig = target.figure if getattr(target, "figure", None) is not None else target
    renderer = mpl_fig.canvas.get_renderer()
    dpi = mpl_fig.dpi
    probe = target.text(0, 0, "", fontsize=size)

    def width(s: str, bold: bool, italic: bool) -> float:
        probe.set_text(s)
        probe.set_fontweight("bold" if bold else "normal")
        probe.set_fontstyle("italic" if italic else "normal")
        return probe.get_window_extent(renderer).width * 72.0 / dpi

    space = width("a a", False, False) - width("aa", False, False)
    lines: list[list[list]] = []  # per line: [text, bold, italic, x] runs (words of one style joined)
    for raw in text.split("\n"):
        line: list[list] = []
        used = 0.0  # where the line ends: measured on the runs as drawn, so the widths don't drift
        for word, bold, italic, spaced in parse_markup(raw):
            wd = width(word, bold, italic)
            gap = space if (line and spaced) else 0.0
            if line and spaced and used + gap + wd > w_pt - 2 * pad:
                lines.append(line)
                line, used, gap = [], 0.0, 0.0
            if line and line[-1][1] == bold and line[-1][2] == italic:  # one style: one text object
                run = line[-1]
                run[0] += (" " if gap else "") + word
            else:  # a new run starts after the gap (no leading space: some backends drop it)
                run = [word, bold, italic, used + gap]
                line.append(run)
            used = run[3] + width(run[0], bold, italic)
        lines.append(line)
    totals = [ln[-1][3] + width(ln[-1][0], ln[-1][1], ln[-1][2]) if ln else 0.0 for ln in lines]
    probe.remove()
    lead = size * 1.25
    for k, (line, total) in enumerate(zip(lines, totals)):
        if not line:
            continue
        shift = {"left": pad, "center": (w_pt - total) / 2, "right": w_pt - pad - total}.get(align, pad)
        y = 1.0 - (pad + size + k * lead) / h_pt
        for run, bold, italic, x in line:
            target.text((shift + x) / w_pt, y, run, fontsize=size, fontweight="bold" if bold else "normal",
                        fontstyle="italic" if italic else "normal", color=color, ha="left", va="baseline",
                        transform=target.transSubfigure)


# ====================================================================== keys (legend and colour bars)
def _ref_plot(fig: Figure, frame: Frame) -> Frame | None:
    """The plot frame a key is about: ``content.of``, else the nearest
    stereonet plot."""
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
    opts = _plot_options(plot, env) if plot is not None else {}
    opts["keys"] = "beside"
    fs = float(frame.content.get("size") or env.get("font_size") or project.view.font_size - 1)
    opts["font_size"] = fs
    scratch = MplFigure(figsize=(4, 4))
    r = FrameStereonetRenderer(scratch, keys="beside")
    _deferring(r, opts)
    r.draw(project_for(project, opts))
    if r.pending_density and opts.get("_pending") is not None:  # its colour bar comes with the density
        opts["_pending"].extend(r.pending_density)
    legend = r.ax.get_legend()
    w_mm, h_mm = frame.box[2], frame.box[3]
    top = 1.0
    if legend is not None and frame.content.get("legend", True):
        handles = legend.legend_handles
        labels = [t.get_text() for t in legend.get_texts()]
        leg = target.legend(handles, labels, loc="upper left", bbox_to_anchor=(0, 1), fontsize=fs,
                            frameon=False, borderaxespad=0.0, handletextpad=0.4, labelspacing=0.3)
        mpl_fig = target.figure if getattr(target, "figure", None) is not None else target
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
            if opts.get("contour_levels"):  # one bar for every net of the shared scale
                cb.set_label(_("{units}, shared scale").format(units=units), fontsize=fs - 1, labelpad=2)
                break
            cb.set_label(f"{item.name}, {units}", fontsize=fs - 1, labelpad=2)


# ====================================================================== tables
def _vector_items(project, options):
    p = project_for(project, options)
    out = []
    for it in p.items:
        if not it.visible:
            continue
        d = it.data
        if d.kind in ("planes", "lines", "faults") and len(d) >= 3:
            out.append((it, d.planes if d.kind == "faults" else d))
    return out


def _table_eigen(project, options):
    from ..report import att
    cols = [_("Dataset"), "n", "V1", "V2", "V3", "S1", "S2", "S3", "K", "C"]
    rows = []
    for it, v in _vector_items(project, options):
        e = v.eigen
        rows.append([it.name, str(len(v))] + [att(e.eigenvectors[i]) for i in range(3)]
                    + [f"{e.eigenvalues[i]:.3f}" for i in range(3)] + [f"{e.K:.2f}", f"{e.C:.2f}"])
    return cols, rows


def _table_fisher(project, options):
    from ..report import att
    conf = float(options.get("confidence", 0.95))
    cols = [_("Dataset"), "n", _("Mean"), "R/n", "κ", f"α{100 * conf:g}"]
    rows = []
    for it, v in _vector_items(project, options):
        f = v.fisher(conf)
        rows.append([it.name, str(len(v)), att(f.mean), f"{f.mean_resultant:.3f}", f"{f.kappa:.1f}",
                     f"{f.alpha:.1f}°"])
    return cols, rows


def _table_tsv(project, options):
    lines = [ln for ln in str(options.get("tsv", "")).splitlines() if ln.strip()]
    if not lines:
        return [], []
    split = [ln.split("\t") if "\t" in ln else re.split(r"\s*;\s*|\s{2,}", ln.strip()) for ln in lines]
    return split[0], split[1:]


TABLES: dict[str, tuple[str, Callable]] = {
    "eigen": (N_("Eigenvectors and fabric (per dataset)"), _table_eigen),
    "fisher": (N_("Fisher statistics (per dataset)"), _table_fisher),
    "tsv": (N_("Your own (tab- or ';'-separated text)"), _table_tsv),
}


def table_rows(project, options: dict) -> tuple[list, list]:
    """The columns and rows of a table frame."""
    kind = options.get("table", "eigen")
    if kind not in TABLES:
        raise ValueError(f"unknown table {kind!r}")
    return TABLES[kind][1](project, options)


_NUMERIC = re.compile(r"^[-+−]?[\d.,]+\s*(°|%)?$|^\d{3}(\.\d)?/\d{2}(\.\d)?$")


def _draw_table(target, frame: Frame, fig: Figure, env: dict):
    """A table in book style: rules above and below and under the header,
    numbers right-aligned, light striping, the type shrunk to fit the width
    (down to 4.5 pt); rows that don't fit are counted. ``title`` above and
    ``note`` below take fields."""
    c = frame.content
    cols, rows = table_rows(env["project"], c)
    title = fill_fields(str(c.get("title", "")), fig, frame, env.get("fields"))
    note = fill_fields(str(c.get("note", "")), fig, frame, env.get("fields"))
    size = float(c.get("size") or env.get("font_size") or 8.0)
    w_pt, h_pt = frame.box[2] * PT_PER_MM, frame.box[3] * PT_PER_MM
    mpl_fig = target.figure if getattr(target, "figure", None) is not None else target
    renderer = mpl_fig.canvas.get_renderer()
    probe = target.text(0, 0, "", fontsize=size)

    def width(s, sz, bold=False):
        probe.set_text(s)
        probe.set_fontsize(sz)
        probe.set_fontweight("bold" if bold else "normal")
        return probe.get_window_extent(renderer).width * 72.0 / mpl_fig.dpi

    pad = 4.0
    while True:
        widths = [max([width(h, size, True)] + [width(r[j] if j < len(r) else "", size) for r in rows]) + pad
                  for j, h in enumerate(cols)]
        if sum(widths) <= w_pt or size <= 4.5:
            break
        size = max(size - 0.5, 4.5)
    probe.remove()
    scale = w_pt / sum(widths) if sum(widths) > w_pt else 1.0
    widths = [w * scale for w in widths]
    lead = size * 1.45
    y = h_pt
    tr = target.transSubfigure

    def put(x, y_, s, bold=False, ha="left", italic=False, sz=None):
        target.text(x / w_pt, y_ / h_pt, s, fontsize=sz or size, fontweight="bold" if bold else "normal",
                    fontstyle="italic" if italic else "normal", ha=ha, va="baseline", transform=tr)

    def rule(y_, lw):
        target.add_artist(Line2D([0, sum(widths) / w_pt], [y_ / h_pt] * 2, lw=lw, color="black", transform=tr))

    if title:
        y -= size * 1.2
        put(0, y, title, bold=True)
        y -= size * 0.5
    rule(y, 0.8)
    y -= lead * 0.85
    xs = np.concatenate([[0.0], np.cumsum(widths)])
    numeric = [bool(rows) and all(_NUMERIC.match(r[j]) for r in rows if j < len(r) and r[j]) for j in range(len(cols))]
    for j, h in enumerate(cols):
        put(xs[j + 1] - pad / 2 if numeric[j] else xs[j] + pad / 2, y, h, bold=True, ha="right" if numeric[j] else "left")
    y -= lead * 0.4
    rule(y, 0.4)
    room = y - (size * 1.6 if note else 0.0) - lead * 0.3
    fit = max(int(room // lead), 0)
    shown = rows if len(rows) <= fit else rows[:max(fit - 1, 0)]
    for k, r in enumerate(shown):
        if c.get("zebra", True) and k % 2 == 1:
            target.add_artist(Rectangle((0, (y - lead) / h_pt), sum(widths) / w_pt, lead / h_pt, transform=tr,
                                        fc="#f0f0f0", ec="none", zorder=-1))
        y -= lead
        for j in range(len(cols)):
            s = r[j] if j < len(r) else ""
            put(xs[j + 1] - pad / 2 if numeric[j] else xs[j] + pad / 2, y + lead * 0.3, s,
                ha="right" if numeric[j] else "left")
    if len(shown) < len(rows):
        y -= lead
        put(pad / 2, y + lead * 0.3, _("… {n} more rows").format(n=len(rows) - len(shown)), italic=True)
    y -= lead * 0.15
    rule(y, 0.8)
    if note:
        y -= size * 1.2
        put(0, y, note, sz=size - 1)


# ====================================================================== images
def image_array(src: str) -> np.ndarray:
    """The pixels of an image frame's ``src``: a ``data:`` URL (kept in the
    project) or a file path."""
    from PIL import Image
    if src.startswith("data:"):
        raw = base64.b64decode(src.split(",", 1)[1])
        im = Image.open(io.BytesIO(raw))
    else:
        im = Image.open(src)
    return np.asarray(im.convert("RGBA"))


def image_src(path: str | Path) -> str:
    """A ``data:`` URL of an image file, for an image frame's ``src``."""
    path = Path(path)
    mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif",
            ".bmp": "image/bmp", ".tif": "image/tiff", ".tiff": "image/tiff", ".webp": "image/webp"}
    return f"data:{mime.get(path.suffix.lower(), 'application/octet-stream')};base64," + \
        base64.b64encode(path.read_bytes()).decode("ascii")


def _draw_image(target, frame: Frame, fig: Figure, env: dict):
    """An image: ``src``; ``fit`` "contain" (whole, centred), "cover" (fills
    the frame, cropped) or "fill" (stretched)."""
    src = frame.content.get("src")
    if not src:
        target.text(0.5, 0.5, _("no image"), ha="center", va="center", color="#737373", fontsize=7)
        return
    img = image_array(src)
    fit = frame.content.get("fit", "contain")
    ax = target.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    if fit == "cover":
        fh, fw = frame.box[3], frame.box[2]
        ih, iw = img.shape[:2]
        if iw / ih > fw / fh:  # too wide: crop the sides
            keep = int(round(ih * fw / fh))
            x0 = (iw - keep) // 2
            img = img[:, x0:x0 + keep]
        else:
            keep = int(round(iw * fh / fw))
            y0 = (ih - keep) // 2
            img = img[y0:y0 + keep]
        ax.imshow(img, aspect="auto", interpolation="antialiased")
    else:
        ax.imshow(img, aspect="auto" if fit == "fill" else "equal", interpolation="antialiased")
        ax.set_anchor("C")


# ====================================================================== nets on a map
def parse_stations(text: str) -> list[tuple[str, float, float, str]]:
    """Stations of a map frame, one a line: name, x, y and (optionally) the
    dataset drawn there (default: the dataset named as the station),
    separated by tabs, ';' or spaces. A first line that is not numbers is a
    header."""
    out = []
    for k, raw in enumerate(str(text).splitlines(), 1):
        if not raw.strip():
            continue
        parts = [p.strip() for p in (raw.split("\t") if "\t" in raw else
                                     raw.split(";") if ";" in raw else raw.split())]
        try:
            x, y = float(parts[1].replace(",", ".")), float(parts[2].replace(",", "."))
        except (IndexError, ValueError):
            if not out and k == 1:
                continue  # a header
            raise ValueError(f"station line {k}: name, x, y [, dataset] expected: {raw!r}") from None
        out.append((parts[0], x, y, parts[3] if len(parts) > 3 and parts[3] else parts[0]))
    return out


WORLD_SUFFIXES = {".png": ".pgw", ".jpg": ".jgw", ".jpeg": ".jgw", ".tif": ".tfw", ".tiff": ".tfw",
                  ".gif": ".gfw", ".bmp": ".bpw"}


def world_file(image: str | Path) -> Path | None:
    """The world file beside an image (``map.png`` -> ``map.pgw``, ``map.pngw``
    or ``map.wld``, as QGIS and other GIS write them), or None."""
    image = Path(image)
    for suffix in (WORLD_SUFFIXES.get(image.suffix.lower(), ""), image.suffix + "w", ".wld"):
        if suffix:
            for cand in (image.with_suffix(suffix), image.with_suffix(suffix.upper())):
                if cand.exists():
                    return cand
    return None


def world_extent(image: str | Path, width: int, height: int) -> list[float] | None:
    """[x0, x1, y0, y1] of an image of ``width`` x ``height`` pixels placed by
    its world file (six numbers: the pixel size in x, two rotation terms, the
    pixel size in y (negative), the centre of the upper-left pixel). None
    without a world file; ValueError for a rotated one."""
    wf = world_file(image)
    if wf is None:
        return None
    try:
        a, d, b, e, c, f = (float(v) for v in wf.read_text().split()[:6])
    except ValueError:
        raise ValueError(f"{wf.name} is not a world file (six numbers)") from None
    if abs(b) > 1e-12 or abs(d) > 1e-12:
        raise ValueError(f"{wf.name} describes a rotated image: place it by its extent instead")
    x0 = c - a / 2
    top = f - e / 2
    return [x0, x0 + a * width, top + e * height, top]


def read_map_lines(path: str | Path, layer: str | None = None) -> list[list[list[float]]]:
    """The polylines of a GeoPackage or shapefile line layer (contacts,
    faults, rivers), as [[x, y], ...] lists kept in the project, so the figure
    does not depend on the file afterwards."""
    from ..core.vector_io import read_geopackage_lines, read_shapefile_lines
    path = Path(path)
    if path.suffix.lower() == ".gpkg":
        feats, _crs = read_geopackage_lines(path, layer, assume_projected=True)
    else:
        feats, _crs = read_shapefile_lines(path, assume_projected=True)
    return [[[round(float(x), 3), round(float(y), 3)] for x, y in part] for feat in feats for part in feat
            if len(part) >= 2]


def spread_nets(centres, radius: float, box, gap: float = 1.0, rounds: int = 80,
                clear: float | None = None) -> list[tuple[float, float]]:
    """Centres (mm) of nets of ``radius`` moved apart until none overlap (by
    ``gap``), kept inside ``box`` [x0, y0, x1, y1]; nets that do not overlap
    stay where they are. With ``clear``, a net that has to move goes at least
    that far from its station, so it never half-covers it (a leader then joins
    them)."""
    home = np.array(centres, dtype=float).reshape(-1, 2)
    pts = home.copy()
    need = 2 * radius + gap
    x0, y0, x1, y1 = box
    for _round in range(rounds):
        moved = False
        if clear:
            for i in range(len(pts)):
                v = pts[i] - home[i]
                d = float(np.hypot(*v))
                if 1e-6 < d < clear - 1e-6:  # moved, but still over its station: off it
                    pts[i] = home[i] + v / d * clear
                    moved = True
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                v = pts[j] - pts[i]
                d = float(np.hypot(*v))
                if d >= need - 1e-9:
                    continue
                if d < 1e-9:  # at the same place: apart along a fixed direction per pair
                    ang = 2.399963 * (i * 7 + j)
                    v, d = np.array([np.cos(ang), np.sin(ang)]), 1.0
                push = (need - d) / 2 * v / d
                pts[i] -= push
                pts[j] += push
                moved = True
        pts[:, 0] = np.clip(pts[:, 0], x0 + radius, max(x1 - radius, x0 + radius))
        pts[:, 1] = np.clip(pts[:, 1], y0 + radius, max(y1 - radius, y0 + radius))
        if not moved:
            break
    return [(float(p[0]), float(p[1])) for p in pts]


def _draw_map(target, frame: Frame, fig: Figure, env: dict):
    """A map frame: a background image (``src``, placed by ``extent`` =
    [x0, x1, y0, y1], which a world file gives when the image is chosen), line
    layers (``vectors``: contacts, faults, rivers, kept in the project), a light
    coordinate ``grid``, and at each station a small net of its dataset
    (``radius`` mm; ``layers``: what the nets draw) with its name; nets that
    would overlap are moved apart with a leader to their station
    (``spread``); a north arrow (``north``) and a scale bar (``scale`` in map
    units, ``units``)."""
    c = frame.content
    project = env["project"]
    fs = float(c.get("size") or env.get("font_size") or project.view.font_size)
    stations = parse_stations(c.get("stations", ""))
    W, H = _target_mm(target)
    ax = target.add_axes([12 / W, 9 / H, 1 - 15 / W, 1 - 12 / H])
    ext = c.get("extent")
    if c.get("src"):
        img = image_array(c["src"])
        if not ext:
            ext = [0, img.shape[1], 0, img.shape[0]]
        ax.imshow(img, extent=ext, origin="upper", zorder=0)
    vectors = [v for v in c.get("vectors") or [] if v.get("lines") and v.get("visible", True)]
    for v in vectors:
        from matplotlib.collections import LineCollection
        ax.add_collection(LineCollection([np.asarray(line) for line in v["lines"]], colors=v.get("color", "#333333"),
                                         linewidths=float(v.get("width", 0.8)), zorder=1,
                                         linestyles=v.get("style", "solid")))
    if ext:
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
    else:  # around the stations and the lines
        xs = [s[1] for s in stations] + [p[0] for v in vectors for line in v["lines"] for p in line]
        ys = [s[2] for s in stations] + [p[1] for v in vectors for line in v["lines"] for p in line]
        if xs:
            dx, dy = max(max(xs) - min(xs), 1e-9), max(max(ys) - min(ys), 1e-9)
            pad = 0.25 * max(dx, dy) if not vectors else 0.04 * max(dx, dy)
            ax.set_xlim(min(xs) - pad, max(xs) + pad)
            ax.set_ylim(min(ys) - pad, max(ys) + pad)
    if c.get("grid", True):
        ax.grid(True, color="#d9d9d9", lw=0.4, zorder=0.5)
        ax.set_axisbelow(True)
    ax.set_aspect("equal", adjustable="box", anchor="C")
    ax.tick_params(labelsize=fs - 2, length=2, pad=1)
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.apply_aspect()
    r = float(c.get("radius") or 8.0)
    layers = c.get("layers") or ["poles", "contours"]
    names = {it.name for it in project.items}
    to_frac = target.transSubfigure.inverted()
    at = []  # the stations on the frame, mm from its top-left corner
    for name, x, y, dataset in stations:
        fx, fy = to_frac.transform(ax.transData.transform((x, y)))
        at.append((fx * W, (1 - fy) * H))
    bb = ax.get_position()  # the map's box on the frame: nets stay inside it
    name_room = (fs + 2) * 25.4 / 72 + 1.0 if c.get("labels", True) else 0.0  # a station's name under its net
    box = [bb.x0 * W, (1 - bb.y1) * H, bb.x1 * W, (1 - bb.y0) * H - name_room]
    netted = [k for k, s in enumerate(stations) if s[3] in names]
    centres = dict(zip(netted, spread_nets([at[k] for k in netted], 1.12 * r, box, clear=1.12 * r + 4.0)
                       if c.get("spread", True) and netted else [at[k] for k in netted]))
    for k, (name, x, y, dataset) in enumerate(stations):
        sx, sy = at[k]
        cx, cy = centres.get(k, (sx, sy))
        d = np.hypot(cx - sx, cy - sy)
        if dataset not in names or d > r + 0.5:  # a station not under its own net: marked, above any net
            target.add_artist(Line2D([sx / W], [1 - sy / H], marker="o", ms=3.2, color="black", mec="white",
                                     mew=0.8, transform=target.transSubfigure, zorder=4))
        if dataset in names:
            if d > r + 0.5:  # moved off its station: a leader from the station to the net's rim
                ex, ey = cx - (cx - sx) / d * r, cy - (cy - sy) / d * r
                target.add_artist(Line2D([sx / W, ex / W], [1 - sy / H, 1 - ey / H], color="#444444", lw=0.6,
                                         transform=target.transSubfigure, zorder=3))
            box = [cx - NET_W / 2 * r, cy - (NET_H - 1.10) * r, NET_W * r, NET_H * r]
            sub = _place(target, box, W, H)
            net = FrameStereonetRenderer(sub, keys="none", radius=r)
            if env.get("defer"):
                net.defer_density = True
            net.draw(project_for(project, {"datasets": [dataset], "layers": layers, "cardinal": False,
                                           "ticks": False, "cardinal_ticks": False,
                                           "center_cross": False, "keys": "none",
                                           "font_size": max(fs - 3, 4)}))
            if net.pending_density and env.get("defer"):
                env.setdefault("pending", []).extend(net.pending_density)
        if c.get("labels", True):  # under its net (or its station, without one)
            below = 1.10 * r + 1.0 if dataset in names else 1.5
            target.text(cx / W, 1 - (cy + below) / H, name if dataset in names else f"{name} (?)",
                        ha="center", va="top", fontsize=fs - 1, transform=target.transSubfigure,
                        color="black" if dataset in names else "#b2182b")
    if c.get("north", True):
        ax.annotate("N", xy=(0.95, 0.97), xytext=(0.95, 0.86), xycoords="axes fraction",
                    textcoords="axes fraction", ha="center", va="top", fontsize=fs, fontweight="bold",
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=1.0))
    scale = float(c.get("scale") or 0.0)
    if scale > 0:
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        xa, ya = x0 + 0.05 * (x1 - x0), y0 + 0.06 * (y1 - y0)
        ax.plot([xa, xa + scale], [ya, ya], color="black", lw=2.0, solid_capstyle="butt", zorder=4)
        ax.text(xa + scale / 2, ya + 0.015 * (y1 - y0), f"{scale:g} {c.get('units', '')}".strip(), ha="center",
                va="bottom", fontsize=fs - 1, zorder=4)


# ====================================================================== colour-vision previews
# Machado, Oliveira & Fernandes (2009), severity 1, applied to linear RGB
VISION = {
    "protanopia": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216],
                            [-0.003882, -0.048116, 1.051998]]),
    "deuteranopia": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413],
                              [-0.011820, 0.042940, 0.968881]]),
    "tritanopia": np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602],
                            [0.004733, 0.691367, 0.303900]]),
    "greyscale": np.array([[0.2126, 0.7152, 0.0722]] * 3),
}


def simulate_vision(rgba: np.ndarray, mode: str) -> np.ndarray:
    """An RGBA image (uint8) as seen in greyscale or with a colour-vision
    deficiency (``VISION``); the alpha is kept."""
    if mode not in VISION:
        return rgba
    rgb = rgba[..., :3].astype(float) / 255.0
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    out = np.clip(lin @ VISION[mode].T, 0.0, 1.0)
    srgb = np.where(out <= 0.0031308, out * 12.92, 1.055 * out ** (1 / 2.4) - 0.055)
    res = rgba.copy()
    res[..., :3] = np.round(srgb * 255.0).astype(np.uint8)
    return res


# ====================================================================== checking a figure
def check_figure(fig: Figure, env: dict) -> list[dict]:
    """Problems a journal (or a reader) would find: text and lines too small
    or too thin (``composition.limits``: the figure's journal), pictures
    below the resolution, frames off the page or past the margins, frames
    overlapping, fields not filled, plots with no data, a page higher than the
    journal allows, a shared scale that cannot be made. Each problem:
    {"level": "error"|"warning", "frame": id or None, "message": text}."""
    from matplotlib.collections import Collection
    from matplotlib.lines import Line2D as _L
    from matplotlib.patches import Patch
    from matplotlib.text import Text

    from ..composition import FIELD_RE, limits
    lim = limits(fig)
    issues = []

    def add(level, frame, msg):
        issues.append({"level": level, "frame": frame, "message": msg})
    pw, ph = fig.page.mm
    cx, cy, cw, ch = fig.page.content_box()
    if lim.get("max_height") and ph > lim["max_height"] + 0.05:
        add("warning", None, _("the page is {h:g} mm high; the journal allows {m:g} mm").format(
            h=ph, m=lim["max_height"]))
    widths = list((lim.get("widths") or {}).values())
    if widths and fig.page.size not in ("A5", "A4", "A3", "A2", "Letter", "Legal", "Tabloid") and \
            not any(abs(pw - w) < 0.05 for w in widths):
        add("warning", None, _("the page is {w:g} mm wide; the journal's widths are {ws} mm").format(
            w=pw, ws=", ".join(f"{w:g}" for w in widths)))
    env = {**env, "fields": env.get("fields") or host_fields(env["project"], fig)}
    page = page_figure(fig, env, dpi=72.0)
    page.canvas.draw()
    for frame, sub in getattr(page, "_os_frames", []):
        small = [t for t in sub.findobj(Text) if t.get_visible() and t.get_text().strip()
                 and t.get_fontsize() < lim["min_font"] - 1e-6]
        if small:
            add("warning", frame.id, _("{n} texts smaller than {m:g} pt (the smallest {s:g} pt)").format(
                n=len(small), m=lim["min_font"], s=min(t.get_fontsize() for t in small)))
        thin = []
        for a in sub.findobj(lambda a: isinstance(a, (_L, Collection, Patch))):
            if not a.get_visible():
                continue
            if isinstance(a, _L):
                if a.get_linestyle() not in ("None", "", " ") and 0 < a.get_linewidth() < lim["min_line"] - 1e-6:
                    thin.append(a.get_linewidth())
            elif isinstance(a, Collection):
                ec = a.get_edgecolor()
                lws = np.atleast_1d(a.get_linewidths())
                if len(ec) and np.max(np.asarray(ec)[:, 3]) > 0:
                    thin += [w for w in lws if 0 < w < lim["min_line"] - 1e-6]
            else:
                ec = a.get_edgecolor()
                if ec[3] > 0 and a.get_fill() is not None and 0 < a.get_linewidth() < lim["min_line"] - 1e-6:
                    thin.append(a.get_linewidth())
        if thin:
            add("warning", frame.id, _("{n} lines thinner than {m:g} pt (the thinnest {s:g} pt)").format(
                n=len(thin), m=lim["min_line"], s=min(thin)))
    for f in fig.frames:
        if f.hidden:
            continue
        x, y, w, h = f.box
        if x < -0.05 or y < -0.05 or x + w > pw + 0.05 or y + h > ph + 0.05:
            add("error", f.id, _("the frame reaches past the page's edge"))
        elif x < cx - 0.05 or y < cy - 0.05 or x + w > cx + cw + 0.05 or y + h > cy + ch + 0.05:
            add("warning", f.id, _("the frame reaches into the margins"))
        if f.kind == "image" and f.content.get("src"):
            try:
                ih, iw = image_array(f.content["src"]).shape[:2]
            except (OSError, ValueError):
                add("error", f.id, _("the image cannot be read"))
                continue
            fit = f.content.get("fit", "contain")
            # pixels per mm as printed: "contain" scales the image to fit (the larger ratio), "cover" and
            # "fill" stretch it at least to the frame along both axes (the smaller one limits)
            px_per_mm = max(iw / w, ih / h) if fit == "contain" else min(iw / w, ih / h)
            dpi = px_per_mm * 25.4
            if dpi < lim["min_dpi"] - 0.5:
                add("warning", f.id, _("the image prints at {d:.0f} dpi (at least {m:g} wanted)").format(
                    d=dpi, m=lim["min_dpi"]))
        texts = []
        if f.kind == "text":
            texts.append(str(f.content.get("md", "")))
        if f.kind == "table":
            texts += [str(f.content.get("title", "")), str(f.content.get("note", ""))]
        for s in texts:
            filled = fill_fields(s, fig, f, env["fields"])
            left = [m.group(0) for m in FIELD_RE.finditer(re.sub(r"\$[^$]*\$", "", filled))]
            if left:
                add("warning", f.id, _("fields not filled: {f}").format(f=", ".join(left)))
        if f.kind == "plot":
            src = FIGURE_SOURCES.get(f.content.get("source", ""))
            if src is None:
                add("error", f.id, _("unknown plot {key!r}").format(key=f.content.get("source")))
            elif src.data_options and not any(it.visible for it in project_for(env["project"], f.content).items):
                add("warning", f.id, _("the plot shows no data"))
    solid = [f for f in fig.frames if not f.hidden and f.kind in ("plot", "key", "table", "image", "map")]
    for i, a in enumerate(solid):
        for b in solid[i + 1:]:
            ox = min(a.box[0] + a.box[2], b.box[0] + b.box[2]) - max(a.box[0], b.box[0])
            oy = min(a.box[1] + a.box[3], b.box[1] + b.box[3]) - max(a.box[1], b.box[1])
            if ox > 1 and oy > 1:
                add("warning", a.id, _("overlaps {other}").format(other=b.id))
    for name in shared_problems(fig, env["project"]):
        add("warning", None, _("the shared scale {name!r} mixes counting methods: each net keeps its own").format(
            name=name))
    return issues


# ====================================================================== frames and pages
def _plot_options(frame: Frame, env: dict) -> dict:
    """A plot frame's options as drawn: the figure's type size and the levels
    of its shared scale filled in; in the editor (``env["defer"]``) the
    deferral of large densities and where their jobs go (``env["pending"]``)."""
    opts = dict(frame.content)
    if not opts.get("font_size") and env.get("font_size"):
        opts["font_size"] = env["font_size"]
    share = opts.get("share")
    if share and share in (env.get("shared") or {}):
        opts["contour_levels"] = env["shared"][share]
    if env.get("defer"):
        opts["_defer"] = True
        opts["_pending"] = env.setdefault("pending", [])
    return opts


def _with_shared(fig: Figure, env: dict) -> dict:
    if "shared" not in env:
        env = {**env, "shared": shared_levels(fig, env["project"],
                                              pending=env.get("pending") if env.get("defer") else None)}
    return env


def draw_frame(target, frame: Frame, fig: Figure, env: dict) -> None:
    """Draw one frame on a figure-like ``target`` covering exactly its box.
    ``env``: {"project": Project, "fields": host fields, "font_size": the
    figure's type size or None}."""
    kind = frame.kind
    if kind == "plot":
        src = FIGURE_SOURCES.get(frame.content.get("source", ""))
        if src is None:
            target.text(0.5, 0.5, _("unknown plot {key!r}").format(key=frame.content.get("source")),
                        ha="center", va="center", color="#b2182b")
        else:
            src.draw(target, env["project"], _plot_options(frame, env))
    elif kind == "text":
        _draw_text(target, frame, fig, env)
    elif kind == "key":
        _draw_key(target, frame, fig, env)
    elif kind == "table":
        _draw_table(target, frame, fig, env)
    elif kind == "image":
        _draw_image(target, frame, fig, env)
    elif kind == "map":
        _draw_map(target, frame, fig, env)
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
    env = _with_shared(fig, {**env, "font_size": env.get("font_size", fig.font_size)})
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


def page_figure(fig: Figure, env: dict, dpi: float = 100.0, canvas=None) -> MplFigure:
    """The whole page: every visible frame at its box, back to front.
    ``canvas``: the canvas class whose renderer measures the text (default
    Agg; the PGF export measures with LaTeX, which typesets it)."""
    env = _with_shared(fig, {**env, "font_size": env.get("font_size", fig.font_size)})
    pw, ph = fig.page.mm
    page = MplFigure(figsize=(pw * MM, ph * MM), dpi=dpi)
    page.patch.set_facecolor("white")
    if canvas is None:
        from matplotlib.backends.backend_agg import FigureCanvasAgg as canvas
    canvas(page)
    frames = []
    for f in fig.frames:
        if f.hidden:
            continue
        x, y, w, h = f.box
        # frames may reach past the page edge; clip them to it
        x0, y0 = max(x, 0.0), max(y, 0.0)
        x1, y1 = min(x + w, pw), min(y + h, ph)
        if x1 - x0 < 0.5 or y1 - y0 < 0.5:
            continue
        clipped = (x0, y0, x1, y1) != (x, y, x + w, y + h)
        sub = _place(page, [x0, y0, x1 - x0, y1 - y0] if clipped else [x, y, w, h], pw, ph)
        draw_frame(sub, f, fig, env)
        frames.append((f, sub))
    page._os_frames = frames  # (frame, subfigure): what check_figure inspects
    return page


# ====================================================================== files
ATTACHMENT = "figure.compo.json"


def embed_in_pdf(path: str | Path, name: str, data: bytes, description: str = "") -> None:
    """Attach a file to a PDF by an incremental update (the original bytes
    are kept): an embedded file, its file specification and a catalogue
    naming it in /EmbeddedFiles. For the classic cross-reference tables that
    matplotlib writes."""
    path = Path(path)
    pdf = path.read_bytes()
    m = list(re.finditer(rb"startxref\s+(\d+)\s+%%EOF", pdf))
    if not m:
        raise ValueError("not a PDF this function can update")
    prev = int(m[-1].group(1))
    trailer = pdf[pdf.rfind(b"trailer"):m[-1].start()]
    size = int(re.search(rb"/Size\s+(\d+)", trailer).group(1))
    root = int(re.search(rb"/Root\s+(\d+)\s+0\s+R", trailer).group(1))
    info = re.search(rb"/Info\s+(\d+)\s+0\s+R", trailer)
    cat = re.search(rb"(?:^|\n)%d 0 obj\s*(<<.*?>>)\s*endobj" % root, pdf, re.S)
    if cat is None:
        raise ValueError("the PDF's catalogue was not found")
    catalog = cat.group(1).strip()
    if b"/Names" in catalog:
        raise ValueError("the PDF already has a name dictionary")

    def lit(s: str) -> bytes:
        return b"(" + s.encode("latin-1", "replace").replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(
            b")", b"\\)") + b")"

    ef, spec = size, size + 1
    objs = {
        ef: b"<< /Type /EmbeddedFile /Subtype /application#2Fjson /Length %d /Params << /Size %d >> >>\nstream\n"
            % (len(data), len(data)) + data + b"\nendstream",
        spec: b"<< /Type /Filespec /F " + lit(name) + b" /UF " + lit(name) + b" /Desc " + lit(description)
              + b" /EF << /F %d 0 R >> >>" % ef,
        root: catalog[:-2].rstrip() + b" /Names << /EmbeddedFiles << /Names [" + lit(name)
              + b" %d 0 R] >> >> >>" % spec,
    }
    out = bytearray(pdf)
    if not out.endswith(b"\n"):
        out += b"\n"
    offsets = {}
    for num in sorted(objs):
        offsets[num] = len(out)
        out += b"%d 0 obj\n" % num + objs[num] + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 1\n0000000000 65535 f \n"
    out += b"%d 1\n%010d 00000 n \n" % (root, offsets[root])
    out += b"%d 2\n%010d 00000 n \n%010d 00000 n \n" % (ef, offsets[ef], offsets[spec])
    out += b"trailer\n<< /Size %d /Root %d 0 R " % (size + 2, root)
    if info:
        out += b"/Info %s 0 R " % info.group(1)
    out += b"/Prev %d >>\nstartxref\n%d\n%%%%EOF\n" % (prev, xref)
    path.write_bytes(bytes(out))


ATLAS = "figures.compo.json"


def _pdf_attachment(pdf: bytes, name: str) -> bytes | None:
    for m in re.finditer(rb"/F\s*\(" + re.escape(name.encode()) + rb"\).*?/EF\s*<<\s*/F\s+(\d+)\s+0\s+R", pdf, re.S):
        num = int(m.group(1))
        objs = list(re.finditer(rb"(?:^|\n)%d 0 obj\s*<<(.*?)>>\s*stream\r?\n" % num, pdf, re.S))
        if not objs:
            continue
        o = objs[-1]  # the latest version of the object
        n = int(re.search(rb"/Length\s+(\d+)", o.group(1)).group(1))
        raw = pdf[o.end():o.end() + n]
        if b"/FlateDecode" in o.group(1):
            import zlib
            raw = zlib.decompress(raw)
        return raw
    return None


def figure_from_pdf(path: str | Path) -> Figure | None:
    """The figure an exported PDF carries (None when it carries none; an
    atlas: its first figure)."""
    figs = figures_from_pdf(path)
    return figs[0] if figs else None


def figures_from_pdf(path: str | Path) -> list[Figure]:
    """The figures a PDF exported by OpenStereo carries: one, or all the
    pages of an atlas."""
    pdf = Path(path).read_bytes()
    raw = _pdf_attachment(pdf, ATTACHMENT)
    if raw is not None:
        return [Figure.from_dict(json.loads(raw.decode("utf-8")))]
    raw = _pdf_attachment(pdf, ATLAS)
    if raw is not None:
        return [Figure.from_dict(d) for d in json.loads(raw.decode("utf-8"))["figures"]]
    return []


def export_atlas(figs: list[Figure], project, path: str | Path, header: str = "",
                 footer: str = "{page} / {pages}", without_caption: bool = False, embed: bool = True) -> Path:
    """Several figures as the pages of one PDF (a supplement): ``{page}`` and
    ``{pages}`` filled, ``{fig}`` numbered on across the pages, a ``header``
    and a ``footer`` (text frame markup with fields) centred in each page's
    top and bottom margins. The PDF carries all the figures
    (``figures.compo.json``)."""
    from matplotlib.backends.backend_pdf import PdfPages

    from ..composition import caption_number
    path = Path(path)
    offset = 0
    with PdfPages(path, metadata={"Title": figs[0].title if figs else "", "Creator": "OpenStereo"}) as pp:
        for k, fig0 in enumerate(figs, 1):
            fig = _without_caption(fig0) if without_caption else fig0
            fields = dict(host_fields(project, fig))
            fields.update({
                "page": lambda arg, f, k=k: k,
                "pages": lambda arg, f: len(figs),
                "fig": lambda arg, f, fig=fig, off=offset: off + (caption_number(fig, f) if f is not None else 1),
            })
            env = {"project": project, "fields": fields}
            page = page_figure(fig, env, dpi=72.0)
            pw, ph = fig.page.mm
            t, r, b, l = fig.page.margins
            for md, box in ((header, [l, 0.5, pw - l - r, max(t - 1.0, 3.0)]),
                            (footer, [l, ph - b + 0.8, pw - l - r, max(b - 1.0, 3.0)])):
                if md:
                    run = Frame("_running", "text", box, {"md": md, "size": 7.0, "align": "center"})
                    _draw_text(_place(page, box, pw, ph), run, fig, {**env, "font_size": 7.0})
            pp.savefig(page)
            offset += sum(1 for f in fig.frames if f.kind == "text" and "{fig" in str(f.content.get("md", ""))
                          and not f.hidden)
    if embed:
        embed_in_pdf(path, ATLAS, json.dumps({"format": "compo-atlas", "version": 1,
                                              "figures": [f.to_dict() for f in figs]},
                                             ensure_ascii=False).encode("utf-8"),
                     "OpenStereo figures (compo documents): open them again in OpenStereo's Figures tab")
    return path


def tex_safe(s: str) -> str:
    """Text for LaTeX: & # _ ~ escaped outside $math$ (matplotlib's PGF
    backend escapes % and ^ itself); already escaped ones stay."""
    out = []
    for k, part in enumerate(re.split(r"(?<!\\)(\$[^$]*(?<!\\)\$)", s)):
        if k % 2:
            out.append(part)
        else:
            out.append(re.sub(r"(?<!\\)([&#_])", r"\\\1", part).replace("~", r"\textasciitilde{}"))
    return "".join(out)


def _without_caption(fig: Figure) -> Figure:
    """A copy of the figure with its caption frame hidden (for documents
    that typeset the caption themselves: LaTeX's \\caption)."""
    from ..latex import caption_frame
    out = Figure.from_dict(copy.deepcopy(fig.to_dict()))
    cap = caption_frame(out)
    if cap is not None:
        cap.hidden = True
        out.fit_height()  # no empty strip where the caption was (custom page sizes)
    return out


def export_figure(fig: Figure, env: dict, path: str | Path, dpi: float = 300.0, embed: bool = True,
                  without_caption: bool = False) -> Path:
    """Write the page to PDF, SVG, EPS (vectors, text as text), PGF (for
    LaTeX) or PNG/TIFF (``dpi``), by the file's extension. A PDF carries the
    figure itself (``figure.compo.json`` attached; ``embed=False`` leaves it
    out), so it opens again as an editable figure; ``.compo.json`` writes the
    figure alone, to exchange with the GCU tools. ``without_caption`` hides
    the caption frame (the document typesets the caption)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if path.name.lower().endswith(".compo.json"):
        path.write_text(json.dumps(fig.to_dict(), indent=1, ensure_ascii=False), encoding="utf-8")
        return path
    if without_caption:
        fig = _without_caption(fig)
    if suffix == ".pgf":
        # for \input in a LaTeX document: LaTeX typesets the text in the document's own fonts, and
        # measures it too while the page is laid out, so the words of a line keep their spacing
        # (pictures, such as image frames, are written beside it as PNG files)
        import matplotlib
        from matplotlib.backends.backend_pgf import FigureCanvasPgf
        from matplotlib.text import Text
        # matplotlib passes text to LaTeX as it is: while laying out, & # ~ are ordinary characters for
        # the measuring LaTeX (matplotlib loads the underscore package there for _); before writing,
        # every text is escaped, so the .pgf works in any document
        preamble = r"\AtBeginDocument{\catcode`\&=12 \catcode`\#=12 \catcode`\~=12 }"
        with matplotlib.rc_context({"pgf.rcfonts": False, "text.usetex": False, "pgf.preamble": preamble}):
            page = page_figure(fig, env, dpi=72.0, canvas=FigureCanvasPgf)
            for t in page.findobj(Text):
                t.set_text(tex_safe(t.get_text()))
            page.savefig(path, backend="pgf")
        return path
    page = page_figure(fig, env, dpi=dpi if suffix in (".png", ".tif", ".tiff") else 72.0)
    meta = {"Title": fig.title, "Creator": "OpenStereo"} if suffix in (".pdf", ".svg") else None
    if suffix == ".svg":
        import matplotlib
        with matplotlib.rc_context({"svg.fonttype": "none"}):  # text stays text in Inkscape/Illustrator
            page.savefig(path, metadata=meta)
    else:
        page.savefig(path, dpi=dpi, metadata=meta)
    if suffix == ".pdf" and embed:
        embed_in_pdf(path, ATTACHMENT, json.dumps(fig.to_dict(), ensure_ascii=False).encode("utf-8"),
                     "OpenStereo figure (compo document): open it again in OpenStereo's Figures tab")
    return path


def read_figure_file(path: str | Path) -> Figure:
    """A figure from a ``.compo.json`` file or a PDF exported by OpenStereo."""
    figs = read_figures_file(path)
    return figs[0]


def read_figures_file(path: str | Path) -> list[Figure]:
    """The figures of a ``.compo.json`` file or of a PDF exported by
    OpenStereo (an atlas carries several)."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        figs = figures_from_pdf(path)
        if not figs:
            raise ValueError(f"{path.name} carries no OpenStereo figure")
        return figs
    return [Figure.from_dict(json.loads(path.read_text(encoding="utf-8")))]
