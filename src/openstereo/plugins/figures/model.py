"""Figure composition: pages of frames laid out in millimetres.

A port of the model of ``@gcu/compo`` (Arthur Endlein, MIT), the figure
composer of the GCU tools, kept compatible with its JSON documents: a
**figure** is a page (a paper size or a custom size in mm, portrait or
landscape, margins, a grid) with **frames** placed on it, each a box
``[x, y, w, h]`` in mm from the page's top-left corner holding content of one
**kind** ("plot", "text", "key", ...). This module holds the model, the
fields of text frames and the snapping of the editor; it imports neither Qt
nor matplotlib. Drawing is in :mod:`.draw`, the
editor in :mod:`.panel`.

Units: millimetres for boxes, points for type. Frames are listed back to
front.
"""
# Written for OpenStereo by Arthur Endlein and contributors, 2026.
# The OpenStereo authors may use, change and redistribute this code under any
# licence they choose (for example GPL-3.0-or-later, like OpenStereo itself).
from __future__ import annotations

import copy
import datetime as _dt
import re
from dataclasses import dataclass, field

from openstereo.i18n import N_

__all__ = ["BUILTIN_TEMPLATES", "JOURNAL_WIDTHS", "PAGE_SIZES", "Figure", "Frame", "Page", "builtin_template",
           "caption_frame",
           "fill_fields", "format_number", "from_template", "letter_frames", "multiples_grid", "new_figure",
           "snap_box"]

FORMAT = "compo"
VERSION = 1

# (width, height) in mm, portrait. The journal widths are the usual column
# widths (single, one-and-a-half, double); their height is the page's own.
PAGE_SIZES: dict[str, tuple[float, float]] = {
    "A5": (148.0, 210.0), "A4": (210.0, 297.0), "A3": (297.0, 420.0), "A2": (420.0, 594.0),
    "Letter": (215.9, 279.4), "Legal": (215.9, 355.6), "Tabloid": (279.4, 431.8),
}
JOURNAL_WIDTHS: dict[str, float] = {N_("1 column"): 90.0, N_("1.5 columns"): 140.0, N_("2 columns"): 190.0}

# Journals: column widths (mm), the tallest figure (mm) and what the figure
# check asks for. Widths and heights are those of the publishers' artwork
# guides; the type and line limits are common minimums. Check your journal's
# guide: these change.
JOURNALS: dict[str, tuple[str, dict]] = {
    "generic": (N_("Any journal"), {"widths": JOURNAL_WIDTHS, "max_height": None, "min_font": 6.0,
                                    "min_line": 0.25, "min_dpi": 300.0}),
    "elsevier": (N_("Elsevier"), {"widths": {N_("1 column"): 90.0, N_("1.5 columns"): 140.0,
                                             N_("2 columns"): 190.0},
                                  "max_height": 240.0, "min_font": 6.0, "min_line": 0.25, "min_dpi": 300.0}),
    "springer": (N_("Springer"), {"widths": {N_("1 column"): 84.0, N_("1.5 columns"): 129.0,
                                             N_("2 columns"): 174.0},
                                  "max_height": 234.0, "min_font": 6.0, "min_line": 0.25, "min_dpi": 300.0}),
}


def limits(fig: "Figure") -> dict:
    """What the figure check asks for: the figure's journal (props
    "journal"), with ``props`` "min_font", "min_line", "min_dpi" overriding."""
    lim = dict(JOURNALS.get(fig.props.get("journal", "generic"), JOURNALS["generic"])[1])
    for k in ("min_font", "min_line", "min_dpi", "max_height"):
        if fig.props.get(k) is not None:
            lim[k] = float(fig.props[k])
    return lim


ID_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")
ID_PREFIX = {"plot": "plot", "text": "text", "key": "key", "table": "table"}


@dataclass
class Page:
    size: str = "custom"  # a key of PAGE_SIZES, or "custom" (width x height)
    orientation: str = "portrait"
    width: float = 190.0  # custom size only
    height: float = 130.0
    margins: list = field(default_factory=lambda: [5.0, 5.0, 5.0, 5.0])  # top, right, bottom, left
    grid: dict = field(default_factory=lambda: {"size": 1.0, "show": False, "snap": True})
    guides: dict = field(default_factory=lambda: {"x": [], "y": []})
    extra: dict = field(default_factory=dict)  # keys of other compo hosts, kept as read

    @property
    def mm(self) -> tuple[float, float]:
        """(width, height) of the page in mm, orientation applied."""
        w, h = (self.width, self.height) if self.size not in PAGE_SIZES else PAGE_SIZES[self.size]
        if self.size in PAGE_SIZES and self.orientation == "landscape":
            w, h = h, w
        return float(w), float(h)

    def content_box(self) -> list[float]:
        """The box inside the margins."""
        w, h = self.mm
        t, r, b, l = self.margins
        return [l, t, w - l - r, h - t - b]

    def to_dict(self) -> dict:
        d = {"size": self.size, "orientation": self.orientation, "margins": list(self.margins),
             "grid": dict(self.grid), "guides": {"x": list(self.guides.get("x", [])),
                                                 "y": list(self.guides.get("y", []))}}
        if self.size not in PAGE_SIZES:
            d["width"], d["height"] = self.width, self.height
        return {**self.extra, **d}

    @classmethod
    def from_dict(cls, d: dict) -> "Page":
        known = {"size", "orientation", "width", "height", "margins", "grid", "guides"}
        p = cls(size=d.get("size", "custom"), orientation=d.get("orientation", "portrait"),
                width=float(d.get("width", 190.0)), height=float(d.get("height", 130.0)),
                margins=[float(m) for m in d.get("margins", [5, 5, 5, 5])],
                extra={k: v for k, v in d.items() if k not in known})
        p.grid.update(d.get("grid", {}))
        p.guides.update(d.get("guides", {}))
        return p


@dataclass
class Frame:
    id: str
    kind: str
    box: list  # [x, y, w, h] in mm from the page's top-left corner
    content: dict = field(default_factory=dict)
    style: dict = field(default_factory=lambda: {"border": False})
    locked: bool = False
    hidden: bool = False
    extra: dict = field(default_factory=dict)  # keys of other compo hosts, kept as read

    def to_dict(self) -> dict:
        d = {"id": self.id, "kind": self.kind, "box": [round(float(v), 3) for v in self.box],
             "content": copy.deepcopy(self.content), "style": dict(self.style)}
        if self.locked:
            d["locked"] = True
        if self.hidden:
            d["hidden"] = True
        return {**self.extra, **d}

    @classmethod
    def from_dict(cls, d: dict) -> "Frame":
        known = {"id", "kind", "box", "content", "style", "locked", "hidden"}
        return cls(id=str(d["id"]), kind=str(d["kind"]), box=[float(v) for v in d["box"]],
                   content=copy.deepcopy(d.get("content", {})), style=dict(d.get("style", {"border": False})),
                   locked=bool(d.get("locked", False)), hidden=bool(d.get("hidden", False)),
                   extra={k: v for k, v in d.items() if k not in known and not k.startswith("_")})


@dataclass
class Figure:
    title: str = "Figure"
    page: Page = field(default_factory=Page)
    frames: list = field(default_factory=list)  # back to front
    props: dict = field(default_factory=dict)
    font_size: float | None = None  # the figure's type size (pt): plots, keys, tables and text without their own
    template: bool = False
    extra: dict = field(default_factory=dict)

    # ------------------------------------------------------------ frames
    def frame(self, fid: str) -> Frame:
        for f in self.frames:
            if f.id == fid:
                return f
        raise KeyError(fid)

    def new_id(self, prefix: str) -> str:
        taken = {f.id for f in self.frames}
        n = 1
        while f"{prefix}-{n}" in taken:
            n += 1
        return f"{prefix}-{n}"

    def add(self, kind: str, box, content: dict | None = None, fid: str | None = None, **kw) -> Frame:
        if fid is None:
            fid = self.new_id(ID_PREFIX.get(kind, kind))
        elif not ID_RE.match(fid) or any(f.id == fid for f in self.frames):
            raise ValueError(f"frame id {fid!r} is taken or not a short token (letters, digits, - _ .)")
        f = Frame(fid, kind, [float(v) for v in box], dict(content or {}), **kw)
        self.frames.append(f)
        return f

    def remove(self, fid: str) -> None:
        self.frames = [f for f in self.frames if f.id != fid]
        for f in self.frames:  # references to it fall back to "the nearest"
            if f.content.get("of") == fid:
                del f.content["of"]

    def rename(self, old: str, new: str) -> str | None:
        """Rename a frame and every reference to it (``content.of``, ``@id``
        in fields). Returns None, or why it refused."""
        if old == new:
            return None
        if not ID_RE.match(new):
            return "an id is letters, digits, - _ and . only"
        if any(f.id == new for f in self.frames):
            return f"{new!r} is taken"
        self.frame(old).id = new
        at = re.compile(r"@" + re.escape(old) + r"\}")
        for f in self.frames:
            if f.content.get("of") == old:
                f.content["of"] = new
            if isinstance(f.content.get("md"), str):
                f.content["md"] = at.sub("@" + new + "}", f.content["md"])
        return None

    def raise_frame(self, fid: str, to_front: bool = True) -> None:
        f = self.frame(fid)
        self.frames.remove(f)
        if to_front:
            self.frames.append(f)
        else:
            self.frames.insert(0, f)

    # ------------------------------------------------------------ groups
    def group_of(self, fid: str) -> list[str]:
        """The ids of the frame's group (itself alone when ungrouped)."""
        g = self.frame(fid).extra.get("group")
        return [f.id for f in self.frames if g is not None and f.extra.get("group") == g] or [fid]

    def group(self, ids) -> str | None:
        """Group the frames (two or more): they select, move, align and
        distribute as one, and sit together in the stack. Returns the name."""
        ids = list(dict.fromkeys(ids))
        if len(ids) < 2:
            return None
        taken = {f.extra.get("group") for f in self.frames}
        n = 1
        while f"group-{n}" in taken:
            n += 1
        name = f"group-{n}"
        for fid in ids:
            self.frame(fid).extra["group"] = name
        order = [f.id for f in self.frames]
        front = max(order.index(i) for i in ids)
        members = [f for f in self.frames if f.id in ids]
        rest = [f for f in self.frames if f.id not in ids]
        k = sum(1 for f in self.frames[:front + 1] if f.id not in ids)
        self.frames = rest[:k] + members + rest[k:]
        return name

    def ungroup(self, ids) -> None:
        for fid in list(ids):
            for gid in self.group_of(fid):
                self.frame(gid).extra.pop("group", None)

    def bounds(self, ids) -> list[float]:
        fr = [self.frame(i) for i in ids]
        x0 = min(f.box[0] for f in fr)
        y0 = min(f.box[1] for f in fr)
        x1 = max(f.box[0] + f.box[2] for f in fr)
        y1 = max(f.box[1] + f.box[3] for f in fr)
        return [x0, y0, x1 - x0, y1 - y0]

    def units(self, ids) -> list[list[str]]:
        """The selection as units (a group is one unit), in selection order."""
        out, seen = [], set()
        for fid in ids:
            if fid in seen:
                continue
            g = self.group_of(fid)
            seen.update(g)
            out.append(g)
        return out

    # ------------------------------------------------------------ arranging
    def move_unit(self, unit, dx: float, dy: float) -> None:
        for fid in unit:
            f = self.frame(fid)
            f.box = [f.box[0] + dx, f.box[1] + dy, f.box[2], f.box[3]]

    def align(self, ids, how: str) -> None:
        """Align the units: "left", "hcenter", "right", "top", "vcenter" or
        "bottom". A locked frame among them is the reference (it stays put);
        else the bounds of the selection are."""
        units = self.units(ids)
        locked = [u for u in units if any(self.frame(i).locked for i in u)]
        ref = self.bounds([i for u in (locked or units) for i in u])
        for u in units:
            if u in locked:
                continue
            b = self.bounds(u)
            dx = dy = 0.0
            if how == "left":
                dx = ref[0] - b[0]
            elif how == "hcenter":
                dx = ref[0] + ref[2] / 2 - (b[0] + b[2] / 2)
            elif how == "right":
                dx = ref[0] + ref[2] - (b[0] + b[2])
            elif how == "top":
                dy = ref[1] - b[1]
            elif how == "vcenter":
                dy = ref[1] + ref[3] / 2 - (b[1] + b[3] / 2)
            elif how == "bottom":
                dy = ref[1] + ref[3] - (b[1] + b[3])
            else:
                raise ValueError(f"unknown alignment {how!r}")
            self.move_unit(u, dx, dy)

    def distribute(self, ids, axis: str = "h") -> None:
        """Equal gaps between three or more units along ``axis`` ("h" or "v");
        the outermost two stay."""
        units = self.units(ids)
        if len(units) < 3:
            return
        k = 0 if axis == "h" else 1
        units.sort(key=lambda u: self.bounds(u)[k])
        bs = [self.bounds(u) for u in units]
        span = bs[-1][k] + bs[-1][k + 2] - bs[0][k]
        gap = (span - sum(b[k + 2] for b in bs)) / (len(units) - 1)
        pos = bs[0][k] + bs[0][k + 2] + gap
        for u, b in zip(units[1:-1], bs[1:-1]):
            d = pos - b[k]
            if not any(self.frame(i).locked for i in u):
                self.move_unit(u, d if k == 0 else 0.0, d if k == 1 else 0.0)
            pos += b[k + 2] + gap

    def match_size(self, ids, what: str = "both") -> None:
        """The width and/or height of the first frame (the key) on the others."""
        ids = list(ids)
        if len(ids) < 2:
            return
        key = self.frame(ids[0])
        for fid in ids[1:]:
            f = self.frame(fid)
            if f.locked:
                continue
            w = key.box[2] if what in ("width", "both") else f.box[2]
            h = key.box[3] if what in ("height", "both") else f.box[3]
            f.box = [f.box[0], f.box[1], w, h]

    def fit_height(self) -> bool:
        """The page's height to its frames: the lowest frame plus the bottom
        margin. Custom sizes only; returns whether it changed."""
        frames = [f for f in self.frames if not f.hidden]
        if not frames or self.page.size in PAGE_SIZES:
            return False
        h = round(max(f.box[1] + f.box[3] for f in frames) + self.page.margins[2], 1)
        changed = h != self.page.height
        self.page.height = h
        return changed

    # ------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        d = {"format": FORMAT, "version": VERSION, "title": self.title, "page": self.page.to_dict(),
             "frames": [f.to_dict() for f in self.frames]}
        if self.props:
            d["props"] = dict(self.props)
        if self.font_size:
            d["fontSize"] = self.font_size
        if self.template:
            d["template"] = True
        return {**self.extra, **d}

    @classmethod
    def from_dict(cls, d: dict) -> "Figure":
        if d.get("format") != FORMAT:
            raise ValueError("not a figure (compo) document")
        if int(d.get("version", 1)) > VERSION:
            raise ValueError(f"figure written by a newer program (compo format {d['version']})")
        known = {"format", "version", "title", "page", "frames", "props", "fontSize", "template"}
        return cls(title=str(d.get("title", "Figure")), page=Page.from_dict(d.get("page", {})),
                   frames=[Frame.from_dict(f) for f in d.get("frames", [])], props=dict(d.get("props", {})),
                   font_size=float(d["fontSize"]) if d.get("fontSize") else None,
                   template=bool(d.get("template", False)),
                   extra={k: v for k, v in d.items() if k not in known})


def new_figure(title: str = "Figure 1", journal: str = "2 columns", height: float = 130.0) -> Figure:
    """A figure the width of a journal column layout (see JOURNAL_WIDTHS)."""
    return Figure(title=title, page=Page(size="custom", width=JOURNAL_WIDTHS[journal], height=height))


# ====================================================================== small multiples and templates
def multiples_grid(box, n: int, cols: int, gap: float = 2.0, caption: float = 0.0) -> list[list[float]]:
    """``n`` boxes in a grid of ``cols`` columns over ``box``, each with
    ``caption`` mm above it for its caption. Raises ValueError when a cell
    would be smaller than 5 mm."""
    if n < 1 or cols < 1:
        raise ValueError("need at least one cell and one column")
    cols = min(cols, n)
    rows = -(-n // cols)
    x, y, w, h = box
    cw = (w - gap * (cols - 1)) / cols
    ch = (h - gap * (rows - 1)) / rows
    if cw < 5 or ch - caption < 5:
        raise ValueError(f"{n} cells in {cols} columns are too small for a {w:g} x {h:g} mm box")
    out = []
    for k in range(n):
        r, c = divmod(k, cols)
        out.append([x + c * (cw + gap), y + r * (ch + gap) + caption, cw, ch - caption])
    return out


def _tpl_net_key_rose(fig: Figure) -> None:
    fig.page.height = 100.0
    fig.add("plot", [5, 5, 80, 80], {"source": "stereonet", "keys": "none"})
    fig.add("key", [87, 5, 40, 62], {"of": "plot-1"})
    fig.add("plot", [129, 5, 56, 56], {"source": "rose", "keys": "none"})
    fig.add("text", [5, 86, 180, 9], {"md": N_("**Figure {fig}.** Poles of {n} measurements ({datasets}), "
                                                "{projection} net, {hemisphere}.")})


def _tpl_one_column(fig: Figure) -> None:
    fig.page.width, fig.page.height = JOURNAL_WIDTHS["1 column"], 125.0
    fig.add("plot", [5, 5, 80, 80], {"source": "stereonet", "keys": "none"})
    fig.add("key", [5, 87, 80, 22], {"of": "plot-1"})
    fig.add("text", [5, 111, 80, 9], {"md": N_("**Figure {fig}.** {datasets}, n = {n}.")})


def _tpl_three_nets(fig: Figure) -> None:
    fig.page.height = 82.0
    r = 25.0
    for k in range(3):
        fig.add("plot", [5 + k * 61, 5, 58, 60], {"source": "stereonet", "keys": "none", "radius": r})
    fig.add("text", [5, 68, 180, 9], {"md": N_("**Figure {fig}.** Choose each net's datasets in the inspector "
                                               "(Datasets): one net per set or per station.")})


def _tpl_net_fabric(fig: Figure) -> None:
    fig.page.height = 100.0
    fig.add("plot", [5, 5, 80, 80], {"source": "stereonet", "keys": "none"})
    fig.add("plot", [87, 18, 98, 56], {"source": "fabric"})
    fig.add("text", [5, 86, 180, 9], {"md": N_("**Figure {fig}.** {datasets}: poles and eigenvectors (left), "
                                                "fabric shape (right).")})


BUILTIN_TEMPLATES = {
    "net_key_rose": (N_("Net, key and rose (2 columns)"), _tpl_net_key_rose),
    "one_column": (N_("Net and key (1 column)"), _tpl_one_column),
    "three_nets": (N_("Three nets in a row (2 columns)"), _tpl_three_nets),
    "net_fabric": (N_("Net and fabric diagrams (2 columns)"), _tpl_net_fabric),
}


def builtin_template(key: str, title: str, tr=lambda s: s) -> Figure:
    """A new figure laid out by a built-in template; ``tr`` translates its
    texts (the interface's ``_``)."""
    fig = new_figure(title)
    BUILTIN_TEMPLATES[key][1](fig)
    for f in fig.frames:
        if "md" in f.content:
            f.content["md"] = tr(f.content["md"])
    letter_frames(fig)
    return fig


def from_template(template: Figure, title: str) -> Figure:
    """A new figure from a template: its page, frames, type size and
    properties, a title of its own, not a template."""
    fig = Figure.from_dict(copy.deepcopy(template.to_dict()))
    fig.title = title
    fig.template = False
    return fig


# ====================================================================== fields
# {name}, {name:arg}, {name:arg:format}, {name::format}, each optionally ending
# in @id (the frame the field is about). Unknown names stay as written.
FIELD_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)(?::([^{}:@]*))?(?::([^{}@]*))?(?:@([A-Za-z0-9_.\-]+))?\}")


def format_number(v, spec: str = "") -> str:
    """A number by a Python format spec ("," or "_" groups thousands: "_"
    gives a thin space, as compo's groupDigits). Without a spec: six
    significant figures, never rounding away the integer part."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return str(v)
    if spec:
        thin = "_" in spec
        s = format(v, spec.replace("_", ","))
        return s.replace(",", " ") if thin else s
    if isinstance(v, int) or float(v).is_integer():
        return str(int(v))
    if abs(v) < 1:
        return f"{v:.6g}"
    digits = len(str(int(abs(v))))
    return f"{v:.{max(6 - digits, 0)}f}".rstrip("0").rstrip(".")


_DATE_TOKENS = [("YYYY", "%Y"), ("YY", "%y"), ("MMMM", "%B"), ("MMM", "%b"), ("MM", "%m"), ("DD", "%d"),
                ("HH", "%H"), ("mm", "%M"), ("ss", "%S")]


def format_date(when: _dt.datetime, pattern: str) -> str:
    out, i = [], 0
    while i < len(pattern):
        for tok, code in _DATE_TOKENS:
            if pattern.startswith(tok, i):
                out.append(when.strftime(code))
                i += len(tok)
                break
        else:
            out.append(pattern[i])
            i += 1
    return "".join(out)


def caption_number(fig: Figure, frame: Frame) -> int:
    """{fig}: captions (text frames using {fig}) counted in reading order."""
    caps = sorted((f for f in fig.frames if f.kind == "text" and "{fig" in str(f.content.get("md", ""))
                   and not f.hidden), key=lambda f: (round(f.box[1], 1), f.box[0]))
    for k, f in enumerate(caps, 1):
        if f is frame:
            return k
    return 1


def fill_fields(text: str, fig: Figure, frame: Frame | None = None, host: dict | None = None,
                now: _dt.datetime | None = None) -> str:
    """Fill the fields of ``text``. ``host``: {name: fn(arg, subject_frame)}
    for the program's own fields (the number of measurements, a mean...);
    they win over the built-in ones of the same name."""
    host = host or {}
    now = now or _dt.datetime.now()

    def one(m: re.Match) -> str:
        name, arg, fmt, at = m.group(1), m.group(2) or "", m.group(3) or "", m.group(4)
        subject = frame
        if at:
            try:
                subject = fig.frame(at)
            except KeyError:
                return m.group(0)
        if name in host:
            v = host[name](arg, subject)
            return m.group(0) if v is None else format_number(v, fmt)
        if name == "fig":
            return str(caption_number(fig, subject) if subject is not None else 1)
        if name == "date":
            return format_date(now, arg or "YYYY-MM-DD")
        if name == "time":
            return format_date(now, arg or "HH:mm")
        if name == "title":
            return fig.title
        if name in ("page", "pages"):
            return "1"
        if name == "prop":
            return str(fig.props.get(arg, "—"))
        return m.group(0)
    # math ($...$) keeps its braces: $\sigma_{n}$ is not the field {n}
    parts = re.split(r"(\$[^$]*\$)", text)
    return "".join(p if (k % 2 and p.count("$") == 2) else FIELD_RE.sub(one, p) for k, p in enumerate(parts))


# ====================================================================== snapping
def _lines(box) -> tuple[list[float], list[float]]:
    x, y, w, h = box
    return [x, x + w / 2, x + w], [y, y + h / 2, y + h]


def _gap_starts(box, others, k: int) -> list[float]:
    """Where a box moving along axis ``k`` (0: x, 1: y) would start to keep
    an equal spacing: after or before a neighbour of its row (column) by a gap
    that already exists between two of them, or centred between two."""
    o = 1 - k
    lo, hi = box[o], box[o] + box[o + 2]
    row = sorted((b for b in others if b[o] < hi and b[o] + b[o + 2] > lo), key=lambda b: b[k])
    gaps = [row[i + 1][k] - (row[i][k] + row[i][k + 2]) for i in range(len(row) - 1)]
    gaps = [g for g in gaps if g > 0.1]
    size = box[k + 2]
    out = []
    for b in row:
        for g in gaps:
            out += [b[k] + b[k + 2] + g, b[k] - g - size]
    for a in row:
        for b in row:
            left, right = a[k] + a[k + 2], b[k]
            if right - left > size:
                out.append(left + (right - left - size) / 2)
    return out


def snap_box(box, fig: Figure, moving_ids=(), tol: float = 2.0, edges=("x0", "xc", "x1", "y0", "yc", "y1"),
             ) -> tuple[list[float], list[tuple[str, float]]]:
    """Snap a box being moved (all six lines) or resized (the dragged edges
    only, by ``edges``) to the page edges, margins and centre, the guides and
    the other frames' edges and centres, then to the grid when nothing is
    near. Returns the new box and the guides it snapped to
    (``("x", mm)`` / ``("y", mm)``)."""
    page = fig.page
    pw, ph = page.mm
    cx, cy, cw, ch = page.content_box()
    xs = [0.0, pw, pw / 2, cx, cx + cw] + list(page.guides.get("x", []))
    ys = [0.0, ph, ph / 2, cy, cy + ch] + list(page.guides.get("y", []))
    others = []
    for f in fig.frames:
        if f.id in moving_ids or f.hidden:
            continue
        fx, fy = _lines(f.box)
        xs += fx
        ys += fy
        if not f.content.get("letter"):
            others.append(f.box)
    x, y, w, h = box
    guides = []
    moving = "x0" in edges and "x1" in edges  # a move keeps the size
    for axis, cand, names in (("x", xs, ("x0", "xc", "x1")), ("y", ys, ("y0", "yc", "y1"))):
        pos, size = (x, w) if axis == "x" else (y, h)
        lines = {names[0]: pos, names[1]: pos + size / 2, names[2]: pos + size}
        best = None
        for nm, v in lines.items():
            if nm not in edges:
                continue
            for c in cand:
                d = c - v
                if abs(d) <= tol and (best is None or abs(d) < abs(best[0])):
                    best = (d, nm, c)
        if moving:  # equal spacing: the gaps that already exist between the neighbours of its row/column
            for start in _gap_starts([x, y, w, h], others, 0 if axis == "x" else 1):
                d = start - pos
                if abs(d) <= tol and (best is None or abs(d) < abs(best[0]) - 1e-9):
                    best = (d, names[0], start)
        grid = page.grid
        if best is None and grid.get("snap") and grid.get("size", 0) > 0:
            g = float(grid["size"])
            for nm in (names[0], names[2]):
                if nm in edges:
                    v = lines[nm]
                    best = (round(v / g) * g - v, nm, None)
                    break
        if best is None:
            continue
        d, nm, c = best
        if c is not None:
            guides.append((axis, c))
        if moving:
            pos += d
        elif nm == names[0]:
            pos, size = pos + d, size - d
        elif nm == names[2]:
            size += d
        if axis == "x":
            x, w = pos, size
        else:
            y, h = pos, size
    return [x, y, max(w, 1.0), max(h, 1.0)], guides


# ====================================================================== panel letters
def letter_frames(fig: Figure, style: str = "({})", size: float = 11.0, kinds=("plot",)) -> list[Frame]:
    """Add a letter (a), (b), ... at the top-left corner of each plot frame,
    in reading order (rows top to bottom, then left to right), replacing the
    letters added before. Returns the new letter frames."""
    fig.frames = [f for f in fig.frames if not f.content.get("letter")]
    plots = [f for f in fig.frames if f.kind in kinds and not f.hidden]
    plots.sort(key=lambda f: (round(f.box[1] / 5.0), f.box[0]))
    out = []
    for k, f in enumerate(plots):
        letter = style.format("abcdefghijklmnopqrstuvwxyz"[k % 26])
        t = fig.add("text", [f.box[0], f.box[1], 10.0, 6.0],
                    {"md": f"**{letter}**", "size": size, "align": "left", "letter": True, "of": f.id})
        out.append(t)
    return out


def caption_frame(fig: Figure):
    """The figure's caption: the first text frame (in reading order) that
    uses {fig}, else the widest text frame that is not a panel letter."""
    texts = [f for f in fig.frames if f.kind == "text" and not f.hidden and not f.content.get("letter")]
    caps = sorted((f for f in texts if "{fig" in str(f.content.get("md", ""))),
                  key=lambda f: (round(f.box[1], 1), f.box[0]))
    if caps:
        return caps[0]
    return max(texts, key=lambda f: f.box[2], default=None)
