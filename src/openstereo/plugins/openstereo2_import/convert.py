"""OpenStereo 2 project -> OpenStereo 3 Project.

Data are read and translated the way OpenStereo 2 did (tables.py,
attitude.py), so the imported measurements are the ones OS2 plotted. Plot
settings are mapped where 3.0 has an equivalent; what has none keeps the 3.0
default and is listed in the report, so nothing is dropped silently.
No Qt here: usable from scripts and tests.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, fields

import numpy as np

from openstereo import registry as R
from openstereo.core.datasets import AzimuthSet, FaultSet, LineSet, PlaneSet, SmallCircleSet
from openstereo.core.density import DIGGLE_FISHER_MAX_N, diggle_fisher_k
from openstereo.i18n import _
from openstereo.project import CMAPS, LINESTYLES, MARKERS, Layer, Project, RoseStyle

from . import attitude as A
from .legacy import LegacyItem, LegacyProject
from .tables import read_rows

FONT_SCALE = {"xx-small": 0.579, "x-small": 0.694, "small": 0.833, "medium": 1.0,
              "large": 1.2, "x-large": 1.44, "xx-large": 1.728}
DATA_TYPES = ("plane_data", "line_data", "smallcircle_data", "circular_data", "attitude_data")
SINGLE_TYPES = ("singleplane_data", "singleline_data", "singlesc_data", "singlearc_data", "slope_data")
# matplotlib markers of OS2 that 3.0 does not offer -> the closest one
MARKER_ALIASES = {"d": "D", "8": "o", "p": "h", "H": "h", "<": "^", ">": "v", "1": "v", "2": "^", "3": "^",
                  "4": "v", "P": "+", "X": "x", ",": ".", "|": "+", "_": "+"}


@dataclass
class Report:
    project: str = ""
    total: int = 0
    imported: list[str] = field(default_factory=list)
    notes: list[tuple[str, str]] = field(default_factory=list)  # (item, message)
    skipped: list[tuple[str, str]] = field(default_factory=list)

    def note(self, item: str, msg: str):
        if (item, msg) not in self.notes:
            self.notes.append((item, msg))

    def skip(self, item: str, msg: str):
        self.skipped.append((item, msg))

    def text(self) -> str:
        head = (_("Imported {n} of {total} item(s) from {project}:") if self.project else
                _("Imported {n} of {total} item(s):")).format(n=len(self.imported), total=self.total,
                                                              project=self.project)
        out = [head]
        out += [f"  {n}" for n in self.imported] or ["  " + _("nothing")]
        if self.skipped:
            out.append("\n" + _("Not imported ({n}):").format(n=len(self.skipped)))
            out += [f"  • {i}: {m}" for i, m in self.skipped]
        if self.notes:
            out.append("\n" + _("Changed, approximated or not carried over:"))
            out += [f"  • {i}: {m}" for i, m in self.notes]
        return "\n".join(out)


# ---------------------------------------------------------------- helpers
def _num(s) -> float:
    return float(str(s).strip())


def _f(v, default):
    try:
        v = float(v)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _color(c, default):
    """A matplotlib colour string 3.0 can store, or the default."""
    if not isinstance(c, str) or not c or c.lower() == "none":
        return default
    try:
        from matplotlib.colors import to_hex
        return to_hex(c)
    except (ValueError, ImportError):
        return default


def _marker(m, default, report=None, name=""):
    if m in MARKERS:
        return m
    if m in MARKER_ALIASES:
        if report is not None:
            report.note(name, _("marker {old!r} is not available in 3.0, replaced by {new!r}").format(
                old=m, new=MARKER_ALIASES[m]))
        return MARKER_ALIASES[m]
    if m and report is not None:
        report.note(name, _("marker {old!r} is not available in 3.0, replaced by {new!r}").format(old=m, new=default))
    return default


def _linestyle(ls, default):
    aliases = {"solid": "-", "dashed": "--", "dotted": ":", "dashdot": "-."}
    ls = aliases.get(ls, ls)
    return ls if ls in LINESTYLES else default


def _layer(item, kind) -> Layer | None:
    for lyr in item.layers:
        if lyr.kind == kind:
            return lyr
    return None


def _hide(item, *kinds):
    for lyr in item.layers:
        if lyr.kind in kinds:
            lyr.visible = False


def _point_style(st, ps: dict, report, name, size_field="size"):
    st.marker = _marker(ps.get("marker"), st.marker, report, name)
    setattr(st, size_field, float(_clamp(_f(ps.get("ms"), getattr(st, size_field)), 0.5, 30.0)))
    c = _color(ps.get("c"), st.color)
    st.color = c
    if hasattr(st, "edgecolor"):
        st.edgecolor = c  # OS2 (matplotlib default): marker edge in the face colour
    if hasattr(st, "alpha"):
        st.alpha = 1.0


def _line_style(st, ls: dict):
    st.color = _color(ls.get("colors"), st.color)
    st.width = float(_clamp(_f(ls.get("linewidths"), st.width), 0.1, 10.0))
    st.linestyle = _linestyle(ls.get("linestyles"), st.linestyle)
    if hasattr(st, "alpha"):
        st.alpha = 1.0


# ---------------------------------------------------------------- data rows -> datasets
@dataclass
class Built:
    kind: str  # planes / lines
    a: np.ndarray  # dipdir or trend
    b: np.ndarray  # dip or plunge
    kept: list  # row indices (into rows) of the values
    rows: list
    source: tuple  # (file name, content hash, reading options): same source -> same row numbering
    used_columns: set = field(default_factory=set)


def _translate_rows(it: LegacyItem, rows, report: Report):
    """Rows -> values, as os_auttitude.load/universal_translator. Returns
    (kind, columns..., kept row indices)."""
    kw, t, name = it.kwargs, it.data_type, it.display_name
    lon = kw.get("strike_column", 0) or kw.get("dipdir_column", 0) or 0  # OS2: 0 means "not set"
    lat = kw.get("dip_column", 1)
    lat = 1 if lat is None else lat
    strike = not kw.get("dip_direction", True)
    circular = bool(kw.get("circular")) or t == "circular_data"
    rake = bool(kw.get("rake"))
    as_line = bool(kw.get("line")) or t in ("line_data", "smallcircle_data")
    alpha_col = kw.get("alpha_column", 2)
    obl_col = kw.get("obliquity_column", 2)
    obl_sense = kw.get("obliquity_sense_column")
    out, kept, bad, normalised, empty = [], [], 0, 0, 0
    for i, r in enumerate(rows):
        if not any(str(c).strip() for c in r):
            empty += 1
            continue
        try:
            if circular:
                az = A.translate_attitude(r[lon], "45", strike=strike)[0]
                A._finite(az)
                out.append((az % 360.0,))
                kept.append(i)
                continue
            d, dip = A.translate_attitude(r[lon], r[lat], strike=strike)
            if rake:
                rk = _num(r[obl_col])
                if obl_sense is not None:
                    rk = A.oriented_rake(d, rk, r[obl_sense])
                vals = A.line_from_vector(A.rake_vector(d, dip, rk))
                kind = "lines"
            else:
                v = A.line_vector(d, dip) if as_line else A.pole_vector(d, dip)
                A._finite(*v)
                if t == "plane_data" or (t == "attitude_data" and not as_line):
                    x, y, z = v
                    if z > 0:
                        x, y, z = -x, -y, -z
                    vals = (math.degrees(math.atan2(-x, -y)) % 360.0, math.degrees(math.acos(min(1.0, -z))))
                else:
                    vals = A.line_from_vector(v)
                if not (0.0 <= dip <= 90.0):
                    normalised += 1
            if t == "smallcircle_data":
                al = _num(r[alpha_col])
                if not (0.0 < al <= 90.0):
                    raise ValueError("half-angle")
                vals = (*vals, al)
            out.append(vals)
            kept.append(i)
        except (ValueError, IndexError, TypeError, KeyError):
            bad += 1
    if bad:
        report.note(name, _("{bad} of {n} row(s) could not be read and were skipped "
                            "(OpenStereo 2 skipped them too)").format(bad=bad, n=len(rows) - empty))
    if normalised:
        report.note(name, _("{n} value(s) with dip/plunge outside 0-90° turned to the equivalent "
                            "lower-hemisphere attitude, as OpenStereo 2 plotted them").format(n=normalised))
    if strike and not circular and (t == "line_data" or as_line) and t != "smallcircle_data":
        report.note(name, _("imported with 'strike' set: OpenStereo 2 added 90° to the trends of these lines, "
                            "and so does the import"))
    cols = list(zip(*out)) if out else []
    return [np.asarray(c, float) for c in cols], kept


def _vector_dataset(it: LegacyItem, rows, report: Report):
    t = it.data_type
    cols, kept = _translate_rows(it, rows, report)
    if not kept:
        return None, kept
    if t == "circular_data" or it.kwargs.get("circular"):
        return AzimuthSet(cols[0]), kept
    if t == "smallcircle_data":
        return SmallCircleSet(cols[0], cols[1], cols[2]), kept
    if it.kwargs.get("rake") or t == "line_data" or (t == "attitude_data" and it.kwargs.get("line")):
        return LineSet(cols[0], cols[1]), kept
    return PlaneSet(cols[0], cols[1]), kept


# ---------------------------------------------------------------- contours
def _levels(st, chk: dict, cs: dict, name, report, visible, same_units: bool):
    if chk.get("minmax"):
        st.levels = "min-max"
    elif chk.get("zeromax"):
        st.levels = "zero-max"
    elif chk.get("customintervals") and same_units:
        st.levels, st.custom_levels = "custom", ", ".join(
            x for x in str(cs.get("intervals", "")).replace(";", ",").replace(" ", ",").split(",") if x)
    else:
        st.levels = "min-max"
        if visible and chk.get("customintervals"):
            report.note(name, _("custom contour intervals {levels!r} were in percent of the data "
                                "in OpenStereo 2; 3.0 contours are in multiples of a uniform distribution, "
                                "so minimum-to-maximum levels are used").format(levels=cs.get("intervals")))
    nc = int(_f(cs.get("ncontours"), 10))
    st.n_levels = int(_clamp(nc - 1, 2, 30))  # OS2: ncontours levels = ncontours - 1 bands
    st.filled = bool(chk.get("fillcontours", True))
    st.lines = bool(chk.get("drawover", True) or not st.filled)
    cmap = cs.get("cmap")
    if cmap in CMAPS:
        st.cmap = cmap
    elif isinstance(cmap, str) and cmap.removesuffix("_r") in CMAPS:
        st.cmap = cmap.removesuffix("_r")
        if visible:
            report.note(name, _("colour map {old} not available, using {new} (not reversed)").format(old=cmap, new=st.cmap))
    elif cmap and visible:
        report.note(name, _("colour map {old} not available in 3.0, using {new}").format(old=cmap, new=st.cmap))


def _apply_contours(lyr, it: LegacyItem, data, report: Report, colorbar: bool):
    s = it.settings
    name = it.display_name
    st = lyr.style
    lyr.visible = it.plot("Contours")
    chk = s.get("contour_check_settings", {})
    calc = s.get("contour_calc_settings", {})
    cs = s.get("contour_settings", {})
    line = s.get("contour_line_settings", {})
    n = len(data)
    vis = lyr.visible
    auto_k = None
    if chk.get("autocount"):
        if n > DIGGLE_FISHER_MAX_N:
            auto_k = 2.0 * (n + 1) if n < 100 else 100.0
            if vis:
                report.note(name, _("automatic k (Diggle & Fisher) not computed for {n} measurements; "
                                    "Robin & Jowett's k = {k} used").format(n=n, k=f"{auto_k:g}"))
        else:
            auto_k = diggle_fisher_k(data.vectors)
    if chk.get("fisher", True):
        st.method = "fisher"
        k = auto_k if auto_k is not None else _f(calc.get("K"), 100.0)
        st.k = float(_clamp(k, 1.0, 1000.0))
        if chk.get("autocount") and n <= DIGGLE_FISHER_MAX_N:  # stays automatic in 3.0
            st.k_rule = "diggle_fisher"
            if vis:
                report.note(name, _("automatic Fisher k (Diggle & Fisher, as OpenStereo 2): k = {k}").format(k=f"{k:.1f}"))
        elif vis and k != st.k:
            report.note(name, _("Fisher k = {old} outside the 3.0 range; {new} used").format(old=f"{k:g}", new=f"{st.k:g}"))
    else:  # OS2 'Kamb' counting with a cone (auttitude count_kamb)
        if chk.get("autocount"):
            cos_t = (n - 1.0) / (n + 1.0) if chk.get("robinjowett", True) else 1.0 - 1.0 / auto_k
            angle = math.degrees(math.acos(_clamp(cos_t, -1.0, 1.0)))
        elif chk.get("scangle"):
            angle = _f(calc.get("scangle"), 10.0)
        else:
            angle = math.degrees(0.141536 * _f(calc.get("scperc"), 1.0))
            area = 100.0 * (1.0 - math.cos(math.radians(angle)))
            if 0.1 <= area <= 20.0:
                st.method, st.area_percent = "cone_area", float(area)
                if vis and abs(area - _f(calc.get("scperc"), 1.0)) > 0.05:
                    report.note(name, _("OpenStereo 2's {pct} % counting cone was a {angle}° cone, which covers "
                                        "{area} % of the hemisphere; imported as such").format(
                        pct=calc.get("scperc"), angle=f"{angle:.1f}", area=f"{area:.2f}"))
                angle = None
        if angle is not None:
            st.method, st.angle_deg = "cone_angle", float(_clamp(angle, 1.0, 45.0))
    _levels(st, chk, cs, name, report, vis, same_units=False)
    st.line_color = _color(line.get("colors"), st.line_color)
    st.line_width = float(_clamp(_f(line.get("linewidths"), st.line_width), 0.1, 5.0))
    st.colorbar = colorbar
    if vis and st.lines and not chk.get("solidline") and chk.get("gradientline", True):
        report.note(name, _("contour lines coloured by level (gradient) are drawn in one colour in 3.0"))


# ---------------------------------------------------------------- styles
def _apply_vector_styles(item, it: LegacyItem, report: Report, colorbar: bool):
    s = it.settings
    chk = s.get("check_settings", {})
    name = it.display_name
    pts = _layer(item, "poles") or _layer(item, "points")
    if pts is not None:
        pts.visible = it.plot("Poles", "Lines", "Points")
        _point_style(pts.style, s.get("point_settings", {}), report if pts.visible else None, name)
    gc = _layer(item, "great_circles")
    if gc is not None:
        gc.visible = it.plot("Great Circles", "GC")
        _line_style(gc.style, s.get("GC_settings", {}))
    lyr = _layer(item, "contours")
    if lyr is not None:
        _apply_contours(lyr, it, item.data, report, colorbar)
    ev = _layer(item, "eigen")
    if ev is not None:
        points = [i for i in (1, 2, 3) if chk.get(f"v{i}point")]
        planes = [i for i in (1, 2, 3) if chk.get(f"v{i}GC")]
        ev.visible = it.plot("Eigenvectors") and bool(points or planes)
        v = [s.get(f"v{i}point_settings", {}) for i in (1, 2, 3)]
        st = ev.style
        st.color1, st.color2, st.color3 = (_color(v[k].get("c"), getattr(st, f"color{k + 1}")) for k in range(3))
        st.marker = _marker(v[0].get("marker"), st.marker)
        st.size = float(_clamp(_f(v[0].get("ms"), st.size), 1.0, 30.0))
        for i in (1, 2, 3):
            setattr(st, f"pole_v{i}", i in points)
            setattr(st, f"plane_v{i}", i in planes)
        gc_colors = {i: _color(s.get(f"v{i}GC_settings", {}).get("colors"), getattr(st, f"color{i}"))
                     for i in planes}
        if ev.visible and any(c != getattr(st, f"color{i}") for i, c in gc_colors.items()):
            report.note(name, _("great circles of the eigenvectors are drawn in the colour of their "
                                "eigenvector in 3.0"))
    fi = _layer(item, "fisher")
    if fi is not None:  # OS2 'mean' (hidden plot, drawn whenever check_settings.meanpoint is on)
        fi.visible = bool(chk.get("meanpoint", False))
        mp = s.get("meanpoint_settings", {})
        st = fi.style
        st.marker = _marker(mp.get("marker"), st.marker)
        st.size = float(_clamp(_f(mp.get("ms"), st.size), 1.0, 30.0))
        st.color = _color(mp.get("c"), st.color)
        st.cone = False  # OS2 drew no confidence cone
        if fi.visible and chk.get("meanpointeiv", True):
            report.note(name, _("OpenStereo 2's mean was the mean of the data concentrated around the first "
                                "eigenvector; 3.0 draws the Fisher mean"))
    if chk.get("scaxis") or chk.get("sccirc"):
        report.note(name, _("the fitted small circle (cone fit) has no counterpart in 3.0"))
    _apply_rose(item, it, report)
    legend = {k: v for k, v in s.get("legend_settings", {}).items() if v}
    if legend:
        report.note(name, _("custom legend texts are not carried over: ") + "; ".join(map(str, legend.values())))


def _apply_rose(item, it: LegacyItem, report: Report):
    lyr = _layer(item, "rose")
    if lyr is None:
        return
    s = it.settings
    rc, rs, pet = s.get("rose_check_settings", {}), s.get("rose_settings", {}), s.get("petals_settings", {})
    lyr.visible = it.plot("Rose", default=lyr.visible)
    st = lyr.style
    choices = next(f.metadata.get("choices") for f in fields(RoseStyle) if f.name == "bin_width")
    name = it.display_name
    standard = rc.get("standard", True)
    bw = _f(rs.get("binwidth") if standard else rs.get("aperture"), 10.0)
    st.bin_width = float(min(choices, key=lambda c: abs(c - bw)))
    st.offset = float(_clamp(_f(rs.get("offset") if standard else rs.get("offsetcont"), 0.0) % st.bin_width,
                             0.0, 45.0))
    if item.data.kind == "planes":
        st.quantity = "strike" if rc.get("dir") else "dipdir"
    elif item.data.kind == "lines":
        st.quantity = "trend"
    st.axial = "axial" if rc.get("diraxial") else "vector"
    if rc.get("180d") and not rc.get("360d"):
        st.half = "upper" if str(rs.get("180half", "N")).upper() == "N" else "lower"
    st.facecolor = _color(pet.get("facecolor"), st.facecolor)
    st.edgecolor = _color(pet.get("edgecolor"), st.edgecolor)
    st.alpha = 1.0
    st.show_mean = bool(rc.get("mean", True))
    if lyr.visible:
        if abs(st.bin_width - bw) > 1e-9:
            report.note(name, _("rose bin width {old}° not available, {new}° used").format(old=f"{bw:g}",
                                                                                         new=f"{st.bin_width:g}"))
        if not standard:
            report.note(name, _("continuous (moving-window) rose drawn as a standard rose in 3.0"))
        if rc.get("kite") or rc.get("lines") or not rc.get("petals", True):
            report.note(name, _("kite/line rose styles are drawn as petals in 3.0"))
        if rc.get("interval") and not (rc.get("360d") or rc.get("180d")):
            report.note(name, _("rose restricted to an azimuth interval: drawn full in 3.0"))
        if rc.get("weightcolumn"):
            report.note(name, _("rose weighted by a data column: unweighted in 3.0"))


def _apply_small_circle_style(item, it: LegacyItem, report: Report, single=False):
    lyr = _layer(item, "small_circles")
    if lyr is None:
        return
    s = it.settings
    c, a = s.get("sccirc_settings", {}), s.get("scaxis_settings", {})
    circles = it.plot("Small Circles", "SC", default=True)
    axes = it.plot("Axis", "Axes", default=True)
    lyr.visible = circles or axes
    st = lyr.style
    _line_style(st, c)
    st.axes = axes
    st.axis_marker = _marker(a.get("marker"), st.axis_marker)
    st.axis_size = float(_clamp(_f(a.get("ms"), st.axis_size), 1.0, 30.0))
    if axes and not circles:
        report.note(it.display_name, _("only the axes were shown in OpenStereo 2; 3.0 draws the circles too"))
    if not single and circles and s.get("check_settings", {}).get("fillsc", True):
        report.note(it.display_name, _("small circles were filled in OpenStereo 2; 3.0 draws their outlines"))


# ---------------------------------------------------------------- single items
def _single(project: Project, it: LegacyItem, report: Report):
    s = it.settings
    ds = s.get("data_settings", {})
    strike = bool(ds.get("strike", False))
    parts = A.split_attitude(ds.get("attitude") or "")
    name = it.display_name
    t = it.data_type
    src = {"imported_from": "OpenStereo 2", "attitude": str(ds.get("attitude"))}
    if t in ("singleplane_data", "slope_data"):
        if len(parts) < 2:
            raise ValueError(f"cannot read the attitude {ds.get('attitude')!r}")
        dd, dip = A.plane_from(*A.translate_attitude(parts[0], parts[1], strike=strike))
        item = project.add(name, PlaneSet([dd], [dip]), src)
        _hide(item, "rose", "fabric", "contours", "eigen", "fisher")
        pts, gc = _layer(item, "poles"), _layer(item, "great_circles")
        pts.visible = it.plot("Pole")
        gc.visible = it.plot("Great Circle", "GC")
        _point_style(pts.style, s.get("point_settings", {}), report, name)
        _line_style(gc.style, s.get("GC_settings", {}))
        if t == "slope_data":
            _slope(item, it, dd, dip, report)
        return item
    if t == "singlearc_data":
        a, b = (str(ds.get("attitude") or "").split(",") + [""])[:2]
        pa, pb = A.split_attitude(a), A.split_attitude(b)
        if len(pa) < 2 or len(pb) < 2:
            raise ValueError(f"cannot read the arc {ds.get('attitude')!r}")
        va = A.line_vector(*A.translate_attitude(pa[0], pa[1], strike=strike))
        vb = A.line_vector(*A.translate_attitude(pb[0], pb[1], strike=strike))
        n = np.cross(va, vb)
        if np.linalg.norm(n) < 1e-9:
            raise ValueError("the two ends of the arc are the same line")
        tr, pl = A.line_from_vector(n / np.linalg.norm(n))  # pole of the plane through both ends
        item = project.add(name, PlaneSet([(tr + 180.0) % 360.0], [90.0 - pl]), src)
        _hide(item, "rose", "fabric", "contours", "eigen", "fisher", "poles")
        gc = _layer(item, "great_circles")
        gc.visible = True
        _line_style(gc.style, s.get("GC_settings", {}))
        report.note(name, _("3.0 has no great-circle arcs: imported as the whole great circle through both ends"))
        return item
    if t == "singleline_data":
        if len(parts) < 2:
            raise ValueError(f"cannot read the attitude {ds.get('attitude')!r}")
        tr, pl = A.line_from(*A.translate_attitude(parts[0], parts[1], strike=strike))
        item = project.add(name, LineSet([tr], [pl]), src)
        _hide(item, "rose", "fabric", "contours", "eigen", "fisher")
        _point_style(_layer(item, "points").style, s.get("point_settings", {}), report, name)
        return item
    if len(parts) < 3:  # singlesc_data
        raise ValueError(f"cannot read the attitude {ds.get('attitude')!r} (axis and half-angle)")
    tr, pl = A.line_from(*A.translate_attitude(parts[0], parts[1], strike=strike))
    al = _num(parts[2])
    if not 0.0 < al <= 90.0:
        raise ValueError(f"half-angle {al:g}° outside 0-90°")
    item = project.add(name, SmallCircleSet([tr], [pl], [al]), src)
    _apply_small_circle_style(item, it, report, single=True)
    return item


def _slope(item, it: LegacyItem, dd, dip, report: Report):
    ds = it.settings.get("data_settings", {})
    name = it.display_name
    lt = R.LAYER_TYPES.get("slope")
    shown = {k: it.plot(k) for k in ("Daylight Envelope", "Lateral Limits", "Plane Friction Cone",
                                     "Pole Friction Cone")}
    if lt is None:
        report.note(name, _("slope imported as a plane: the Kinematic analysis plugin is not loaded"))
        return
    st = lt.style()
    for k, v in (("face_dipdir", float(dd)), ("face_dip", float(_clamp(dip, 1.0, 90.0))),
                 ("friction", float(_clamp(_f(ds.get("friction"), 30.0), 0.0, 89.0))),
                 ("lateral_limit", float(_clamp(_f(ds.get("lateral"), 20.0), 1.0, 90.0)))):
        if hasattr(st, k):
            setattr(st, k, v)
    # OS2 drew the envelopes of the slope only; 3.0 draws them with the tests of the item's planes
    for k, v in (("show_planar", shown["Daylight Envelope"] or shown["Lateral Limits"]
                  or shown["Pole Friction Cone"]),
                 ("show_wedge", shown["Plane Friction Cone"]), ("show_toppling", False), ("show_direct", False)):
        if hasattr(st, k):
            setattr(st, k, v)
    item.layers.append(Layer("slope", st, any(shown.values())))
    report.note(name, _("slope imported as a plane with a kinematic-analysis layer (slope face, friction "
                        "cones and lateral limits drawn the 3.0 way, on poles); to test your joints, right-click "
                        "their dataset > Add kinematic analysis (slope)"))


# ---------------------------------------------------------------- faults
_SENSE_OS2 = {**{c: "U" for c in "uf05?"}, **{c: "N" for c in "n2-"}, **{c: "I" for c in "i1+"},
              **{c: "D" for c in "d3"}, **{c: "S" for c in "s4"}}
_INVERT = {"N": "I", "I": "N", "R": "N", "D": "S", "S": "D", "L": "D", "U": "U"}
_SENSE_CHARS = set(_SENSE_OS2) | {"r", "l"}


def _norm_sense(v) -> str:
    s = str(v).strip()
    try:
        f = float(s)
        if f.is_integer():
            return str(int(f))
    except ValueError:
        pass
    return s


def _canon(code: str) -> str:
    c = code[:1].lower()
    return c.upper() if c in "rl" else _SENSE_OS2.get(c, "N")


def _sense_column(rows, kept, exclude, report: Report, name: str):
    n = max((len(rows[k]) for k in kept), default=0)
    for c in range(n - 1, -1, -1):  # last column whose values are all sense codes
        if c in exclude:
            continue
        vals = [_norm_sense(rows[k][c]).lower() for k in kept if c < len(rows[k])]
        vals = [v for v in vals if v]
        if vals and all(v[0] in _SENSE_CHARS and (len(v) == 1 or not v[:1].isdigit()) for v in vals):
            report.note(name, _("the sense-of-slip column is not stored in this project (saved by OpenStereo 2 "
                                "before 2019); column {col} holds sense codes and was used. (Current OpenStereo "
                                "2 would read column 1, its default, which holds the dip directions.)").format(col=c + 1))
            return c
    return None


def _sense_codes(raw_codes, report: Report, name: str) -> list:
    out, unknown, os2_differs = [], {}, set()
    for v in raw_codes:
        s = _norm_sense(v)
        c = s[:1].lower()
        if not s:
            out.append("U")
        elif c in _SENSE_OS2:
            out.append(s if len(s) == 1 else _SENSE_OS2[c])
        elif c in "rl":
            out.append(c.upper())
            os2_differs.add(s)
        else:
            out.append("N")  # OS2 resolve_sense: anything else = as measured
            unknown[s] = unknown.get(s, 0) + 1
    if unknown:
        report.note(name, _("unrecognised sense codes {codes}: taken as measured (normal), as OpenStereo 2 did").format(
            codes=", ".join(f"{k!r} ×{v}" for k, v in unknown.items())))
    if os2_differs:
        report.note(name, _("codes {codes} mean reverse (R) and sinistral (L) in 3.0; OpenStereo 2 "
                            "took them as measured").format(codes=sorted(os2_differs)))
    if any(x in ("D", "S", "d", "s", "3", "4") for x in out):
        report.note(name, _("strike-slip faults: OpenStereo 2 resolved dextral/sinistral slip the opposite way "
                            "(os_math.resolve_sense); 3.0 uses the standard convention, so P/T, dihedra and "
                            "inversions of these faults differ from OpenStereo 2 figures"))
    return out


def _fault(project: Project, it: LegacyItem, built: dict, report: Report, colorbar: bool):
    s = it.settings
    ds = s.get("data_settings", {})
    raw_ds = it.raw_settings.get("data_settings", {}) if isinstance(it.raw_settings.get("data_settings"), dict) else {}
    name = it.display_name
    p, l = built.get(ds.get("plane_id")), built.get(ds.get("line_id"))
    if p is None or l is None:
        report.skip(name, _("its plane or line dataset was not imported"))
        return None
    if p.kind != "planes" or l.kind != "lines":
        report.skip(name, _("its plane/line datasets are not planes and lines"))
        return None
    rows = l.rows
    if p.source == l.source:  # same file read the same way: pair by row
        pi = {k: j for j, k in enumerate(p.kept)}
        li = {k: j for j, k in enumerate(l.kept)}
        common = sorted(set(pi) & set(li))
        ip = np.array([pi[k] for k in common], int)
        il = np.array([li[k] for k in common], int)
        lrow = common
    else:  # OS2 paired by position
        m = min(len(p.kept), len(l.kept))
        ip = il = np.arange(m)
        lrow = l.kept[:m]
        if len(p.kept) != len(l.kept):
            report.note(name, _("planes ({np}) and lines ({nl}) differ in number; paired by "
                                "position as OpenStereo 2 did").format(np=len(p.kept), nl=len(l.kept)))
    if not len(ip):
        report.skip(name, _("no row has both a valid plane and a valid line"))
        return None
    as_measured = "N"
    if not ds.get("sense", True):
        sense = ["U"] * len(ip)
        report.note(name, _("faults without sense of slip: unknown sense in 3.0 (plotted, excluded from P/T, "
                            "dihedra and inversions)"))
    else:
        col = None
        if "sensecolumn" in raw_ds and raw_ds.get("sensecolumncheck", True):
            col = int(_f(raw_ds.get("sensecolumn"), 0))
        elif "sensecolumncheck" not in raw_ds:
            kw = built_kwargs(built, ds)
            col = _sense_column(rows, lrow, kw, report, name)
        if col is None:
            sense = [as_measured] * len(ip)
            report.note(name, _("no sense-of-slip column: the slickenlines are taken as measured (hanging-wall "
                                "slip, i.e. normal faults), as OpenStereo 2 did"))
        else:
            sense = _sense_codes([rows[k][col] if col < len(rows[k]) else "" for k in lrow], report, name)
    if ds.get("invertsense"):
        sense = [_INVERT[_canon(x)] for x in sense]
        report.note(name, _("'invert sense' of OpenStereo 2 applied to the sense codes"))
    dd, dip = p.a[ip], p.b[ip]
    tr, pl = l.a[il], l.b[il]
    n_up = np.c_[np.sin(np.radians(dip)) * np.sin(np.radians(dd)), np.sin(np.radians(dip)) * np.cos(np.radians(dd)),
                 np.cos(np.radians(dip))]
    lv = np.c_[np.cos(np.radians(pl)) * np.sin(np.radians(tr)), np.cos(np.radians(pl)) * np.cos(np.radians(tr)),
               -np.sin(np.radians(pl))]
    misfit = np.degrees(np.arcsin(np.clip(np.abs(np.sum(n_up * lv, axis=1)), 0.0, 1.0)))
    keep = misfit <= 89.0
    if ds.get("filteranglecheck", True):
        lim = _f(ds.get("filterangle"), 20.0)
        keep &= np.abs(np.sum(n_up * lv, axis=1)) <= math.sin(math.radians(lim))
        if (~keep).any():
            report.note(name, _("{n} of {total} fault(s) with the slickenline more than {angle}° off the plane "
                                "excluded, as OpenStereo 2 did (its 'filter angle' option)").format(
                n=int((~keep).sum()), total=len(keep), angle=f"{lim:g}"))
    elif (~keep).any():
        report.note(name, _("{n} fault(s) with the slickenline perpendicular to the plane excluded").format(
            n=int((~keep).sum())))
    if not keep.any():
        report.skip(name, _("no fault left after excluding slickenlines off their planes"))
        return None
    idx = np.flatnonzero(keep)
    data = FaultSet(dd[idx], dip[idx], tr[idx], pl[idx], tuple(sense[i] for i in idx))
    item = project.add(name, data, {"imported_from": "OpenStereo 2"})
    fp = _layer(item, "fault_planes")
    if fp is not None:
        fp.visible = False  # OS2's fault item drew no planes (its plane dataset did)
    for kind, names, key in (("angelier", ("Slickenlines",), "slickenline_settings"),
                             ("slip_linear", ("Slip-Linear", "Slip"), "slip_settings")):
        lyr = _layer(item, kind)
        if lyr is None:
            continue
        lyr.visible = it.plot(*names)
        a = s.get(key, {})
        lyr.style.color = _color(a.get("arrowcolor"), lyr.style.color)
        lyr.style.width = float(_clamp(_f(a.get("lw"), lyr.style.width), 0.1, 5.0))
        if hasattr(lyr.style, "planes"):
            lyr.style.planes = False
    dh = _layer(item, "dihedra")
    if dh is not None:
        dh.visible = it.plot("Right Dihedra", "Dihedra")
        st = dh.style
        _levels(st, s.get("contour_check_settings", {}), s.get("contour_settings", {}), name, report,
                dh.visible, same_units=False)
        line = s.get("contour_line_settings", {})
        st.line_color = _color(line.get("colors"), st.line_color)
        st.line_width = float(_clamp(_f(line.get("linewidths"), st.line_width), 0.1, 5.0))
        st.colorbar = colorbar
        if dh.visible:
            report.note(name, _("right dihedra in 3.0 are in percent of compressional dihedra (0-100); OpenStereo 2 "
                                "plotted a centred count, so the colour scale differs"))
    ps = _layer(item, "paleostress")
    if ps is not None:
        ps.visible = it.plot("Michael")
        ps.style.method = "michael"
        chk = s.get("check_settings", {})
        for i in (1, 2, 3):
            setattr(ps.style, f"color{i}", _color(s.get(f"m{i}point_settings", {}).get("c"),
                                                  getattr(ps.style, f"color{i}")))
        if ps.visible and not all(chk.get(f"m{i}point", True) for i in (1, 2, 3)):
            report.note(name, _("OpenStereo 2 showed only some stress axes; 3.0 shows all three"))
    return item


def built_kwargs(built, ds):
    """Columns used by the plane and line of a fault (not candidates for the sense column)."""
    out = set()
    for key in ("plane_id", "line_id"):
        b = built.get(ds.get(key))
        if b is not None:
            out |= set(b.used_columns)
    return out


# ---------------------------------------------------------------- project
def _apply_view(project: Project, legacy: LegacyProject, report: Report):
    gs = legacy.settings
    g = gs.get("general_settings", {})
    chk = gs.get("check_settings", {})
    v = project.view
    v.projection = "equal-angle" if "angle" in str(g.get("projection", "")).lower() else "equal-area"
    v.hemisphere = "upper" if str(g.get("hemisphere", "Lower")).lower() == "upper" else "lower"
    v.grid = bool(chk.get("grid", False))
    v.grid_spacing = float(_clamp(_f(gs.get("projection_settings", {}).get("gcspacing"), 10.0), 2.0, 45.0))
    v.grid_color = _color(gs.get("GC_settings", {}).get("colors"), v.grid_color)
    v.cardinal = bool(chk.get("cardinal", True))
    fs = FONT_SCALE.get(str(g.get("fontsize", "")))
    if fs:
        v.font_size = float(_clamp(round(10 * fs * 2) / 2, 5.0, 20.0))
    if chk.get("rotate"):
        r = gs.get("rotation_settings", {})
        az, pl, rk = (math.radians(_f(r.get(k), 0.0)) for k in ("azim", "plng", "rake"))
        R1 = np.array([[math.cos(rk), 0, math.sin(rk)], [0, 1, 0], [-math.sin(rk), 0, math.cos(rk)]])
        R2 = np.array([[1, 0, 0], [0, math.cos(pl), math.sin(pl)], [0, -math.sin(pl), math.cos(pl)]])
        R3 = np.array([[math.cos(az), math.sin(az), 0], [-math.sin(az), math.cos(az), 0], [0, 0, 1]])
        v.rotation = (R3 @ R2 @ R1).tolist()  # OS2 projection_models: x=E, y=N, z=up; v_disp = R v
    meta = [f"{k}: {g[k]}" for k in ("title", "author", "description") if g.get(k)]
    if meta:
        report.note(_("Project"), _("title/author/description have no place in 3.0 projects — ") + " | ".join(meta))


def convert(legacy: LegacyProject, files: dict, report: Report | None = None) -> tuple[Project, Report]:
    """``files``: index of item in ``legacy.items`` -> (raw bytes, file name)
    of its data source; items with a path and no entry were not found.
    Single items and faults need no entry."""
    report = report or Report()
    report.project = legacy.path.name
    report.total = len(legacy.items) + len(legacy.problems)
    for item_name, msg in legacy.problems:
        report.skip(item_name, msg)
    project = Project()
    _apply_view(project, legacy, report)
    colorbar = bool(legacy.settings.get("check_settings", {}).get("colorbar", True))
    built: dict = {}
    rows_cache: dict = {}
    order: list = []  # (legacy index, DatasetItem) to restore OS2's order (faults are built last)
    faults = []
    hidden = 0
    for idx, it in enumerate(legacy.items):
        name = it.display_name
        item = None
        try:
            if it.data_type == "fault_data":
                faults.append((idx, it))
                continue
            if it.data_type in SINGLE_TYPES:
                item = _single(project, it, report)
            elif it.data_type in DATA_TYPES:
                f = files.get(idx)
                if f is None:
                    report.skip(name, _("data file not found ({path})").format(path=it.path) if it.path
                                else _("no data file"))
                    continue
                raw, fname = f
                notes: list = []
                key = (fname, raw, repr(sorted((k, str(v)) for k, v in it.kwargs.items()
                                               if k in ("worksheet", "header_row", "skip_rows", "comment_marker",
                                                        "dialect_data", "encoding", "is_geoeas", "geoeas_offset"))))
                if key not in rows_cache:
                    rows_cache[key] = (read_rows(raw, fname, it.kwargs, notes), notes)
                rows, notes = rows_cache[key]
                for n in notes:
                    report.note(name, n)
                if not rows:
                    report.skip(name, _("{file}: no data rows").format(file=fname))
                    continue
                data, kept = _vector_dataset(it, rows, report)
                if data is None:
                    report.skip(name, _("{file}: none of its {n} row(s) could be read").format(file=fname, n=len(rows)))
                    continue
                item = project.add(name, data, {"path": str(it.path), "file": fname,
                                                "imported_from": legacy.path.name})
                if data.kind == "small_circles":
                    _apply_small_circle_style(item, it, report)
                elif data.kind == "azimuths":
                    _apply_rose(item, it, report)
                else:
                    _apply_vector_styles(item, it, report, colorbar)
                    kw = it.kwargs
                    used = {kw.get("strike_column", 0) or kw.get("dipdir_column", 0) or 0, kw.get("dip_column", 1)}
                    if kw.get("rake"):
                        used.add(kw.get("obliquity_column", 2))
                    b = Built(data.kind, data.dipdir if data.kind == "planes" else data.trend,
                              data.dip if data.kind == "planes" else data.plunge, list(kept), rows,
                              (fname, hash(raw), key[2]), used)
                    built[it.id] = b
            else:
                report.skip(name, _("unknown OpenStereo 2 item type {type!r}").format(type=it.data_type))
                continue
        except ValueError as exc:
            report.skip(name, str(exc))
            if item is not None:
                project.items.remove(item)
            continue
        order.append((idx, item))
    for idx, it in faults:
        try:
            item = _fault(project, it, built, report, colorbar)
        except ValueError as exc:
            report.skip(it.display_name, str(exc))
            continue
        if item is not None:
            order.append((idx, item))
    order.sort(key=lambda x: x[0])
    project.items[:] = [item for _key, item in order]
    for idx, item in order:
        it = legacy.items[idx]
        item.visible = it.checked
        hidden += not it.checked
        report.imported.append(it.display_name)
    if legacy.n_groups:
        report.note(_("Project"), _("{n} group(s): 3.0 has no groups, so their items are listed as "
                                    "'group / item' (hidden if the group was unchecked)").format(n=legacy.n_groups))
    if hidden:
        report.note(_("Project"), _("{n} item(s) were unchecked in OpenStereo 2 and are hidden here").format(n=hidden))
    return project, report
