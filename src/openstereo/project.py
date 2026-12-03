"""Project model: datasets, their plot layers and view settings.

This module has no GUI dependency. A project is a list of
:class:`DatasetItem` objects; each item holds an immutable dataset from
:mod:`openstereo.core.datasets` and an ordered list of :class:`Layer` objects
(poles, great circles, contours, ...). Every layer carries a *style*
dataclass. Style fields declare UI metadata (label, widget kind, range), so
the property editor in the GUI is generated automatically: adding a new
option means adding one field here.

All default values of analysis parameters live in this file (the
"configuration"), never inside the numerical functions of ``core``.
"""
from __future__ import annotations

import itertools
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import ClassVar

import numpy as np

from . import registry as R
from .i18n import N_, _
from .core.datasets import AzimuthSet, FaultSet, LineSet, PlaneSet, SmallCircleSet

FILE_VERSION = 1


def opt(default, label, widget, **meta):
    """Dataclass field with UI metadata."""
    return field(default=default, metadata={"label": label, "widget": widget, **meta})


# labels of choices are marked with N_() and translated by the property panel
MARKERS = {"o": N_("circle"), "s": N_("square"), "^": N_("triangle up"), "v": N_("triangle down"),
           "D": N_("diamond"), "+": N_("plus"), "x": N_("cross"), "*": N_("star"), ".": N_("dot"),
           "h": N_("hexagon")}
LINESTYLES = {"-": N_("solid"), "--": N_("dashed"), ":": N_("dotted"), "-.": N_("dash-dot")}
CMAPS = ["viridis", "magma", "inferno", "plasma", "cividis", "Greys", "Blues", "Reds",
         "YlOrRd", "turbo", "RdBu_r", "coolwarm", "jet"]

GRID_DETAIL = {"crude": 500, "low": 1000, "medium": 2000, "high": 4000, "very high": 8000}
def grid_warning(res, n: float, grid: str) -> str | None:
    """Text warning that the density grid is coarser than the kernel (narrow
    peaks underestimated), naming the grid detail that would do; None if the
    grid is fine enough. ``res``: core.density.DensityResult, ``n``: number of
    data, ``grid``: key of GRID_DETAIL."""
    from .core.density import grid_spacing_deg, kernel_scale_deg, nodes_for_scale
    scale = kernel_scale_deg(res.method, res.params, n)
    spacing = grid_spacing_deg(GRID_DETAIL[grid])
    if spacing <= scale:
        return None
    need = nodes_for_scale(scale)
    better = next((g for g, nn in GRID_DETAIL.items() if nn >= need), None)
    advice = (_('use grid detail "{grid}"').format(grid=_(GRID_LABELS[better])) if better
              else _("even the finest grid is coarser: use a wider kernel"))
    return _("grid ({spacing}°) coarser than the kernel ({scale}°): narrow peaks underestimated; {advice}").format(
        spacing=f"{spacing:.1f}", scale=f"{scale:.1f}", advice=advice)


GRID_LABELS = {"crude": N_("crude"), "low": N_("low"), "medium": N_("medium"), "high": N_("high"),
               "very high": N_("very high")}

# Data > Intersections: pairs closer than this to parallel are skipped (deg);
# more pairs than the limit are refused (memory: ~100 bytes per pair).
INTERSECTION_MIN_ANGLE = 5.0
INTERSECTION_MAX_PAIRS = 5_000_000
# Data > Automatic sets: largest number of sets the suggestion tries; Terzaghi
# weights only for datasets whose selection vectors are poles of planes, capped
# (10: planes up to 84.3 deg from the sampling line); fuzzy k-means exponent and
# the largest membership below which a measurement is left "ambiguous"
AUTO_SETS_MAX_K = 8
TERZAGHI_KINDS = ("planes", "faults")
TERZAGHI_MAX_WEIGHT = 10.0
FUZZY_EXPONENT = 2.0
FUZZY_MIN_MEMBERSHIP = 0.5
# stereonet tool 'Intersect great circles': a click picks the great circle
# closest to it within this angle (deg)
INTERSECT_PICK_TOLERANCE = 3.0


# ------------------------------------------------------------------ styles
@dataclass
class PointStyle:
    DATASET_COLOR: ClassVar[tuple] = ("color",)  # fields that follow the dataset colour
    marker: str = opt("o", "Marker", "choice", choices=MARKERS)
    size: float = opt(4.0, "Size", "float", min=0.5, max=30.0, step=0.5)
    color: str = opt("#1f4e79", "Fill colour", "color")
    edgecolor: str = opt("#000000", "Edge colour", "color")
    edgewidth: float = opt(0.3, "Edge width", "float", min=0.0, max=5.0, step=0.1)
    alpha: float = opt(1.0, "Opacity", "float", min=0.05, max=1.0, step=0.05)


@dataclass
class LineStyle:
    DATASET_COLOR: ClassVar[tuple] = ("color",)  # fields that follow the dataset colour
    color: str = opt("#404040", "Colour", "color")
    width: float = opt(0.7, "Width", "float", min=0.1, max=10.0, step=0.1)
    linestyle: str = opt("-", "Line style", "choice", choices=LINESTYLES)
    alpha: float = opt(1.0, "Opacity", "float", min=0.05, max=1.0, step=0.05)


@dataclass
class ContourStyle:
    method: str = opt("fisher", "Counting method", "choice", choices={
        "fisher": "Fisher kernel", "cosine": "Cosine sums", "cone_area": "Counting cone (% area)",
        "cone_angle": "Counting cone (angle)", "kamb": "Kamb (sigma)",
        "dips_fisher": "Fisher, DIPS (Diederichs 1990; uses cone area)"})
    k_rule: str = opt("fixed", "Fisher k", "choice", choices={
        "fixed": "fixed value (below)", "diggle_fisher": "automatic: Diggle & Fisher (1985)",
        "robin_jowett": "automatic: Robin & Jowett (1986), 2(1 + n/σ²)"})
    k: float = opt(100.0, "Fisher k (fixed)", "float", min=1.0, max=1000.0, step=5.0)
    exponent: float = opt(20.0, "Cosine exponent", "float", min=1.0, max=500.0, step=1.0)
    area_percent: float = opt(1.0, "Cone area (%) (counting cone, DIPS)", "float", min=0.1, max=20.0, step=0.1)
    angle_deg: float = opt(10.0, "Cone angle (deg)", "float", min=1.0, max=45.0, step=0.5)
    sigma: float = opt(3.0, "Kamb sigma (Kamb, Robin & Jowett)", "float", min=1.0, max=10.0, step=0.5)
    grid: str = opt("medium", "Grid detail", "choice", choices=GRID_LABELS)
    levels: str = opt("zero-max", "Levels", "choice", choices={
        "zero-max": "zero to maximum", "min-max": "minimum to maximum", "custom": "custom list"})
    n_levels: int = opt(8, "Number of levels", "int", min=2, max=30)
    custom_levels: str = opt("1, 2, 4, 8, 16", "Custom levels", "text")
    filled: bool = opt(True, "Filled", "bool")
    cmap: str = opt("Blues", "Colour map", "choice", choices={c: c for c in CMAPS})
    lines: bool = opt(True, "Contour lines", "bool")
    line_color: str = opt("#202020", "Line colour", "color")
    line_width: float = opt(0.5, "Line width", "float", min=0.1, max=5.0, step=0.1)
    colorbar: bool = opt(True, "Colour bar", "bool")
    show_max: bool = opt(False, "Mark maximum", "bool")

    def density_kwargs(self) -> dict:
        return {
            "fisher": ({"k": self.k} if self.k_rule == "fixed" else
                       {"k": self.k_rule, "sigma": self.sigma} if self.k_rule == "robin_jowett" else
                       {"k": self.k_rule}),
            "cosine": {"exponent": self.exponent},
            "cone_area": {"area_percent": self.area_percent},
            "dips_fisher": {"area_percent": self.area_percent},
            "cone_angle": {"angle_deg": self.angle_deg},
            "kamb": {"sigma": self.sigma},
        }[self.method]


@dataclass
class DihedraStyle:
    method: str = opt("angelier_mechler", "Method", "choice", choices={
        "angelier_mechler": "Angelier & Mechler (1977) counting",
        "lisle": "Lisle (1988) right trihedra",
        "delvaux": "Delvaux & Sperner (2003) improved (Win-Tensor)",
        "continuous": "Continuous (OpenStereo 2), axes exact"})
    reject: str = opt("none", "Reject incompatible faults (Delvaux)", "choice", choices={
        "none": "no", "2": "CD > mean + 2 s.d.", "1": "CD > mean + 1 s.d."})
    field_threshold: float = opt(100.0, "σ1/σ3 field threshold % (Lisle)", "float", min=51.0, max=100.0, step=1.0)
    show_axes: bool = opt(True, "Show σ1/σ2/σ3 (Delvaux, Lisle, continuous)", "bool")
    show_fields: bool = opt(True, "Show σ1/σ3 regions (Delvaux, Lisle)", "bool")
    display: str = opt("contours", "Display", "choice", choices={
        "contours": "contours", "dots": "graduated dots (as Win-Tensor)"})
    dot_size: float = opt(9.0, "Dot size (100 %)", "float", min=2.0, max=30.0, step=0.5)
    dot_color: str = opt("#1f3fbf", "Dot colour", "color")
    shmax: bool = opt(True, "SHmax / SHmin arrows (Delvaux)", "bool")
    stress_symbol: bool = opt(False, "Horizontal stress symbol (Delvaux)", "bool")
    grid: str = opt("medium", "Grid detail", "choice", choices=GRID_LABELS)
    levels: str = opt("custom", "Levels", "choice", choices={
        "zero-max": "zero to maximum", "min-max": "minimum to maximum", "custom": "custom list"})
    n_levels: int = opt(5, "Number of levels", "int", min=2, max=30)
    custom_levels: str = opt("0, 20, 40, 60, 80, 100", "Custom levels (%)", "text")
    filled: bool = opt(True, "Filled", "bool")
    cmap: str = opt("Greys", "Colour map", "choice", choices={c: c for c in CMAPS})
    lines: bool = opt(True, "Contour lines", "bool")
    line_color: str = opt("#202020", "Line colour", "color")
    line_width: float = opt(0.5, "Line width", "float", min=0.1, max=5.0, step=0.1)
    colorbar: bool = opt(True, "Colour bar", "bool")
    show_max: bool = opt(True, "Mark maximum", "bool")

    def analysis_kwargs(self) -> dict:
        if self.method == "delvaux":
            return {"reject_k": None if self.reject == "none" else float(self.reject)}
        if self.method == "lisle":
            return {"field_threshold": self.field_threshold}
        return {}


@dataclass
class EigenStyle:
    marker: str = opt("s", "Marker", "choice", choices=MARKERS)
    size: float = opt(8.0, "Size", "float", min=1.0, max=30.0, step=0.5)
    color1: str = opt("#d62728", "Colour V1", "color")
    color2: str = opt("#2ca02c", "Colour V2", "color")
    color3: str = opt("#1f77b4", "Colour V3", "color")
    pole_v1: bool = opt(True, "V1 as a point", "bool")
    pole_v2: bool = opt(True, "V2 as a point", "bool")
    pole_v3: bool = opt(True, "V3 as a point", "bool")
    plane_v1: bool = opt(False, "Plane normal to V1", "bool")
    plane_v2: bool = opt(False, "Plane normal to V2", "bool")
    plane_v3: bool = opt(False, "Plane normal to V3 (best-fit girdle)", "bool")
    plane_width: float = opt(1.2, "Plane line width", "float", min=0.2, max=6.0, step=0.1)
    plane_linestyle: str = opt("--", "Plane line style", "choice", choices=LINESTYLES)
    labels: bool = opt(True, "Labels", "bool")

    def shown(self, what: str) -> list[int]:
        """Indices (0-2) of the eigenvectors drawn as points ("pole") or planes ("plane")."""
        return [i for i in range(3) if getattr(self, f"{what}_v{i + 1}")]

    @property
    def colors(self) -> tuple[str, str, str]:
        return self.color1, self.color2, self.color3


@dataclass
class FisherStyle:
    confidence: float = opt(0.95, "Confidence level", "float", min=0.5, max=0.999, step=0.01)
    marker: str = opt("*", "Marker", "choice", choices=MARKERS)
    size: float = opt(12.0, "Size", "float", min=1.0, max=30.0, step=0.5)
    color: str = opt("#d62728", "Colour", "color")
    cone: bool = opt(True, "Confidence cone", "bool")
    cone_color: str = opt("#d62728", "Cone colour", "color")
    cone_width: float = opt(1.0, "Cone width", "float", min=0.1, max=5.0, step=0.1)


@dataclass
class RoseStyle:
    DATASET_COLOR: ClassVar[tuple] = ("facecolor", "edgecolor")  # fields that follow the dataset colour
    quantity: str = opt("auto", "Azimuth of", "choice", choices={
        "auto": "automatic", "strike": "strike (planes)", "dipdir": "dip direction (planes)",
        "trend": "trend (lines)"})
    bin_width: float = opt(10.0, "Bin width (deg)", "choice_float",
                           choices={v: f"{v:g}" for v in (1, 2, 2.5, 3, 4, 5, 6, 7.5, 9, 10, 12, 15, 18, 20, 22.5, 30, 45)})
    offset: float = opt(0.0, "Bin offset (deg)", "float", min=0.0, max=45.0, step=0.5)
    axial: str = opt("auto", "Symmetry", "choice", choices={
        "auto": "automatic", "axial": "axial (bidirectional)", "vector": "vector (unidirectional)"})
    weight: str = opt("count", "Petal value", "choice", choices={
        "count": "number of measurements", "length": "total length (azimuth/length data)"})
    half: str = opt("full", "Plot", "choice", choices={
        "full": "full rose", "upper": "upper half (N)", "lower": "lower half (S)",
        "right": "right half (E)", "left": "left half (W)"})
    scale: str = opt("area", "Petal scale", "choice", choices={"area": "equal area (sqrt)", "linear": "linear"})
    facecolor: str = opt("#9ecae1", "Fill colour", "color")
    edgecolor: str = opt("#08306b", "Edge colour", "color")
    alpha: float = opt(0.85, "Opacity", "float", min=0.05, max=1.0, step=0.05)
    show_mean: bool = opt(True, "Mean direction", "bool")
    dip_quadrant: bool = opt(False, "Dip / plunge quadrant diagram", "bool")


@dataclass
class FabricStyle:
    DATASET_COLOR: ClassVar[tuple] = ("color",)  # fields that follow the dataset colour
    marker: str = opt("o", "Marker", "choice", choices=MARKERS)
    size: float = opt(7.0, "Size", "float", min=1.0, max=30.0, step=0.5)
    color: str = opt("#1f4e79", "Colour", "color")
    label: bool = opt(True, "Label", "bool")


@dataclass
class SmallCircleStyle:
    DATASET_COLOR: ClassVar[tuple] = ("color",)  # fields that follow the dataset colour
    color: str = opt("#7f2704", "Colour", "color")
    width: float = opt(1.0, "Width", "float", min=0.1, max=10.0, step=0.1)
    linestyle: str = opt("-", "Line style", "choice", choices=LINESTYLES)
    axes: bool = opt(True, "Plot axes", "bool")
    axis_marker: str = opt("+", "Axis marker", "choice", choices=MARKERS)
    axis_size: float = opt(8.0, "Axis size", "float", min=1.0, max=30.0, step=0.5)


@dataclass
class ArrowStyle:
    DATASET_COLOR: ClassVar[tuple] = ("color",)  # fields that follow the dataset colour
    color: str = opt("#000000", "Colour", "color")
    length: float = opt(0.08, "Arrow length", "float", min=0.01, max=0.3, step=0.01)
    width: float = opt(0.8, "Line width", "float", min=0.1, max=5.0, step=0.1)
    planes: bool = opt(True, "Also plot great circles / poles", "bool")
    unknown_marker: str = opt("o", "Marker (unknown sense)", "choice", choices=MARKERS)


@dataclass
class PTStyle:
    p_marker: str = opt("o", "P marker", "choice", choices=MARKERS)
    p_color: str = opt("#ffffff", "P colour", "color")
    t_marker: str = opt("o", "T marker", "choice", choices=MARKERS)
    t_color: str = opt("#000000", "T colour", "color")
    size: float = opt(5.0, "Size", "float", min=1.0, max=30.0, step=0.5)


@dataclass
class PaleostressStyle:
    # default Mostafa (a36 report): exact on noise-free synthetic data, where
    # Angelier (1990) is off by up to 8 deg because of its fixed lambda
    method: str = opt("mostafa", "Inversion method", "choice", choices={  # chronological
        "turner": "Turner (1953) PTN", "spang": "Spang (1972) NDA", "michael": "Michael (1984)",
        "angelier": "Angelier (1990) direct inversion", "fry": "Fry (1999)", "shan": "Shan et al. (2004)",
        "mostafa": "Mostafa (2005) iterative", "vavrycuk": "Vavryčuk (2014) joint inversion, focal mechanisms"})
    alpha_deg: float = opt(30.0, "Angle σ1 to fault plane (Spang, Turner)", "float", min=10.0, max=80.0, step=1.0)
    pt_weighting: str = opt("exact", "P/T construction (Spang, Turner)", "choice", choices={
        "exact": "exact angle", "sg2ps": "linear weights (as SG2PS)"})
    lam: float = opt(0.8660254037844386, "λ shear magnitude (Angelier, Mostafa)", "float",
                     min=0.05, max=1.0, step=0.01)
    max_iter: int = opt(100, "Max. iterations (Mostafa)", "int", min=1, max=10000)
    tol: float = opt(1e-6, "Convergence tolerance (Mostafa)", "float", min=1e-12, max=0.1, step=1e-6)
    friction: float = opt(0.6, "Friction μ (Vavryčuk)", "float", min=0.05, max=2.0, step=0.05)
    optimize_friction: bool = opt(False, "Search μ 0.2–1.2 for maximum instability (Vavryčuk)", "bool")
    plane_seed: int = opt(1, "Seed of the random first plane choice (Vavryčuk)", "int", min=0, max=2**31 - 1)
    size: float = opt(14.0, "Axis marker size", "float", min=2.0, max=40.0, step=1.0)
    color1: str = opt("#d62728", "σ1 colour", "color")
    color2: str = opt("#2ca02c", "σ2 colour", "color")
    color3: str = opt("#1f77b4", "σ3 colour", "color")
    labels: bool = opt(True, "Labels", "bool")
    shmax: bool = opt(True, "SHmax / SHmin arrows", "bool")
    resolved_shear: bool = opt(False, "Resolved shear direction on each fault", "bool")
    shear_color: str = opt("#d62728", "Resolved shear colour", "color")
    bootstrap: bool = opt(False, "Bootstrap uncertainty (σ axis clouds)", "bool")
    n_boot: int = opt(50, "Bootstrap replicates (≥ 200 for publication)", "int", min=20, max=20000)
    boot_seed: int = opt(1, "Bootstrap random seed", "int", min=0, max=2**31 - 1)
    confidence: float = opt(95.0, "Confidence level (%)", "float", min=50.0, max=99.9, step=0.5)
    cloud_size: float = opt(2.0, "Cloud point size", "float", min=0.5, max=10.0, step=0.5)
    stress_symbol: bool = opt(False, "Horizontal stress symbol", "bool")
    tendency: bool = opt(False, "Tendency map (planes by pole)", "bool")
    tendency_kind: str = opt("dilation", "Tendency", "choice", choices={
        "dilation": "dilation (Ferrill et al. 1999)", "slip": "slip (Morris et al. 1996)"})
    # effective sigma3/sigma1 of a crust at the frictional limit for mu = 0.6
    # (core.paleostress.frictional_limit_ratio(0.6) = 0.3205)
    sigma3_ratio: float = opt(0.32, "Slip tendency: effective σ3/σ1 (0.32 = frictional limit, μ 0.6)", "float",
                              min=0.01, max=0.99, step=0.01)
    slip_normalised: bool = opt(True, "Slip tendency normalised (Ts / Ts max)", "bool")
    tendency_cmap: str = opt("turbo", "Tendency colour map", "choice", choices={c: c for c in CMAPS})
    tendency_alpha: float = opt(0.85, "Tendency opacity", "float", min=0.05, max=1.0, step=0.05)
    tendency_levels: str = opt("zero-one", "Tendency levels", "choice", choices={
        "zero-one": "equal steps, 0 to 1", "min-max": "minimum to maximum of the map",
        "custom": "custom list"})
    tendency_n_levels: int = opt(10, "Tendency: number of intervals", "int", min=2, max=50)
    tendency_custom_levels: str = opt("0, 0.2, 0.4, 0.6, 0.8, 1", "Tendency: custom levels (0–1)", "text")
    tendency_filled: bool = opt(True, "Tendency: filled", "bool")
    tendency_lines: bool = opt(False, "Tendency: contour lines", "bool")
    tendency_line_color: str = opt("#202020", "Tendency: line colour", "color")
    tendency_line_width: float = opt(0.5, "Tendency: line width", "float", min=0.1, max=5.0, step=0.1)
    tendency_line_labels: bool = opt(False, "Tendency: label contour lines", "bool")
    tendency_poles: bool = opt(True, "Fault poles on the tendency map", "bool")
    colorbar: bool = opt(True, "Colour bar (tendency)", "bool")

    def bootstrap_kwargs(self) -> dict:
        return {"n_boot": self.n_boot, "seed": self.boot_seed, **self.inversion_kwargs()}

    def tendency_map(self, res):
        """(function of plane normals -> tendency, upper bound of its values,
        label) of the tendency map, for the inversion result ``res``."""
        from .core.paleostress import dilation_tendency, max_slip_tendency, slip_tendency
        if self.tendency_kind == "dilation":
            return (lambda n: dilation_tendency(res, n)), 1.0, _("Dilation tendency Td")
        if self.tendency_kind == "slip":
            r, norm = self.sigma3_ratio, self.slip_normalised
            ts_max = max_slip_tendency(r)
            label = (_("Slip tendency Ts / Ts max (σ3/σ1 = {r}, Ts max = {max})") if norm
                     else _("Slip tendency Ts (σ3/σ1 = {r}, max {max})")).format(r=f"{r:g}", max=f"{ts_max:.2f}")
            return (lambda n: slip_tendency(res, n, r, norm)), (1.0 if norm else ts_max), label
        raise ValueError(f"unknown tendency {self.tendency_kind!r}")

    def inversion_kwargs(self) -> dict:
        m = self.method
        if m in ("spang", "turner"):
            return {"alpha_deg": self.alpha_deg, "pt_weighting": self.pt_weighting}
        if m == "angelier":
            return {"lam": self.lam}
        if m == "mostafa":
            return {"lam": self.lam, "max_iter": self.max_iter, "tol": self.tol}
        if m == "vavrycuk":
            return {"friction": self.friction, "optimize_friction": self.optimize_friction,
                    "plane_seed": self.plane_seed, "max_iter": self.max_iter}
        return {}


@dataclass
class TraverseSettings:
    """Sampling traverse of a dataset, for the Terzaghi (1965) weighting."""
    kind: str = opt("none", "Traverse", "choice", choices={
        "none": "none", "linear": "linear (scanline, borehole)", "planar": "planar (outcrop / wall mapping)"})
    trend: float = opt(0.0, "Linear: trend", "float", min=0.0, max=360.0, step=1.0)
    plunge: float = opt(0.0, "Linear: plunge", "float", min=-90.0, max=90.0, step=1.0)
    dipdir: float = opt(0.0, "Planar: dip direction", "float", min=0.0, max=360.0, step=1.0)
    dip: float = opt(90.0, "Planar: dip", "float", min=0.0, max=90.0, step=1.0)
    min_angle: float = opt(15.0, "Minimum bias angle (°)", "float", min=1.0, max=89.9, step=0.5)
    apply: bool = opt(False, "Apply Terzaghi weighting (contours, rose, set means)", "bool")


@dataclass
class SetWindowStyle:
    """One set window (Dips-like 'curved set window'); several windows may share a set name."""
    set_name: str = opt("Set 1", "Set name (windows with the same name form one set)", "text")
    trend1: float = opt(60.0, "Corner 1 trend", "float", min=0.0, max=360.0, step=1.0)
    plunge1: float = opt(50.0, "Corner 1 plunge (< 0: past the primitive)", "float", min=-89.0, max=90.0, step=1.0)
    trend2: float = opt(100.0, "Corner 2 trend", "float", min=0.0, max=360.0, step=1.0)
    plunge2: float = opt(30.0, "Corner 2 plunge (< 0: past the primitive)", "float", min=-89.0, max=90.0, step=1.0)
    long_arc: bool = opt(False, "Longer trend arc (> 180°; equal trends: whole ring)", "bool")
    color: str = opt("#1f77b4", "Set colour", "color")
    window: bool = opt(True, "Window outline", "bool")
    window_width: float = opt(1.5, "Outline width", "float", min=0.1, max=6.0, step=0.1)
    members: bool = opt(True, "Colour the set members", "bool")
    member_size: float = opt(6.0, "Member marker size", "float", min=1.0, max=30.0, step=0.5)
    mean: bool = opt(True, "Mean pole / line", "bool")
    mean_plane: bool = opt(True, "Mean plane (planes)", "bool")
    confidence: float = opt(0.95, "Confidence level (Fisher cone)", "float", min=0.5, max=0.999, step=0.01)
    cone: bool = opt(True, "Fisher confidence cone", "bool")
    variability: bool = opt(False, "Variability cone (θ63 = 81°/√K)", "bool")

    def window_def(self):
        from .core.sets import SetWindow
        return SetWindow(self.set_name.strip() or "Set", self.trend1, self.plunge1, self.trend2, self.plunge2,
                         self.long_arc)


# ------------------------------------------------------------------ layer registry
# The base layer kinds. Plugins add theirs with PluginAPI.layer_type; all of
# them live in registry.LAYER_TYPES (LAYER_KINDS is the same dictionary).
LAYER_KINDS = R.LAYER_TYPES
STYLE_TYPES = R.STYLE_TYPES
DEFAULT_LAYERS = R.DEFAULT_LAYERS

# short legend texts where the label is long or has a parenthesis (S31)
_LEGENDS = {"angelier": N_("Angelier plot"), "slip_linear": N_("Hoeppner plot")}

for _kind, _label, _style, _target, _z in (
    ("poles", N_("Poles"), PointStyle, "stereonet", 300),
    ("points", N_("Lines"), PointStyle, "stereonet", 300),
    ("great_circles", N_("Great circles"), LineStyle, "stereonet", 200),
    ("contours", N_("Density contours"), ContourStyle, "stereonet", 100),
    ("eigen", N_("Eigenvectors"), EigenStyle, "stereonet", 400),
    ("fisher", N_("Fisher mean"), FisherStyle, "stereonet", 400),
    ("small_circles", N_("Small circles"), SmallCircleStyle, "stereonet", 200),
    ("fault_planes", N_("Fault planes"), LineStyle, "stereonet", 200),
    ("fault_poles", N_("Fault poles"), PointStyle, "stereonet", 300),
    ("slickenlines", N_("Slickenlines"), PointStyle, "stereonet", 300),
    ("angelier", N_("Angelier plot (arrows)"), ArrowStyle, "stereonet", 300),
    ("slip_linear", N_("Slip-linear plot (Hoeppner)"), ArrowStyle, "stereonet", 300),
    ("pt_axes", N_("P/T axes"), PTStyle, "stereonet", 350),
    ("dihedra", N_("Right dihedra"), DihedraStyle, "stereonet", 100),
    ("paleostress", N_("Paleostress inversion"), PaleostressStyle, "stereonet", 400),
    ("set_window", N_("Set window"), SetWindowStyle, "stereonet", 450),
    ("rose", N_("Rose diagram"), RoseStyle, "rose", 300),
    ("fabric", N_("Fabric diagrams"), FabricStyle, "fabric", 300),
):
    R.register_layer_type(R.LayerType(_kind, _label, _style, _target, _z, legend=_LEGENDS.get(_kind)))

DEFAULT_LAYERS.update({
    "planes": [("poles", True), ("great_circles", False), ("contours", False), ("eigen", False),
               ("fisher", False), ("rose", True), ("fabric", True)],
    "lines": [("points", True), ("contours", False), ("eigen", False), ("fisher", False),
              ("rose", True), ("fabric", True)],
    "azimuths": [("rose", True)],
    "small_circles": [("small_circles", True)],
    "faults": [("fault_planes", True), ("fault_poles", False), ("slickenlines", False), ("angelier", True),
               ("slip_linear", False), ("pt_axes", False), ("dihedra", False), ("paleostress", False),
               ("rose", False)],
})

TARGET_LABELS = {"rose": N_("rose diagram"), "fabric": N_("fabric diagrams")}  # plugins: panel title

PALETTE = ["#1f4e79", "#b2182b", "#1b7837", "#762a83", "#e08214", "#01665e", "#8c510a", "#4d4d4d"]


@dataclass(eq=False)  # identity semantics: two identical-looking layers are distinct
class Layer:
    kind: str
    style: object
    visible: bool = True

    @property
    def type(self) -> R.LayerType:
        return R.layer_type(self.kind)

    @property
    def label(self) -> str:
        return self.type.label

    @property
    def legend_label(self) -> str:
        """Short text naming the layer in plot legends (S31)."""
        t = self.type
        return _(t.legend) if t.legend is not None else _(t.label).lower()

    @property
    def display_label(self) -> str:
        """Label shown in the layer tree and the property panel (translated)."""
        t = self.type
        if t.display_label is not None:
            return t.display_label(self)
        if self.kind == "paleostress":
            from .core.paleostress import METHODS
            return _("Paleostress — {method}").format(method=_(METHODS[self.style.method]))
        if self.kind == "set_window":
            st = self.style
            label = _("Set window — {name} ({t1:.0f}/{p1:.0f} to {t2:.0f}/{p2:.0f})").format(
                name=st.set_name, t1=st.trend1, p1=st.plunge1, t2=st.trend2, p2=st.plunge2)
            return label + (" " + _("(longer arc)") if st.long_arc else "")
        if self.kind == "dihedra" and self.style.method != "angelier_mechler":
            from .core.dihedra import METHODS as DM
            return f"{_(self.label)} — {_(DM[self.style.method])}"
        return _(self.label)

    @property
    def target(self) -> str:
        return self.type.target

    @property
    def target_suffix(self) -> str:
        """'' for stereonet layers, else '  [plot]' (translated) for the layer tree."""
        t = self.target
        if t == "stereonet":
            return ""
        label = TARGET_LABELS.get(t) or (R.PANELS[t].title if t in R.PANELS else t)
        return f"  [{_(label)}]"

    def to_dict(self) -> dict:
        return {"kind": self.kind, "visible": self.visible,
                "style_type": type(self.style).__name__, "style": asdict(self.style)}

    @classmethod
    def from_dict(cls, d: dict) -> "Layer":
        """Raises KeyError for a layer kind or style that no loaded plugin provides."""
        if d["kind"] == "stress":  # projects from versions up to 3.0.0a12: Michael inversion layer
            old = d["style"]
            style = PaleostressStyle(method="michael", size=old.get("size", 14.0),
                                     color1=old.get("color1", "#d62728"), color2=old.get("color2", "#2ca02c"),
                                     color3=old.get("color3", "#1f77b4"), labels=old.get("labels", True))
            return cls("paleostress", style, d["visible"])
        R.layer_type(d["kind"])
        try:
            style_cls = STYLE_TYPES[d["style_type"]]
        except KeyError:
            raise KeyError(f"unknown layer style {d['style_type']!r}") from None
        known = {f.name for f in fields(style_cls)}
        values = dict(d["style"])
        if style_cls is EigenStyle and "girdle" in values:  # up to 3.0.0a38: girdle = plane normal to V3
            values.setdefault("plane_v3", bool(values["girdle"]))
        style = style_cls(**{k: v for k, v in values.items() if k in known})
        return cls(d["kind"], style, d["visible"])


_ids = itertools.count(1)


@dataclass(eq=False)  # identity semantics
class DatasetItem:
    name: str
    data: object  # a dataset of a registered type (registry.DATASET_TYPES)
    layers: list[Layer]
    visible: bool = True
    source: dict = field(default_factory=dict)
    uid: int = field(default_factory=lambda: next(_ids))
    set_overlap: str = "last"  # policy for overlapping set windows (core.sets.OVERLAP)
    traverse: TraverseSettings = field(default_factory=TraverseSettings)
    # layers saved by a plugin that is not loaded now: kept as read, written back on save
    unavailable_layers: list = field(default_factory=list)

    def terzaghi_weights(self, force: bool = False) -> np.ndarray | None:
        """Terzaghi weights of the measurements, or None when the weighting is
        off (``force``: compute them whenever a traverse is defined)."""
        tv = self.traverse
        if tv.kind == "none" or not (tv.apply or force):
            return None
        if self.kind not in ("planes", "faults"):
            raise ValueError("Terzaghi weighting is defined for planar features only (planes, faults)")
        from .core.terzaghi import terzaghi_weights, traverse_vector
        axis = traverse_vector(tv.kind, tv.trend, tv.plunge, tv.dipdir, tv.dip)
        return terzaghi_weights(self.selection_vectors(), tv.kind, axis, tv.min_angle)

    @property
    def kind(self) -> str:
        return self.data.kind

    @property
    def data_type(self) -> R.DatasetType:
        return R.dataset_type(self.data)

    def set_windows(self) -> list:
        return [lyr.style.window_def() for lyr in self.layers if lyr.kind == "set_window"]

    def set_membership(self) -> dict:
        """{set name: boolean mask over the measurements} from the set-window layers
        (in layer order; hidden windows count too: visibility is only display)."""
        from .core.sets import membership
        v = self.selection_vectors()
        windows = self.set_windows()
        if v is None or not windows:
            return {}
        return membership(v, windows, self.set_overlap)

    def set_statistics(self, confidence: float) -> list:
        """[(set name, row indices, FisherStats or None, weighted FisherStats or None)]:
        Fisher (1953) statistics of each set, and - when the Terzaghi weighting
        is on - the weighted statistics (Diederichs 1990, eqs. 3.6-3.7: weights
        normalised to sum N; DIPS shows weighted and unweighted means together)."""
        from .core.stats import fisher_stats
        v = self.selection_vectors()
        tw = self.terzaghi_weights()
        out = []
        for name, mask in self.set_membership().items():
            idx = np.flatnonzero(mask)
            f = fisher_stats(v[idx], confidence) if len(idx) >= 2 else None
            fw = fisher_stats(v[idx], confidence, weights=tw[idx]) if (tw is not None and len(idx) >= 2) else None
            out.append((name, idx, f, fw))
        return out

    def set_colors(self) -> dict:
        out = {}
        for lyr in self.layers:
            if lyr.kind == "set_window":
                out.setdefault(lyr.style.window_def().name, lyr.style.color)
        return out

    def layer(self, kind: str) -> Layer | None:
        for lyr in self.layers:
            if lyr.kind == kind:
                return lyr
        return None

    def plot_xy(self, view, index=None):
        """Stereonet coordinates of the selectable rows (as drawn)."""
        t = self.data_type
        if t.plot_xy is not None:
            return t.plot_xy(self.data, view, index)
        v = self.selection_vectors()
        return view.project_axes(v if index is None else v[index])

    def selection_vectors(self) -> np.ndarray | None:
        """Vectors used for interactive selection on the stereonet."""
        t = self.data_type
        return None if t.selection_vectors is None else t.selection_vectors(self.data)


def default_layers(kind: str, n: int, color: str) -> list[Layer]:
    layers = []
    for lk, vis in DEFAULT_LAYERS.get(kind, []):
        style = LAYER_KINDS[lk].style()
        if isinstance(style, (PointStyle, FabricStyle)):
            style.color = color
        elif isinstance(style, RoseStyle):
            style.facecolor = color
            style.edgecolor = color
            style.alpha = 0.55
        elif isinstance(style, LineStyle):
            if lk == "great_circles":
                style.color = color
                style.alpha = 0.6
        elif getattr(type(style), "_os_plugin", R.BASE) != R.BASE:
            for name in getattr(style, "DATASET_COLOR", ()):  # plugin styles that follow the dataset colour
                setattr(style, name, color)
        layers.append(Layer(lk, style, vis))
    return layers


def apply_color(item: DatasetItem, color: str) -> None:
    """Use one colour for every layer of a dataset (points, lines, rose,
    fabric, arrows: the styles that declare DATASET_COLOR). Analysis layers
    with semantic colours (eigenvectors, stress axes, density
    colour maps) are left unchanged."""
    for lyr in item.layers:
        for name in getattr(lyr.style, "DATASET_COLOR", ()):
            setattr(lyr.style, name, color)


def dataset_color(item: DatasetItem) -> str:
    for lyr in item.layers:
        names = getattr(lyr.style, "DATASET_COLOR", ())
        if names:
            return getattr(lyr.style, names[0])
    return "#000000"


@dataclass
class ViewSettings:
    projection: str = opt("equal-area", "Projection", "choice",
                          choices={"equal-area": "Equal-area (Schmidt)", "equal-angle": "Equal-angle (Wulff)"})
    hemisphere: str = opt("lower", "Hemisphere", "choice", choices={"lower": "Lower", "upper": "Upper"})
    grid: bool = opt(False, "Net grid", "bool")
    grid_spacing: float = opt(10.0, "Grid spacing (deg)", "float", min=2.0, max=45.0, step=1.0)
    grid_color: str = opt("#c8c8c8", "Grid colour", "color")
    center_cross: bool = opt(True, "Centre cross", "bool")
    ticks: bool = opt(True, "10° tick marks", "bool")
    cardinal_ticks: bool = opt(True, "Cardinal tick marks (N, E, S, W)", "bool")
    cardinal: bool = opt(True, "Cardinal points", "bool")
    legend: bool = opt(True, "Legend", "bool")
    font_size: float = opt(9.0, "Font size", "float", min=5.0, max=20.0, step=0.5)
    rotation: list = field(default_factory=lambda: np.eye(3).tolist(), metadata={"widget": None})


@dataclass
class View3DSettings:
    hemisphere: str = opt("lower", "Hemisphere", "choice",
                          choices={"lower": "Lower", "upper": "Upper", "both": "Whole sphere"})
    sphere_alpha: float = opt(0.12, "Sphere opacity", "float", min=0.0, max=1.0, step=0.05)
    sphere_color: str = opt("#9ecae1", "Sphere colour", "color")
    net: bool = opt(True, "Net lines on the sphere", "bool")
    net_spacing: float = opt(30.0, "Net spacing (deg)", "float", min=5.0, max=90.0, step=5.0)
    equator: bool = opt(True, "Equatorial plane", "bool")
    equator_alpha: float = opt(0.15, "Equatorial plane opacity", "float", min=0.0, max=1.0, step=0.05)
    equator_color: str = opt("#d9d9d9", "Equatorial plane colour", "color")
    axes: bool = opt(True, "N-S and E-W lines", "bool")
    lines_as: str = opt("points", "Lines and poles as", "choice",
                        choices={"points": "points on the sphere", "rods": "rods from the centre",
                                 "both": "points and rods"})
    planes_as: str = opt("traces", "Planes as", "choice",
                         choices={"traces": "great-circle traces", "discs": "discs through the centre",
                                  "both": "traces and discs"})
    disc_alpha: float = opt(0.25, "Disc opacity", "float", min=0.02, max=1.0, step=0.05)
    density_on: str = opt("sphere", "Density / dihedra on", "choice",
                          choices={"sphere": "sphere surface", "plane": "equatorial plane (projection)",
                                   "both": "sphere and plane"})
    density_alpha: float = opt(0.7, "Density opacity", "float", min=0.05, max=1.0, step=0.05)
    labels: bool = opt(True, "N/E/S/W labels", "bool")


class Project:
    def __init__(self):
        self.items: list[DatasetItem] = []
        self.view = ViewSettings()
        self.view3d = View3DSettings()
        self.path: Path | None = None
        # datasets saved by a plugin that is not loaded now: kept as read
        # (raw dictionaries), written back on save, listed by unavailable_note()
        self.unavailable: list[dict] = []
        # data kept by plugins (registry.ProjectData), by key: extra(key);
        # saved values of keys no loaded plugin registers stay as read
        self.extras: dict = {}
        self.unavailable_extras: dict = {}

    # ------------------------------------------------------------ plugin data
    def extra(self, key: str):
        """The value a plugin keeps in the project under ``key`` (created
        empty, with the registered ``default()``, the first time)."""
        if key not in self.extras:
            try:
                t = R.PROJECT_DATA[key]
            except KeyError:
                raise KeyError(f"no project data {key!r} is registered (is its plugin loaded?)") from None
            self.extras[key] = t.default()
        return self.extras[key]

    def saved_extras(self) -> dict:
        """``{key: saved value}`` of the plugin data, as written to the file
        (keys whose value is still the default are left out)."""
        out = {}
        for key, value in self.extras.items():
            t = R.PROJECT_DATA.get(key)
            if t is None:
                continue
            saved = t.save(value)
            if saved != t.save(t.default()):
                out[key] = saved
        out.update(self.unavailable_extras)
        return out

    # ------------------------------------------------------------ items
    def add(self, name: str, data, source: dict | None = None) -> DatasetItem:
        t = R.dataset_type(data)
        color = PALETTE[len(self.items) % len(PALETTE)]
        item = DatasetItem(name, data, default_layers(data.kind, len(data), color), source=source or {})
        if t.setup_item is not None:
            t.setup_item(item)
        self.items.append(item)
        return item

    def remove(self, item: DatasetItem):
        self.items.remove(item)

    def find(self, uid: int) -> DatasetItem:
        for it in self.items:
            if it.uid == uid:
                return it
        raise KeyError(uid)

    def unavailable_note(self) -> str:
        """What could not be shown because a plugin is missing ('' if nothing)."""
        parts = []
        if self.unavailable:
            parts.append(f"{len(self.unavailable)} dataset(s) of a type no loaded plugin provides "
                         f"({', '.join(sorted({str(d['data'].get('kind')) for d in self.unavailable}))}): "
                         + ", ".join(repr(d.get("name", "?")) for d in self.unavailable))
        if self.unavailable_extras:
            parts.append("data of plugins that are not loaded (" + ", ".join(sorted(self.unavailable_extras)) + ")")
        n = sum(len(it.unavailable_layers) for it in self.items)
        if n:
            kinds = sorted({str(x.get("kind")) for it in self.items for x in it.unavailable_layers})
            parts.append(f"{n} layer(s) of a kind no loaded plugin provides ({', '.join(kinds)})")
        if not parts:
            return ""
        return ("; ".join(parts) + ". They are kept and saved with the project; install or enable the plugin "
                "(Help → Plugins) to use them.")

    # ------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        items = [
            {
                "name": it.name,
                "visible": it.visible,
                "source": it.source,
                "set_overlap": it.set_overlap,
                "traverse": asdict(it.traverse),
                "data": data_to_dict(it.data),
                "layers": [lyr.to_dict() for lyr in it.layers] + list(it.unavailable_layers),
            }
            for it in self.items
        ]
        d = {
            "format": "openstereo-project",
            "version": FILE_VERSION,
            "view": asdict(self.view),
            "view3d": asdict(self.view3d),
            "items": items + list(self.unavailable),
        }
        extras = self.saved_extras()
        if extras:  # (older versions ignore the key)
            d["extras"] = extras
        return d

    def save(self, path: str | Path):
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
        self.path = path

    @classmethod
    def load(cls, path: str | Path) -> "Project":
        from .plugin_loader import load_plugins
        load_plugins()  # no-op when the program has loaded them already
        path = Path(path)
        d = json.loads(path.read_text(encoding="utf-8"))
        if d.get("format") != "openstereo-project":
            raise ValueError(f"{path.name} is not an OpenStereo project file")
        if d["version"] > FILE_VERSION:
            raise ValueError(f"{path.name} was written by a newer OpenStereo (format {d['version']})")
        p = cls()
        known = {f.name for f in fields(ViewSettings)}
        p.view = ViewSettings(**{k: v for k, v in d["view"].items() if k in known})
        known3 = {f.name for f in fields(View3DSettings)}
        p.view3d = View3DSettings(**{k: v for k, v in d.get("view3d", {}).items() if k in known3})
        for it in d["items"]:
            if it["data"].get("kind") not in R.DATASET_TYPES:
                p.unavailable.append(it)
                continue
            data = data_from_dict(it["data"])
            layers, missing = [], []
            for x in it["layers"]:
                try:
                    layers.append(Layer.from_dict(x))
                except KeyError:
                    missing.append(x)
            item = DatasetItem(it["name"], data, layers,
                               it["visible"], it.get("source", {}), set_overlap=it.get("set_overlap", "last"),
                               traverse=TraverseSettings(**{k: v for k, v in it.get("traverse", {}).items()
                                                            if k in {f.name for f in fields(TraverseSettings)}}),
                               unavailable_layers=missing)
            p.items.append(item)
        for key, saved in d.get("extras", {}).items():
            t = R.PROJECT_DATA.get(key)
            if t is None:
                p.unavailable_extras[key] = saved
            else:
                p.extras[key] = t.load(saved)
        p.path = path
        return p


# ------------------------------------------------------------------ dataset types
def data_to_dict(data) -> dict:
    t = R.dataset_type(data)
    return {"kind": t.key, **t.to_dict(data)}


def data_from_dict(d: dict):
    try:
        t = R.DATASET_TYPES[d["kind"]]
    except KeyError:
        raise ValueError(f"unknown dataset kind {d['kind']!r} (is the plugin that provides it installed?)") from None
    return t.from_dict(d)


def nan_list(a):
    """Array -> JSON list (NaN as null), None stays None (for to_dict of plugin datasets)."""
    if a is None:
        return None
    return [None if not np.isfinite(x) else float(x) for x in a]


def from_nan_list(a):
    return None if a is None else [np.nan if x is None else x for x in a]


def _register_base_types():
    reg = R.register_dataset_type
    reg(R.DatasetType(
        "planes", PlaneSet, N_("Planes"),
        to_dict=lambda d: {"dipdir": d.dipdir.tolist(), "dip": d.dip.tolist()},
        from_dict=lambda d: PlaneSet(d["dipdir"], d["dip"]),
        selection_vectors=lambda d: d.vectors))
    reg(R.DatasetType(
        "lines", LineSet, N_("Lines"),
        to_dict=lambda d: {"trend": d.trend.tolist(), "plunge": d.plunge.tolist()},
        from_dict=lambda d: LineSet(d["trend"], d["plunge"]),
        selection_vectors=lambda d: d.vectors))
    reg(R.DatasetType(
        "azimuths", AzimuthSet, N_("Azimuths"),
        to_dict=lambda d: {"azimuth": d.azimuth.tolist(), "length": None if d.length is None else d.length.tolist()},
        from_dict=lambda d: AzimuthSet(d["azimuth"], d.get("length"))))
    reg(R.DatasetType(
        "small_circles", SmallCircleSet, N_("Small circles"),
        to_dict=lambda d: {"trend": d.trend.tolist(), "plunge": d.plunge.tolist(), "alpha": d.alpha.tolist()},
        from_dict=lambda d: SmallCircleSet(d["trend"], d["plunge"], d["alpha"]),
        selection_vectors=lambda d: d.vectors))
    reg(R.DatasetType(
        "faults", FaultSet, N_("Faults"),
        to_dict=lambda d: {"dipdir": d.dipdir.tolist(), "dip": d.dip.tolist(), "trend": d.trend.tolist(),
                           "plunge": d.plunge.tolist(), "sense": list(d.sense)},
        from_dict=lambda d: FaultSet(d["dipdir"], d["dip"], d["trend"], d["plunge"], d["sense"]),
        selection_vectors=lambda d: d.planes.vectors))


_register_base_types()
