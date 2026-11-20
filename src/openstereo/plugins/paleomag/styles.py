"""Layer styles of the paleomagnetism plugin (defaults of the analysis
parameters live here, as in openstereo.project)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from openstereo.project import MARKERS, opt


@dataclass
class DirectionStyle:
    DATASET_COLOR: ClassVar[tuple] = ("color",)  # follows the dataset colour
    marker: str = opt("o", "Marker", "choice", choices=MARKERS)
    size: float = opt(5.0, "Size", "float", min=0.5, max=30.0, step=0.5)
    color: str = opt("#1f4e79", "Colour", "color")
    edgecolor: str = opt("#000000", "Edge colour", "color")
    edgewidth: float = opt(0.6, "Edge width", "float", min=0.0, max=5.0, step=0.1)
    open_upper: bool = opt(True, "Upward (negative inclination) as open symbols (faded for + and x)", "bool")
    color_by_polarity: bool = opt(False, "Colour by polarity mode", "bool")
    mode2_color: str = opt("#b2182b", "Mode 2 colour", "color")
    labels: bool = opt(False, "Site / specimen names", "bool")


@dataclass
class PmagMeanStyle:
    polarity: str = opt("split", "Polarity", "choice", choices={
        "all": "one mean of all directions", "split": "one mean per polarity mode",
        "common": "common polarity (mode 2 inverted)"})
    confidence: float = opt(0.95, "Confidence level", "float", min=0.5, max=0.999, step=0.01)
    marker: str = opt("*", "Marker", "choice", choices=MARKERS)
    size: float = opt(13.0, "Size", "float", min=1.0, max=30.0, step=0.5)
    color: str = opt("#d62728", "Colour", "color")
    cone: bool = opt(True, "Cone of confidence (α95)", "bool")
    cone_width: float = opt(1.2, "Cone width", "float", min=0.1, max=5.0, step=0.1)


@dataclass
class FoldTestStyle:
    n_boot: int = opt(1000, "Bootstrap pseudo-samples", "int", min=100, max=20000)
    seed: int = opt(1, "Random seed", "int", min=0, max=2**31 - 1)
    min_untilt: float = opt(-10.0, "Minimum untilting (%)", "float", min=-200.0, max=100.0, step=5.0)
    max_untilt: float = opt(150.0, "Maximum untilting (%)", "float", min=100.0, max=300.0, step=5.0)
    step: float = opt(1.0, "Untilting step (%)", "float", min=0.5, max=10.0, step=0.5)
    confidence: float = opt(0.95, "Confidence level", "float", min=0.5, max=0.99, step=0.01)
    curves: int = opt(25, "Pseudo-sample curves drawn", "int", min=0, max=200)
    mcelhinny: bool = opt(True, "Also McElhinny (1964) precision-ratio test", "bool")

    def test_kwargs(self) -> dict:
        return {"n_boot": self.n_boot, "seed": self.seed, "min_untilt": self.min_untilt,
                "max_untilt": self.max_untilt, "step": self.step, "confidence": self.confidence,
                "n_examples": self.curves}


@dataclass
class ReversalStyle:
    method: str = opt("both", "Test", "choice", choices={
        "both": "Watson V_w (McFadden & McElhinny 1990) and bootstrap (Tauxe)",
        "watson": "Watson V_w (McFadden & McElhinny 1990)", "bootstrap": "bootstrap (Tauxe 2010)"})
    n_sim: int = opt(2000, "Simulations / bootstrap replicates", "int", min=100, max=50000)
    seed: int = opt(1, "Random seed", "int", min=0, max=2**31 - 1)
    confidence: float = opt(0.95, "Confidence of the mode means (α)", "float", min=0.5, max=0.999, step=0.01)
    color1: str = opt("#1f4e79", "Mode 1 colour", "color")
    color2: str = opt("#b2182b", "Mode 2 colour (inverted)", "color")

    def test_kwargs(self) -> dict:
        return {"method": self.method, "n_sim": self.n_sim, "seed": self.seed, "confidence": self.confidence}


@dataclass
class AMSAxesStyle:
    show_k1: bool = opt(True, "k1 (maximum)", "bool")
    show_k2: bool = opt(True, "k2 (intermediate)", "bool")
    show_k3: bool = opt(True, "k3 (minimum)", "bool")
    k1_marker: str = opt("s", "k1 marker", "choice", choices=MARKERS)
    k2_marker: str = opt("^", "k2 marker", "choice", choices=MARKERS)
    k3_marker: str = opt("o", "k3 marker", "choice", choices=MARKERS)
    k1_color: str = opt("#d62728", "k1 colour", "color")
    k2_color: str = opt("#2ca02c", "k2 colour", "color")
    k3_color: str = opt("#1f77b4", "k3 colour", "color")
    size: float = opt(5.0, "Size", "float", min=0.5, max=30.0, step=0.5)


@dataclass
class AMSMeanStyle:
    method: str = opt("hext", "Confidence regions", "choice", choices={
        "hext": "Hext (1963) / Jelinek (1978) ellipses",
        "bootstrap": "bootstrap (Constable & Tauxe 1990), Kent ellipses"})
    n_boot: int = opt(1000, "Bootstrap replicates", "int", min=100, max=20000)
    seed: int = opt(1, "Random seed", "int", min=0, max=2**31 - 1)
    ellipses: bool = opt(True, "95 % confidence ellipses", "bool")
    cloud: bool = opt(False, "Bootstrap eigenvector clouds", "bool")
    cloud_size: float = opt(1.5, "Cloud point size", "float", min=0.5, max=10.0, step=0.5)
    size: float = opt(12.0, "Mean axis size", "float", min=2.0, max=30.0, step=0.5)
    labels: bool = opt(True, "Labels", "bool")
    k1_color: str = opt("#d62728", "k1 colour", "color")
    k2_color: str = opt("#2ca02c", "k2 colour", "color")
    k3_color: str = opt("#1f77b4", "k3 colour", "color")


@dataclass
class AMSShapeStyle:
    DATASET_COLOR: ClassVar[tuple] = ("color",)  # follows the dataset colour
    diagram: str = opt("pj_t", "Diagram", "choice", choices={
        "pj_t": "Pj - T (Jelinek 1981)", "flinn": "Flinn (L - F)", "both": "both"})
    marker: str = opt("o", "Marker", "choice", choices=MARKERS)
    size: float = opt(5.0, "Size", "float", min=1.0, max=30.0, step=0.5)
    color: str = opt("#1f4e79", "Colour", "color")
    mean: bool = opt(True, "Mean tensor", "bool")
