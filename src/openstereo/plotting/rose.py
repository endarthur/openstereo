"""Rose diagrams (matplotlib polar axes, no Qt)."""
from __future__ import annotations

import numpy as np
from matplotlib import patheffects

from ..core.circular import bins_in_half, circular_stats, rose_histogram
from ..i18n import N_, _
from ..project import Project

__all__ = ["RoseRenderer", "rose_azimuths", "rose_values"]


def rose_azimuths(item, style) -> tuple[np.ndarray, bool, str]:
    """Azimuths to plot, whether they are axial, and a description."""
    d = item.data
    q = style.quantity
    if d.kind == "planes" or d.kind == "faults":
        dd = d.dipdir
        if q in ("auto", "strike"):
            az, axial, what = (dd - 90.0) % 360.0, True, N_("strike")
        elif q == "dipdir":
            az, axial, what = dd, False, N_("dip direction")
        else:
            raise ValueError(f"'{q}' is not available for planes")
    elif d.kind == "lines":
        if q not in ("auto", "trend"):
            raise ValueError(f"'{q}' is not available for lines")
        az, axial, what = d.trend, False, N_("trend")
    elif d.kind == "azimuths":
        if q not in ("auto", "trend"):
            raise ValueError(f"'{q}' is not available for azimuth data")
        az, axial, what = d.azimuth, True, N_("azimuth")
    else:
        raise ValueError(f"no rose diagram for {d.kind}")
    if style.axial == "axial":
        axial = True
    elif style.axial == "vector":
        axial = False
    return np.asarray(az), axial, what


def rose_dips(item) -> tuple[np.ndarray, str] | None:
    """Dip (planes, faults) or plunge (lines) for the quadrant diagram."""
    d = item.data
    if d.kind in ("planes", "faults"):
        return np.asarray(d.dip), N_("dip")
    if d.kind == "lines":
        return np.asarray(d.plunge), N_("plunge")
    return None


def rose_weights(item, style) -> np.ndarray | None:
    """Weights for the petals: None (count), the lengths, or the Terzaghi
    weights of planes when the dataset's traverse weighting is on."""
    if style.weight == "count":
        return item.terzaghi_weights() if item.kind in ("planes", "faults") else None
    if style.weight == "length":
        d = item.data
        if d.kind != "azimuths" or not d.has_length:
            raise ValueError("weighting by length needs an azimuth dataset imported with a length column")
        return d.length
    raise ValueError(f"unknown petal value {style.weight!r}")


def rose_values(item, style):
    """Everything a rose layer needs: edges, percentages, stats, labels."""
    az, axial, what = rose_azimuths(item, style)
    w = rose_weights(item, style)
    bw = float(style.bin_width)
    edges, vals = rose_histogram(az, bw, style.offset, axial, weights=w)
    total = len(az) if w is None else float(np.sum(w))
    # share of the measurements (or of the total length) per bin; for axial
    # data every measurement appears once in each half of the rose
    pct = 100.0 * vals / total
    cs = circular_stats(az, axial, weights=w)
    mode = N_("count") if w is None else (N_("length-weighted") if style.weight == "length" else N_("Terzaghi-weighted"))
    return edges, pct, cs, axial, what, mode


class RoseRenderer:
    def __init__(self, figure):
        self.fig = figure
        self.ax = None
        self.errors: list[str] = []

    @staticmethod
    def layers(project: Project):
        """(item, layer) for every visible rose layer, drawing order."""
        out = []
        for item in reversed(project.items):
            if not item.visible:
                continue
            for lyr in item.layers:
                if lyr.kind == "rose" and lyr.visible:
                    out.append((item, lyr))
        return out

    def draw(self, project: Project):
        self.fig.clear()
        fs = project.view.font_size
        ax = self.ax = self.fig.add_axes([0.06, 0.06, 0.66, 0.88], projection="polar")
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.tick_params(labelsize=fs)
        self.errors = []
        rmax = 0.0
        handles = []
        info = []
        layers = self.layers(project)
        scales = {lyr.style.scale for _item, lyr in layers}
        if len(scales) > 1:
            self.errors.append(_("Rose layers use different petal scales (linear / equal area): "
                                 "radii are not comparable - use the same scale for all."))
        area = (scales.pop() if len(scales) == 1 else "area") == "area"
        for item, lyr in layers:
            st = lyr.style
            try:
                edges, pct, cs, axial, what, wlabel = rose_values(item, st)
                what, wlabel = _(what), _(wlabel)
            except ValueError as exc:
                self.errors.append(f"{item.name}: {exc}")
                continue
            bw = float(st.bin_width)
            keep = bins_in_half(edges, bw, st.half)
            r = np.sqrt(pct) if area else pct
            width = np.radians(bw)
            half_txt = {"full": "", "upper": _(", N half"), "lower": _(", S half"), "right": _(", E half"),
                        "left": _(", W half")}[st.half]
            n = len(item.data)
            bars = ax.bar(np.radians(edges[keep]) + width / 2, r[keep], width=width, bottom=0.0,
                          color=st.facecolor, edgecolor=st.edgecolor, alpha=st.alpha, linewidth=0.7,
                          label=f"{item.name}\n{what}, {wlabel}{half_txt} (n={n})")
            handles.append(bars)
            if keep.any():
                rmax = max(rmax, float(r[keep].max()))
            info.append(_("{name} ({what}, {weight}): mean = {mean}°").format(
                name=item.name, what=what, weight=wlabel, mean=f"{cs.mean:05.1f}")
                + (_(" (axial)") if axial else "") + f", R̄ = {cs.mean_resultant:.2f}")
            if st.show_mean:
                for m in ([cs.mean, cs.mean + 180.0] if axial else [cs.mean]):
                    if st.half == "full" or bins_in_half(np.array([m - bw / 2]), bw, st.half)[0]:
                        ax.plot([np.radians(m)] * 2, [0, 1e9], color=st.edgecolor, lw=1.6, ls="--")
        if rmax <= 0:
            rmax = 1.0
        ax.set_ylim(0, rmax * 1.05)
        # radial labels in % regardless of the petal scale
        # as many labels as the radius has room for (each about 2.5 lines of text apart), 2 to 4
        root = self.fig.figure if getattr(self.fig, "figure", None) is not None else self.fig
        radius_pt = self.fig.bbox.width / root.dpi * 72.0 * ax.get_position().width / 2
        n_labels = int(np.clip(radius_pt // (2.5 * (fs - 1)), 2, 4))
        ticks_pct = np.linspace(0, (rmax ** 2 if area else rmax), n_labels + 1)[1:]
        ticks_r = np.sqrt(ticks_pct) if area else ticks_pct
        ax.set_yticks(ticks_r)
        texts = [f"{t:.1f}%" for t in ticks_pct]
        if n_labels < 4:  # small: the label on the rim would touch the angle labels; the inner ones give the scale
            texts[-1] = ""
        labels = ax.set_yticklabels(texts, fontsize=fs - 1)
        # along 22.5 deg (between N and NE) the labels stack along a near-vertical line; along 85 deg
        # they ran into each other and into "90°" on small plots (horizontal text along a horizontal line)
        ax.set_rlabel_position(22.5)
        for t in labels:  # readable over the petals
            t.set_path_effects([patheffects.withStroke(linewidth=2.5, foreground="white")])
        if handles:
            ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.08, 1.0), fontsize=fs, frameon=False)
        txt = "\n".join(info + self.errors)
        quad = [(item, lyr) for item, lyr in layers if lyr.style.dip_quadrant and rose_dips(item) is not None]
        if quad:
            self._dip_quadrant(quad, area, fs)
        if txt:
            self.fig.text(0.74, 0.06, txt, fontsize=fs - 1, va="bottom", ha="left", wrap=True,
                          color="#b2182b" if self.errors and not info else "black")

    def _dip_quadrant(self, quad, area, fs):
        """Quarter-circle histogram of dips/plunges: 0 = horizontal (right),
        90 = vertical (down), as a vertical section (Sasvári & Baharev 2014)."""
        qa = self.fig.add_axes([0.74, 0.30, 0.24, 0.30], projection="polar")
        qa.set_theta_zero_location("E")
        qa.set_theta_direction(-1)
        qa.set_thetamin(0)
        qa.set_thetamax(90)
        qa.set_xticks(np.radians([0, 30, 60, 90]))
        qa.set_xticklabels(["0°", "30°", "60°", "90°"], fontsize=fs - 1)
        rmax = 0.0
        seen = set()
        for item, lyr in quad:
            if item.uid in seen:  # one quadrant per dataset (half roses share data)
                continue
            seen.add(item.uid)
            st = lyr.style
            dips, what = rose_dips(item)
            bw = min(float(st.bin_width), 15.0)
            edges = np.arange(0.0, 90.0 + 1e-9, bw)
            if edges[-1] < 90.0:
                edges = np.append(edges, 90.0)
            counts, _edges = np.histogram(np.clip(dips, 0.0, 90.0), bins=edges)
            pct = 100.0 * counts / len(dips)
            r = np.sqrt(pct) if area else pct
            widths = np.radians(np.diff(edges))
            qa.bar(np.radians(edges[:-1]) + widths / 2, r, width=widths, color=st.facecolor,
                   edgecolor=st.edgecolor, alpha=st.alpha, linewidth=0.6)
            rmax = max(rmax, float(r.max()))
        rmax = rmax or 1.0
        qa.set_ylim(0, rmax * 1.05)
        ticks_pct = np.linspace(0, rmax ** 2 if area else rmax, 4)[1:]
        rt = np.sqrt(ticks_pct) if area else ticks_pct
        qa.set_yticks(rt)
        qa.set_yticklabels([])
        for r, t in zip(rt, ticks_pct):  # labels along the vertical (90 deg) edge
            qa.text(np.radians(90.0), r, f"{t:.0f}%", fontsize=fs - 2, ha="right", va="top")
        qa.set_title(_("Dip / plunge"), fontsize=fs, pad=8)
