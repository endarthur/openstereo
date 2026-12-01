"""Kinematic analysis of rock slopes: planar sliding, wedge sliding,
flexural toppling and direct toppling, on one stereonet layer.

Analysis > Kinematic analysis (slope stability), or right-click a dataset of
planes > Add kinematic analysis (slope). Every test can be switched on and
off in Properties (all on by default). Criteria and references: analysis.py.

Files: analysis.py (science, no Qt), draw.py (matplotlib), this file (style,
report, interface). The layer kind ("slope") and style (SlopeStyle) are those
of the base program before the analysis became a plugin, so older projects
open with it.
"""
from __future__ import annotations

from dataclasses import dataclass

from openstereo.i18n import N_, _
from openstereo.project import opt

NAME = N_("Kinematic analysis")
VERSION = "1.0"
API_VERSION = 1
DESCRIPTION = N_("Kinematic analysis of rock slopes: planar and wedge sliding (Markland test), flexural toppling "
                 "(Goodman & Bray 1976) and direct toppling (Hudson & Harrison 1997).")


@dataclass
class SlopeStyle:
    face_dipdir: float = opt(180.0, "Slope dip direction", "float", min=0.0, max=360.0, step=1.0)
    face_dip: float = opt(60.0, "Slope dip (> 90: overhanging face)", "float", min=1.0, max=179.0, step=1.0)
    friction: float = opt(30.0, "Friction angle", "float", min=0.0, max=89.0, step=1.0)
    lateral_limit: float = opt(20.0, "Lateral limits (+/- deg)", "float", min=1.0, max=90.0, step=1.0)
    planar_criterion: str = opt("daylight", "Planar sliding: daylight test", "choice", choices={
        "daylight": "daylight envelope (apparent dip of the face; Dips)",
        "face_dip": "dip of the face (Wyllie & Mah 2004)"})
    max_pairs: int = opt(200_000, "Max. plane pairs (wedges, direct toppling)", "int", min=100, max=5_000_000)
    seed: int = opt(0, "Random seed (pair sampling)", "int", min=0, max=2**31 - 1)
    show_planar: bool = opt(True, "Planar sliding", "bool")
    show_wedge: bool = opt(True, "Wedge sliding", "bool")
    show_toppling: bool = opt(True, "Flexural toppling", "bool")
    show_direct: bool = opt(True, "Direct toppling", "bool")
    intersections: bool = opt(True, "Direct toppling: critical intersections", "bool")
    other_intersections: bool = opt(False, "Direct toppling: non-critical intersections (grey)", "bool")
    base_planes: bool = opt(True, "Direct toppling: base planes (poles)", "bool")
    oblique: bool = opt(True, "Direct toppling: oblique zone 3", "bool")
    face_color: str = opt("#000000", "Slope face colour", "color")
    planar_color: str = opt("#d62728", "Planar critical colour", "color")
    wedge_color: str = opt("#9467bd", "Wedge critical colour", "color")
    toppling_color: str = opt("#ff7f0e", "Flexural toppling colour", "color")
    zone1_color: str = opt("#fdae6b", "Direct toppling zone 1 colour", "color")
    zone2_color: str = opt("#a63603", "Direct toppling zone 2 colour", "color")
    zone3_color: str = opt("#41b6c4", "Direct toppling zone 3 colour", "color")
    limits_color: str = opt("#636363", "Direct toppling zone boundaries", "color")
    size: float = opt(5.0, "Critical marker size", "float", min=1.0, max=20.0, step=0.5)

    def params(self):
        from .analysis import SlopeParameters
        return SlopeParameters(self.face_dipdir, self.face_dip, self.friction, self.lateral_limit,
                               self.planar_criterion)

    def direct_analysis(self, data):
        from .analysis import direct_toppling
        return direct_toppling(data.dipdir, data.dip, self.params(), self.max_pairs, self.seed)


# ---------------------------------------------------------------- report
def report_rows(item) -> list:
    import numpy as np

    from .analysis import ZONE_NAMES, flexural_toppling, kinematic_analysis
    rows = []
    d = item.data
    for lyr in item.layers:
        if lyr.kind != "slope" or not lyr.visible:
            continue
        st = lyr.style
        p = st.params()
        from .analysis import PLANAR_CRITERIA
        rows.append((_("Kinematic analysis"), _("slope {face}, φ = {phi}°, lateral limits ±{limit}°").format(
            face=f"{st.face_dipdir:05.1f}/{st.face_dip:04.1f}", phi=f"{st.friction:g}", limit=f"{st.lateral_limit:g}")
            + (_("; planar sliding by the {criterion}").format(criterion=_(PLANAR_CRITERIA[st.planar_criterion]))
               if st.show_planar else "")))
        if st.show_planar or st.show_wedge:
            res = kinematic_analysis(d.dipdir, d.dip, p, st.max_pairs, np.random.default_rng(st.seed))
            for k, (c, tot, pct) in res.summary().items():
                if (k.startswith("Planar") and st.show_planar) or (k.startswith("Wedge") and st.show_wedge):
                    note = _(" (random sample of pairs)") if k.startswith("Wedge") and res.pairs_sampled else ""
                    rows.append((f"  · {_(k)}", f"{c} / {tot} ({pct:.1f} %){note}"))
        if st.show_toppling:
            crit = flexural_toppling(d.dipdir, d.dip, p)
            rows.append(("  · " + _("Flexural toppling (Goodman & Bray 1976)"),
                         f"{int(crit.sum())} / {len(crit)} ({100 * crit.mean():.1f} %)"))
        if st.show_direct:
            res = st.direct_analysis(d)
            k = len(res.lines)
            c = res.counts()
            prim = c[1][0] + c[2][0]
            rows.append(("  · " + _("Direct toppling (Hudson & Harrison 1997)"),
                         _("primary zone (1 + 2): {n} / {total} intersections ({pct} %)").format(
                             n=prim, total=k, pct=f"{100 * prim / max(1, k):.1f}")
                         + (_(" (random sample of pairs)") if res.sampled else "")))
            for zn in (1, 2, 3):
                ni, pi, nb, pb = c[zn]
                rows.append((f"      {_(ZONE_NAMES[zn])}",
                             (_("intersections {ni} ({pi} %); base planes {nb} ({pb} %, sliding)") if zn == 1 else
                              _("intersections {ni} ({pi} %); base planes {nb} ({pb} %, release only)")).format(
                                 ni=ni, pi=f"{pi:.1f}", nb=nb, pb=f"{pb:.1f}")))
    return rows


# ---------------------------------------------------------------- interface (Qt imported only when used)
def add_analysis(window, item, layer=None, values=None):
    """Add a kinematic-analysis layer to a dataset of planes; ``values`` =
    (dip direction, dip, friction, lateral limit[, planar criterion]) skips
    the dialog (criterion: a key of analysis.PLANAR_CRITERIA, default
    "daylight")."""
    from openstereo.project import Layer
    if item is None or item.kind != "planes":
        from PySide6.QtWidgets import QMessageBox
        QMessageBox.information(window, _("Kinematic analysis"), _("Kinematic analysis needs a dataset of planes: "
                                                                   "select one in the Layers panel."))
        return None
    if values is None:
        values = _dialog(window, item.name)
        if values is None:
            return None
    st = SlopeStyle(face_dipdir=values[0], face_dip=values[1], friction=values[2], lateral_limit=values[3],
                    planar_criterion=values[4] if len(values) > 4 else "daylight")
    st.params()  # validates the values
    lyr = Layer("slope", st, True)
    window.ctl.add_layer(item, lyr)
    window.show_panel("stereonet")
    return lyr


def _dialog(window, name: str):
    from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QLabel

    from .analysis import PLANAR_CRITERIA

    def spin(lo, hi, v):
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setDecimals(1)
        s.setValue(v)
        return s

    dlg = QDialog(window)
    dlg.setWindowTitle(_("Kinematic analysis — {name}").format(name=name))
    form = QFormLayout(dlg)
    form.addRow(QLabel(_("Planar and wedge sliding, flexural and direct toppling.\n"
                         "All values and the tests shown can be changed later in Properties.")))
    dlg.dipdir, dlg.dip, dlg.friction, dlg.lateral = spin(0, 360, 180), spin(1, 179, 60), spin(0, 89, 30), spin(1, 90, 20)
    form.addRow(_("Slope face dip direction"), dlg.dipdir)
    dlg.dip.setToolTip(_("Above 90 the face overhangs (leans over the void)"))
    form.addRow(_("Slope face dip (> 90: overhang)"), dlg.dip)
    form.addRow(_("Friction angle φ"), dlg.friction)
    form.addRow(_("Lateral limits (±)"), dlg.lateral)
    dlg.criterion = QComboBox()
    for key, label in PLANAR_CRITERIA.items():  # the first (Dips) is the default
        dlg.criterion.addItem(_(label), key)
    dlg.criterion.setToolTip(_("Planar sliding: a plane daylights when it dips less than the apparent dip of the "
                               "face in its own dip direction (pole inside the daylight envelope, as in Dips), "
                               "or simply less than the face (Wyllie & Mah 2004)"))
    form.addRow(_("Planar sliding test"), dlg.criterion)
    bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    bb.accepted.connect(dlg.accept)
    bb.rejected.connect(dlg.reject)
    form.addRow(bb)
    if not dlg.exec():
        return None
    return (dlg.dipdir.value(), dlg.dip.value(), dlg.friction.value(), dlg.lateral.value(),
            dlg.criterion.currentData())


def register(api):
    from openstereo.core.datasets import PlaneSet

    from .draw import draw, draw3d
    api.layer_type("slope", N_("Kinematic analysis (slope)"), SlopeStyle, target="stereonet", zbase=250,
                   draw=draw, draw3d=draw3d)
    api.report_section(report_rows, classes=[PlaneSet])
    api.menu_action(N_("Analysis"), N_("Kinematic analysis (slope stability)…"),
                    lambda w: add_analysis(w, w.ctl.current_item), order=1)
    api.context_action("add", N_("Add kinematic analysis (slope)…"),
                       lambda item, layer: layer is None and item.kind == "planes", add_analysis, order=1)
    api.context_action("remove", N_("Remove this analysis"),
                       lambda item, layer: layer is not None and layer.kind == "slope",
                       lambda w, item, layer: w.ctl.remove_layer(item, layer), order=1)
