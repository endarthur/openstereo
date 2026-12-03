"""Paleomagnetism and magnetic anisotropy for OpenStereo.

Direction datasets (declination/inclination, with optional bedding and site
locations) and anisotropy tensors (AMS, AARM, ATRM in the PmagPy/MagIC .s
format): MagIC import, Fisher means per polarity, tilt correction, VGPs and
paleopoles, fold and reversal tests, Hext/Jelinek and bootstrap confidence
regions, Pj-T and Flinn diagrams, and a report section.

Files: paleomag.py, ams.py, pmag_io.py (science, no Qt), datasets.py,
styles.py, draw.py and plot.py (matplotlib), report.py, panel.py and gui.py
(interface).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from openstereo.i18n import N_, _

NAME = N_("Paleomagnetism")
VERSION = "1.0"
API_VERSION = 2  # figure_source
DESCRIPTION = N_("Paleomagnetic directions and anisotropy tensors (AMS): MagIC import, Fisher statistics, "
                 "tilt correction, VGPs, fold and reversal tests, Hext/Jelinek and bootstrap ellipses, Pj-T and "
                 "Flinn diagrams.")


# ---------------------------------------------------------------- data
def _directions_to_dict(d) -> dict:
    from openstereo.project import nan_list
    opt_ = {f: nan_list(getattr(d, f)) for f in ("bed_dipdir", "bed_dip", "site_lat", "site_lon",
                                                  "alpha95", "intensity")}
    return {"dec": d.dec.tolist(), "inc": d.inc.tolist(), "names": list(d.names), "coords": d.coords, **opt_}


def _directions_from_dict(d: dict):
    from openstereo.project import from_nan_list

    from .datasets import DirectionSet
    return DirectionSet(d["dec"], d["inc"], tuple(d.get("names", ())),
                        *(from_nan_list(d.get(f)) for f in ("bed_dipdir", "bed_dip", "site_lat", "site_lon",
                                                             "alpha95", "intensity")),
                        coords=d.get("coords", "geographic"))


def _ams_to_dict(d) -> dict:
    from openstereo.project import nan_list
    opt_ = {f: nan_list(getattr(d, f)) for f in ("sigma", "bulk", "bed_dipdir", "bed_dip")}
    return {"s": d.s.tolist(), "names": list(d.names), "groups": list(d.groups), "coords": d.coords,
            "aniso_type": d.aniso_type, **opt_}


def _ams_from_dict(d: dict):
    from openstereo.project import from_nan_list

    from .datasets import AMSSet
    return AMSSet(d["s"], tuple(d.get("names", ())), from_nan_list(d.get("sigma")),
                  from_nan_list(d.get("bulk")), tuple(d.get("groups", ())),
                  from_nan_list(d.get("bed_dipdir")), from_nan_list(d.get("bed_dip")),
                  d.get("coords", "geographic"), d.get("aniso_type", "AMS"))


def _directions_xy(d, view, index):
    v = d.vectors if index is None else d.vectors[index]
    X, Y, _ = view.project_directions(v)
    return X, Y


def _describe_direction(d, i) -> str:
    if d.coords == "vgp":
        return _("{name}: pole {lat}°N {lon}°E").format(name=d.names[i], lat=f"{d.inc[i]:+.1f}", lon=f"{d.dec[i]:.1f}")
    return f"{d.names[i]}: D/I {d.dec[i]:05.1f}/{d.inc[i]:+05.1f}"


def _describe_ams(d, i) -> str:
    from openstereo.core.orientation import vector_to_line
    t, p = vector_to_line(d.principal[1][i])
    k1, k2, k3 = (f"{float(a):05.1f}/{float(b):04.1f}" for a, b in zip(t, p))
    return f"{d.names[i]}: k1 {k1}, k2 {k2}, k3 {k3}, Pj {d.shape.Pj[i]:.3f}, T {d.shape.T[i]:+.2f}"


def _export_directions(d):
    if d.coords == "vgp":
        header, data = ["name", "vgp_lon", "vgp_lat"], [np.array(d.names), d.dec, d.inc]
    else:
        header, data = ["name", "dec", "inc"], [np.array(d.names), d.dec, d.inc]
        for col in ("bed_dipdir", "bed_dip", "site_lat", "site_lon", "alpha95"):
            if getattr(d, col) is not None:
                header, data = header + [col], data + [getattr(d, col)]
        if d.has_sites:
            r = d.vgp()
            header, data = header + ["vgp_lat", "vgp_lon"], data + [r.lat, r.lon]
            if r.dp is not None:
                header, data = header + ["dp", "dm"], data + [r.dp, r.dm]
    if len(d) >= 3:
        header, data = header + ["polarity_mode"], data + [np.where(d.polarity_mask(), 1, 2)]
    return header, data


def _export_ams(d):
    from openstereo.core.orientation import vector_to_line
    V = d.principal[1]
    att = [vector_to_line(V[:, i, :]) for i in range(3)]
    header = ["name", "x11", "x22", "x33", "x12", "x23", "x13", "k1_trend", "k1_plunge", "k2_trend",
              "k2_plunge", "k3_trend", "k3_plunge", "tau1", "tau2", "tau3", "L", "F", "P", "Pj", "T"]
    sp = d.shape
    data = ([np.array(d.names)] + [d.s[:, i] for i in range(6)] + [a for tp in att for a in tp]
            + [d.principal[0][:, i] for i in range(3)] + [sp.L, sp.F, sp.P, sp.Pj, sp.T])
    return header, data


def _declination_directions(data, dlt: float):
    # compass-oriented samples: the declination and the bedding dip
    # direction rotate together about the vertical
    from openstereo.core.datasets import replace_data

    from .datasets import PMAG_COORDS
    if data.coords != "geographic":
        raise ValueError(_("the declination correction applies to geographic (in situ) directions; "
                           "these are {coords}").format(coords=_(PMAG_COORDS[data.coords])))
    return replace_data(data, dec=(data.dec + dlt) % 360.0, parent_index=None,
                        bed_dipdir=None if data.bed_dipdir is None else (data.bed_dipdir + dlt) % 360.0)


def _declination_ams(data, dlt: float):
    from openstereo.core.datasets import replace_data

    from .ams import tensor_to_s6
    if data.coords != "geographic":
        raise ValueError(_("the declination correction applies to tensors in geographic coordinates"))
    a = np.radians(dlt)
    # clockwise (seen from above) rotation by dlt about the vertical, x = E, y = N, z = up
    R = np.array([[np.cos(a), np.sin(a), 0.0], [-np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    T = R @ data.tensors @ R.T
    return replace_data(data, s=tensor_to_s6(T), parent_index=None,
                        bed_dipdir=None if data.bed_dipdir is None else (data.bed_dipdir + dlt) % 360.0)


def _setup_directions(item) -> None:
    d = item.data
    if not (d.coords == "geographic" and d.has_bedding):
        # the fold test needs in-situ directions with bedding
        item.layers = [lyr for lyr in item.layers if lyr.kind != "pm_fold"]
    if d.coords == "vgp":
        item.layers = [lyr for lyr in item.layers if lyr.kind != "pm_reversal"]
        for lyr in item.layers:
            if lyr.kind == "pm_mean":
                lyr.style.polarity = "common"


# ---------------------------------------------------------------- import types
def _build_di(coords):
    def build(t, c):
        from .datasets import DirectionSet
        return DirectionSet(t.float_column(c[0]), t.float_column(c[1]), coords=coords)
    return build


def _build_di_bed(t, c):
    from .datasets import DirectionSet
    f = t.float_column
    return DirectionSet(f(c[0]), f(c[1]), bed_dipdir=f(c[2]), bed_dip=f(c[3]))


def _build_di_site(t, c):
    from .datasets import DirectionSet
    f = t.float_column
    return DirectionSet(f(c[0]), f(c[1]), site_lat=f(c[2]), site_lon=f(c[3]))


def _build_s(with_sigma: bool):
    def build(t, c):
        from .datasets import AMSSet
        S = np.column_stack([t.float_column(c[i]) for i in range(6)])
        return AMSSet(S, sigma=t.float_column(c[6]) if with_sigma else None)
    return build


def _looks_like_s(table) -> bool:
    """Six (or more) numeric columns whose first three add up to ~1 or to
    ~3 times the mean (trace-normalised tensors, PmagPy .s files)."""
    if table.n_columns < 6:
        return False
    try:
        t = sum(np.asarray(table.float_column(i), float) for i in range(3))
        off = [np.abs(np.asarray(table.float_column(i), float)) for i in range(3, 6)]
    except ValueError:
        return False
    return bool(np.all(np.abs(t - 1.0) < 0.02) and max(o.max() for o in off) < 0.2)


def _guess_s(table):
    return list(range(6)) if table.n_columns != 7 and _looks_like_s(table) else None


def _guess_s_sigma(table):
    return list(range(7)) if table.n_columns == 7 and _looks_like_s(table) else None


def _guess_di_bed(table):
    # dec / inc / bedding dip direction / bedding dip: a negative second
    # column is an inclination, never the dip of a plane
    if table.n_columns != 4:
        return None
    try:
        return [0, 1, 2, 3] if float(min(table.float_column(1))) < 0.0 else None
    except ValueError:
        return None  # non-numeric column: the base guess decides


# ---------------------------------------------------------------- interface (Qt imported only when used)
def _gui(name):
    def call(*args, **kw):
        from . import gui
        return getattr(gui, name)(*args, **kw)
    call.__name__ = name
    return call


def _action(action):
    return lambda w, item, layer: _gui("paleomag_action")(w, item, action)


def _panel(controller):
    from .panel import PaleomagPanel
    return PaleomagPanel(controller)


def _figure_targets(project):
    from .plot import paleomag_targets
    return [(f"{it.name} — {_(lyr.label)}", f"{it.name}|{lyr.kind}") for it, lyr in paleomag_targets(project)]


def _figure(target, project, options):
    """The panel's figure for the Figures tab: one fold test, reversal test or
    AMS shape diagram ("dataset|layer kind"; default the first)."""
    from .plot import PaleomagRenderer, paleomag_targets
    targets = paleomag_targets(project)
    name, _sep, kind = str(options.get("target", "")).partition("|")
    chosen = next(((it, lyr) for it, lyr in targets if it.name == name and lyr.kind == kind),
                  targets[0] if targets else None)
    PaleomagRenderer(target).draw(project, chosen)


def _sniff_magic(path: Path, head: str) -> bool:
    from .pmag_io import looks_like_magic
    return looks_like_magic(path)


def _report_directions(item):
    from .report import directions_rows
    return directions_rows(item)


def _report_ams(item):
    from .report import ams_rows
    return ams_rows(item)


def register(api):
    from . import draw
    from .datasets import AMSSet, DirectionSet
    from .styles import (AMSAxesStyle, AMSMeanStyle, AMSShapeStyle, DirectionStyle, FoldTestStyle, PmagMeanStyle,
                         ReversalStyle)

    geographic = lambda d: d.coords == "geographic"  # noqa: E731
    api.dataset_type(DirectionSet, "directions", N_("Paleomagnetic directions"),
                     to_dict=_directions_to_dict, from_dict=_directions_from_dict,
                     selection_vectors=lambda d: d.display_vectors,  # where they plot (upward ones mirrored)
                     plot_xy=_directions_xy, describe=_describe_direction, export_columns=_export_directions,
                     correct_declination=_declination_directions, can_correct_declination=geographic,
                     setup_item=_setup_directions,
                     default_layers=[("pm_directions", True), ("pm_mean", True), ("pm_fold", False),
                                     ("pm_reversal", False)])
    api.dataset_type(AMSSet, "ams", N_("Anisotropy tensors"),
                     to_dict=_ams_to_dict, from_dict=_ams_from_dict, selection_vectors=lambda d: d.vectors,
                     describe=_describe_ams, export_columns=_export_ams, export_float_format=".8g",
                     correct_declination=_declination_ams, can_correct_declination=geographic,
                     default_layers=[("ams_axes", True), ("ams_mean", True), ("ams_shape", True)])

    api.layer_type("pm_directions", N_("Directions"), DirectionStyle, zbase=300, draw=draw.draw_directions,
                   draw3d=draw.draw3d_directions)
    api.layer_type("pm_mean", N_("Fisher mean (α95)"), PmagMeanStyle, zbase=420, draw=draw.draw_mean,
                   draw3d=draw.draw3d_mean)
    api.layer_type("pm_fold", N_("Fold test"), FoldTestStyle, target="paleomag")
    api.layer_type("pm_reversal", N_("Reversal test"), ReversalStyle, target="paleomag")
    api.layer_type("ams_axes", N_("Principal axes k1/k2/k3"), AMSAxesStyle, zbase=300, draw=draw.draw_ams_axes,
                   draw3d=draw.draw3d_ams_axes)
    api.layer_type("ams_mean", N_("Mean tensor and confidence"), AMSMeanStyle, zbase=420, draw=draw.draw_ams_mean,
                   draw3d=draw.draw3d_ams_mean)
    api.layer_type("ams_shape", N_("Shape diagrams (Pj-T, Flinn)"), AMSShapeStyle, target="paleomag")

    api.import_type("pmag_di", N_("Paleomag directions - declination / inclination (geographic)"),
                    [N_("Declination"), N_("Inclination")], _build_di("geographic"))
    api.import_type("pmag_di_bed", N_("Paleomag directions - dec / inc / bedding dip direction / bedding dip"),
                    [N_("Declination"), N_("Inclination"), N_("Bedding dip direction"), N_("Bedding dip")], _build_di_bed,
                    guess=_guess_di_bed)
    api.import_type("pmag_di_site", N_("Paleomag directions - dec / inc / site latitude / site longitude"),
                    [N_("Declination"), N_("Inclination"), N_("Site latitude"), N_("Site longitude")], _build_di_site)
    api.import_type("pmag_di_tc", N_("Paleomag directions - declination / inclination (tilt-corrected)"),
                    [N_("Declination"), N_("Inclination")], _build_di("tilt-corrected"))
    api.import_type("ams_s", N_("Anisotropy tensors (.s) - x11 x22 x33 x12 x23 x13, x1 = N, x2 = E, x3 = down"),
                    ["x11", "x22", "x33", "x12", "x23", "x13"], _build_s(False), guess=_guess_s, priority=10)
    api.import_type("ams_s_sigma", N_("Anisotropy tensors (.s) with sigma - x11 x22 x33 x12 x23 x13 sigma"),
                    ["x11", "x22", "x33", "x12", "x23", "x13", "sigma"], _build_s(True), guess=_guess_s_sigma,
                    priority=10)
    api.file_reader("MagIC table", _sniff_magic, lambda w, p: _gui("import_magic")(w, str(p)),
                    filter=N_("Paleomagnetism: MagIC tables, anisotropy .s (*.txt *.s *.magic)"), priority=20)
    api.report_section(_report_directions, classes=[DirectionSet])
    api.report_section(_report_ams, classes=[AMSSet])
    api.panel("paleomag", N_("Paleomagnetism"), _panel, order=70)
    api.figure_source("paleomag", N_("Paleomagnetism"), _figure, data_options=False, targets=_figure_targets)
    api.menu_action(N_("File"), N_("Import paleomagnetic &MagIC table (sites, specimens…)…"), _gui("import_magic"),
                    order=20)

    def on_dirs(cond):
        return lambda item, layer: layer is None and item.kind == "directions" and cond(item.data)

    def on_ams(cond):
        return lambda item, layer: layer is None and item.kind == "ams" and cond(item.data)

    ctx = api.context_action
    ctx("pm_bedding", N_("Set bedding for all directions…"), on_dirs(geographic), _action("pm_bedding"), order=20)
    ctx("pm_tilt", N_("Tilt correction (new dataset)"), on_dirs(lambda d: geographic(d) and d.has_bedding),
        _action("pm_tilt"), order=21)
    ctx("pm_add_fold", N_("Fold test"), on_dirs(lambda d: geographic(d) and d.has_bedding), _action("pm_add_fold"),
        order=22)
    not_vgp = lambda d: d.coords != "vgp"  # noqa: E731
    ctx("pm_site", N_("Set site location for all directions…"), on_dirs(not_vgp), _action("pm_site"), order=23)
    ctx("pm_vgp", N_("Virtual geomagnetic poles (new dataset)…"), on_dirs(not_vgp), _action("pm_vgp"), order=24)
    ctx("pm_add_reversal", N_("Reversal test"), on_dirs(not_vgp), _action("pm_add_reversal"), order=25)
    ctx("pm_split", N_("Split by polarity (two datasets)"), on_dirs(not_vgp), _action("pm_split"), order=26)
    ctx("pm_vandamme", N_("Vandamme (1994) cut-off (new dataset)"), on_dirs(lambda d: d.coords == "vgp"),
        _action("pm_vandamme"), order=27)
    ctx("ams_tilt", N_("Tilt correction (new dataset)"), on_ams(lambda d: geographic(d) and d.has_bedding),
        _action("ams_tilt"), order=30)
    ctx("ams_groups", N_("Datasets by sample / site"), on_ams(lambda d: bool(d.groups)), _action("ams_groups"),
        order=31)
    api.sample_folder(N_("Paleomagnetism"), api.folder / "sample_data")
