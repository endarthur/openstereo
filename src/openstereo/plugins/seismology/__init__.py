"""Earthquake focal mechanisms for OpenStereo.

Focal-mechanism datasets (GCMT NDK, ISC Bulletin CSV, typed strike/dip/rake)
behave as fault datasets built from one nodal plane, so every fault tool of
the base program (P/T axes, right dihedra, paleostress, rose) applies. The
plugin adds beach balls, Kaverina and Hudson diagrams, Kagan clustering,
first-motion polarity fitting, GMT export and a report section.

Files: focal.py (science, no Qt), datasets.py, plot.py (matplotlib, no Qt),
panel.py and gui.py (interface).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from openstereo.i18n import N_, _

NAME = N_("Seismology")
VERSION = "1.0"
API_VERSION = 2  # figure_source
DESCRIPTION = N_("Earthquake focal mechanisms: GCMT NDK and ISC import, beach balls, Kaverina and Hudson "
                 "diagrams, Kagan clusters, first-motion polarity fit, GMT meca export.")


def _is_focal(data) -> bool:
    return getattr(data, "is_focal", False)


# ---------------------------------------------------------------- data
def _to_dict(d) -> dict:
    return {"nodal1": d.nodal[:, 0].tolist(), "nodal2": d.nodal[:, 1].tolist(),
            "fault_plane": d.fault_plane if isinstance(d.fault_plane, int) else list(d.fault_plane),
            "tensors": None if d.tensors is None else d.tensors.tolist(), "meta": d.meta}


def _from_dict(d: dict):
    from .datasets import FocalMechanismSet
    return FocalMechanismSet.from_planes(d["nodal1"], d["nodal2"], d["fault_plane"], d.get("tensors"),
                                         d.get("meta"))


def _setup_item(item) -> None:
    # earthquake catalogues: start with the P/T axes only (fault planes of many events clutter)
    for lyr in item.layers:
        lyr.visible = lyr.kind in ("pt_axes", "rose")


def _build_sdr(table, c, with_mag: bool):
    from .datasets import FocalMechanismSet
    f = table.float_column
    strike, dip, rake = f(c[0]), f(c[1]), f(c[2])
    if np.any((dip < 0) | (dip > 90)):
        raise ValueError(_("dips must be between 0 and 90 degrees (strike with the plane dipping to its right)"))
    if np.any((rake < -180) | (rake > 360)):
        raise ValueError(_("rakes must be between -180 and 180 (or 0-360) degrees"))
    rake = np.where(rake > 180, rake - 360, rake)
    meta = {"mw": [float(x) for x in f(c[3])]} if with_mag else None
    return FocalMechanismSet.from_planes(np.column_stack((strike % 360.0, dip, rake)), meta=meta)


# ---------------------------------------------------------------- report
def _report_rows(item) -> list:
    from collections import Counter

    from .focal import FMC_CLASSES, WSM_REGIMES, fclvd
    d = item.data
    meta = d.meta or {}
    pc = d.plane_choice
    rows = [(_("Focal mechanisms"), _("{n} events; fault planes used: nodal plane 1 for {n1}, plane 2 for {n2}").format(
        n=len(d), n1=int((pc == 1).sum()), n2=int((pc == 2).sum())))]
    if "author" in meta:
        rows.append(("  " + _("Authors"), ", ".join(f"{a} {n}" for a, n in Counter(meta["author"]).items())))
    if "mw" in meta:
        mw = np.asarray(meta["mw"], float)
        mw = mw[np.isfinite(mw)]
        rows.append(("  Mw", _("{lo} – {hi} (median {median})").format(
            lo=f"{mw.min():.1f}", hi=f"{mw.max():.1f}", median=f"{np.median(mw):.1f}")))
    if "depth" in meta:
        dep = np.asarray(meta["depth"], float)
        rows.append(("  " + _("Centroid depth (km)"), _("{lo} – {hi} (median {median})").format(
            lo=f"{dep.min():.0f}", hi=f"{dep.max():.0f}", median=f"{np.median(dep):.0f}")))
    counts = {c: d.classes.count(c) for c in FMC_CLASSES}
    rows.append(("  " + _("Rupture classes (Álvarez-Gómez 2019)"),
                 ", ".join(f"{_(FMC_CLASSES[c])} {n}" for c, n in counts.items() if n)))
    reg = [r for r, _shmax in d.wsm]
    rows.append(("  " + _("Stress regimes (Zoback 1992, WSM)"),
                 ", ".join(f"{_(WSM_REGIMES[c])} {reg.count(c)}" for c in WSM_REGIMES if reg.count(c))))
    if d.tensors is not None:
        fc = np.abs([fclvd(np.linalg.eigvalsh(M)) for M in d.tensors if np.all(np.isfinite(M))])
        rows.append(("  |fclvd| (Frohlich & Davis 1999)",
                     _("median {median}, max {max} (0 = pure double couple, 0.5 = pure CLVD)").format(
                         median=f"{np.median(fc):.2f}", max=f"{fc.max():.2f}")))
    return rows


# ---------------------------------------------------------------- interface (Qt imported only when used)
def _gui(name):
    def call(*args, **kw):
        from . import gui
        return getattr(gui, name)(*args, **kw)
    call.__name__ = name
    return call


def _panel(controller):
    from .panel import FocalPanel
    return FocalPanel(controller)


def _figure_targets(project):
    from .plot import focal_targets
    return [(it.name, it.name) for it in focal_targets(project)]


def _figure(target, project, options):
    """The panel's figure for the Figures tab: one dataset's beach balls (or
    its Kaverina, Hudson or Kagan diagram), the first page."""
    from .plot import FocalRenderer, focal_targets
    items = focal_targets(project)
    item = next((it for it in items if it.name == options.get("target")), items[0] if items else None)
    cols = int(options.get("columns", 6))
    FocalRenderer(target).draw(project, item, view=options.get("view", "balls"),
                               color_by=options.get("color_by", "class"), color="#444444",
                               tensor=options.get("tensor", "full"), columns=cols, page=0,
                               per_page=cols * max(1, int(round(cols * 0.6))), sort=options.get("sort", "time"))


def _sniff_ndk(path: Path, head: str) -> bool:
    return Path(path).suffix.lower() == ".ndk"


def _sniff_isc(path: Path, head: str) -> bool:
    from .focal import is_isc_focal
    return bool(head) and is_isc_focal(head)


def _sniff_polarities(table) -> bool:
    from .gui import looks_like_polarities
    return looks_like_polarities(table)


def _vavrycuk_layer(item, layer) -> bool:
    return (layer is not None and layer.kind == "paleostress" and layer.style.method == "vavrycuk"
            and _is_focal(item.data))


def register(api):
    from .datasets import FocalMechanismSet

    api.dataset_type(FocalMechanismSet, "focal", N_("Focal mechanisms"), to_dict=_to_dict, from_dict=_from_dict,
                     selection_vectors=lambda d: d.planes.vectors, setup_item=_setup_item, show_panel="focal")
    api.import_type("focal_sdr", N_("Focal mechanisms - strike / dip / rake (Aki & Richards)"),
                    [N_("Strike"), N_("Dip"), N_("Rake")], lambda t, c: _build_sdr(t, c, False))
    api.import_type("focal_sdr_mag", N_("Focal mechanisms - strike / dip / rake / magnitude"),
                    [N_("Strike"), N_("Dip"), N_("Rake"), N_("Magnitude")], lambda t, c: _build_sdr(t, c, True))
    api.file_reader("GCMT NDK", _sniff_ndk, lambda w, p: _gui("import_ndk")(w, str(p)),
                    filter=N_("Focal mechanisms, GCMT NDK (*.ndk)"), priority=10)
    api.file_reader("ISC Bulletin focal mechanisms (CSV)", _sniff_isc, lambda w, p: _gui("import_ndk")(w, str(p)),
                    priority=5)
    api.table_handler("First-motion polarities (azimuth, takeoff, C/D)", _sniff_polarities,
                      _gui("fit_polarities"))
    api.report_section(_report_rows, classes=[FocalMechanismSet], first=True)
    api.panel("focal", N_("Focal mechanisms"), _panel, order=60)
    api.figure_source("focal", N_("Focal mechanisms"), _figure, data_options=False, targets=_figure_targets)
    api.menu_action(N_("File"), N_("Import &focal mechanisms (GCMT NDK, ISC CSV)…"), _gui("import_ndk"), order=10)
    api.menu_action(N_("File"), N_("Fit focal mechanism to first-motion &polarities…"), _gui("fit_polarities_dialog"),
                    order=11)
    on_focal = lambda item, layer: layer is None and _is_focal(item.data)  # noqa: E731
    api.context_action("swap_plane", N_("Swap nodal planes (fault <-> auxiliary)"), on_focal,
                       lambda w, item, layer: _gui("swap_fault_plane")(w, item), order=10)
    api.context_action("kagan_clusters", N_("Datasets from Kagan clusters…"), on_focal,
                       lambda w, item, layer: _gui("datasets_from_kagan_clusters")(w, item), order=11)
    api.context_action("gmt_meca", N_("Export for GMT (meca)…"), on_focal,
                       lambda w, item, layer: _gui("export_gmt_meca")(w, item), order=12)
    api.context_action("apply_vavrycuk", N_("Use the nodal planes chosen by this inversion as fault planes"),
                       _vavrycuk_layer, _gui("apply_vavrycuk_planes"), order=10)
    api.sample_folder(N_("Seismology"), api.folder / "sample_data")
