"""Figures: compose publication figures in millimetres, with stereonets,
roses, fabric diagrams, the 3-D view, paleostress and the plots of other
plugins on one page, beside text, keys, tables, images and maps (a port of
``@gcu/compo``). Export to PDF, SVG, EPS, PNG, TIFF and PGF.

Files: model.py (pages and frames, no Qt nor matplotlib), draw.py
(matplotlib), panel.py (the tab), icons.py. The figures are kept in the project (``project.extra("figures")``).
"""
# Written for OpenStereo by Arthur Endlein and contributors, 2026.
# The OpenStereo authors may use, change and redistribute this code under any
# licence they choose (for example GPL-3.0-or-later, like OpenStereo itself).
from __future__ import annotations

from openstereo.i18n import N_

NAME = N_("Figures")
VERSION = "1.0"
API_VERSION = 2
DESCRIPTION = N_("Compose publication figures in millimetres: plots of the project, text, keys, tables, images "
                 "and maps on one page; export to PDF, SVG, EPS, PNG, TIFF and PGF.")

# the base program's plots (other plugins register theirs with api.figure_source)
BASE_SOURCES = (("stereonet", N_("Stereonet"), {"keys_option": True}),
                ("rose", N_("Rose diagram"), {"keys_option": True}),
                ("fabric", N_("Fabric diagrams"), {}),
                ("3d", N_("3D"), {}),
                ("paleostress", N_("Paleostress"), {"targets": "paleostress"}))


def _save(figures):
    return [f.to_dict() for f in figures]


def _load(saved):
    from .model import Figure
    return [Figure.from_dict(d) for d in saved]


def _panel(controller):
    from .panel import FigurePanel
    return FigurePanel(controller)


def _draw(key):
    def draw(target, project, options):
        from .draw import BASE_DRAW
        BASE_DRAW[key](target, project, options)
    return draw


def _paleostress_targets(project):
    from .draw import _paleostress_targets as targets
    return targets(project)


def register(api):
    api.project_data("figures", list, save=_save, load=_load)
    api.panel("figures", N_("Figures"), _panel, order=900)
    for key, title, kw in BASE_SOURCES:
        if kw.get("targets") == "paleostress":
            kw = dict(kw, targets=_paleostress_targets)
        api.figure_source(key, title, _draw(key), **kw)
