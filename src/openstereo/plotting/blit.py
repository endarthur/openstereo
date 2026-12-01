"""Rotation drag without redrawing the figure ("blitting").

At the start of a drag the renderer has just made a full draw. The artists
that registered an update function (:meth:`StereonetRenderer.mover`) are
marked animated; the other view-dependent artists (labels, arrows, maps that
cannot be moved cheaply) are hidden, and the drafts registered for those
maps (:meth:`StereonetRenderer.draft`) are built in their place; the
view-dependent decorations of the net (horizontal-plane trace, vertical,
cardinal letters) are replaced by animated ones. The static background (net grid, legend, colour bar) is then
captured once. Each frame restores it, moves the animated artists to the new
view and draws only them. After the drag a normal full draw replaces all of
this, so the final figure is the renderer's own.

Based on the blitting proof of concept by Arthur Endlein and contributors
(``sphere_contour_live`` plugin for OpenStereo 3.0.0a36, 2026), contributed
to OpenStereo. Needs a canvas with ``copy_from_bbox``/``restore_region``/
``blit`` (Agg-based canvases, including Qt's).
"""
from __future__ import annotations

import numpy as np
from matplotlib import patheffects

from ..core.geometry import cardinal_points, lower_great_circles
from ..i18n import _
from .stereonet import CARDINAL_LABELS, GRID_Z, StereonetRenderer, view_from_settings

__all__ = ["BlitDrag"]


class BlitDrag:
    def __init__(self, renderer: StereonetRenderer, canvas):
        self.r = renderer
        self.ax = renderer.ax
        self.fig = renderer.fig
        self.canvas = canvas
        self.moving: list = []
        self.updaters: list = []
        for artist, fn in renderer.movers:
            self.moving.append(artist)
            self.updaters.append(fn)
        for factory in renderer.drafts:  # stand-ins for hidden maps, built now
            for artist, fn in factory():
                self.moving.append(artist)
                self.updaters.append(fn)
        self._net_movers(renderer.vs)
        if renderer.primitive is not None:  # keeps the edge of moving fills clean
            self.moving.append(renderer.primitive)
        for a in self.moving:
            a.set_animated(True)
        for a in renderer.drag_hidden:
            a.set_visible(False)
        self.moving.sort(key=lambda a: a.get_zorder())
        canvas.draw()
        self.bg = canvas.copy_from_bbox(self.fig.bbox)

    def alive(self) -> bool:
        """False once the figure was redrawn (the captured artists are gone)."""
        return self.r.ax is self.ax and self.ax.figure is self.fig

    def _net_movers(self, vs):
        ax = self.ax
        (hz,) = ax.plot([], [], color="#555555", lw=0.9, ls="--", zorder=GRID_Z + 1)
        (vt,) = ax.plot([], [], marker="+", color="#555555", ms=10, ls="none", zorder=GRID_Z + 1)
        up = np.array([[0.0, 0.0, 1.0]])
        down = np.array([0.0, 0.0, -1.0])
        self._add(hz, lambda vw: hz.set_data(*lower_great_circles(up, vw)))
        self._add(vt, lambda vw: vt.set_data(*(np.atleast_1d(c) for c in vw.project_axes(down))))
        if vs is not None and vs.cardinal:
            texts = {}
            for name in "NESW":
                t = ax.text(0, 0, _(CARDINAL_LABELS[name]), ha="center", va="center", fontsize=vs.font_size, fontweight="bold",
                            color="#404040", zorder=600)
                t.set_path_effects([patheffects.withStroke(linewidth=3, foreground="white")])
                texts[name] = t
                self.moving.append(t)

            def update(vw):
                for name, pos in cardinal_points(vw).items():
                    t = texts[name]
                    t.set_visible(pos is not None)
                    if pos is not None:
                        t.set_position(pos)
            self.updaters.append(update)

    def _add(self, artist, fn):
        self.moving.append(artist)
        self.updaters.append(fn)

    def frame(self, view_settings):
        """Move the animated artists to the view and blit them over the background."""
        vw = view_from_settings(view_settings)
        self.r.view = vw
        for fn in self.updaters:
            fn(vw)
        self.canvas.restore_region(self.bg)
        for a in self.moving:
            if a.get_visible():
                self.ax.draw_artist(a)
        self.canvas.blit(self.fig.bbox)
