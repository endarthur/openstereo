# Written for OpenStereo by Arthur Endlein and contributors, 2026.
# The OpenStereo authors may use, change and redistribute this code under any
# licence they choose (for example GPL-3.0-or-later, like OpenStereo itself).
"""Per-frame rendering of precomputed 3-D contours on a stereonet.

Every frame: rotate the 3-D geometry into the display frame, clip it to the
displayed (lower, z <= 0) hemisphere, project it and push the result into
matplotlib artists created once (no ``fig.clear()``, no triangulation, no
contouring).

Conventions: x = East, y = North, z = up; ``R`` maps geographic vectors to
display vectors (d = R @ v). The primitive circle has radius 1 in both
projections. For the upper-hemisphere view the axial geometry is projected
as for the lower one and the plot is mirrored through the centre (X, Y -> -X, -Y).

Two filled-band strategies are provided:

``merged``     one compound path per band, built from the clipped iso-line
               loops joined along the primitive (few long paths).
``triangles``  every triangle clipped to every band, clipped to the hemisphere
               and drawn as a PolyCollection (thousands of tiny polygons).

and two line strategies: ``merged`` (chained polylines) and ``segments``.
"""
from __future__ import annotations

import numpy as np
from matplotlib.collections import LineCollection, PathCollection, PolyCollection
from matplotlib.path import Path

from .contour3d import BandPolygons, ContourGeometry, SphereContourer, clip_polygons

__all__ = ["project", "SphereContourArtist", "clip_loops"]

TWO_PI = 2.0 * np.pi
ARC_STEP = np.radians(1.0)


def project(d: np.ndarray, projection: str) -> np.ndarray:
    """Display-frame lower-hemisphere unit vectors (..., 3) -> (..., 2)."""
    z = np.minimum(d[..., 2], 0.0)
    if projection == "equal-area":
        f = 1.0 / np.sqrt(1.0 - z)
    elif projection == "equal-angle":
        f = 1.0 / (1.0 - z)
    else:
        raise ValueError(f"unknown projection {projection!r}")
    return np.stack((d[..., 0] * f, d[..., 1] * f), axis=-1)


def clip_loops(geom: ContourGeometry, R: np.ndarray, projection: str):
    """Rotate the loops of ``geom`` by ``R``, clip them to z <= 0 and project.

    Returns, per level index, a list of rings (closed, fully visible loops,
    (k, 2) arrays) and a list of pieces ``(a_in, a_out, xy)`` where ``xy``
    runs from the point where the loop enters the hemisphere (azimuth
    ``a_in`` on the primitive) to where it leaves it (``a_out``).
    """
    nlev = len(geom.levels)
    rings = [[] for _ in range(nlev)]
    pieces = [[] for _ in range(nlev)]
    if len(geom.points) == 0:
        return rings, pieces
    D = geom.points @ R.T
    inside = D[:, 2] <= 0.0
    XY = project(D, projection)
    nxt = geom.nxt
    nin = inside[nxt]
    exits = inside & ~nin
    entries = ~inside & nin
    crossing = exits | entries
    # crossing points on the primitive (z = 0), azimuth only
    ci = np.nonzero(crossing)[0]
    d0, d1 = D[ci], D[nxt[ci]]
    t = d0[:, 2] / (d0[:, 2] - d1[:, 2])
    pc = d0 + t[:, None] * (d1 - d0)
    ang = np.full(len(D), np.nan)
    ang[ci] = np.arctan2(pc[:, 1], pc[:, 0])
    ncross = np.bincount(geom.loop_id[ci], minlength=len(geom.start))
    any_in = np.bincount(geom.loop_id, weights=inside, minlength=len(geom.start)) > 0
    for j in np.nonzero((ncross == 0) & any_in)[0]:
        s, n = geom.start[j], geom.length[j]
        rings[geom.level_of[j]].append(XY[s:s + n])
    for j in np.nonzero(ncross > 0)[0]:
        s, n = int(geom.start[j]), int(geom.length[j])
        lev = geom.level_of[j]
        ent = np.nonzero(entries[s:s + n])[0]
        ext = np.nonzero(exits[s:s + n])[0]
        for e in ent:
            # first exit at or after the entry edge (cyclically)
            k = ext[np.searchsorted(ext, e) % len(ext)]
            if k <= e:
                k += n
            idx = (np.arange(e + 1, k + 1) % n) + s
            a_in, a_out = ang[s + e], ang[s + (k % n)]
            xy = np.empty((len(idx) + 2, 2))
            xy[0] = np.cos(a_in), np.sin(a_in)
            xy[1:-1] = XY[idx]
            xy[-1] = np.cos(a_out), np.sin(a_out)
            pieces[lev].append((a_in, a_out, xy))
    return rings, pieces


def _arc(a_from: float, a_to: float) -> np.ndarray:
    """Points of the primitive from azimuth a_from to a_to, clockwise
    (decreasing angle: the displayed hemisphere is on the left seen from outside)."""
    delta = (a_from - a_to) % TWO_PI
    n = max(1, int(np.ceil(delta / ARC_STEP)))
    a = a_from - np.linspace(0.0, delta, n + 1)
    return np.stack((np.cos(a), np.sin(a)), axis=1)


def _band_path(rings, pieces, circle_inside: bool) -> Path | None:
    """Compound path of one band from its (oriented) rings and pieces."""
    polys = list(rings)
    if pieces:
        a_in = np.array([p[0] for p in pieces])
        order = np.argsort(a_in)
        sorted_in = a_in[order]
        used = np.zeros(len(pieces), bool)
        for p0 in range(len(pieces)):
            if used[p0]:
                continue
            parts = []
            p = p0
            for _ in range(len(pieces) + 1):
                used[p] = True
                parts.append(pieces[p][2])
                a_out = pieces[p][1]
                # next entry going clockwise from a_out = largest a_in < a_out
                k = np.searchsorted(sorted_in, a_out, side="left") - 1
                q = int(order[k % len(order)])
                parts.append(_arc(a_out, pieces[q][0])[1:-1])
                p = q
                if p == p0:
                    break
            polys.append(np.concatenate(parts))
    elif circle_inside:
        polys.append(_arc(0.0, 1e-9)[:-1])
    if not polys:
        return None
    verts = np.concatenate([np.concatenate((pl, pl[:1])) for pl in polys])
    codes = np.full(len(verts), Path.LINETO, dtype=Path.code_type)
    pos = 0
    for pl in polys:
        codes[pos] = Path.MOVETO
        pos += len(pl) + 1
        codes[pos - 1] = Path.CLOSEPOLY
    return Path(verts, codes)


_EMPTY = Path(np.zeros((1, 2)))


class SphereContourArtist:
    """Filled and/or line contours of node values that follow the view rotation.

    Build once per (values, levels, style); call :meth:`update` with the view
    rotation on every frame. ``fill_mode`` is "merged" or "triangles",
    ``line_mode`` is "merged" or "segments".
    """

    def __init__(self, ax, contourer: SphereContourer, values, levels, *, cmap, norm=None,
                 filled=True, lines=True, line_color="#202020", line_width=0.5,
                 fill_mode="merged", line_mode="merged", zorder=2, extend_max=True, geometry=None):
        from matplotlib import colormaps
        from matplotlib.colors import Normalize

        self.ax = ax
        self.ctr = contourer
        self.values = np.asarray(values, float)
        self.levels = np.asarray(levels, float)
        self.fill_mode = fill_mode
        self.line_mode = line_mode
        self.cmap = colormaps[cmap] if isinstance(cmap, str) else cmap
        self.norm = norm or Normalize(self.levels[0], self.levels[-1])
        # one colour per band, as contourf: band mid-values, the open top band "over"
        nb = len(self.levels) if extend_max else len(self.levels) - 1
        mids = 0.5 * (self.levels[:-1] + self.levels[1:])
        if extend_max:
            mids = np.append(mids, np.inf)
        self.n_bands = nb
        self.band_colors = self.cmap(self.norm(np.where(np.isinf(mids), 1e250, mids)))
        self.geom = geometry if geometry is not None else contourer.contour(self.values, self.levels)
        self.fill = self.line = None
        if filled:
            if fill_mode == "merged":
                self.fill = PathCollection([_EMPTY] * nb, facecolors=self.band_colors, edgecolors="none",
                                           linewidths=0, antialiaseds=False, zorder=zorder)
            else:
                bp = contourer.band_polygons(self.values, self.levels)
                keep = bp.band < nb
                self.bpoly = BandPolygons(bp.verts[keep], bp.count[keep], bp.band[keep])
                self.fill = PolyCollection([], edgecolors="none", linewidths=0, antialiaseds=False,
                                           zorder=zorder)
            ax.add_collection(self.fill, autolim=False)
        if lines:
            if line_mode == "segments":
                segs = [contourer.segments(self.values, lv) for lv in self.levels]
                self.segs = np.concatenate(segs) if segs else np.zeros((0, 2, 3))
            self.line = LineCollection([], colors=line_color, linewidths=line_width, zorder=zorder + 0.1)
            ax.add_collection(self.line, autolim=False)

    @property
    def artists(self) -> list:
        return [a for a in (self.fill, self.line) if a is not None]

    def mappable(self):
        """Colour-bar mappable with exactly the band colours drawn (the open
        top band, values above the last level, as the "over" extension)."""
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import BoundaryNorm, ListedColormap

        nlev = len(self.levels)
        if self.n_bands >= nlev:  # n-1 bands + the open top band
            cm = ListedColormap(self.band_colors[:nlev])
            norm = BoundaryNorm(self.levels, nlev, extend="max")
        else:
            cm = ListedColormap(self.band_colors[: nlev - 1])
            norm = BoundaryNorm(self.levels, nlev - 1)
        sm = ScalarMappable(norm=norm, cmap=cm)
        sm.set_array([])
        return sm

    # ------------------------------------------------------------------
    def update(self, R, projection="equal-area", hemisphere="lower"):
        R = np.asarray(R, float)
        sign = -1.0 if hemisphere == "upper" else 1.0
        need_loops = (self.fill is not None and self.fill_mode == "merged") or \
                     (self.line is not None and self.line_mode == "merged")
        if need_loops:
            rings, pieces = clip_loops(self.geom, R, projection)
        if self.fill is not None:
            if self.fill_mode == "merged":
                self._update_merged_fill(R, rings, pieces, sign)
            else:
                self._update_triangle_fill(R, projection, sign)
        if self.line is not None:
            if self.line_mode == "merged":
                segs = [sign * np.concatenate((r, r[:1])) for lv in rings for r in lv]
                segs += [sign * p[2] for lv in pieces for p in lv]
                self.line.set_segments(segs)
            else:
                self.line.set_segments(self._clip_segments(R, projection) * sign)

    def _update_merged_fill(self, R, rings, pieces, sign):
        # value on the primitive, needed for bands with no crossing there
        p_geo = np.asarray(R).T @ np.array([1.0, 0.0, 0.0])
        v_circle = None
        paths = []
        nlev = len(self.levels)
        for b in range(self.n_bands):
            r = list(rings[b])
            pc = list(pieces[b])
            if b + 1 < nlev:
                r += [x[::-1] for x in rings[b + 1]]
                pc += [(a_out, a_in, xy[::-1]) for a_in, a_out, xy in pieces[b + 1]]
            inside = False
            if not pc:
                if v_circle is None:
                    v_circle = self.ctr.value_at(self.values, p_geo)
                lo = self.levels[b]
                hi = self.levels[b + 1] if b + 1 < nlev else np.inf
                inside = lo <= v_circle < hi
            path = _band_path(r, pc, inside)
            if path is None:
                paths.append(_EMPTY)
            else:
                paths.append(Path(path.vertices * sign, path.codes) if sign < 0 else path)
        self.fill.set_paths(paths)

    def _update_triangle_fill(self, R, projection, sign):
        bp = self.bpoly
        D = bp.verts @ R.T
        # only polygons that reach the displayed hemisphere
        zmin = np.min(np.where(np.arange(D.shape[1])[None, :] < bp.count[:, None], D[..., 2], np.inf), axis=1)
        sel = zmin <= 0.0
        P, F, n = clip_polygons(D[sel], -D[sel][..., 2], bp.count[sel], 0.0, keep_above=True)
        ok = n >= 3
        P, n, band = P[ok], n[ok], bp.band[sel][ok]
        P /= np.linalg.norm(P, axis=-1, keepdims=True).clip(1e-300)
        last = P[np.arange(len(P)), n - 1]
        slot = np.arange(P.shape[1])[None, :]
        P = np.where((slot >= n[:, None])[..., None], last[:, None, :], P)
        XY = project(P, projection) * sign
        self.fill.set_verts(XY)
        self.fill.set_facecolor(self.band_colors[band])

    def _clip_segments(self, R, projection):
        S = self.segs @ R.T  # (k, 2, 3)
        z0, z1 = S[:, 0, 2], S[:, 1, 2]
        in0, in1 = z0 <= 0, z1 <= 0
        keep = in0 | in1
        S, z0, z1, in0, in1 = S[keep], z0[keep], z1[keep], in0[keep], in1[keep]
        cr = in0 != in1
        if cr.any():
            t = z0[cr] / (z0[cr] - z1[cr])
            pc = S[cr, 0] + t[:, None] * (S[cr, 1] - S[cr, 0])
            pc[:, 2] = 0.0
            pc /= np.linalg.norm(pc, axis=1, keepdims=True)
            out_end = np.where(in0[cr], 1, 0)
            S[np.nonzero(cr)[0], out_end] = pc
        return project(S, projection)
