# Written for OpenStereo by Arthur Endlein and contributors, 2026.
# The OpenStereo authors may use, change and redistribute this code under any
# licence they choose (for example GPL-3.0-or-later, like OpenStereo itself).
"""Marching triangles on a triangulated unit sphere.

Values are given at the vertices of a closed, outward-oriented triangulation
(see :mod:`spherical_tri`) and are linear on each flat triangle; a point of
the sphere takes the value of the flat triangle point on the same ray.

* :meth:`SphereContourer.isolines` -- iso-lines of one level as closed,
  oriented 3-D polylines. On a closed surface every iso-line is a closed loop;
  the loops are oriented so that values >= level lie on their left (seen from
  outside the sphere).
* :meth:`SphereContourer.contour` -- loops of all levels in one flat array,
  ready for per-frame rotation/clipping. A filled band {lo <= f < hi} is the
  region bounded by the loops of ``lo`` (as they are) and the loops of ``hi``
  (reversed), so filled bands need no extra geometry.
* :meth:`SphereContourer.band_polygons` -- the alternative "many small
  polygons" representation: every triangle clipped to every band.
* :meth:`SphereContourer.segments` -- iso-lines as unchained 3-D segments.

All of this depends only on the node values, not on the view rotation, so it
is computed once and reused for every rotation-drag frame.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .spherical_tri import edges_of

__all__ = ["SphereContourer", "ContourGeometry", "BandPolygons", "clip_polygons"]


def _normalize(p: np.ndarray) -> np.ndarray:
    return p / np.linalg.norm(p, axis=-1, keepdims=True)


@dataclass
class ContourGeometry:
    """Iso-line loops of all levels, flattened.

    ``points`` (N, 3) are the loop vertices; loop ``j`` occupies
    ``points[start[j]:start[j] + length[j]]`` and belongs to level index
    ``level_of[j]``. ``nxt[i]`` is the index of the vertex following ``i`` in
    its (closed) loop. Bands are numbered 0 .. len(levels) - 1, band ``b``
    being [levels[b], levels[b + 1]) and the last one [levels[-1], inf).
    """

    levels: np.ndarray
    points: np.ndarray
    start: np.ndarray
    length: np.ndarray
    level_of: np.ndarray
    nxt: np.ndarray = field(init=False)

    def __post_init__(self):
        idx = np.arange(len(self.points))
        loop_id = np.repeat(np.arange(len(self.start)), self.length)
        nxt = idx + 1
        if len(self.start):
            last = self.start + self.length - 1
            nxt[last] = self.start
        self.nxt = nxt
        self.loop_id = loop_id

    def loops(self, level_index: int) -> list[np.ndarray]:
        return [self.points[s:s + n] for s, n, k in zip(self.start, self.length, self.level_of)
                if k == level_index]


@dataclass
class BandPolygons:
    """Small convex-ish polygons (one per triangle and band), padded to
    ``verts.shape[1]`` vertices; ``count`` is the number of real vertices."""

    verts: np.ndarray  # (k, mv, 3), unit vectors
    count: np.ndarray  # (k,)
    band: np.ndarray  # (k,) band index


def clip_polygons(P: np.ndarray, F: np.ndarray, n: np.ndarray, level: float, keep_above: bool):
    """Sutherland-Hodgman clip of a batch of polygons by a scalar field.

    ``P`` (k, mv, d) vertices, ``F`` (k, mv) scalar at the vertices, ``n``
    (k,) vertex counts. Keeps the part where F >= level (``keep_above``) or
    F < level. The field is interpolated linearly along the edges (so the
    clipped boundary points have F == level). Returns (P', F', n') with
    mv + 1 vertex slots; polygons may come back with n' < 3 (empty).
    """
    k, mv, d = P.shape
    out_P = np.zeros((k, mv + 1, d))
    out_F = np.zeros((k, mv + 1))
    pos = np.zeros(k, np.int64)
    rows = np.arange(k)
    ins = (F >= level) if keep_above else (F < level)
    for i in range(mv):
        valid = i < n
        j = np.where(i + 1 < n, i + 1, 0)
        cin = ins[:, i]
        nin = ins[rows, j]
        emit = valid & cin
        r = rows[emit]
        out_P[r, pos[emit]] = P[r, i]
        out_F[r, pos[emit]] = F[r, i]
        pos += emit
        cross = valid & (cin != nin)
        r = rows[cross]
        f0, f1 = F[r, i], F[r, j[cross]]
        t = (level - f0) / (f1 - f0)
        out_P[r, pos[cross]] = P[r, i] + t[:, None] * (P[r, j[cross]] - P[r, i])
        out_F[r, pos[cross]] = level
        pos += cross
    return out_P, out_F, pos


class SphereContourer:
    """Contouring of vertex values on a fixed spherical triangulation."""

    def __init__(self, vertices: np.ndarray, triangles: np.ndarray):
        self.V = np.asarray(vertices, float)
        self.T = np.asarray(triangles, np.int64)
        self.E, self.TE = edges_of(self.T)
        self._Minv = None

    # ------------------------------------------------------------ iso-lines
    def _crossings(self, f: np.ndarray, level: float):
        """Oriented segments of one level as pairs of edge ids, and the point
        on every edge (only meaningful on crossing edges)."""
        s = f >= level
        E0, E1 = self.E[:, 0], self.E[:, 1]
        cross = s[E0] != s[E1]
        pts = np.zeros((len(self.E), 3))
        e = np.nonzero(cross)[0]
        a, b = E0[e], E1[e]
        t = (level - f[a]) / (f[b] - f[a])
        pts[e] = _normalize(self.V[a] + t[:, None] * (self.V[b] - self.V[a]))
        st = s[self.T]
        cnt = st.sum(axis=1)
        sel = np.nonzero((cnt == 1) | (cnt == 2))[0]
        st, cnt = st[sel], cnt[sel]
        lone = np.where(cnt == 1, np.argmax(st, axis=1), np.argmin(st, axis=1))
        te = self.TE[sel]
        ab = te[np.arange(len(sel)), lone]  # edge lone -> lone + 1
        ca = te[np.arange(len(sel)), (lone + 2) % 3]  # edge lone + 2 -> lone
        # with the triangle counter-clockwise (outside view), walking from the
        # point on ab to the point on ca leaves the lone vertex on the left
        frm = np.where(cnt == 1, ab, ca)
        to = np.where(cnt == 1, ca, ab)
        return frm, to, pts

    def segments(self, values: np.ndarray, level: float) -> np.ndarray:
        """Unchained iso-line segments of one level, (k, 2, 3)."""
        frm, to, pts = self._crossings(np.asarray(values, float), level)
        return np.stack((pts[frm], pts[to]), axis=1)

    def isolines(self, values: np.ndarray, level: float) -> list[np.ndarray]:
        """Closed iso-line loops of one level (list of (k, 3) arrays, the
        first point is not repeated). Values >= level lie on the left."""
        frm, to, pts = self._crossings(np.asarray(values, float), level)
        if len(frm) == 0:
            return []
        nxt = np.full(len(self.E), -1, np.int64)
        nxt[frm] = to
        visited = np.zeros(len(self.E), bool)
        loops = []
        nxt_l = nxt.tolist()
        for e0 in frm.tolist():
            if visited[e0]:
                continue
            chain = [e0]
            visited[e0] = True
            e = nxt_l[e0]
            while e != e0:
                if e < 0 or visited[e]:
                    raise RuntimeError("iso-line is not closed: triangulation not a closed manifold?")
                chain.append(e)
                visited[e] = True
                e = nxt_l[e]
            loop = pts[chain]
            # drop consecutive duplicates (level exactly at a vertex)
            keep = np.ones(len(loop), bool)
            keep[1:] = np.any(loop[1:] != loop[:-1], axis=1)
            loop = loop[keep]
            if len(loop) >= 2:
                loops.append(loop)
        return loops

    def contour(self, values: np.ndarray, levels) -> ContourGeometry:
        levels = np.asarray(levels, float)
        pts, start, length, level_of = [], [], [], []
        n = 0
        for i, lv in enumerate(levels):
            for loop in self.isolines(values, lv):
                pts.append(loop)
                start.append(n)
                length.append(len(loop))
                level_of.append(i)
                n += len(loop)
        P = np.concatenate(pts) if pts else np.zeros((0, 3))
        return ContourGeometry(levels, P, np.array(start, np.int64), np.array(length, np.int64),
                               np.array(level_of, np.int64))

    # ------------------------------------------------------------- bands
    def band_polygons(self, values: np.ndarray, levels) -> BandPolygons:
        """Every triangle clipped to every band (small polygons)."""
        f = np.asarray(values, float)
        levels = np.asarray(levels, float)
        P0 = self.V[self.T]
        F0 = f[self.T]
        n0 = np.full(len(self.T), 3)
        fmin, fmax = F0.min(axis=1), F0.max(axis=1)
        out_v, out_n, out_b = [], [], []
        mv = 6  # 3 + one per clip, + 1 spare for the hemisphere clip later
        for b in range(len(levels)):
            lo = levels[b]
            hi = levels[b + 1] if b + 1 < len(levels) else np.inf
            sel = (fmax >= lo) & (fmin < hi)
            P, F, n = P0[sel], F0[sel], n0[sel]
            if np.isfinite(lo):
                P, F, n = clip_polygons(P, F, n, lo, keep_above=True)
            if np.isfinite(hi):
                P, F, n = clip_polygons(P, F, n, hi, keep_above=False)
            ok = n >= 3
            P, n = P[ok], n[ok]
            pad = np.zeros((len(P), mv, 3))
            pad[:, :P.shape[1]] = P[:, :mv]
            out_v.append(pad)
            out_n.append(n)
            out_b.append(np.full(len(P), b))
        V = np.concatenate(out_v)
        cnt = np.concatenate(out_n)
        # pad with the last real vertex and put everything on the sphere
        slot = np.arange(mv)[None, :]
        last = V[np.arange(len(V)), cnt - 1]
        V = np.where((slot >= cnt[:, None])[..., None], last[:, None, :], V)
        return BandPolygons(_normalize(V), cnt, np.concatenate(out_b))

    # ------------------------------------------------------------- values
    def value_at(self, values: np.ndarray, p: np.ndarray) -> float:
        """Value of the piecewise-linear field at the unit vector ``p``."""
        if self._Minv is None:
            M = np.transpose(self.V[self.T], (0, 2, 1))  # columns are A, B, C
            self._Minv = np.linalg.inv(M)
        w = self._Minv @ np.asarray(p, float)
        ok = np.all(w >= -1e-12, axis=1)
        t = int(np.argmax(ok))
        if not ok[t]:
            t = int(np.argmax(w.min(axis=1)))
        wt = w[t] / w[t].sum()
        return float(wt @ np.asarray(values, float)[self.T[t]])
