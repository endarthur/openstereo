# Written for OpenStereo by Arthur Endlein and contributors, 2026.
# The OpenStereo authors may use, change and redistribute this code under any
# licence they choose (for example GPL-3.0-or-later, like OpenStereo itself).
"""Delaunay triangulation of points on the unit sphere (numpy + matplotlib).

The spherical Delaunay triangulation of points on a sphere is their convex
hull. Stereographic projection maps circles on the sphere to circles in the
plane, so a planar Delaunay triangulation of the points projected from a pole
``q`` gives every hull face except the few whose circumscribed circle on the
sphere contains ``q`` (the "cap" around the projection point; in the plane it
is the outside of the convex hull). The cap is then closed by triangulating
its boundary polygon in a second projection centred on ``q`` itself.

The result is computed once for a fixed node set (e.g. the +/- Fibonacci grid
used for density) and is independent of any later display rotation.
"""
from __future__ import annotations

import numpy as np
from matplotlib.tri import Triangulation

__all__ = ["triangulate_sphere", "edges_of", "far_direction", "orient_outward"]


def _rotation_to_north(q: np.ndarray) -> np.ndarray:
    """Rotation matrix R with R @ q = (0, 0, 1)."""
    q = q / np.linalg.norm(q)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(q, z)
    s = np.linalg.norm(v)
    c = float(q @ z)
    if s < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    k = v / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def far_direction(points: np.ndarray, n_candidates: int = 512, seed: int = 0) -> np.ndarray:
    """A unit vector approximately as far as possible from all ``points``
    (largest minimum angular distance among random candidates)."""
    rng = np.random.default_rng(seed)
    cand = rng.normal(size=(n_candidates, 3))
    cand /= np.linalg.norm(cand, axis=1)[:, None]
    best = np.full(n_candidates, -np.inf)
    step = max(1, 2_000_000 // max(1, len(points)))
    for s in range(0, n_candidates, step):
        best[s:s + step] = (cand[s:s + step] @ points.T).max(axis=1)
    return cand[int(np.argmin(best))]


def _stereo(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Stereographic projection from the north pole (0, 0, 1)."""
    f = 1.0 / (1.0 - p[:, 2])
    return p[:, 0] * f, p[:, 1] * f


def orient_outward(points: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Reorder triangle vertices so that (b - a) x (c - a) points outwards."""
    a, b, c = points[tris[:, 0]], points[tris[:, 1]], points[tris[:, 2]]
    flip = np.einsum("ij,ij->i", np.cross(b - a, c - a), a + b + c) < 0
    out = tris.copy()
    out[flip, 1], out[flip, 2] = tris[flip, 2], tris[flip, 1]
    return out


def edges_of(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unique undirected edges (k, 2) and the (m, 3) map triangle -> edge,
    where column j is the edge from vertex j to vertex (j + 1) % 3."""
    e = np.stack((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]), axis=1).reshape(-1, 2)
    lo, hi = e.min(axis=1), e.max(axis=1)
    n = int(hi.max()) + 1
    key, inv = np.unique(lo * n + hi, return_inverse=True)
    uniq = np.stack((key // n, key % n), axis=1)
    return uniq, inv.reshape(-1, 3)


def _boundary_loop(tris: np.ndarray) -> np.ndarray:
    """Vertex loop of the single boundary of a planar triangulation, ordered."""
    e = np.concatenate((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]))
    n = int(e.max()) + 1
    key = e.min(axis=1) * n + e.max(axis=1)
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    b = e[cnt[inv] == 1]  # directed boundary edges (keep triangle orientation)
    nxt = dict(zip(b[:, 0].tolist(), b[:, 1].tolist()))
    start = int(b[0, 0])
    loop = [start]
    v = nxt[start]
    while v != start:
        loop.append(v)
        v = nxt[v]
        if len(loop) > len(b):
            raise RuntimeError("boundary of the planar triangulation is not a single loop")
    return np.array(loop)


def _point_in_polygon(px, py, poly_x, poly_y) -> np.ndarray:
    inside = np.zeros(len(px), bool)
    n = len(poly_x)
    for i in range(n):
        x0, y0, x1, y1 = poly_x[i], poly_y[i], poly_x[(i + 1) % n], poly_y[(i + 1) % n]
        cond = (y0 > py) != (y1 > py)
        xint = x0 + (py - y0) * (x1 - x0) / np.where(y1 != y0, y1 - y0, 1.0)
        inside ^= cond & (px < xint)
    return inside


def _ear_clip(x: np.ndarray, y: np.ndarray) -> list[tuple[int, int, int]]:
    """Ear clipping of a simple polygon (indices into x, y)."""
    idx = list(range(len(x)))
    area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    sgn = 1.0 if area > 0 else -1.0
    out = []
    guard = 0
    while len(idx) > 3 and guard < 10 * len(x) ** 2:
        guard += 1
        n = len(idx)
        for k in range(n):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % n]
            cr = (x[i1] - x[i0]) * (y[i2] - y[i0]) - (y[i1] - y[i0]) * (x[i2] - x[i0])
            if cr * sgn <= 0:
                continue
            others = [j for j in idx if j not in (i0, i1, i2)]
            if others:
                ox, oy = x[others], y[others]
                d0 = (x[i1] - x[i0]) * (oy - y[i0]) - (y[i1] - y[i0]) * (ox - x[i0])
                d1 = (x[i2] - x[i1]) * (oy - y[i1]) - (y[i2] - y[i1]) * (ox - x[i1])
                d2 = (x[i0] - x[i2]) * (oy - y[i2]) - (y[i0] - y[i2]) * (ox - x[i2])
                if np.any((d0 * sgn >= 0) & (d1 * sgn >= 0) & (d2 * sgn >= 0)):
                    continue
            out.append((i0, i1, i2))
            idx.pop(k)
            break
    out.append(tuple(idx))
    return out


def triangulate_sphere(points: np.ndarray, pole: np.ndarray | None = None) -> np.ndarray:
    """Triangulate unit vectors ``points`` (n, 3) covering the whole sphere.

    Returns an (m, 3) int array of vertex indices, every triangle ordered
    counter-clockwise as seen from outside the sphere. For points in general
    position this is the spherical Delaunay triangulation (= convex hull).
    ``pole`` is the projection point; by default a direction far from all
    points is chosen.
    """
    p = np.asarray(points, float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 4:
        raise ValueError("points must be an (n >= 4, 3) array")
    p = p / np.linalg.norm(p, axis=1)[:, None]
    q = far_direction(p) if pole is None else np.asarray(pole, float) / np.linalg.norm(pole)
    R = _rotation_to_north(q)
    pr = p @ R.T
    if np.max(pr[:, 2]) > 1.0 - 1e-12:
        raise ValueError("a point coincides with the projection pole")
    x, y = _stereo(pr)
    tri = Triangulation(x, y)
    main = tri.triangles.astype(np.int64)
    # cap: polygon formed by the convex hull of the projected points. Seen
    # from the opposite pole (stereographic projection centred on q) it is a
    # star-shaped polygon around the origin; triangulate it there.
    loop = _boundary_loop(main)
    sub = pr[loop] * np.array([1.0, 1.0, -1.0])  # project from -q: mirror z
    cx, cy = _stereo(sub)
    cap = None
    if len(loop) == 3:
        cap = np.array([[0, 1, 2]])
    else:
        try:
            t2 = Triangulation(cx, cy).triangles
            mx = cx[t2].mean(axis=1)
            my = cy[t2].mean(axis=1)
            keep = _point_in_polygon(mx, my, cx, cy)
            if keep.sum() == len(loop) - 2:
                cap = t2[keep]
        except (RuntimeError, ValueError):
            cap = None
        if cap is None:
            cap = np.array(_ear_clip(cx, cy))
    tris = np.concatenate((main, loop[cap]))
    return orient_outward(p, tris)
