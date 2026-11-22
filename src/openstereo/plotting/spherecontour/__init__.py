"""Contours computed once on the sphere and re-projected for every view.

Density (and right-dihedra) values live on a fixed set of Fibonacci nodes,
independent of the view rotation. Instead of re-triangulating the projected
nodes and running ``tricontourf`` for every frame, the ±nodes are
triangulated once on the sphere (:mod:`.spherical_tri`), iso-lines and band
outlines are traced once in 3-D (:mod:`.contour3d`), and each view only
rotates, clips to the displayed hemisphere and projects that geometry
(:mod:`.render`). Interpolation is linear on the flat 3-D triangles, so the
contours do not change shape while the net rotates.

Written by Arthur Endlein and contributors (2026) as a prototype and a test
plugin for OpenStereo 3.0.0a36, contributed to OpenStereo; adapted here as
the stereonet's contouring engine.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np

from .contour3d import ContourGeometry, SphereContourer
from .render import SphereContourArtist
from .spherical_tri import triangulate_sphere

__all__ = ["contour_artist", "SphereContourArtist"]

_TRI_CACHE: dict[int, tuple[np.ndarray, SphereContourer]] = {}  # n nodes -> (nodes, contourer)
_GEOM_CACHE: "OrderedDict[tuple, tuple[np.ndarray, ContourGeometry]]" = OrderedDict()
_GEOM_CACHE_SIZE = 32


def contourer_for(nodes: np.ndarray) -> SphereContourer:
    """Triangulation of the ±nodes, cached per node set."""
    nodes = np.asarray(nodes, float)
    hit = _TRI_CACHE.get(len(nodes))
    if hit is not None and np.array_equal(hit[0], nodes):
        return hit[1]
    pts = np.vstack((nodes, -nodes))
    c = SphereContourer(pts, triangulate_sphere(pts))
    _TRI_CACHE[len(nodes)] = (nodes.copy(), c)
    return c


def geometry_for(contourer: SphereContourer, values: np.ndarray, levels: np.ndarray) -> ContourGeometry:
    """Marching-triangles geometry of (values at the ±nodes, levels), cached.

    The key holds the values themselves (a digest of their bytes), so a
    changed density never reuses old contours."""
    vals = np.ascontiguousarray(values, float)
    key = (id(contourer), vals.shape, hash(vals.tobytes()), tuple(np.round(levels, 12)))
    hit = _GEOM_CACHE.get(key)
    if hit is not None and np.array_equal(hit[0], vals):
        _GEOM_CACHE.move_to_end(key)
        return hit[1]
    geom = contourer.contour(vals, levels)
    _GEOM_CACHE[key] = (vals.copy(), geom)
    while len(_GEOM_CACHE) > _GEOM_CACHE_SIZE:
        _GEOM_CACHE.popitem(last=False)
    return geom


def contour_artist(ax, nodes, values, levels, *, cmap, filled, lines, line_color, line_width,
                   zorder, extend_max=True) -> SphereContourArtist:
    """A :class:`SphereContourArtist` for node values (one hemisphere of
    axial nodes; the antipodes get the same values)."""
    ctr = contourer_for(nodes)
    vals = np.concatenate((values, values))
    geom = geometry_for(ctr, vals, np.asarray(levels, float))
    return SphereContourArtist(ax, ctr, vals, levels, cmap=cmap, filled=filled, lines=lines,
                               line_color=line_color, line_width=line_width, zorder=zorder,
                               extend_max=extend_max, geometry=geom)
