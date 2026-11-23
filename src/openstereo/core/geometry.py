"""Curves on the sphere (great circles, small circles, net grid) and their
projection to plot coordinates for a given :class:`~openstereo.core.projection.View`.

Curves are generated in 3-D and projected afterwards, so the same code works
for both projections, both hemispheres and any display rotation. Polylines
that cross the primitive are split exactly at the crossing (no gaps at the
edge of the net) and separated by NaN, which matplotlib draws as breaks.
"""
from __future__ import annotations

import numpy as np

from .orientation import line_to_vector, normalize
from .projection import View

__all__ = [
    "great_circle_points",
    "small_circle_points",
    "project_polylines",
    "lower_great_circles",
    "net_grid_polylines",
    "plane_intersection",
]

_UP = np.array([0.0, 0.0, 1.0])


def _perpendicular_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors perpendicular to each axis (shape (N, 3) each)."""
    axis = normalize(np.atleast_2d(axis))
    ref = np.where(np.abs(axis[:, 2:3]) > 0.9, np.array([[1.0, 0.0, 0.0]]), _UP[None, :])
    u = normalize(np.cross(axis, ref))
    w = np.cross(axis, u)
    return u, w


def great_circle_points(normals: np.ndarray, n: int = 361) -> np.ndarray:
    """Full great circles perpendicular to ``normals``. Returns (N, n, 3)."""
    u, w = _perpendicular_basis(normals)
    t = np.linspace(0.0, 2.0 * np.pi, n)
    return u[:, None, :] * np.cos(t)[None, :, None] + w[:, None, :] * np.sin(t)[None, :, None]


def small_circle_points(axes: np.ndarray, half_angles_deg, n: int = 361) -> np.ndarray:
    """Cones of half-angle ``alpha`` around ``axes``. Returns (N, n, 3)."""
    axes = normalize(np.atleast_2d(axes))
    alpha = np.radians(np.broadcast_to(np.asarray(half_angles_deg, float), (axes.shape[0],)))
    u, w = _perpendicular_basis(axes)
    t = np.linspace(0.0, 2.0 * np.pi, n)
    ring = u[:, None, :] * np.cos(t)[None, :, None] + w[:, None, :] * np.sin(t)[None, :, None]
    return (
        axes[:, None, :] * np.cos(alpha)[:, None, None]
        + ring * np.sin(alpha)[:, None, None]
    )


def lower_great_circles(normals: np.ndarray, view: View, n: int = 181) -> tuple[np.ndarray, np.ndarray]:
    """Lower-hemisphere half of the great circles of planes with the given
    normals, in the display frame of ``view``. Exact end points on the
    primitive. Returns X, Y with NaN separators (fast path for many planes)."""
    nd = view.to_display(normalize(np.atleast_2d(normals)))
    # horizontal line of the plane in the display frame
    h = np.cross(_UP[None, :], nd)
    hn = np.linalg.norm(h, axis=1)
    horizontal_plane = hn < 1e-12
    h[horizontal_plane] = [1.0, 0.0, 0.0]
    h = h / np.linalg.norm(h, axis=1, keepdims=True)
    d = np.cross(nd, h)
    # make d point downwards (lower hemisphere)
    d = np.where((d[:, 2] > 0.0)[:, None], -d, d)
    t = np.linspace(0.0, np.pi, n)
    pts = h[:, None, :] * np.cos(t)[None, :, None] + d[:, None, :] * np.sin(t)[None, :, None]
    X, Y = view.project_display_lower(pts)
    nan = np.full((X.shape[0], 1), np.nan)
    return np.hstack((X, nan)).ravel(), np.hstack((Y, nan)).ravel()


def project_polylines(polylines: np.ndarray, view: View, axial: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Project 3-D polylines (N, n, 3) in geographic coordinates.

    With ``axial=True`` the parts of the curve in the upper hemisphere are
    replaced by their antipodes (correct for cones around axial data, e.g.
    confidence cones). With ``axial=False`` they are dropped.
    """
    polylines = np.asarray(polylines, float)
    if polylines.ndim == 2:
        polylines = polylines[None]
    out_x: list[np.ndarray] = []
    out_y: list[np.ndarray] = []
    for poly in polylines:
        d = view.to_display(poly)
        segments = _split_at_primitive(d)
        for seg, upper in segments:
            if upper:
                if not axial:
                    continue
                seg = -seg
            X, Y = view.project_display_lower(seg)
            out_x.extend((X, [np.nan]))
            out_y.extend((Y, [np.nan]))
    if not out_x:
        return np.array([]), np.array([])
    return np.concatenate(out_x), np.concatenate(out_y)


def project_direction_polylines(polylines: np.ndarray, view: View):
    """Project 3-D curves around *vectors* (e.g. alpha95 cones of
    paleomagnetic means). Parts in the displayed hemisphere and parts in the
    other one (mirrored through the horizontal, drawn dashed by convention)
    are returned separately: ((X, Y) shown, (X, Y) mirrored)."""
    polylines = np.asarray(polylines, float)
    if polylines.ndim == 2:
        polylines = polylines[None]
    upper_view = view.hemisphere == "upper"
    out = {True: ([], []), False: ([], [])}
    for poly in polylines:
        d = view.to_display(poly)
        for seg, upper in _split_at_primitive(d):
            shown = upper == upper_view
            m = seg.copy()
            m[:, 2] = -np.abs(m[:, 2])
            X, Y = view.proj.forward(m)
            out[shown][0].extend((X, [np.nan]))
            out[shown][1].extend((Y, [np.nan]))
    cat = lambda a: np.concatenate(a) if a else np.array([])  # noqa: E731
    return (cat(out[True][0]), cat(out[True][1])), (cat(out[False][0]), cat(out[False][1]))


def _split_at_primitive(d: np.ndarray) -> list[tuple[np.ndarray, bool]]:
    """Split a display-frame polyline where it crosses z = 0. Each segment is
    returned with a flag telling whether it lies in the upper hemisphere.
    The exact crossing point is appended to both neighbouring segments."""
    z = d[:, 2]
    upper = z > 0.0
    segments: list[tuple[np.ndarray, bool]] = []
    start = 0
    current: list[np.ndarray] = [d[0]]
    for i in range(1, len(d)):
        if upper[i] != upper[i - 1]:
            # interpolate the crossing on the chord and renormalise
            t = z[i - 1] / (z[i - 1] - z[i])
            c = d[i - 1] + t * (d[i] - d[i - 1])
            c = c / np.linalg.norm(c)
            c[2] = 0.0
            current.append(c)
            segments.append((np.array(current), bool(upper[i - 1])))
            current = [c, d[i]]
            start = i
        else:
            current.append(d[i])
    segments.append((np.array(current), bool(upper[start] if start < len(d) else upper[-1])))
    # merge last and first segment of a closed curve if they are on the same side
    if (
        len(segments) > 1
        and np.allclose(d[0], d[-1])
        and segments[0][1] == segments[-1][1]
    ):
        merged = np.vstack((segments[-1][0], segments[0][0][1:]))
        segments = [(merged, segments[0][1])] + segments[1:-1]
    return segments


def net_grid_polylines(spacing_deg: float, n: int = 181) -> np.ndarray:
    """Meridional net (great circles striking N-S, small circles about the
    N-S axis), as used in classic Schmidt/Wulff nets. Returns (M, n, 3)."""
    if spacing_deg <= 0 or spacing_deg > 90:
        raise ValueError("grid spacing must be in (0, 90] degrees")
    curves = []
    t = np.radians(np.linspace(-90.0, 90.0, n))
    north = np.array([0.0, 1.0, 0.0])
    # great circles through N and S poles of the net, dipping E or W
    for dip in np.arange(spacing_deg, 90.0, spacing_deg):
        for sign in (1.0, -1.0):
            dd = np.radians(90.0 if sign > 0 else 270.0)
            dipv = np.array([np.cos(np.radians(dip)) * np.sin(dd), 0.0, -np.sin(np.radians(dip))])
            pts = north[None] * np.sin(t)[:, None] + dipv[None] * np.cos(t)[:, None]
            curves.append(pts)
    # vertical N-S plane
    pts = north[None] * np.sin(t)[:, None] + np.array([0.0, 0.0, -1.0])[None] * np.cos(t)[:, None]
    curves.append(pts)
    # small circles about the N-S axis
    for ang in np.arange(spacing_deg, 90.0, spacing_deg):
        for axis in (north, -north):
            a = np.radians(ang)
            pts = axis[None] * np.cos(a) + np.sin(a) * (
                np.array([1.0, 0.0, 0.0])[None] * np.sin(t)[:, None]
                + np.array([0.0, 0.0, -1.0])[None] * np.cos(t)[:, None]
            )
            curves.append(pts)
    # horizontal E-W line (the equator of the net)
    east = np.array([1.0, 0.0, 0.0])
    pts = east[None] * np.sin(t)[:, None] + np.array([0.0, 0.0, -1.0])[None] * np.cos(t)[:, None]
    curves.append(pts)
    return np.array(curves)


def plane_intersection(n1: np.ndarray, n2: np.ndarray) -> np.ndarray:
    """Intersection lines of planes with normals n1, n2 (lower hemisphere).
    Raises for (nearly) parallel planes."""
    c = np.cross(n1, n2)
    norm = np.linalg.norm(c, axis=-1)
    if np.any(norm < 1e-10):
        raise ValueError("parallel planes have no unique intersection")
    c = c / norm[..., None]
    return np.where((c[..., 2] > 0.0)[..., None], -c, c)


def cardinal_points(view: View) -> dict[str, tuple[float, float] | None]:
    """Plot position of N, E, S, W for the current view (None if hidden)."""
    # A cardinal point is a horizontal *direction*: it is shown only while the
    # rotation keeps it in the displayed hemisphere. In the upper hemisphere
    # the net is seen from above, so the direction itself (not its antipode)
    # plots at its azimuth: project the downward antipode and reflect it.
    upper = view.hemisphere == "upper"
    out: dict[str, tuple[float, float] | None] = {}
    for name, az in (("N", 0.0), ("E", 90.0), ("S", 180.0), ("W", 270.0)):
        v = line_to_vector(az, 0.0)
        d = view.to_display(v)
        if upper:
            d = -d
        if d[2] > 1e-6:  # rotated into the hidden hemisphere - not visible
            out[name] = None
            continue
        X, Y = view.project_display_lower(d)
        out[name] = (float(X), float(Y))
    return out
