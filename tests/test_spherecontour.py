# Written for OpenStereo by Arthur Endlein and contributors, 2026.
# The OpenStereo authors may use, change and redistribute this code under any
# licence they choose (for example GPL-3.0-or-later, like OpenStereo itself).
"""Contours on the sphere (plotting.spherecontour): triangulation validity,
iso-line correctness, band areas. Adapted from the prototype tests."""
import numpy as np
import pytest

import matplotlib  # noqa: E402

matplotlib.use("Agg")
from matplotlib.figure import Figure  # noqa: E402

from openstereo.plotting.spherecontour.spherical_tri import edges_of, triangulate_sphere  # noqa: E402
from openstereo.plotting.spherecontour.contour3d import SphereContourer  # noqa: E402
from openstereo.plotting.spherecontour.render import SphereContourArtist  # noqa: E402


def fib_hemi(n):
    """Lower-hemisphere Fibonacci nodes (same construction as OS3's grid)."""
    i = np.arange(n) + 0.5
    z = -i / n
    r = np.sqrt(1 - z * z)
    phi = np.pi * (3 - np.sqrt(5)) * i
    return np.stack((r * np.cos(phi), r * np.sin(phi), z), axis=1)


def rot(axis, deg):
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    a = np.radians(deg)
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def axial_field(P, centres, k):
    """Sum of axial Fisher kernels (symmetric under v -> -v)."""
    C = np.asarray(centres, float)
    C /= np.linalg.norm(C, axis=1)[:, None]
    return np.exp(k * (np.abs(P @ C.T) - 1)).sum(axis=1)


def solid_angle(a, b, c):
    """Signed solid angle of spherical triangles (Van Oosterom & Strackee)."""
    num = np.einsum("...i,...i->...", a, np.cross(b, c))
    den = 1 + np.einsum("...i,...i->...", a, b) + np.einsum("...i,...i->...", b, c) \
        + np.einsum("...i,...i->...", c, a)
    return 2 * np.arctan2(num, den)


# ------------------------------------------------------------ fixtures
@pytest.fixture(scope="module", params=[500, 2000])
def mesh(request):
    nodes = fib_hemi(request.param)
    P = np.vstack((nodes, -nodes))
    return P, triangulate_sphere(P)


@pytest.fixture(scope="module")
def field():
    nodes = fib_hemi(1000)
    P = np.vstack((nodes, -nodes))
    T = triangulate_sphere(P)
    # a broad maximum, a sharp one near the horizontal, a girdle-ish pair
    centres = [[0.2, 0.3, -0.9], [1.0, 0.1, -0.05], [-0.4, 0.8, -0.3], [-0.5, 0.7, -0.5]]
    f = axial_field(P, centres, 12.0)
    levels = np.linspace(0.0, f.max(), 9)
    return P, T, f, levels


# --------------------------------------------------------- triangulation
def test_euler_and_manifold(mesh):
    P, T = mesh
    E, TE = edges_of(T)
    assert len(P) - len(E) + len(T) == 2
    # every edge shared by exactly two triangles, all vertices used
    assert np.all(np.bincount(TE.ravel(), minlength=len(E)) == 2)
    assert len(np.unique(T)) == len(P)
    # each directed edge appears once (consistent orientation)
    d = np.concatenate((T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]))
    assert len(np.unique(d[:, 0] * len(P) + d[:, 1])) == len(d)


def test_ccw_outward(mesh):
    P, T = mesh
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    n = np.cross(b - a, c - a)
    assert np.all(np.einsum("ij,ij->i", n, a + b + c) > 0)
    # total solid angle of the closed surface
    assert np.isclose(solid_angle(a, b, c).sum(), 4 * np.pi, rtol=1e-9)


def test_matches_convex_hull(mesh):
    scipy_spatial = pytest.importorskip("scipy.spatial")
    P, T = mesh
    h = scipy_spatial.ConvexHull(P)
    ours = {tuple(t) for t in np.sort(T, axis=1)}
    ref = {tuple(t) for t in np.sort(h.simplices, axis=1)}
    assert ours == ref


def test_random_points():
    rng = np.random.default_rng(3)
    P = rng.normal(size=(3000, 3))
    P /= np.linalg.norm(P, axis=1)[:, None]
    T = triangulate_sphere(P)
    E, _ = edges_of(T)
    assert len(P) - len(E) + len(T) == 2


# --------------------------------------------------------------- contours
def test_isoline_values_and_orientation(field):
    P, T, f, levels = field
    ctr = SphereContourer(P, T)
    n_loops = 0
    for lv in levels[1:-1]:
        loops = ctr.isolines(f, lv)
        assert loops
        for loop in loops:
            n_loops += 1
            assert np.allclose(np.linalg.norm(loop, axis=1), 1.0)
            for p in loop[:: max(1, len(loop) // 7)]:
                assert ctr.value_at(f, p) == pytest.approx(lv, rel=1e-9, abs=1e-9)
            # left of the walking direction (seen from outside) is >= level
            i = len(loop) // 2
            p0, p1 = loop[i], loop[(i + 1) % len(loop)]
            mid = (p0 + p1) / np.linalg.norm(p0 + p1)
            left = np.cross(mid, p1 - p0)
            left /= np.linalg.norm(left)
            step = 1e-3
            assert ctr.value_at(f, mid + step * left) >= lv - 1e-9
            assert ctr.value_at(f, mid - step * left) <= lv + 1e-9
    assert n_loops >= 7


def fine_band_areas(P, T, f, levels, R=None, n_sub=12):
    """Band areas by sub-sampling every triangle on an n_sub x n_sub
    barycentric grid; with R, only the part with display z <= 0 counts."""
    idx = [(i, j) for i in range(n_sub) for j in range(n_sub - i)]
    up = [(i, j) for i in range(n_sub) for j in range(n_sub - i - 1)]
    A, B, C = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    fa, fb, fc = f[T[:, 0]], f[T[:, 1]], f[T[:, 2]]
    out = np.zeros(len(levels))
    for tri_set, shift in ((idx, 0), (up, 1)):
        for i, j in tri_set:
            if shift == 0:
                corners = [(i, j), (i + 1, j), (i, j + 1)]
            else:
                corners = [(i + 1, j), (i + 1, j + 1), (i, j + 1)]
            pts, vals = [], []
            for (u, v) in corners:
                w1, w2 = u / n_sub, v / n_sub
                w0 = 1 - w1 - w2
                pts.append(w0 * A + w1 * B + w2 * C)
                vals.append(w0 * fa + w1 * fb + w2 * fc)
            pts = [p / np.linalg.norm(p, axis=1)[:, None] for p in pts]
            om = solid_angle(*pts)
            val = sum(vals) / 3
            cen = sum(pts)
            if R is not None:
                om = om * ((cen @ R.T)[:, 2] <= 0)
            band = np.searchsorted(levels, val, side="right") - 1
            band = np.clip(band, 0, len(levels) - 1)
            out += np.bincount(band, weights=om, minlength=len(levels))
    return out


def test_band_polygon_areas(field):
    P, T, f, levels = field
    ctr = SphereContourer(P, T)
    bp = ctr.band_polygons(f, levels)
    V = bp.verts
    om = np.zeros(len(V))
    for k in range(1, V.shape[1] - 1):
        om += solid_angle(V[:, 0], V[:, k], V[:, k + 1])
    areas = np.bincount(bp.band, weights=om, minlength=len(levels))
    assert areas.sum() == pytest.approx(4 * np.pi, rel=1e-9)
    ref = fine_band_areas(P, T, f, levels)
    assert np.allclose(areas, ref, atol=4e-3 * 4 * np.pi)


def _ring_signed_areas(path):
    v, c = path.vertices, path.codes
    starts = np.nonzero(c == 1)[0]
    ends = np.append(starts[1:], len(v))
    out = []
    for s, e in zip(starts, ends):
        x, y = v[s:e, 0], v[s:e, 1]
        out.append(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return np.array(out)


@pytest.mark.parametrize("R", [np.eye(3), rot([1, 0, 0], 40), rot([0.3, 1, 0.2], 70), rot([1, 1, 0], 90),
                               rot([0, 0, 1], 33) @ rot([0, 1, 0], 87)])
@pytest.mark.parametrize("mode", ["merged", "triangles"])
def test_projected_band_areas(field, R, mode):
    """Equal-area projection: planar area = solid angle / 2. Compares the
    clipped, projected and (for 'merged') re-joined bands to the fine-grid
    estimate of the lower-hemisphere band areas."""
    P, T, f, levels = field
    ctr = SphereContourer(P, T)
    fig = Figure()
    ax = fig.add_subplot()
    art = SphereContourArtist(ax, ctr, f, levels, cmap="Blues", lines=True, fill_mode=mode,
                              line_mode="merged")
    art.update(R, "equal-area", "lower")
    ref = fine_band_areas(P, T, f, levels, R=R) / 2
    if mode == "merged":
        got = []
        for p in art.fill.get_paths():
            sa = _ring_signed_areas(p) if p.codes is not None else np.zeros(1)
            got.append(-sa.sum())  # rings run clockwise in the plot (outside view of the lower hemisphere)
        got = np.array(got)
    else:
        polys = [p.vertices for p in art.fill.get_paths()]
        sa = np.array([0.5 * np.sum(v[:, 0] * np.roll(v[:, 1], -1) - np.roll(v[:, 0], -1) * v[:, 1])
                       for v in polys])
        cols = art.fill.get_facecolor()
        band = np.array([np.argmin(np.abs(art.band_colors - c).sum(axis=1)) for c in cols])
        got = np.bincount(band, weights=np.abs(sa), minlength=len(levels))
    assert got.sum() == pytest.approx(np.pi, rel=2e-3)  # the whole primitive
    assert np.allclose(got, ref, atol=6e-3 * np.pi), (got, ref)


@pytest.mark.parametrize("projection", ["equal-area", "equal-angle"])
@pytest.mark.parametrize("hemisphere", ["lower", "upper"])
def test_lines_inside_primitive(field, projection, hemisphere):
    P, T, f, levels = field
    ctr = SphereContourer(P, T)
    fig = Figure()
    ax = fig.add_subplot()
    for lm in ("merged", "segments"):
        art = SphereContourArtist(ax, ctr, f, levels, cmap="Blues", line_mode=lm)
        art.update(rot([1, 0.4, 0], 50), projection, hemisphere)
        segs = art.line.get_segments()
        assert segs
        r = np.concatenate([np.hypot(s[:, 0], s[:, 1]) for s in segs])
        assert r.max() <= 1 + 1e-9


@pytest.mark.parametrize("projection, hemisphere, axis, angle", [
    ("equal-area", "lower", (1.0, 0.0, 0.0), 0.0),
    ("equal-area", "lower", (1.0, 0.4, 0.0), 40.0),
    ("equal-angle", "lower", (0.3, 1.0, 0.2), 70.0),
    ("equal-area", "upper", (1.0, 0.0, 0.0), 25.0),
])
def test_renderer_engines_agree(projection, hemisphere, axis, angle):
    """The stereonet drawn with contours on the sphere matches the classic
    triangulation contouring (only antialiasing differs)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from openstereo.core.io import read_table
    from openstereo.importers import ImportSpec, build_dataset
    from openstereo.plotting.stereonet import StereonetRenderer
    from openstereo.project import Project
    from test_core import DATA
    proj = Project()
    it = proj.add("tocher", build_dataset(read_table(DATA / "tocher.txt"), ImportSpec("planes_dd", [0, 1])))
    it.layer("contours").visible = True
    proj.view.projection, proj.view.hemisphere = projection, hemisphere
    proj.view.rotation = rot(axis, angle).tolist()
    images = []
    for engine in ("triangulation", "sphere"):
        fig = Figure(figsize=(9, 6), dpi=100)
        FigureCanvasAgg(fig)
        r = StereonetRenderer(fig, contour_engine=engine)
        r.draw(proj)
        assert r.errors == [] and r.cax is not None  # colour bar drawn
        fig.canvas.draw()
        images.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].astype(int))
    differ = np.any(np.abs(images[0] - images[1]) > 40, axis=-1)
    assert differ.mean() < 0.005
