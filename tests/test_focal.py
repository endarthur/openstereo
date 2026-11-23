"""Focal mechanisms: NDK parsing, nodal planes, axes, classification, Kagan angle."""

import numpy as np
import pytest
from conftest import SEIS_DATA

from openstereo_plugins.seismology.datasets import FocalMechanismSet, focal_from_ndk
from openstereo_plugins.seismology.focal import (auxiliary_plane, dc_tensor, fclvd, fmc_class, kagan_angle, kaverina_xy,
                                   mechanism_axes, mt_use_to_enu, parse_ndk, pbt_axes, sdr_vectors)
from openstereo.core.orientation import angle_between_axes, line_to_vector

NDK = SEIS_DATA / "gcmt_2026_05.ndk"


@pytest.fixture(scope="module")
def events():
    return parse_ndk(NDK.read_text())


def test_parse(events):
    assert len(events) == 200
    e = events[0]
    assert e.name == "C202605010049A" and e.plane1 == (44.0, 74.0, -171.0) and e.plane2 == (311.0, 81.0, -16.0)
    assert e.exponent == 23 and abs(e.mw - 5.157) < 1e-3


def test_aki_richards_vectors():
    # strike N, dip 30 E, rake 90: reverse; hanging wall (east block) moves up-dip to the west
    n, s = sdr_vectors(0.0, 30.0, 90.0)
    assert np.allclose(n, [np.sin(np.radians(30)), 0, np.cos(np.radians(30))])
    assert np.allclose(s, [-np.cos(np.radians(30)), 0, np.sin(np.radians(30))])


def test_auxiliary_plane_and_axes_against_gcmt(events):
    s1 = np.array([e.plane1 for e in events])
    s2 = np.array([e.plane2 for e in events])
    # same double couple from the computed auxiliary plane and from GCMT's plane 2 (integer rounding)
    a = np.array(auxiliary_plane(*s1.T)).T
    assert all(kagan_angle(np.array(mechanism_axes(*a[i])), np.array(mechanism_axes(*s2[i]))) < 2.0
               for i in range(len(events)))
    P, B, T = mechanism_axes(*s1.T)
    Tg = line_to_vector([e.t_axis[2] for e in events], [e.t_axis[1] for e in events])
    Pg = line_to_vector([e.p_axis[2] for e in events], [e.p_axis[1] for e in events])
    assert angle_between_axes(T, Tg).max() < 2.0 and angle_between_axes(P, Pg).max() < 2.0
    # moment tensors (USE -> ENU) have the GCMT principal axes
    M = np.array([mt_use_to_enu(e.mrr, e.mtt, e.mpp, e.mrt, e.mrp, e.mtp) for e in events])
    Pm, Bm, Tm, _ = pbt_axes(M)
    assert angle_between_axes(Tm, Tg).max() < 1.0 and angle_between_axes(Pm, Pg).max() < 1.0


def test_focal_dataset_is_a_fault_set(events):
    fs = focal_from_ndk(events, 1)
    n, s, known, _ = fs.kinematics
    nn, ss = sdr_vectors(fs.nodal[:, 0, 0], fs.nodal[:, 0, 1], fs.nodal[:, 0, 2])
    assert np.allclose(n, nn) and np.allclose(s, ss) and known.all()
    fs2 = fs.with_fault_plane(2)
    assert fs2.fault_plane == 2 and np.allclose(fs2.dip, fs.nodal[:, 1, 1])
    sub = fs.subset([0, 5])
    assert isinstance(sub, FocalMechanismSet) and sub.meta["name"] == [events[0].name, events[5].name]
    # P/T from the fault tools agree with the moment tensor axes
    P, T, B = fs.pt  # Marrett & Allmendinger (1990) order
    Pm, Bm, Tm = fs.axes_pbt
    assert angle_between_axes(T, Tm).max() < 3.0 and angle_between_axes(P, Pm).max() < 3.0


def test_classification_and_kaverina():
    assert fmc_class(90, 0, 0) == "R" and fmc_class(0, 90, 0) == "SS" and fmc_class(0, 0, 90) == "N"
    assert fmc_class(45, 40, 15) == "R-SS"
    x, y = kaverina_xy([90, 0, 0], [0, 90, 0], [0, 0, 90])
    assert x[0] > 0 and abs(x[1]) < 1e-12 and y[1] > 0 and x[2] < 0


def test_kagan_angle_properties():
    a = np.array(mechanism_axes(30, 60, 90))
    assert kagan_angle(a, a) < 1e-6
    b = np.array(mechanism_axes(*np.array(auxiliary_plane(30, 60, 90))))
    assert kagan_angle(a, b) < 1e-6  # same double couple from the other plane
    c = np.array(mechanism_axes(30, 60, -90))  # normal vs reverse on the same plane: P and T swapped
    assert abs(kagan_angle(a, c) - 90.0) < 1e-6  # a 90 deg rotation about B
    rng = np.random.default_rng(0)
    for _ in range(200):  # the Kagan angle never exceeds 120 deg
        x, y = (np.array(mechanism_axes(*rng.uniform([0, 0, -180], [360, 90, 180]))) for _ in range(2))
        assert kagan_angle(x, y) <= 120.0 + 1e-6


def test_fclvd():
    assert abs(fclvd([1.0, 0.0, -1.0])) < 1e-12
    assert abs(fclvd([1.0, -0.5, -0.5]) - 0.5) < 1e-12
    M = dc_tensor(10, 50, 30)
    assert abs(fclvd(np.linalg.eigvalsh(M))) < 1e-12


ISC = SEIS_DATA / "isc_focal_south_america.csv"


def test_isc_parse_and_consistency():
    from openstereo_plugins.seismology.focal import parse_isc_focal, select_isc
    sols = parse_isc_focal(ISC.read_text())
    assert len(sols) == 119 and len({s.event_id for s in sols}) == 42
    for s in sols:
        if s.tensor is not None:
            P, B, T, _ = pbt_axes(s.tensor)
            # ISC order MRR MTT MPP MRT MTP MPR: the tensor agrees with the nodal planes
            assert kagan_angle(np.array(mechanism_axes(*s.plane1)), np.array([P, B, T])) < 5.0
            if s.t_axis is not None:
                assert angle_between_axes(T, line_to_vector(s.t_axis[1], s.t_axis[0])) < 2.0
    pref = select_isc(sols, "preferred")
    assert len(pref) == 42 and sum(s.author == "GCMT" for s in pref) == 30
    # event 636141766: GCMT preferred over the earlier NEIC/GFZ/IPGP rows
    assert [s.author for s in pref if s.event_id == "636141766"] == ["GCMT"]


def test_isc_dataset_with_missing_tensor_and_plane():
    from openstereo_plugins.seismology.datasets import focal_from_isc
    from openstereo_plugins.seismology.focal import parse_isc_focal, select_isc
    fs = focal_from_isc(select_isc(parse_isc_focal(ISC.read_text()), "all"))
    i = fs.meta["name"].index("636361654 IPGP")  # IPGP: one plane and no tensor in the file
    assert not fs.has_tensor(i)
    a = auxiliary_plane(109.0, 90.0, 156.0)
    assert np.allclose(fs.nodal[i, 1], [float(x) for x in a])
    assert len(fs.classes) == len(fs) and np.all(np.isfinite(fs.axes_pbt[0]))


def test_hudson_and_decomposition():
    from openstereo_plugins.seismology.focal import decomposition, hudson_tk, hudson_uv
    assert hudson_uv(*hudson_tk([1, 0, -1])) == (0.0, 0.0)  # DC at the centre
    assert hudson_uv(*hudson_tk([1, 1, 1])) == (0.0, 1.0)  # explosion at the top
    assert hudson_uv(*hudson_tk([-1, -1, -1])) == (0.0, -1.0)
    assert hudson_uv(*hudson_tk([2, -1, -1])) == (-1.0, 0.0)  # +CLVD
    assert hudson_uv(*hudson_tk([1, 1, -2])) == (1.0, 0.0)  # -CLVD
    assert np.allclose(decomposition([1, 0, -1]), (0, 0, 1)) and np.allclose(decomposition([2, -1, -1]), (0, 1, 0))
    # the (u, v) of any tensor lies inside the skewed diamond
    from matplotlib.path import Path as MPath
    diamond = MPath([(0, 1), (4 / 3, 1 / 3), (0, -1), (-4 / 3, -1 / 3), (0, 1)])
    rng = np.random.default_rng(0)
    for _ in range(500):
        u, v = hudson_uv(*hudson_tk(rng.normal(size=3)))
        assert diamond.contains_point((u, v), radius=1e-9) or diamond.contains_point((u, v), radius=-1e-9)


def test_kagan_matrix_and_clusters(events):
    from openstereo_plugins.seismology.focal import kagan_clusters, kagan_matrix
    fs = focal_from_ndk(events)
    P, B, T = fs.axes_pbt
    D = kagan_matrix(P, B, T)
    assert np.allclose(D, D.T) and np.diag(D).max() < 1e-3 and D.max() <= 120.0 + 1e-6
    for i, j in ((0, 1), (3, 17), (50, 199)):
        assert abs(D[i, j] - kagan_angle(np.array([P[i], B[i], T[i]]), np.array([P[j], B[j], T[j]]))) < 1e-6
    lab = kagan_clusters(D, 30.0)
    # within each cluster the mean pairwise angle respects the threshold
    for c in range(lab.max() + 1):
        idx = np.flatnonzero(lab == c)
        if len(idx) > 1:
            sub = D[np.ix_(idx, idx)]
            assert sub[np.triu_indices(len(idx), 1)].mean() <= 30.0 + 1e-9
    assert np.all(np.diff(np.bincount(lab)) <= 0)  # labels by decreasing size


def test_table_import_strike_dip_rake():
    from openstereo.core.io import parse_table
    from openstereo.importers import ImportSpec, build_dataset
    t = parse_table("# strike dip rake mw\n44 74 -171 5.2\n311 81 -16 5.0\n10 30 270 4.1\n")
    fs = build_dataset(t, ImportSpec("focal_sdr_mag", [0, 1, 2, 3]))
    assert fs.is_focal and len(fs) == 3 and fs.nodal[2, 0, 2] == -90.0 and fs.meta["mw"] == [5.2, 5.0, 4.1]
    with pytest.raises(ValueError):
        build_dataset(parse_table("10 95 0\n"), ImportSpec("focal_sdr", [0, 1, 2]))


def test_wsm_regimes():
    from openstereo_plugins.seismology.focal import wsm_regime
    assert wsm_regime(80, 10, 5, 100, 8, 190) == ("NF", 100.0)  # SHmax along B
    assert wsm_regime(5, 30, 80, 0, 10, 120) == ("SS", 30.0)  # P <= 20 rule: SHmax along P
    assert wsm_regime(10, 45, 5, 135, 78, 0) == ("TF", 45.0)
    assert wsm_regime(30, 0, 30, 90, 45, 0)[0] == "U"
    # pure mechanisms built from planes
    fs = FocalMechanismSet.from_planes([[0, 45, -90], [0, 90, 0], [0, 30, 90]])
    assert [r for r, _ in fs.wsm] == ["NF", "SS", "TF"]


def test_gmt_meca_export(events):
    from openstereo_plugins.seismology.focal import gmt_meca_lines
    fs = focal_from_ndk(events)
    a = gmt_meca_lines(fs, "a")[0].split()
    e = events[0]
    assert a[3:6] == ["44", "74", "-171"] and abs(float(a[0]) - e.lon) < 1e-4 and a[-1] == e.name
    m = gmt_meca_lines(fs, "m")[0].split()
    comps = np.array([float(x) for x in m[3:9]]) * 10.0 ** int(m[9])
    ref = np.array([e.mrr, e.mtt, e.mpp, e.mrt, e.mrp, e.mtp]) * 10.0 ** e.exponent
    assert np.allclose(comps, ref, rtol=1e-3, atol=1e-3 * np.abs(ref).max())  # back in GCMT (r, t, p) order
    with pytest.raises(ValueError):
        gmt_meca_lines(FocalMechanismSet.from_planes([[0, 45, 90]]), "a")


def test_polarity_fit_recovers_synthetic_mechanism():
    from openstereo_plugins.seismology.focal import dc_tensor, fit_polarities, parse_polarities, ray_vectors
    rng = np.random.default_rng(7)
    true = (30.0, 60.0, 90.0)
    u = ray_vectors(rng.uniform(0, 360, 40), rng.uniform(20, 130, 40))
    pol = np.sign(np.einsum("ij,jk,ik->i", u, dc_tensor(*true), u)).astype(int)
    f = fit_polarities(u, pol, strike_step=5, dip_step=5, rake_step=10, tolerance=0)
    assert f.misfits == 0
    assert kagan_angle(np.array(mechanism_axes(*f.best)), np.array(mechanism_axes(*true))) < 15.0
    pol[[2, 9]] *= -1  # reading errors
    f2 = fit_polarities(u, pol, strike_step=5, dip_step=5, rake_step=10, tolerance=1)
    assert f2.misfits <= 2 and len(f2.acceptable) >= 1
    assert kagan_angle(np.array(mechanism_axes(*f2.best)), np.array(mechanism_axes(*true))) < 20.0
    assert list(parse_polarities(["C", "u", "+", "D", "-"])) == [1, 1, 1, -1, -1]
    with pytest.raises(ValueError):
        parse_polarities(["X"])


def test_isc_bad_rows_and_ndk_blank_lines():
    # S27 (A. Endlein, a36)
    from openstereo_plugins.seismology.focal import parse_isc_focal
    lines = ISC.read_text().splitlines()
    h = next(i for i, ln in enumerate(lines) if "EVENT_ID" in ln and "STRIKE" in ln)
    f = lines[h + 1].split(",")
    no_plane = ",".join(f[:20] + ["", "", ""] + f[23:])
    bad_num = ",".join(f[:5] + ["abc"] + f[6:])
    text = "\n".join(lines[:h + 2] + [no_plane, bad_num] + lines[h + 2:])
    with pytest.raises(ValueError, match=f"line {h + 3}: no nodal plane"):
        parse_isc_focal(text)
    skipped = []
    sols = parse_isc_focal(text, skipped)
    assert len(sols) == 119
    assert [i for i, _ in skipped] == [h + 3, h + 4] and "abc" in skipped[1][1]
    # NDK: blank lines between (and inside) events are ignored; errors give file lines
    ndk = NDK.read_text().splitlines()
    spaced = "\n\n".join("\n".join(ndk[k:k + 5]) for k in range(0, len(ndk), 5)) + "\n\n\n"
    assert len(parse_ndk(spaced)) == len(parse_ndk(NDK.read_text()))
    broken = spaced.splitlines()
    broken[6 + 3] = "xx " + broken[6 + 3][3:]  # 4th line of the 2nd event (line 10 of the file)
    with pytest.raises(ValueError, match="starting at line 7"):
        parse_ndk("\n".join(broken))


def test_polarity_detection_matches_the_reader():
    # S29 (A. Endlein, a36): the reader took + - 1 -1, the detection only C/D/U
    from openstereo.core.io import parse_table
    from openstereo_plugins.seismology.focal import parse_polarities
    from openstereo_plugins.seismology.gui import looks_like_polarities
    for codes in (["C", "D", "U"], ["+", "-", "+"], ["1", "-1", "1"], ["c", "-", "1"]):
        t = parse_table("".join(f"{10 * i} {30 + i} {c}\n" for i, c in enumerate(codes)))
        assert looks_like_polarities(t), codes
        parse_polarities(t.str_column(2))
    assert not looks_like_polarities(parse_table("10 30 1\n20 40 1\n"))  # weights, not polarities
    assert not looks_like_polarities(parse_table("10 30 X\n20 40 C\n"))


def test_beachball_nodal_plane_lines(events):
    # a36 report: draw the nodal planes; they are the zero lines of the
    # double-couple radiation pattern
    from matplotlib.figure import Figure
    from openstereo.core.projection import EqualArea
    from openstereo_plugins.seismology.plot import draw_nodal_planes
    fs = focal_from_ndk(events, 1)
    for i in range(5):
        s1 = fs.nodal[i, 0]
        s2 = np.asarray(auxiliary_plane(*s1), float).ravel()  # exact (the NDK rounds to whole degrees)
        ax = Figure().add_subplot()
        draw_nodal_planes(ax, [s1[:2], s2[:2]], 2.0, -1.0, 0.5)
        (ln,) = ax.get_lines()
        X, Y = (ln.get_xdata() - 2.0) / 0.5, (ln.get_ydata() + 1.0) / 0.5
        ok = np.isfinite(X)
        assert ok.sum() > 100 and np.all(X[ok] ** 2 + Y[ok] ** 2 <= 1.0 + 1e-9)
        u = EqualArea.inverse(X[ok], Y[ok])
        M = dc_tensor(*fs.nodal[i, 0])
        assert np.abs(np.einsum("ni,ij,nj->n", u, M, u)).max() < 1e-6 * np.abs(M).max()
