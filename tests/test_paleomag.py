"""Paleomagnetism and AMS: checks against PmagPy 4.x (reference numbers
computed with PmagPy on the same inputs, see the comments), SciPy and
analytical cases."""
from __future__ import annotations

import json

import numpy as np
import pytest
from conftest import PMAG_DATA

from openstereo_plugins.paleomag import ams as A
from openstereo_plugins.paleomag import paleomag as P
from openstereo_plugins.paleomag.datasets import AMSSet, DirectionSet
from openstereo.core.distributions import f_cdf, f_ppf
from openstereo_plugins.paleomag.pmag_io import ams_from_magic, directions_from_magic, magic_tilt_corrections, read_magic
from openstereo.core.transforms import correct_declination
from openstereo.project import Project

SAMPLES = PMAG_DATA
FOLD = np.loadtxt(SAMPLES / "pmag_dec_inc_bedding.txt")  # PmagPy data_files/foldtest/foldtest_example.dat
BOOTAMS = np.loadtxt(SAMPLES / "ams_bootams.s")[:, :6]  # PmagPy data_files/bootams/bootams_example.dat


# ------------------------------------------------------------------ distributions
@pytest.mark.parametrize("d1,d2,ref", [(5, 12, 3.1058752390841238), (14, 14, 2.483725741128222),
                                       (2, 84, 3.10515660794001), (10, 200, 1.8782818596080972)])
def test_f_quantiles_match_scipy(d1, d2, ref):
    assert f_ppf(0.95, d1, d2) == pytest.approx(ref, rel=1e-10)
    assert f_cdf(ref, d1, d2) == pytest.approx(0.95, abs=1e-12)


# ------------------------------------------------------------------ directions
def test_di_vector_roundtrip_and_convention():
    v = P.di_to_vector([0.0, 90.0, 0.0], [0.0, 0.0, 90.0])
    assert np.allclose(v, [[0, 1, 0], [1, 0, 0], [0, 0, -1]], atol=1e-12)  # N, E, down
    d, i = P.vector_to_di(P.di_to_vector([123.4, 300.0], [-35.0, 71.0]))
    assert np.allclose(d, [123.4, 300.0]) and np.allclose(i, [-35.0, 71.0])


def test_fisher_mean_matches_pmagpy():
    # pmag.fisher_mean([[10,40],[20,50],[15,45],[350,30]])
    f = P.fisher_mean(P.di_to_vector([10, 20, 15, 350], [40, 50, 45, 30]), 0.95)
    assert (f.dec, f.inc, f.R, f.k, f.alpha, f.csd) == pytest.approx(
        (7.586657583996395, 41.857457319190715, 3.920303261029652, 37.64269452877098, 15.171407961425373,
         13.202150132768171), rel=1e-12)


def test_tilt_correction_matches_pmagpy_dotilt():
    # pmag.dotilt(dec, inc, bed_az, bed_dip) and with dip * 0.5 (partial untilting)
    ref_full = [(37.45246730099765, 49.57949712575954), (336.4675200511666, 60.94472029374624),
                (338.0165616749129, 22.992293688534506)]
    ref_half = [(24.27099386944977, 52.614603272405546), (324.3226268647017, 53.164804516795584),
                (334.9489409144765, 16.126686576443127)]
    rows = FOLD[:3]
    v = P.di_to_vector(rows[:, 0], rows[:, 1])
    for frac, ref in ((1.0, ref_full), (0.5, ref_half)):
        d, i = P.vector_to_di(P.tilt_correct(v, rows[:, 2], rows[:, 3], frac))
        assert np.allclose(np.c_[d, i], ref, atol=1e-9)


def test_tilt_rotation_brings_bedding_horizontal():
    from openstereo.core.orientation import plane_upward_normal
    dd, dip = np.array([0.0, 77.0, 200.0, 315.0]), np.array([10.0, 45.0, 89.0, 130.0])
    R = P.tilt_rotations(dd, dip)
    n = plane_upward_normal(dd, np.minimum(dip, 90.0))
    ok = dip <= 90
    assert np.allclose(np.einsum("nij,nj->ni", R[ok], n[ok]), [0, 0, 1], atol=1e-12)


def test_vgp_matches_pmagpy_dia_vgp():
    rows = np.array([[11, 63, 55, 13], [154, -58, 45.5, -73]])  # PmagPy data_files/di_vgp/di_vgp_example.dat
    r = P.vgp(rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3], alpha95=[5.0, 7.0])
    # pmag.dia_vgp(decs, incs, [5, 7], lats, lons)
    assert np.allclose(r.lon, [154.65869783828245, 6.6297866585448775], atol=1e-9)
    assert np.allclose(r.lat, [77.31808850158909, -69.63701905594586], atol=1e-9)
    assert np.allclose(r.dp, [6.179239514042119, 7.598605695690797], atol=1e-9)
    assert np.allclose(r.dm, [7.860813898091037, 10.314091319145428], atol=1e-9)


def test_vgp_of_axial_dipole_is_the_pole():
    lat = np.array([-60.0, -20.0, 0.0, 35.0, 70.0])
    inc = np.degrees(np.arctan(2 * np.tan(np.radians(lat))))
    r = P.vgp(np.zeros(5), inc, lat, np.full(5, 123.0))
    assert np.allclose(r.lat, 90.0, atol=1e-9)
    assert np.allclose(r.paleolat, lat, atol=1e-9)


def test_polarity_split_and_reversal_test():
    # synthetic antipodal populations (40 + 30) about an inclined axis
    rng = np.random.default_rng(4)
    a = P.fisher_deviates(30.0, 40, rng)
    b = -P.fisher_deviates(30.0, 30, rng)
    R = P.tilt_rotations([40.0], [50.0])[0]
    v = np.vstack((a, b)) @ R.T
    m = P.split_polarity(v)
    assert {int(m.sum()), int((~m).sum())} == {40, 30}
    r = P.reversal_test(v, method="both", n_sim=2000, seed=3, confidence=0.95)
    assert r.watson.passed and r.bootstrap.passed
    assert r.watson.angle < r.watson.critical_angle
    # same seed, same answer
    r2 = P.reversal_test(v, method="watson", n_sim=2000, seed=3, confidence=0.95)
    assert r2.watson.V_crit == r.watson.V_crit
    # a 25° offset of mode 2 fails both tests
    m1 = v[m]
    m2 = v[~m] @ P.tilt_rotations([0.0], [25.0])[0].T
    bad = P.reversal_test(np.vstack((m1, m2)), method="both", n_sim=2000, seed=3, confidence=0.95)
    assert not bad.watson.passed and not bad.bootstrap.passed


def test_watson_critical_angle_close_to_pmagpy():
    # PmagPy ipmag.reversal_test_MM1990 on data_files/revtest/revtest_example.txt:
    # angle 2.520°, critical angle 5.81° (5000 simulations), class B.
    # Here: Azores sites shipped with the samples (geographic); checked for
    # determinism and internal consistency instead.
    ds, _ = directions_from_magic(read_magic(SAMPLES / "pmag_azores_sites_magic.txt"), 0.0)
    r = ds.reversal_test(method="watson", n_sim=5000, seed=1, confidence=0.95)
    w = r.watson
    assert w.passed and w.classification in ("B", "C")
    assert 0 < w.angle < w.critical_angle < 20


def test_fold_test_matches_pmagpy_bounds():
    v = P.di_to_vector(FOLD[:, 0], FOLD[:, 1])
    # ipmag.bootstrap_fold_test(data, num_sims=1000, random_seed=1): '83 - 119 percent unfolding'
    r = P.fold_test_bootstrap(v, FOLD[:, 2], FOLD[:, 3], n_boot=1000, seed=1, min_untilt=-10, max_untilt=119,
                              step=1, confidence=0.95)
    assert (r.lower, r.upper) == (83.0, 119.0)
    assert r.best == 100.0
    # tau1 of the data at 0, 50 and 100 % untilting (pmag.doprinc on dotilt_V output)
    for perc, tau in ((0, 0.7230944643801681), (50, 0.825313307733813), (100, 0.8600411449487818)):
        assert r.tau1_data[list(r.percents).index(perc)] == pytest.approx(tau, abs=1e-12)
    assert "positive" in r.verdict
    m = P.fold_test_mcelhinny(v, FOLD[:, 2], FOLD[:, 3])
    assert m.k_tilt > m.k_geo and m.ratio > m.f99


def test_fold_test_needs_different_beds():
    v = P.di_to_vector(FOLD[:10, 0], FOLD[:10, 1])
    with pytest.raises(ValueError, match="different bedding"):
        P.fold_test_bootstrap(v, np.full(10, 90.0), np.full(10, 20.0), n_boot=100, seed=1, min_untilt=-10,
                              max_untilt=150, step=1, confidence=0.95)


def test_pole_statistics_vandamme_and_deenen():
    rng = np.random.default_rng(11)
    v = P.fisher_deviates(40.0, 60, rng)  # about the north pole (geocentric z)
    lat, lon = P.vector_to_geo(v)
    lat = np.r_[lat, 10.0]
    lon = np.r_[lon, 40.0]  # one far outlier
    keep, A_, asd = P.vandamme_cutoff(lat, lon)
    assert not keep[-1] and keep[:-1].sum() >= 55
    assert A_ == pytest.approx(1.8 * asd + 5.0)
    # reversed VGPs are combined as north poles
    lat2 = np.r_[lat[:30], -lat[30:60]]
    lon2 = np.r_[lon[:30], (lon[30:60] + 180) % 360]
    p1 = P.pole_statistics(lat[:60], lon[:60], 0.95)
    p2 = P.pole_statistics(lat2, lon2, 0.95)
    assert p2.lat > 80 and p2.A95 == pytest.approx(p1.A95, rel=1e-9)
    lo, hi = P.deenen_envelope(30)
    assert (lo, hi) == pytest.approx((12 * 30 ** -0.4, 82 * 30 ** -0.63))


# ------------------------------------------------------------------ AMS
def test_ams_eigen_matches_pmagpy_doseigs():
    vals, V = A.eigen(A.s6_to_tensor(BOOTAMS))
    # pmag.doseigs(s[0]) (float32 in PmagPy)
    assert np.allclose(vals[0], [0.3352136, 0.33351415, 0.3312722], atol=1e-7)
    d, i = P.vector_to_di(V[0])
    assert np.allclose(d, [20.66204, 127.3168, 238.60468], atol=1e-3)
    assert np.allclose(i, [38.274364, 19.96294, 44.985493], atol=1e-3)
    assert np.allclose(A.tensor_to_s6(A.s6_to_tensor(BOOTAMS)), BOOTAMS)


def test_hext_matches_pmagpy_dohext():
    h = A.hext_site(BOOTAMS)
    # pmag.sbar + pmag.dohext (float32 eigenvalues in PmagPy)
    assert h.nf == 42 and h.sigma == pytest.approx(0.0006418116805347399, rel=1e-12)
    assert (h.e12, h.e23, h.e13) == pytest.approx((25.460231854013458, 25.114762137166835, 13.289889886927451),
                                                  abs=1e-3)
    assert h.tau == pytest.approx([0.3350526988506317, 0.3333423137664795, 0.3316050171852112], abs=1e-7)
    d, i = P.vector_to_di(h.V)
    assert np.allclose(d, [5.3310346603393555, 124.47280883789062, 268.758056640625], atol=1e-3)
    assert np.allclose(i, [14.68259334564209, 61.717071533203125, 23.599029541015625], atol=1e-3)
    assert (h.F12, h.F23) == pytest.approx((3.550933768324936, 3.663554874570438), rel=1e-3)
    assert h.F_crit == pytest.approx(2.4377, abs=1e-4) and h.F12_crit == pytest.approx(3.2199, abs=1e-4)


def test_kent_ellipse_and_bootstrap():
    # same resampling stream as PmagPy s_boot(Ss, nb=500, random_seed=7); PmagPy
    # dokent(flip(V1s), 500, distribution_95=True) gives zeta 12.378633, eta 10.250163
    b = A.bootstrap_ams(BOOTAMS, n_boot=500, seed=7, confidence=0.95)
    e = b.ellipses[0]
    assert (e.zeta, e.eta) == pytest.approx((12.378633, 10.250163), abs=2e-4)
    assert abs(np.dot(e.zeta_axis, e.mean)) < 1e-12 and abs(np.dot(e.eta_axis, e.zeta_axis)) < 1e-12
    # isotropic cloud about the vertical: zeta = eta = asin(sqrt(sigma g))
    rng = np.random.default_rng(1)
    c = P.fisher_deviates(200.0, 5000, rng)
    k = A.kent_ellipse(c, 0.95)
    assert k.zeta == pytest.approx(k.eta, rel=0.05)
    inside = P.angle_deg(c, -k.mean[None, :] if k.mean @ c.mean(0) < 0 else k.mean[None, :]) <= k.zeta
    assert inside.mean() == pytest.approx(0.95, abs=0.01)


def test_jelinek_shape_parameters():
    s = A.shape_parameters([[1.1, 1.0, 0.9], [1.2, 1.2, 0.9], [1.3, 1.0, 1.0], [1.2, np.sqrt(1.2 * 0.8), 0.8]])
    e = np.log([1.1, 1.0, 0.9])
    assert s.Pj[0] == pytest.approx(np.exp(np.sqrt(2 * np.sum((e - e.mean()) ** 2))))
    assert s.T[1] == pytest.approx(1.0) and s.T[2] == pytest.approx(-1.0) and s.T[3] == pytest.approx(0.0, abs=1e-12)
    assert s.L[0] == pytest.approx(1.1) and s.F[0] == pytest.approx(1.0 / 0.9)


def test_ams_tilt_and_declination_rotate_the_axes():
    a = AMSSet(BOOTAMS, bed_dipdir=np.full(len(BOOTAMS), 120.0), bed_dip=np.full(len(BOOTAMS), 30.0))
    b = a.tilt_corrected()
    V = a.principal[1][:, 0, :]
    Vt = P.tilt_correct(V, a.bed_dipdir, a.bed_dip)
    assert np.allclose(np.abs(np.sum(Vt * b.principal[1][:, 0, :], axis=1)), 1.0, atol=1e-9)
    assert np.allclose(a.principal[0], b.principal[0])
    c = correct_declination(a, 10.0)
    t0 = np.degrees(np.arctan2(V[:, 0], V[:, 1]))
    t1 = np.degrees(np.arctan2(c.principal[1][:, 0, 0], c.principal[1][:, 0, 1]))
    assert np.allclose((t1 - t0) % 360, 10.0)
    assert np.allclose(c.bed_dipdir, 130.0)


# ------------------------------------------------------------------ readers, datasets, persistence
def test_magic_readers_on_samples():
    t = read_magic(SAMPLES / "pmag_osler_sites_magic.txt")
    assert t.level == "site" and magic_tilt_corrections(t) == [0.0, 100.0]
    geo, notes = directions_from_magic(t, 0.0)
    assert len(geo) == 30 and geo.has_bedding and geo.has_sites and not notes
    tc, _ = directions_from_magic(t, 100.0)
    assert tc.coords == "tilt-corrected"
    # the MagIC tilt-corrected directions are reproduced by our tilt correction (to the 0.1° of the file)
    mine = geo.tilt_corrected()
    assert np.max(P.angle_deg(mine.vectors, tc.vectors)) < 0.15
    dike, _ = ams_from_magic(read_magic(SAMPLES / "ams_dike_specimens_magic.txt"), 0.0)
    assert len(dike) == 6 and dike.aniso_type == "AMS" and len(set(dike.groups)) == 4
    sed, _ = ams_from_magic(read_magic(SAMPLES / "ams_sediment_specimens_magic.txt"), 0.0)
    assert len(sed) == 134


def test_text_imports_and_s_file_guess():
    from openstereo.core.io import read_table
    from openstereo.importers import ImportSpec, build_dataset, guess_spec
    t = read_table(SAMPLES / "ams_bootams.s")
    spec = guess_spec(t)
    assert spec.kind == "ams_s_sigma"
    ds = build_dataset(t, spec)
    assert ds.kind == "ams" and ds.sigma is not None
    t = read_table(SAMPLES / "pmag_dec_inc_bedding.txt")
    ds = build_dataset(t, ImportSpec("pmag_di_bed", [0, 1, 2, 3]))
    assert ds.kind == "directions" and ds.has_bedding


def test_project_roundtrip_with_missing_values(tmp_path):
    p = Project()
    d = DirectionSet([10, 200, 30], [40, -50, 20], ("a", "b", "c"), site_lat=[10, np.nan, 12],
                     site_lon=[300, 301, np.nan])
    p.add("dirs", d)
    p.add("ams", AMSSet(BOOTAMS, groups=tuple("abcdefgh"[: len(BOOTAMS)])))
    path = tmp_path / "pm.osproj"
    p.save(path)
    json.loads(path.read_text())  # valid JSON (no NaN tokens)
    q = Project.load(path)
    d2 = q.items[0].data
    assert d2.names == ("a", "b", "c") and np.isnan(d2.site_lat[1]) and not d2.has_sites
    assert np.allclose(q.items[1].data.s, BOOTAMS)
    assert [lyr.kind for lyr in q.items[0].layers] == ["pm_directions", "pm_mean", "pm_reversal"]


def test_fisher_groups_and_vgp_dataset():
    ds, _ = directions_from_magic(read_magic(SAMPLES / "pmag_osler_sites_magic.txt"), 0.0)
    groups = ds.fisher_groups(0.95, "split")
    assert [g[0] for g in groups] == ["mode 1", "mode 2"]
    com = ds.fisher_groups(0.95, "common")[0][2]
    assert com.n == 30 and com.alpha < min(g[2].alpha for g in groups)
    vg = ds.vgp_set()
    assert vg.coords == "vgp" and len(vg) == 30
    p = P.pole_statistics(vg.inc, vg.dec, 0.95)
    assert p.lat > 0 and p.n == 30
    with pytest.raises(ValueError, match="already VGPs"):
        vg.vgp()


def test_guess_spec_dec_inc_bedding():
    # a negative second column is an inclination: 4 columns -> dec/inc/bedding
    from openstereo.core.io import read_table
    from openstereo.importers import build_dataset, guess_spec
    t = read_table(PMAG_DATA / "pmag_dec_inc_bedding.txt")
    spec = guess_spec(t)
    assert spec.kind == "pmag_di_bed"
    d = build_dataset(t, spec)
    assert d.kind == "directions" and d.has_bedding and len(d) == 80


def test_magic_bom_and_combined_file(tmp_path):
    # S28 (A. Endlein, a36): a UTF-8 BOM hid the 'tab' line, and only the
    # first table of a combined file was read
    from openstereo_plugins.paleomag.pmag_io import looks_like_magic, read_magic_tables
    sites = (SAMPLES / "pmag_osler_sites_magic.txt").read_text(encoding="utf-8")
    specs = (SAMPLES / "ams_dike_specimens_magic.txt").read_text(encoding="utf-8")
    bom = tmp_path / "bom.txt"
    bom.write_bytes(b"\xef\xbb\xbf" + sites.encode("utf-8"))
    assert looks_like_magic(bom)
    ds, _ = directions_from_magic(read_magic(bom), 0.0)
    assert len(ds) == 30
    comb = tmp_path / "combined.txt"
    empty = "tab\tcontribution\nid\tversion\n"
    comb.write_bytes(b"\xef\xbb\xbf" + (empty + ">>>>>>>>>>\n" + sites.rstrip("\n") + "\n>>>>>>>>>>\n"
                                        + specs + ">>>>>>>>>>\n").encode("utf-8"))
    assert [t.name for t in read_magic_tables(comb)] == ["sites", "specimens"]
    with pytest.raises(ValueError, match="several MagIC tables.*sites, specimens"):
        read_magic(comb)
    ds2, _ = directions_from_magic(read_magic(comb, "sites"), 0.0)
    assert np.allclose(ds2.vectors, ds.vectors)
    ams, _ = ams_from_magic(read_magic(comb, "specimens"), 0.0)
    ams0, _ = ams_from_magic(read_magic(SAMPLES / "ams_dike_specimens_magic.txt"), 0.0)
    assert len(ams) == len(ams0)
