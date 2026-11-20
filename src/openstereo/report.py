"""Text/HTML statistics report for a project (no GUI dependency)."""
from __future__ import annotations

import html

import numpy as np

from . import __version__
from .core.orientation import vector_to_line
from .core.dihedra import METHODS as DMETHODS
from .core.paleostress import METHODS, dilation_tendency
from .core.slope import SlopeParameters, kinematic_analysis
from .plotting.rose import rose_values
from .project import GRID_DETAIL, Project

KIND_LABEL = {"planes": "Planes", "lines": "Lines", "azimuths": "Azimuths", "faults": "Faults",
              "small_circles": "Small circles", "directions": "Paleomagnetic directions",
              "ams": "Anisotropy tensors"}


def _att(v) -> str:
    t, p = vector_to_line(np.asarray(v))
    return f"{float(t):05.1f}/{float(p):04.1f}"


def _row(k, v) -> str:
    return f"<tr><td>{html.escape(k)}</td><td>{v}</td></tr>"


def item_report(item) -> str:
    d = item.data
    out = [f"<h3>{html.escape(item.name)} <small>({KIND_LABEL[d.kind]}, n = {len(d)})</small></h3>"]
    if item.source.get("path"):
        out.append(f"<p><small>Source: {html.escape(str(item.source['path']))}"
                   + (f" &mdash; subset of {html.escape(item.source['parent'])}" if item.source.get("parent") else "")
                   + "</small></p>")
    rows = []
    if getattr(d, "is_focal", False):
        from .core.focal import FMC_CLASSES, fclvd
        meta = d.meta or {}
        pc = d.plane_choice
        rows.append(_row("Focal mechanisms", f"{len(d)} events; fault planes used: nodal plane 1 for "
                         f"{int((pc == 1).sum())}, plane 2 for {int((pc == 2).sum())}"))
        if "author" in meta:
            from collections import Counter
            rows.append(_row("  Authors", ", ".join(f"{a} {n}" for a, n in Counter(meta["author"]).items())))
        if "mw" in meta:
            mw = np.asarray(meta["mw"], float)
            mw = mw[np.isfinite(mw)]
            rows.append(_row("  Mw", f"{mw.min():.1f} – {mw.max():.1f} (median {np.median(mw):.1f})"))
        if "depth" in meta:
            dep = np.asarray(meta["depth"], float)
            rows.append(_row("  Centroid depth (km)", f"{dep.min():.0f} – {dep.max():.0f} (median {np.median(dep):.0f})"))
        counts = {c: d.classes.count(c) for c in FMC_CLASSES}
        rows.append(_row("  Rupture classes (Álvarez-Gómez 2019)",
                         ", ".join(f"{FMC_CLASSES[c]} {n}" for c, n in counts.items() if n)))
        from .core.focal import WSM_REGIMES
        reg = [r for r, _ in d.wsm]
        rows.append(_row("  Stress regimes (Zoback 1992, WSM)",
                         ", ".join(f"{WSM_REGIMES[c]} {reg.count(c)}" for c in WSM_REGIMES if reg.count(c))))
        if d.tensors is not None:
            fc = np.abs([fclvd(np.linalg.eigvalsh(M)) for M in d.tensors if np.all(np.isfinite(M))])
            rows.append(_row("  |fclvd| (Frohlich & Davis 1999)", f"median {np.median(fc):.2f}, max {fc.max():.2f} "
                             "(0 = pure double couple, 0.5 = pure CLVD)"))
    vec_data = d.planes if d.kind == "faults" else d
    if d.kind in ("planes", "lines", "faults") and len(vec_data) >= 3:
        e = vec_data.eigen
        what = "poles" if d.kind != "lines" else "lines"
        for i in range(3):
            extra = ""
            if d.kind != "lines":
                t, p = e.attitudes[i]
                extra = f" &nbsp;(plane {(t + 180) % 360:05.1f}/{90 - p:04.1f})"
            rows.append(_row(f"V{i + 1} ({what})", f"{_att(e.eigenvectors[i])}{extra} &nbsp; S{i + 1} = {e.eigenvalues[i]:.4f}"))
        rows.append(_row("Woodcock K, C", f"{e.K:.3f}, {e.C:.3f}"))
        rows.append(_row("Vollmer P, G, R, B", f"{e.P:.3f}, {e.G:.3f}, {e.R:.3f}, {e.B:.3f}"))
        if d.kind != "lines":
            rows.append(_row("Best-fit girdle (plane ⊥ V3)", _att_plane(e.eigenvectors[2])))
        fl = item.layer("fisher")
        conf = fl.style.confidence if fl is not None else 0.95
        f = vec_data.fisher(conf)
        rows.append(_row("Fisher mean", f"{_att(f.mean)} (axes oriented to V1)"))
        rows.append(_row("Resultant R, R/n", f"{f.resultant:.2f}, {f.mean_resultant:.4f}"))
        rows.append(_row("Fisher k", f"{f.kappa:.2f}"))
        rows.append(_row(f"Cone of confidence α{100 * conf:g}", f"{f.alpha:.2f}°"))
        rows.append(_row("Spherical variance", f"{f.spherical_variance:.4f}"))
        cl = item.layer("contours")
        if cl is not None and cl.visible and d.kind != "faults":
            st = cl.style
            res = d.density(st.method, GRID_DETAIL[st.grid], weights=item.terzaghi_weights(),
                            **st.density_kwargs())
            v, ntop = res.max_direction
            rows.append(_row("Density maximum",
                             f"{res.maximum:.3g} {res.units} at {_att(v)} ({st.method}, {st.grid} grid"
                             + (f", plateau of {ntop} nodes" if ntop > 1 else "") + ")"))
    if d.kind == "faults":
        n, s, known, misfit = d.kinematics
        rows.append(_row("Faults with known sense", f"{known.sum()} of {len(d)}"))
        rows.append(_row("Line-to-plane misfit", f"mean {misfit.mean():.1f}°, max {misfit.max():.1f}°"
                         + (" &mdash; <b>check rows " + ", ".join(str(i + 1) for i in np.flatnonzero(misfit > 10)[:15])
                            + "</b>" if np.any(misfit > 10) else "")))
        if known.sum() >= 3:
            P, T, B = d.pt
            from .core.stats import eigen_stats
            rows.append(_row("P axes, V1", _att(eigen_stats(P).eigenvectors[0])))
            rows.append(_row("T axes, V1", _att(eigen_stats(T).eigenvectors[0])))
        for pl in item.layers:
            if pl.kind != "paleostress" or not pl.visible:
                continue
            st = pl.style
            try:
                res = d.paleostress(st.method, **st.inversion_kwargs())
            except ValueError as exc:
                rows.append(_row(f"Paleostress ({METHODS[st.method]})",
                                 f"<span style='color:#b2182b'>{html.escape(str(exc))}</span>"))
                continue
            rows.append(_row("Paleostress inversion", f"<b>{METHODS[st.method]}</b>, "
                             f"{res.n_faults} faults used"))
            for i, lab in enumerate(("σ1", "σ2", "σ3")):
                rows.append(_row(f"  {lab}", _att(res.axes[i])))
            if np.isfinite(res.phi):
                rows.append(_row("  Stress ratio R = (σ2−σ3)/(σ1−σ3)", f"{res.phi:.3f}"))
                rows.append(_row("  Regime (Delvaux et al. 1997)", f"{res.regime} (R′ = {res.r_prime:.2f})"))
            else:
                rows.append(_row("  Stress ratio", "not defined for this method (axes only)"))
            rows.append(_row("  SHmax / SHmin azimuth", f"{res.shmax:05.1f}° / {(res.shmax + 90) % 180:05.1f}°"))
            if np.isfinite(res.ang).any():
                rows.append(_row("  ANG (slip vs. resolved shear)", f"mean {np.nanmean(res.ang):.1f}°, "
                                 f"max {np.nanmax(res.ang):.1f}°"))
            if np.isfinite(res.rup).any():
                rows.append(_row("  RUP (Angelier 1990)", f"mean {np.nanmean(res.rup):.1f} %, "
                                 f"max {np.nanmax(res.rup):.1f} %"))
            if st.method == "vavrycuk":
                inf = res.info
                rows.append(_row("  Friction μ", f"{inf['friction']:.2f}" + (" (searched 0.2–1.2)" if inf["friction_optimized"] else " (fixed)")
                                 + f"; mean fault instability {inf['mean_instability']:.2f} (Vavryčuk 2014)"))
                rows.append(_row("  Other nodal plane chosen", f"{len(inf['second_plane'])} of {res.n_faults}: rows "
                                 + ", ".join(str(i + 1) for i in inf["second_plane"])))
                if not inf["converged"]:
                    rows.append(_row("  Warning", "<b>plane choice did not converge</b> - try a fixed friction"))
            if "iterations" in res.info:
                rows.append(_row("  Iterations", f"{res.info['iterations']}"
                                 + ("" if res.info["converged"] else " <b>(not converged)</b>")))
            if st.bootstrap:
                try:
                    b = d.paleostress_bootstrap(st.method, compute=False, **st.bootstrap_kwargs())
                except ValueError as exc:
                    b = html.escape(f"failed: {exc}")
                if isinstance(b, str):
                    rows.append(_row("  Bootstrap", b))
                elif b is None:
                    rows.append(_row("  Bootstrap", "not computed yet (open the stereonet or Paleostress tab)"))
                else:
                    cones = b.cone(res.axes, st.confidence)
                    txt = (f"{len(b.axes)} of {b.n_boot} replicates (seed {b.seed}); {st.confidence:g} % of "
                           "replicate axes within " + ", ".join(f"σ{k + 1} {cones[k]:.1f}°" for k in range(3)))
                    lo, hi = b.phi_interval(st.confidence)
                    if np.isfinite(lo):
                        txt += f"; R {lo:.2f}–{hi:.2f}"
                    if b.failed:
                        txt += f"; {b.failed} failed ({html.escape(b.first_error)})"
                    rows.append(_row("  Bootstrap (faults resampled)", txt))
            if st.tendency and res.tensor is not None:
                td = dilation_tendency(res, d.kinematics[0])
                rows.append(_row("  Dilation tendency of the faults", f"median {np.median(td):.2f}, "
                                 f"range {td.min():.2f}–{td.max():.2f}"))
        dl = item.layer("dihedra")
        if dl is not None and dl.visible:
            st = dl.style
            try:
                res = d.dihedra(st.method, GRID_DETAIL[st.grid], **st.analysis_kwargs())
            except ValueError as exc:
                rows.append(_row("Right dihedra", f"<span style='color:#b2182b'>{html.escape(str(exc))}</span>"))
            else:
                rows.append(_row("Right dihedra", f"<b>{DMETHODS[st.method]}</b>, {len(res.used)} faults"))
                full = res.values >= 100.0 - 1e-9
                if full.any():
                    from .core.density import DensityResult
                    v, ntop = DensityResult(res.nodes, res.values, res.values, "%", "", ()).max_direction
                    rows.append(_row("  100 % P region centre", f"{_att(v)} ({int(full.sum())} nodes)"))
                else:
                    rows.append(_row("  100 % P region", f"none (maximum {res.values.max():.0f} %) - "
                                     "some faults are incompatible"))
                if res.axes is not None:
                    cv = res.counting_values(res.axes)
                    for i, lab in enumerate(("σ1", "σ2", "σ3")):
                        raw = f"raw {_att(res.raw_axes[i])}, " if i != 1 else ""
                        rows.append(_row(f"  {lab}", f"{_att(res.axes[i])} ({raw}C.V. {cv[i]:.0f} % P)"))
                if st.method == "delvaux":
                    rows.append(_row("  Stress ratio R = P%(σ2)/100", f"{res.ratio:.2f} (empirical, ±0.1; "
                                     "reliable for 0.25 < R < 0.75 - Delvaux & Sperner 2003)"))
                    rp, regime, shmax = res.regime()
                    rows.append(_row("  R′, regime", f"{rp:.2f}, {regime} (Delvaux et al. 1997)"))
                    rows.append(_row("  SHmax / SHmin", f"{shmax:05.1f}° / {(shmax + 90) % 180:05.1f}°"))
                    ok = np.isfinite(res.cd)
                    rows.append(_row("  Counting deviation (%)", f"mean {np.nanmean(res.cd):.1f} ± "
                                     f"{np.nanstd(res.cd[res.used]):.1f} (used faults); per row: "
                                     + ", ".join(f"{i + 1}: {res.cd[i]:.1f}" for i in np.flatnonzero(ok))))
                    if len(res.rejected):
                        rows.append(_row("  Rejected (counting deviation)",
                                         "rows " + ", ".join(str(i + 1) for i in res.rejected)))
                if st.method == "lisle":
                    inf = res.info
                    rows.append(_row("  σ1 / σ3 field nodes", f"{inf['nodes_sigma1_rd']} → {inf['nodes_sigma1']} / "
                                     f"{inf['nodes_sigma3_rd']} → {inf['nodes_sigma3']} (right dihedra → trihedra)"))
                    if inf.get("heterogeneous"):
                        rows.append(_row("  Result", "<b>fields eliminated: no single stress state fits all faults</b>"))
    if d.kind == "azimuths" and d.has_length:
        rows.append(_row("Length", f"total {d.length.sum():.4g}, mean {d.length.mean():.4g}, "
                         f"min {d.length.min():.4g}, max {d.length.max():.4g}"))
    seen = set()
    for rl in item.layers:
        if rl.kind != "rose":
            continue
        try:
            _, _, cs, axial, what, wlabel = rose_values(item, rl.style)
        except ValueError as exc:
            rows.append(_row("Rose diagram", f"<span style='color:#b2182b'>{html.escape(str(exc))}</span>"))
            continue
        key = (what, wlabel, axial)
        if key in seen:
            continue
        seen.add(key)
        rows.append(_row(f"Circular mean of {what} ({wlabel})",
                         f"{cs.mean:05.1f}° ({'axial' if axial else 'vector'}), "
                         f"R̄ = {cs.mean_resultant:.3f}, circular s.d. = {cs.circular_std:.1f}°"))
    for lyr in item.layers:
        if lyr.kind == "slope" and d.kind == "planes":
            st = lyr.style
            p = SlopeParameters(st.face_dipdir, st.face_dip, st.friction, st.lateral_limit)
            res = kinematic_analysis(d.dipdir, d.dip, p, st.max_pairs, np.random.default_rng(st.seed))
            rows.append(_row("Kinematic analysis", f"slope {st.face_dipdir:05.1f}/{st.face_dip:04.1f}, "
                             f"φ = {st.friction:g}°, lateral limits ±{st.lateral_limit:g}°"))
            for k, (c, tot, pct) in res.summary().items():
                note = " (random sample of pairs)" if k.startswith("Wedge") and res.pairs_sampled else ""
                rows.append(_row(f"  · {k}", f"{c} / {tot} ({pct:.1f} %){note}"))
    tv = item.traverse
    if tv.kind != "none" and d.kind in ("planes", "faults"):
        where = (f"trend/plunge {tv.trend:05.1f}/{tv.plunge:04.1f}" if tv.kind == "linear"
                 else f"surface {tv.dipdir:05.1f}/{tv.dip:04.1f}")
        tw = item.terzaghi_weights(force=True)
        capped = int(np.sum(np.isclose(tw, 1.0 / np.sin(np.radians(tv.min_angle)))))
        rows.append(_row("Sampling traverse", f"{tv.kind}, {where}; Terzaghi W mean {tw.mean():.2f}, max {tw.max():.2f}, "
                         f"{capped} capped at the minimum bias angle {tv.min_angle:g}° - "
                         + ("<b>applied</b> to contours, rose and set means" if tv.apply else "not applied")))
    set_layers = [lyr for lyr in item.layers if lyr.kind == "set_window"]
    if set_layers:
        from .core.sets import OVERLAP
        conf = set_layers[0].style.confidence
        rows.append(_row("Sets (set windows)", f"overlap: {OVERLAP[item.set_overlap]}"))
        planes = d.kind in ("planes", "faults")
        assigned = np.zeros(len(d), bool)
        for name, idx, f, wm in item.set_statistics(conf):
            assigned[idx] = True
            if f is None:
                rows.append(_row(f"  {html.escape(name)}", f"n = {len(idx)} (need 2 for statistics)"))
                continue
            mean = _att(f.mean) + (f" (plane {_att_plane(f.mean)})" if planes else "")
            th = 81.0 / np.sqrt(f.kappa) if np.isfinite(f.kappa) and f.kappa > 0 else 0.0
            rows.append(_row(f"  {html.escape(name)}", f"n = {len(idx)}, mean {'pole ' if planes else ''}{mean}, "
                             f"K = {f.kappa:.1f}, α{100 * conf:g} = {f.alpha:.1f}°, θ63 = {th:.1f}°"))
            if wm is not None:
                thw = 81.0 / np.sqrt(wm.kappa) if np.isfinite(wm.kappa) and wm.kappa > 0 else 0.0
                rows.append(_row(f"  {html.escape(name)} Terzaghi-weighted",
                                 f"mean {'pole ' if planes else ''}{_att(wm.mean)}"
                                 + (f" (plane {_att_plane(wm.mean)})" if planes else "")
                                 + f", K = {wm.kappa:.1f}, α{100 * conf:g} = {wm.alpha:.1f}°, θ63 = {thw:.1f}° "
                                 "(weights normalised to sum N - Diederichs 1990)"))
        rows.append(_row("  Not in any set", f"{int((~assigned).sum())} of {len(d)}"))
    if d.kind == "directions":
        rows += _directions_rows(item)
    if d.kind == "ams":
        rows += _ams_rows(item)
    if d.kind == "small_circles":
        for i in range(len(d)):
            rows.append(_row(f"Circle {i + 1}", f"axis {d.trend[i]:05.1f}/{d.plunge[i]:04.1f}, half-angle {d.alpha[i]:g}°"))
    out.append("<table>" + "".join(rows) + "</table>")
    return "\n".join(out)


def _directions_rows(item) -> list:
    from .core.datasets import PMAG_COORDS
    from .core.paleomag import deenen_envelope, paleolatitude, pole_statistics, vandamme_cutoff
    d = item.data
    rows = [_row("Coordinates", PMAG_COORDS[d.coords]
                 + ("; bedding given" if d.has_bedding else "")
                 + ("; site locations given" if d.has_sites else ""))]
    lyr = item.layer("pm_mean")
    conf = lyr.style.confidence if lyr is not None else 0.95
    c = f"{100 * conf:g}"
    vgp = d.coords == "vgp"

    def a_txt(a):
        return f"{a:.1f}°" if a <= 90 else "> 90° (undefined)"

    for polarity in (("all", "split") if vgp else ("all", "split", "common")):
        for lab, idx, f in d.fisher_groups(conf, polarity):
            if polarity == "split" and len(idx) == len(d):
                continue
            if vgp:
                rows.append(_row(f"Mean pole ({lab})", f"lat {f.inc:+.1f}°, lon {f.dec:.1f}°E, A{c} = {a_txt(f.alpha)}, "
                                 f"K = {f.k:.1f}, N = {f.n}"))
            else:
                rows.append(_row(f"Fisher mean ({lab})", f"D/I = {f.dec:05.1f}/{f.inc:+05.1f}, α{c} = {a_txt(f.alpha)}, "
                                 f"k = {f.k:.1f}, θ63 = {f.csd:.1f}°, R = {f.R:.3f}, N = {f.n}"))
    if not vgp and len(d) >= 2:
        com = d.fisher_groups(conf, "common")
        if com:
            f = com[0][2]
            rows.append(_row("Paleolatitude (common-polarity mean)", f"{float(paleolatitude(f.inc)):+.1f}° "
                             "(geocentric axial dipole, tan I = 2 tan λ)"))
    if vgp and len(d) >= 3:
        p = pole_statistics(d.inc, d.dec, conf)
        lo, hi = deenen_envelope(p.n)
        ok = "inside" if lo <= p.A95 <= hi else ("below A95min: secular variation possibly under-sampled" if p.A95 < lo
                                                 else "above A95max: extra scatter beyond secular variation")
        rows.append(_row("Paleopole (VGPs as north poles)",
                         f"lat {p.lat:+.1f}°, lon {p.lon:.1f}°E, A{c} = {p.A95:.1f}°, K = {p.K:.1f}, "
                         f"ASD = {p.asd:.1f}°, N = {p.n}"))
        rows.append(_row("  Deenen et al. (2011) envelope", f"A95min {lo:.1f}°, A95max {hi:.1f}° - {ok}"))
        try:
            keep, A, asd = vandamme_cutoff(d.inc, d.dec)
            rows.append(_row("  Vandamme (1994) cut-off", f"A = {A:.1f}° (ASD {asd:.1f}°): {int((~keep).sum())} of "
                             f"{len(d)} VGPs beyond it"))
        except ValueError as exc:
            rows.append(_row("  Vandamme (1994) cut-off", f"not computed: {exc}"))
    if not vgp and d.has_sites and len(d) >= 3:
        r = d.vgp()
        p = pole_statistics(r.lat, r.lon, conf)
        rows.append(_row("VGPs (from these directions)", f"mean pole lat {p.lat:+.1f}°, lon {p.lon:.1f}°E, "
                         f"A{c} = {p.A95:.1f}°, K = {p.K:.1f}, ASD = {p.asd:.1f}°, N = {p.n} "
                         "(use 'Virtual geomagnetic poles' in the Layers menu for the full analysis)"))
        if r.dp is not None and np.any(np.isfinite(r.dp)):
            rows.append(_row("  dp / dm (from site α95)", f"dp {np.nanmin(r.dp):.1f}–{np.nanmax(r.dp):.1f}°, "
                             f"dm {np.nanmin(r.dm):.1f}–{np.nanmax(r.dm):.1f}°"))
    fold = item.layer("pm_fold")
    if fold is not None and fold.visible:
        ft = d.fold_test(**fold.style.test_kwargs())
        rows.append(_row("Fold test (Tauxe & Watson 1994)",
                         f"maximum τ1 at {ft.lower:g}–{ft.upper:g} % untilting ({100 * ft.confidence:g} %, "
                         f"{ft.n_boot} pseudo-samples, seed {ft.seed}); data {ft.best:g} % - {ft.verdict}"))
        if fold.style.mcelhinny:
            m = d.fold_test_mcelhinny()
            rows.append(_row("  McElhinny (1964)", f"k {m.k_geo:.1f} (geographic) / {m.k_tilt:.1f} (tilt-corrected), "
                             f"ratio {m.ratio:.2f}, F95 {m.f95:.2f}, F99 {m.f99:.2f} - {m.verdict}"))
    rev = item.layer("pm_reversal")
    if rev is not None and rev.visible:
        rt = d.reversal_test(**rev.style.test_kwargs())
        rows.append(_row("Reversal test", f"mode 1 N = {len(rt.mode1)}, mode 2 N = {len(rt.mode2)} (inverted)"))
        if rt.watson is not None:
            w = rt.watson
            rows.append(_row("  Watson V_w (McFadden & McElhinny 1990)",
                             f"V = {w.V:.2f}, critical {w.V_crit:.2f}; angle {w.angle:.1f}°, critical angle "
                             f"{w.critical_angle:.1f}° - " + (f"positive, class {w.classification}" if w.passed
                                                             else "negative") + f" ({w.n_sim} simulations, seed {w.seed})"))
        if rt.bootstrap is not None:
            b = rt.bootstrap
            rows.append(_row("  Bootstrap (Tauxe 2010)", ("positive" if b.passed else "negative")
                             + " - 95 % intervals of x, y, z: "
                             + ", ".join(f"{ax} {'overlap' if o else 'distinct'}" for ax, o in zip("xyz", b.overlap))
                             + f" ({b.n_boot} replicates)"))
    return rows


def _ams_rows(item) -> list:
    from .core.ams import shape_parameters
    from .core.datasets import AMS_COORDS
    d = item.data
    sp = d.shape
    rows = [_row("Coordinates", AMS_COORDS[d.coords] + f"; type {html.escape(d.aniso_type)}"
                 + (f"; {len(set(d.groups))} samples/sites" if d.groups else ""))]
    rows.append(_row("Specimens: Pj", f"{np.min(sp.Pj):.3f} – {np.max(sp.Pj):.3f} (median {np.median(sp.Pj):.3f})"))
    rows.append(_row("Specimens: T", f"{np.min(sp.T):+.2f} – {np.max(sp.T):+.2f} (median {np.median(sp.T):+.2f}); "
                     f"{int((sp.T > 0).sum())} oblate, {int((sp.T <= 0).sum())} prolate"))
    if d.bulk is not None and np.any(np.isfinite(d.bulk)):
        rows.append(_row("Bulk susceptibility", f"median {np.nanmedian(d.bulk):.3g}"))
    if len(d) >= 2:
        h = d.hext
        ms = shape_parameters(h.tau[None, :])
        for i in range(3):
            s1, _, s2, _ = h.ellipse(i)
            rows.append(_row(f"Mean k{i + 1}", f"{_att(h.V[i])}, τ = {h.tau[i]:.5f}; Hext 95 %: {s1:.1f}° × {s2:.1f}°"))
        rows.append(_row("  Mean tensor shape", f"Pj = {ms.Pj[0]:.3f}, T = {ms.T[0]:+.2f}, L = {ms.L[0]:.3f}, "
                         f"F = {ms.F[0]:.3f}, P = {ms.P[0]:.3f}"))
        rows.append(_row("  Hext / Jelinek tests", f"σ = {h.sigma:.2e}, nf = {h.nf}; F = {h.F:.1f} (crit {h.F_crit:.2f}: "
                         f"{'anisotropic' if h.anisotropic else 'not distinguishable from isotropic'}), "
                         f"F12 = {h.F12:.1f}, F23 = {h.F23:.1f} (crit {h.F12_crit:.2f}: "
                         f"k1 {'≠' if h.F12 > h.F12_crit else '='} k2, k2 {'≠' if h.F23 > h.F12_crit else '='} k3)"))
    lyr = item.layer("ams_mean")
    if lyr is not None and lyr.visible and lyr.style.method == "bootstrap" and len(d) >= 3:
        b = d.bootstrap(lyr.style.n_boot, lyr.style.seed, 0.95)
        for i, e in enumerate(b.ellipses):
            rows.append(_row(f"Bootstrap k{i + 1}", f"{_att(e.mean)}; Kent 95 %: ζ = {e.zeta:.1f}° "
                             f"(toward {_att(e.zeta_axis)}), η = {e.eta:.1f}°; τ σ = {b.tau_sigma[i]:.5f}"))
        rows.append(_row("  Bootstrap", f"{b.n_boot} replicates (specimens resampled), seed {b.seed}"))
    return rows


def _att_plane(pole) -> str:
    t, p = vector_to_line(np.asarray(pole))
    return f"{(float(t) + 180) % 360:05.1f}/{90 - float(p):04.1f} (dip dir/dip)"


def project_report(project: Project, items=None) -> str:
    items = project.items if items is None else items
    css = ("<style>body{font-family:sans-serif;font-size:10pt} td{padding:1px 10px 1px 0;vertical-align:top}"
           "h3{margin-bottom:2px} table{border-collapse:collapse}</style>")
    parts = [css, f"<p><small>OpenStereo {__version__} &mdash; attitudes as trend/plunge unless noted; "
             "angles in degrees; MUD = multiples of uniform distribution.</small></p>"]
    for it in items:
        try:
            parts.append(item_report(it))
        except ValueError as exc:
            parts.append(f"<h3>{html.escape(it.name)}</h3><p style='color:#b2182b'>{html.escape(str(exc))}</p>")
    return "\n".join(parts)
