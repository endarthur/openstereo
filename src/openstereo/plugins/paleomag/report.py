"""Statistics-report rows of direction and anisotropy datasets."""
from __future__ import annotations

import html

import numpy as np

from openstereo.report import att


def directions_rows(item) -> list:
    from .datasets import PMAG_COORDS
    from .paleomag import deenen_envelope, paleolatitude, pole_statistics, vandamme_cutoff
    d = item.data
    rows = [("Coordinates", PMAG_COORDS[d.coords]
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
                rows.append((f"Mean pole ({lab})", f"lat {f.inc:+.1f}°, lon {f.dec:.1f}°E, A{c} = {a_txt(f.alpha)}, "
                                 f"K = {f.k:.1f}, N = {f.n}"))
            else:
                rows.append((f"Fisher mean ({lab})", f"D/I = {f.dec:05.1f}/{f.inc:+05.1f}, α{c} = {a_txt(f.alpha)}, "
                                 f"k = {f.k:.1f}, θ63 = {f.csd:.1f}°, R = {f.R:.3f}, N = {f.n}"))
    if not vgp and len(d) >= 2:
        com = d.fisher_groups(conf, "common")
        if com:
            f = com[0][2]
            rows.append(("Paleolatitude (common-polarity mean)", f"{float(paleolatitude(f.inc)):+.1f}° "
                             "(geocentric axial dipole, tan I = 2 tan λ)"))
    if vgp and len(d) >= 3:
        p = pole_statistics(d.inc, d.dec, conf)
        lo, hi = deenen_envelope(p.n)
        ok = "inside" if lo <= p.A95 <= hi else ("below A95min: secular variation possibly under-sampled" if p.A95 < lo
                                                 else "above A95max: extra scatter beyond secular variation")
        rows.append(("Paleopole (VGPs as north poles)",
                         f"lat {p.lat:+.1f}°, lon {p.lon:.1f}°E, A{c} = {p.A95:.1f}°, K = {p.K:.1f}, "
                         f"ASD = {p.asd:.1f}°, N = {p.n}"))
        rows.append(("  Deenen et al. (2011) envelope", f"A95min {lo:.1f}°, A95max {hi:.1f}° - {ok}"))
        try:
            keep, A, asd = vandamme_cutoff(d.inc, d.dec)
            rows.append(("  Vandamme (1994) cut-off", f"A = {A:.1f}° (ASD {asd:.1f}°): {int((~keep).sum())} of "
                             f"{len(d)} VGPs beyond it"))
        except ValueError as exc:
            rows.append(("  Vandamme (1994) cut-off", f"not computed: {exc}"))
    if not vgp and d.has_sites and len(d) >= 3:
        r = d.vgp()
        p = pole_statistics(r.lat, r.lon, conf)
        rows.append(("VGPs (from these directions)", f"mean pole lat {p.lat:+.1f}°, lon {p.lon:.1f}°E, "
                         f"A{c} = {p.A95:.1f}°, K = {p.K:.1f}, ASD = {p.asd:.1f}°, N = {p.n} "
                         "(use 'Virtual geomagnetic poles' in the Layers menu for the full analysis)"))
        if r.dp is not None and np.any(np.isfinite(r.dp)):
            rows.append(("  dp / dm (from site α95)", f"dp {np.nanmin(r.dp):.1f}–{np.nanmax(r.dp):.1f}°, "
                             f"dm {np.nanmin(r.dm):.1f}–{np.nanmax(r.dm):.1f}°"))
    fold = item.layer("pm_fold")
    if fold is not None and fold.visible:
        ft = d.fold_test(**fold.style.test_kwargs())
        rows.append(("Fold test (Tauxe & Watson 1994)",
                         f"maximum τ1 at {ft.lower:g}–{ft.upper:g} % untilting ({100 * ft.confidence:g} %, "
                         f"{ft.n_boot} pseudo-samples, seed {ft.seed}); data {ft.best:g} % - {ft.verdict}"))
        if fold.style.mcelhinny:
            m = d.fold_test_mcelhinny()
            rows.append(("  McElhinny (1964)", f"k {m.k_geo:.1f} (geographic) / {m.k_tilt:.1f} (tilt-corrected), "
                             f"ratio {m.ratio:.2f}, F95 {m.f95:.2f}, F99 {m.f99:.2f} - {m.verdict}"))
    rev = item.layer("pm_reversal")
    if rev is not None and rev.visible:
        rt = d.reversal_test(**rev.style.test_kwargs())
        rows.append(("Reversal test", f"mode 1 N = {len(rt.mode1)}, mode 2 N = {len(rt.mode2)} (inverted)"))
        if rt.watson is not None:
            w = rt.watson
            rows.append(("  Watson V_w (McFadden & McElhinny 1990)",
                             f"V = {w.V:.2f}, critical {w.V_crit:.2f}; angle {w.angle:.1f}°, critical angle "
                             f"{w.critical_angle:.1f}° - " + (f"positive, class {w.classification}" if w.passed
                                                             else "negative") + f" ({w.n_sim} simulations, seed {w.seed})"))
        if rt.bootstrap is not None:
            b = rt.bootstrap
            rows.append(("  Bootstrap (Tauxe 2010)", ("positive" if b.passed else "negative")
                             + " - 95 % intervals of x, y, z: "
                             + ", ".join(f"{ax} {'overlap' if o else 'distinct'}" for ax, o in zip("xyz", b.overlap))
                             + f" ({b.n_boot} replicates)"))
    return rows


def ams_rows(item) -> list:
    from .ams import shape_parameters
    from .datasets import AMS_COORDS
    d = item.data
    sp = d.shape
    rows = [("Coordinates", AMS_COORDS[d.coords] + f"; type {html.escape(d.aniso_type)}"
                 + (f"; {len(set(d.groups))} samples/sites" if d.groups else ""))]
    rows.append(("Specimens: Pj", f"{np.min(sp.Pj):.3f} – {np.max(sp.Pj):.3f} (median {np.median(sp.Pj):.3f})"))
    rows.append(("Specimens: T", f"{np.min(sp.T):+.2f} – {np.max(sp.T):+.2f} (median {np.median(sp.T):+.2f}); "
                     f"{int((sp.T > 0).sum())} oblate, {int((sp.T <= 0).sum())} prolate"))
    if d.bulk is not None and np.any(np.isfinite(d.bulk)):
        rows.append(("Bulk susceptibility", f"median {np.nanmedian(d.bulk):.3g}"))
    if len(d) >= 2:
        h = d.hext
        ms = shape_parameters(h.tau[None, :])
        for i in range(3):
            s1, _, s2, _ = h.ellipse(i)
            rows.append((f"Mean k{i + 1}", f"{att(h.V[i])}, τ = {h.tau[i]:.5f}; Hext 95 %: {s1:.1f}° × {s2:.1f}°"))
        rows.append(("  Mean tensor shape", f"Pj = {ms.Pj[0]:.3f}, T = {ms.T[0]:+.2f}, L = {ms.L[0]:.3f}, "
                         f"F = {ms.F[0]:.3f}, P = {ms.P[0]:.3f}"))
        rows.append(("  Hext / Jelinek tests", f"σ = {h.sigma:.2e}, nf = {h.nf}; F = {h.F:.1f} (crit {h.F_crit:.2f}: "
                         f"{'anisotropic' if h.anisotropic else 'not distinguishable from isotropic'}), "
                         f"F12 = {h.F12:.1f}, F23 = {h.F23:.1f} (crit {h.F12_crit:.2f}: "
                         f"k1 {'≠' if h.F12 > h.F12_crit else '='} k2, k2 {'≠' if h.F23 > h.F12_crit else '='} k3)"))
    lyr = item.layer("ams_mean")
    if lyr is not None and lyr.visible and lyr.style.method == "bootstrap" and len(d) >= 3:
        b = d.bootstrap(lyr.style.n_boot, lyr.style.seed, 0.95)
        for i, e in enumerate(b.ellipses):
            rows.append((f"Bootstrap k{i + 1}", f"{att(e.mean)}; Kent 95 %: ζ = {e.zeta:.1f}° "
                             f"(toward {att(e.zeta_axis)}), η = {e.eta:.1f}°; τ σ = {b.tau_sigma[i]:.5f}"))
        rows.append(("  Bootstrap", f"{b.n_boot} replicates (specimens resampled), seed {b.seed}"))
    return rows
