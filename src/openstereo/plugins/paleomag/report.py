"""Statistics-report rows of direction and anisotropy datasets."""
from __future__ import annotations

import html

import numpy as np

from openstereo.i18n import _
from openstereo.report import att


def directions_rows(item) -> list:
    from .datasets import PMAG_COORDS
    from .paleomag import deenen_envelope, paleolatitude, pole_statistics, vandamme_cutoff
    d = item.data
    rows = [(_("Coordinates"), _(PMAG_COORDS[d.coords])
             + (_("; bedding given") if d.has_bedding else "")
             + (_("; site locations given") if d.has_sites else ""))]
    lyr = item.layer("pm_mean")
    conf = lyr.style.confidence if lyr is not None else 0.95
    c = f"{100 * conf:g}"
    vgp = d.coords == "vgp"

    def a_txt(a):
        return f"{a:.1f}°" if a <= 90 else _("> 90° (undefined)")

    for polarity in (("all", "split") if vgp else ("all", "split", "common")):
        for lab, idx, f in d.fisher_groups(conf, polarity):
            if polarity == "split" and len(idx) == len(d):
                continue
            if vgp:
                rows.append((_("Mean pole ({group})").format(group=_(lab)),
                             _("lat {lat}°, lon {lon}°E").format(lat=f"{f.inc:+.1f}", lon=f"{f.dec:.1f}")
                             + f", A{c} = {a_txt(f.alpha)}, K = {f.k:.1f}, N = {f.n}"))
            else:
                rows.append((_("Fisher mean ({group})").format(group=_(lab)),
                             f"D/I = {f.dec:05.1f}/{f.inc:+05.1f}, α{c} = {a_txt(f.alpha)}, "
                             f"k = {f.k:.1f}, θ63 = {f.csd:.1f}°, R = {f.R:.3f}, N = {f.n}"))
    if not vgp and len(d) >= 2:
        com = d.fisher_groups(conf, "common")
        if com:
            f = com[0][2]
            rows.append((_("Paleolatitude (common-polarity mean)"),
                         _("{lat}° (geocentric axial dipole, tan I = 2 tan λ)").format(
                             lat=f"{float(paleolatitude(f.inc)):+.1f}")))
    if vgp and len(d) >= 3:
        p = pole_statistics(d.inc, d.dec, conf)
        lo, hi = deenen_envelope(p.n)
        ok = (_("inside") if lo <= p.A95 <= hi else
              _("below A95min: secular variation possibly under-sampled") if p.A95 < lo else
              _("above A95max: extra scatter beyond secular variation"))
        rows.append((_("Paleopole (VGPs as north poles)"),
                     _("lat {lat}°, lon {lon}°E").format(lat=f"{p.lat:+.1f}", lon=f"{p.lon:.1f}")
                     + f", A{c} = {p.A95:.1f}°, K = {p.K:.1f}, ASD = {p.asd:.1f}°, N = {p.n}"))
        rows.append(("  " + _("Deenen et al. (2011) envelope"),
                     f"A95min {lo:.1f}°, A95max {hi:.1f}° - {ok}"))
        try:
            keep, A, asd = vandamme_cutoff(d.inc, d.dec)
            rows.append(("  " + _("Vandamme (1994) cut-off"),
                         _("A = {A}° (ASD {asd}°): {n} of {total} VGPs beyond it").format(
                             A=f"{A:.1f}", asd=f"{asd:.1f}", n=int((~keep).sum()), total=len(d))))
        except ValueError as exc:
            rows.append(("  " + _("Vandamme (1994) cut-off"), _("not computed: {error}").format(error=exc)))
    if not vgp and d.has_sites and len(d) >= 3:
        r = d.vgp()
        p = pole_statistics(r.lat, r.lon, conf)
        rows.append((_("VGPs (from these directions)"),
                     _("mean pole lat {lat}°, lon {lon}°E").format(lat=f"{p.lat:+.1f}", lon=f"{p.lon:.1f}")
                     + f", A{c} = {p.A95:.1f}°, K = {p.K:.1f}, ASD = {p.asd:.1f}°, N = {p.n} "
                     + _("(use 'Virtual geomagnetic poles' in the Layers menu for the full analysis)")))
        if r.dp is not None and np.any(np.isfinite(r.dp)):
            rows.append(("  " + _("dp / dm (from site α95)"),
                         f"dp {np.nanmin(r.dp):.1f}–{np.nanmax(r.dp):.1f}°, "
                         f"dm {np.nanmin(r.dm):.1f}–{np.nanmax(r.dm):.1f}°"))
    fold = item.layer("pm_fold")
    if fold is not None and fold.visible:
        ft = d.fold_test(**fold.style.test_kwargs())
        rows.append((_("Fold test (Tauxe & Watson 1994)"),
                     _("maximum τ1 at {lo}–{hi} % untilting ({conf} %, {n} pseudo-samples, seed {seed}); "
                       "data {best} % - {verdict}").format(
                         lo=f"{ft.lower:g}", hi=f"{ft.upper:g}", conf=f"{100 * ft.confidence:g}", n=ft.n_boot,
                         seed=ft.seed, best=f"{ft.best:g}", verdict=ft.verdict)))
        if fold.style.mcelhinny:
            m = d.fold_test_mcelhinny()
            rows.append(("  McElhinny (1964)",
                         _("k {kg} (geographic) / {kt} (tilt-corrected), ratio {ratio}, F95 {f95}, F99 {f99} "
                           "- {verdict}").format(
                             kg=f"{m.k_geo:.1f}", kt=f"{m.k_tilt:.1f}", ratio=f"{m.ratio:.2f}",
                             f95=f"{m.f95:.2f}", f99=f"{m.f99:.2f}", verdict=m.verdict)))
    rev = item.layer("pm_reversal")
    if rev is not None and rev.visible:
        rt = d.reversal_test(**rev.style.test_kwargs())
        rows.append((_("Reversal test"), _("mode 1 N = {n1}, mode 2 N = {n2} (inverted)").format(
            n1=len(rt.mode1), n2=len(rt.mode2))))
        if rt.watson is not None:
            w = rt.watson
            res = _("positive, class {cls}").format(cls=w.classification) if w.passed else _("negative")
            rows.append(("  " + _("Watson V_w (McFadden & McElhinny 1990)"),
                         _("V = {V}, critical {Vc}; angle {a}°, critical angle {ac}° - {result} "
                           "({n} simulations, seed {seed})").format(
                             V=f"{w.V:.2f}", Vc=f"{w.V_crit:.2f}", a=f"{w.angle:.1f}", ac=f"{w.critical_angle:.1f}",
                             result=res, n=w.n_sim, seed=w.seed)))
        if rt.bootstrap is not None:
            b = rt.bootstrap
            parts = ", ".join(f"{ax} {_('overlap') if o else _('distinct')}" for ax, o in zip("xyz", b.overlap))
            rows.append(("  " + _("Bootstrap (Tauxe 2010)"),
                         _("{result} - 95 % intervals of x, y, z: {parts} ({n} replicates)").format(
                             result=_("positive") if b.passed else _("negative"), parts=parts, n=b.n_boot)))
    return rows


def ams_rows(item) -> list:
    from .ams import shape_parameters
    from .datasets import AMS_COORDS
    d = item.data
    sp = d.shape
    rows = [(_("Coordinates"), _(AMS_COORDS[d.coords])
             + _("; type {type}").format(type=html.escape(d.aniso_type))
             + (_("; {n} samples/sites").format(n=len(set(d.groups))) if d.groups else ""))]
    rows.append((_("Specimens: Pj"), _("{lo} – {hi} (median {median})").format(
        lo=f"{np.min(sp.Pj):.3f}", hi=f"{np.max(sp.Pj):.3f}", median=f"{np.median(sp.Pj):.3f}")))
    rows.append((_("Specimens: T"), _("{lo} – {hi} (median {median}); {n_oblate} oblate, {n_prolate} prolate").format(
        lo=f"{np.min(sp.T):+.2f}", hi=f"{np.max(sp.T):+.2f}", median=f"{np.median(sp.T):+.2f}",
        n_oblate=int((sp.T > 0).sum()), n_prolate=int((sp.T <= 0).sum()))))
    if d.bulk is not None and np.any(np.isfinite(d.bulk)):
        rows.append((_("Bulk susceptibility"), _("median {median}").format(median=f"{np.nanmedian(d.bulk):.3g}")))
    if len(d) >= 2:
        h = d.hext
        ms = shape_parameters(h.tau[None, :])
        for i in range(3):
            s1, _a1, s2, _a2 = h.ellipse(i)
            rows.append((_("Mean k{i}").format(i=i + 1),
                         f"{att(h.V[i])}, τ = {h.tau[i]:.5f}; Hext 95 %: {s1:.1f}° × {s2:.1f}°"))
        rows.append(("  " + _("Mean tensor shape"), f"Pj = {ms.Pj[0]:.3f}, T = {ms.T[0]:+.2f}, L = {ms.L[0]:.3f}, "
                     f"F = {ms.F[0]:.3f}, P = {ms.P[0]:.3f}"))
        rows.append(("  " + _("Hext / Jelinek tests"),
                     f"σ = {h.sigma:.2e}, nf = {h.nf}; F = {h.F:.1f} ("
                     + _("crit {crit}: {result}").format(
                         crit=f"{h.F_crit:.2f}",
                         result=_("anisotropic") if h.anisotropic else _("not distinguishable from isotropic"))
                     + f"), F12 = {h.F12:.1f}, F23 = {h.F23:.1f} ("
                     + _("crit {crit}: {result}").format(
                         crit=f"{h.F12_crit:.2f}",
                         result=f"k1 {'≠' if h.F12 > h.F12_crit else '='} k2, "
                                f"k2 {'≠' if h.F23 > h.F12_crit else '='} k3") + ")"))
    lyr = item.layer("ams_mean")
    if lyr is not None and lyr.visible and lyr.style.method == "bootstrap" and len(d) >= 3:
        b = d.bootstrap(lyr.style.n_boot, lyr.style.seed, 0.95)
        for i, e in enumerate(b.ellipses):
            rows.append((_("Bootstrap k{i}").format(i=i + 1),
                         _("{axis}; Kent 95 %: ζ = {zeta}° (toward {zeta_axis}), η = {eta}°; τ σ = {tau_sigma}").format(
                             axis=att(e.mean), zeta=f"{e.zeta:.1f}", zeta_axis=att(e.zeta_axis), eta=f"{e.eta:.1f}",
                             tau_sigma=f"{b.tau_sigma[i]:.5f}")))
        rows.append(("  " + _("Bootstrap"), _("{n} replicates (specimens resampled), seed {seed}").format(
            n=b.n_boot, seed=b.seed)))
    return rows
