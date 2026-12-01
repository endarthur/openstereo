"""Text/HTML statistics report for a project (no GUI dependency)."""
from __future__ import annotations

import html

import numpy as np

from . import __version__
from . import registry as R
from .core.orientation import vector_to_line
from .core.dihedra import METHODS as DMETHODS
from .core.paleostress import METHODS
from .i18n import _
from .plotting.rose import rose_values
from .project import GRID_DETAIL, GRID_LABELS, Project



def att(v) -> str:
    """trend/plunge of a unit vector as text (for report sections of plugins)."""
    return _att(v)


def _att(v) -> str:
    t, p = vector_to_line(np.asarray(v))
    return f"{float(t):05.1f}/{float(p):04.1f}"


def _row(k, v) -> str:
    return f"<tr><td>{html.escape(k)}</td><td>{v}</td></tr>"


def item_report(item) -> str:
    d = item.data
    out = [f"<h3>{html.escape(item.name)} <small>({html.escape(_(R.dataset_type(d).label))}, n = {len(d)})</small></h3>"]
    if item.source.get("path"):
        out.append("<p><small>" + _("Source: {path}").format(path=html.escape(str(item.source["path"])))
                   + (" &mdash; " + _("subset of {name}").format(name=html.escape(item.source["parent"]))
                      if item.source.get("parent") else "")
                   + "</small></p>")
    rows = []
    for sec in R.report_sections(d, first=True):  # plugins, before the base statistics
        rows += [_row(k, v) for k, v in sec.rows(item)]
    vec_data = d.planes if d.kind == "faults" else d
    if d.kind in ("planes", "lines", "faults") and len(vec_data) >= 3:
        e = vec_data.eigen
        what = _("poles") if d.kind != "lines" else _("lines")
        for i in range(3):
            extra = ""
            if d.kind != "lines":
                t, p = e.attitudes[i]
                extra = " &nbsp;(" + _("plane {attitude}").format(attitude=f"{(t + 180) % 360:05.1f}/{90 - p:04.1f}") + ")"
            rows.append(_row(f"V{i + 1} ({what})", f"{_att(e.eigenvectors[i])}{extra} &nbsp; S{i + 1} = {e.eigenvalues[i]:.4f}"))
        rows.append(_row("Woodcock K, C", f"{e.K:.3f}, {e.C:.3f}"))
        rows.append(_row("Vollmer P, G, R, B", f"{e.P:.3f}, {e.G:.3f}, {e.R:.3f}, {e.B:.3f}"))
        for i in range(3):
            rows.append(_row(_("Plane ⊥ V{i}").format(i=i + 1) + (_(" (best-fit girdle)") if i == 2 else ""),
                             _att_plane(e.eigenvectors[i])))
        fl = item.layer("fisher")
        conf = fl.style.confidence if fl is not None else 0.95
        f = vec_data.fisher(conf)
        rows.append(_row(_("Fisher mean"), _("{attitude} (axes oriented to V1)").format(attitude=_att(f.mean))))
        rows.append(_row(_("Resultant R, R/n"), f"{f.resultant:.2f}, {f.mean_resultant:.4f}"))
        rows.append(_row(_("Fisher k"), f"{f.kappa:.2f}"))
        rows.append(_row(_("Cone of confidence α{conf}").format(conf=f"{100 * conf:g}"), f"{f.alpha:.2f}°"))
        rows.append(_row(_("Spherical variance"), f"{f.spherical_variance:.4f}"))
        cl = item.layer("contours")
        if cl is not None and cl.visible and d.kind != "faults":
            st = cl.style
            res = d.density(st.method, GRID_DETAIL[st.grid], weights=item.terzaghi_weights(),
                            **st.density_kwargs())
            v, ntop = res.max_direction
            rows.append(_row(_("Density maximum"),
                             _("{value} {units} at {attitude} ({method}, {grid} grid").format(
                                 value=f"{res.maximum:.3g}", units=res.units, attitude=_att(v), method=st.method,
                                 grid=_(GRID_LABELS[st.grid]))
                             + (_(", plateau of {n} nodes").format(n=ntop) if ntop > 1 else "") + ")"))
            if res.method == "fisher":
                from .core.density import K_RULES
                rows.append(_row(_("Fisher kernel k"), f"{res.params[0]:.1f}"
                                 + (f" ({_(K_RULES[res.params[1]])})" if len(res.params) == 2 else _(" (fixed)"))))
            from .project import grid_warning
            warn = grid_warning(res, len(d), st.grid)
            if warn:
                rows.append(_row(_("Density grid"), f"<span style='color:#b2182b'>{html.escape(warn)}</span>"))
    if d.kind == "faults":
        n, s, known, misfit = d.kinematics
        rows.append(_row(_("Faults with known sense"), _("{n} of {total}").format(n=known.sum(), total=len(d))))
        rows.append(_row(_("Line-to-plane misfit"), _("mean {mean}°, max {max}°").format(
            mean=f"{misfit.mean():.1f}", max=f"{misfit.max():.1f}")
                         + (" &mdash; <b>" + _("check rows {rows}").format(
                             rows=", ".join(str(i + 1) for i in np.flatnonzero(misfit > 10)[:15]))
                            + "</b>" if np.any(misfit > 10) else "")))
        if known.sum() >= 3:
            P, T, B = d.pt
            from .core.stats import eigen_stats
            rows.append(_row(_("P axes, V1"), _att(eigen_stats(P).eigenvectors[0])))
            rows.append(_row(_("T axes, V1"), _att(eigen_stats(T).eigenvectors[0])))
        for pl in item.layers:
            if pl.kind != "paleostress" or not pl.visible:
                continue
            st = pl.style
            try:
                res = d.paleostress(st.method, **st.inversion_kwargs())
            except ValueError as exc:
                rows.append(_row(_("Paleostress ({method})").format(method=_(METHODS[st.method])),
                                 f"<span style='color:#b2182b'>{html.escape(str(exc))}</span>"))
                continue
            rows.append(_row(_("Paleostress inversion"), f"<b>{html.escape(_(METHODS[st.method]))}</b>, "
                             + _("{n} faults used").format(n=res.n_faults)))
            for i, lab in enumerate(("σ1", "σ2", "σ3")):
                rows.append(_row(f"  {lab}", _att(res.axes[i])))
            if np.isfinite(res.phi):
                rows.append(_row("  " + _("Stress ratio R = (σ2−σ3)/(σ1−σ3)"), f"{res.phi:.3f}"))
                rows.append(_row("  " + _("Regime (Delvaux et al. 1997)"), f"{_(res.regime)} (R′ = {res.r_prime:.2f})"))
            else:
                rows.append(_row("  " + _("Stress ratio"), _("not defined for this method (axes only)")))
            rows.append(_row("  " + _("SHmax / SHmin azimuth"), f"{res.shmax:05.1f}° / {(res.shmax + 90) % 180:05.1f}°"))
            if np.isfinite(res.ang).any():
                rows.append(_row("  " + _("ANG (slip vs. resolved shear)"), _("mean {mean}°, max {max}°").format(
                    mean=f"{np.nanmean(res.ang):.1f}", max=f"{np.nanmax(res.ang):.1f}")))
            if np.isfinite(res.rup).any():
                rows.append(_row("  RUP (Angelier 1990)", _("mean {mean} %, max {max} %").format(
                    mean=f"{np.nanmean(res.rup):.1f}", max=f"{np.nanmax(res.rup):.1f}")))
            if st.method == "vavrycuk":
                inf = res.info
                rows.append(_row("  " + _("Friction μ"), f"{inf['friction']:.2f}"
                                 + (_(" (searched 0.2–1.2)") if inf["friction_optimized"] else _(" (fixed)"))
                                 + "; " + _("mean fault instability {value} (Vavryčuk 2014)").format(
                                     value=f"{inf['mean_instability']:.2f}")))
                rows.append(_row("  " + _("Other nodal plane chosen"), _("{n} of {total}: rows {rows}").format(
                    n=len(inf["second_plane"]), total=res.n_faults,
                    rows=", ".join(str(i + 1) for i in inf["second_plane"]))))
                rows.append(_row("  " + _("Note"), _("Vavryčuk's method is meant for focal mechanisms, whose fault "
                                                     "plane is unknown: it may replace a plane by the auxiliary one. "
                                                     "For field faults, whose plane is known, use another method.")))
                if not inf["converged"]:
                    rows.append(_row("  " + _("Warning"), "<b>" + _("plane choice did not converge") + "</b> - "
                                     + _("try a fixed friction")))
            if "iterations" in res.info:
                rows.append(_row("  " + _("Iterations"), f"{res.info['iterations']}"
                                 + ("" if res.info["converged"] else " <b>" + _("(not converged)") + "</b>")))
            if st.bootstrap:
                try:
                    b = d.paleostress_bootstrap(st.method, compute=False, **st.bootstrap_kwargs())
                except ValueError as exc:
                    b = html.escape(_("failed: {error}").format(error=exc))
                if isinstance(b, str):
                    rows.append(_row("  Bootstrap", b))
                elif b is None:
                    rows.append(_row("  Bootstrap", _("not computed yet (open the stereonet or Paleostress tab)")))
                else:
                    cones = b.cone(res.axes, st.confidence)
                    txt = _("{done} of {n} replicates (seed {seed}); {conf} % of replicate axes within {cones}").format(
                        done=len(b.axes), n=b.n_boot, seed=b.seed, conf=f"{st.confidence:g}",
                        cones=", ".join(f"σ{k + 1} {cones[k]:.1f}°" for k in range(3)))
                    lo, hi = b.phi_interval(st.confidence)
                    if np.isfinite(lo):
                        txt += f"; R {lo:.2f}–{hi:.2f}"
                    if b.failed:
                        txt += "; " + _("{n} failed ({error})").format(n=b.failed, error=html.escape(b.first_error))
                    rows.append(_row("  " + _("Bootstrap (faults resampled)"), txt))
            if st.tendency and res.tensor is not None:
                tend, _upper, label = st.tendency_map(res)
                td = tend(d.kinematics[0])
                rows.append(_row("  " + _("{map} of the faults").format(map=label),
                                 _("median {median}, range {lo}–{hi}").format(
                                     median=f"{np.median(td):.2f}", lo=f"{td.min():.2f}", hi=f"{td.max():.2f}")))
        dl = item.layer("dihedra")
        if dl is not None and dl.visible:
            st = dl.style
            try:
                res = d.dihedra(st.method, GRID_DETAIL[st.grid], **st.analysis_kwargs())
            except ValueError as exc:
                rows.append(_row(_("Right dihedra"), f"<span style='color:#b2182b'>{html.escape(str(exc))}</span>"))
            else:
                rows.append(_row(_("Right dihedra"), f"<b>{html.escape(_(DMETHODS[st.method]))}</b>, "
                                 + _("{n} faults").format(n=len(res.used))))
                full = res.values >= 100.0 - 1e-9
                if st.method == "continuous":
                    ev = res.info["eigenvalues"]
                    rows.append(_row("  " + _("Continuous value"),
                                     _("P % = 50 (1 + C), C = mean of −2 (u·n)(u·s) (OpenStereo 2); range {lo}–{hi} %; "
                                       "eigenvalues of the summed tensor {values}").format(
                                         lo=f"{res.values.min():.0f}", hi=f"{res.values.max():.0f}",
                                         values=", ".join(f"{e:.3f}" for e in ev))))
                elif full.any():
                    from .core.density import DensityResult
                    v, ntop = DensityResult(res.nodes, res.values, res.values, "%", "", ()).max_direction
                    rows.append(_row("  " + _("100 % P region centre"), _("{attitude} ({n} nodes)").format(
                        attitude=_att(v), n=int(full.sum()))))
                else:
                    rows.append(_row("  " + _("100 % P region"), _("none (maximum {max} %) - some faults are "
                                                                   "incompatible").format(max=f"{res.values.max():.0f}")))
                if res.axes is not None:
                    cv = res.counting_values(res.axes)
                    for i, lab in enumerate(("σ1", "σ2", "σ3")):
                        raw = (_("raw {attitude}").format(attitude=_att(res.raw_axes[i])) + ", "
                               if i != 1 and st.method != "continuous" else "")
                        rows.append(_row(f"  {lab}", f"{_att(res.axes[i])} ({raw}" + _("C.V. {cv} % P").format(
                            cv=f"{cv[i]:.0f}") + ")"))
                if st.method == "delvaux":
                    rows.append(_row("  " + _("Stress ratio R = P%(σ2)/100"), _(
                        "{R} (empirical, ±0.1; reliable for 0.25 < R < 0.75 - Delvaux & Sperner 2003)").format(
                        R=f"{res.ratio:.2f}")))
                    rp, regime, shmax = res.regime()
                    rows.append(_row("  " + _("R′, regime"), f"{rp:.2f}, {_(regime)} (Delvaux et al. 1997)"))
                    rows.append(_row("  SHmax / SHmin", f"{shmax:05.1f}° / {(shmax + 90) % 180:05.1f}°"))
                    ok = np.isfinite(res.cd)
                    rows.append(_row("  " + _("Counting deviation (%)"),
                                     _("mean {mean} ± {sd} (used faults); per row: {rows}").format(
                                         mean=f"{np.nanmean(res.cd):.1f}", sd=f"{np.nanstd(res.cd[res.used]):.1f}",
                                         rows=", ".join(f"{i + 1}: {res.cd[i]:.1f}" for i in np.flatnonzero(ok)))))
                    if len(res.rejected):
                        rows.append(_row("  " + _("Rejected (counting deviation)"),
                                         _("rows {rows}").format(rows=", ".join(str(i + 1) for i in res.rejected))))
                if st.method == "lisle":
                    inf = res.info
                    rows.append(_row("  " + _("σ1 / σ3 field nodes"), f"{inf['nodes_sigma1_rd']} → {inf['nodes_sigma1']} / "
                                     f"{inf['nodes_sigma3_rd']} → {inf['nodes_sigma3']} ("
                                     + _("right dihedra → trihedra") + ")"))
                    if inf.get("heterogeneous"):
                        rows.append(_row("  " + _("Result"), "<b>" + _("fields eliminated: no single stress state "
                                                                        "fits all faults") + "</b>"))
    if d.kind == "azimuths" and d.has_length:
        rows.append(_row(_("Length"), _("total {total}, mean {mean}, min {min}, max {max}").format(
            total=f"{d.length.sum():.4g}", mean=f"{d.length.mean():.4g}", min=f"{d.length.min():.4g}",
            max=f"{d.length.max():.4g}")))
    seen = set()
    for rl in item.layers:
        if rl.kind != "rose":
            continue
        try:
            _edges, _pct, cs, axial, what, wlabel = rose_values(item, rl.style)
        except ValueError as exc:
            rows.append(_row(_("Rose diagram"), f"<span style='color:#b2182b'>{html.escape(str(exc))}</span>"))
            continue
        key = (what, wlabel, axial)
        if key in seen:
            continue
        seen.add(key)
        rows.append(_row(_("Circular mean of {what} ({weight})").format(what=_(what), weight=_(wlabel)),
                         f"{cs.mean:05.1f}° ({_('axial') if axial else _('vector')}), "
                         f"R̄ = {cs.mean_resultant:.3f}, " + _("circular s.d. = {sd}°").format(sd=f"{cs.circular_std:.1f}")))
    tv = item.traverse
    if tv.kind != "none" and d.kind in ("planes", "faults"):
        where = (_("linear, trend/plunge {attitude}").format(attitude=f"{tv.trend:05.1f}/{tv.plunge:04.1f}")
                 if tv.kind == "linear" else
                 _("planar, surface {attitude}").format(attitude=f"{tv.dipdir:05.1f}/{tv.dip:04.1f}"))
        tw = item.terzaghi_weights(force=True)
        capped = int(np.sum(np.isclose(tw, 1.0 / np.sin(np.radians(tv.min_angle)))))
        rows.append(_row(_("Sampling traverse"),
                         _("{where}; Terzaghi W mean {mean}, max {max}, {n} capped at the minimum bias angle "
                           "{angle}°").format(where=where, mean=f"{tw.mean():.2f}", max=f"{tw.max():.2f}", n=capped,
                                              angle=f"{tv.min_angle:g}") + " - "
                         + (_("<b>applied</b> to contours, rose and set means") if tv.apply else _("not applied"))))
    set_layers = [lyr for lyr in item.layers if lyr.kind == "set_window"]
    if set_layers:
        from .core.sets import OVERLAP
        conf = set_layers[0].style.confidence
        rows.append(_row(_("Sets (set windows)"), _("overlap: {rule}").format(rule=_(OVERLAP[item.set_overlap]))))
        planes = d.kind in ("planes", "faults")
        assigned = np.zeros(len(d), bool)
        for name, idx, f, wm in item.set_statistics(conf):
            assigned[idx] = True
            if f is None:
                rows.append(_row(f"  {name}", _("n = {n} (need 2 for statistics)").format(n=len(idx))))
                continue

            def mean_txt(v):
                if planes:
                    return _("mean pole {pole} (plane {plane})").format(pole=_att(v), plane=_att_plane(v))
                return _("mean {attitude}").format(attitude=_att(v))
            th = 81.0 / np.sqrt(f.kappa) if np.isfinite(f.kappa) and f.kappa > 0 else 0.0
            rows.append(_row(f"  {name}", f"n = {len(idx)}, {mean_txt(f.mean)}, "
                             f"K = {f.kappa:.1f}, α{100 * conf:g} = {f.alpha:.1f}°, θ63 = {th:.1f}°"))
            if wm is not None:
                thw = 81.0 / np.sqrt(wm.kappa) if np.isfinite(wm.kappa) and wm.kappa > 0 else 0.0
                rows.append(_row("  " + _("{name} Terzaghi-weighted").format(name=name),
                                 f"{mean_txt(wm.mean)}, K = {wm.kappa:.1f}, α{100 * conf:g} = {wm.alpha:.1f}°, "
                                 f"θ63 = {thw:.1f}° " + _("(weights normalised to sum N - Diederichs 1990)")))
        rows.append(_row("  " + _("Not in any set"), _("{n} of {total}").format(n=int((~assigned).sum()), total=len(d))))
    for sec in R.report_sections(d, first=False):  # plugins
        rows += [_row(k, v) for k, v in sec.rows(item)]
    if d.kind == "small_circles":
        for i in range(len(d)):
            rows.append(_row(_("Circle {i}").format(i=i + 1), _("axis {attitude}, half-angle {angle}°").format(
                attitude=f"{d.trend[i]:05.1f}/{d.plunge[i]:04.1f}", angle=f"{d.alpha[i]:g}")))
    out.append("<table>" + "".join(rows) + "</table>")
    return "\n".join(out)


def _att_plane(pole) -> str:
    t, p = vector_to_line(np.asarray(pole))
    return f"{(float(t) + 180) % 360:05.1f}/{90 - float(p):04.1f} " + _("(dip dir/dip)")


def project_report(project: Project, items=None) -> str:
    items = project.items if items is None else items
    css = ("<style>body{font-family:sans-serif;font-size:10pt} td{padding:1px 10px 1px 0;vertical-align:top}"
           "h3{margin-bottom:2px} table{border-collapse:collapse}</style>")
    parts = [css, f"<p><small>OpenStereo {__version__} &mdash; "
             + _("attitudes as trend/plunge unless noted; angles in degrees; MUD = multiples of uniform "
                 "distribution.") + "</small></p>"]
    for it in items:
        try:
            parts.append(item_report(it))
        except ValueError as exc:
            parts.append(f"<h3>{html.escape(it.name)}</h3><p style='color:#b2182b'>{html.escape(str(exc))}</p>")
    return "\n".join(parts)
