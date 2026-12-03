r"""OpenStereo's numbers and figures for LaTeX documents.

A paper that cites a mean, a κ or an eigenvector should take it from the
same computation as its figures, so the text and the figures cannot
disagree. :func:`latex_macros` writes, for a project, a ``.tex`` file to
``\input``:

* the statistics of every dataset of planes, lines or faults, read with
  ``\osstat{dataset}{name}`` (any dataset name) or, when the name is made of
  letters and digits, with a macro of its own, ``\osTocherKappa``::

      \osstat{tocher}{kappa}  % 3.09
      \osstat{Set 1}{mean}    % 206.7/00.8 (trend/plunge)

  Names: ``n``, ``mean`` (the axial Fisher mean, trend/plunge), ``meanplane``
  (dip direction/dip of the plane of that pole, for planes), ``rbar`` (R/n),
  ``kappa``, ``a95`` (degrees), ``v1``-``v3`` (eigenvectors), ``s1``-``s3``
  (normalised eigenvalues), ``K``, ``C`` (Woodcock), ``P``, ``G``, ``R``
  (Vollmer);
* for every figure of the project, its caption as LaTeX,
  ``\oscaption{Figure 1}`` (the figure's title): the text of its caption
  frame with the fields filled, ``**bold**`` as ``\textbf``, ``*italic*`` as
  ``\emph`` and ``$math$`` kept, without the leading "**Figure {fig}.**"
  (LaTeX numbers its own figures).

So ``\caption{\oscaption{Figure 2}}`` under
``\includegraphics{figs/figure-2.pdf}``, both made by
``openstereo figures project.os3 -o figs/`` and ``openstereo fields
project.os3 -o stats.tex`` (:mod:`openstereo.cli`), keep a paper in step with
its data: rebuild them in the paper's Makefile and every number follows.
"""
# Written for OpenStereo by Arthur Endlein and contributors, 2026.
# The OpenStereo authors may use, change and redistribute this code under any
# licence they choose (for example GPL-3.0-or-later, like OpenStereo itself).
from __future__ import annotations

import re
from datetime import datetime

from .composition import Figure, fill_fields

__all__ = ["dataset_stats", "latex_macros", "md_to_latex", "macro_name", "strip_figure_label"]

# the statistic in a dataset's own macro: \osTocherKappa, \osSetOneAlpha, ...
STAT_MACROS = {"n": "N", "mean": "Mean", "meanplane": "MeanPlane", "rbar": "Rbar", "kappa": "Kappa",
               "a95": "Alpha", "v1": "VOne", "v2": "VTwo", "v3": "VThree", "s1": "SOne", "s2": "STwo",
               "s3": "SThree", "K": "K", "C": "C", "P": "P", "G": "G", "R": "R"}
_DIGITS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]
_TEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_", "{": r"\{",
                "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "$": r"\$"}


def _att(v) -> str:
    from .report import att
    return att(v)


def dataset_stats(item) -> dict[str, str]:
    """The statistics of a dataset of planes, lines or faults (poles of the
    planes; for faults, of the fault planes), formatted as in the report.
    Empty for other kinds or fewer than three measurements."""
    d = item.data
    if d.kind not in ("planes", "lines", "faults"):
        return {}
    v = d.planes if d.kind == "faults" else d
    if len(v) < 3:
        return {"n": str(len(v))}
    e = v.eigen
    f = v.fisher(0.95)
    out = {"n": str(len(v)), "mean": _att(f.mean), "rbar": f"{f.mean_resultant:.3f}", "kappa": f"{f.kappa:.2f}",
           "a95": f"{f.alpha:.1f}"}
    if d.kind != "lines":
        t, p = (float(x) for x in _att(f.mean).split("/"))
        out["meanplane"] = f"{(t + 180) % 360:05.1f}/{90 - p:04.1f}"
    for i in range(3):
        out[f"v{i + 1}"] = _att(e.eigenvectors[i])
        out[f"s{i + 1}"] = f"{e.eigenvalues[i]:.3f}"
    out.update(K=f"{e.K:.2f}", C=f"{e.C:.2f}", P=f"{e.P:.3f}", G=f"{e.G:.3f}", R=f"{e.R:.3f}")
    return out


def macro_name(*parts: str) -> str | None:
    """A LaTeX command name from words: letters kept, digits spelled out
    (``Set 1`` -> ``SetOne``), the rest dropped; None if nothing is left."""
    words = []
    for part in parts:
        for tok in re.findall(r"[A-Za-z]+|\d", part):
            words.append(_DIGITS[int(tok)] if tok.isdigit() else tok[0].upper() + tok[1:])
    name = "".join(words)
    return name or None


def _escape(text: str) -> str:
    return "".join(_TEX_SPECIAL.get(c, c) for c in text)


def md_to_latex(md: str) -> str:
    """Text frame markup -> LaTeX: ``**bold**`` -> ``\\textbf``, ``*italic*``
    -> ``\\emph``, ``$math$`` kept, new lines -> ``\\\\``, the rest escaped."""
    out = []
    for k, part in enumerate(re.split(r"(\$[^$]+\$)", md)):
        if k % 2:
            out.append(part)
            continue
        s = _escape(part)
        s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
        s = re.sub(r"\*(.+?)\*", r"\\emph{\1}", s)
        out.append(s)
    return "".join(out).replace("\n", r"\\ ")


_FIG_LABEL = re.compile(r"^\s*\*\*[^*]*\{fig[^}]*\}[^*]*\*\*\s*")


def strip_figure_label(md: str) -> str:
    """The caption without its leading "**Figure {fig}.**" (LaTeX numbers
    its figures)."""
    return _FIG_LABEL.sub("", md, count=1)


def caption_frame(fig: Figure):
    """The figure's caption: the first text frame (in reading order) that
    uses {fig}, else the widest text frame that is not a panel letter."""
    texts = [f for f in fig.frames if f.kind == "text" and not f.hidden and not f.content.get("letter")]
    caps = sorted((f for f in texts if "{fig" in str(f.content.get("md", ""))),
                  key=lambda f: (round(f.box[1], 1), f.box[0]))
    if caps:
        return caps[0]
    return max(texts, key=lambda f: f.box[2], default=None)


def latex_macros(project, figures=None, prefix: str = "os") -> str:
    """The ``.tex`` text: statistics of every dataset and the captions of
    ``figures`` (default: the project's). ``prefix`` starts every command
    (``\\osstat``, ``\\oscaption``, ``\\osTocherKappa``)."""
    from .plotting.composition import host_fields
    figures = project.figures if figures is None else figures
    p = prefix
    lines = [f"% Written by OpenStereo on {datetime.now():%Y-%m-%d %H:%M} from "
             f"{project.path.name if project.path else 'a project'}: \\input this file.",
             "% Statistics: \\" + p + "stat{dataset}{name}; captions: \\" + p + "caption{figure title}.",
             "\\makeatletter",
             f"\\providecommand\\{p}stat[2]{{\\@ifundefined{{{p}@s@#1@#2}}{{\\textbf{{??}}}}"
             f"{{\\csname {p}@s@#1@#2\\endcsname}}}}",
             f"\\providecommand\\{p}caption[1]{{\\@ifundefined{{{p}@c@#1}}{{\\textbf{{??}}}}"
             f"{{\\csname {p}@c@#1\\endcsname}}}}"]
    seen = set()
    for it in project.items:
        stats = dataset_stats(it)
        if not stats:
            continue
        lines.append(f"% {it.name} ({it.data.kind}, n = {stats['n']})")
        base = macro_name(it.name)
        for key, value in stats.items():
            v = _escape(value)
            lines.append(f"\\expandafter\\def\\csname {p}@s@{it.name}@{key}\\endcsname{{{v}}}")
            if base:
                name = p + base + STAT_MACROS.get(key, key)
                if name not in seen:
                    seen.add(name)
                    lines.append(f"\\expandafter\\def\\csname {name}\\endcsname{{{v}}}")
    for fig in figures:
        cap = caption_frame(fig)
        if cap is None:
            continue
        md = strip_figure_label(str(cap.content.get("md", "")))
        text = fill_fields(md, fig, cap, host_fields(project, fig))
        lines.append(f"% caption of {fig.title!r}")
        lines.append(f"\\expandafter\\def\\csname {p}@c@{fig.title}\\endcsname{{{md_to_latex(text)}}}")
    lines.append("\\makeatother")
    return "\n".join(lines) + "\n"
