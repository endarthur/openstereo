"""OpenStereo without a window: the command line (cli.py) and the LaTeX
macros (latex.py)."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")

from openstereo.cli import main  # noqa: E402
from openstereo_plugins.figures.cli import slug  # noqa: E402
from openstereo_plugins.figures.model import new_figure  # noqa: E402
from openstereo.core.datasets import PlaneSet  # noqa: E402
from openstereo.core.io import read_table  # noqa: E402
from openstereo.importers import build_dataset, guess_spec  # noqa: E402
from openstereo_plugins.figures.latex import (  # noqa: E402
    caption_frame,
    dataset_stats,
    latex_macros,
    macro_name,
    md_to_latex,
    strip_figure_label,
)
from openstereo.project import Project  # noqa: E402

from test_core import DATA  # noqa: E402

SRC = Path(__file__).resolve().parents[1] / "src"


@pytest.fixture
def project_file(tmp_path):
    p = Project()
    t = read_table(DATA / "tocher.txt")
    d = build_dataset(t, guess_spec(t))
    p.add("tocher", d)
    m = d.dipdir < 120
    p.add("Set 1", PlaneSet(d.dipdir[m], d.dip[m])).visible = False
    f1 = new_figure("Figure 1", height=100)
    f1.add("plot", [5, 5, 80, 80], {"source": "stereonet", "keys": "none"})
    f1.add("text", [5, 87, 180, 9], {"md": "**Figure {fig}.** Poles of {n} planes, *κ* = {kappa:tocher:.1f} "
                                           "& 50% $\\alpha_{95}$"})
    f2 = new_figure("Sets (a & b)", height=70)
    f2.add("plot", [5, 5, 60, 60], {"source": "stereonet", "datasets": ["Set 1"]})
    p.extra("figures")[:] = [f1, f2]
    path = tmp_path / "demo.os3"
    p.save(path)
    return path


# ====================================================================== latex.py
def test_macro_names_and_markup():
    assert macro_name("Set 1") == "SetOne" and macro_name("angelier_1979") == "AngelierOneNineSevenNine"
    assert macro_name("tocher") == "Tocher" and macro_name("—") is None
    assert md_to_latex("**Bold** *it* 50% & $\\sigma_{1}$ a_b\nnext") == \
        "\\textbf{Bold} \\emph{it} 50\\% \\& $\\sigma_{1}$ a\\_b\\\\ next"
    assert strip_figure_label("**Figure {fig}.** Poles") == "Poles"
    assert strip_figure_label("**Figura {fig}:** x") == "x"
    assert strip_figure_label("**Bold** start") == "**Bold** start"


def test_dataset_stats_match_the_report():
    from openstereo.report import att
    t = read_table(DATA / "tocher.txt")
    p = Project()
    it = p.add("tocher", build_dataset(t, guess_spec(t)))
    s = dataset_stats(it)
    f = it.data.fisher(0.95)
    e = it.data.eigen
    assert s["n"] == "200" and s["mean"] == att(f.mean) and s["kappa"] == f"{f.kappa:.2f}"
    assert s["a95"] == f"{f.alpha:.1f}" and s["v3"] == att(e.eigenvectors[2])
    assert s["s1"] == f"{e.eigenvalues[0]:.3f}" and s["K"] == f"{e.K:.2f}"
    t_, p_ = (float(x) for x in s["mean"].split("/"))
    assert s["meanplane"] == f"{(t_ + 180) % 360:05.1f}/{90 - p_:04.1f}"


def test_latex_macros(project_file):
    p = Project.load(project_file)
    tex = latex_macros(p, prefix="geo")
    assert "\\providecommand\\geostat[2]" in tex and "\\providecommand\\geocaption[1]" in tex
    assert "\\csname geoTocherKappa\\endcsname" in tex and "\\csname geoSetOneAlpha\\endcsname" in tex
    assert "\\csname geo@s@Set 1@n\\endcsname" in tex  # hidden datasets too: a paper may cite them
    cap = [ln for ln in tex.splitlines() if "geo@c@Figure 1" in ln][0]
    kappa = f"{p.items[0].data.fisher(0.95).kappa:.1f}"
    assert cap.endswith("{Poles of 200 planes, \\emph{κ} = " + kappa + " \\& 50\\% $\\alpha_{95}$}")
    assert "geo@c@Sets (a & b)" not in tex  # no caption frame: no caption
    assert caption_frame(p.extra("figures")[1]) is None


@pytest.mark.skipif(not shutil.which("pdflatex"), reason="no LaTeX installed")
def test_macros_compile(project_file, tmp_path):
    p = Project.load(project_file)
    (tmp_path / "stats.tex").write_text(latex_macros(p), encoding="utf-8")
    (tmp_path / "doc.tex").write_text(
        "\\documentclass{article}\\input{stats.tex}\\begin{document}"
        "n=\\osstat{tocher}{n}, \\osTocherKappa, \\osstat{Set 1}{mean}, \\osstat{nope}{n}."
        "\\end{document}\n", encoding="utf-8")
    run = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "doc.tex"], cwd=tmp_path,
                         capture_output=True, text=True, timeout=300)
    log = (tmp_path / "doc.log").read_text(errors="replace") if (tmp_path / "doc.log").exists() else run.stdout
    assert run.returncode == 0, log[-2000:]
    assert (tmp_path / "doc.pdf").exists()


# ====================================================================== cli.py
def test_figures_command(project_file, tmp_path, capsys):
    assert slug("Sets (a & b)") == "sets-a-b" and slug("Figura 1") == "figura-1"
    assert main(["figures", str(project_file), "--list"]) == 0
    out = capsys.readouterr().out
    assert "1\tFigure 1\t190 x 100 mm\t2 frames" in out and "2\tSets (a & b)" in out
    assert main(["figures", str(project_file), "-o", str(tmp_path / "figs"), "-q"]) == 0
    assert sorted(x.name for x in (tmp_path / "figs").iterdir()) == ["figure-1.pdf", "sets-a-b.pdf"]
    assert main(["figures", str(project_file), "-f", "2", "-o", str(tmp_path / "one.svg"), "-q"]) == 0
    assert "<svg" in (tmp_path / "one.svg").read_text(encoding="utf-8")
    assert main(["figures", str(project_file), "--format", "png", "--dpi", "50", "-f", "Figure 1",
                 "-o", str(tmp_path / "png"), "-q"]) == 0
    assert (tmp_path / "png" / "figure-1.png").exists()
    assert main(["figures", str(project_file), "-f", "nope"]) == 1
    assert "no figure 'nope'" in capsys.readouterr().err


def test_no_caption_hides_it_and_shortens_the_page(project_file, tmp_path):
    from openstereo_plugins.figures.draw import _without_caption
    p = Project.load(project_file)
    fig = _without_caption(p.extra("figures")[0])
    assert caption_frame(fig) is None or caption_frame(fig).hidden
    assert fig.page.height == pytest.approx(85 + 5)  # the net's bottom + the margin
    assert p.extra("figures")[0].page.height == 100  # the project's figure is unchanged
    assert main(["figures", str(project_file), "-f", "1", "--no-caption", "-o", str(tmp_path / "n.svg"),
                 "-q"]) == 0
    assert "Poles of" not in (tmp_path / "n.svg").read_text(encoding="utf-8")


def test_check_and_atlas(project_file, tmp_path, capsys):
    assert main(["figures", str(project_file), "--check"]) == 0  # warnings only
    out = capsys.readouterr().out
    assert "Sets (a & b)\twarning\tplot-1\tthe plot shows no data" in out or "warning" in out
    p = Project.load(project_file)
    p.extra("figures")[0].frames[0].box = [150, 5, 80, 80]  # off the page
    p.save(project_file)
    assert main(["figures", str(project_file), "--check", "-f", "1"]) == 1
    assert "error" in capsys.readouterr().out
    assert main(["figures", str(project_file), "--atlas", str(tmp_path / "all.pdf"), "-q"]) == 0
    from openstereo_plugins.figures.draw import figures_from_pdf
    assert [f.title for f in figures_from_pdf(tmp_path / "all.pdf")] == ["Figure 1", "Sets (a & b)"]


def test_fields_command(project_file, tmp_path, capsys):
    assert main(["fields", str(project_file)]) == 0
    assert "\\osstat" in capsys.readouterr().out
    assert main(["fields", str(project_file), "-o", str(tmp_path / "s.tex"), "-q", "-f", "Figure 1"]) == 0
    assert "os@c@Figure 1" in (tmp_path / "s.tex").read_text(encoding="utf-8")
    assert main(["fields", str(project_file), "--prefix", "os2"]) == 2


def test_the_program_runs_them_without_qt(project_file, tmp_path):
    """`openstereo figures …` (the program's own entry point) never imports Qt's
    GUI modules (QtCore only reads the list of disabled plugins: no display needed)."""
    code = ("import sys; from openstereo.gui.app import main; r = main(['openstereo', 'figures', sys.argv[1], "
            "'--list']); gui = {'PySide6.QtGui', 'PySide6.QtWidgets'} & set(sys.modules); "
            "print('QT' if gui else 'NOQT'); sys.exit(r)")
    env = {**os.environ, "PYTHONPATH": str(SRC) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    run = subprocess.run([sys.executable, "-c", code, str(project_file)], capture_output=True, text=True, env=env,
                         timeout=300)
    assert run.returncode == 0, run.stderr
    assert "Figure 1" in run.stdout and run.stdout.strip().endswith("NOQT")


def test_text_runs_have_no_leading_space(project_file):
    from openstereo_plugins.figures.draw import frame_figure, host_fields
    p = Project.load(project_file)
    fig = p.extra("figures")[0]
    cap = fig.frames[1]
    mf = frame_figure(cap, fig, {"project": p, "fields": host_fields(p, fig)}, dpi=100)
    runs = [t for t in mf.texts if t.get_text()]
    assert runs[0].get_text() == "Figure 1." and runs[1].get_text().startswith("Poles")
    assert runs[1].get_position()[0] > runs[0].get_position()[0]


@pytest.mark.skipif(not shutil.which("xelatex"), reason="no XeLaTeX (matplotlib's PGF backend)")
def test_pgf(project_file, tmp_path):
    assert main(["figures", str(project_file), "-f", "1", "-o", str(tmp_path / "f.pgf"), "-q"]) == 0
    s = (tmp_path / "f.pgf").read_text(encoding="utf-8")
    assert "\\begin{pgfpicture}" in s and "Poles of 200 planes" in s and "\\&" in s
    # it works in a plain document (the caption has & and %; the legend's names could have _)
    (tmp_path / "doc.tex").write_text("\\documentclass{article}\\usepackage{pgf}\\begin{document}"
                                      "\\input{f.pgf}\\end{document}\n", encoding="utf-8")
    run = subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", "doc.tex"], cwd=tmp_path,
                         capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stdout[-2000:]
