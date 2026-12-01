"""Translations: .po reader, language choice and fallback, validity of the
shipped catalogs and of the template (no Qt needed)."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

from openstereo import i18n
from openstereo.i18n import _, read_po

ROOT = Path(__file__).resolve().parents[1]
CATALOGS = sorted(ROOT.glob("src/openstereo/**/locale/*.po"))
BRACE = re.compile(r"\{[^{}]*\}")
FILTER = re.compile(r"\(\*[^)]*\)")  # file-dialog patterns such as (*.png), read by the program
ACCEL = re.compile(r"&(?=[^&\s])")  # menu accelerator ("&File"), not a plain " & "


@pytest.fixture
def english():
    yield
    i18n.install("en")


def test_read_po_features(tmp_path):
    p = tmp_path / "xx.po"
    p.write_text('msgid ""\nmsgstr ""\n"Language: xx\\n"\n"X-Language-Name: Xx\\n"\n\n'
                 '#: a.py\nmsgid "Open"\nmsgstr "Abra"\n\n'
                 'msgid "Two\\n"\n"lines \\"q\\""\nmsgstr ""\n"Duas\\n"\n"linhas"\n\n'
                 '#, fuzzy\nmsgid "Guess"\nmsgstr "Chute"\n\n'
                 'msgid "Empty"\nmsgstr ""\n\n'
                 '#~ msgid "Old"\n#~ msgstr "Velho"\n', encoding="utf-8")
    po = read_po(p)
    assert po.headers == {"Language": "xx", "X-Language-Name": "Xx"}
    assert po.messages == {"Open": "Abra", 'Two\nlines "q"': "Duas\nlinhas"}  # fuzzy, empty, obsolete: unused
    assert [e[0] for e in po.entries] == ["Open", 'Two\nlines "q"', "Guess", "Empty"]


@pytest.mark.parametrize("text, error", [
    ('msgid "a"\nmsgstr "b"\n\nmsgid "a"\nmsgstr "c"\n', "duplicate"),
    ('msgid "a"\nmsgid_plural "as"\nmsgstr[0] "b"\n', "not supported"),
    ('msgid "a"\n', "without msgid or msgstr"),
    ('msgstr "b"\n', "msgstr without msgid"),
    ('msgid a\nmsgstr "b"\n', "quoted string"),
])
def test_read_po_errors(tmp_path, text, error):
    p = tmp_path / "xx.po"
    p.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        read_po(p)


def test_install_and_fallback(tmp_path, monkeypatch, english):
    assert _("&File") == "&File"
    i18n.install("pt_BR")
    assert i18n.current_language() == "pt_BR" and _("&File") == "&Arquivo"
    assert _("A text nobody translated") == "A text nobody translated"
    i18n.install("en")
    assert _("&File") == "&File"
    with pytest.raises(ValueError, match="no translation"):
        i18n.install("xx")
    # region -> language -> English: pt_PT uses pt.po where it has no entry of its own
    (tmp_path / "pt.po").write_text('msgid "&File"\nmsgstr "&Ficheiro"\n\nmsgid "Light"\nmsgstr "Claro"\n',
                                    encoding="utf-8")
    (tmp_path / "pt_PT.po").write_text('msgid "Light"\nmsgstr "Clarinho"\n', encoding="utf-8")
    monkeypatch.setattr(i18n, "_dirs", [tmp_path])
    i18n.install("pt_PT")
    assert (_("&File"), _("Light"), _("Dark")) == ("&Ficheiro", "Clarinho", "Dark")


def test_plugin_catalog_merged(tmp_path, monkeypatch, english):
    monkeypatch.setattr(i18n, "_dirs", list(i18n._dirs))
    (tmp_path / "pt_BR.po").write_text('msgid "Slope stability"\nmsgstr "Estabilidade de taludes"\n',
                                       encoding="utf-8")
    i18n.install("pt_BR")
    i18n.add_catalog_dir(tmp_path)
    assert _("Slope stability") == "Estabilidade de taludes" and _("&File") == "&Arquivo"
    with pytest.raises(ValueError, match="not found"):
        i18n.add_catalog_dir(tmp_path / "missing")


def test_choose_language():
    assert i18n.choose("system", "pt_BR") == "pt_BR"
    assert i18n.choose("system", "pt_PT") == "pt_BR"  # same language, other country (a36 report)
    assert i18n.choose("system", "pt") == "pt_BR"
    assert i18n.choose("system", "ja_JP") == "en"
    assert i18n.choose("en", "pt_BR") == "en" and i18n.choose("pt_BR", "en_US") == "pt_BR"
    assert i18n.available_languages()["pt_BR"] == "Português (Brasil)"


@pytest.mark.parametrize("path", CATALOGS, ids=lambda p: p.parent.parent.name + "/" + p.name)
def test_catalogs_are_consistent(path):
    """Placeholders and file patterns kept, at most one & accelerator, no texts that are not in the template."""
    po = read_po(path)
    pot = {e[0] for e in read_po(next(path.parent.glob("*.pot"))).entries}
    assert "X-Language-Name" in po.headers, f"{path.name}: add the X-Language-Name header"
    for msgid, msgstr in po.messages.items():
        assert msgid in pot, f"{path.name}: {msgid!r} is not in the template (run tools/update_translations.py)"
        assert sorted(BRACE.findall(msgid)) == sorted(BRACE.findall(msgstr)), f"{path.name}: placeholders of {msgid!r}"
        # an accelerator is & before a letter ("&File"); "Goodman & Bray" is a plain ampersand
        acc_id, acc_str = len(ACCEL.findall(msgid.replace("&&", ""))), len(ACCEL.findall(msgstr.replace("&&", "")))
        assert acc_str <= 1, f"{path.name}: more than one & accelerator in {msgstr!r}"
        assert (acc_id > 0) == (acc_str > 0), f"{path.name}: accelerator (&) of {msgid!r} lost or added"
        assert FILTER.findall(msgid) == FILTER.findall(msgstr), f"{path.name}: file patterns of {msgid!r}"


def test_templates_up_to_date():
    """Every text marked in the code is in the .pot and .po files: after
    changing texts run ``python tools/update_translations.py``."""
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "update_translations.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_figures_report_and_plugins_translated(english):
    """Figure texts (legend, colour bar, cardinal points, diagnostics), the
    Statistics report and the texts of the built-in plugins follow the
    language: pt_BR here, English again afterwards."""
    import matplotlib
    matplotlib.use("Agg")
    import numpy as np
    from matplotlib.figure import Figure

    from openstereo import registry as R
    from openstereo.core.datasets import FaultSet, PlaneSet
    from openstereo.core.io import read_table
    from openstereo.plotting.paleostress_plot import PaleostressRenderer
    from openstereo.plotting.stereonet import StereonetRenderer
    from openstereo.project import Project
    from openstereo.report import project_report

    t = read_table(ROOT / "tests" / "data" / "sg2ps_ST_INV.txt")
    faults = FaultSet(t.float_column(0), t.float_column(1), t.float_column(2), t.float_column(3), t.str_column(4))

    def texts(fig):
        return " ".join(x.get_text() for x in fig.findobj(matplotlib.text.Text))

    def draw(lang):
        i18n.install(lang)
        p = Project()
        item = p.add("f", faults)
        ps = item.layer("paleostress")
        ps.visible = True
        ps.style.tendency = True
        ps.style.colorbar = True
        planes = p.add("p", PlaneSet(np.array([120.0, 300.0, 125.0]), np.array([40.0, 50.0, 45.0])))
        slope = R.LAYER_TYPES["slope"]
        from openstereo.project import Layer
        planes.layers.append(Layer("slope", slope.style(), True))
        p.view.rotation = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]  # E-W visible
        fig = Figure()
        r = StereonetRenderer(fig)
        r.draw(p)
        assert r.errors == []
        legend = " ".join(h.get_text() for h in r.ax.get_legend().get_texts())
        fig2 = Figure()
        PaleostressRenderer(fig2).draw(p, (item, ps))
        return texts(fig) + " " + legend, texts(fig2), project_report(p)

    stereo, mohr, report = draw("pt_BR")
    assert "Tendência de dilatação" in stereo and "polos das falhas" in stereo  # base legend
    assert "talude" in stereo  # kinematics plugin legend
    assert "L" in stereo.split() or "O" in stereo.split()  # cardinal letters
    assert "Diagrama de Mohr" in mohr and "tensão normal" in mohr
    assert "Inversão de paleotensão" in report and "Análise cinemática" in report
    stereo, mohr, report = draw("en")
    assert "Dilation tendency" in stereo and "slope" in stereo and "Mohr diagram" in mohr
    assert "Paleostress inversion" in report and "Kinematic analysis" in report
