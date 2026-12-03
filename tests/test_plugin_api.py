"""Plugin API version 2: figure sources, data plugins keep in the project
(saved, kept when the plugin is missing, part of undo) and command-line
commands."""
import json
import sys

import numpy as np
import pytest
from conftest import PMAG_DATA, SEIS_DATA
from matplotlib.figure import Figure

from openstereo import registry as R
from openstereo.core.io import read_table
from openstereo.importers import build_dataset, guess_spec
from openstereo.plugin_loader import NAMESPACE, PluginInfo, load
from openstereo.project import Project

NOTES = '''
API_VERSION = 2
NAME = "Notes"

def _count(args):
    from openstereo.project import Project
    p = Project.load(args.project)
    print(len(p.extra("notes")))
    return 0 if p.extra("notes") else 1

def _configure(parser):
    parser.add_argument("project")

def register(api):
    api.project_data("notes", list, save=lambda v: [dict(n) for n in v], load=lambda d: [dict(n) for n in d])
    api.cli_command("notes-count", "count the notes of a project", _configure, _count)
    api.figure_source("notes", "Notes", lambda target, project, options: target.text(0.5, 0.5, "notes"))
'''


@pytest.fixture
def notes(tmp_path):
    path = tmp_path / "notes.py"
    path.write_text(NOTES)
    info = load(PluginInfo("notes", path, "test"))
    assert info.status == "loaded", info.error
    yield info
    R.unregister_plugin("notes")
    for k in [k for k in sys.modules if k.startswith(f"{NAMESPACE}.notes")]:
        del sys.modules[k]


def test_registers_and_unregisters(notes):
    assert notes.contributes == {"figure sources": ["Notes"], "project data": ["notes"],
                                 "commands": ["openstereo notes-count"]}
    R.unregister_plugin("notes")
    assert "notes" not in R.PROJECT_DATA and "notes-count" not in R.CLI_COMMANDS and "notes" not in R.FIGURE_SOURCES


def test_names_are_unique_and_plain(notes):
    from openstereo.plugin_loader import PluginAPI
    api = PluginAPI("other", notes.path.parent)
    with pytest.raises(R.RegistryError, match="already registered by notes"):
        api.project_data("notes", dict)
    for bad in ("-x", "a.osproj", "dir/x"):
        with pytest.raises(R.RegistryError):
            api.cli_command(bad, "", lambda p: None, lambda a: 0)
    R.unregister_plugin("other")


def test_project_data_saved_and_loaded(notes, tmp_path):
    p = Project()
    assert p.extra("notes") == [] and p.extra("notes") is p.extra("notes")
    p.save(tmp_path / "empty.osproj")
    assert "extras" not in json.loads((tmp_path / "empty.osproj").read_text())  # the default is not written
    p.extra("notes").append({"text": "fold axis checked"})
    p.save(tmp_path / "a.osproj")
    assert json.loads((tmp_path / "a.osproj").read_text())["extras"] == {"notes": [{"text": "fold axis checked"}]}
    assert Project.load(tmp_path / "a.osproj").extra("notes") == [{"text": "fold axis checked"}]
    with pytest.raises(KeyError, match="is its plugin loaded"):
        p.extra("nobody")


def test_project_data_of_missing_plugin_is_kept(notes, tmp_path):
    p = Project()
    p.extra("notes").append({"text": "kept"})
    p.save(tmp_path / "a.osproj")
    R.unregister_plugin("notes")
    q = Project.load(tmp_path / "a.osproj")
    assert q.extras == {} and "notes" in q.unavailable_note()
    q.save(tmp_path / "b.osproj")
    assert json.loads((tmp_path / "b.osproj").read_text())["extras"] == {"notes": [{"text": "kept"}]}


def test_undo_restores_project_data(notes):
    pytest.importorskip("PySide6")
    from openstereo.gui.undo import ProjectState
    p = Project()
    held = p.extra("notes")  # a panel holds the list: undo must refill it, not replace it
    s0 = ProjectState(p)
    held.append({"text": "a"})
    held.append({"text": "b"})
    s1 = ProjectState(p)
    assert s1.changed_parts(s0) == {("structure",)}
    held[1]["text"] = "B"
    s2 = ProjectState(p)
    assert s2.changed_parts(s1) == {("extra", "notes", 1)}
    s1.apply(p)
    assert p.extra("notes") is held and held == [{"text": "a"}, {"text": "b"}]
    s0.apply(p)
    assert held == []
    s2.apply(p)
    held[0]["text"] = "changed"  # a copy, not the snapshot itself
    assert s2.extras["notes"][0]["text"] == "a"


def test_cli_commands(notes, tmp_path, capsys):
    from openstereo import cli
    p = Project()
    p.extra("notes").extend([{"text": "a"}, {"text": "b"}])
    p.save(tmp_path / "a.osproj")
    assert cli.is_command(["notes-count", str(tmp_path / "a.osproj")])
    assert not cli.is_command([str(tmp_path / "a.osproj")])  # an existing file is opened
    assert not cli.is_command([]) and not cli.is_command(["no-such-command"])
    (tmp_path / "notes-count").write_text("")  # a file named like a command is still a file
    assert not cli.is_command([str(tmp_path / "notes-count")])
    assert cli.main(["notes-count", str(tmp_path / "a.osproj")]) == 0
    assert capsys.readouterr().out.strip() == "2"
    assert cli.main(["--commands"]) == 0
    assert "notes-count" in capsys.readouterr().out
    with pytest.raises(SystemExit) as e:
        cli.main(["notes-count"])  # missing argument: argparse's usage error
    assert e.value.code == 2


def test_figure_sources(notes):
    fig = Figure()
    R.FIGURE_SOURCES["notes"].draw(fig, Project(), {})
    assert fig.texts[0].get_text() == "notes"
    assert R.FIGURE_SOURCES["focal"].plugin == "seismology" and R.FIGURE_SOURCES["paleomag"].plugin == "paleomag"


def test_builtin_plugin_sources_draw():
    from openstereo_plugins.seismology.datasets import focal_from_ndk
    from openstereo_plugins.seismology.focal import parse_ndk
    p = Project()
    p.add("gcmt", focal_from_ndk(parse_ndk((SEIS_DATA / "gcmt_2026_05.ndk").read_text())))
    t = read_table(PMAG_DATA / "pmag_dec_inc_bedding.txt")
    it = p.add("pmag", build_dataset(t, guess_spec(t)))
    for name, src in (("focal", "gcmt"), ("paleomag", None)):
        s = R.FIGURE_SOURCES[name]
        choices = s.targets(p)
        if src:
            assert [v for _, v in choices] == [src]
        fig = Figure(figsize=(5, 4))
        s.draw(fig, p, {"target": choices[0][1]} if choices else {})
        fig.canvas.draw()
        assert fig.axes, name
    assert all(np.isfinite(ax.get_xlim()).all() for ax in fig.axes) and it.name == "pmag"
