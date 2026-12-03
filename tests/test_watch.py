"""`openstereo watch`: figures redrawn when the project is saved (watch.py)."""
import threading
import time

import matplotlib
import pytest

matplotlib.use("Agg")

from openstereo.composition import new_figure  # noqa: E402
from openstereo.core.io import read_table  # noqa: E402
from openstereo.importers import build_dataset, guess_spec  # noqa: E402
from openstereo.project import Project  # noqa: E402
from openstereo.watch import stamp, watch  # noqa: E402

from test_core import DATA  # noqa: E402


def _until(cond, timeout=20.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_watch_calls_on_each_change_and_survives_errors(tmp_path):
    f = tmp_path / "p.txt"
    f.write_text("1")
    calls, logs = [], []
    stop = threading.Event()

    def rebuild():
        calls.append(f.read_text())
        if f.read_text() == "bad":
            raise ValueError("broken save")
    th = threading.Thread(target=watch, args=(f, rebuild), kwargs=dict(interval=0.02, settle=0.02, stop=stop,
                                                                       log=logs.append))
    th.start()
    try:
        assert _until(lambda: calls == ["1"])  # at start
        time.sleep(0.05)
        f.write_text("bad")
        assert _until(lambda: calls[-1:] == ["bad"]) and _until(lambda: any("broken save" in s for s in logs))
        f.write_text("good again!")  # the watch went on
        assert _until(lambda: calls[-1:] == ["good again!"])
        n = len(calls)
        time.sleep(0.2)
        assert len(calls) == n  # nothing changed: nothing redrawn
    finally:
        stop.set()
        th.join(5)
    assert not th.is_alive()
    assert stamp(tmp_path / "missing") is None


def test_watch_command_redraws_on_save(tmp_path):
    from openstereo import cli
    p = Project()
    t = read_table(DATA / "tocher.txt")
    p.add("tocher", build_dataset(t, guess_spec(t)))
    fig = new_figure("Figure 1", height=70)
    fig.add("plot", [5, 5, 60, 60], {"source": "stereonet", "keys": "none"})
    fig.add("text", [70, 5, 100, 10], {"md": "n = {n}"})
    p.figures = [fig]
    proj = tmp_path / "p.os3"
    p.save(proj)
    out = tmp_path / "figs"
    tex = tmp_path / "stats.tex"
    stop = threading.Event()
    real_watch = cli.__dict__.get("watch")  # (cli imports watch inside _watch)
    import openstereo.watch as wmod
    orig = wmod.watch
    wmod.watch = lambda path, rebuild, **kw: orig(path, rebuild, **{**kw, "interval": 0.05, "settle": 0.05,
                                                                    "stop": stop})
    try:
        th = threading.Thread(target=cli.main, args=(["watch", str(proj), "-o", str(out), "--format", "svg",
                                                      "--fields", str(tex), "-q"],))
        th.start()
        svg = out / "figure-1.svg"
        assert _until(svg.exists) and _until(tex.exists)
        assert "n = 200" in svg.read_text(encoding="utf-8")
        first = stamp(svg)
        q = Project.load(proj)
        q.figures[0].frames[1].content["md"] = "now {n} planes"
        time.sleep(0.05)
        q.save(proj)  # what Ctrl+S does
        assert _until(lambda: stamp(svg) != first and "now 200 planes" in svg.read_text(encoding="utf-8"))
    finally:
        stop.set()
        th.join(10)
        wmod.watch = orig
    assert not th.is_alive() and real_watch is None


def test_watch_command_refuses_an_unreadable_project(tmp_path, capsys):
    from openstereo import cli
    bad = tmp_path / "bad.os3"
    bad.write_text("not json")
    assert cli.main(["watch", str(bad)]) == 1
    assert cli.main(["watch", str(bad), "--prefix", "x1"]) == 2
