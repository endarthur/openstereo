"""The plugin system: loading, isolation of broken plugins, registration,
drawing through the registry and projects saved with a plugin that is not
loaded later (no GUI)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure

from openstereo import registry as R
from openstereo.core.datasets import PlaneSet
from openstereo.core.io import read_table
from openstereo.plugin_loader import NAMESPACE, PluginInfo, candidates, load, loaded_plugins, plugin_dirs
from openstereo.project import Project

from test_core import DATA

EXAMPLE = Path(__file__).resolve().parents[1] / "docs" / "plugin_example" / "beta_diagram.py"


def _load_file(path: Path) -> PluginInfo:
    info = PluginInfo(path.stem, path, "test")
    return load(info)


@pytest.fixture
def beta():
    info = _load_file(EXAMPLE)
    assert info.status == "loaded", info.error
    yield info
    R.unregister_plugin(info.name)
    for k in [k for k in sys.modules if k.startswith(f"{NAMESPACE}.{info.name}")]:
        del sys.modules[k]


def test_builtin_plugins_loaded():
    names = {i.name: i for i in loaded_plugins()}
    assert names["seismology"].status == "loaded" and names["paleomag"].status == "loaded"
    assert R.DATASET_TYPES["focal"].plugin == "seismology"
    assert R.LAYER_TYPES["pm_directions"].plugin == "paleomag"
    assert "Focal mechanisms" in names["seismology"].contributes["plot tabs"]
    # the base program registers its own types in the same registries
    assert R.LAYER_TYPES["poles"].plugin == R.BASE and R.DATASET_TYPES["planes"].plugin == R.BASE
    assert [d for d, _ in plugin_dirs()][-1].name == "plugins"


def test_example_plugin_layer_report_and_project(beta, tmp_path):
    assert beta.title == "Beta diagram" and "layers" in beta.contributes
    p = Project()
    item = p.add("tocher", PlaneSet(*[read_table(DATA / "tocher.txt").float_column(i) for i in (0, 1)]))
    lyr = item.layer("beta")
    assert lyr is not None and not lyr.visible  # added to every new planes dataset, hidden
    lyr.visible = True
    # drawn on the stereonet and in 3-D through the registry
    from openstereo.plotting.stereonet import StereonetRenderer
    from openstereo.plotting.view3d import Sphere3DRenderer
    r = StereonetRenderer(Figure())
    r.draw(p)
    assert r.errors == []
    labels = [t.get_text() for t in r.ax.get_legend().get_texts()]
    assert any("beta intersections" in t for t in labels) and any("beta axis" in t for t in labels)
    r3 = Sphere3DRenderer(Figure())
    r3.draw(p)
    assert not [e for e in r3.errors if "Beta" in e]
    # the science: 3 planes of a cylindrical fold about 090/20 meet on the fold axis
    from openstereo_plugins.beta_diagram import intersections
    from openstereo.core.orientation import line_to_vector
    axis = line_to_vector(90.0, 20.0)
    poles = []
    for rot in (0.0, 40.0, 80.0):
        # planes that contain the axis: poles normal to it
        perp = np.cross(axis, line_to_vector(rot, 0.0))
        poles.append(perp / np.linalg.norm(perp))
    v = intersections(np.array(poles), 100, 0)
    assert np.allclose(np.abs(v @ axis), 1.0, atol=1e-9)
    # report section
    from openstereo.report import item_report
    html = item_report(item)
    assert "Beta axis (V1)" in html
    # projects save the layer; without the plugin it is kept and written back unchanged
    path = tmp_path / "beta.osproj"
    p.save(path)
    assert Project.load(path).items[0].layer("beta").visible
    R.unregister_plugin("beta_diagram")
    p2 = Project.load(path)
    assert p2.items[0].layer("beta") is None and len(p2.items[0].unavailable_layers) == 1
    assert "beta" in p2.unavailable_note()
    path2 = tmp_path / "again.osproj"
    p2.save(path2)
    a, b = json.loads(path.read_text()), json.loads(path2.read_text())
    assert a["items"][0]["layers"] == b["items"][0]["layers"]


def test_dataset_of_missing_plugin_is_kept(tmp_path):
    d = {"format": "openstereo-project", "version": 1, "view": {}, "view3d": {},
         "items": [{"name": "x", "visible": True, "source": {}, "data": {"kind": "gravity_anomaly", "g": [1, 2]},
                    "layers": [{"kind": "anomaly_map", "visible": True, "style_type": "MapStyle", "style": {}}]}]}
    path = tmp_path / "unknown.osproj"
    path.write_text(json.dumps(d))
    p = Project.load(path)
    assert p.items == [] and len(p.unavailable) == 1 and "gravity_anomaly" in p.unavailable_note()
    p.save(tmp_path / "out.osproj")
    assert json.loads((tmp_path / "out.osproj").read_text())["items"] == d["items"]


def test_broken_plugins_are_isolated(tmp_path):
    (tmp_path / "half_done.py").write_text(
        "from dataclasses import dataclass\n"
        "@dataclass\nclass HalfStyle:\n    size: float = 1.0\n"
        "def register(api):\n"
        "    api.layer_type('half_layer', 'Half', HalfStyle)\n"
        "    raise RuntimeError('boom after registering a layer')\n")
    (tmp_path / "syntax_error.py").write_text("def register(api)\n    pass\n")
    (tmp_path / "too_new.py").write_text("API_VERSION = 999\ndef register(api):\n    pass\n")
    (tmp_path / "no_register.py").write_text("X = 1\n")
    (tmp_path / "clash.py").write_text(
        "def register(api):\n    from openstereo.project import PointStyle\n"
        "    api.layer_type('poles', 'Poles again', PointStyle)\n")
    (tmp_path / "bad-name.py").write_text("def register(api):\n    pass\n")
    (tmp_path / "exits.py").write_text("import sys\nsys.exit(3)\n")  # S18
    found = {i.name: i for i in candidates([(tmp_path, "test")])}
    assert found["bad-name"].status == "error"
    results = {n: load(i) for n, i in found.items() if i.status == "found"}
    for name, info in results.items():
        assert info.status == "error", name
    assert "boom after registering" in results["half_done"].error
    assert "SystemExit" in results["exits"].error
    assert "SyntaxError" in results["syntax_error"].error
    assert "needs plugin API 999" in results["too_new"].error
    assert "no register(api)" in results["no_register"].error
    assert "already registered by OpenStereo" in results["clash"].error
    # nothing of the broken plugins is left behind
    assert "half_layer" not in R.LAYER_TYPES and "HalfStyle" not in R.STYLE_TYPES
    assert R.LAYER_TYPES["poles"].label == "Poles"
    assert not [k for k in sys.modules if k.startswith(f"{NAMESPACE}.half_done")]


def test_folder_plugin_and_shadowing(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    (a / "dup").mkdir(parents=True)
    (a / "dup" / "__init__.py").write_text("from .helper import VALUE\ndef register(api):\n    pass\n")
    (a / "dup" / "helper.py").write_text("VALUE = 42\n")
    b.mkdir()
    (b / "dup.py").write_text("def register(api):\n    pass\n")
    found = candidates([(a, "first"), (b, "second")])
    assert [(i.name, i.origin, i.status) for i in found] == [("dup", "first", "found"), ("dup", "second", "shadowed")]
    info = load(found[0])
    try:
        assert info.status == "loaded", info.error
        assert info.module.VALUE == 42  # relative imports inside a folder plugin
    finally:
        R.unregister_plugin("dup")
        for k in [k for k in sys.modules if k.startswith(f"{NAMESPACE}.dup")]:
            del sys.modules[k]


def test_reregistering_dataset_type_with_default_layers():
    # S20 (A. Endlein, a36): reloading a plugin whose dataset type has
    # default_layers failed with "already defined".
    class Thing:
        kind = "s20_thing"

    for _ in range(2):
        R.register_dataset_type(R.DatasetType("s20", Thing, "Things", plugin="s20_plugin",
                                              default_layers=[("poles", True)]))
        assert R.DEFAULT_LAYERS["s20_thing"] == [("poles", True)]
        R.unregister_plugin("s20_plugin")
        assert "s20_thing" not in R.DEFAULT_LAYERS and "s20" not in R.DATASET_TYPES
