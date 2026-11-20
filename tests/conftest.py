"""Load the built-in plugins (seismology, paleomagnetism) before the tests
import their modules (openstereo_plugins.<name>). Only the built-in folder
is searched, so plugins in the user's folder or in OPENSTEREO_PLUGIN_PATH do
not change the results; the GUI tests reuse this set of plugins."""
from pathlib import Path

from openstereo.plugin_loader import builtin_plugin_dir, load_plugins

PLUGINS = Path(__file__).resolve().parents[1] / "src" / "openstereo" / "plugins"
SEIS_DATA = PLUGINS / "seismology" / "sample_data"
PMAG_DATA = PLUGINS / "paleomag" / "sample_data"

_failed = [i for i in load_plugins(dirs=[(builtin_plugin_dir(), "built-in")]) if i.status != "loaded"]
assert not _failed, "\n".join(f"{i.name}:\n{i.error}" for i in _failed)
