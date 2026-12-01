# OpenStereo

**Open-source, multiplatform stereonet analysis for structural geology.**

[![tests](https://github.com/spamlab-usp/openstereo/actions/workflows/tests.yml/badge.svg)](https://github.com/spamlab-usp/openstereo/actions/workflows/tests.yml)
[![License: GPL v3+](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](LICENSE)

OpenStereo plots and analyses orientation data (planes, lines, faults with
slickenlines, azimuths, small circles) on interactive stereonets, with
statistics, density contours, rose and fabric diagrams, a 3-D view,
fault-slip and paleostress analysis, and plugins for seismology,
paleomagnetism and slope stability. OpenStereo 3 is a rewrite of OpenStereo
0.1 (wxPython, 2009–2011) and OpenStereo 2 (PyQt5, 2017–2021) with a
numerical core independent of the interface and a GIS-like layer panel.

> **Status: alpha.** Version 3.0.0 is in alpha: features and the project
> file format may still change. Please report problems in the
> [issues](https://github.com/spamlab-usp/openstereo/issues).

![OpenStereo: density contours, great circles and eigenvectors of the Tocher sample data](docs/images/stereonet.png)

## Download

Portable packages (nothing to install: Python, Qt, NumPy and Matplotlib are
included) are on the [Releases page](https://github.com/spamlab-usp/openstereo/releases/latest):

| System | File | How to start |
|---|---|---|
| Windows 10/11 (64-bit) | `OpenStereo-<version>-windows-x86_64.zip` | unzip, run `OpenStereo.exe` |
| macOS 12+, Apple Silicon (M1 and later) | `OpenStereo-<version>-macos-arm64.zip` | unzip, drag `OpenStereo.app` to Applications |
| macOS 12+, Intel | `OpenStereo-<version>-macos-x86_64.zip` | as above |
| Linux x86_64 (glibc ≥ 2.28: Ubuntu 20.04+, Debian 10+, Fedora 29+, RHEL/Rocky 8+) | `OpenStereo-<version>-linux-x86_64.tar.xz` | unpack, run `./openstereo` (`./install-desktop-entry.sh` adds it to the menu) |

**macOS, first start:** the app is not signed with a paid Apple developer
certificate, so macOS blocks it. Once, in the Terminal:

```bash
xattr -dr com.apple.quarantine /Applications/OpenStereo.app
```

(or System Settings → Privacy & Security → *Open Anyway*; details in the
`README.txt` of the download). **Windows** may show a SmartScreen warning
for the same reason: *More info* → *Run anyway*.

Each package has a `sample_data` folder; the same files are in
*Help → Sample data*.

## Features

**Data.** Planes (dip direction/dip or right-hand-rule strike/dip), lines
(trend/plunge), azimuths with optional lengths (lineaments), faults with
slickenlines and sense of slip, small circles. Text, CSV and Excel (.xlsx)
import with column mapping, preview and quadrant notation (N30E/45SE), or
paste data directly; lineaments from shapefiles and GeoPackages;
OpenStereo 2 projects.

**Stereonet.** Equal-area and equal-angle, lower or upper hemisphere.
Drag to rotate the sphere, read attitudes under the cursor, measure angles,
digitize planes and lines, intersect great circles by clicking. Lasso,
polygon and cone selection; selections become new datasets that remember
their parent rows. Undo/redo.

**Statistics.** Orientation tensor (eigenvectors, Woodcock K and C, Vollmer
P/G/R/B), Fisher mean, k and cone of confidence; density contours (Fisher
kernel with automatic smoothing, Kamb, counting cone, cosine sums) in MUD or
Kamb σ; Terzaghi weighting; set windows and automatic sets (Watson mixture
with uniform background, fuzzy k-means); a Statistics report. Conventions and
units: [docs/CONVENTIONS.md](docs/CONVENTIONS.md).

**Diagrams.** Rose diagrams (axial or vector, equal-area or linear, weighted
by count or length, half roses, dip quadrant); Vollmer PGR and Woodcock
fabric diagrams; a 3-D view of the sphere with points, rods, discs, traces
and densities.

**Faults and paleostress.** Angelier and Hoeppner plots, P/T axes, right
dihedra (Angelier & Mechler 1977; Lisle 1988; Delvaux & Sperner 2003 with R
and counting-deviation rejection; the continuous map of OpenStereo 2) and
paleostress inversion by eight methods (Turner 1953, Spang 1972, Michael
1984, Angelier 1990, Fry 1999, Shan et al. 2004, Mostafa 2005, Vavryčuk
2014), with bootstrap confidence of the axes, stress regime, SHmax/SHmin,
dilation and slip tendency maps, Mohr diagram and ANG/RUP misfits.

![Paleostress inversion of the Angelier (1979) fault data with a dilation-tendency map](docs/images/paleostress.png)

**Plugins** (included; each can be switched off in *Help → Plugins*):

* *Seismology* — focal mechanisms (GCMT NDK, ISC CSV), beach balls, Kaverina
  and Hudson diagrams, rupture classes, Kagan angles and clusters,
  first-motion polarity fit, GMT export.
* *Paleomagnetism* — directions and anisotropy tensors (AMS), MagIC import,
  Fisher statistics, tilt correction, VGPs and paleopoles, fold and reversal
  tests, Hext/Jelinek and bootstrap ellipses, Pj–T and Flinn diagrams.
* *Kinematic analysis* — planar and wedge sliding, flexural and direct
  toppling of rock slopes.
* *OpenStereo 2 projects* — opens `.openstereo` files with their data and
  plot settings.

New plugins are Python files dropped in a folder: see
[docs/PLUGINS.md](docs/PLUGINS.md) and the step-by-step tutorial in the
[developer guide](https://spamlab-usp.github.io/openstereo/).

**Output.** Projects saved as self-contained `.osproj` files (JSON);
figures exported as PNG, SVG, PDF, EPS or TIFF; datasets exported as tables.

**Languages.** English and Brazilian Portuguese (*View → Language*).
Translations are plain `.po` files: [docs/TRANSLATING.md](docs/TRANSLATING.md).

## Running from source

Any system with Python ≥ 3.10:

```bash
git clone https://github.com/spamlab-usp/openstereo.git
cd openstereo
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[test]"
openstereo                                      # or: python -m openstereo
pytest                                          # the test suite
```

The numerical core can be used without the interface:

```python
from openstereo.core.io import read_table
from openstereo.importers import ImportSpec, build_dataset

planes = build_dataset(read_table("sample_data/tocher.txt"), ImportSpec("planes_dd", [0, 1]))
print(planes.eigen.attitudes, planes.eigen.K, planes.fisher(0.95).alpha)
```

## Validation

The test suite (about 400 tests, run on Linux, Windows and macOS with Python
3.10–3.13) checks the numerical results against independent references and
records their values: SG2PS for paleostress inversion, PmagPy for
paleomagnetism and anisotropy, GCMT/ISC catalogues, RFOC and FMC for focal
mechanisms, and analytic cases for statistics, densities and tendencies.

## Development

OpenStereo 3 was rewritten in 2026 with an AI coding agent (Claude Code,
Anthropic) working under the direction of the authors, who set the scope,
checked the results and the scientific choices, and tested the program. Every
numerical method is covered by tests against the external references above,
and the alpha versions were tested by users of OpenStereo 2. How the agent
was used is described in the accompanying paper (in preparation).

The **[developer guide](https://spamlab-usp.github.io/openstereo/)** describes the architecture, the
graphical interface, the plugin API (with a tutorial) and the API reference;
its source is in [docs/devguide](docs/devguide) (build locally with
`pip install -e ".[docs]"` and `python -m sphinx -b html docs/devguide
docs/devguide/_build/html`).

Code layout:

```
src/openstereo/
  core/          numerical core: numpy only, no GUI
  plotting/      matplotlib renderers (stereonet, rose, fabric, 3-D, paleostress)
  gui/           PySide6 interface
  plugins/       built-in plugins (seismology, paleomag, kinematics, openstereo2_import)
  project.py     project model: datasets, layers, styles
  report.py      Statistics report (HTML)
  registry.py, plugin_loader.py   plugin interface
docs/            developer guide (devguide/), conventions, plugins, translating, architecture (Portuguese)
packaging/       portable packages for Linux, Windows and macOS
tests/           test suite and reference data
```

The portable packages are built on Linux (Windows and macOS cross-built)
from python-build-standalone and wheels pinned in
`packaging/requirements-bundle.txt`; every download is checked by SHA-256:

```bash
bash packaging/linux/build_bundle.sh           # dist/OpenStereo-<v>-linux-x86_64.tar.xz
bash packaging/windows/build_bundle.sh         # dist/OpenStereo-<v>-windows-x86_64.zip
bash packaging/macos/build_bundle.sh arm64     # dist/OpenStereo-<v>-macos-arm64.zip
bash packaging/macos/build_bundle.sh x86_64    # dist/OpenStereo-<v>-macos-x86_64.zip
```

Contributions are welcome: bug reports and data that break something,
translations, plugins and code.

## Citing

If you use OpenStereo in published work, please cite it (GitHub's *Cite this
repository* button gives the reference from [CITATION.cff](CITATION.cff)).

## History

* **OpenStereo 0.1** (2009–2011): Carlos H. Grohmann and Ginaldo A. C.
  Campanha, University of São Paulo; Python and wxPython.
* **OpenStereo 2** (2017–2021): Arthur D. Endlein and contributors, PyQt5
  ([spamlab-usp/os](https://github.com/spamlab-usp/os)).
* **OpenStereo 3** (2026–): this repository.

## License

GNU General Public License v3 or later ([LICENSE](LICENSE)). Sample data
from PmagPy are distributed under their own license
(`src/openstereo/plugins/paleomag/sample_data/PMAGPY_LICENSE`).
