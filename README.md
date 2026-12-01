# OpenStereo 3 (alpha)

Open-source, multiplatform stereonet analysis for structural geology.
Rewrite of OpenStereo 0.1 (wxPython, 2009-2011) and OpenStereo 2 (PyQt5,
github.com/spamlab-iee/os) with a GUI-independent numerical core, a
GIS-like layer interface and interactive stereonets.

## Features

* Planes (dip direction/dip or right-hand-rule strike/dip), lines
  (trend/plunge), azimuths (lineaments), faults with slickenlines and sense
  of slip, small circles. Text/CSV import with column mapping and preview,
  or paste data directly.
* Equal-area and equal-angle projections, lower or upper hemisphere,
  meridional net grid.
* **Interactive stereonet**: drag to rotate the sphere (Shift+drag spins
  about the view axis), centre the view on any line, read the attitude under
  the cursor, pick measurements, lasso / polygon / cone (small-circle)
  selection, angle measurement between two directions.
* Selections become new datasets (subsets) that remember the rows of the
  parent dataset.
* Statistics computed once and cached: orientation tensor eigenvectors and
  eigenvalues, Woodcock K and C, Vollmer P/G/R/B, Fisher mean, k and cone
  of confidence, density (Fisher kernel, cosine sums, counting cone by area
  or angle, Kamb) in multiples of uniform distribution or Kamb sigma
  (units and conventions: [docs/CONVENTIONS.md](docs/CONVENTIONS.md)).
* Rose diagrams (axial or vector, equal-area or linear petals), weighted by
  number of measurements or by length (azimuth/length files), full or half
  roses - e.g. count in the upper half and length in the lower half for the
  same data; optional dip/plunge quadrant diagram. Vollmer and Woodcock
  fabric diagrams.
* **3D view**: rotatable lower/upper hemisphere or whole sphere with poles
  and lines (points or rods), planes (traces or discs), eigenvectors,
  Fisher mean, principal stresses and slip vectors; densities and right
  dihedra on the sphere surface and/or on the equatorial plane, with
  adjustable transparency.
* Plugins: Python files in a plugins folder add data types, layers,
  import formats, plot tabs and menu entries (see [docs/PLUGINS.md](docs/PLUGINS.md)).
  Three come with the program:
  * Seismology: focal mechanisms (GCMT NDK, ISC CSV), beach balls, Kaverina and
    Hudson diagrams, rupture classes (Álvarez-Gómez 2019), Kagan angle and clusters,
    CLVD ratio, first-motion polarity fit, GMT export; nodal planes usable by every fault tool.
  * Paleomagnetism: directions and anisotropy tensors (AMS), MagIC import, Fisher
    statistics, tilt correction, VGPs, fold and reversal tests, Hext/Jelinek and
    bootstrap ellipses, Pj-T and Flinn diagrams.
  * Kinematic analysis (slope stability): planar and wedge sliding (Markland test;
    Wyllie & Mah 2004), flexural toppling (Goodman & Bray 1976) and direct toppling
    (Hudson & Harrison 1997, as in Dips: critical intersections in zones 1-2, oblique
    toppling in zone 3, sliding and non-sliding base planes), on one layer.
* Fault-slip analysis: Angelier and slip-linear (Hoeppner) plots, P/T axes,
  right dihedra (Angelier & Mechler 1977; Delvaux & Sperner 2003 improved
  right dihedron with R estimate and counting-deviation rejection; Lisle 1988 right trihedra; the continuous
  map of OpenStereo 2 with exact axes) and paleostress inversion with
  seven methods - Angelier (1990), Mostafa (2005), Michael (1984), Fry
  (1999), Shan et al. (2004), Spang (1972) and Turner (1953) - with bootstrap
  confidence clouds of the principal axes and dilation- or slip-tendency maps - chosen per
  layer (several can be compared). Stress ratio, regime (Delvaux et al.
  1997), SHmax/SHmin, ANG and RUP estimators, resolved shear directions,
  and a Paleostress tab with the Mohr diagram and ANG/RUP histograms.
  Validated against the SG2PS reference results (tests/test_paleostress.py).
  The import dialog checks that slickenlines lie on their planes and picks
  the dip-direction or strike (RHR) convention accordingly.
* Rotation (e.g. tilt correction) and merging of datasets.
* Intersections (Data > Intersections): planes × planes give intersection
  lines (β diagram), lines × lines the plane containing both; all pairs
  within one dataset or every row of one dataset with every row of another.
  Nearly parallel pairs are skipped and counted.
* Translatable interface: one gettext `.po` file per language, read without
  compilation; untranslated texts stay in English (docs/TRANSLATING.md).
  Brazilian Portuguese included (interface; plot texts, the Statistics report
  and plugins still in English).
* Projects saved as self-contained JSON (`.osproj`), figures exported to
  PNG, SVG, PDF, EPS or TIFF.

## Running

Portable Linux build: unpack `OpenStereo-<version>-linux-x86_64.tar.xz` and
run `./openstereo`. Nothing else is needed (glibc >= 2.28). Portable Windows
build: unzip `OpenStereo-<version>-windows-x86_64.zip` and run
`OpenStereo.exe`. In both, the `plugins` folder holds the optional parts.
macOS 12 or later: unzip `OpenStereo-<version>-macos-arm64.zip` (Apple
Silicon) or `-macos-x86_64.zip` (Intel) and drag `OpenStereo.app` to
Applications. The app is not signed by a paid Apple developer account, so the
first time run `xattr -dr com.apple.quarantine /Applications/OpenStereo.app`
in the Terminal (details in the README.txt of the download).

From source (any OS with Python >= 3.10):

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"
openstereo                     # or: python -m openstereo
pytest                         # numerical validation + GUI smoke test
```

Scripting without the GUI:

```python
from openstereo.core.io import read_table
from openstereo.importers import ImportSpec, build_dataset

planes = build_dataset(read_table("sample_data/tocher.txt"), ImportSpec("planes_dd", [0, 1]))
print(planes.eigen.attitudes, planes.eigen.K, planes.fisher(0.95).alpha)
```

## Layout

```
src/openstereo/
  core/          numerical core: numpy only, no GUI (tested in tests/test_core.py)
    orientation.py  attitude <-> vector conversions (x=E, y=N, z=up)
    projection.py   equal-area / equal-angle, View (hemisphere + rotation)
    geometry.py     great/small circles, net grid, primitive clipping
    stats.py        eigen analysis, Fisher statistics
    density.py      density on a Fibonacci grid (cached, rotation-independent)
    faults.py       sense of slip, P/T, right dihedra, Michael inversion
    circular.py     rose-diagram statistics
    transforms.py   rotation, merging and intersections of datasets
    datasets.py     immutable datasets with cached derived quantities
    io.py           text/CSV reader
  project.py     project model: datasets, layers, styles (with UI metadata)
  importers.py   table + column mapping -> dataset
  report.py      statistics report (HTML)
  registry.py    registries of data types, layers, import types, readers, panels, menus
  plugin_loader.py  finds and loads plugins (openstereo_plugins.<name>)
  plotting/      matplotlib renderers (stereonet, rose, fabric, 3-D) - no Qt
  gui/           PySide6 interface
  plugins/       built-in plugins: seismology/, paleomag/, kinematics/
docs/CONVENTIONS.md  conventions and units: density (MUD, Kamb), sense-of-slip codes, roses, slopes
docs/PLUGINS.md  how to write a plugin (example: docs/plugin_example/beta_diagram.py)
packaging/linux, packaging/windows, packaging/macos  portable bundles (python-build-standalone + pinned wheels)
```

## Building the portable bundles

```bash
bash packaging/linux/build_bundle.sh      # -> dist/OpenStereo-<v>-linux-x86_64.tar.xz
bash packaging/windows/build_bundle.sh    # -> dist/OpenStereo-<v>-windows-x86_64.zip (cross-built on Linux)
bash packaging/macos/build_bundle.sh arm64   # -> dist/OpenStereo-<v>-macos-arm64.zip (cross-built on Linux)
bash packaging/macos/build_bundle.sh x86_64  # -> dist/OpenStereo-<v>-macos-x86_64.zip
```

All downloads are pinned by version and SHA-256. Dependency versions are
locked in `packaging/requirements-bundle.txt`.

## License

GNU General Public License v3 or later.
