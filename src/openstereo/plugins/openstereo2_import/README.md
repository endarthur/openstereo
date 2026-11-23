# OpenStereo 2 projects — plugin for OpenStereo 3

Opens projects of OpenStereo 2 (`.openstereo`, the PyQt5 version, 2017–2021).
Shipped with OpenStereo since 3.0.0a39 (Help → Plugins lists it as
"OpenStereo 2 projects"); needs nothing beyond the base program.

## Use

File → Open data… (or drag the file onto the window), or
File → Import OpenStereo 2 project…. If a project is already open you are
asked whether to replace it or add to it. The result is a new, unsaved 3.0
project: save it as `.osproj`. One report lists everything that was skipped
or changed.

Linked data files are looked for where the project says (relative paths,
Windows or POSIX separators, `..`, accents), as absolute paths, next to the
project and in the sample data. Files still missing are listed in a dialog:
point to them, search a folder, or import without them (their datasets, and
faults built on them, are skipped). Packed projects need nothing, including
the ones whose data files had the same name (OpenStereo 2 stored them as
`name(1).ext`; OpenStereo 2 itself cannot reopen those).

## What is imported

Data are read the way OpenStereo 2 read them (same columns, header/skip rows,
comment lines, CSV dialect and encoding; `.xlsx` sheets; quadrant notation
such as `N30E 45SE`; strike with the right-hand rule; rake columns), so the
measurements are the ones OpenStereo 2 plotted.

| OpenStereo 2 | OpenStereo 3 |
|---|---|
| planes, lines, small circles, circular (azimuth) data | datasets of the same kind |
| faults | fault dataset (planes + slickenlines + sense) |
| single plane / line / small circle | one-element dataset |
| slope | plane + kinematic-analysis layer (needs the Kinematic analysis plugin) |
| great-circle arc | the whole great circle through its two ends |
| groups | flattened: items named `group / item`, hidden if the group was unchecked |

Settings carried over: projection, hemisphere, rotation, grid (spacing,
colour), cardinal points, font size; per item: visibility, poles/lines
(marker, size, colour), great circles (colour, width, style), contours
(Fisher k or counting cone, automatic k computed as OpenStereo 2 did, level
mode and number, filled/lines, colour map, line colour; OpenStereo 2's
automatic k stays automatic: Diggle & Fisher), eigenvectors (points and great
circles of each), mean, rose (bin width, offset, strike/dip direction, axial, colours),
small-circle style, fault layers (Michael inversion, right dihedra, arrows)
and the slope's friction and lateral limits.

Faults follow OpenStereo 2: slickenlines more than the "filter angle"
(default 20°) off their plane are excluded and counted in the report; the
sense column stored in the project is used; projects saved before 2019 have
none, so the last column holding only sense codes is used (current OpenStereo
2 would read column 1, the dip directions, and its dihedra come out wrong);
with no sense column at all the slickenlines are taken as measured (normal),
as OpenStereo 2 did; "invert sense" is applied.

## What is not (listed in the report)

- custom legend texts, title/author/description;
- fitted small circle (cone fit), filled small circles, kite/line/continuous
  roses, rose intervals and weights, gradient-coloured contour lines,
  own colours of the eigenvector great circles (drawn in the eigenvector's
  colour);
- contour custom intervals (they were in percent of the data; 3.0 uses
  multiples of a uniform distribution), dihedra custom intervals (different
  scale);
- items of unknown type; old Excel `.xls` (save as `.xlsx` and point to it).

Differences worth knowing: OpenStereo 2 resolved dextral/sinistral slip the
opposite way (`os_math.resolve_sense`), and took `R`/`L` codes as measured;
3.0 uses the standard convention, so results for those faults differ from old
figures. With "strike" set on line data OpenStereo 2 added 90° to the trends;
the import does the same, and says so.

## Files

`legacy.py` (zip, JSON, OpenStereo 2 defaults in `os2_defaults.json`),
`tables.py` (data files; `.xlsx` through `openstereo.core.xlsx`), `attitude.py`
(OpenStereo 2's attitude notation, ported from auttitude, MIT), `resolve.py`
(finding linked files), `convert.py` (the mapping, no Qt), `dialogs.py` (Qt),
`__init__.py` (wiring). `import_project(path)` in `__init__.py` does the whole
import without Qt.

## Authors and licence

Written for OpenStereo by Arthur Endlein and contributors (2026), version 0.2
tested against OpenStereo 2's own code and OpenStereo 3.0.0a36; contributed
to OpenStereo and distributed under its licence (GPL-3.0-or-later).
