Figures (the ``figures`` plugin)
================================

The **Figures** tab composes pages for publication: stereonets, rose and
fabric diagrams, the 3-D view, paleostress and the plugins' plots, keys,
tables, images, panel letters and captions, laid out in millimetres on a
page the width of a journal column (or a paper size, or any size) and
exported as one PDF, SVG, EPS, PNG or TIFF.

It is a port of the model and editor of ``@gcu/compo``, the figure composer
of the GCU tools (Arthur Endlein, MIT), and reads and writes the same JSON
documents, so a figure can move between OpenStereo and the GCU tools; frames
of kinds OpenStereo does not draw, and keys it does not know, are kept as
read.

It is a built-in plugin, ``src/openstereo/plugins/figures/``, and uses only
the plugin API (version 2): ``api.panel`` for the tab, ``api.project_data``
for the figures, ``api.cli_command`` for the commands and
``api.figure_source`` for the base program's plots. Disabled in Help ▸
Plugins, the tab and the commands go away and the figures stay in the
project.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Module
     - Role
   * - ``model.py``
     - The model, without Qt or matplotlib: ``Figure`` (title, page,
       frames, props, type size), ``Page`` (size, orientation, margins,
       grid, guides), ``Frame`` (id, kind, box ``[x, y, w, h]`` in mm from
       the top-left corner, content, style, locked, hidden). Fields of text
       frames (``fill_fields``), snapping (``snap_box``), panel letters
       (``letter_frames``), groups, align / distribute / match size,
       ``fit_height``, the small-multiples grid (``multiples_grid``) and
       templates (``BUILTIN_TEMPLATES``, ``from_template``).
   * - ``draw.py``
     - Drawing: ``draw_frame`` draws one frame on a matplotlib figure-like
       object; ``frame_figure`` (one frame, the editor's preview) and
       ``page_figure`` (the page, each frame a ``SubFigure`` at its box)
       share it, so the screen and the files agree. ``project_for`` (the
       project as one frame sees it), ``host_fields``, tables, images, and
       the files: ``export_figure``, ``figure_from_pdf``,
       ``read_figure_file``.
   * - ``panel.py``
     - ``FigurePanel``, the tab: the page (a ``QGraphicsView`` in mm), the
       frame list and the inspector (its toolbar icons are in ``icons.py``).
   * - ``cli.py``, ``latex.py``
     - The commands ``openstereo figures`` and ``openstereo fields``, and the
       LaTeX macros (below).
   * - ``__init__.py``
     - ``register(api)``. The base program's plots become figure sources here;
       other plugins register theirs with ``api.figure_source``
       (``FigureSource`` and ``FIGURE_SOURCES`` are in the core's
       ``registry.py``, so they do so whether this plugin is loaded or not).

The figures are the plugin's project data, ``project.extra("figures")``:
saved under ``"extras": {"figures": [...]}`` (older versions ignore the
key), part of the undo snapshots (:class:`~openstereo.gui.undo.ProjectState`),
and kept as read when the plugin is not loaded.

Frame kinds
-----------

``plot``
   ``content.source`` is a figure source key: ``"stereonet"``, ``"rose"``,
   ``"fabric"``, ``"3d"``, ``"paleostress"``, and the plugins' (``"focal"``,
   ``"paleomag"``). Every plot frame may choose **what it shows**
   (``project_for``): ``datasets`` (names, in order; default the visible
   ones), ``layers`` (kinds; default as in the project), ``projection``,
   ``hemisphere``, ``rotation: "none"``, ``grid``. Sources with
   ``targets`` take ``target`` (a dataset, an analysis). ``keys`` (stereonet,
   rose): ``"none"`` draws the plot alone; ``"beside"`` keeps the panel's
   legend and colour bars. ``radius`` (stereonet, mm) fixes the primitive's
   size, so nets of several frames match (Arrange → Same net size).
   ``font_size`` overrides the figure's. Plots draw the project as it is
   now: change the data or the layers and the figure follows.
``key``
   The legend and colour bars of a stereonet frame (``content.of``, else the
   nearest one), drawn on their own. ``legend`` and ``bars`` turn either
   off; ``size`` in pt.
``table``
   ``table``: ``"eigen"`` (eigenvectors, eigenvalues, K, C per dataset),
   ``"fisher"`` (mean, R/n, κ, α95) or ``"tsv"`` (``content.tsv``: a header
   line and rows, tab- or ``;``-separated). ``datasets`` as for plots;
   ``title`` and ``note`` take fields. Book style: rules, right-aligned
   numbers, striping (``zebra``), the type shrunk to fit the width down to
   4.5 pt, the rows that do not fit counted.
``image``
   ``src``: a ``data:`` URL (kept in the project; ``image_src(path)``
   makes one) or a path. ``fit``: ``contain``, ``cover`` (cropped to the
   frame) or ``fill``.
``text``
   ``md``: ``**bold**``, ``*italic*``, ``$math$`` (matplotlib mathtext, never
   split), new lines and fields, wrapped to the box. ``size`` (pt; default
   the figure's type size), ``align``, ``color``, ``of`` (the plot its
   fields are about). Runs of words of one style are one text object, so a
   caption stays editable in Inkscape or Illustrator. Panel letters are text
   frames with ``letter: true``.

The figure's **type size** (``Figure.font_size``) applies to every plot,
key, table and text without its own size.

Fields
------

``{name}``, ``{name:arg}``, ``{name:arg:format}`` and ``{name::format}``
(Python number formats; ``_`` groups thousands with a thin space), each
optionally ending in ``@id`` to be about another frame. Unknown names stay as
written; braces inside ``$math$`` are never fields. Built in: ``{fig}``
(captions numbered in reading order), ``{date}``, ``{time}``, ``{title}``,
``{page}``, ``{pages}``, ``{prop:key}``. OpenStereo adds (``host_fields``):
``{n}``, ``{datasets}``, ``{projection}``, ``{hemisphere}``, and per dataset
(``{kappa:name}``, else the first dataset in scope) ``{mean}``, ``{kappa}``,
``{a95}``, ``{v1}``–``{v3}``, ``{s1}``–``{s3}``, ``{K}``, ``{C}``. A field
is about the plot it names (``@id``) or the plot its text frame refers to
(``of``), and then sees that plot's datasets and view; otherwise it is about
the whole project (the visible datasets).

Files
-----

``export_figure`` writes by the extension. A **PDF carries its figure**:
``figure.compo.json`` is attached by an incremental update of the file
matplotlib wrote (``embed_in_pdf``), so the PDF opens again as an editable
figure (``figure_from_pdf``; the editor's *Open a figure*). ``.compo.json``
writes the figure alone, to exchange with the GCU tools. Templates are
``.compo.json`` files marked ``"template": true``, kept in the user's data
folder (``figure-templates``); four built-in layouts come with the program.

Shared scales, marks and maps
-----------------------------

**Shared contour scales.** Stereonet frames whose ``share`` names the same
scale get the same contour levels (``shared_levels``: from the first contour
layer's settings, zero or minimum to the largest maximum of all their
densities), so equal colours mean equal densities across the frames; a key
of one of them reads "MUD, shared scale". Small multiples share one scale.
Frames counting by different methods cannot share (the check says so).

**Marks** (``content.marks`` of a stereonet frame, ``parse_marks``): one a
line, ``plane 120/40 S0``, ``pole N30E/40SE``, ``line 30/090 Fold axis`` (or
``090->30``), ``cone 30/090 15``; a ``#rrggbb`` colour and a label are
optional. They are pinned to the sphere: they follow the frame's projection,
hemisphere and rotation, so a regenerated figure needs no touching up.

**Map frames** (``kind: "map"``): ``stations`` (name, x, y and the dataset
drawn there; tab-, ``;``- or space-separated), an optional georeferenced
image (``src``, ``extent`` = [x0, x1, y0, y1]), and at each station a small
net (``radius`` mm, ``layers``), its name, a north arrow and a scale bar
(``scale``, ``units``). Datasets keep no coordinates, so the stations table
says where each one goes.

The image is placed by its world file (``.pgw``, ``.jgw``, ``.tfw``,
``.wld``, as QGIS writes beside an exported map) when it has one
(``world_extent``); a rotated world file is refused. ``vectors`` holds line
layers read from a GeoPackage or shapefile with the GDAL-free readers of
``core.vector_io`` (``read_map_lines``): name, colour, width, visibility and
the polylines themselves, so the figure no longer depends on the file. A
light coordinate ``grid`` is on by default. With ``spread`` (on by default),
``spread_nets`` moves nets that would overlap apart, each one that moves
going clear of its station, with a leader from the station to its rim.

Checking and previews
---------------------

``check_figure`` lists what a journal would object to: text smaller and
lines thinner than the limits, pictures below the resolution, frames off the
page or in the margins, overlapping frames, fields left unfilled, plots with
no data, a page taller or of another width than the journal's. The limits
come from the figure's journal (``model.JOURNALS``: column widths,
maximum height, minimum type and line sizes, resolution; the page form's
*Journal*) and ``props`` ``min_font``, ``min_line``, ``min_dpi``. In the
editor: *Check* (double-click a line to select its frame); on the command
line ``openstereo figures PROJECT --check`` prints one problem a line and
exits with 1 when there are errors, for a paper's build.

The editor previews the page in greyscale (print) or as seen with
deuteranopia, protanopia or tritanopia (``simulate_vision``: Machado et al.
2009, in linear RGB); exports keep the colours.

Several pages
-------------

``export_atlas`` writes figures as the pages of one PDF (a supplement):
``{page}``/``{pages}`` filled, ``{fig}`` numbered on across the pages, a
header and a footer in the margins (``--atlas``, ``--header``, ``--footer``
on the command line; *All the figures, one a page* in Export). The PDF
carries all the figures (``figures.compo.json``) and opens again as figures.

The editor's rulers and the clipboard
-------------------------------------

Millimetre rulers along the top and left of the page shade the selection's
extent; a drag out of a ruler makes a guide (half-millimetre steps, or the
grid when it snaps; Alt: free), a drag moves it and a drag back to its ruler
removes it; right-click a ruler to clear them. Guides are ``page.guides`` and
never print. A moved frame also snaps to **equal spacing**: a gap that already
exists between neighbours of its row or column, or centred between two.
Ctrl+Alt+arrows align left/right/top/bottom, Ctrl+Alt+H/V the centres,
Ctrl+Alt+Shift+H/V distribute. Ctrl+C copies the selection as frames (to
paste in a figure) and as a picture (PNG at 300 dpi and SVG) for other
programs; Ctrl+V pastes frames, a picture (as an image frame) or text.

Without a window, and LaTeX
---------------------------

``openstereo figures`` and ``openstereo fields`` (the plugin's ``cli.py``,
registered with ``api.cli_command``; also ``python -m openstereo figures
...``) work on a saved project without a window, for scripts, Makefiles and
papers::

   openstereo figures project.os3 --list
   openstereo figures project.os3 -o figs/ --no-caption          # figs/figure-1.pdf, ...
   openstereo figures project.os3 -f "Sets" -o figs/sets.pgf --no-caption
   openstereo fields  project.os3 -o stats.tex

``--format`` chooses pdf, svg, eps, png, tif, pgf or compo.json when
writing to a folder; ``-f`` picks figures by title or number;
``--no-caption`` leaves out the caption frame (and the strip it took), for
documents that typeset the caption themselves.

``fields`` writes LaTeX macros (:mod:`openstereo.latex`): every dataset's
statistics, ``\osstat{tocher}{kappa}`` (any dataset name) or
``\osTocherKappa`` (names of letters and digits: ``Set 1`` ->
``\osSetOneKappa``), and every figure's caption,
``\oscaption{Figure 1}`` (its caption frame with the fields filled, bold and
italic as ``\textbf``/``\emph``, math kept, without the "Figure {fig}." that
LaTeX adds). A name that does not exist prints a bold ``??`` instead of
stopping the build. In a paper:

.. code-block:: latex

   \input{stats.tex}
   ... the girdle's axis plunges \osstat{tocher}{v3}, $\kappa = \osTocherKappa$ ...
   \begin{figure}
     \includegraphics{figs/figure-1.pdf}      % or \input{figs/sets.pgf}
     \caption{\oscaption{Figure 1}}
   \end{figure}

and in its Makefile, ``figs/%.pdf stats.tex: project.os3`` rebuilt by the two
commands, so the numbers in the text, the captions and the figures come from
one computation. PGF output is typeset by LaTeX in the document's own fonts
(it needs XeLaTeX for matplotlib to measure the text); the PDF output is
self-contained. The Figures tab's Export offers the same files.

Adding a figure source
----------------------

A plugin whose panel should be available in figures registers a source with
``api.figure_source``: a function that draws the project on a figure-like
target (a matplotlib ``Figure`` or ``SubFigure``) covering exactly the
frame:

.. code-block:: python

   def _figure_targets(project):
       return [(it.name, it.name) for it in my_targets(project)]

   def _figure(target, project, options):
       item = ...  # options.get("target"), else the first one
       MyRenderer(target).draw(project, item)

   def register(api):
       api.figure_source("mine", N_("My plot"), _figure, data_options=False, targets=_figure_targets)

With ``data_options=True`` (the default) the frame offers its datasets,
layers and view: pass the project through
``draw.project_for(project, options)`` before drawing. A
renderer laid out for a panel (legend outside the axes, notes beside it)
should leave room inside the target or offer ``keys_option``: what falls
outside the frame's box is clipped on screen and runs over the neighbouring
frames on the page.

The editor
----------

Frames show a picture rendered at the screen's resolution and cached by the
frame's content, size, the zoom and what it shows, so moving a frame never
redraws the plots. Out-of-date frames are drawn one per turn of the event
loop, so the editor answers while a page of nets redraws. Large densities are
not counted while drawing: as in the stereonet panel, the renderer defers
them (``defer_density``) and the editor hands them to the controller's
background workers (``request_density``); the frame shows its points and
"counting the density…", its picture is not kept as final, and it is drawn
again when the worker stores the density. A shared scale waits for all its
densities the same way. Exports and the command line count everything before
drawing. Snapping (page edges, margins and centre, guides, other
frames' edges and centres, then the grid) is ``model.snap_box``,
tested without Qt. Groups select, move, align and distribute as one
(Ctrl+click picks a member); a locked frame is the reference of align and
distribute. *Small multiples* repeats a plot frame once per dataset in a
grid over its box, with captions and the same net radius, grouped. Each
edit ends in ``controller.notify()``: one undo step per event-loop pass.

A project without figures shows a scratch figure that is added to the
project by its first edit, so opening the tab does not mark the project
modified.
