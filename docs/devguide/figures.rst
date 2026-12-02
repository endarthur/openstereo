Figures (``composition``)
=========================

The **Figures** tab composes pages for publication: the stereonet, the rose
and fabric diagrams or the 3-D view, keys, panel letters and captions, laid
out in millimetres on a page the width of a journal column (or a paper size)
and exported as one PDF, SVG, EPS, PNG or TIFF.

It is a port of the model and editor of ``@gcu/compo``, the figure composer
of the GCU tools (Arthur Endlein, MIT), and reads and writes the same JSON
documents, so a figure can move between OpenStereo and the GCU tools; frames
of kinds OpenStereo does not draw are kept as read.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Module
     - Role
   * - ``composition.py``
     - The model, without Qt or matplotlib: ``Figure`` (title, page,
       frames, props), ``Page`` (size, orientation, margins, grid, guides),
       ``Frame`` (id, kind, box ``[x, y, w, h]`` in mm from the top-left
       corner, content, style, locked, hidden). Fields of text frames
       (``fill_fields``), snapping (``snap_box``), panel letters
       (``letter_frames``).
   * - ``plotting/composition.py``
     - Drawing: ``draw_frame`` draws one frame on a matplotlib figure-like
       object; ``frame_figure`` (one frame, the editor's preview) and
       ``page_figure`` (the page, each frame a ``SubFigure`` at its box)
       share it, so the screen and the files agree. ``export_figure`` writes
       the page by the file's extension.
   * - ``gui/composition.py``
     - ``FigurePanel``, the tab: the page (a ``QGraphicsView`` in mm), the
       frame list and the inspector.

Figures are saved in the project file under ``"figures"`` (older versions
ignore the key) and are part of the undo snapshots
(:class:`~openstereo.gui.undo.ProjectState`).

Frame kinds
-----------

``plot``
   ``content.source`` is a **figure source** key (``"stereonet"``, ``"rose"``,
   ``"fabric"``, ``"3d"``). ``keys`` (stereonet, rose): ``"none"`` draws the
   plot alone, filling the frame; ``"beside"`` keeps the panel's own legend
   and colour bars. ``font_size`` overrides the project's. Plots always draw
   the project as it is now: change the data, the layers or the view and the
   figure follows.
``key``
   The legend and colour bars of a stereonet frame (``content.of``, else the
   nearest one), drawn on their own so they can go anywhere on the page.
   ``legend`` and ``bars`` turn either off; ``size`` in pt.
``text``
   ``md``: ``**bold**``, new lines and fields, wrapped to the box. ``size``
   (pt), ``align`` (left, center, right), ``color``. Runs of words of one
   weight are one text object, so a caption stays editable in Inkscape or
   Illustrator. Panel letters are text frames with ``letter: true``.

Fields
------

``{name}``, ``{name:arg}``, ``{name:arg:format}`` and ``{name::format}``
(Python number formats; ``_`` groups thousands with a thin space), each
optionally ending in ``@id`` to be about another frame. Unknown names stay as
written. Built in: ``{fig}`` (captions numbered in reading order),
``{date}``, ``{time}``, ``{title}``, ``{page}``, ``{pages}``,
``{prop:key}``. OpenStereo adds (``host_fields``): ``{n}`` (measurements in
the visible datasets, ``{n:name}`` for one), ``{datasets}``,
``{projection}``, ``{hemisphere}``.

Adding a figure source
----------------------

A plugin whose panel should be available in figures registers a source: a
function that draws the project on a figure-like target (a matplotlib
``Figure`` or ``SubFigure``) covering exactly the frame:

.. code-block:: python

   from openstereo.plotting.composition import FigureSource, register_figure_source

   def draw_focal(target, project, options):
       FocalRenderer(target).draw(project, ...)

   register_figure_source(FigureSource("focal", N_("Focal mechanisms"), draw_focal))

A renderer that lays itself out for a panel (legend outside the axes, notes
beside it) should leave room inside the target or offer ``keys="none"``:
whatever falls outside the frame's box is clipped on screen and runs over
the neighbouring frames in the exported page.

The editor
----------

Frames show a picture rendered at the screen's resolution and cached by the
frame's content, size, the zoom and the plotted state of the project, so
moving a frame never redraws the plots; resizing redraws that frame, and an
edit of the data redraws the frames that show it. Snapping (page edges,
margins and centre, guides, other frames' edges and centres, then the grid)
is ``composition.snap_box``, tested without Qt. Each edit ends in
``controller.notify()``: one undo step per event-loop pass, consecutive edits
of one figure merged as other edits are.

A project without figures shows a scratch figure that is added to the
project by its first edit, so opening the tab does not mark the project
modified.
