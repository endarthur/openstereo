Rendering (``openstereo.plotting``)
===================================

``plotting`` draws a :class:`~openstereo.project.Project` on a matplotlib
``Figure``. It imports no Qt, so the same code serves the interactive
panels, the export to PNG/SVG/PDF/EPS/TIFF, the tests and scripts:

.. code-block:: python

   from matplotlib.figure import Figure
   from openstereo.plotting.stereonet import StereonetRenderer
   fig = Figure()
   StereonetRenderer(fig).draw(project)      # project: openstereo.project.Project
   fig.savefig("net.pdf")

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Module
     - Role
   * - ``stereonet.py``
     - ``StereonetRenderer``: net, layers, selection highlights, legend,
       colour bar, error text.
   * - ``rose.py``, ``fabric.py``
     - ``RoseRenderer`` (polar histograms, half roses) and
       ``FabricRenderer`` (Vollmer PGR triangle, Woodcock plot).
   * - ``view3d.py``
     - ``Sphere3DRenderer``: the 3-D view with matplotlib's ``mplot3d``.
   * - ``paleostress_plot.py``
     - Mohr diagram and ANG/RUP histograms of the Paleostress tab.
   * - ``stress_symbol.py``
     - The horizontal-stress symbol.
   * - ``spherecontour/``
     - Contours computed once on the sphere and reprojected for each view.
   * - ``blit.py``
     - ``BlitDrag``: rotation without redrawing the figure.
   * - ``markers.py``
     - Marker helpers shared by the renderers.

How the stereonet is drawn
--------------------------

``StereonetRenderer.draw(project, selection)`` does, in order:

#. builds a ``View`` from ``project.view`` (``view_from_settings``) and
   clears the figure;
#. draws the net (primitive, optional grid, centre cross, ticks, cardinal
   points);
#. goes through the items from last to first and through each item's layers
   from last to first, skipping what is hidden or has another *target*. Each
   layer gets ``z = LayerType.zbase + counter``: ``zbase`` groups layers by
   kind (100 density maps, 200 curves, 300 points, 400 statistics) and the
   counter keeps the order of the layer tree within a group, with the first
   item on top;
#. calls ``_draw_layer``: layers of the base program are drawn by the
   renderer, layers with a ``LayerType.draw`` function (plugins) by that
   function;
#. highlights the current selection, draws the legend and the colour bar.

A ``ValueError`` raised while drawing a layer does not stop the figure: the
message is collected in ``renderer.errors`` and printed at the bottom of the
plot, prefixed with the dataset and layer names. This is the way to tell the
user about a problem with the *data or parameters* (no data, a method that
needs more measurements, ...) without a dialog. Do not use it for bugs: other
exceptions propagate.

Legend entries are matplotlib ``Line2D`` handles returned by the drawing
function; contour layers can return ``(handles, contour_set)`` to get a
colour bar.

Fast rotation
-------------

Dragging with the mouse in *Rotate* mode changes the view rotation many
times a second. Three mechanisms keep this responsive (View ▸ Rotation
drawing chooses the mode):

``mover(artist, update)``
   During a full draw, an artist that depends on the view registers a
   function ``update(view)`` that moves it to another view, usually
   ``artist.set_data(*view.project_axes(v))``. The helpers ``_move_axes``,
   ``_move_great_circles`` and ``_move_polylines`` do this for the common
   cases.

``BlitDrag`` (``blit.py``)
   At the start of a drag the artists that have a mover are marked
   ``animated``, the others that depend on the view (labels, arrows, maps)
   are hidden, and the static background is captured once. Each frame
   restores the background, calls the updates and blits only the moving
   artists. After the release, a normal full draw replaces all of this, so
   the final figure is always the renderer's own.

``draft(factory)``
   For a map that cannot be moved cheaply (dilation tendency, dihedra
   fields), the layer registers a factory that, when a drag starts, creates a
   simplified stand-in that can be moved. It exists only during the drag.

Contours are handled by ``plotting/spherecontour``: the Fibonacci nodes (and
their antipodes) are triangulated once on the sphere, the isolines and bands
are traced once in 3-D, and each view rotates, clips to the hemisphere and
projects them. ``contour_engine="triangulation"`` is the older path
(``tricontourf`` for each view), kept as the "classic" rotation mode.

Densities of large data sets are not computed inside ``draw`` in the
interactive panel (``renderer.defer_density = True``): the renderer lists
them in ``pending_density``, shows "computing…" in the legend, and the
controller computes them in a thread. The same applies to paleostress
bootstraps (``pending_bootstrap``). Scripts, exports and the 3-D view and
report compute immediately.

The 3-D view
------------

``Sphere3DRenderer`` draws on a matplotlib 3-D axes: sphere, net lines,
equatorial plane, then density maps, discs, traces, points and vectors (the
order is set by the ``Z`` table at the top of ``view3d.py``). Its public
helpers are what plugin ``draw3d`` functions use: ``points(v, style,
label)``, ``directions(v, style, label)``, ``planes(poles, style, label)``,
``arrows(vecs, colors, labels, ...)`` and ``ends(v)``. mplot3d has no
z-buffer, so the order is right when the hemisphere is seen from its open
side and approximate otherwise; replacing this module with PyVista would not
affect the rest of the program.
