The numerical core (``openstereo.core``)
========================================

``core`` has no GUI dependency, imports only numpy and the standard library,
and is the part that is validated against published references. All
orientations are handled as unit vectors in the frame **x = East, y = North,
z = up**; trend/plunge and dip direction/dip appear only at the input and
output boundaries (:mod:`openstereo.core.orientation`).

.. list-table:: Modules
   :header-rows: 1
   :widths: 24 76

   * - Module
     - What it does
   * - :mod:`~openstereo.core.orientation`
     - Conversions between attitudes (trend/plunge, dip direction/dip,
       strike) and unit vectors; validation of ranges; angles between axes
       and between vectors.
   * - :mod:`~openstereo.core.notation`
     - Attitudes written in quadrant notation (``N30E``, ``45SE``).
   * - :mod:`~openstereo.core.projection`
     - ``EqualArea`` and ``EqualAngle`` projections and the ``View``
       (projection + hemisphere + rotation).
   * - :mod:`~openstereo.core.geometry`
     - Great and small circles, net grid, cutting curves at the primitive,
       projecting polylines for a ``View``, plane intersections.
   * - :mod:`~openstereo.core.datasets`
     - The immutable dataset classes ``PlaneSet``, ``LineSet``,
       ``AzimuthSet``, ``SmallCircleSet`` and ``FaultSet``, and the helpers
       ``frozen``, ``replace_data`` and ``compose_index``.
   * - :mod:`~openstereo.core.stats`
     - Orientation tensor and eigenvalues (``EigenStats``), Fisher
       statistics (``FisherStats``), weighted mean axis.
   * - :mod:`~openstereo.core.density`
     - Density on the sphere: Fisher kernel, cosine sums, counting cones,
       Kamb, DIPS-Fisher; automatic *k* (Diggle & Fisher, Robin & Jowett);
       the Fibonacci grid and the local-pair algorithm for large data.
   * - :mod:`~openstereo.core.faults`
     - Sense-of-slip codes, slip vectors, P/T axes, simple right dihedra.
   * - :mod:`~openstereo.core.dihedra`
     - Right-dihedra methods: Angelier & Mechler, Delvaux & Sperner,
       Lisle.
   * - :mod:`~openstereo.core.paleostress`
     - Seven inversion methods (Angelier, Mostafa, Michael, Fry, Shan,
       Spang, Turner) plus the Vavryčuk inversion for focal mechanisms,
       bootstrap, dilation and slip tendency, Mohr points.
   * - :mod:`~openstereo.core.sets`
     - Set windows and the membership of points in sets, with overlap
       policies.
   * - :mod:`~openstereo.core.clustering`
     - Automatic sets: axial *k*-means, Watson mixtures, fuzzy clustering,
       choice of *k*, girdle check.
   * - :mod:`~openstereo.core.terzaghi`
     - Terzaghi weights for linear and planar sampling.
   * - :mod:`~openstereo.core.circular`
     - Circular statistics for the rose diagram.
   * - :mod:`~openstereo.core.transforms`
     - Operations that create new datasets: rotation, merge, intersections,
       magnetic-declination correction.
   * - :mod:`~openstereo.core.io`
     - Reading tables from text (delimiter and encoding detection, quoted
       fields) and from Excel; the ``Table`` class.
   * - :mod:`~openstereo.core.xlsx`
     - ``.xlsx`` reader that uses only ``zipfile`` and XML.
   * - :mod:`~openstereo.core.vector_io`
     - Lineaments from Shapefile and GeoPackage without GDAL; geodesic and
       grid azimuths, meridian convergence.
   * - :mod:`~openstereo.core.distributions`
     - Quantiles of the F distribution without SciPy.
   * - :mod:`~openstereo.core.bootstrap_worker`
     - Entry point of the separate process that runs paleostress
       bootstraps.

The dataset classes
-------------------

Each dataset class stores its input in the form it was measured (for
example dip direction and dip) as read-only arrays and exposes ``vectors``,
the unit vectors that every tool uses. They share a mixin with the cached
statistics (``eigen``, ``fisher(confidence)``, ``density(...)``).

.. list-table::
   :header-rows: 1
   :widths: 18 18 64

   * - Class
     - ``kind``
     - Stores
   * - ``PlaneSet``
     - ``planes``
     - dip direction and dip; ``vectors`` are the poles (axial)
   * - ``LineSet``
     - ``lines``
     - trend and plunge (axial)
   * - ``AzimuthSet``
     - ``azimuths``
     - azimuths only (rose diagram; lineaments, with optional lengths)
   * - ``SmallCircleSet``
     - ``small_circles``
     - axis (trend, plunge) and half-angle
   * - ``FaultSet``
     - ``faults``
     - dip direction/dip of the plane, trend/plunge of the slickenline and a
       sense-of-slip code per row; ``n`` (normal, up, towards the
       hanging wall) and ``s`` (slip of the hanging wall); P/T axes, right
       dihedra and paleostress work on this class

``kind`` is a class attribute and is what layers and tools test; a plugin's
dataset can keep the ``kind`` of its parent so that the parent's tools apply
(focal mechanisms are ``"faults"``).

Importing a table
-----------------

``read_table`` / ``parse_table`` return a :class:`~openstereo.core.io.Table`
(rows of strings or numbers, header, delimiter, source name).
:mod:`openstereo.importers` turns a table into a dataset with an
``ImportSpec(kind, columns, max_misfit)``: ``kind`` is a key of
``importers.IMPORT_TYPES`` (a registry shared with plugins, see
:doc:`plugins`), and ``columns`` has one column index per field declared by
that import type. ``guess_spec(table)`` proposes a mapping from the header
names; the import dialog lets the user change it.

Conventions that matter when writing code here
----------------------------------------------

See :doc:`conventions` for the geological conventions (fault normal and
slip, sign of stress, paleomagnetic vectors). Two rules apply to every
function in ``core``:

* validate inputs and raise ``ValueError`` with a message that says what was
  wrong and where (row numbers for tables);
* never let a numerical function pick a default for an analysis parameter:
  the caller passes it, and the default is a field of a style dataclass in
  ``project.py``.
