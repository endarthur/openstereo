Scientific conventions in the code
==================================

The user-facing description (units, codes, differences from other programs
and from OpenStereo 2) is ``docs/CONVENTIONS.md``. This page lists what a
developer must keep consistent.

Frames and signs
----------------

* **Axes:** x = East, y = North, z = up. All internal orientations are unit
  vectors in this frame; the lower-hemisphere projection is the default.
* **Axial data** (poles of planes, lines): ``v`` and ``-v`` are the same
  datum. Statistics that sum vectors must first orient the axes to a common
  hemisphere (Fisher mean) or work on the orientation tensor (eigenvectors).
  Projecting with ``view.project_axes`` flips to the visible hemisphere.
* **Vectors** (paleomagnetic directions, slip vectors): sign matters.
  Paleomagnetic directions have inclination positive downward; an "up"
  direction keeps its declination and is drawn with an open symbol. They are
  projected with ``view.project_directions``.
* **Faults:** ``n`` is the plane normal pointing up (towards the hanging
  wall), ``s`` the slip of the hanging wall. Dextral motion corresponds to
  ``s·t < 0`` with ``t`` the strike by the right-hand rule. The code ``R`` is
  *reverse* (Angelier/T-TECTO), not right-lateral; sense codes match as whole
  words (``core.faults.parse_sense``).
* **Stress:** tension positive, so σ1 is the most negative eigenvalue.
* **AMS tensors** follow PmagPy/MagIC (x1 = N, x2 = E, x3 = down) at the
  input and are converted to E, N, up.

Numbers
-------

* Density is in **MUD** (multiples of the uniform distribution); Kamb in σ.
  For a counting cone of 1 % of the area, MUD equals the traditional "%
  per 1 % area".
* Plunge and dip are 0-90°; negative values are rejected on import with the
  offending lines listed, not converted.
* Bootstraps, mixtures and random pair sampling always take an explicit
  ``seed`` (``numpy.random.default_rng(seed)``); the seed is a field of the
  style so that projects reproduce.
* Degenerate cases are counted and reported (for example, degenerate
  bootstrap replicas), never dropped silently.

Validation
----------

A new scientific method is not finished until it is compared with an
independent implementation and the reference values are in the tests. The
existing references are: SG2PS (paleostress), GCMT and ISC catalogues
(focal mechanisms), PROJ (geodesy of lineaments), PmagPy (paleomagnetism and
AMS), the DIPS thesis (Diederichs 1990) for Terzaghi and set windows, and
analytic cases for the projections, density and statistics. When no external
result exists (direct toppling), say so in the docstring and test against
constructed cases.
