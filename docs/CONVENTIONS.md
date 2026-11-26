# OpenStereo 3 — conventions and units

What the numbers mean, where OpenStereo 3 differs from other programs and
from OpenStereo 2, and why. Each item names the code that implements it.

## Data

* **Plunge and dip are 0–90°.** A negative plunge (or dip) is rejected on
  import, with the offending lines listed; it is not converted. OpenStereo 2
  accepted it and plotted the antipode (the line pointing the opposite way,
  plunging down). In OpenStereo 3 a negative value is more often a column
  mix-up or a typing error than an intended upward line, so it must be fixed
  in the file (`core/orientation.py`, `validate_trend_plunge`,
  `validate_dipdir_dip`).
* Planes are read as dip direction/dip or right-hand-rule strike/dip (and
  quadrant notation); the import dialog chooses, and for faults it checks
  which convention puts the slickenlines on their planes.
* Axes: x = east, y = north, z = up. Nets show the lower hemisphere unless
  "upper hemisphere" is chosen.

## Sense of slip codes

`core/faults.py`, `SENSE_CODES` (case is ignored; whole words also work):

| Sense | Codes |
|---|---|
| normal | `N`, `2`, `-`, `normal` |
| reverse | `I`, `R`, `1`, `+`, `reverse`, `inverse`, `thrust` |
| dextral | `D`, `3`, `dextral`, `right-lateral` |
| sinistral | `S`, `L`, `4`, `sinistral`, `left`, `left-lateral` |
| unknown | `U`, `F`, `0`, `5`, `?`, empty, `unknown` |

**`R` is reverse, not right-lateral**, as in Angelier's and T-TECTO files,
while `L` is sinistral. Write `D` or `dextral` for right-lateral faults. Faults
of unknown sense are plotted but left out of kinematic and dynamic analyses.

Slip vector = movement of the hanging wall; dextral means the opposite block
moves to the right for an observer standing on either block. OpenStereo 2
resolved dextral/sinistral the other way round, so old figures of strike-slip
faults differ (the OpenStereo 2 project import says so).

## Density contours

`core/density.py`.

* **MUD (multiples of a uniform distribution)** for every method except
  Kamb: 1 is the density expected if the same number of measurements were
  spread uniformly over the hemisphere, whatever the method and its
  parameters. Contours of different methods, kernels or datasets are
  therefore comparable, and Terzaghi-weighted densities keep 1 MUD for
  uniform data.
* **Kamb is in units of σ (standard deviations): count / σ_count.** The
  counting cone is chosen so that a uniform distribution has an expected
  count of σ² standard deviations (Kamb 1959), so uniform data give the
  chosen σ (normally 3), not 0. Some programs plot the departure from
  uniform, (count − expected) / σ_count, instead: that is this value minus σ.
  Kamb is not defined for weighted data.
* **Comparison with OpenStereo 2.** OpenStereo 2 showed the raw kernel sum
  as a percentage of the data, 100 · Σ kernel / n. In MUD:
  * counting cone covering A % of the hemisphere: OS2 value = MUD × A, so the
    two are equal for the classic 1 % cone ("% per 1 % area");
  * Fisher kernel with concentration k: OS2 value = MUD × 100 (1 − e^−k) / k,
    about MUD × 100 / k (for the default k = 100, about equal).

  This is why custom contour intervals of OpenStereo 2 projects are not
  carried over by the import.

## Rose diagrams

`core/circular.py`, `plotting/rose.py`.

* **Axial roses add up to 200 %.** Each measurement (a strike, a lineament)
  is counted at a and a + 180°, so the rose is symmetric, and the petals are
  the share of the measurements (or of the total length) in each bin. Each
  half of the rose therefore adds up to 100 %, and a half rose (e.g. counts
  in the north half, lengths in the south half) reads as a complete
  distribution. Vector (non-axial) roses add up to 100 %.

* **Grid detail and kernel width.** Densities are computed on a grid of
  nodes. When the grid spacing, sqrt(2π / n) rad for n nodes on the
  hemisphere, exceeds the width of the kernel — 1/√k for the Fisher kernel,
  1/√m for cosine sums, the cone radius for the counting cones and Kamb — a
  narrow peak falling between nodes is underestimated by 20 % or more (k =
  1000 on the medium grid of 2000 nodes: down to about half). The legend
  and the Statistics report then say so and name the grid detail that is
  fine enough (`project.grid_warning`).

## Paleostress inversion

* The default method is **Mostafa (2005)** (Angelier's inversion iterated
  with the λ of each fault): on noise-free synthetic data it recovers the
  tensor exactly, as Fry and Shan do, while Angelier (1990), with a fixed λ,
  is off by up to 8°. Projects keep the method they were saved with.
* **Vavryčuk (2014)** is meant for focal mechanisms, whose fault plane is not
  known: it chooses, for each event, the more unstable of the two nodal
  planes. On field faults, whose plane is known, it may replace planes by
  their auxiliary planes (2 of the 38 faults of `angelier_1979`); the report
  lists the rows where it did.

* **Tendency maps** (planes by their pole, from the inverted tensor):
  * *dilation tendency* Td = (σ1 − σn)/(σ1 − σ3) (Ferrill et al. 1999)
    needs only the reduced tensor;
  * *slip tendency* Ts = τ/σn (Morris et al. 1996) needs the magnitudes: the
    effective principal stresses are taken as σ1 = 1, σ3 = σ3/σ1 (a
    parameter; default 0.32, a crust at the frictional limit for μ = 0.6, where
    the best-oriented plane has Ts = μ) and σ2 from the stress ratio. Shown
    normalised by its maximum Ts max = (1 − r)/(2√r) (0–1), or as Ts itself
    to compare with the friction coefficient.

## Right dihedra

* The counting methods show the percentage of faults whose compressional
  (P) dihedron contains each direction. The *continuous* method (as
  OpenStereo 2) adds −2 (u·n)(u·s) per fault instead (+1 at the fault's P
  axis, −1 at its T axis, 0 on its planes) and shows 50 (1 + mean), so it
  reads as a smooth "P %". Its extremes are exactly the eigenvectors of the
  summed tensor −mean(n sᵀ + s nᵀ), given as σ1 and σ3 (no stress ratio).

## Kinematic analysis of slopes (plugin)

`plugins/kinematics/analysis.py`.

* **Lateral limits are azimuth differences, as in Dips:** a plane (or an
  intersection line) is within the limits when its dip direction (trend)
  differs from the slope dip direction — or from the opposite direction, for
  toppling — by at most L, whatever its dip. On the net they are radial
  lines. OpenStereo 2 only drew them, as a small circle of radius 90° − L
  about the face direction: lines at L degrees from the vertical plane
  through the dip direction, whose azimuth range widens as the plunge
  increases. The two agree only for horizontal lines.
* **Overhanging faces (dip 90–180°):** the face leans over the void and the
  rock lies above it. A line (the dip vector of a plane, or an intersection)
  daylights when it points to the free side of the face, v · n > 0, n = (sin ψf
  sin αf, sin ψf cos αf, cos ψf); for ψf ≤ 90° this is exactly
  tan ψ < tan ψf · cos(α − αf). On an overhang every line within 90° of the dip
  direction daylights whatever its plunge, and lines pointing away need to be
  steep enough. Sliding tests use it as is. **Toppling tests are only extended**
  (their formulas continue smoothly: no curved limit, every plunge is inside the
  slope cone); this is not a criterion from the references — check it before
  using it in a report.
* **Planar sliding: two daylight tests**, chosen in the dialog of the
  analysis (and in Properties):
  * *daylight envelope* (default, as Dips): the plane dips less than the
    apparent dip of the face in its own dip direction,
    tan ψ_app = tan ψ_f · cos(a_j − a_f) — its pole lies inside the daylight
    envelope drawn on the net;
  * *dip of the face* (Wyllie & Mah 2004; Hoek & Bray 1981): the plane dips
    less than the face; the net then shows the limit as an arc of the poles
    of planes dipping as the face, between the lateral limits.

  They differ only for planes oblique to the face, which the second test may
  call critical although they do not daylight along their own dip direction.
  Projects saved before 3.0.0a41 use the default (envelope) when reopened.
* Wedge sliding uses the apparent dip of the face along the intersection
  line; direct toppling follows Hudson & Harrison (1997), as in Dips (see the
  module docstring for all criteria).

## References

* Kamb, W.B. (1959) Ice petrofabric observations from Blue Glacier,
  Washington, in relation to theory and experiment. J. Geophys. Res. 64,
  1891–1909.
* Hudson, J.A. & Harrison, J.P. (1997) Engineering Rock Mechanics: An
  Introduction to the Principles. Pergamon.

## Automatic sets (core/clustering.py)

* Axial k-means: distance between axes = acute angle arccos|u · v|; centre =
  dominant eigenvector of the group's orientation tensor (lower hemisphere).
  k-means++ seeding, best of 20 starts, explicit seed (the interface uses 0),
  hard memberships; sets numbered by decreasing size. Poles of planes are
  clustered (not dip directions), so a set across the primitive stays together.
* Sets in the interface: mixture of k Watson (bipolar) distributions plus a
  uniform background, fitted by EM (Peel, Whiten & McLachlan 2001, Watson
  instead of Kent; background as the noise component of Banfield & Raftery
  1993), started from the density peaks (axes with most neighbours within
  15°) and from 5 axial k-means runs (seed 0): k-means starts alone miss a
  small set over a scattered background. Above 5000 measurements the
  parameters are fitted on a seeded sample and every measurement is then
  classified (98 % agreement with the full fit on rand_50k, 1 s instead of
  9 s). Each measurement goes to the component of largest posterior probability; those
  that fit the background best form a separate "Background" dataset, which
  keeps the parent's colour. Concentrations are capped at an rms angle of 1°
  (κ ≈ 3283, compass precision) and every set must hold at least 5
  measurements (half of n/k for small datasets, never below 2), so repeated
  readings rounded to the degree do not become sets.
* Suggested number of sets (dialog default, 0–8): smallest BIC
  (−2 ln L + 4k ln n) of those mixtures; k = 0 (uniform alone) means no
  preferred orientation. At most 2000 measurements (seeded sample); about
  2 s. A girdle (axes near one great circle that fill it, as poles of folded
  bedding) is flagged with its β axis: any k cuts it arbitrarily. Measured
  rates on synthetic data (50 samples per case) are in the docstring of
  `core/clustering.py`. It replaced the gap statistic (Tibshirani, Walther &
  Hastie 2001; a48), which split one concentrated set in two about 1 time
  in 5, and the silhouette (Rousseeuw 1987; still available as a function),
  which is undefined for k = 1 and split single sets and uniform data into
  5–6.
* Fuzzy k-means (the other method of the dialog; Bezdek 1981 with the
  distance of Hammah & Curran 1998, d² = sin² of the angle between axes):
  memberships u_ij = 1 / Σ_l (d²_ij / d²_il)^(1/(m−1)), m = 2 by default
  (`project.FUZZY_EXPONENT`); centres = dominant eigenvector of the
  orientation tensor weighted by u^m. Measurements whose largest membership
  is below 0.5 (`FUZZY_MIN_MEMBERSHIP`) go to an "Ambiguous" dataset. Starts:
  5 axial k-means runs, smallest objective kept.
* Terzaghi weights (planes and fault planes only, `TERZAGHI_KINDS`): weight
  1/|cos δ|, δ = angle between the pole and the sampling line (scanline,
  borehole), capped at 10 (`TERZAGHI_MAX_WEIGHT`: δ ≤ 84.3°), normalised to
  mean 1. They enter the centres and dispersions of k-means and fuzzy
  k-means and the log-likelihood of the Watson mixture (weighted likelihood:
  the BIC keeps n as the sample size, an approximation). A weight of 2
  equals a repeated measurement (tested). On a simulated scanline that
  sampled two equally common sets 74/26, the weighted mixture gives 50/50.
* The new datasets go just above the parent in the tree (drawn on top of
  it), Set 1 first; the leftovers (Background / Ambiguous) keep the
  parent's colour.
* Watson normaliser: log I(κ), I = ∫₀¹ exp(κt²) dt, by the power series up
  to κ = 200 and the asymptotic series above; maximum-likelihood κ from a
  table of A(κ) = E[cos²]; checked against numerical quadrature to 1e-9.
