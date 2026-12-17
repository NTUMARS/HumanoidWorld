# Tufted chair cushion (scan of the real object)

`object:project:tufted_cushion_scan_001` is the object of task b4, as redefined by the owner on 2026-11-01: the
real cream 3×3-tufted chair cushion that the real robot carries from the bed to the sofa. It was scanned with the
a handheld scanner (Drive `interactive_assets/1101_cushion.zip`) and weighed by the owner at 239 g. The fill is
cotton.

Why it feels real (softness, spring-back, drape; approved 2026-11-13) and how to reuse that for another soft
object: 3.3.1 Soft objects (not bundled), the summary of the
current values below.

The unchanged archive and its 17 files are kept under `assets/bundles/user/tufted_cushion_scan_20261101/`, and
`provenance.json` records their hashes. The converter builds the asset explicitly:

```bash
PYTHONPATH=src .venv_sim/bin/python assets/objects/project/tufted_cushion_scan_001/build_usd.py
PYTHONPATH=src .venv_sim/bin/python evaluation/runners/tufted_cushion_plate_test.py --young <Pa> ...  # stiffness check
```

## Representation

- **Frame.** In the scan the cushion hangs by its two ties from a drying-rack bar, so both faces and all edges are
  seen. The converter fits the mid-plane (PCA of the splats around the cushion's middle). It puts +Z on the
  slub-woven face, which the owner confirmed as the patterned front, and +Y towards the tied edge. The origin is the
  bottom centre of the lying cushion; the bottom particles' 2 mm contact skin touches z 0 (the build's radius; the
  asset's contact radius is now 6 mm, see Coupling).
- **Shape.** The outline is 0.374 × 0.363 m. Cross-sections of the straightened scan show puffs about 7 cm thick,
  tuft lines about 5 cm thick, and edges closing into sewn seams 1-3.5 cm thick. The fitted smooth profile has a
  thickness of 6.5 cm, power 12 and a 1.5 cm seam (`profile()`). The hanging cushion bends by about 5 cm near its
  ties; the converter straightens that bend with a quadratic mid-surface.
- **Splats.** About 28,000 splats of the cushion, including its laundry tag. They are written in the cushion frame
  as a `ParticleField3DGaussianSplat`. The ties, rack and room are dropped (owner: delete the ties). The field is
  authored invisible: the rest-pose splats would stay behind a moving cushion. `visual.npz` binds every splat to a
  tetrahedron by barycentric weights, for a renderer that deforms them.
- **Physics.** A free tetrahedral volume for the production `soft_volume` loader.
  - Mesh (since 2026-11-03 01:00): 2.4 cm cells, 1.6 cm along the tied edge, 3 layers, an extra row of nodes inside
    each seam, inset 12 mm from the fitted surface: 1,700 particles and 6,912 tetrahedra, worst shape quality 0.30
    (see Coarse inset mesh; 2026-11-02 20:30-11-03 01:00 2.4 cm both ways, 1,224 and 4,896; the fine mesh before it:
    1.2 cm, 5 layers, 6,732 particles, 31,680 tetrahedra).
  - Mass and material: 239 g (weighed). The Young's modulus and the cover reproduce the owner's cup test (see below). Poisson
    ratio 0.15, viscosity 10 Pa s and friction 0.7 are estimates.
- **Display.** The tetrahedral surface carries vertex colours averaged from the nearest splats. It is the
  `mesh` prim that the runtime skin moves with the particles.

`build_report.json` owns every measured number, the source hashes and the mesh checks.

## Coarse inset mesh (2026-11-02 20:30, 1.6 cm along the tied edge since 2026-11-03 01:00; current asset)

Owner, 2026-11-02: b4 must run fast in closed-loop evaluation, and the cushion need not be that soft (just not a
rigid lump). Measured on the same machine, the earlier fine mesh (6732 particles, 1.2 cm cells, 5 layers) needed 40
VBD iterations to hold its shape: 42 s wall per simulated second in the bend scene (the rigid task b6 runs about 3 s
per second; b4 episodes ran 40x real time at 10 iterations, 61x at 40). The asset is now built coarse
(`build_usd.py` defaults): 2.4 cm cells, 3 layers, 1224 particles, 4896 tetrahedra (worst shape quality 0.36),
converged at 10 VBD iterations (16.9 s wall per simulated second in the bend scene, 2.5x faster than the fine one at 40;
the coupled steps' fixed cost dominates the rest).

- **Contact radius 12 mm, the particle surface inset by it.** The surface particles are 2.4 cm apart, so the contact
  radius grows with them (the gaps between four particles about 1 cm across); the mesh is built 12 mm inside the
  fitted surface (`INSET_M`), so the contact skin is the visible surface and the cushion does not float. Seams keep at
  least 8 mm of particles (`SEAM_MIN_M`): at the seams the contact is about 8 mm thicker per side than the visible 1.5 cm.
- **Seam rows contact at 6 mm** (`edge_particle_radius_m`, `edge_band_m` 12 mm: the outer row and the extra seam row,
  496 of the 1224 particles; `soft_volume.py` reads them per asset). At 12 mm the drooping seam's underside was 9 mm
  above the bed and stopped the INSPIRE thumb going under it (task b4, 2026-11-02 21:03-21:20). The three tests are
  unchanged with it (36.7 deg, 2.97 cm, no stretch).
- **Calibration at 10 VBD iterations** (`--iterations 10`, the task's 8 substeps): fill 250 Pa, cover 183 N/m, cover
  bending 2.5 (the discrete term scales with the mesh: 0.3 on the fine mesh). Table edge, two thirds over: 36.7 deg
  (owner 34; bending 0.6/1.2/2.0/3.0 gave 42.7/40.0/35.6-38.7/36.5: it saturates, the rest is the fill folding at the
  edge). Cup: 2.97 cm (owner 4 cm; 200 Pa gave 3.72 cm with bending 1.2): stiffer than measured, as the owner allowed.
  Single pinch hung 12 s: no stretch (edges p95 1.09). A 1.25 ms coupled step (4 substeps) left the bend swinging at
  60-67 deg after 4 s: the 0.625 ms step stays.
- **1.6 cm along the tied edge, 12 VBD iterations (2026-11-03 01:00; supersedes the 1,224-particle mesh and 10
  iterations above).** With 2.4 cm between the seam's particles the INSPIRE thumb and fingers slid into the gaps
  between their 6 mm contact spheres (task b4's grasp of that edge). `TET_CELL_U_M` 1.6 cm along the edge (2.4 cm
  across) closes them: 1,700 particles, 6,912 tetrahedra, worst shape quality 0.30. Only the **lower half** of the
  seam rows contacts at 6 mm (`edge_bottom_only`; the thumb goes under the seam), the upper half at 12 mm (the
  fingers on top no longer reach between them; the whole seam at 6 mm let them in, at 12 mm the thumb could not get
  under). The finer cells need 12 iterations: table edge 39.3 deg (owner 34), cup 3.22 cm (owner 4), single-pinch
  hang no stretch (`bend_test_report.json`); the coupled step's VBD cost is launch-bound, about the same per
  iteration. Measured hand penetration into the contact skin: at most about 2 mm (task b4,
  `evaluation/runners/b4_hand_penetration.py`).
- **Dimples, and the hands' contact thickness (2026-11-03).** The contact skin is the union of the particles' spheres,
  not a surface: a cell's centre lies 14.4 mm from its particles (1.6 x 2.4 cm cells along the tied edge) or 17 mm
  (2.4 x 2.4 cm), beyond the 12 mm radius, so thin bodies sit in dimples down into the volume. The INSPIRE thumb and
  finger links did, from task b4's turn to its release (thousands of hand-mesh points inside the tetrahedra while
  their distance to the spheres read at most 1.8 mm; `evaluation/runners/b4_hand_penetration.py` reports both). Task b4's
  physics profile gives the robot hands 5 mm of contact thickness in the particle contact only
  (`soft_volume_hand_margin_m`, `SoftVolumeSolver`): the 17 mm spheres close the cells; a hand rests about 3.5 mm
  over a sphere's top and a few mm into the skin between them. Broad rigid surfaces (bed, seat) rest on the spheres'
  tops and keep no thickness.
- **Seam rows' lower half at 10 mm (2026-11-03 18:47; supersedes the 6 mm above).** At 6 mm the margin gave those
  spheres 11 mm, short of the cells' 14.4 mm: in six of eight successful b4 runs the gripped seam's cells stretched
  2.8-3 times under the 10 N fingers and the middle finger or thumb went between the seam's top and bottom layers,
  up to 2,200 hand points inside the tetrahedra from the walk to the release. At 10 mm (15 mm with the margin) runs
  of seeds 0, 1, 3, 4 and 5 had none; the thumb still goes under the seam on the bed (seam contact 0.522 m on the bed
  top 0.516 m). The three tests are unchanged (table edge 39.31 deg, cup 3.04 cm at 0.8 kg, single-pinch hang
  -0.4 %), and the seam's visible underside sinks at most 2 mm into a support instead of 6.
  Tried and reverted: a strain limit on the cover's edges (1.3 times, a position projection after each step; tests
  unchanged) tore the gripped seam in the task (tetrahedron edges up to 19.6 times their length).
- Variants are built with `build_usd.py --out-dir <dir> --cell --cell-u --layers --contact-radius --seam-min` (task b4 kept
  them under the git-ignored `evaluation/runners/task_data/b4/variants/`); the tests run against a variant through a scratch wrapper
  that redirects `asset_file` (not kept).

The sections below on the cup, plate, hang and bending tests and the 6 mm contact radius describe the fine mesh
(superseded as the asset on 2026-11-02 20:30); their numbers do not apply to the coarse mesh.

## Coupling to the robot (Newton 1.5.1)

The production solver couples MuJoCo (robot and rigid props) to VBD (this volume) through lagged proxy bodies.
A rigid 1 kg disc 15 cm across, resting on this cushion, sank by these amounts:

| Setting | Sinking at E 1 kPa |
| --- | --- |
| Pure VBD (the disc a VBD rigid body), particle-only contact | 2.7 cm |
| Pure VBD with the edge/face rigid-soft contact | 0.2 cm |
| Coupled, default proxy mass, particle-only contact, 1.25 ms step | 0.16 cm |
| Coupled, proxy mass ×100 (or ×1000), particle-only contact, 1.25 ms step | 2.61 cm (2.63 cm) |
| Coupled, proxy mass ×100, edge/face contact, 1.25 ms step | falls through |
| Coupled, proxy mass ×100, 2.5 or 5 ms step | thrown off, spinning |

Under a uniform pressure, VBD matches the linear modulus (100 Pa on E 1 kPa: strain 0.10-0.15), so the material is
right. The default coupling holds a resting rigid body up, and the edge/face contact pushes the body without the
matching reaction on the particles. The asset therefore sets `proxy_mass_scale` 100 and `full_surface_contact`
false; `SoftVolumeSolver` reads both. It needs a coupled step of at most 1.25 ms: the task's physics profile uses 4
substeps of the 5 ms step.

**Contact radius 6 mm (fine mesh, 2026-11-02; superseded by the coarse mesh's 12 mm above; it superseded "the 1.2 cm
particle spacing keeps a fingertip out").** With the built
2 mm radius the INSPIRE thumb's distal link went between the particles into the seam at the stand-up and stayed there
through the carry (its origin inside the deformed tetrahedra; the gap between four surface particles is about 13 mm
across, the distal mesh 7 mm thick): the cushion hung on a hook, and every release dragged it. `physics.json`
`particle_radius_m` is 0.006 (no rebuild: the contact skin lies 4 mm further out than the build assumed, not visible
in the renders); the gaps close to about 5 mm and the thumb no longer hooks. The fingertips still sink about 1 cm
into the surface under a pinch (a 10 N pinch on the 440 Pa fill; the 12 mm particle surface cannot wrap a fingertip as
fabric does), hidden by the hand. Check: hand collision mesh points inside the deformed tetrahedra per recorded
frame (task b4 runs of 2026-11-02 14:59, 17:07).

The viscosity was raised from 1 to 10 Pa s because a resting cushion does not move. At 1 Pa s the particles on the
floor chattered at 6 cm/s (99th percentile); at 10 Pa s, 5 mm/s.

## Cup test (stiffness)

The owner remeasured the stiffness on 2026-11-02 and called the plate test below inaccurate: an 800 g cup about 8 cm
across, on the middle, presses the cushion about 4 cm. `tufted_cushion_plate_test.py --mass 0.8 --radius 0.04
--target 0.04` reproduces it (a 2 cm thick rigid disc, as for the plate; task b4's solver, 5 VBD iterations and 1
coupling pass at 0.625 ms). The plate test's fit (240 Pa, cover 100 N/m) sinks the cup 5.51 cm: the cushion is about
1.8 times stiffer than that fit. Fill and cover are scaled together (the cover's share is the hang test's):

| Fill | Cover | Cup sinking | The old plate's sinking |
| --- | --- | --- | --- |
| 240 Pa | 100 N/m | 5.51 cm | 5.06 cm |
| 360 Pa | 150 N/m | 4.58 cm | 3.54 cm |
| **440 Pa** | **183 N/m** (asset) | 3.90 cm | 2.97 cm |
| 600 Pa | 250 N/m | 3.07 cm | |
| 500 / 1000 / 2000 Pa | 100 N/m | 4.27 / 2.90 / 1.88 cm | |

`plate_test_report.json` holds the last cup run. Per unit area the cup presses 2.8 times harder than the plate
(1560 against 555 Pa) and sinks less; part of that is its size, as the fill around a small footprint and the cover
share its load.

## Plate test (superseded 2026-11-02)

Owner, 2026-11-01: a 1 kg plate about 15 cm across, laid on the middle, presses the cushion down about 5 cm.
`evaluation/runners/tufted_cushion_plate_test.py` reproduces this with the production solver and the asset's coupling. A
2 cm thick, 1 kg rigid disc is released 3 mm above the middle. The test reports the drop of the middle's top
surface against the same cushion without the disc.

| Young's modulus | Coupled step | Solver (VBD iterations / coupling passes) | Sinking |
| --- | --- | --- | --- |
| 400 Pa | 0.625 ms | 10 / 2 | 5.60 cm |
| 550 Pa | 0.625 ms | 10 / 2 | 4.34 cm |
| 700 Pa | 0.625 ms | 10 / 2 | 3.55 cm |
| 470 Pa, no cover (superseded 2026-11-02) | 0.625 ms | 5 / 1 (task b4's profile) | 4.80 cm |
| 200 Pa, cover 100 N/m | 0.625 ms | 5 / 1 | 5.39 cm |
| 240 Pa, cover 100 N/m (the plate fit) | 0.625 ms | 5 / 1 | 5.06 cm |
| 360 Pa, cover 150 N/m | 0.625 ms | 5 / 1 | 3.54 cm |
| 480 Pa, cover 200 N/m | 0.625 ms | 5 / 1 | 2.75 cm |

The rows without the cover (first four) calibrated the fill alone. The cover (next section) with a 240 Pa fill
reproduced the 5 cm; the cup test replaced it (previous section).
Log interpolation of the first three gives 466 Pa for 5 cm without the cover. At 1.25 ms and below about 700 Pa the
disc was thrown off the cushion (up to 23 cm); at 0.625 ms every run settled. Task b4 therefore runs 8 physics substeps
(`configs/eai_fridge_pico_collection_b4_soft.json`).

## Cotton cover (hang test)

The real cushion's cotton cover bears it when the robot holds it by the edge (demo: it hangs in its shape). The fill
alone stretched like taffy under the robot's pinch: hung from two 2 cm pinches on the near edge it hung 116 % longer
than at rest (tet edges up to 10x); in task b4 the carried cushion caught on the bed, was dragged to the floor and the
solve diverged (2026-11-02). The asset's `physics.json` `cover` adds the surface triangles as a VBD neo-Hookean
membrane (`engine/home_soft/soft_volume.py`, read per asset; assets without it are unchanged).
`evaluation/runners/tufted_cushion_hang_test.py` hangs the cushion from the two pinches for 3 s (production solver):

| Cover (stretch = area stiffness) | Fill | Hanging longer than at rest | Tet edge stretch p95 / max |
| --- | --- | --- | --- |
| none | 470 Pa | 116 % | 3.59 / 9.9 |
| 50 N/m | 470 Pa | 9.2 % | 1.19 / 2.6 |
| 150 N/m | 470 Pa | 6.3 % | 1.18 / 2.3 |
| 300 N/m | 470 Pa | 6.2 % | 1.21 / 2.4 |
| 100 N/m (the plate fit) | 240 Pa | 8.8 % | 1.24 / 2.5 |
| 150 N/m | 360 Pa | 7.3 % | 1.21 / - |
| **183 N/m** (asset) | **440 Pa** | 7.1 % | 1.20 / - |

A stiffer cover holds the plate up (300 N/m at 470 Pa: 2.60 cm) and needs a fill too soft to carry it (200 N/m:
the plate went through at 150-190 Pa). The real cover's slack, which lets the plate sink against a stiff cover, is
not modelled. Cover damping is 1 % of its stiffness (N s/m).

## Bending: the owner's table-edge test (2026-11-02)

**Measured.** The owner pushed the cushion slowly over a table's edge and photographed it from the side
(`real_task/b4_cushion/Test_Halfway.HEIC`, `Test_Two_Third.HEIC`; readings, points and derivation in
`bend_test_report.json`). The overhang hangs straight; the bend lies within a few cm of the edge.

| Over the edge | Overhang | Overhang angle below the table | Weight moment at the edge | Rotational stiffness |
| --- | --- | --- | --- | --- |
| half | 0.182 m, 120 g | **22.6 deg** | 0.097 N m | **0.25 N m/rad** |
| two thirds (the rest held by hand) | 0.242 m, 159 g | **34 deg** | 0.157 N m | **0.26 N m/rad** |

As a stiff part turning about the edge, both give the same rotational stiffness: about **0.25 N m/rad** for the
cushion's 0.374 m width (0.68 N m/rad per metre). As a uniform beam (tip slope wL^3/6EI, w = 6.46 N/m) the bending
stiffness is EI = 0.016-0.026 N m^2: an equivalent bending modulus of 2-5 kPa over its 5.4-6.5 cm thickness, 5-10
times the fill's compression modulus from the cup test (440 Pa). The real cushion is far stiffer in bending than in
compression: its stuffed cover is taut and its 3x3 tufting ties the two faces together.

**Fit on the fine mesh: the cover's bending, 40 VBD iterations (2026-11-02 13:30; superseded at 20:30 by the coarse
mesh, see Coarse inset mesh; it superseded "too soft in bending" below).** The
asset's `cover.bending_n_m` 0.3 adds dihedral bending across the cover's surface edges (`soft_volume.py`, Newton's
discrete-shell `add_edges`, rest angles from the rest shape, damping `bending_damping` 0.003). It is an effective term:
the real stiffness comes from the stuffed cover's tension and the tufting, which the isotropic fill cannot carry. The
fit holds only at enough VBD iterations: with too few, VBD's steady state sags towards gravity (the unconverged
correction offsets the inertial prediction), and a stiffer term makes it worse (each local step smaller). Two thirds
over the edge, held (`--overhang 0.667 --hold`, 4 s), angle below the table:

| Bending (N m) | 10 iterations | 20 | 30 | 40 | 50 | 60 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | about 67 deg | 74 | | | | 56.7 |
| 0.15 | 72.9 | 65.7 | 59.6 | | | **34.3** |
| 0.2 | | | | 49.5 | **35.3** | |
| **0.3** (asset) | 61.9 | 63.6 | 51.5 | **34.8** | 22.5 | 18.8 |
| 0.5 / 2 / 5 | 58.8 / 80.5 / 84.9 | | | | | 18.7 / 19.9 / - |

Task b4 runs 40 iterations (`configs/eai_fridge_pico_collection_b4_soft.json`). With them the other tests still hold:
cup test 4.10 cm (`tufted_cushion_plate_test.py ... --vbd-iterations 40 --coupling-iterations 1`), single pinch
hung 12 s: no stretch (elongation 0.0 %, tet edges p95 1.11, max 1.79). The 60-iteration fit (0.15) gives cup 4.21 cm
and no stretch too. Cost: each coupled step's VBD solve grows linearly with the iterations (on the shared GPU, about
6.5 ms at 10, 19 ms at 30, 38 ms at 60 in the bend scene), so 40 takes about 2.5 times the soft solve's time of 10.
Half over the edge is a balance on the edge's line: converged, the cushion tips off the table at any bending, so the
fit uses the held two-thirds case. `--bending` and `--dt` override the asset in the three test scripts.

**Superseded: "too soft in bending" (no bending term).** `evaluation/runners/tufted_cushion_table_bend_test.py` repeats the test (overhang
angle read as from the photos): with the task's 5 VBD iterations per step the overhang hangs nearly straight down
(about 80 and 66 deg, still swinging after 4 s); with 10 or 20, 67-77 deg; fully converged (60), half over the edge
slides off the table and two thirds hang at 57 deg, a rotational stiffness of 0.10 N m/rad (2.5 times too soft).
Held out by a clamp (`tufted_cushion_hang_test.py --cantilever`, 6 cm deep) the far edge drops about 0.23 m at any
fill from 240 to 1500 Pa; 4 kPa holds it level only with 60 iterations. This isotropic fill with an unstressed cover
cannot be both as soft in compression and as stiff in bending as the real cushion.

**Cover pretension does not help.** `soft_volume.py` accepts an optional `cover.pretension_strain` (the cover's rest
shape scaled down; default 0, not used by this asset). At two thirds over the edge it gave 65-79 deg with 10
iterations and 62.5 / 68.6 deg (6 / 10 %) with 60, worse than none (57 deg); the cup test was unchanged (4.16 cm).
Untried: ties through the thickness at the tufts, a coarser tet mesh (faster VBD convergence).

**Iterations.** Hung from task b4's single pinch for 12 s, the cushion stretches 19 % with 5 VBD iterations per step
(tet edges up to 5.6 times their length; in a b4 run it stretched from 0.43 to 0.56 m while carried and reached the
floor) and not at all with 10 (-2 %, edges at most 2.35 times; 20 and 40 the same). The cup test gives 4.11 cm with 10
iterations (3.90 cm with 5).

In the b4 videos the carried cushion sagged between the hands like a cloth; the owner judged it softer than the real
one (before the cup test; for a few hours the asset was 1.5 times the plate fit, 360 Pa and 150 N/m).

## Densification and display (2026-11-04, b4 pillow78 policy runs)

- **Compression barrier** (physics `compression_barrier`, `engine/home_soft/compression_barrier.py`). The stable
  Neo-Hookean fill has no compression limit: a palm resting on the cushion top crushed the fill under it to zero
  volume and turned tetrahedra over (run `20261104_085612_policy26`, at simulation precision: volume ratio -2.9 %,
  19 frames inverted, 122 frames below 5 %; inversions also in seeds 6, 18 and 26 of that day). Real fibre fill
  densifies. Below 10 % of a tetrahedron's rest volume the energy gains 0.5 k (0.1 - J)^2 per rest volume,
  k = 250 kPa (1000 times the fill), C1 at the threshold, its Hessian k cof cof^T. With it seed 26 keeps J above 0.061,
  never inverts, and its largest particle speed is lower than without (8.3 against 11.1 cm/s).
  The calibration is unchanged: table edge two thirds 39.31 deg, cup 3.04 cm, single-pinch hang 0.28 %. A threshold of
  0.2 stiffened the cup to 2.85 cm, and 25 kPa still let the palm crush the fill to 0.2 %. Under an extreme 3 kg load
  on a 2 cm radius (23 kPa, far beyond a hand) the barrier settles with a residual speed of 1.8 cm/s at 12 iterations.
  It replaces the process's one VBD tetrahedron energy, so all soft volumes of a scene must declare the same barrier.
  `G1_COMPRESSION_BARRIER=0` keeps the native energy for A/B tests.
- **Display colour** (`asset.json` `display.colour_gain` 1.24, `rendering/soft_volume_splats.py`). The scan's
  baked colours render the cushion darker than it is in the eai room. In the calibrated fixed camera of the real demo,
  the cushion reads 1.14 (third1) and 1.06 (third2) times the duvet's white squares; the sim read 0.89 and now
  reads 1.09, with the same hue.
- **Display chunks and dent** (`soft_volume_splats.py`). The splats move as 2 cm rigid chunks (4 cm before: a fit
  residual of 14 mm; opaque splats stood up to 3.4 mm inside the INSPIRE pinky). A chunk whose opaque splats would
  enter one of the robot's visible meshes is moved out of it along the face it crosses least (ChunkDent, 1 mm
  clearance). The scan's puffs, seam flange and fibres stand up to 1.5-2.8 cm outside the contact skin, so a hand
  resting on the skin would otherwise show inside them. 1.5 cm chunks (3060 fields) ran OVRTX out of memory on the
  shared GPU.

### Barrier against the INSPIRE pinch (2026-11-11, task b4)

The expert's pinch of the tied edge (thumb under, four 10 N fingers over it) crushed a column of seam cells (1.25-5 cm3,
x about -0.06 m, y 0.14-0.17 m in the asset frame) under the middle finger through zero volume: at simulation
precision (`tasks/b4.py` `_watch_tets`, the recording's float16 offsets cannot tell) J -0.15 to -0.55 in 200-370
frames of the carry, with the barrier at 250 kPa and at 2.5 MPa (smokes 20261111_031900, 041251-041305). The barrier
is a quadratic energy, not a wall: crushing a 1.25 cm3 cell to zero takes about 0.016 J at 2.5 MPa, what a 10 N finger
does over 1.5 mm. At **25 MPa** four runs had no turnover (J at least 0.008) and no hand point inside the tetrahedra
(20261111_042647-042653); 100 MPa blew one run up (J -20, the cushion dropped; 043417). Above J 0.1 nothing changes:
the cup test reads 3.04 cm at 250 kPa, 2.5 and 25 MPa. Lighter grips (fingers 0.3 or 0.35 instead of 0.2) did not
reduce the turnover (20261111_035622-035721).

**Current value (2026-11-11 evening, superseding the 25 MPa above and the 10 MPa from J 0.15 of the afternoon):
20 MPa from J 0.2** (`compression_barrier.py`, asset `physics.json`). At 10 MPa from J 0.15 (cup 2.94 cm) 20 of 34
episodes of production r6 still turned 1-10 seam cells over during the carry (the cushion hanging from the pinch and
swinging in the turn and the walk; J -0.004 to -0.087 in 2-55 frames, within 3-3.5 cm of the right thumb's distal link
or the middle finger's intermediate link; no hand point inside the tetrahedra at any frame, `b4_hand_penetration.py`
on r6 6005: the fill itself, not the hand). On the same seeds (task b4 smokes of 2026-11-11, `_K9*`, `_K10*`):

| Barrier | Turned over | Lowest J | Cup (owner 4 cm) | Table edge |
| --- | --- | --- | --- | --- |
| J 0.15, 10 MPa | 3 of 3 | -0.086 | 2.94 cm | 39.32 deg |
| J 0.25, 10 MPa | 0 of 3 | 0.084 | 2.66 cm | 39.32 deg |
| J 0.15, 20 MPa | 2 of 9 | -0.51 (one frame) | 2.95 cm | |
| J 0.15, 40 MPa | 3 of 4 blew up (nonfinite, J -12..-121) | | 2.95 cm | |
| **J 0.2, 20 MPa** | **0 of 4** (two of them the seeds that turned over at J 0.15) | **0.089** | **2.81 cm** | **39.32 deg** |

J 0.2 at 20 MPa is the smallest change to the owner's cup calibration without turnover (13 runs at 20 MPa, none blew up).
`G1_COMPRESSION_BARRIER_AB='<J0>,<Pa>'` runs other constants in one process for such A/B tests (never in production).

## Coupling and speed (2026-11-11, task b4)

The owner's rule is real time (5 ms of wall time per 5 ms step, soft bodies included). Measured alone on the RTX 5090
(`evaluation/runners/task_data/b4/tools/physics_bench.py`, the b4 scene, the cushion awake): 8 coupled 0.625 ms substeps cost 23.1 ms;
the rigid partition alone 3.6 ms. What the cushion needs keeps it above real time:

- **Material.** 0.625 ms VBD steps and 12 iterations. Fewer iterations leave the fill unconverged: the table-edge test
  (owner 34 deg; 41 deg with 12) reads 47 deg with 10, 54 deg and still moving with 8, and swings on at 0.1-0.9 m/s
  after 4 s with 3-6 at any cover bending; the rest thickness drops from 4.93 cm (12) to 4.44 (4) and 3.78 cm (2); a
  stiffer fill restores the thickness only by making the cup test twice as stiff. One 5 ms VBD step sags it to half.
- **Hand contact.** The proxy exchange every 0.625 ms. With MuJoCo and the exchange at 2.5 ms and the VBD at 4 x 0.625
  ms inside (`SoftVolumeSolver` `soft_substeps`, 12.7 ms per step) and at 1.25 ms, the cushion slipped out of the
  closed hand at the stand-up in 9 of 9 smokes; the cup test was unchanged (static), and a 5 ms exchange let the cup
  jump off.
- **One-way coupling** (as the clothes task's garments, `soft_volume_coupling` one_way: 3.6 ms + 0.07 ms per VBD
  iteration and substep) put the fingers into the cushion: 300-4,200 hand mesh points inside the tetrahedra from the
  close to the release with the real demos' 0.5 grip; with the finger stall (`engine/home_soft/hand_feedback.py`) the
  fingers stopped on the cushion's top at 0.9-0.97 and still went in at the close.

Kept: the proxy coupling at 8 x 0.625 ms, proxies for the robot's bodies only (`soft_volume_proxy_bodies`; 20.0 ms
per step). Task b4's physics profile records the same.

## Limitations

- Bending is an effective cover term fitted to the table-edge test at the task's 10 VBD iterations on the coarse
  mesh (36.7 deg for 34); compression is about 25 % stiffer than the cup test (owner: need not be that soft).
  Pretension and tufting are not modelled as such.
- The coarse mesh's seams are about 8 mm thicker per side in contact than they look (SEAM_MIN_M).
- The fill is one uniform elastic material. The tufting's stitched dimples are approximated by the smooth profile;
  the stiffening of compressed fill only by the compression barrier above 90 % compression.
- Poisson ratio, viscosity and friction are not measured.
- No v2 particle reset or recording yet, and no deformed-splat rendering. Robot cameras see the coloured
  tetrahedral surface.
