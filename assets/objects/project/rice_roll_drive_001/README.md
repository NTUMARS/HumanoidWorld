# Wrapped rice roll (Drive original)

> The following notes document the original import. For the cleaned files
> in the G1 release, see [the release scope](../../../../THIRD_PARTY_NOTICES.md#scope-of-the-cleaned-asset-release).
> Retain all original component notices.

`object:project:rice_roll_drive_001` retains the owner's original Drive soft-volume source. New b1
(legacy task `b13`) now selects the [approved flat-base rigid variant](../rice_roll_drive_rigid_001/README.md),
which references this original visual without changing its geometry or textures.
The original source package is
`rice_roll_Newton_minimal_package_10.31x6.04x5.71cm.zip`, downloaded 2026-10-29. The unchanged archive and all 16 original
files are retained under `assets/bundles/user/rice_roll_001/`; `provenance.json` records their SHA-256 and sizes.
CC BY 4.0. Preserve the package's TextureCan CC0 component notice.

## Representation

- Original native Newton volume: 1,215 particles, 5,376 tetrahedra, no pinned particles or rigid collision proxy.
- Original visual: 7,351 vertices (including UV seams), 14,080 triangles, original normals/UVs and five PBR textures.
- Source frame: metres, Z-up, bottom centre, local Z along the 10.31 cm length; width 6.04 cm, thickness 5.71 cm.
- Original assumptions: density 750 kg/m3, mass about 0.193791 kg, Young's modulus 120 kPa, Poisson ratio 0.4,
  damping 120 Pa s, contact friction 0.5. These are not measurements of the real food or film.

The registered `soft_volume` loader reads the original NPZ and JSON through the shared scene compiler and couples
VBD particles with the existing MuJoCo rigid partition. Static table/floor contacts stay enabled; the free volume
never uses the glued sofa's sleep path. Source package Python is retained as provenance, not imported at runtime.
The current project stays on Newton 1.5.1; the package was authored for 1.6.0.

The asset's only offline converter creates a visual-only USD from `visual.npz`:

```bash
.venv_sim/bin/python assets/objects/project/rice_roll_drive_001/build_usd.py
```

No robot or room is generated. USD vertices, topology, normals and UVs match the original arrays exactly;
tetrahedral rest-skin error is below 2e-8 m. The portable UsdPreviewSurface material uses four source textures;
its base and clearcoat share a normal. The separate coat-normal texture remains unchanged in the original package
but is not shaded independently. `build_report.json` owns the exact conversion checks and dependency hashes.

## Task preview and limits

The legacy task configuration owns placement and the -105 degree open microwave door. The rice roll lies on the
75 cm desk with its original dimensions. Load that complete layout independently:

```bash
bash whole_body_controller/run.sh sim --task household_collection --hand inspire \
  --evaluation-task b13 --no-online-evaluation --check
```

Remove `--check` to open the simulation. A static preview uses the same task layout, with no physics stepping:

```bash
PXR_WORK_THREAD_LIMIT=1 PYTHONPATH=src:whole_body_controller:evaluation/runners .venv_sim/bin/python \
  evaluation/runners/eai_microwave_layout_stills.py --views photo rice_ball --output evaluation/runners/task_data/microwave_rice_ball/<run>
```

Asset loading, a support probe or a preview is not grasp/insertion success. No autonomous b1 expert or complete
success checker exists. v2 particle recording/reset and deformed-volume dataset export remain pending.


## Simplification candidate (CPU only)

This source asset remains unchanged. A historical unselected candidate under
`evaluation/runners/task_data/microwave_rice_ball/20261029_drive_rice_roll/simplification/` retains source lattice nodes and uses
Newton's native alternating-five-tet grid topology: **200 particles / 560 tetrahedra**, versus 1,215 / 5,376.
The original visual geometry, normals, UVs and textures are unchanged; its affine skin is rebound to the coarse cage.
Sampled physical-surface deviation reaches 2.10 mm, and volume is 3.76% lower. Density is normalized to preserve
the source's unmeasured nominal mass. In an isolated CPU support comparison (10 warm-up + 50 measured steps,
2.5 ms, 12 VBD iterations), step time drops from 115.57 to 70.46 ms. Both remain finite with no inverted tets;
the coarse candidate responds more stiffly. These are CPU asset results, not whole-scene GPU or grasp qualification.
Exact geometry, binding and timing records: `comparison.json` and `cpu_support_comparison.json` in that folder.

## Rigid preview candidate

The owner's initial rounded rigid-body preview is under
`evaluation/runners/task_data/microwave_rice_ball/20261029_1541_rigid_preview/`; it is not selected by the task.
`evaluation/runners/eai_rice_roll_rigid_preview.py` references the original visual USD unchanged and derives one closed
convex collider from the original volume: 577 hull vertices, 1,150 triangles, one free rigid body, no particles or
tetrahedra. Nominal mass (0.193791 kg) and friction (0.5) are inherited source assumptions; inertia assumes a
uniform solid hull. The explicit Newton hull-vertex setting preserves this geometry in MuJoCo.

The complete task scene was prepared on the CPU through the shared compiler with a preview-only `adapter_usd`.
The illustration reuses the original static appearance after checking the candidate's world mesh and camera:
maximum world difference 0.135 micrometres and projection difference below 1e-10 pixels. The blue overlay is the
actual candidate collider, with hidden edges intentionally visible; this is not a new GPU render or grasp evidence.
`candidate.json`, `projection.json` and `cpu_support_probe_10s/support_probe.json` record geometry, provenance and
isolated drop/support results. The CPU probe remains finite, supports the weight and preserves the rigid shape,
but does not pass the strict settling check:
after 10 simulated seconds the body still rocks at 2.63 mm/s COM speed and 0.106 rad/s angular speed. This first
test omitted the runtime's `enable_multiccd` option and used an infinite plane; its stability result is superseded
by the corrected box-support comparisons below. It is not evidence of the actual task's contact behaviour.

### Flat-base simplification (2026-10-29)

`20261029_1557_flat_base/` holds the validated flat-base prototype, promoted after owner approval to the
[registered rigid variant](../rice_roll_drive_rigid_001/README.md) selected by the task. The preview builder defaults to a
50-plane bevelled envelope of the original visual mesh: **96 vertices / 188 triangles**, 83.7% fewer triangles
than the first rounded hull. The original visual USD, dimensions, nominal mass and friction are retained. One
free rigid body and one convex collider remain; no damping, pinning or motion lock is added. The existing task
orientation places a broad flat face against the desk: 26.4 x 68.5 mm, area 18.1 cm2. Under the uniform-density
assumption, its geometric minimum static tipping angle is about 25 degrees. Candidate corners and face centres
deviate outward from the original visual hull by up to 3.70 mm; this is sampled collision approximation error,
not a change to the render mesh or a global surface-error guarantee.

CPU box-support comparisons use MuJoCo contacts with the registered `enable_multiccd=true`, a 2.5 ms comparison
step and the same source mass/friction. The new candidate passes separate 10 s placement, 3 cm drop and side-push
checks (`mujoco_place/`, `mujoco_drop/`, `mujoco_push/`): finite state, persistent support and strict settling.
A 0.5 N horizontal push for 0.1 s at 20 mm above the COM tilts the rounded candidate by 41.07 degrees, versus
0.126 degrees for the flat candidate; the latter's maximum lateral COM motion is 0.286 mm and it settles again.
The corrected old results are in `20261029_1541_rigid_preview/corrected_mujoco_{place,push}/`.
One guarded GPU test with the actual Newton contact pipeline also passes (`newton_gpu_push/`, 10 simulated
seconds, same push): maximum tilt 0.044 degrees, maximum lateral COM motion 0.114 mm, persistent support and
strict settling. The measured-motion contact sheet shows the old hull rocking/rolling and the new base remaining
level. These are isolated asset checks, not robot grasp/insertion or full-scene qualification. CPU MuJoCo integration
always uses native MuJoCo contacts in this installed version; the probe now reports the actual backend and a
notice when that differs from the requested/runtime backend. The earlier `newton_push/` CPU receipt is explicitly
marked as native-MuJoCo evidence, superseded for runtime-backend validation by the separate GPU check.

```bash
PXR_WORK_THREAD_LIMIT=1 PYTHONPATH=src:whole_body_controller:evaluation/runners .venv_sim/bin/python \
  evaluation/runners/eai_rice_roll_rigid_preview.py --output evaluation/runners/task_data/microwave_rice_ball/<fresh_run>
# Add --collision-shape original-hull to reproduce the initial rounded collider.
# Use a Python with matplotlib for the engineering illustration:
python evaluation/runners/eai_rice_roll_rigid_preview.py \
  --plot --output evaluation/runners/task_data/microwave_rice_ball/<fresh_run>
PYTHONPATH=src .venv_sim/bin/python evaluation/runners/eai_rice_roll_rigid_probe.py \
  --asset evaluation/runners/task_data/microwave_rice_ball/<fresh_run>/rice_roll_rigid.usda \
  --output evaluation/runners/task_data/microwave_rice_ball/<fresh_run>/mujoco_push --duration-s 10 \
  --contact-backend mujoco --drop-gap-m 0 --push-force-n .5 --push-duration-s .1
```
