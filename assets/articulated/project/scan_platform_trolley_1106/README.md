# Metric trolley scan, 1106

Registered asset: `articulated:project:scan_platform_trolley_1106`.
`trolley.usdc` is a self-contained USD with the cropped native Gaussian fields
and passive articulated collision model. `trolley_cutout.ply` retains the source
17-property Gaussian format after rigid alignment. Units are metres, Z is up,
and +X points from the handle along the deck toward the front wheels.

The source is `assets/objects/project/1106_trolley.zip`, SHA-256
`d7a770e26f9ef63aab014e2eb7258bb8656c9b98d97aa3c48a84b31795795035`.
Of 752,963 source Gaussians, 88,382 remain. Selection indices and body assignments
are in `source_selection.npz`. Scale is exactly 1: position and covariance
orientation receive only the proper rigid transform in `scan_fit.json`;
radiance, opacity and covariance scales are preserved. No wheel or other visual
surface has been fabricated to fill missing scan data.

The movable scan fields explicitly set `primvars:doNotCastShadows = false`.
This lets the trolley cast native shadows on itself and the scanned floor under
the registered room lights. Radiance remains captured appearance rather than
a relightable PBR material. A same-pose off/on comparison is retained at
`evaluation/runners/task_data/trolley_push/20261107_shadow_higherfeet/shadow_comparison.jpg`.
Room lights, floor geometry and the shared RTPT rendering profile are unchanged.

The fitted deck is approximately 600.9 x 402.7 mm. The top handle centre is
(-0.30943, 0.00070, 0.78753) m. Its measured tube radius is about 9.4 mm
(median cross-section residual 1.7 mm), rounded to 10 mm for the collision
model. The measured backwards handle lean is retained. Horizontal grasp points
are Y +/-0.09 m about the handle centre, leaving room before the curved ends.

The underside, especially the front wheels, has few captured returns. Wheel
radius 40 mm, width 28 mm, centre locations and caster trail are estimates.
The 6 kg mass, tyre friction 0.7, rolling friction and damping are inherited
assumptions, not measurements. The nine-body model has a free frame, four passive
wheel rolls, two front caster swivels and two fixed rear forks; no drives or
world attachment. Collision pieces are invisible guide geometry and do not
replace the captured appearance. Exact fit values and limitations belong to
`scan_fit.json` and `asset.json`.

The scan's steel contact now uses a 1 ms numerical reference time constant and
0.99 impedance, retaining zero shape margins. This conditions the simultaneous
two-hand constraints; it is not measured material compliance. The task's
`trolley_scan_contact` profile keeps the native 5 ms clock and uses 64 solver
substeps with collision refresh every two substeps (156.25 microseconds).
The previous photograph asset and its numerical parameters remain intact.

Rebuild offline from the original archive:

```bash
PXR_WORK_THREAD_LIMIT=1 PYTHONPATH=src .venv_sim/bin/python infra/assets/prepare_scanned_trolley.py
```

Source-preservation and CPU articulated-import checks are in
`tests/framework/test_scanned_trolley.py`. Four native renderer views were
inspected in `evaluation/runners/task_data/trolley_push/20261107_scan_cutout/scan_preview.jpg`.
Motion evidence and current qualification limits are maintained in
[the A10 task specification](../../../../evaluation/tasks/g1/a10.yaml).

The shadow/higher-step bimanual demonstration `20261107_scan_71` has passed agent
review: overview video (not bundled).
It travels 1.003711 m, stops and leaves unrelated props exactly still. The original
USD matches the recorded source byte for byte; native floor shadows are visible.
The owner has delegated review and requested 120 randomized qualified trajectories;
their separate recording/qualification status is in the task report.

The earlier bimanual scan demonstration `20261107_scan_64a` remains the baseline:
overview video (not bundled).
It travels 0.973138 m with unrelated props unmoved. Full agent video and geometry
review is complete; owner approval and expert-dataset qualification are pending.
The source USD used by that recording is preserved beside its evidence. The
later native-shadow flag changes display only; its arrays and physics remain
unchanged. This asset remains a
scan-cutout candidate with the source-coverage and physical-estimation limits above.
