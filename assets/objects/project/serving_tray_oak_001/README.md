# Oak serving tray (project-built)

`object:project:serving_tray_oak_001` is a rigid oak serving tray for task `tray_carry`. Low side walls run between
two tall end boards, and each end board carries a flat lip on top (lip-grasp spec, 2026-11-24; end boards and lips raised twice the same day after the sim grasp checks, to 0.156 m; a 0.028 m lip for a thumb pinch was tried and dropped). The robot's hand goes
under a lip with the palm against the end board, so the lip rests on top of the hand. The geometry is procedural
(`build_usd.py`, numpy/trimesh only). The surface uses the Poly Haven CC0 scanned `white_oak_veneer` PBR maps.
Rebuild with:

```bash
.venv_sim/bin/python assets/objects/project/serving_tray_oak_001/build_usd.py
```

## Geometry (design values, exact; origin at the bottom centre, +Z up, X the long axis)

| Part | Value |
| --- | --- |
| Body footprint | 0.40 m (X) x 0.28 m (Y), vertical corners rounded 0.015 m (visual only) |
| Base plate | z 0.000-0.010 |
| Side walls (+-Y) | 0.012 m thick, top z 0.055 |
| End boards (+-X) | outer faces at x = +-0.200, 0.014 m thick, full width, top z 0.156 (visual: the top edge rounded 6 mm and falling 10 mm from the centre towards both corners, so the ends read as handles; the collider is a full box to 0.156) |
| Lips (on the end boards) | z 0.140-0.156 (0.016 m thick), x +-0.200 to +-0.270 (stick out 0.070 m), 0.130 m wide (centred), outer corners rounded 0.025 m, edges eased 3 mm |
| Inner space | 0.372 x 0.256 m, 0.045 m deep at the side walls |
| Overall | 0.54 x 0.28 x 0.156 m |

Nothing exists below z 0.140 at |x| > 0.200; the build checks this (`visual_lowest_z_outside_end_boards_m` in
`build_report.json`).

## Representation

- **Visual.** One mesh per board, the way a joined tray is built: the base plate between the end boards, the side
  walls on the base, full-height end boards, and the lips on the end boards. Joints overlap where they are hidden.
  Edges are eased 1.5 mm. The grain runs along X on the base and side walls and along Y on the end boards and lips,
  and wraps round each board's edges.
- **Material.** One UsdPreviewSurface reads three maps. The diffuse map gets a warm lacquer tint (0.94/0.89/0.82). The
  OpenGL normal map uses the repository's restrained decode. The roughness map is remapped from a mean of 0.73 to
  about 0.42 (satin lacquer). The textures are copied into `textures/`; source URLs and hashes are in
  `assets/materials/polyhaven/home_001/manifest.json`.
- **Collision.** Seven invisible boxes, each a convex-hull mesh with outward-wound faces: base, two side walls, two end
  boards (full boxes to z 0.156) and two lips. Contact gap 5 mm, margin 0. Load the tray with `collision_approximation:
  authored` (see Validation).
- **Physics.** 0.70 kg (estimate), uniform density over the boxes: centre of mass z 0.053 m, inertia in
  `build_report.json`. Friction 0.5 static and dynamic (lacquered wood, estimate), restitution 0.

## Validation (2026-11-24)

- `python assets/catalog.py --check --id object:project:serving_tray_oak_001`: all files present.
- Settle test with both mugs on the production contact path (Newton SolverMuJoCo on the GPU with Newton contacts,
  5 ms with 2 substeps), on a flat static box with its top at 1.03 m. (With `use_mujoco_cpu=True` the solver ignores
  Newton contacts and runs MuJoCo-C's own collision detection, so CPU runs do not test this path.)
  - Convex hulls (`collision_approximation: authored`), tray dropped 3 cm and mugs 6 cm: the tray settles level
    (0.0005 deg, 0.07 mm into the box). The mugs stay upright (0.05 deg), 0.03 mm into the base, with no drift.
  - Triangle meshes (the loader's default): a 5 mm drop settles cleanly. With the 3/6 cm drops the mugs sank 13-21 mm
    into the 10 mm base and the tray tilted 3 deg. Do not rely on the triangle-mesh import.
- OVRTX stills in `eai_room_fridge_001` (project splat profile): `evaluation/runners/task_data/tray_carry/assets_check_111643/` (final 0.156 m boards; earlier heights: assets_check_103739/, 104139/, 105017/). The settle numbers above were re-run on the final 0.156 m boards with the white and yellow mugs on the side counter (0.8174 m): same result.

## Limitations

- Procedural: this is not a scan of a real tray.
- 0.70 kg is lighter than solid oak of this volume (about 2 kg). Friction is not measured.
- The colliders are square boxes: up to 4 mm beyond the visual at the body's outer corners and up to 7 mm at the lips'
  outer corners.

## Attribution

Textures: [white_oak_veneer](https://polyhaven.com/a/white_oak_veneer), Poly Haven, CC0 ("Powered by Poly Haven").
