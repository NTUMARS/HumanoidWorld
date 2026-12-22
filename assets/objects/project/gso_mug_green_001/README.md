# Green stoneware mug (GSO scan)

`object:project:gso_mug_green_001` is a rigid mug built from the Google Scanned Objects photo scan `Cole_Hardware_Mug_Classic_Blue`
([Gazebo Fuel](https://fuel.gazebosim.org/1.0/GoogleResearch/models/Cole_Hardware_Mug_Classic_Blue)). The GSO model is named "Classic Blue", but the glaze is teal-green. It is a wide mug: 128 mm across, 94 mm tall.

The original archive is kept unchanged in `source/` (recorded in `source/provenance.json`). The shared converter is
`infra/assets/build_gso_mug.py`; rebuild with:

```bash
.venv_sim/bin/python assets/objects/project/gso_mug_green_001/build_usd.py
```

## Frame and geometry (measured on the scan)

The mesh is levelled on its foot (plane fit of the vertices in the lowest 1.5 mm; that plane was tilted
0.60 deg). It is re-centred on the body axis, from circle fits of the wall with
the handle's sector left out. The origin is the centre of the body's bottom and +Z is the mug axis. After levelling,
the fitted wall axis still leans 1.5 deg (scan and fit noise; the foot
plane is what the mug stands on).

| | |
| --- | --- |
| Height | 94.4 mm |
| Body diameter (max) | 127.6 mm |
| Rim diameter | 126.6 mm |
| Base (foot ring) diameter | 74.1 mm |
| Handle reach from the axis | 103.6 mm, towards 5 deg in the asset frame |

## Representation

- **Visual.** The scanned mesh (8716 triangles) with its UVs and the scanned colour texture,
  resized from 4096 to 2048 px (`textures/albedo.jpg`). UsdPreviewSurface: roughness 0.3 (glaze), metallic 0.
- **Collision.** Two invisible convex hulls, contact gap 5 mm, margin 0:
  - the body: a 32-gon prism circumscribed about the wall's measured radius profile, handle excluded;
  - the handle: the hull of the handle's vertices. It fills the handle's opening.
- **Physics.** 0.35 kg, an estimate for a mug of this type (not weighed). The centre of mass is
  (6.6, 0.6, 44.9) mm and the inertia (principal values and axes in
  `build_report.json`) both assume a uniform shell over the scanned surface. Static tip angle
  40 deg. Friction 0.5 static and dynamic (glazed ceramic on wood, estimate),
  restitution 0.

## Validation (2026-11-24)

- `python assets/catalog.py --check --id object:project:gso_mug_green_001`: all files present.
- Settle test on the serving tray (Newton SolverMuJoCo on the GPU with Newton contacts, 5 ms with 2 substeps; tray on
  a flat box at 1.03 m). Loaded with `collision_approximation: authored` and dropped 6 cm onto the tray base, the mug
  stays upright (0.05 deg) and settles 0.03 mm into the base, with no drift. As triangle meshes (the loader's default),
  the same drop sank it 13-21 mm into the base, so load it with `collision_approximation: authored`.
- OVRTX stills in the scanned room: `evaluation/runners/task_data/tray_carry/assets_check_103739/ (and assets_check_102533/)`.

## Limitations

- Mass and friction are estimates. Replace `MASS_KG` and `FRICTION` in `build_usd.py` with measurements.
- The body collider is solid, so nothing can enter the mug. Fingers cannot pass through the handle.
- The scanned texture carries a little baked shading from the capture rig.

## Attribution

Cole_Hardware_Mug_Classic_Blue by Google LLC (Google Scanned Objects, Gazebo Fuel GoogleResearch), CC BY 4.0. Modified: levelled, re-centred, texture resized to 2048 px, collision hulls and physics properties added. Copyright 2020 Google LLC. License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
