# onigiri_nestaeric_001

A legacy rigid rice-ball asset (`object:project:onigiri_nestaeric_001`). The microwave task now uses the
[original Drive wrapped rice roll](../rice_roll_drive_001/README.md), selected on 2026-10-29; this asset remains for
historical references.

## Attribution

"Onigiri" by Nestaeric (https://sketchfab.com/3d-models/onigiri-6b52802c8b174df2a09f1775a7c69f89),
licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Modified: one of the three
rice balls kept with its seaweed, the board removed, rescaled to 9 cm wide, converted from glTF to USD,
and given a collider and mass. Downloaded from the Objaverse 1.0 copy
(`allenai/objaverse`, `glbs/000-016/6b52802c8b174df2a09f1775a7c69f89.glb`); the file is kept unchanged
in `assets/bundles/sketchfab/onigiri_nestaeric/`.

## Files

- `onigiri_nestaeric_001.usda`: the runtime asset (`newton_usd`). Rigid body, 0.11 kg (estimate),
  one convex hull collider (`purpose = guide`, invisible), physics material.
- `visual/onigiri_visual.usdc` and `visual/textures/`: 546,878 triangles of modelled rice grains and
  seaweed, UsdPreviewSurface specular workflow (roughness = 1 - the source glossiness).
- `build_usd.py`: rebuilds everything from the source GLB (checks its SHA-256).

```bash
PYTHONPATH=src .venv_sim/bin/python -I assets/objects/project/onigiri_nestaeric_001/build_usd.py
```

Frame: origin at the bottom centre, Z up, the triangle faces along y, 9.0 x 4.1 x 7.8 cm.

## Limits

The real task's rice ball is a cling-film-wrapped capsule; the user chose this photoreal triangular
onigiri as the available stand-in (2026-10-25). Mass and friction are not measured; grasping is not
validated.
