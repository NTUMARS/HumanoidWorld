# Compact deformable props for home_001

The five assets in this directory provide flexible versions of the tabletop
props placed in `home_001`. Each `surface.npz` is the Newton cloth-shell collision
surface; each `visual.usda` displays the same triangles. No rigid proxy is
created for these scene instances. The four wooden blocks and pedal bin keep
their original rigid or articulated behavior.

| Surface | Triangles |
| --- | ---: |
| Tennis ball and table-tennis ball | 1,996 each |
| Storage box | 380 |
| Household ceramic tumbler | 256 |
| Household green water bottle | 448 |

The ball surfaces and the storage box come
from the existing project meshes. Their material values are nominal estimates, not
measured calibration. USD previews reuse their source image textures. UV coordinates are
projected from the original meshes onto the compact surface, so fine texture
details can be approximate.
The household tumbler and green bottle reuse the current procedural silhouettes,
dimensions and visual colors. Their connected shells replace only those two
rigid household props in `home_001`; the shared procedural source is still used
by other scenes. Both are below 500 triangles and have no image texture in the
original source.

To rebuild, keep the sibling `g1_kitchen` checkout and run:

```bash
.venv_sim/bin/python assets/objects/project/home_soft_props_001/build_soft_assets.py
.venv_sim/bin/python assets/objects/project/home_soft_props_001/apply_textures.py
```

To rebuild only the project-authored household cup and green bottle without
the sibling kitchen checkout, pass `--household-only` to `build_soft_assets.py`.

Runtime uses only files inside `Humanoid_benchmark`. `home_collection` uses the
coupled MJWarp/VBD solver and rejects missing particle meshes. OVRTX's offline
editor shows the low-resolution rest shapes. Actual grasp and long-run
stability for the ten placed flexible props require separate validation.
