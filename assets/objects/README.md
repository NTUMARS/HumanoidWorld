# Object assets

See [the asset catalog](../README.md) for inspection and
annotation conventions. Existing operator commands remain unchanged.

## Grasp prop set 001

[Four 50 mm-class blocks, tennis ball, table tennis ball, and an open square
storage box](project/grasp_props_001/README.md) are registered as seven
project-authored objects. Their USD/GLB visuals and standalone MuJoCo proxies
are available for scene composition; no project scene or robot grasp has been
validated for this set.

## Mini plush lion 001

The [palm-sized plush lion](project/mini_plush_lion_001/README.md) is a
project-authored, textured Blender asset with GLB/USD visuals and standalone
MuJoCo and USD rigid proxies. It is catalogued for one-handed grasp trials;
robot grasp and soft-body behavior have not been validated.

## Household props 002

The [household asset guide](project/household_props_002/README.md) lists the
flexible hollow cup and bottle, **rigid PP tray**, fixed table and bookshelf,
and the articulated book, lidded box, drawer cabinet, sliding door and switch.
Each registered asset stays in its own `objects/project/<name>/` or
`articulated/project/<name>/` folder. The tray's `newton_usd` has one 0.30 kg
rigid body and 13 colliders; its former deformable asset files were removed.

The [home soft props](project/home_soft_props_001/README.md) are 11 separate
flexible variants of earlier catalog props. They do not change the older rigid
source IDs. The complete object inventory and loading examples are in the
[top-level asset catalog](../README.md#complete-catalog-and-physical-types).

## Sunlight IKEA order 001

The [29-SKU Sunlight IKEA collection](project/ikea_sunlight_001/README.md)
records order rows, article numbers, per-SKU file locations, low-poly triangle
counts, Blender and OVRTX renders, source dimensions/materials,
mass/friction assumptions and four full-visual-mesh deformable plush grasp
results. The remaining order items are single rigid
bodies, including textiles and plants as requested.
