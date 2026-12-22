# Pedal bin (USD)

## Open the asset

Extract the complete archive, then open `trash_bin.usda`, or import `asset/pedal_bin.usdc`. Keep `asset/textures/`
beside the USDC file. No B3 scene or original absolute paths are needed.

- Current look: no stickers, dark metallic body, brushed silver pedal, flat mirror-polished silver lid interior; the
  moulded EKO mark is kept.
- Metres, Z up, front is -Y; origin at the bin bottom. Body bounds about 334 x 280 x 617 mm, excluding the pedal
  overhang.
- `trash_bin.usda` has default prim `/World` with the model at `/World/PedalBin`; the standalone USDC has default prim
  `/PedalBin`.
- No lights, background or cameras. Mirror reflections need lighting and a reflective environment from the receiving
  scene.

## Joints and linkage

| Part | Pivot (m) | Positive axis | Range |
| --- | --- | --- | --- |
| Pedal | `(0, -0.100, 0.035)` | +X, depression | 0-20 deg |
| Lid | `(0, 0.137, 0.603)` | -X, opening | 0-85 deg |

`lid_open_deg = 4.25 * pedal_down_deg`, within the ranges above. Pivots and shape come from the source STEP; the STEP
assembly pose is illustrative only and not used as a travel limit. The pedal's zero pose is levelled on the foot
contact surface and is not measured.

The USD contains revolute joints, mass and collision descriptions. **Exact coupling, mouse interaction and soft closing
are not executed by the USD file.** `bin_dynamics.py` is the original Newton controller for integration; the original
B3 viewer is not included, so mouse dragging does not work out of the box.

The controller needs Newton 1.5.1, warp-lang 1.16.0, usd-core 26.8 and NumPy, and reads `asset/kinematics.json`,
`asset/picking.npz` and `interaction_parameters.json`. Pass it a USD stage containing `/World/PedalBin` (e.g.
`trash_bin.usda`).

To integrate: on press, `pick(origin, direction)` and `start_drag(hit)` to grab the pedal; keep calling
`set_drag_target(angle_in_radians)` with a 0-20 degree target; on release call `stop_drag()`; advance every frame with
`advance(elapsed_seconds)`. The renderer writes `matrix('pedal')` and `matrix('lid')` to the **local transforms** of
these nodes, without adding the pivot offset again:

```text
/World/PedalBin/Assembly/PedalPivot
/World/PedalBin/Assembly/LidPivot
```

If the application changes the parent path through a USD reference, use the composed paths.

Default soft-close time is 3 s. Mass, spring and damping are unmeasured, tunable reference values in
`interaction_parameters.json`. The body collides as a static triangle mesh and moving parts as convex hulls; the
display mesh keeps the CAD surfaces.

## Files

- `trash_bin.usda`: standalone entry.
- `asset/pedal_bin.usdc`, `asset/textures/`: geometry, joints, materials and required textures.
- `asset/kinematics.json`, `asset/picking.npz`: pivots, inertia and pedal picking data.
- `bin_dynamics.py`, `interaction_parameters.json`: Newton linkage controller and reference parameters.
- `asset/material_settings.json`, `asset/usd_report.json`: material and USD metadata.
- `manifest.json`: the package's file list.

Original photos, videos, renders, Blender/CAD sources and the B3 room are not included. The textures the model uses are
included.
