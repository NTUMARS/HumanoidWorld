# EAI pedal bin

Asset ID: `articulated:project:eai_pedal_bin_001`. The pedal bin of the EAI lab (EKO, black coated steel body,
brushed silver pedal, mirror steel lid interior), modelled by the team from its STEP
(`assets/bundles/user/eai_pedal_bin_001/teammate_package_20261018`, unchanged; see its README). Outer size
334 x 280 x 617 mm, pedal 0–20°, lid 0–85°, lid angle = 4.25 x pedal angle.

| File | Purpose |
| --- | --- |
| `physics/eai_pedal_bin.xml` | MJCF articulation: body (fixed unless a layout floats it), pedal and lid hinges, 4.25 equality linkage, box colliders |
| `visual/eai_pedal_bin.usda` | Visual wrapper built by `build_visual.py` from the package USD |
| `build_visual.py` | Rebuild the wrapper |

Project frame: the package rotated 180° about z, so the pedal points to +y; origin at the bin bottom, z up. Body,
joint and shape names follow `articulated:junpeng:garbage_bin`, so the MJCF instance loader
(`scene_objects.add_mjcf_instance`) and the b3 bindings use the same labels (`pedal_hinge`, `cover_hinge`,
`pedal_collision_box`, `garbage_main_bottom_collision_box`).

Colliders are boxes measured from the package meshes: the inner basket (x ±0.145, y ±0.095, floor 0.02 m) is
open, with a bottom box and four wall boxes up to 0.595 m; the pedal plate box (x ±0.07, y 0.115–0.165,
z 0.025–0.045 at rest); the lid plate. A hulled body mesh would fill the opening. The pedal plate is 4.5 cm
high and leaves 2.5 cm below it; the G1 foot collides only through four sole spheres, so a foot must come down
on the plate from above. Two foot blockers (2026-10-20) keep a low toe out of the base, where a walked-in press
caught it and the robot fell: the front wall footprint down to the floor (the package body is solid there), and a
box under the plate up to 1.8 cm, which a real toe cannot pass (at the 20° stop the plate top stays 4 mm above
it). They do not collide with the pedal or the lid; the press test below is unchanged (50 N opens fully). The bottom
box (2026-11-01) covers the shell's footprint up to the front base: the walls start 2 cm up and it ended 2 mm short of
them, and a can dropped into the bin slid its base edge into the slot under the back wall (b6); a separate base box
over it gave a falling can two floor contacts and threw it out.
The lid's collider starts 8 cm in front of the hinge (2026-11-01): from 0.8 cm behind it, it swung 0.76 cm past the
shell's back when open, which kept the scene wall 1.1 cm off the bin; a foot then pushed the floating bin into that
gap and the open lid jammed on the wall. The scene wall now stands 1 mm behind the bin's back, as measured.

Masses (pedal 0.12 kg, lid 0.5 kg), the 0.2 N m/rad return spring, 0.08 N m preload and 0.25 N m s/rad opening
damping are the package's uncalibrated estimates (`interaction_parameters.json`). The package's 3 s soft close
damps closing only (`bin_dynamics.py`); MJCF damping acts both ways, so it is the `soft_close` joint behaviour in
`asset.json` (2026-11-02, `engine/joint_behaviors.py`, applied before every substep by the scene's MJCF
articulation loader): 0.46 N m s/rad on the lid hinge while it closes. Released from 85 deg the lid shuts in 2.9 s
(0.63 s without it; `evaluation/runners/b6_lid_close_test.py`). In MuJoCo a 55 N downward push at the plate front opens it
fully; below about 49 N nothing moves.

Rebuild the visual wrapper after changing the package or the MJCF body frames:

```bash
.venv_sim/bin/python assets/articulated/project/eai_pedal_bin_001/build_visual.py
```

Body mass (2026-10-24): `garbage_main` carries 5.0 kg (centre of mass 0.28 m up), an estimate for an EKO 30 L
rectangular steel step bin of this size (4.5-6 kg empty), not a weighing. It matters only where a task layout
loads the bin floating (`articulated_floating`, b3); everywhere else the body stays fixed to the world. Floating,
it settles 0.2 mm at 5 ms and a horizontal push at the rim tips it at about 11 N.
