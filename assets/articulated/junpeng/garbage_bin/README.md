# Pedal-operated garbage bin

> The following notes document the original import. For the cleaned files
> in the G1 release, see [the release scope](../../../../THIRD_PARTY_NOTICES.md#scope-of-the-cleaned-asset-release).
> Retain all original component notices.

Standalone asset ID: `articulated:junpeng:garbage_bin`.

The four STL meshes are byte-identical to the source meshes in
`g1_kitchen/assets/bundles/g1_kitchen_001/assets/`. The MJCF retains the
original hinge axes, pedal-body mass and inertia, lid spring and damping. The
pedal collision proxy is shallower than the source box: its 20 mm height and
7.5 mm upward offset preserve the foot-contact top while clearing the floor
through the 30-degree hinge limit. The original 35 mm box extended through a
level floor near 27 degrees even though the visual mesh cleared it. The
fixed-start A4 comparison (`debug/reports/a4_roa_pedal_collision_thin_five_trials_2026-10-01.md` in the tag `archive/home-scenes-20261028`)
records the geometry correction and its limits. The model uses
the later `g1_kitchen` mechanism: a fixed base, pedal range 0–30 degrees, lid
range 0–100 degrees, and a 100/30 joint equality. No pedal or lid motor is
present. The visual USD was extracted from the already imported Junpeng kitchen
visual and reset to the bin's local origin.
The extracted kitchen USD had an incorrect cover transform at the hinge's
zero angle. The build step reads the MJCF link transforms for the cover
and pedal, so the default viewer pose is closed and agrees with simulation.
The B4 revision adds `garbage_main_bottom_collision_box` to the fixed body.
Its top is at the measured visible inner base, z=0.02 m in bin coordinates;
the 2 mm inset from the four wall proxies avoids overlap. The steel body is
black powder-coated (`CoatedBlack`, set by the build step; the source body was silver).
The physical model and visual file hashes are pinned in `asset.json`.

| File | Purpose |
| --- | --- |
| `physics/garbage_bin.xml` | MuJoCo/Newton articulated model and contact proxies |
| `meshes/` | Original body, pedal and lid STL meshes |
| `visual/garbage_bin.usda` | Standalone Z-up visual hierarchy |
| `check_mechanism.py` | Check bottom support, pedal force and lid return |

Run from the repository root:

```bash
PYTHONPATH=src .venv_sim/bin/python assets/articulated/junpeng/garbage_bin/check_mechanism.py
```

With the pinned local environments, a 20 N downward force on `pedal_box` for
1.2 s opened the lid to about 100 degrees in both MuJoCo and Newton's CPU
MuJoCo solver. After 2 s without force it returned to within 0.01 degree of
closed; the fixed base did not move. This verifies the isolated mechanism.
The check also verifies an inside probe settles on the named bottom collider
while an outside probe falls past it, pedal-box clearance above a level floor
at full travel, its original inertial properties, and that the visual lid is flat over the opening at 0 degrees
and that simulated travel remains within 1 degree of the 100-degree limit
(the solvers use soft contact and joint-limit constraints).
Scene clearance around a fully opened
lid is the scene author's responsibility.

To use this asset in a supported scene, register the same asset ID as
an articulated instance and set its position and rotation in that scene's
configuration; the Newton importer must retain equality constraints and must
not collapse the pedal and lid joints.

The user-supplied bin is licensed under CC BY 4.0. The isolated test follows the documented MuJoCo joint
equality and applied-force APIs; it does not use a direct lid-position command.
