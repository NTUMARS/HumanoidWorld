# Chip barrel (scan of the real object)

`object:project:chip_barrel_scan_001` is the owner's 2026-11-01 choice for task b6: the real chip barrel, scanned
with a handheld scanner (Drive `interactive_assets/1101_chip_barrel.zip`). It replaces
[`chips_can_tape_rigid_001`](../chips_can_tape_rigid_001/README.md) in b6. That one is YCB `001_chips_can` geometry
in a tape wrap, 83.6 mm across, about a centimetre wider than the real barrel. The real robot holds this barrel in
one hand (owner's teleoperation video, `real_task/b6_garbage/garbage.mov`).

The unchanged archive and its 38 files are kept under `assets/bundles/user/chip_barrel_scan_20261101/`, and
`provenance.json` records their hashes. The converter builds the asset explicitly:

```bash
PYTHONPATH=src .venv_sim/bin/python assets/objects/project/chip_barrel_scan_001/build_usd.py
```

## Representation

- **Frame.** The scan is room-scale. The converter levels it on the table around the barrel (the plane fit tilt is
  in `build_report.json`), fits the barrel's axis to its wall and puts the origin at the bottom centre, +Z up.
- **Visual shape (2026-11-02, owner review of the b6 videos: the barrel looked bent and a band near its bottom was
  see-through).** The scan's band centres drifted 6 mm over the height and the low wall was 2-4 mm thinner than
  above; the band from 2 to 9 cm (hidden by the table in the scan) kept 30-118 splats with empty sectors. The builder
  (`shape_visual`) moves each 1 cm band onto the straight axis (centres now within 0.5 mm), scales the wall below
  23.5 cm to the straight wall's radius (the rolled rim, its top 2 cm, keeps its flare), and fills the 1.5-9.5 cm bands
  to the wall's density with copies of the 10-18 cm wall's splats turned about the axis (5,919 splats: 5,273 scanned,
  646 copied). The copied splats are texture standing in for the unseen wall, not measured. Collider, mass and frame
  unchanged; recorded episodes only need rendering again.
- **Visual.** The 5,273 splats of the barrel above the table, as a `ParticleField3DGaussianSplat` (degree-0 radiance,
  the project's splat display): within each 1 cm band's radius plus 3 mm, from 6 mm up, and in the lowest 3 cm only
  those under 6 mm (2026-11-02; before, 5,564 within the rim's radius plus 6 mm at every height: the table's
  light-brown splats round the base and the large ones blurred into it rendered as a fuzzy ring round the bottom and
  an orange fringe on the wall in the b6 reviews). The collider and the mass are unchanged.
- **Collider (2026-11-14; 66.8 mm from 2026-11-07).** One straight convex 48-gon cylinder, 66 mm across (the owner's choice after the real
  b6 grasps were replayed on 68.4 and 67 mm barrels; the scanned wall's circle fit is 68.4 mm), from the base to the top. The real barrel is straight; only its top
  5 mm lip is wider (82 mm), and the lip is left out. A first straight version used 72.8 mm, the
  median of the per-band 90th percentile radii, which sits in the splats' outer scatter. Before, one convex hull over all bands' radii made a cone
  from the base to the rim, 77.2 mm across where the hand holds the barrel (11 cm up). The barrel is 0.256 m tall and
  open at the top.
- **Physics.** 202 g: the real robot's barrel is fixed at 202 g. The split between wall and bottom is not
  measured: 3 to 1 puts the centre of mass 96 mm up, and the barrel tips at 19.2 deg. Friction is 0.5, not
  measured. The contact gap is 5 mm; it widens contact detection only, with no force before the surfaces
  touch.

`build_report.json` owns every measured number, the source hashes and the checks.
