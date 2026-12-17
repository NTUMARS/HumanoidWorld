# Scanned closed cardboard box

Asset ID: `object:project:big_box_scan_20261106`. Default prim: `/BigBox`.

## Source and coordinates

The original `1106_big_box.zip` and all 41 extracted source files remain unchanged in
`assets/bundles/user/big_box_scan_20261106/`. `provenance.json` records archive and file SHA-256 hashes.
The object is isolated from the laboratory background. The converter fits the ground plane and footprint;
`build_config.json` records the scan-to-asset transform. Units are metres and kilograms; +Z is up,
the origin is the floor under the footprint centre, and +X is the long side. The trolley handle is at -X.
Scale is from the scanner's SLAM and has not been checked with a ruler.

## Physics

One closed cuboid, with a thin six-panel shell inertia estimate.

- Total mass: **1.0 kg, an unmeasured placeholder**. Box contents are unknown; trolley is assumed unloaded.
- Contact friction: static 0.6, dynamic 0.5, restitution 0.
- Contact coefficients, mass distribution, centre of mass and inertia are engineering estimates, not real-world calibration.
- Parameters are explicit in `build_config.json`.

## Appearance and rebuild

The original Gaussian-splat colours are preserved. Visuals use `ParticleField3DGaussianSplat`, as the project's
other scan assets do, and need an OVRTX-capable renderer. Collisions use separate invisible analytical geometry.
Near-floor flat splats are filtered to reduce source-carpet fragments. Occluded surfaces are not reconstructed as measured geometry.

From the repository root:

```bash
PYTHONPATH=.:src .venv_sim/bin/python infra/assets/build_scan_assets.py \
  assets/objects/project/big_box_scan_20261106/build_config.json
```

Rebuild after changing physical parameters, then repeat validation. Output is `big_box_scan_20261106.usdc`.
The source archive is never modified. This task asset and its source point cloud are delivered through the HF commit pinned in `assets/box_to_trolley_distribution.json`.

## Validation and use

`validation.json` records Newton 1.5.1 / MuJoCo 3.11.0 CPU probes at 5 ms: drop/rest, contact-friction response,
finite state under a larger horizontal force, and a paper box settling on the trolley platform.
These are asset checks, not robot grasp/navigation or real-world parameter qualification.
Front/back previews are `preview_front.png` and `preview_back.png`; `build_report.json` records the payload hash.

A future task can add the asset through the existing scene compiler:

```yaml
add_instances:
  - name: big_box
    asset_id: object:project:big_box_scan_20261106
    loader: rigid_usd
    position_m: [0.0, 0.0, 0.0]
    rotation_deg: [0.0, 0.0, 0.0]
```

Place the origin at the chosen support height. The trolley platform is about 0.165 m above its floor origin.
Existing scenes and tasks were not changed by this import.

## Visual completion

The missing bottom is synthesized by copying the observed top Gaussian splats, rotating 180 degrees about X and translating the frontmost centre 1 mm inside the existing cuboid. It is not newly scanned evidence. Original source/archive, collider, mass, inertia and friction are unchanged; serialized physics attributes were compared before and after rebuilding.

Weak +X and -Y panels were also replaced from the observed -X and +Y panels, as authorized. All six orthogonal views were inspected after rebuilding. Gaussian layer depth ordering is preserved. No source scan or physics attributes changed.

## Cross-computer task transfer (2026-11-09)

Restore this asset, previews and the original point cloud used by the builder with:

```bash
.venv_sim/bin/python infra/assets/install_scene_assets.py \
  --manifest assets/box_to_trolley_distribution.json --scene eai_room_fridge_001
```

The full original archive and other extracted scan outputs remain on the source workstation;
`source_provenance` preserves their checksums. The two point clouds needed for rebuilding are in the task delivery.

## Surface cleanup

In the factory renders the carton looked fake: dark hair-like floaters along its edges and dull, greyish side faces.
`build_config.json` `visual.surface_cleanup` (applied after the face completion, `clean_box_surface` in the builder):
- drops 2358 splats centred more than 2 mm outside the cuboid (the edge floaters);
- drops 861 black splats (sRGB luminance < 0.12) more than 1 cm behind the surface, which greyed the paper; the
  dark print (SF logo, URLs, symbols) lies on the surface and stays;
- scales each side face's paper colour (luminance > 0.30) to 0.85 x the top's kraft colour, fading to no change for
  darker print (gains in `build_report.json`).

55419 -> 52200 splats. Only the SH DC colour and the splat set change; collider, mass, inertia and the source scan are
unchanged. The rebuilt `big_box_scan_20261106.usdc` (sha256 `1d7a9fd2...`) is not yet in the HF delivery
pinned by `assets/box_to_trolley_distribution.json`; reinstalling from that manifest restores the old visual.
