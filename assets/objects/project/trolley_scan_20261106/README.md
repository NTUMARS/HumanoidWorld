# Scanned flatbed trolley (wheels locked)

Asset ID: `object:project:trolley_scan_20261106`. Default prim: `/Trolley`.

## Source and coordinates

The original `1106_trolley.zip` and all 41 extracted source files remain unchanged in
`assets/bundles/user/trolley_scan_20261106/`. `provenance.json` records archive and file SHA-256 hashes.
The object is isolated from the laboratory background. The converter fits the ground plane and footprint;
`build_config.json` records the scan-to-asset transform. Units are metres and kilograms; +Z is up,
the origin is the floor under the footprint centre, and +X is the long side. The trolley handle is at -X.
Scale is from the scanner's SLAM and has not been checked with a ruler.

## Physics

One dynamic rigid body with 19 collision primitives: platform, open U-handle, label panel, caster forks and four cylinder tyres. All four wheels are fixed to the frame, as requested; there are no internal wheel or swivel joints and no world anchor.

- Total mass: **5.0 kg, an unmeasured placeholder**. Box contents are unknown; trolley is assumed unloaded.
- Contact friction: static 1.0, dynamic 0.8, restitution 0.
- Contact coefficients, mass distribution, centre of mass and inertia are engineering estimates, not real-world calibration.
- In the trolley, the above contact values apply to tyres; the platform/handle material uses static 0.55 and dynamic 0.45.
- Parameters are explicit in `build_config.json`. With wheels locked, bearing-friction/damping parameters are inactive.

## Appearance and rebuild

The original Gaussian-splat colours are preserved. Visuals use `ParticleField3DGaussianSplat`, as the project's
other scan assets do, and need an OVRTX-capable renderer. Collisions use separate invisible analytical geometry.
Near-floor flat splats are filtered to reduce source-carpet fragments. Occluded surfaces are not reconstructed as measured geometry.

From the repository root:

```bash
PYTHONPATH=.:src .venv_sim/bin/python infra/assets/build_scan_assets.py \
  assets/objects/project/trolley_scan_20261106/build_config.json
```

Rebuild after changing physical parameters, then repeat validation. Output is `trolley_scan_20261106.usdc`.
The source archive is never modified. This task asset and its source point cloud are delivered through the HF commit pinned in `assets/box_to_trolley_distribution.json`.

## Validation and use

`validation.json` records Newton 1.5.1 / MuJoCo 3.11.0 CPU probes at 5 ms: drop/rest, contact-friction response,
finite state under a larger horizontal force, and a paper box settling on the trolley platform.
These are asset checks, not robot grasp/navigation or real-world parameter qualification.
Front/back previews are `preview_front.png` and `preview_back.png`; `build_report.json` records the payload hash.

A future task can add the asset through the existing scene compiler:

```yaml
add_instances:
  - name: trolley
    asset_id: object:project:trolley_scan_20261106
    loader: rigid_usd
    position_m: [0.0, 0.0, 0.0]
    rotation_deg: [0.0, 0.0, 0.0]
```

Place the origin at the chosen support height. The trolley platform is about 0.165 m above its floor origin.
Existing scenes and tasks were not changed by this import.

Small deck slots and ribs use a solid platform collision approximation. Dark tyre splats retain source reconstruction noise.

## Cross-computer task transfer (2026-11-09)

Restore this asset, previews and the original point cloud used by the builder with:

```bash
.venv_sim/bin/python infra/assets/install_scene_assets.py \
  --manifest assets/box_to_trolley_distribution.json --scene eai_room_fridge_001
```

The full original archive and other extracted scan outputs remain on the source workstation;
`source_provenance` preserves their checksums. The two point clouds needed for rebuilding are in the task delivery.
