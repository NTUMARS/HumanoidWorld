# Sitting plush dog scan (Drive 1101_dog_sit)

Source: team Drive `Humanoid_benchmark/interactive_assets/1101_dog_sit.zip` (81,228,156 bytes, SHA-256
`c750acce599008f8923ac966dcad9120e629d18fabd98b47d80c5ca7117951e4`), downloaded 2026-11-02 and unzipped unchanged
into `scan_20261101/`. It is a Gaussian-splat build of a room: 3DGS LOD0
`point_cloud.ply` (626,337 splats, SH degree 0), LOD1 `point_cloud_1.ply`, and a coarse room mesh. The plush golden
retriever hangs upside down by its tail from a clip hanger, about 1 m above the floor.

## Segmented dog (`segmented_20261102/`)

| File | Content |
| --- | --- |
| `dog_sit_gaussians.ply` | 43,798 splats: a bitwise subset of LOD0 in the scan frame (metres, Z up), same PLY layout |
| `source_indices.npy` | int32 LOD0 indices of those splats |
| `segmentation.json` | source hash, counts, bounding box and the exact rules below |
| `preview_*.png` | CPU orthographic splat renders from `splat_preview.py` |

The format matches the `yellow_furry_dog_plush_001` package (`original_gaussians.ply` +
`source_indices.npy`). Hanging bounding box: 34.6 x 20.8 x 48.6 cm (x, y, z).

`segment_dog_sit.py` rules, in order:

1. Box around the dog, below the hanger clip (z < -0.114 m); the hanger, cord and jaw tips lie above.
2. In the band where the metal clip grips the tail (-0.165 < z < -0.114 m), drop dark (luminance < 0.3) or grey
   (chroma < 0.10 or relative chroma < 0.15) splats; the fur is saturated beige.
3. Opaque splats (alpha > 0.3) linked within 8 mm form connected components; the largest one is the body
   (18,015 splats; the next largest has 12).
4. Every other candidate is kept when it lies inside the body's convex hull (interior and folds) or within 2 cm of
   the body (translucent fur). Only 2 splats in the box below the clip are dropped as floaters.

`preview_hanging_removed_red.png` shows the removed splats in red: hanger, cord, clip jaws and one floater.

Reproduce (CPU only):

```bash
cd assets/bundles/user/dog_sit_plush_001/segmented_20261102
../../../../../.venv_sim/bin/python -I segment_dog_sit.py \
  ../scan_20261101/output/ply-result/point_cloud/iteration_100/point_cloud.ply .
../../../../../.venv_sim/bin/python -I splat_preview.py . dog_sit_gaussians.ply preview_upright.png --res 0.0008 --flip
```

## Sitting preview in the eai room

`evaluation/runners/eai_dog_sit_preview.py` places the segmented splats sitting on the `eai_room_fridge_001` floor at
(-3.0, -2.85) and renders front, side and floor-level views with the splat profile
(`debug/outputs/eai_dog_sit_preview_20261102_125952/`). The clip pulled the hanging tail straight along the spine,
where it blocks the rump, so the pose moves every splat rigidly:

1. Tail bent 65 degrees about scan Y at its base (pivot `[-0.006, -0.507, -0.238]`, smooth over scan z -0.248 to
   -0.222) so it lies on the floor behind.
2. Flipped head-up and pitched -27 degrees about Y. The folded hind legs are lowest; front paw pads and rump are
   both about 1.5 cm above them (the stretched bottom of the hanging scan).
3. Sunk 2 cm (lowest opaque splat at z = -0.02) so pads (-5.0 mm), rump (-4.1 mm) and tail (-11 mm) meet the
   measured visible floor (-5 to -8 mm, `docs/3dgs_assets_pipeline/01_floor.md`); the floor hides the bulge.

Sitting height 33.9 cm, COM 15.5 cm, COM 18 mm inside the support polygon. A pitch of -50 degrees without the
tail bend (first run `eai_dog_sit_preview_20261102_123137/`) stood on the paws with the rump 6.7 cm up. No contact
shadow: splat lighting is baked, as for the robot and other props. Visual placement only; no physics.

## Limits

- The splats stay in the scan frame and hanging pose, stretched by gravity. `preview_upright.png` only rotates the
  view 180 degrees about X; no resting pose, scale check or physics body has been made.
- A thin metal ring of the clip (1-2 mm) remains around the tail 3-5 cm below the tip: its splats take on the fur
  colour and shape, so colour and anisotropy rules cannot separate them. About 1 cm of tail tip inside the jaws is
  removed with the clip.
- LOD1 and the scan mesh are not segmented. The previews are not OVRTX renders.
