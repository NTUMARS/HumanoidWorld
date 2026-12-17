# Gaussian splat scenes for the G1 benchmark

Real-capture 3D Gaussian splat (3DGS) rooms rendered by OVRTX, with our G1 and
simulation assets as meshes. Prototype tooling lives in `evaluation/runners/`;
production code only sees registered scenes through `gaussian_floor_v1`.
The full trial history up to 2026-10-14 is archived in
gaussian_scenes_history_2026-10-14.md (not bundled).

## 1. Decisions

| Question | Decision |
| --- | --- |
| Visual realism | Real captures as Gaussian splats; CG material tuning gave no step change. |
| Renderer | OVRTX renders the USD `ParticleField3DGaussianSplat` natively, sharing camera and occlusion with meshes. |
| Splats vs meshes | Splats are the static room only. The robot and every object it touches are simulation assets. |
| Physics | Splats have none. A registered scene adds a separate collision USD (a floor slab today). |
| Scene size | Room scale. Halls and whole buildings are hard to work with. |
| Camera height | Judge quality at the G1 head camera, about 1.25 m (robot is 1.35 m tall). |
| Acceptance | Real capture, sharp at eye height in 4–6 directions, ceiling present, licence allows commercial use. Reject otherwise. |

## 2. Scene library

Use the cleaned EAI room scan in the matching asset snapshot.
The [installation guide](../evaluation/G1_PAIR.md) identifies the exact revision.
The room was occupied during capture. The release removes selected screen,
workstation and door details. Report any remaining identifiers to the
maintainers. See the [release scope](../THIRD_PARTY_NOTICES.md).
Archived captures are outside this release.

| Scenes | Source and licence | Notes |
| --- | --- | --- |
| LAB (`lab_home_001`, `_props_001`, `_fridge_001`) | Our scan | Hidden from the scene index 2026-10-15 (configs kept); G1 walk passed; interactive fridge |
| EAI room (`eai_room_001`, formerly `b3_room_001`) | Our scan, 2026-10-13 | Registered; G1 walk passed; walls and furniture collide (scan-derived boxes); open-plan room with beds, sofas, desks, pantry. Use the cleaned release snapshot |
| NuRec Livingroom (`nurec_livingroom_001`) | NVIDIA PhysicalAI-Robotics-NuRec, CC BY 4.0 | Registered; G1 walk passed; collision mesh included |
| NuRec Andoria, Babyboom, Wormhole | NVIDIA NuRec, CC BY 4.0 | Native USDZ with collision mesh; Babyboom/Wormhole are nearly empty |
| Modlinek Villa rooms 01–09 | SuperSplat, Andrii Shramko, CC BY 4.0 | Hotel rooms with mini fridges, tables, fruit, cups |
| Modlinek bathrooms 01, 04, 05, 07, 09 | Same | Too narrow for G1 walking |
| Bellevue house | SuperSplat, Paolo Tosolini, CC BY 4.0 | Whole house; ceiling slightly soft |
| Trieste council chamber | Same author | Very sharp; large non-domestic hall |

NuRec's dataset card also says "For Release on NVIDIA Platforms Only"; confirm
before public or commercial redistribution.
CC BY-NC, CG (InteriorGS) and unlicensed SuperSplat
scenes are excluded from the accepted benchmark scene library.

## 3. Tools (`evaluation/runners/`)

| Script | Purpose |
| --- | --- |
| `gs_splat_to_usd.py` | 3DGS PLY or `.splat` to USD; floor to z=0, optional crop, pruning, SH truncation |
| `gs_nurec_to_usd.py` | Legacy SAGE-3D NuRec USDZ to native USD (current NuRec files need no conversion) |
| `gs_walk_scene_setup.py` | Register a scene for the walk probe: move payload into a git-ignored bundle, author a floor slab, find a clear lane, write asset and scene config |
| `gs_lab_walk.py`, `gs_lab_walk_render.py` | Real G1/SONIC clear-lane walk on the floor slab; OVRTX video of the recorded poses |
| `gs_lab_fridge.py`, `gs_lab_fridge_probe.py`, `gs_gaussian_partition.py` | Split scanned splats into an articulated object; door and shelf fixture test |
| `gs_room_coverage_probe.py` | Six-direction views with a magenta sky to expose holes |
| `render_gs_first_frame.py`, `render_gs_episode.py` | Still frames and episode replay over a splat room |
| `gs_lab_collision_floor.py`, `gs_lab_props.py`, `gs_lab_light_probe.py`, `gs_grade_usd.py` | LAB floor, props, light probe, brightness grade |
| `gs_scan_collision.py` | One horizontal floor slab sized to the spawn room plus wall/furniture boxes, from a capture mesh or (`--splats`) the opaque Gaussian centres; optional halfspace floor layer |
| `gs_align_scan_floor.py` | Move floor splats onto the flat collider per 10 cm cell (original payload kept) |
| `gs_floor_check.py` | Render check: height of the visible splat floor relative to the collider |
| `gs_collision_view.py` | Collision drawn over the splats (`--floor-only` for the floor) |

SuperSplat downloads: read `contentUrl` from `https://superspl.at/s?id=<hash>`, then
convert the LOD0 chunks with `npm exec --package=@playcanvas/splat-transform@2.7.1`.
Use only scenes whose page shows a licence and a Download button.

## 4. Run a registered scene

```bash
export PYTHONPATH=src:whole_body_controller:whole_body_controller/external_dependencies/unitree_sdk2_python
export CYCLONEDDS_HOME="$PWD/whole_body_controller/runtime/cyclonedds"
RUN=debug/outputs/gs_walk_<scene>_$(date +%Y%m%d_%H%M%S)   # EDIT scene
.venv_sim/bin/python evaluation/runners/gs_lab_walk.py --scene <scene> --output $RUN/physics --port 15576
.venv_sim/bin/python evaluation/runners/gs_lab_walk_render.py $RUN/physics $RUN/render \
  --mode RealTimePathTracing --samples-per-pixel 16 --cpu-transform-reads
```

Run one SONIC trial at a time. The probe refuses to start while another SONIC
controller (including the real robot on `enp4s0`) runs in the same network namespace.
Do not run GPU-heavy jobs while the real robot is being controlled from this machine.

To register another scene (payload is moved, not copied):

```bash
PYTHONPATH=src .venv_sim/bin/python evaluation/runners/gs_walk_scene_setup.py --id <scene_id> \
  --visual <splats.usdz> --centre <x> <y> --source "<source>" --license "<licence>"
```

Walk results (stand 3 s, walk 6 s at 0.3 m/s, stop 3 s; Newton 1.5.1, 5 ms):

| Scene | Distance | Max tilt | Max foot penetration | Result |
| --- | --- | --- | --- | --- |
| `lab_home_001` | 1.17 m | 5.5° | 3.4 mm walking | Pass |
| `nurec_livingroom_001` | 1.17 m | 5.5° | 8.6 mm | Pass |
| `b3_room_001` (now `eai_room_001`), floor slab only | 1.09 m | 6.0° | 8.3 mm | Pass (old Inspire hand) |
| `eai_room_001` with scan collision, 2026-10-15 intermediate builds | 1.08-1.16 m | 5.2-6.0° | 8.1-8.6 mm | Hand gate fail only (official Inspire hand under concurrent edits) |
| `eai_room_001` current build (z = 0 slab, 2386 boxes, aligned visual floor) | 1.10 m | 5.2° | 8.3 mm | Pass (hand flexor 0.005 rad) |

## 5. Floor and collision for a scanned room

See the 3DGS assets pipeline (not bundled).

## 6. Interactive refrigerator (`eai_room_fridge_001`)

The eai fridge is `articulated:project:eai_panasonic_refrigerator_001`, the team's
Panasonic model with project hinges, CAD handles, measured freezer height and the real
door's hinge law: 3.1.1 The eai fridge (not bundled).
The earlier scan-split fridges (`lab_scan_refrigerator_001` with scene `lab_home_fridge_001`,
and `eai_scan_refrigerator_001`) were deleted on 2026-10-18. No robot hand has opened it yet.

## 7. Known limits

- Most scenes have only a flat floor slab; walls and furniture are visual only, so the walk probe
  uses a cleared straight lane. `eai_room_001` has scan-derived collision (3DGS assets pipeline (not bundled)).
- SuperSplat conversions put the floor near z=0 automatically; check each scene before placing
  a robot. These scans are Z-up but slightly tilted: fit the floor plane on `mesh/mesh_raw.ply`
  and pass it as `--up`/`--floor-origin` (B3: 0.52°), then use `--mesh` for the lane search.
- `pxr` here does not know the 3DGS schema and ignores the field's `xformOp`; read the op
  directly (`gs_walk_scene_setup.field_transform`).
- NuRec ceilings and dark glossy surfaces are semi-transparent; real-time PT (RTPT, 16 spp)
  denoising hides most of it. Ceiling backing layers from NVIDIA's collision mesh were tried and
  rejected: in level views they show the uneven mesh as a crumpled ceiling.
- `gs_floater_mask.py` hides faint, isolated splats (opacity < 0.3, 8-NN gap > 0.15 m) as a
  separate layer. It removed 0.03 % of a Modlinek room and 1.5–4.3 % of NuRec scenes with no
  visible loss; the visual gain is small. Do not use it to repair glossy walls.
- Fridge: scanned handle has no collider, no door seal force, a silver strip shows at the hinge
  when open. One OVRTX still once omitted a particle layer; re-render if a layer is missing.
- LAB scale is nominal; scan floor near the fridge is about 2.3 cm above the collider.

## 8. Rendering stills and videos (all agents)

Render every offline OVRTX still or video of a splat scene with
`src/humanoid_newton/rendering/splat_render.py`. Do not set OVRTX render settings by hand. A video
renders without frame-to-frame shimmer only if all of these hold:

| Setting | Why |
| --- | --- |
| `RealTimePathTracing`, `omni:rtx:rtpt:spp` 16 | RTPT ignores `omni:rtx:pt:samplesPerPixel`; at its default samples each frame's noise differs |
| DLSS frame generation and PT DLSS off | Particle fields artifact with generated frames |
| One renderer step per recorded frame, CPU transform reads | Several steps per animated frame do not converge (LAB walk) |
| 16 leading frames that repeat frame 0, rendered and dropped | Warm-up for the temporal denoiser. Re-rendering one time code does not work: the renderer gets no scene update |

The default simulation environment pairs OVRTX 0.5.1.385782 with OVStage 0.2.1.385922 for Gaussian rooms
on A100. OVRTX 0.4.1 can show meshes while omitting the splat background on this GPU. Check the room in the
head and chest images after upgrading. See the [release setup instructions](../README.md)
and [NVIDIA's versioned changelog](https://github.com/NVIDIA-Omniverse/ovrtx/blob/v0.5.1/CHANGELOG.md).

```python
from humanoid_newton.rendering.splat_render import (apply_splat_render_profile, frame_sequence,
                                                    render_frames, render_still)
sequence = frame_sequence(frame_count)        # author time code c with recorded frame sequence[c]
apply_splat_render_profile(stage, products)   # RenderProduct paths; stage timeCodesPerSecond 1
for images in render_frames(stage_path, products, frame_count, log_path): ...
images = render_still(stage_path, products, log_path, steps=32)   # static stage
```

`evaluation/runners/render_gs_first_frame.add_product` applies the profile to every RTPT product. It
also accepts the old invalid mode name `'Real-Time Path-Tracing'`.

Static-region frame-to-frame MAE (0–255):
- LAB walk: 2.03 (unconverged PathTracing) → 0.09 (report (not bundled)).
- eai sofa, against RTPT at default samples with 8 steps per frame:
  - default settings: 0.39;
  - profile without warm-up: 0.32 (first frames up to 1.2);
  - full profile: 0.16, never above 0.25 (report (not bundled)).

`render_gs_episode.render_sequence` and `gs_lab_walk_render.py` predate the module. Port them when
you next change them.

Animated splats (deforming cloth, soft bodies), verified on the eai garment render (2026-10-19,
`debug/outputs/eai_splat_flicker_test_all`):
- Move splats with time-sampled transforms, not per-frame `positions`/`orientations`/`scales` arrays. OVRTX
  reloads a ParticleField whenever its arrays change (`Gaussian prim loaded` in the log) and shows it again only
  after more than one renderer step, so under this profile a field animated by its arrays vanishes while it moves
  (garment: absent from 120 of 172 frames; two steps per frame still 71 of 172). Static ParticleField children of
  animated `Xform`s render every frame (172 of 172): `eai_route_walk_render.add_cloth_splats` splits the garment
  into rigid chunks, one per coarse physics vertex, that follow the vertex and turn with its one-ring.
  *(Updated 2026-10-20: each chunk now takes the rigid transform that best fits its splats to the package binding;
  2026-10-23: two display corrections are on by default, the hand dent and the top anchoring, see
  the clothes report (not bundled);
  2026-10-24: both hands press both garments, offline and in `eai_robot_camera_live.py`; until then only the right
  hand pressed, and the live renderer pressed only the green garment.)*
- A chunk's time-sampled transform may also scale along one axis (the hand dent presses a chunk along its vertex
  normal), as long as the scale stays above 0: OVRTX renders the pressed ParticleField without holes or popping.
  At scale 0 (a singular transform) OVRTX does not draw the chunk at all. *(Corrected 2026-10-23: the earlier note
  here, from `eai_clothes_pick_fine_104801`, took fully flattened chunks to render; they were missing, and as the
  dent faded them in and out they showed the hand through the garment and flickered. The dent now never goes below
  scale 0.1, see the clothes report (not bundled).)*
- Give every layer or reference that carries time samples the stage's `timeCodesPerSecond` (1). USD scales their
  samples by the ratio, so a new layer's default 24 squeezes the animation into the first frames.
- Author a sample on every time code; OVRTX showed nothing between sparse samples.

Glass and clear plastic (`OmniGlass` meshes) need `primvars:enableFastRefractionShadow = 1` on the
geometry. Under this profile, shadow rays otherwise stop at refractive geometry, so everything behind or
below the glass renders black. eai fridge: the lower shelf went from 0.013 to 0.81 of its no-glass
brightness (report (not bundled)). This is a per-mesh primvar, not a
render setting.

Glass holding a refractive liquid (2026-11-06, H2 pour-water,
evidence (not bundled)):
- RTPT stops a path after 3 specular/transmission bounces. A camera ray through a solid (not thin-walled) glass holding
  refractive water crosses about six interfaces, so at the default the water and the far wall render black.
  `splat_render.apply_transmission_budget` raises both RTPT bounce limits to 8 on the render products. It is an opt-in
  part of the shared profile for stages with nested refractive volumes; every other setting stays as above.
  Static-region frame-to-frame MAE on 0-255 stayed at the profile's level: room 0.029 to 0.026, wall 0.132 to 0.122, the
  filled glass 0.097 to 0.164.
- A thin-walled single glass sheet stays within the default budget but looks milky. A clear tint, a thin-walled rim
  and a thin-walled base do not change that.
- Over the splats, glass and liquid meshes also need `primvars:doNotCastShadows = 1`. Their mesh shadows on the
  Gaussian-splat table stay opaque even with `enableFastRefractionShadow`, which darkens the glass interior and makes
  the glass look smoked.
- Keep the glass body off the tabletop plane: a glass base coplanar with the table rendered as a striped black disc.

Robots and props in a scanned room (2026-11-01, Ceramic Studio, chosen
variant V2 (not bundled)):
- Splats keep their captured lighting: scene lights do not brighten them, but they receive mesh shadows from
  scene lights natively and cast none by default
  ([official particle-field guide](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/particle-fields.html)).
  Ceramic Studio, 2026-11-02: the window key alone puts the robot's shadow on the scanned tabletop, table frame
  and floor, with no extra prim or render pass
  (with/without robot shadows (not bundled)).
- An LDR light probe clips window sunlight, so its dome light alone lights meshes evenly from every side.
- Two optional scene-config fields fix this, both authored by `author_scene_lighting` after the physics model is built:
  - `shadow_catcher` `{bounds_xy_m, z_m}` is a display-only floor quad with `primvars:isMatteObject`. OVRTX's
    matte pass is on by default (no render setting) and composites the shadows the quad receives against the
    dome light image, not the splats behind the quad (`omni:rtx:post:matteobject:enabled` documentation).
    - Scanned floor Gaussians below the quad are replaced by the light probe: white snow and smears away from
      the probe position (evidence (not bundled)).
      Native shadow reception makes the quad unnecessary; Ceramic Studio dropped it on 2026-11-02. A denser
      Gaussian backing under the floor does not help and blurred the planks.
    - Cover the whole room floor: a partial catcher shows straight seams where shadows stop.
    - Use it only in OVRTX scenes, because other renderers draw the quad as plain grey.
  - `distant_lights` `[{name, direction, intensity, angle_deg, color_rgb}]` adds a normalized sun-like key along
    the world `direction`, giving the lit side and directional shadows the probe lost.
- The splats' own lighting is unchanged.

Splats that cast shadows (2026-11-12, task b4's cushion; evidence
`evaluation/runners/task_data/b4/20261111_real_vs_sim/proxy_test/`):
- A particle field casts no shadow by default. `primvars:doNotCastShadows = false` on the
  `ParticleField3DGaussianSplat` prim (the "Casts Shadows" checkbox of the official guide) makes it cast on other
  splats, on meshes and on itself. `rendering/soft_volume_splats.py` authors it for a soft volume whose asset asks
  for it (`display.cast_shadows`): the cushion then darkens the bed under its near edge to 0.67 of the unshadowed
  luminance; without it the cushion looked like a flat picture laid on the bed.
- Shadows between splats are blobby (the official guide says so). The carb setting
  `/rtx/raytracing/gaussian/selfShadowDistance` (`omni:rtx:raytracing:gaussian:selfShadowDistance` on the
  RenderProduct) is how far from a splat its shadow rays ignore other splats: small values mottle the casting
  object's own surface, large ones lose its contact shadow. The profile sets 40
  (`splat_render.GAUSSIAN_SELF_SHADOW_DISTANCE`, with the measured trade-off); renders without casting splats do not
  change with it. A deformed splat object whose upward surface casts shadows speckles where it is pressed (its tilted
  display chunks shadow each other; b4's cushion under a finger, 2026-11-13): let only its lower half cast
  (`display.cast_shadows: {below_frac: 0.5}`), which keeps the contact shadow. The whole flicker fix (self-shadow,
  dent side flips, render clusters): soft-body flicker (not bundled).
- Shadowed splats need fill light. Under ceiling fixtures alone, the side of a carried object that no fixture
  reaches renders black. A uniform dome fills it but also lights from below the floor, which a desk then blocks on
  the wall above it (a dark cloud). A task's `layout.lighting` may set `dome_lower`: the dome's lower hemisphere as
  a share of its upper one (`rendering/scene_lighting.dome_gradient_texture`; b4 uses 0.3 with dome 235 and the
  fixtures at 0.3, which keeps its meshes within 5 % of their brightness under the fixtures alone).
- A mesh inside the splat shell is no substitute for casting splats: the renderer shades a splat black inside or
  under a mesh, single-sided meshes block too, and a scan's visible splats do not stay outside a smooth inner
  surface (28 % of the cushion's opaque splats lie inside its particle surface). A sheet at the mid-surface, a dish,
  a rim band and a visible body each left black specks, flat patches or no visible shadow
  (`proxy_test/shadow_proxy_experiments.patch`).
- Where the splats are missing the camera sees the dome: flat grey under a uniform dome, black without one, two
  levels under a graded one. `episode_render` records per frame the grey share (`raw_gray_fraction`) and the exactly
  flat share (`raw_flat_fraction`) of the raw render; `evaluation/runners/task_data/b6/tools/splat_check.py` rejects on either.

Mesh materials under OVRTX (eai microwave, 2026-10-25, report (not bundled)):
- `UsdUVTexture` `scale`/`bias` showed no effect; bake the result into the texture.
- A new `GeomSubset` over a mesh that already has `materialBind` subsets broke them; rebind the existing subset.
- With about 6 GB of GPU memory free, later views of one process lost the splat background; render one view per
  process then.
- Native textured PBR can be opted into through the existing
  `assets.usd_materials.textured_material(..., mdl_parameters={...})` helper.
  It preserves the default PreviewSurface fallback and adds renderer-owned
  OmniPBR diffuse/roughness/normal shading without copying MDL files. OpenGL
  normal maps use raw data with `flip_tangent_v=false`; roughness-map influence
  must be explicitly enabled. The refined Ceramic Studio oak uses this path,
  board-specific anisotropic UVs and shading-only edge rounding; all physics
  geometry remains unchanged (evidence (not bundled)).
