# Wire basket with wood handle

Registered as `object:project:wire_basket_wood_handle_001`, prepared from the
owner's `basket.STL`, `basket.STEP` and reference photograph on 2026-11-04.
The unchanged sources and all generated payloads live in
[`assets/bundles/user/wire_basket_wood_handle_001/`](../../../bundles/user/wire_basket_wood_handle_001/).
The manifest pins all three local source files by SHA-256. The two prepared
runtime USD layers are licensed under CC BY 4.0.

## Geometry and appearance

- Overall dimensions: **278 × 255 × 311 mm**; basket body: **255 × 255 × 185 mm**.
- Runtime coordinates: metres, Z up, basket grid centered at X=Y=0, bottom at Z=0.
  The handle arch lies in XZ and its band width is along Y. The original small
  handle asymmetry is retained: X bounds are -138.5 to +139.5 mm.
- The STL already contains metre-scale coordinates. The STEP declares
  millimetres; it is retained for editing and is not scaled into the STL again.
- Both closed source solids and all **12,994 triangles** are retained in the
  visual. White coated wire and pale wood use photo-guided `UsdPreviewSurface`
  materials. Wood grain and photographic texture are not reconstructed.
- `basket_visual.usdc` is display-only; `basket.glb` is a portable visual.
  `basket_newton.usdc` references the visual and adds the rigid-body physics.

## Physics and limits

The basket and upright handle form **one free rigid body**. There is no hinge
or deformable wood model. Estimated mass is **0.669620 kg**, calculated from
the source watertight volumes using assumed densities of 7,850 kg/m³ for wire
and 650 kg/m³ for wood. Center of mass and full inertia follow those same
volumes, rather than a bounding box. Sliding friction is assumed to be 0.6;
none of these material parameters has been measured on the physical basket.

There are **183 local convex mesh colliders**: 80 side-wire sections, 20 floor
wires, 64 rim sectors and 19 handle sections. Each is derived by clipping the
source mesh and taking a local hull. This preserves the basket cavity, the
bottom grating and the handle opening. Local hulls bridge small concavities,
rod intersections and handle bolt holes; contact is an approximation.
Small objects can fall through the real grid openings.

Use the existing shared prop loader in a task-owned layout:

```yaml
- name: basket
  asset_id: object:project:wire_basket_wood_handle_001
  loader: rigid_usd
  collision_approximation: authored
  position_m: [0.0, 0.0, 0.0]  # Task-owned placement; set for its support surface.
  rotation_deg: [0.0, 0.0, 0.0]
```

The [A20 basket-transfer evaluation](../../../../evaluation/tasks/g1/a20.yaml)
uses this asset with the registered G1. Its installer downloads and checks both
runtime USD layers.

## Rebuild and verification

From the repository root, with the pinned simulation environment:

```bash
PXR_WORK_THREAD_LIMIT=1 .venv_sim/bin/python infra/assets/prepare_wire_basket.py
.venv_sim/bin/python assets/catalog.py --check --id object:project:wire_basket_wood_handle_001
PXR_WORK_THREAD_LIMIT=1 PYTHONPATH=src .venv_sim/bin/python -m pytest -q -s tests/framework/test_wire_basket_asset.py
```

The explicit offline builder verifies source hashes, reads settings from this
asset's manifest and writes the two USD layers, GLB and `build_report.json`.
Task startup does not generate geometry. The report records source/output
hashes, partition counts, mass, center of mass and full inertia.

Validation on 2026-11-04: **2 CPU tests passed**. They check the shared
`rigid_usd` import (one body, six velocity DOFs, 183 convex shapes), authored
mass/inertia/friction, all source vertices plus 4,000 sampled surface points,
and free insertion/grating/handle openings. An isolated 3-second native
Newton-to-MuJoCo CPU check dropped the basket from 20 mm: it settled upright,
a 50 mm sphere stayed on the grating, and a 6 mm sphere passed through a hole.
Final basket bottom was approximately -0.010 mm and final velocity norm
was 0.00145. These checks qualify only this isolated CPU asset setup.

The visually reviewed software preview and its generation script are in
`debug/outputs/wire_basket_asset_20261104_1716/`. They render the actual USD
visual and authored colliders without a Gaussian scene or GPU.
