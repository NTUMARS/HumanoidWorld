# Asset catalog

Original HumanoidWorld benchmark assets are licensed under [CC BY 4.0](../LICENSE-ASSETS.md).
See [source credits](../THIRD_PARTY_NOTICES.md) for third-party components.

For G1, start with [the installation guide](../evaluation/G1_PAIR.md) and
the [evaluation entry point](../evaluation/README.md). The catalog also contains
source records for development scenes outside the 22-task release. Historical
notes may describe files and validation reports that are outside this snapshot.

Gaussian rooms and complete homes (real captures, metric navigation candidates,
OVRTX with our G1 and sim assets): [GAUSSIAN_SCENES.md](GAUSSIAN_SCENES.md).

## Three responsibilities

| Layer | Files | Edit here |
| --- | --- | --- |
| Asset | `assets/index.json`, category `asset.json` | Stable IDs, source/license, visual/physics entry files |
| Scene | `configs/scenes/*.json` | Instances, placement, lighting, collision assembly |
| Task | `configs/tasks/*.yaml` and `src/humanoid_newton/tasks/<id>.py` | Independent scene layout, task flow and success checks |

`configs/index.json` registers task/scene names; it is not another asset catalog.
Active tasks use the shared `runtime/project_catalog.py` and scene compiler to resolve
these files. This does not replace every original SIMPLE asset manager.

## Actual files versus metadata

- `robots/`, `scenes/`, `objects/`, `articulated/`, `sensors/`, `models/`:
  categorized manifests, not duplicate payloads.
- `bundles/`: imported USD/MJCF, meshes, textures and source files.
- The `assets/` folder of [ntumars/HumanoidWorld](https://huggingface.co/datasets/ntumars/HumanoidWorld)
  contains the cleaned scene payloads and G1 runtime. The [release lock](../evaluation/assets/humanoidworld.lock.json)
  lists the files and their exact SHA-256 hashes.
- Some robot/model files remain under `whole_body_controller/`; HSSD remains in
  its existing cache. Do not move payloads without checking internal references.
- Index manifest paths are relative to `assets/`; manifest `files` paths are
  relative to the repository root. Resolution does not depend on terminal cwd.
- Vendor parameter/build JSON and `provenance.json` describe source data and
  hashes; they are not daily operator configuration.

## Imported assets

The [standalone pedal bin](articulated/junpeng/garbage_bin/README.md) packages
the later `g1_kitchen` 30-degree pedal / 100-degree lid linkage with a fixed base.
Its isolated MuJoCo and Newton CPU press/release checks are reproducible from
the asset directory; robot stepping in a furnished scene remains a separate check.
Tong's indoor room (`assets/bundles/tong_indoor_room/`, compiler `tong_room_v1`, task
`indoor_room_walk`) was archived on 2026-10-28; it is in the tag `archive/home-scenes-20261028`.

Preserve stable IDs, internal asset references, source metadata and license notices.

## Inspect without simulation

From the repository root:

```bash
python assets/catalog.py
python assets/catalog.py --check
python assets/catalog.py --check --id scene:project:eai_room_fridge_001
bash scripts/hb.sh check walk_to_target
```

Checks cover configuration/entry files, not full dependencies, dynamics, image
quality or redistribution rights. They do not download missing payloads.

## Optional offline metadata

Selected existing manifests now have a sibling `asset_contract.json`. It records
the original manifest digest, actual representations, coordinate evidence and
separate capability statuses. Cup/bin `annotations.json` files contain local
body reference frames and pending interaction calibration.

These optional companion files alone do not change runtime asset selection.
Current operator commands do not read them.

```bash
PYTHONPATH=src python -m humanoid_newton.cli.assets inspect --asset-id object:project:wood_cube_001
PYTHONPATH=src python -m humanoid_newton.cli.assets validate --asset-id object:project:wood_cube_001 --checks metadata
PYTHONPATH=src cache/isaaclab-probe/.venv/bin/python -m humanoid_newton.cli.assets validate --asset-id articulated:junpeng:garbage_bin --checks metadata,dependencies
```

The selected cup/bin dependency scans currently report unresolved MDL modules
and exit 3 (incomplete coverage). This is not a complete material/physics check.
See [the release checks](../TESTING.md) for G1 installation and evaluation.

## Status and authoring

`integrated_project_collection` means used by a project scene adapter, not
universal backend support or validated task success/performance.
`imported_not_framework_integrated` means catalog-only. Existing delivery,
cache and calibration statuses describe narrower scopes, not a shared pass/fail
flag. See [asset coverage](../evaluation/assets/MISSING.md).

Register new assets under the existing categories, using descriptive
`snake_case` keys and preserving external IDs. Check source, license, units,
up axis, materials, collision and articulation separately. Use one payload with multiple entry fields when assets share files.
The owner confirmed permission to publish the cleaned assets on 2026-12-15.
The [release notices](../THIRD_PARTY_NOTICES.md#scope-of-the-cleaned-asset-release)
distinguish these files from the original scans and older import records.
Keep the component notices with the assets.

The [Sunlight IKEA order collection](objects/project/ikea_sunlight_001/README.md)
contains all 29 IKEA SKUs from order rows 4–32. Four plush toys have
tetrahedral volumes whose boundaries match their Blender/USD visual meshes,
and GPU two-box grasp tests; the other 25 assets are rigid. Each SKU has its
own catalog manifest, Blender and OVRTX renders, texture, nominal dimensions
and documented mass/friction evidence.

The [household assets 002 catalog](objects/project/household_props_002/README.md)
lists the flexible cup, bottle and closed book; **rigid PP tray**; mixed rigid /
flexible lidded box; and table, drawer cabinet, sliding door, wall switch and
bookshelf, with sources, assumptions, validation boundaries and exact locations.
The cup and bottle now include textured visuals generated from hollow
tetrahedral wall meshes and separate GPU two-cuboid interaction recordings.
The storage-case handle also has a source-matched 6 mm volumetric TPU candidate
with isolated GPU fixed-end load measurements.
The closed hardcover retains a connected flexible volume and an upright
two-jaw GPU test. The PP tray has only a single rigid body with 13 box
colliders and a two-hand rim-grasp GPU lift/shake test. Its former flexible
physics files and video were removed. These local passes do not validate G1
hand control; the tray's unmeasured wall/rib dimensions are documented as
engineering assumptions.

The [mini plush lion](objects/project/mini_plush_lion_001/README.md) adds a
palm-sized textured toy with standalone rigid collision proxies for initial
one-handed grasp experiments.

The home_003 house with open garage (a static USD scene of the `home_v1` compiler) was archived with
the other home scenes on 2026-10-28: `assets/scenes/project/home_003/` in the tag
`archive/home-scenes-20261028`.

## Complete catalog and physical types

`assets/index.json` is the complete per-ID inventory (550 entries on
2026-10-02). Each entry resolves to one categorized `asset.json`, which lists
its actual payload paths and readiness. The original imported collections have
not been copied into new project folders. Counts below describe catalog IDs,
not files or verified robot interactions.

File availability is separate from registration. A 2026-10-02 entry-file audit
found all 37 project object/articulated manifests complete, while two older
`photo_home_*` project scenes lack their referenced payload file in this
checkout. These missing entry files predate the tray conversion; the
catalog does not fetch them automatically. Run `python assets/catalog.py --check`
to inspect the current state before selecting an imported ID.

| Catalog group | IDs | Location and physical meaning |
| --- | ---: | --- |
| Project objects | 31 | `objects/project/`; rigid props, selected flexible props, furniture and visual-only entries listed below |
| Project articulated assets | 6 | `articulated/project/`; one floor-washer prototype plus five household assemblies |
| Project scenes | 6 | `scenes/project/`, including `home_001`, `home_002`, `home_003` and photo/indoor scenes |
| Other imported objects | 2 | `objects/objaverse/book_001/` (visual only) and `articulated/junpeng/garbage_bin/` (rigid hinged pedal bin) |
| Robot, sensor, models and materials | 8 | `robots/`, `sensors/`, `models/`, `materials/`; supporting assets, not household props |

### Objects authored or adapted for the household tasks

The prefix for each row is `object:project:` unless the row says
`articulated:project:`. Every listed name has its own
`objects/project/<name>/asset.json` or `articulated/project/<name>/asset.json`;
shared editable sources live in the existing `grasp_props_001/` and
`household_props_002/` folders. **Rigid** means one body or fixed furniture;
**articulated rigid** means multiple rigid links and joints; **flexible** means
an authored Newton deformable representation. A visual in a scene does not by
itself activate that flexible physics.

| Assets | Physics / composition | Details and exact folders |
| --- | --- | --- |
| `wood_cube_001`, `wood_brick_001`, `wood_wedge_001`, `wood_step_001` | Rigid individual blocks | Four 50 mm-class variants; [grasp prop guide](objects/project/grasp_props_001/README.md) |
| `tennis_ball_001`, `table_tennis_ball_001` | Rigid catalog objects; separate effective-material soft test proxies exist | 67 mm and 40 mm balls; [grasp prop guide](objects/project/grasp_props_001/README.md) |
| `square_storage_box_001` | Rigid open box | 240 mm square; [grasp prop guide](objects/project/grasp_props_001/README.md) |
| `empty_paper_cup_001`, `empty_pet_bottle_001` | Flexible hollow tetrahedral material walls | `objects/project/<name>/physics/`; [household guide](objects/project/household_props_002/README.md) |
| `empty_pp_tray_001` | **One rigid body**, 13 box colliders, 0.30 kg; no flexible tray asset | `objects/project/empty_pp_tray_001/physics/`; [tray notes](objects/project/empty_pp_tray_001/README.md) |
| `hardcover_book_001` (`articulated:project:`) | Flexible closed board/spine/page-block composite; display-only visual | `articulated/project/hardcover_book_001/` |
| Five `soft_*` project IDs | Flexible shell variants of older home props | `objects/project/home_soft_props_001/`; [soft prop guide](objects/project/home_soft_props_001/README.md); names and status are in the index |
| `mini_plush_lion_001` | Rigid grasp proxy with textured plush visual | `objects/project/mini_plush_lion_001/`; [lion guide](objects/project/mini_plush_lion_001/README.md) |

The five flexible derivative IDs are `soft_square_storage_box_001`,
`soft_table_tennis_ball_001`, `soft_tennis_ball_001`, `soft_water_bottle_001` and
`soft_ceramic_tumbler_001`. Their source objects
remain separate catalog IDs; these derivatives have not all passed grasp tests.

### Earlier objects retained in the catalog

| IDs or family | Existing representation and location |
| --- | --- |
| `object:objaverse:book_001` | Visual-only USD book under `objects/objaverse/book_001/`; no collision or rigid body |
| `articulated:junpeng:garbage_bin` | Rigid case/pedal/lid mechanism under `articulated/junpeng/garbage_bin/`; [bin guide](articulated/junpeng/garbage_bin/README.md) |
| `object:project:ceramic_tumbler_001`, `water_bottle_001` | Earlier rigid project props under `objects/project/<name>/`; separate `soft_*` copies serve some `home_001` placements |
| `object:project:compact_refrigerator_001`, `modern_refrigerator_silver_001`, `modern_refrigerator_black_001` | Earlier rigid/project refrigerator fixtures under `objects/project/<name>/`; see each manifest for door and validation status |
| `articulated:project:floor_washer_i6_001` | Earlier articulated floor-washer prototype under `articulated/project/floor_washer_i6_001/`; [asset guide](articulated/project/floor_washer_i6_001/README.md) |

### Locate and load an asset

From the repository root, inspect an ID and resolve the file field needed by
the chosen runtime. `newton_usd` is the rigid tray's USD with one rigid body and
13 collision cubes; `visual_glb` is only a portable appearance preview. For
the cup or bottle, request `deformable_tetrahedral` and bind it explicitly to
a solver; their scene visuals alone are not deformable.

```bash
python assets/catalog.py --check --id object:project:empty_pp_tray_001
PYTHONPATH=src python -c 'from humanoid_newton.runtime.project_catalog import asset_file; print(asset_file("object:project:empty_pp_tray_001", "newton_usd"))'
```

The standalone [lightweight cotton T-shirt](objects/project/female_cotton_tshirt_001/README.md)
provides a textured USD preview and an 8,000-triangle Newton Style3D cloth
surface. Its runner drops the shirt onto a floor and supports mouse dragging;
the project scene compilers do not yet bind this asset's cloth physics.
