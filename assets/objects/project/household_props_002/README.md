# Household assets 002

Four metric, Z-up assets, registered in `assets/index.json`. Each has its own `asset.json` and payload folder in `objects/project` or `articulated/project`. The shared Blender source, generated PNG color maps, material authoring script and contact-sheet render live beside this README.

| Asset ID suffix | Folder under `assets/` | Physical structure | Approximate size |
| --- | --- | --- | --- |
| `empty_paper_cup_001` | `objects/project/empty_paper_cup_001/` | Single hollow tetrahedral double-wall equivalent | 80 mm rim, 55 mm base, 93 mm high |
| `empty_pet_bottle_001` | `objects/project/empty_pet_bottle_001/` | Single hollow tetrahedral PET body with thicker neck, uncapped | 65 mm maximum diameter, 228 mm high |
| `empty_pp_tray_001` | `objects/project/empty_pp_tray_001/` | Single rigid PP body with 13 box colliders for web, grip lip, perimeter walls and underside ribs | 370 × 290 × 22 mm |
| `hardcover_book_001` | `articulated/project/hardcover_book_001/` | Closed connected tetrahedral board, spine and page-block composite; display-only visual | 152 × 214 × 28 mm |

All geometry is original Blender work. Product photos and third-party models are not copied.

## Material parameters

**Cup and bottle.** `physics/*_hollow_tetrahedral.npz` holds open cavities with solid material walls (962 and 970 vertices, 2760 and 2838 tetrahedra). The GLB and USD visuals are exported from the same tetrahedral boundaries with PNG color maps.

- The cup is an air-inclusive double-wall equivalent with a 2.0 mm envelope, 0.7 mm bottom, 3.0 mm rolled rim, 12.4 g mass and 0.8 GPa effective modulus. Its 315 kg/m³ implied density reflects the homogenized air gap.
- The PET bottle has a 0.7 mm body wall, 1.2 mm bottom, 2.2 mm neck over the top 17 mm, 43 g mass, 1345 kg/m³ implied density and 2.0 GPa modulus.
- The older membrane NPZ files and `material_surface_legacy.json` are kept as explicitly named legacy files. The asset manifests point to the tetrahedral physics.

**Tray.** One rigid body with a 1072-vertex watertight visual surface and 13 invisible convex box colliders for the 2.6 mm web, perimeter walls, grip lip and underside ribs. The USD carries `PhysicsRigidBodyAPI`, 0.30 kg mass and the corresponding inertia (897 kg/m³ for the source-shaped volume). The GLB and USD use the graphite PP PNG map. The active physics files are `physics/empty_pp_tray_001_rigid_surface.npz` and `physics/material.json`.

**Book.** A connected 936-node, 3672-tetrahedron composite. Its 2 mm board layers, spine and 24 mm effective page block total 480 g. The page block uses a 0.2 GPa effective modulus. The display-only USD visual adds no rigid cover bodies or hinges on top of the closed volume.

The remaining `physics/*_surface.npz` files store metre-valued triangle vertices, indices and fixed anchor vertices. They can be used with Newton `ModelBuilder.add_cloth_mesh`. `validate_soft.py` builds cloth models from them with area-correct masses, metric bending stiffness and SolverVBD, fixes one boundary, displaces a particle by 5 mm and checks elastic recovery in zero gravity.

## Dimension sources

- The cup follows the [Paper2Paper 8 oz double-wall sheet](https://paper2paper.eu/assets/pdf/Paper2Paper_Cups_SW_DW.pdf).
- The bottle follows a [Petainer 500 ml refillable bottle](https://www.petainer.com/sv/pet-plastic-bottles/water-bottles/500ml-refillable-beverage-bottle-straight-28mm-pco). The 2.2 mm neck thickness follows a [28 mm PCO preform drawing](https://nexpet.co/resources/028_PCO1881_100.5_22.4_2.22_19.5.pdf). The [PET resin sheet](https://specialtypolymers.indoramaventures.com/wp-content/uploads/2024/02/3302-engineering-properties-data-sheet-rev1.pdf) gives density, modulus and 4.4% tensile yield strain.
- The tray's 37 × 29 cm size, PP material and 0.30 kg mass follow [IKEA TILLGÅNG](https://www.ikea.com/gb/en/p/tillgang-tray-grey-10419950/).
- The A5 hardcover mass follows [IKEA's bookshelf sizing guide](https://www.ikea.com/jp/en/campaigns/tlp-bookshelf-pub972d9580/). The page block density follows [Clairefontaine C-Opak](https://clairefontaine.eu/en/papers/c-opak-2/) book paper (800 kg/m³), and the board layers use a [measured cross-direction paperboard modulus](https://www.jstage.jst.go.jp/article/jjsem/7/2/7_2_129/_pdf).

The cup, bottle and tray shapes are authored approximations of these products. The remaining elastic coefficients are engineering estimates.

## Rebuild and check

From the repository root:

```bash
blender -b --factory-startup --python assets/objects/project/household_props_002/build_blender.py
blender -b --factory-startup --python assets/objects/project/household_props_002/export_hollow_solid_visuals.py
blender -b --factory-startup --python assets/objects/project/household_props_002/export_constructive_tray_visual.py
./.venv_sim/bin/python assets/objects/project/household_props_002/write_asset_metadata.py
./.venv_sim/bin/python assets/objects/project/household_props_002/validate_soft.py --device cuda:0
```

The `visual_usd` field is the project-owned scene entry. The tray also has a `newton_usd` entry pointing to the same USD with one rigid body and 13 colliders. GLB files are portable visual previews. The cup, bottle and book keep separate flexible NPZ data. The tray has no flexible data.
