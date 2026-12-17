# Sunlight IKEA order assets (rows 4–32)

This collection transcribes the 29 IKEA article lines in
`Sunlight_purchase_orders_IKEA_robot_scene.xlsx`. The unrelated Taobao garment and two
custom-order note rows are excluded by user instruction. Each SKU has one
canonical `object:project:<slug>` manifest in `assets/objects/project/<slug>/`.
Quantity is kept as order metadata; the asset itself represents one item,
except the E27 sale pack, whose manifest represents one bulb and records two
bulbs per pack.

| Order row | IKEA product | Article | Asset slug | Physics | Nominal XYZ cm | Visual triangles | Mass proxy kg | Qty |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: |
| 4 | [TRAVSPORT Desk sit/stand](https://www.ikea.com/sg/en/p/travsport-desk-sit-stand-electric-oak-effect-beige-s39620952/) | `396.209.52` | `travsport_desk_001` | rigid | 120 × 70 × 76 | 264 | 35.211 | 1 |
| 5 | [KALLAX Shelving unit](https://www.ikea.com/sg/en/p/kallax-shelving-unit-white-stained-oak-effect-50362918/) | `503.629.18` | `kallax_shelf_4x4_001` | rigid | 147 × 39 × 146.5 | 120 | 53.311 | 1 |
| 6 | [KALLAX Insert with 2 drawers](https://www.ikea.com/sg/en/p/kallax-insert-with-2-drawers-white-stained-oak-effect-80362912/) | `803.629.12` | `kallax_two_drawer_insert_001` | rigid | 33 × 37 × 33 | 392 | 4.365 | 4 |
| 7 | [KALLAX Insert with door](https://www.ikea.com/sg/en/p/kallax-insert-with-door-white-stained-oak-effect-60362913/) | `603.629.13` | `kallax_door_insert_001` | rigid | 33 × 37 × 33 | 284 | 2.153 | 4 |
| 8 | [STIGBYGEL Swivel chair with armrests](https://www.ikea.com/sg/en/p/stigbygel-swivel-chair-with-armrests-beige-white-00571194/) | `005.711.94` | `stigbygel_swivel_chair_001` | rigid | 65 × 70 × 103 | 412 | 14.550 | 1 |
| 9 | [STRANDMON Wing chair](https://www.ikea.com/sg/en/p/strandmon-wing-chair-tommaboda-deep-beige-50613177/) | `506.131.77` | `strandmon_wing_chair_001` | rigid | 82 × 96 × 101 | 380 | 28.479 | 1 |
| 10 | [RÅSKOG Trolley](https://www.ikea.com/sg/en/p/raskog-trolley-white-40586792/) | `405.867.92` | `raskog_trolley_001` | rigid | 38 × 28 × 61 | 404 | 4.869 | 1 |
| 11 | [EKRAR Hat and coat stand](https://www.ikea.com/sg/en/p/ekrar-hat-and-coat-stand-white-80415595/) | `804.155.95` | `ekrar_hat_stand_001` | rigid | 52 × 52 × 169 | 252 | 2.842 | 1 |
| 12 | [PURRPINGLA Laundry bag with stand](https://www.ikea.com/sg/en/p/purrpingla-laundry-bag-with-stand-beige-20609407/) | `206.094.07` | `purrpingla_laundry_stand_001` | rigid | 20.5 × 44 × 57 | 220 | 1.264 | 1 |
| 13 | [LOHALS Rug](https://www.ikea.com/sg/en/p/lohals-rug-flatwoven-natural-00307482/) | `003.074.82` | `lohals_jute_rug_001` | rigid | 80 × 150 × 0.6 | 44 | 3.977 | 1 |
| 14 | [IDALINNEA Cushion cover](https://www.ikea.com/sg/en/p/idalinnea-cushion-cover-yellow-brown-20570990/) | `205.709.90` | `idalinnea_cushion_cover_001` | rigid | 50 × 50 × 1.5 | 192 | 0.171 | 1 |
| 15 | [INNER Cushion pad](https://www.ikea.com/sg/en/p/inner-cushion-pad-white-in-outdoor-30550703/) | `305.507.03` | `inner_cushion_pad_001` | rigid | 50 × 50 × 12 | 192 | 0.437 | 1 |
| 16 | [STOCKHOLM 2025 Floor lamp](https://www.ikea.com/sg/en/p/stockholm-2025-floor-lamp-white-textile-brass-plated-40585924/) | `405.859.24` | `stockholm_2025_floor_lamp_001` | rigid | 42 × 42 × 159 | 360 | 9.099 | 1 |
| 17 | [DEJSA Table lamp](https://www.ikea.com/sg/en/p/dejsa-table-lamp-beige-opal-white-glass-60404989/) | `604.049.89` | `dejsa_table_lamp_001` | rigid | 28 × 28 × 28 | 476 | 2.045 | 1 |
| 18 | [SOLHETTA LED bulb E27 806 lumen](https://www.ikea.com/sg/en/p/solhetta-led-bulb-e27-806-lumen-dimmable-globe-opal-white-90583927/) | `905.839.27` | `solhetta_e27_bulb_001` | rigid | 6 × 6 × 11 | 440 | 0.036 | 2 |
| 19 | [BLODFLÄDER Picture](https://www.ikea.com/sg/en/p/blodflaeder-picture-the-seine-at-giverny-00601916/) | `006.019.16` | `blodflader_monet_picture_001` | rigid | 118 × 3.5 × 78 | 14 | 5.781 | 1 |
| 20 | [FJÄDERHARV Storage box with lid](https://www.ikea.com/sg/en/p/fjaederharv-storage-box-with-lid-white-10596924/) | `105.969.24` | `fjaderharv_lidded_box_001` | rigid | 25 × 35 × 16 | 84 | 0.528 | 2 |
| 21 | [AFTONSPARV Soft toy](https://www.ikea.com/sg/en/p/aftonsparv-soft-toy-spaceship-multicolour-60551635/) | `605.516.35` | `aftonsparv_spaceship_plush_001` | deformable | 40 × 40 × 16 | 330 | 0.242 | 2 |
| 22 | [SANDBI Soft toy](https://www.ikea.com/sg/en/p/sandbi-soft-toy-ball-multicolour-50564474/) | `505.644.74` | `sandbi_ball_plush_001` | deformable | 11 × 11 × 11 | 360 | 0.048 | 2 |
| 23 | [DVÄRGHARE Soft toy](https://www.ikea.com/sg/en/p/dvaerghare-soft-toy-bunny-beige-00597066/) | `005.970.66` | `dvarghare_bunny_plush_001` | deformable | 10 × 9 × 21 | 340 | 0.038 | 1 |
| 24 | [GOSIG GOLDEN Soft toy](https://www.ikea.com/sg/en/p/gosig-golden-soft-toy-dog-golden-retriever-50169341/) | `501.693.41` | `gosig_golden_dog_plush_001` | deformable | 23 × 40 × 25 | 350 | 0.192 | 1 |
| 25 | [SANDVIVA Apron](https://www.ikea.com/sg/en/p/sandviva-apron-dark-grey-40587881/) | `405.878.81` | `sandviva_apron_001` | rigid | 69 × 85 × 0.8 | 120 | 0.266 | 1 |
| 26 | [ROCKÅN Bath robe](https://www.ikea.com/jp/ja/p/rockan-bath-robe-grey-30392030/) | `303.920.30` | `rockan_bathrobe_001` | rigid | 68 × 8 × 112 | 100 | 1.093 | 1 |
| 27 | [FEJKA Artificial potted plant](https://www.ikea.com/sg/en/p/fejka-artificial-potted-plant-in-outdoor-rosemary-20610745/) | `206.107.45` | `fejka_rosemary_001` | rigid | 21 × 21 × 20 | 372 | 0.067 | 1 |
| 28 | [SOJABÖNA Plant pot](https://www.ikea.com/sg/en/p/sojaboena-plant-pot-white-00533593/) | `005.335.93` | `sojabona_pot_9cm_001` | rigid | 11 × 11 × 10 | 360 | 0.407 | 1 |
| 29 | [SANSEVIERIA TRIFASCIATA Potted plant](https://www.ikea.com/sg/en/p/sansevieria-trifasciata-potted-plant-mother-in-laws-tongue-40415427/) | `404.154.27` | `sansevieria_plant_001` | rigid | 25 × 25 × 53 | 264 | 1.455 | 1 |
| 30 | [SOJABÖNA Plant pot](https://www.ikea.com/sg/en/p/sojaboena-plant-pot-white-60533590/) | `605.335.90` | `sojabona_pot_15cm_001` | rigid | 18 × 18 × 15 | 360 | 1.125 | 1 |
| 31 | [FEJKA Artificial potted plant](https://www.ikea.com/sg/en/p/fejka-artificial-potted-plant-in-outdoor-monstera-60615246/) | `606.152.46` | `fejka_monstera_001` | rigid | 69 × 69 × 91 | 436 | 0.989 | 1 |
| 32 | [SOJABÖNA Plant pot](https://www.ikea.com/sg/en/p/sojaboena-plant-pot-white-40533591/) | `405.335.91` | `sojabona_pot_19cm_001` | rigid | 23 × 23 × 22 | 360 | 2.464 | 1 |

Browse all 29 Blender renders (not bundled) ·
Browse all 29 OVRTX renders (not bundled).

## Files and loading

Each product directory contains `asset.json`, metric textured `<slug>.usdc`,
`<slug>.glb`, `textures/base_color.png`, `physics/material.json`,
`mesh_stats.json`, a Blender `preview.png`, and an OVRTX `ovrtx_preview.png`.
The four plush directories also contain `physics/visual_surface.npz` and
`physics/deformable_core.npz`. The latter uses the *exact* Blender/USD visible
surface as its tetrahedral boundary, including ears, feet, cockpit, and
other sculpted appendages. The visual meshes and tetrahedral meshes
stay below the requested 500-element ceiling. This directory
contains the shared Blender workfile, build scripts, `specs.json`, and the
retained factual IKEA transcription in `source_records.json` (retrieved
2026-10-05 UTC).

Resolve an asset by catalog ID, for example:

```bash
python assets/catalog.py --check --id object:project:sandbi_ball_plush_001
```

Use `assets/index.json` and `asset.json` to locate files; manifest `files`
paths are relative to the repository root. USD has Z up and metre units;
GLB is suitable for Blender/viewer import. A rigid asset has one rigid root
body with component convex-hull collisions. The plush USD is a textured
visual whose mesh vertices and triangles are byte-for-byte identical to the
Newton soft volume boundary in the NPZ mesh. The tests use the physical
parameters in `physics/material.json`.

Rebuild visuals using Blender 4.5 and the local Python simulation environment:

```bash
python assets/objects/project/ikea_sunlight_001/generate_specs.py
IKEA_REBUILD=1 blender -b --factory-startup --python assets/objects/project/ikea_sunlight_001/build_blender.py
.venv_sim/bin/python assets/objects/project/ikea_sunlight_001/author_physics.py
blender -b --factory-startup --python assets/objects/project/ikea_sunlight_001/compose_blend.py
.venv_sim/bin/python assets/objects/project/ikea_sunlight_001/render_ovrtx.py
.venv_sim/bin/python assets/objects/project/ikea_sunlight_001/write_readme.py
```

## Physical evidence and limits

IKEA pages provide product dimensions and materials, plus **packaged** weights.
`specs.json` records source URLs and which secondary extents were estimated.
`physics/material.json` records the SKU material text and every assumption.
The unpackaged mass was **not** measured; `mass_kg` uses a documented small
packaging allowance, except one E27 bulb uses a two-bulb sale pack allowance.
IKEA does not publish contact coefficients or a force–displacement curve for
these SKUs. Friction is a dry contact engineering estimate, and the plush
effective modulus is uncalibrated. The rigid treatment of the rug, cushion,
apron, robe and plants is deliberate for this order; it cannot represent their
real bending or handling. The two KALLAX inserts, trolley, desk, chair, lamp,
and lidded box have multiple visual components but each is a **single rigid
body**; their moving joints are not authored. Open plant pots have a low-poly
open rim visually, while the convex-hull collision is a coarse contact proxy.

The BLODFLÄDER bitmap uses the public-domain [Claude Monet *The Seine at
Giverny* reproduction](https://commons.wikimedia.org/wiki/File:Claude_Monet,_The_Seine_at_Giverny,_1897,_NGA_46655.jpg)
from the National Gallery of Art via Wikimedia Commons, cropped to the IKEA
frame aspect ratio. The other textures and all geometry were authored here
in Blender; IKEA product images were used for reference and are not embedded.
