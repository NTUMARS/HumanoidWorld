"""Refresh the collection inventory from the authoritative spec and mesh stats."""
import json
from pathlib import Path
from PIL import Image, ImageDraw

GROUP=Path(__file__).resolve().parent
P=json.loads((GROUP/'specs.json').read_text())['products']
rows=[]
for x in P:
    slug=x['slug']
    folder=GROUP.parent/slug
    stats=json.loads((folder/'mesh_stats.json').read_text())
    kind='deformable' if x['body_type']=='deformable' else 'rigid'
    size=' × '.join(f'{v*100:g}' for v in x['nominal_outer_size_m'])
    rows.append(f"| {x['order_row']} | [{x['name'].split(',')[0]}]({x['source_url']}) | `{x['article_number']}` | `{slug}` | {kind} | {size} | {stats['triangles']} | {x['mass_kg']:.3f} | {x['ordered_quantity']} |")
header='''# Sunlight IKEA order assets (rows 4–32)

This collection transcribes the 29 IKEA article lines in
`Sunlight_purchase_orders_IKEA_robot_scene.xlsx`. The unrelated Taobao garment and two
custom-order note rows are excluded by user instruction. Each SKU has one
canonical `object:project:<slug>` manifest in `assets/objects/project/<slug>/`.
Quantity is kept as order metadata; the asset itself represents one item,
except the E27 sale pack, whose manifest represents one bulb and records two
bulbs per pack.

| Order row | IKEA product | Article | Asset slug | Physics | Nominal XYZ cm | Visual triangles | Mass proxy kg | Qty |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: |
'''
footer='''

[Browse all 29 Blender renders](preview_sheet.jpg) ·
[Browse all 29 OVRTX renders](ovrtx_preview_sheet.jpg).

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
'''
(GROUP/'README.md').write_text(header+'\n'.join(rows)+footer)

sheet=Image.new('RGB',(5*240,6*260),'#e5e5e5')
draw=ImageDraw.Draw(sheet)
for i,p in enumerate(P):
    im=Image.open(GROUP.parent/p['slug']/'preview.png').convert('RGBA')
    im.thumbnail((218,218))
    bg=Image.new('RGBA',im.size,'#dadada')
    bg.alpha_composite(im)
    x=(i%5)*240+10; y=(i//5)*260
    sheet.paste(bg.convert('RGB'),(x,y))
    draw.text((x,y+221),f"{p['order_row']:02d}  {p['slug'][:26]}",fill='#222222')
sheet.save(GROUP/'preview_sheet.jpg',quality=90)
