# Lightweight cotton T-shirt for Newton

Catalog ID: `object:project:female_cotton_tshirt_001`. This is a free cloth
asset with no mannequin. `Female_T_Shirt_light.clothmesh` contains the simulation
vertices, triangles, and 2D sewing pattern needed by Newton `SolverStyle3D`.
`Female_T_Shirt_light.usda` is a textured visual mesh; loading that USD alone
does not enable deformable physics.

## Run and interact

Install Newton 1.5.1 with its example viewer dependencies and a compatible GPU.
From the repository root:

```bash
python assets/objects/project/female_cotton_tshirt_001/run_cloth.py --viewer gl --device cuda:0
```

The shirt starts about 0.5 m above the floor, lands under gravity, and can be
pulled with the left mouse button in the GL viewer. Release the button to let it
fall. The scene contains a ground plane and no mannequin or fixed garment
points. The renderer uses `cotton_weave.png`, roughness 0.95, and metallic 0.

`visual_usd` is useful for previewing the rest mesh in a USD viewer. The
`deformable_surface` file is the physics entry point; project scene compilers
must explicitly bind it to `SolverStyle3D` before using it in a task. This
package is standalone and does not change any registered scene or task.

## Mesh, material, and rebuild

The source Style3D mesh has 45,167 vertices and 89,912 triangles. The compact
mesh has 4,211 vertices and 8,000 triangles, retaining the neck, sleeves, and
hem borders. Its 2D panel area is 0.6157 m² versus 0.6154 m² in the source.
At 177 g/m², the particle mass is about 0.109 kg. The density follows a
published 100% cotton single-jersey sample; stretch, bend, damping, and floor
friction are plausible solver settings rather than measurements of this shirt.
Eight substeps per 60 Hz frame and four iterations per substep are used to keep
the lower-resolution cloth stable. There is no thickness or fiber simulation.

The `.clothmesh` file is a compressed NumPy NPZ container loaded with
`numpy.load`; the asset-specific extension distinguishes this curated payload
from local experiment outputs and is tracked through Git LFS.

The source USD is retained solely for reproducible rebuilding. In an
environment with Newton 1.5.1, `fast-simplification`, SciPy, NumPy, OpenUSD,
and Pillow installed, run:

```bash
python assets/objects/project/female_cotton_tshirt_001/build_lightweight_tshirt.py
python assets/objects/project/female_cotton_tshirt_001/make_cotton_texture.py
python assets/objects/project/female_cotton_tshirt_001/export_lightweight_usd.py
```

The mesh builder preserves border vertices and transfers sewing-pattern UVs;
it fails if transferred panel triangles have non-positive area. The visual
exporter writes both panel UVs (`st`, millimetres) and tiled cotton UVs
(`cotton_st`).

## Provenance and validation

Original asset: [`newton-physics/newton-assets` Style3D directory](https://github.com/newton-physics/newton-assets/tree/a0547548eaa966c2f5478bee496c3cfba1fa98fc/style3d),
commit `a0547548eaa966c2f5478bee496c3cfba1fa98fc`. The original USD's
SHA-256 is `301d2e85049be96b2e84a55a094a6da9d4a7c2ef31ad6fc0372bbf9d0673b82e`.
The Style3D notice and BSD 3-Clause terms are in `source/style3d/LICENSE`.
`run_cloth.py` adapts Newton's `example_cloth_style3d.py` and retains its
Apache-2.0 SPDX notice. The cotton texture and reduced mesh are local
derivatives.

In Newton 1.5.1 on an RTX 5070 Ti, the 180-frame standalone drop check gave
finite state, a mass near 0.109 kg, and a minimum particle height near 1.5 mm
above the floor. A separate mouse-drag constraint check moved a selected
particle about 0.248 m. These checks do not establish measured cotton material
fidelity, robot grasp success, or integration with a benchmark task.

Density reference: [measured 100% cotton single-jersey sample](https://www.sciencedirect.com/science/article/pii/S1110016816300102).
Newton API: [Style3D solver documentation](https://newton-physics.github.io/newton/1.5.1/api/newton_solvers_style3d.html).
