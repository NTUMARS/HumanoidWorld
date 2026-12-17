# Grasp prop set 001

Seven project-authored, metric, Z-up rigid props for tabletop collection tasks.
Every asset has its own catalog ID and visual files under `objects/project/<name>/`.
The shared editable Blender source, generated color maps, and contact sheet live
here. This set is catalogued but is not placed in a project scene or task.

| Asset | Shape / purpose | Outer size (m) | Mass (kg) |
| --- | --- | --- | ---: |
| `wood_cube_001` | Rounded cube | 0.050 × 0.050 × 0.050 | 0.075 |
| `wood_brick_001` | Low rectangular brick | 0.050 × 0.035 × 0.030 | 0.032 |
| `wood_wedge_001` | Square-footprint sloped block | 0.050 × 0.050 × 0.050 | 0.038 |
| `wood_step_001` | Square-footprint step block | 0.050 × 0.050 × 0.050 | 0.056 |
| `tennis_ball_001` | Felt-textured sphere with raised seam | diameter 0.067 | 0.0577 |
| `table_tennis_ball_001` | Matte shell visual, rigid sphere proxy | diameter 0.040 | 0.0027 |
| `square_storage_box_001` | Open square plastic box | 0.240 × 0.240 × 0.120 | 0.48 |

The box has a 0.232 × 0.232 m mouth, a 0.116 m nominal inner depth, 4 mm
walls, and a 4 mm floor. A 67 mm tennis ball fits through the mouth with
substantial clearance. The box is a smaller task-specific interpretation of a
clean, square storage-bin form; it is not a dimensional replica of an IKEA SKU.
The block edges are eased for handling. The step, wedge, and tennis seam have
more detailed visual geometry than their collision proxies.

## Source review

- [RoboTwin-OD 108_Block](https://robotwin-platform.github.io/doc/objects/108_block.html)
  shows multiple block variants, but its published page does not establish the
  needed 50 mm dimensions. The official download is the whole
  [object archive](https://robotwin-platform.github.io/doc/usage/robotwin-install.html),
  so no vendor mesh was imported for this small calibrated set.
- [Lightwheel SimReady](https://github.com/LightwheelAI/Lightwheel-simready-asset)
  advertises training shapes but distributes a separate download archive and
  requires CC BY-NC attribution and `lightwheel_` naming. No specific matching
  small prop with documented dimensions was selected.
- [RoboDojo](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo)
  contains stacking/ball tasks, but the task archive is not a selected,
  dimension-verified standalone model for these props.
- [GRScenes](https://huggingface.co/datasets/InternRobotics/GRScenes)
  provides scene-oriented assets; no dimension-verified standalone match was
  selected.
- [IKEA KUGGIS 32 cm square box](https://www.ikea.com/us/en/p/kuggis-storage-box-with-lid-white-00526875/)
  informed the simple square, smooth-plastic appearance. The generated box is
  24 cm wide and open to make robot placement practical. No product photo,
  mesh, or trademark is copied.

The mesh geometry and PNG textures are original procedural outputs. The tennis
felt and painted-wood maps use deterministic noise; the raised tennis seam is
geometry. All textures are embedded in GLB and copied beside each USD export.

## Build and use

```bash
blender -b --factory-startup --python assets/objects/project/grasp_props_001/build_blender.py
./.venv_sim/bin/python assets/objects/project/grasp_props_001/author_newton_usd.py
python assets/objects/project/grasp_props_001/write_asset_metadata.py
python assets/catalog.py --check --id object:project:tennis_ball_001
```

The Blender file retains separate named asset collections and a preview layout.
`<name>.glb` is a portable textured visual with glTF's Y-up convention.
`<name>.usdc` is a textured Z-up visual with `UsdPhysics` rigid-body, mass, and
collision APIs for Newton. The `physics/<name>.xml` MuJoCo model uses the OBJ
visual mesh with primitive collision boxes/spheres, except the wedge uses a
convex mesh collider. The OBJ/MuJoCo material is a flat color; use GLB or USD
for the PNG surface detail. The box collider is five panels and keeps the
opening unobstructed. These physics values are starting estimates, not measured
material properties.

The seven MJCF files were loaded and stepped with MuJoCo 3.11.0, and USD bounds
were checked with OpenUSD. In a small MuJoCo fixture, a 67 mm sphere dropped
through the box opening and settled on its 4 mm floor at Z=0.0373 m. No G1
grasp, Newton contact, bounce, or full box-fill
task outcome has been validated. Position the asset in a scene and calibrate
friction/contact and success conditions before using it as task evidence.
