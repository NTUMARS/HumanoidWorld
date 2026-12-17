# Mini plush lion 001

An original, palm-sized stylized lion for one-handed robot grasp experiments.
The model is upright, 132 mm tall, 84 mm across its arms, and
89 mm from muzzle to tail. The torso provides a 54 mm wide, 46 mm deep grasp
band. Origin is at the bottom between the feet; Z is up and the face points
toward -Y. The 30 g mass and friction are initial estimates.
The geometric [grasp hints](grasp_hints.json) mark the torso contact band at
Z=35-70 mm; they are not a tested hand pose.

Rendered preview (not bundled)

## Source choice

- [Lightwheel SimReady](https://github.com/LightwheelAI/Lightwheel-simready-asset)
  publishes a general manipulation collection, but no identified standalone
  small plush with verified dimensions was selected. Its assets also carry a
  noncommercial attribution and naming requirement.
- [RoboTwin 2.0](https://robotwin-platform.github.io/doc/tasks/put_object_cabinet.html)
  lists a toy car for manipulation; it is not a soft doll.
- [RoboDojo](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo)
  includes stacking toys and nesting dolls, but no verified standalone plush
  matching this grasp geometry was selected.
- [GRScenes](https://huggingface.co/datasets/InternRobotics/GRScenes)
  publishes scene archives; a matching dimensioned standalone toy was not
  identified for direct use.
- [IKEA DJUNGELSKOG mini lion](https://www.ikea.com/us/en/p/djungelskog-soft-toy-mini-lion-60606100/)
  lists a 5 inch (127 mm) toy with polyester fabric and filling. Its size and
  material informed this original design. No IKEA image, mesh, logo, or texture
  is included.

## Files and rebuild

`mini_plush_lion_001.blend` is the editable Blender source. The three PNG
maps are deterministic procedural fabric colors. GLB embeds textures; USD
references the adjacent texture files. OBJ and MJCF provide a flat-color
MuJoCo visual and simple rigid collision; the USD file also carries a rigid
body, nominal mass, and capsule/sphere colliders.

From the repository root:

```bash
blender -b --factory-startup --python assets/objects/project/mini_plush_lion_001/build_blender.py
./.venv_sim/bin/python assets/objects/project/mini_plush_lion_001/author_physics.py
python assets/catalog.py --check --id object:project:mini_plush_lion_001
```

The Blender path above is this workstation's installed version. Other
Blender 4.5 installations can run the same builder. Re-run the physics script
after each Blender export because Blender overwrites the USD file.

Blender rendering, catalog paths, USD dependencies, OBJ bounds, MuJoCo load,
and a tabletop drop/settling smoke test were checked. Soft-body dynamics, G1 enclosure, grasp
force, and task success remain unvalidated. Keep grasp forces low until a
physical plush and the robot hand are calibrated together.
