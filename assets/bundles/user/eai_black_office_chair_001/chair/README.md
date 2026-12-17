# Office chair on casters (USD)

## Opening

Extract everything and open `chair.usda`. Metres, Z up, scan scale kept, moved to the origin with the lowest wheel
resting on the Z=0 plane. Keep `motion/` and the textures with it.

This version has a rounded front seat edge, high-resistance reference parameters on the central swivel, five passive
swivel casters, ten independent rolling wheel halves and the full look including the black fabric seat and back. No
decimation or texture downscaling.

The package has 52 chair collision shapes: 42 convex body meshes and 10 analytic wheel cylinders. Counting wheels and
the floor by the agreed convention gives 1498/1500 triangles; this is not the triangle count of the display model. The
collision layer carries USD CollisionAPI, but the rigid joints and mouse forces are created by the Newton code below;
opening the USD alone does not give the mouse-drag behaviour.

The package does not include the B3 Gaussian room, lights, raw scan, photos, videos, check images, Blender project or
software environment. Textures include appearance maps made from photos and are required material dependencies.

## Newton integration

Needs Newton 1.5.1, Warp, MuJoCo/MuJoCo-Warp, NumPy and USD Python. CPU physics with GPU rendering matches the
original review setup; the renderer is up to the user.

With this folder on the Python path:

```python
from load_physics import load
stage, chair = load(device='cpu')
chair.advance(1 / 60)
matrices = chair.matrices()
```

Each frame, write `matrices` back to the matching joint nodes: take `chair.rig['group_paths'][key]` and replace the
leading `/Chair` with `/World/ChairReview`. Each matrix is a USD row-vector local transform.

On mouse down call `hit = chair.pick(ray_origin, ray_direction)` and, on a hit, `chair.start_drag(hit)`; on move call
`chair.move_hand(ray_origin, ray_direction)`; on release call `chair.stop_drag()`. Keep calling `advance(dt)` every
frame rather than only moving the display; contact, rolling and resistance come from the solver.

Central swivel: dry friction 18 N m, viscous damping 25 N m s/rad; max mouse force 35 N. The seat is hard to rotate
relative to the base, but an off-centre push can still turn the whole chair. `motion/parameters.json` holds these
values; none are measured. Casters swivel and roll freely with no rail constraint. Reference total mass 12 kg.

The standalone package uses a horizontal physics floor at Z=0; the B3 room's coordinates, slope and furniture are not
loaded. If you change the floor, update `photo_finish/floor_placement.json` or your own collision setup. Chair
self-collision stays off; every part still collides with the floor and external rigid bodies.
