# Newton elastic tennis ball asset

A ready-to-use asset folder. Requires Newton 1.5.1, Warp, NumPy and the OpenUSD that ships with Newton. Units are
metres, kilograms and seconds, Z up. Put the whole `tennis_ball_newton_asset` folder in your project or on
`PYTHONPATH`; the original workspace is not needed.

## Contents

- `tennis_ball_newton.usdc`: main asset with the elastic tetrahedral body, a visible low-poly surface matching its
  boundary, material and a relative texture reference.
- `tennis_ball_base_color.png`: tennis ball texture; keep it next to the USD.
- `tennis_ball_data.npz`: surface vertices, triangles, tetrahedra and per-face UVs for the deforming textured display.
- `newton_asset.py`, `rolling_resistance.py`: Newton import, dynamic surface, contact and stopping helpers.
- `example_scene.py`: runnable ground-contact example; writes no video or other files.
- `ASSET_INFO.json`, `SOURCE_LICENSE.txt`: specification and source.
- `SHA256SUMS`: file checksums.

Diameter **67 mm**, mass **57 g**, 482 surface vertices, 960 visible triangles, 483 simulation particles, 960
tetrahedra. The visual surface and the outer boundary of the volume mesh share the same vertices and triangles. The
USD sets Young's modulus **550 kPa** and Poisson ratio **0.33**; the loader sets tetrahedral damping to **80 Pa s** and
particle contact radius to **1 mm**.

## Add to a Newton scene

In an existing SI, Z-up `ModelBuilder`, add the ground and the ball, then configure contact and VBD as below. The ball
centre must be at least 33.5 mm above the ground; the ground here is at `z=0`.

```python
import newton
from tennis_ball_newton_asset import add_to_builder, configure_vbd

builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0, 0, -9.81))
floor_cfg = newton.ModelBuilder.ShapeConfig(
    density=0, ke=2e5, kd=1200, kf=1000, mu=0.8, margin=0)
floor_id = builder.add_shape_plane(
    body=-1, width=0, length=0, cfg=floor_cfg, label="floor")
ball = add_to_builder(builder, center_m=(0, 0, 0.035))
# after adding the rest of the scene:
builder.color()
model = builder.finalize(device="cpu")  # or device="cuda:0"
pipeline, solver = configure_vbd(model, iterations=32)
contacts = pipeline.contacts()
state, next_state = model.state(), model.state()
control = model.control()
dt = 1 / 480

for _ in range(240):
    state.clear_forces()
    before = ball.snapshot(state)
    pipeline.collide(state, contacts)
    if int(contacts.soft_contact_count.numpy()[0]) > contacts.soft_contact_max:
        raise RuntimeError("Soft contact buffer overflow")
    on_floor = ball.touches_shapes(contacts, {floor_id})
    solver.step(state, next_state, control, contacts, dt)
    state, next_state = next_state, state
    ball.apply_ground_resistance(state, model, dt, before, on_floor)
```

Call `apply_ground_resistance` only while the ball touches the ground and is not held; it stops endless rolling and
spinning in place. When the robot holds the ball **still** between opposing fingers, call
`ball.apply_held_resistance(state, model, dt, before, stationary_opposed_contact=True)` after `solver.step` to suppress
spinning in the grasp; do not call it while the fingers move or when throwing. Keep full-surface VBD contact and 32
iterations during grasping. `configure_vbd` changes model-level soft contact parameters, so check that they suit other
soft bodies in a mixed scene. With other units, convert geometry, density, modulus, damping, contact radius and gravity
together.

## Visible surface

`add_to_builder` uses `load_visual_shapes=False` because Newton 1.5.1 imports the USD `Visual` as a separate static
shape, which would drift from the deforming body. Surface collision is unaffected. With Newton ViewerGL, call
`ball.log_viewer_mesh(viewer, state)` every frame to draw the textured ball following the particles, and turn off the
viewer's own soft-triangle display to avoid double drawing. With a USD stage for display, reference the main USD and
call `ball.sync_usd_visual(stage, state, root_prim="/TennisBall")` every frame; for other parents or several balls,
pass each ball's root path. The root transform must match `center_m`.

## Standalone check

Run from the folder **above** `tennis_ball_newton_asset`:

```bash
python -m tennis_ball_newton_asset.example_scene --device cpu
```

It checks mass, ground contact, finite coordinates, lowest surface point, element inversion and excessive deformation,
using the same core settings as the tennis ball grasp validation: `dt=1/480 s`, 32 VBD iterations, full-surface soft
contact, damping 80 Pa s. Extreme impacts, larger time steps, other shapes or friction may need retuning and
revalidation; the asset alone does not guarantee no penetration in every scene.
