# Upright floor washer

An approximate model built in Blender for robot interaction, shaped after product photos and the Tineco FLOOR ONE i6
Stretch specification. It is not the manufacturer's CAD and copies no product photos or logos.

## Files

- `floor_washer_i6_001.blend`: editable Blender source with body groups, materials, lights and preview camera.
- `floor_washer_i6_001.usda`: full visual mesh for scene viewing; metres, Z up.
- `physics/floor_washer_i6_001.xml`: MJCF rigid bodies, joints and collision proxies; visual meshes are in Newton's
  visible group.
- `meshes/`: 4 OBJ visual meshes with MTL materials (brush head, steering yoke, body, roller): 10,344 vertices,
  9,545 faces in 45 connected parts. The physics model has 6 rigid links colliding through box, capsule and cylinder
  proxies.
- `textures/status_display.png`: generated status-screen texture.
- `preview.png`: offline Blender preview render.
- `build_blender.py`: regenerates the Blender, USD, OBJ and preview files.
- `run_newton.py`: simulate and drive the washer in the regular Newton window.
- `asset.json`, `asset_contract.json`, `annotations.json`: catalogue and interaction metadata.

## Specification and interaction

Tineco lists the FLOOR ONE i6 Stretch at about 0.267 x 0.221 x 1.104 m and 4.5 kg. The exported mesh measures about
0.262 x 0.2165 x 1.103 m, within 5 mm of the spec. The product has a narrow D-shaped one-hand loop grip, so the asset
is held with one hand.

Six physics links: brush head `floorhead`, passive wheels `left_wheel` / `right_wheel`, steering yoke
`steering_yoke`, body and handle `main_body`, roller `brush_roller`. Total mass about 4.5 kg. Degrees of freedom:

1. `steering_yaw`: brush-head neck yaw about Z, about +/-35.5 degrees. Twisting the wrist on the grip applies steering
   torque to this hinge.
2. `handle_pitch`: handle pitch relative to the head within 0.524-0.785 rad, i.e. 60-45 degrees between pole and
   floor; rest angle 0.655 rad (about 52.5 degrees), leaning toward the robot.
3. `brush_spin`: passive roller spin about its horizontal axis.
4. `left_wheel_spin` / `right_wheel_spin`: passive wheel spin so pushing and pulling roll the head.

`handle_pitch` uses 4000 N m/rad stiffness and 100 N m s/rad damping. The `home_001` robot test additionally fixes the
brush-head root height and constrains roll/pitch every step while keeping X/Y translation and yaw; this is an
anti-tip constraint for testing, not a free rigid-body result.

The grasp reference point is at about `(0, -0.021, 0.84) m` in `main_body` local coordinates, the centre of the D
grip. The MJCF has colliders on the grip's side bars and top arch. Operate it with one hand on the grip.

## Sources and rebuild

No reusable upright floor washer was found in RoboTwin 2.0 / RoboDojo or GRScenes (RoboTwin `096_Cleaner` is
a round robot vacuum), so the visual and physics proxies are built in Blender.

References: [Lazada product page](https://www.lazada.sg/products/pdp-i1823514617.html),
[Tineco product and spec page](https://us.tineco.com/products/floor-one-i6-stretch.html),
[Tineco dimensions page](https://it.tineco.com/products/i6-stretch.html),
[RoboTwin 096_Cleaner](https://robotwin-platform.github.io/doc/objects/096_cleaner.html). The official page lists
26.7 x 22.1 x 110.4 cm and 4.5 kg; the product photos were used for the grip shape.

From the repository root:

```bash
blender -b --factory-startup \
  --python assets/articulated/project/floor_washer_i6_001/build_blender.py
```

This overwrites the Blender, USD, OBJ and PNG outputs in this folder. MJCF collision uses simple boxes, capsules and
cylinders; the visual mesh keeps the detail. Newton 1.5.1 loads and steps the MJCF together with `home_001` and G1;
the four visual meshes are in render group 1.

A G1 push/pull test (approach, grasp, push, pull back, hold; no steering) passed: during the push the head moved from
X 6.944 m to 7.004 m (about 6.0 cm) and was pulled back to 6.868 m (about 13.6 cm); 1143 hand-contact samples were
recorded and the handle stayed at about 52.43-52.48 degrees above the floor. The test fixed the head height, roll and
pitch, so it does not cover free tipping dynamics, steering or repeated cleaning.

## Drive it in Newton

From the repository root:

```bash
source .venv_sim/bin/activate
python -m pip install imgui-bundle
python assets/articulated/project/floor_washer_i6_001/run_newton.py
```

- Up / Down arrows: push the handle forward, pull it back.
- Steering input is hidden for now; the `steering_yaw` joint is still in the asset.
- `W / A / S / D`, `Q / E`, mouse and wheel: Newton camera; Space pauses or resumes.
- Right-drag an object: Newton physics picking.

The standalone preview applies a ground traction assist and has no steering input. The robot interaction probe is
`evaluation/runners/home001_washer_robot_trial.py`; contact comes from the G1 and washer colliders, and a video is
kept only when grasp, push/pull displacement, handle angle and stability checks all pass.

## Drive it with the mouse in MuJoCo

```bash
source .venv_sim/bin/activate
python assets/articulated/project/floor_washer_i6_001/run_mujoco.py
```

In the standard MuJoCo UI, double-click the handle to select `main_body`:

- Hold `Ctrl`, then `Shift` + right-drag: push or pull the handle along the floor.
- `F1`: MuJoCo mouse, camera and simulation shortcuts.

This viewer scene adds a temporary ground and does not modify the asset MJCF. Mouse perturbations enter the joint
dynamics as MuJoCo rigid-body forces and torques.
