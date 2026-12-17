# G1 + INSPIRE display asset

`g1_inspire_display.usdc` is the finished appearance of the benchmark robot (Unitree G1 rev_1_0 with official INSPIRE
RH56DFX hands), as every benchmark render shows it: matte worn aluminium shells, the joint-cover screws, the vendor
hand parts and finishes, and the head and chest RealSense D455 cameras on their brackets. The owner made it a
delivered asset on 2026-11-08 so that everyone renders the same robot.

It is display-only. Physics, collision and the controller read the MJCF (`robot:g1` `inspire_controller_mjcf`), never
this file.

## Install

`bash install.sh` (or `infra/assets/install_runtime_assets.py`) restores it from the G1 runtime release. It is
git-ignored. Its relative asset paths resolve into this checkout: `assets/materials/` (textures from the release, MDL
files from Git) and `assets/robots/g1/sensors/`. `OmniPBR.mdl` and `OmniGlass.mdl` come from the renderer (OVRTX,
Isaac Sim). So use it inside a checkout with the runtime assets installed, not as a lone file.

## Layout

- Default prim `/G1`, Z up, metres.
- One child Xform per MJCF body (`/G1/pelvis`, `/G1/left_wrist_yaw_link`, ...; the world body excluded), with no
  transform authored. Pose each body prim with that body's world pose from the simulation (for example `body_q`
  of a recorded episode). The children carry each body's meshes, materials and screws in the body frame.
- `customLayerData["g1_display"]` records the display key, the body names, the MJCF it was built from and the
  hashes of its sources.

The benchmark references it at `/World/G1` and authors the recorded poses in its own episode layer
(`rendering/episode_render.py`). The per-view camera colour look (`assets/robots/g1/camera_look/`) is applied to the
rendered images, not stored in this USD.

## Rebuild

Never edit the USD by hand. Change the display sources (`src/humanoid_newton/rendering/g1_finish.py`,
`mjcf_visuals.py`, `camera_mounts.py`, materials or the camera mounts in `../asset.json`), then:

```bash
PYTHONPATH=src .venv_sim/bin/python infra/assets/build_g1_display_usd.py
```

Then publish the G1 runtime release ([release setup instructions](../../../../README.md)).
While the asset is older than its sources, renders print `[robot display] ... is stale` and fall back to a local
layer in `cache/robot_visuals/`.
