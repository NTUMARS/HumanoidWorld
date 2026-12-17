# Newton simulation package (prebuilt runtime)

Camera default: D455 nominal RGB, 640x400, 90/65 degree horizontal/vertical FOV,
no depth unless explicitly enabled.

First complete the [G1 installation](../evaluation/G1_PAIR.md) in the repository root.
It restores the G1/INSPIRE assets, SONIC v1.1 encoder and decoder, planner, Python 3.12,
compiled SONIC controller, TensorRT, ONNX Runtime, CUDA and CycloneDDS libraries.
It also builds the Newton virtual environment in this directory.

## Usage

From the folder root:

```bash
bash run.sh check  # check bundled environment, models and shared libraries
bash run.sh smoke  # check desktop Tk, G1/INSPIRE and Newton GPU (10 steps, no DDS)
bash run.sh sim    # one window: Newton + SONIC + two camera previews + R toggles recording
bash run.sh record /path/to/output  # same window with a custom output directory
```

The entry point resolves its own paths after installation. Run the installer again in
a new checkout when moving to another machine. Virtual environments contain absolute paths.
To use Python, `source env.sh` first, then run `.venv_newton312/bin/python` or
`python -m ...`.

1. Close any previous SONIC/Newton instance to avoid duplicate DDS topics.
2. Wait until the control window says `9` can be pressed.
3. Press `9` once (or click the start button): the elastic band is released and the
   planner starts.
4. When the window says the robot is ready, hold W/S to walk and A/D to turn. No `]` or
   Enter is needed.
5. `R` starts recording, `R` again stops it; each start creates a new episode.

Maximum target speed is 0.8 m/s. Releasing W/S ramps down; Space sends a stop command.
A/D alone at rest sends stepwise heading requests; W/S+A/D turns while walking. Losing
window focus sends a stop command. `R` only controls recording, not motion. To exit,
stop with Space, then close the window; this finishes the recording and cleans up the
simulator and controller started by this launch. Both camera views are shown inside
the control window.

### Recording per task

From the parent project root:

```bash
bash whole_body_controller/run.sh --record --tasks pick_cup
bash whole_body_controller/run.sh --record  # picks the next free demo1, demo2, ...
```

Episodes are written to `datasets/<task>/episode_<datetime>_<id>/` of the parent
project, resolved relative to the controller folder (not the current directory). Each
`R` start creates a new episode, so recording into an existing task never overwrites
data. Without `--tasks`, a new `demoN` folder is created atomically at startup and is
never reused. `datasets/` is ignored by Git.

## Target machine

This is a Linux x86_64 package. It ships a CUDA 13 runtime; the target still needs a
compatible NVIDIA driver and GPU, glibc, and X11/OpenGL desktop libraries. If
`bash run.sh check` reports `not found` in its `ldd` output, install the missing system
component.

ONNX models are included. TensorRT `.trt` caches are GPU specific: before moving the
package to a different GPU, remove the `.trt` files under `policy/sonic_v1_1` and
`planner/target_vel/V2` and keep the ONNX files. The first run rebuilds the caches
(slow, needs write access to the folder).

## Scope and limits

- Supported: Newton simulation, virtual cameras and synchronized raw recording. Real
  robot and PICO teleoperation are not covered.
- Other upstream features remain in the source tree but are not packaged or verified.
- INSPIRE hands are present; the driving keys do not control grasping.
- The stop logic is software only, not a certified emergency stop. There is no
  independent watchdog if a process hangs.

Log: `tail -n 100 newton_sonic.log`.

Keep the LICENSE, `legal/` and component licenses. TensorRT, CUDA and other binaries
remain under their vendors' terms.

## Virtual cameras and synchronized recording

Two cameras: `head_camera` (on the robot head) and `third_person` (follow view).
Newton runs the physics; a separate EGL subprocess receives Newton state and uses
MuJoCo only for rendering (no MuJoCo physics step), so the Newton window's OpenGL
context is not touched. Default 640x400 at a 10 FPS target; ZMQ binds only
`127.0.0.1:5555`.

Nothing is recorded until `R` is pressed. `R` starts recording both RGB streams and the
synchronized state; `R` again finalizes the episode. Closing the window also finalizes
the current recording. `sim` and `record` both support `R`; `record` only adds a custom
output directory. `bash run.sh camera` is an extra debugging viewer.

```text
datasets/<task>/episode_<datetime>_<id>/
├── metadata.json      # format, cameras, joint and actuator order
├── head_camera.mp4    # head RGB video
├── third_person.mp4   # third-person RGB video
├── states.jsonl       # per-frame timestamps, qpos, qvel, tau, camera poses
├── depth/000000.npz   # only when depth is enabled
└── summary.json       # frame counts, errors, clean shutdown flag
```

- Video, depth and state of a frame come from the same Newton snapshot.
- `qpos` uses the original MJCF order, root quaternion in wxyz; the root angular
  velocity in `qvel` is expressed in the local frame.
- `tau` is the PD command applied in the previous step, not a force sensor reading.
- `sim_time` is simulation time; `wall_time` / `monotonic_time` are sampling clocks.
  `sim_time` may restart at zero after a reset; use `segment` to tell segments apart.
- Index gaps and `dropped_before` mark snapshots dropped when rendering falls behind;
  the physics loop never blocks on rendering.
- MP4 files play at the nominal frame rate; use `states.jsonl` for exact timing.
  A clean exit may drop a few queued snapshots; written frames stay index-aligned.
- Videos are H.264 (`libx264`, `veryfast`, CRF 23, `yuv420p`), encoded in the camera
  subprocess with the bundled `runtime/ffmpeg/` binary (`SONIC_FFMPEG` overrides it).
  This is CPU encoding, not NVENC. If the process is killed, an MP4 may be left
  unfinalized.

The format is not LeRobot and needs a separate conversion for training. Joint states are
simulation ground truth, not real sensor data.

Optional settings (set before launch):

```bash
export NEWTON_CAMERA_PORT=5556
export NEWTON_CAMERA_FPS=10
export NEWTON_RECORD_DEPTH=0  # RGB only by default; set to 1 to save depth
```

## D455 RGB intrinsics

Config: `configs/cameras/d455_rgb_nominal.json`. `fx` and `fy` are derived from the
nominal D455 RGB FOV of 90x65 degrees at 1280x800
([RealSense specs](https://www.realsenseai.com/compare-depth-cameras/)), with the
principal point at the image center. This is not a factory calibration of any device.

The render is the 1280x800 model scaled down to 640x400 (not a native D455 stream
mode). Output intrinsics:

```text
K = [[320.0,   0.0,          320.0],
     [  0.0, 313.9371154235, 200.0],
     [  0.0,   0.0,            1.0]]
```

The capture process overrides the model's `fovy` with this config; the third-person
camera stays an observer view. Projection is an undistorted pinhole, so compare against
undistorted real images. The head mount pose is not calibrated against a real D455.
K, resolution, source and calibration status are written to `metadata.json` and to the
preview messages.

To use measured intrinsics, copy the JSON, replace `width/height/fx/fy/cx/cy`, and set
`calibration_status` to the actual source (for example `device_factory_calibration`).
`output_width/output_height` set the simulated output size; intrinsics are scaled to
match.

```bash
export NEWTON_RGB_PROFILE=/path/to/your_d455_rgb.json
bash run.sh record
```

Exposure, noise, rolling shutter and lens distortion are not simulated.

## Native SONIC v1.1 ankle tuning

The simulation control panel applies the official v1.1 ankle-pitch settings through
the native controller: `--motor-kp-scale 4,10=1.5 --motor-kd-scale 4,10=1.5`.
Indices are hardware motor indices. Other decoder variants keep their original
gains. The native executable and `gear_sonic_deploy/deploy.sh` accept these flags
explicitly; without them gains stay unscaled. Gains are applied to policy motor
commands, preserving the upstream initialization behavior.

The native implementation is backported from NVlabs/GR00T-WholeBodyControl
revision `087f9ac01d46f6d8e4d0b73c01ae64799f292a38` (`motor_gain_scaling.hpp/.cpp`).
See [official settings](https://huggingface.co/nvidia/GEAR-SONIC#sonic-v11-inference).
