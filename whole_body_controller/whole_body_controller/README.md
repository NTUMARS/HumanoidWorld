# Whole Body Controller

For the packaged runtime, follow [DELIVERY_README.md](../DELIVERY_README.md): run
`bash run.sh sim` from the package root; `9` releases the robot, WASD drives, Space
stops, `R` toggles recording. No `]` or Enter is needed.

This folder holds the launch scripts and user input for the whole-body controller:
**SONIC v1.1 + Newton 1.5.1 + G1 29-DoF body + INSPIRE hands**, simulation only. The
model files do not state the G1 hardware revision.

## Layout

```text
whole_body_controller/
├── README.md
├── run.sh                  # entry point
└── sonic/
    ├── run.sh              # model checks, Newton/SONIC launch and cleanup
    ├── control_panel.py    # single-window operator UI with camera previews
    ├── drive_keyboard.py   # key state to SONIC keyboard commands (speed, heading)
    ├── recording_cli.py    # allocates datasets/<task>/ before launching the panel
    └── deployment_args.py  # version-specific native controller flags
```

The underlying components keep the upstream layout and are reused in place:

| Component | Path |
| --- | --- |
| SONIC C++ controller and deploy script | `gear_sonic_deploy/` |
| Newton physics backend | `gear_sonic/utils/newton_sim/base_sim.py` |
| DDS bridge and elastic band | `gear_sonic/utils/mujoco_sim/unitree_sdk2py_bridge.py` |
| G1 + INSPIRE control config | `gear_sonic/utils/mujoco_sim/wbc_configs/g1_29dof_sonic_model12_inspire.yaml` |
| MJCF, meshes and terrain | `gear_sonic/data/robot_model/model_data/g1/` |
| Simulation environment installer | `install_scripts/install_newton_sim.sh` |

Control loop: operator UI -> SONIC keyboard input -> planner/SONIC policy -> DDS LowCmd
-> Newton joint PD and MuJoCo-Warp physics -> DDS LowState -> SONIC.

## Models

Git LFS objects (`git lfs pull`):

- `gear_sonic_deploy/policy/sonic_v1_1/model_encoder.onnx`
- `gear_sonic_deploy/policy/sonic_v1_1/model_decoder.onnx`
- `gear_sonic_deploy/policy/sonic_v1_1/observation_config.yaml`
- `gear_sonic_deploy/planner/target_vel/V2/planner_sonic.onnx`

Virtual environments, system libraries, TensorRT engine caches and logs are not in Git.
TensorRT caches are GPU specific; do not reuse them across GPUs.

## Install and build

Requirements: Linux desktop display, NVIDIA GPU and driver, `uv`, native CycloneDDS,
TensorRT, ONNX Runtime and the SONIC C++ build dependencies (see the
[upstream quickstart](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/docs/source/getting_started/quickstart.md)). The install script
does not install system dependencies.

```bash
export CYCLONEDDS_HOME=/path/to/cyclonedds/install
bash install_scripts/install_newton_sim.sh

export TensorRT_ROOT=/path/to/TensorRT
export LD_LIBRARY_PATH="$TensorRT_ROOT/lib:/path/to/onnxruntime/lib:/path/to/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd gear_sonic_deploy
just build
cd ..
```

The simulation environment is `.venv_newton312`: Python 3.12, Newton 1.5.1,
Warp 1.17.0, MuJoCo/MuJoCo-Warp 3.11.0, CycloneDDS 0.10.2. Do not use a Python 3.13
environment for Unitree DDS. The UI needs Tk and a working display.

## Launch

Close any previous SONIC/Newton instance so no two programs share the same DDS topics.
From the package root:

```bash
bash whole_body_controller/run.sh   # same as: bash whole_body_controller/run.sh drive
```

This starts Newton on flat ground (offscreen), the SONIC C++ controller and the control
panel. DDS uses the loopback interface `lo` only; never point it at a real robot
interface.

1. Wait until the panel says the robot is ready (model loading can be slow). The panel
   enters policy control by itself.
2. Press `9` once (or click the start button) to release the elastic band. The planner
   starts automatically.
3. Hold W/S to walk.

## Controls

| Key / event | Behavior |
| --- | --- |
| Hold W/S | Forward/back; target speed ramps from 0.2 to at most 0.8 m/s |
| Release W/S | Target drops by 0.1 m/s every 0.2 s, then a stop command is sent |
| A/D alone, at rest | Heading change of 30 degrees, at most once per 0.4 s, no forward command |
| W/S + A/D | Turn while walking, also while slowing down |
| A+D together | Cancel each other |
| Space | Stop; takes priority over movement keys |
| Forward to backward | Brakes to zero, then accelerates in reverse |
| Panel loses focus | Clears held keys and sends stop |
| R | Start/stop recording (does not stop motion) |

Speeds are target speeds, not measured speeds. From full speed, the stop command goes
out about 1.2 s after release; the robot then needs time to settle. A/D at rest sends
discrete heading requests; the robot may not finish turning within that interval.

To exit, stop with Space, then close the panel; the script ends the SONIC and Newton
processes it started. This is not a safety-certified controller: focus-loss protection
is not a process watchdog, and a hung process cannot keep sending stop commands. Use
in simulation only.

## Terminal mode

```bash
bash whole_body_controller/run.sh terminal
```

Answer `y` to `Proceed with deployment? [Y/n]`. Wait for `Init Done`, press `]` in the
terminal, press `9` once in the Newton window, then press Enter and `1` in the terminal
and drive with WASD; `R` stops, `O` exits. Terminal mode has no key-release events, so
releasing W does not stop the robot.

Equivalent legacy entry points (do not run two at once):

```bash
bash run_newton_sonic_drive.sh
bash run_newton_sonic_keyboard.sh
```

## Troubleshooting

```bash
tail -n 100 newton_sonic.log
bash whole_body_controller/run.sh --help
.venv_newton312/bin/python -c 'import tkinter; import newton; import cyclonedds'
```

- Model files are three-line LFS pointers: run `git lfs pull`.
- Missing controller binary: run `just build` in `gear_sonic_deploy`.
- Shared library not found: check `TensorRT_ROOT` and `LD_LIBRARY_PATH`.
- No window or Tk error: check the desktop session, `DISPLAY` and Python Tk.
- Robot stays suspended: wait for policy control, then press `9` to release the band.
- Robot does not walk: check that the planner started and the panel has keyboard focus.
- DDS errors at startup: use `.venv_newton312`, make sure no other instance runs, and
  both sides use `lo`.
- Graphics segfault: keep the early PyOpenGL import in the backend; check the driver and
  graphics stack.

Validation: SONIC + DDS + Newton walked about 1.09 m on flat ground and stopped stably.
INSPIRE hands are wired in, but the driving keys do not control grasping.
