# Newton + SONIC + INSPIRE (simulation)

For the packaged runtime, follow [DELIVERY_README.md](DELIVERY_README.md) and launch
`bash run.sh sim`: one window, `9` starts, WASD drives, Space stops, `R` toggles
recording. Controller layout, controls and troubleshooting:
[whole_body_controller/README.md](whole_body_controller/README.md).

CUDA Graph is enabled by default for the standalone Newton simulator. To debug without
it, run `NEWTON_CUDA_GRAPH=0 bash run.sh sim`.

## Building from source

SONIC v1.1 encoder/decoder, observation config and the V2 target-velocity planner are
Git LFS objects (`git lfs pull`). TensorRT engine caches are not included; they are
built on the target GPU at first run. Keep the upstream code and model licenses.

Tested with Linux/X11, an NVIDIA GPU, Python 3.12, Newton 1.5.1, Warp 1.17.0,
MuJoCo/MuJoCo-Warp 3.11.0 and CycloneDDS 0.10.2. Install `uv`, a compatible NVIDIA
driver, native CycloneDDS, TensorRT, ONNX Runtime and the SONIC C++ build prerequisites
first (see the upstream quickstart).

```bash
export CYCLONEDDS_HOME=/path/to/cyclonedds/install
bash install_scripts/install_newton_sim.sh   # creates .venv_newton312

cd gear_sonic_deploy
export TensorRT_ROOT=/path/to/TensorRT
just build
cd ..
```

Use `.venv_newton312` for the Unitree DDS bridge (not a Python 3.13 environment). A
desktop display and Python Tk are required. Add the TensorRT, ONNX Runtime and CUDA
library directories of the host to `LD_LIBRARY_PATH`.

## Launchers

```bash
bash run_newton_sonic_drive.sh      # same as: bash whole_body_controller/run.sh drive
bash run_newton_sonic_keyboard.sh   # original SONIC terminal keyboard mode
```

Close any previous SONIC/Newton instance first. DDS runs on the loopback interface `lo`
only; do not substitute a real robot interface.

## Logs

```bash
tail -n 100 newton_sonic.log
```

## Configured project scenes

From the parent project root:

```bash
bash whole_body_controller/run.sh sim --task kitchen_walk --record --tasks kitchen_walk
```

This uses the framework environment and the same operator panel.
