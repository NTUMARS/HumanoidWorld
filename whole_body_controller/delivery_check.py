"""Check the installed controller and native libraries without starting DDS control."""

import importlib
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
if Path(sys.prefix).resolve() != root / '.venv_newton312':
    raise SystemExit(f"Unexpected controller environment {sys.prefix}")
for name in ('gear_sonic', 'unitree_sdk2py', 'cyclonedds', 'newton', 'warp', 'mujoco', 'tkinter', 'cv2', 'zmq', 'msgpack', 'msgpack_numpy'):
    module = importlib.import_module(name)
    location = Path(module.__file__).resolve()
    if not location.is_relative_to(root):
        raise SystemExit(f"Unexpected {name} module at {location}")
    print(f'OK {name}: {location.relative_to(root)}')

# A locally built wheel can retain the build host's fallback path. Check the
# shared object loaded by CycloneDDS 0.10.2 with the current CYCLONEDDS_HOME.
from cyclonedds.internal import DDS
library_path = Path(DDS._dll_handle._name).resolve()
expected = root / "runtime/cyclonedds/lib/libddsc.so"
if not library_path.is_relative_to(root) or not library_path.samefile(expected):
    raise SystemExit(f"Unexpected CycloneDDS library {library_path}, expected {expected}")
print(f"OK CycloneDDS runtime: {library_path.relative_to(root)}")

for relative in (
    'gear_sonic_deploy/policy/sonic_v1_1/model_encoder.onnx',
    'gear_sonic_deploy/policy/sonic_v1_1/model_decoder.onnx',
    'gear_sonic_deploy/planner/target_vel/V2/planner_sonic.onnx',
):
    path = root / relative
    if not path.is_file() or path.stat().st_size <= 1024 * 1024:
        raise SystemExit(f"Missing or incomplete model {relative}")
    print(f'OK model: {relative}')

binary = root / 'gear_sonic_deploy/target/release/g1_deploy_onnx_ref'
result = subprocess.run(['ldd', str(binary)], capture_output=True, text=True, check=True)
if 'not found' in result.stdout:
    raise SystemExit(result.stdout)
for line in result.stdout.splitlines():
    name, separator, resolved = line.strip().partition(' => ')
    if separator and name.startswith(('libonnxruntime.', 'libnvinfer.', 'libnvonnxparser.', 'libddsc.')):
        location = Path(resolved.rsplit(' (', 1)[0]).resolve()
        if not location.is_relative_to(root):
            raise SystemExit(f"Unexpected {name} at {location}")
print('PASS: packaged imports, models and controller linkage. GPU/display checked separately.')
