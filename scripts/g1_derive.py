"""Build the task files the asset library leaves out because they follow exactly from files it does store.

scripts/g1.sh runs this after installing the library and the simulator environment. Only missing files are
built, on the CPU, and each build reproduces the evaluated file byte for byte:

  A12 room geometry     assets/scenes/project/kosmo_*/collision.usdc
                        (evaluation/task_suites/parcel/build_scans.py, from the installed environment meshes)
  A20 / B5 floor layers assets/scenes/project/humanworld_*_{a20,b5}_flat/collision.usdc
                        (evaluation/runners/basket_generalization_scenes.py --collision-only, from each scan's
                        collisions.usdc in cache/humanworld_scenes)
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FLOORS = ('a20', 'b5')


def floor_layers():
    from evaluation.runners.fetch_humanworld_collisions import ROOMS
    return [f'assets/scenes/project/humanworld_{sid}_{floor}_flat/collision.usdc'
            for sid in ROOMS for floor in FLOORS]


def missing(names):
    return [n for n in names if not (ROOT / n).is_file() or not (ROOT / n).stat().st_size]


def main() -> int:
    sys.path[:0] = [str(ROOT), str(ROOT / 'src'), str(ROOT / 'evaluation/runners')]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path[:3]), PXR_WORK_THREAD_LIMIT='1')
    from evaluation.task_suites.parcel.assets import _scans
    _scans(ROOT.resolve(), check_only=False)
    absent = missing(floor_layers())
    if absent:
        print(f'Building {len(absent)} A20 / B5 floor collision layers', flush=True)
        subprocess.run([sys.executable, '-B', str(ROOT / 'evaluation/runners/basket_generalization_scenes.py'),
                        '--collision-only', '--task', 'all'], cwd=ROOT, env=env, check=True)
    absent = missing(floor_layers())
    if absent:
        print('Not built: ' + ', '.join(absent), file=sys.stderr)
        return 1
    print('Derived task files ready')
    return 0


if __name__ == '__main__':
    sys.exit(main())
