"""fetch_079_scene.py: the cleared dining table of the 079 scene the a8 scene (assets/scenes/project/hws_079_a8) is built on.

    .venv_sim/bin/python evaluation/runners/task_data/a8/tools/fetch_079_scene.py

The scan itself is kosmo_assets environments/03_079_residential_interior/gaussian.usdz (asset group rooms:079, fetched
by evaluation/run.py --fetch): the same capture and frame as the HF task-scenes scenes_clean/079 the
evaluation used (environment rule: rooms only from the 25 kosmo environments). When it is missing, this
builds the scene's git-ignored splat_cleanup.usdc with table_clean_079.py (the cleared table top) and checks its hidden
count (22,141 on both the task-scenes and the kosmo capture).
"""
from pathlib import Path
import re
import subprocess
import sys

REPO = Path(__file__).resolve().parents[5]
SCAN = REPO/'assets/external/kosmo_assets/environments/03_079_residential_interior/gaussian.usdz'
SCENE = REPO/'assets/scenes/project/hws_079_a8'
HIDDEN = 22141  # splats table_clean_079.py hides in the evaluated scene


def main():
    if not SCAN.is_file():
        raise SystemExit(f'missing {SCAN}: run evaluation/run.py --task a8 --fetch')
    if (SCENE/'splat_cleanup.usdc').is_file():
        print(f'present: {SCENE/"splat_cleanup.usdc"}')
        return
    log = subprocess.run([sys.executable, str(Path(__file__).with_name('table_clean_079.py')), str(SCENE)], cwd=REPO,
                         capture_output=True, text=True, check=True).stdout
    hidden = int(re.search(r'splats hidden (\d+)', log).group(1))
    if hidden != HIDDEN:
        (SCENE/'splat_cleanup.usdc').unlink()
        raise SystemExit(f'splat_cleanup.usdc: {hidden} splats hidden, the evaluated scene hides {HIDDEN}')
    print(f'built: {SCENE/"splat_cleanup.usdc"} ({hidden} splats hidden)')



if __name__ == '__main__':
    main()
