"""Fetch the HumanWorld collision layers of the A20 / B5 E rooms, all Kosmo rooms.
The E rooms come from the 25 Kosmo environments: 003 / 080 / 085 are kosmo 12_003 / 10_080 / 04_085, and
cases E001-E010, E021-E030 use kosmo 03_079 and 11_002 (configs/examples/humanworld_kosmo_e_rooms.json). The kosmo splats draw each room (assets/scenes/project/
humanworld_<id>_<task>_flat/visual.usda); the registered collision layers are derived from each scan's own
collisions.usdc, which the asset library installs at cache/humanworld_scenes/usd/<id>/collisions.usdc; a file
already in place is kept. Then rebuild the collision layers:
    .venv_sim/bin/python evaluation/runners/fetch_humanworld_collisions.py
    .venv_sim/bin/python evaluation/runners/basket_generalization_scenes.py --collision-only --task all
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROOMS = ('003', '080', '085', '079', '002')


def main():
    sys.path.insert(0, str(ROOT))
    from evaluation.hb_eval.assets import install_release_file, release_record
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--room', choices=ROOMS, action='append', help='default: all five')
    args = parser.parse_args()
    for sid in args.room or ROOMS:
        target = ROOT / f'cache/humanworld_scenes/usd/{sid}/collisions.usdc'
        if target.is_file() and target.stat().st_size:
            print(f'{sid}: using {target.relative_to(ROOT)}')
            continue
        relative = target.relative_to(ROOT).as_posix()
        record = release_record(relative)
        if record is not None:
            install_release_file(relative, record, root=ROOT, offline=os.environ.get('HB_OFFLINE') == '1')
            print(f'{sid}: {relative} from the asset library')
            continue
        raise SystemExit(f'{sid}: {relative} is not in the asset library; place it there')


if __name__ == '__main__':
    main()
