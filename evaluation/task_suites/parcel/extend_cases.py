"""Extend the published A11 and A12 case lists to the standard 350 (plain 50, A 100, B-E 50 each).

    python -m evaluation.task_suites.parcel.extend_cases [--check]

Published rows keep their IDs, seeds and recorded starts. Added rows continue their category's numbering and have
``"start": "live"`` (live_start.py). The seed blocks are those of the published lists:

    scene seed      base + 0 plain, 50 A, 150 B, 200 C, 250 D, 300 E, plus the index in the category
    layout index    0-49 for plain, A, C, D and E (the same 50 layouts), 50-99 for B (held out)
    inference seed  base + the layout index

A12 layout seeds are 1130000 + the layout index. A11 draws 1120000 + index + 100 k for k = 0, 1, ... and takes the first
layout inside A11_REGION. That rule reproduces every published A11 layout.
"""
import argparse
import json
from pathlib import Path

from .live_start import is_live

SUITES = Path(__file__).resolve().parents[1]
COUNTS = dict(plain=50, A=100, B=50, C=50, D=50, E=50)
OFFSET = dict(plain=0, A=50, B=150, C=200, D=250, E=300)
LISTS = dict(A11=(SUITES / 'a11/cases.json', 1110000, 3110000), A12=(SUITES / 'parcel/cases.json', 1120000, 3120000))
A11_REGION = dict(robot_x_m=(-.30, 0.), robot_y_m=(-.05, .30), robot_yaw_deg=(-20., 20.),
                  parcel_x_m=(-.05, .045), parcel_y_m=(-.035, .035))
# A11's randomization ranges and the IDs its layout random stream is keyed on (its published task configuration)
A11_LAYOUT = dict(
    id='a100', scene='task_scan_040',
    layout=dict(robot_start=dict(position_xy_m=[0.2250275751932902, -1.7055391492082472], yaw_deg=-7.035482300750174),
                add_instances=[dict(name='parcel', asset_id='object:project:small_box_scan_001_scale_080',
                                    loader='rigid_usd', position_m=[0.622664, -1.92, 0.737],
                                    rotation_deg=[0., 0., 0.])]),
    randomization=dict(limits=dict(object_xy_m=.06, robot_xy_m=.3),
                       L1=dict(objects=dict(parcel=dict(xy_m=[.06, .06], yaw_deg=0.))),
                       L3=dict(robot=dict(xy_m=[.3, .3], yaw_deg=20.))))


def a11_layout_seed(index):
    from humanoid_newton.env.seed import resolve_episode

    for k in range(1000):
        seed = 1120000 + index + 100 * k
        values = resolve_episode(A11_LAYOUT, seed, ['L1', 'L3'])['values']
        robot, parcel = values['L3'], values['L1']['parcel']
        drawn = (robot['dx_m'], robot['dy_m'], robot['dyaw_deg'], parcel['dx_m'], parcel['dy_m'])
        if all(low <= x <= high for x, (low, high) in zip(drawn, A11_REGION.values(), strict=True)):
            return seed
    raise ValueError(f'No A11 layout for index {index}')


def extended(task, published):
    _, scene_base, inference_base = LISTS[task]
    rows = list(published)
    for category, count in COUNTS.items():
        own = [row for row in published if row['category'] == category]
        variants = list(dict.fromkeys(row['variant'] for row in own))
        for n in range(len(own), count):
            index = n % 50 + (50 if category == 'B' else 0)
            rows.append(dict(
                case_id=f'{category}-{n + 1:03d}', category=category, variant=variants[n % len(variants)],
                scene_seed=scene_base + OFFSET[category] + n,
                layout_seed=a11_layout_seed(index) if task == 'A11' else 1130000 + index,
                inference_seed=inference_base + index, start='live'))
    if task == 'A11':  # its list is in category order, A12's keeps the published trials in front
        rows.sort(key=lambda row: list(COUNTS).index(row['category']))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check', action='store_true', help='compare with the committed lists')
    args = parser.parse_args()
    for task, (path, *_) in LISTS.items():
        old = json.loads(path.read_text())
        rows = extended(task, [row for row in old if not is_live(row)])
        if args.check:
            if rows != old:
                raise SystemExit(f'{path} differs from the generated list')
        else:
            path.write_text(json.dumps(rows, indent=2) + '\n', newline='\n')
        print(task, len(rows), 'cases,', sum(map(is_live, rows)), 'with a live start')


if __name__ == '__main__':
    main()
