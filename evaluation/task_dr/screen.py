"""Screen the B (wide spatial layout) seeds of a task suite on CPU, before any rollout.

    python evaluation/task_dr/screen.py <suite folder> [--object NAME] [--min-distance M] [--count 50]

A seed is kept when (1) the task randomization resolves it, (2) the robot's 0.5 x 0.5 m start footprint is clear
of the room's collision boxes (0.15-1.4 m high) and (3) the robot starts at least --min-distance from --object.
An initial-layout check, as evaluation/a10_dr/screen_a10_350.py; not a trajectory audit. Writes screen_b.json.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO/'src'))
from humanoid_newton.env.seed import resolve_episode  # noqa: E402

ROBOT_HALF_M = .25


def room_boxes(scene_id):
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(REPO/f'assets/scenes/project/{scene_id}/collision.usda'))
    boxes = []
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Cube) and prim.GetName().startswith('obstacle'):
            t = np.array(prim.GetAttribute('xformOp:translate').Get(), float)
            s = np.array(prim.GetAttribute('xformOp:scale').Get(), float)
            if t[2] + s[2]/2 > .15 and t[2] - s[2]/2 < 1.4:
                boxes.append(np.r_[t[:2] - s[:2]/2, t[:2] + s[:2]/2])
    if not boxes:
        raise RuntimeError(f'{scene_id}: no obstacle boxes in collision.usda (a mesh collision needs its own screen)')
    return np.array(boxes)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('suite', type=Path)
    parser.add_argument('--object', default=None, help='Layout instance the robot must keep its distance from')
    parser.add_argument('--min-distance', type=float, default=0.8)
    parser.add_argument('--count', type=int, default=50)
    parser.add_argument('--seed-base', type=int, default=2026121000)
    parser.add_argument('--candidates', type=int, default=400)
    args = parser.parse_args()
    config = json.loads((args.suite/'task_configs/b_wide.json').read_text())
    boxes = room_boxes(config['scene'])
    records, selected = [], []
    for seed in range(args.seed_base + 1, args.seed_base + 1 + args.candidates):
        record = dict(seed=seed)
        try:
            episode = resolve_episode(config, seed, ['L1', 'L3'])
        except ValueError as error:
            records.append(dict(record, feasible=False, reason=f'randomization: {error}'[:300]))
            continue
        xy = np.asarray(episode['robot_start']['position_xy_m'], float)
        lo, hi = xy - ROBOT_HALF_M, xy + ROBOT_HALF_M
        hits = int(np.sum((boxes[:, 0] < hi[0]) & (boxes[:, 2] > lo[0]) & (boxes[:, 1] < hi[1]) & (boxes[:, 3] > lo[1])))
        record.update(robot_xy=xy.round(3).tolist(), robot_yaw_deg=round(float(episode['robot_start']['yaw_deg']), 2),
                      room_boxes_under_robot=hits)
        ok = hits == 0
        if args.object:
            item = episode['free_bodies'].get(args.object) or next(
                i for i in config['layout']['add_instances'] if i['name'] == args.object)
            distance = float(math.dist(xy, item['position_m'][:2]))
            record.update(object_xy=[round(float(v), 3) for v in item['position_m'][:2]], object_distance_m=round(distance, 3))
            ok = ok and distance >= args.min_distance
        record['feasible'] = bool(ok)
        records.append(record)
        if ok:
            selected.append(seed)
        if len(selected) >= args.count:
            break
    out = dict(config='task_configs/b_wide.json', rule='randomization resolves; robot footprint clear of the room; '
               f'robot >= {args.min_distance} m from {args.object}', candidates=len(records), selected=selected,
               records=records)
    (args.suite/'screen_b.json').write_text(json.dumps(out, indent=1) + '\n')
    print(f'{args.suite.name}: {len(selected)} of {len(records)} candidates kept')
    return 0 if len(selected) >= args.count else 1


if __name__ == '__main__':
    raise SystemExit(main())
