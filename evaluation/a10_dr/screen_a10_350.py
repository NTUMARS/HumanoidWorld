"""Screen B (wide spatial layout) and E (cross-scene) seeds on CPU, before any rollout.

    python evaluation/a10_dr/screen_a10_350.py B|E

A seed is feasible when (1) the task randomization resolves it (its own rejection: robot-to-trolley minimum
distance, object spacing; up to 50 L1 redraws), (2) the alignment box finds a non-overlapping placement
(fixed_object_placement, as at reset), and (3) the sampled trolley footprint, the robot's 0.5 x 0.5 m start
footprint and the placed box do not overlap the room's registered occupancy or each other (initial XY check,
as fixed_object_placement does; not a trajectory audit). Writes screen_b.json / screen_e.json.
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
from humanoid_newton.env.seed import resolve_episode  # noqa: E402
from humanoid_newton.runtime.fixed_object_placement import (_asset_bounds, _transform_bounds, overlapping,  # noqa: E402
                                                            placement_obstacles, resolve_fixed_alignment)
import gen_a10_350 as gen  # noqa: E402

ROBOT_HALF_M = .25


def check(config, seed, obstacles):
    record = dict(seed=seed)
    try:
        episode = resolve_episode(config, seed, ['L1', 'L3'])
    except ValueError as error:
        return dict(record, feasible=False, reason=f'randomization: {error}'[:300])
    record['attempts'] = resolve_attempts(config, seed)
    try:
        resolved = resolve_fixed_alignment(config, seed, ('L1', 'L3'))
    except ValueError as error:
        return dict(record, feasible=False, reason=f'box placement: {error}'[:300])
    trolley_item = config['layout']['add_instances'][0]
    trolley = episode['free_bodies'].get('trolley', trolley_item)
    scale = float(trolley_item.get('scale', 1.))
    trolley_bounds = _transform_bounds(_asset_bounds(trolley_item['asset_id']) * scale, trolley['position_m'],
                                       trolley['rotation_deg'])
    robot_xy = np.asarray(episode['robot_start']['position_xy_m'])
    robot_bounds = np.array([[*(robot_xy - ROBOT_HALF_M), 0.], [*(robot_xy + ROBOT_HALF_M), 1.3]])
    box_bounds = np.asarray(resolved['expert']['resolved_alignment_placement']['world_bounds_m'])
    room = [(n, b) for n, b in obstacles if n not in ('trolley', 'alignment_box')]
    hits = dict(trolley=overlapping(trolley_bounds, room), robot=overlapping(robot_bounds, room + [('trolley', trolley_bounds),
                                                                                                   ('box', box_bounds)]),
                box=overlapping(box_bounds, [('trolley', trolley_bounds)]))
    distance = float(math.dist(robot_xy, trolley['position_m'][:2]))
    record.update(robot_xy=robot_xy.round(3).tolist(), robot_yaw_deg=round(episode['robot_start']['yaw_deg'], 2),
                  trolley_xy=[round(v, 3) for v in trolley['position_m'][:2]], robot_trolley_distance_m=round(distance, 3),
                  box_xy=[round(v, 3) for v in resolved['expert']['resolved_alignment_placement']['position_m'][:2]],
                  overlaps={k: v[:4] for k, v in hits.items() if v})
    record['feasible'] = not record['overlaps']
    if not record['feasible']:
        record['reason'] = 'footprint overlap'
    return record


def resolve_attempts(config, seed):
    from humanoid_newton.runtime.task_randomization import resolve_task_episode
    from humanoid_newton.env.registry import layout_task, load_scene_config
    result = resolve_task_episode(load_scene_config(config['scene']), layout_task(config), seed=seed, levels=['L1', 'L3'])
    return dict(attempts=result['task_episode']['attempts'], rejections=result['task_episode']['rejections'])


def screen_b():
    config = gen.b_config()
    obstacles = placement_obstacles(config, 'alignment_box')
    records, selected = [], []
    seed = gen.BASE_SEED
    while len(selected) < 50 and seed < gen.BASE_SEED + 400:
        seed += 1
        record = check(config, seed, obstacles)
        records.append(record)
        if record['feasible']:
            selected.append(seed)
    first = sum(1 for r in records if r.get('attempts') and r['attempts']['attempts'] == 1)
    summary = dict(tried=len(records), feasible=len(selected), feasible_fraction=round(len(selected) / len(records), 3),
                   first_draw_accepted=first, first_draw_fraction=round(first / len(records), 3),
                   min_object_distance_m=gen.B_MIN_DISTANCE_M,
                   reasons={r['reason']: sum(1 for x in records if x.get('reason') == r['reason'])
                            for r in records if not r['feasible']})
    json.dump(dict(summary=summary, selected=selected, records=records), (HERE / 'screen_b.json').open('w'), indent=1)
    print(json.dumps(summary, indent=1))


def screen_e():
    matrix = json.loads((REPO / gen.E_MATRIX).read_text())
    n_scenes = len(matrix['scenes'])
    selected, records, summary = {}, {}, {}
    for j, scene_id in enumerate(sorted(matrix['scenes'])):
        per_scene = 50 // n_scenes + (j < 50 % n_scenes)   # 50 rows in all
        start = sum(50 // n_scenes + (i < 50 % n_scenes) for i in range(j))
        config = gen.e_config(scene_id)
        obstacles = placement_obstacles(config, 'alignment_box')
        order = [gen.SEEDS[(start + i) % 50] for i in range(50)]
        selected[scene_id], records[scene_id] = [], []
        for seed in order:
            record = check(config, seed, obstacles)
            records[scene_id].append(record)
            if record['feasible']:
                selected[scene_id].append(seed)
            if len(selected[scene_id]) == per_scene:
                break
        summary[scene_id] = dict(tried=len(records[scene_id]), feasible=len(selected[scene_id]),
                                 substituted=[r['seed'] for r in records[scene_id] if not r['feasible']],
                                 reasons=sorted({r.get('reason', '') for r in records[scene_id] if not r['feasible']}))
        print(scene_id, json.dumps(summary[scene_id]), flush=True)
    json.dump(dict(summary=summary, selected=selected, records=records), (HERE / 'screen_e.json').open('w'), indent=1)


if __name__ == '__main__':
    dict(B=screen_b, E=screen_e)[sys.argv[1]]()
