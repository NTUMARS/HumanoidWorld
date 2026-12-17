"""Deterministic A7 ordinary and five-category evaluation case definitions.

These are planned initial conditions, not evidence of executed evaluations.
The physical runner must apply every field and report the effective values.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import random

from ..room_layouts import variant_for

MASTER_SEED = 42
MODELS = ('GR00T', 'Psi0', 'FastWAM', 'ACT', 'FM-DiT')
CATEGORY_COUNTS = {'A': 100, 'B': 50, 'C': 50, 'D': 50, 'E': 50}


def _case(case_id, category, slot, repeat):
    scene_seed = int.from_bytes(hashlib.sha256(f'a7:{MASTER_SEED}:{case_id}'.encode()).digest()[:4], 'big') & 0x7fffffff
    rng = random.Random(scene_seed)
    robot = {'x_m': rng.uniform(-.1, .1), 'y_m': rng.uniform(-.1, .1), 'yaw_deg': rng.uniform(-20., 20.)}
    door_baseline = rng.uniform(80., 100.)
    variant = {'kind': 'normal'}
    if category == 'A':
        kind = ('normal', 'lighting', 'color', 'adjacent_left_right_door_open', 'wood', 'gray',
                'overexposure', 'noise_3', 'blur_3', 'head_pitch_plus5')[slot-1]
        variant = {'kind': kind}
        if slot == 4:
            variant.update(initial_angle_deg=90., target_door_unchanged=True)
        if slot == 5:
            variant['roughness'] = .6
        if slot == 6:
            variant.update(rgb=[.32, .32, .32], roughness=.6)
        if slot == 10:
            variant['pitch_deg'] = 5.
    elif category == 'B':
        sign = 1 if slot % 2 else -1
        if slot <= 4:
            robot['x_m' if slot <= 2 else 'y_m'] = sign * rng.uniform(.15, .25)
        elif slot <= 6:
            robot['yaw_deg'] = sign * rng.uniform(20., 30.)
        elif slot <= 8:
            variant = {'kind': 'cabinet_translation', 'y_m': rng.uniform(.05, .10),
                       'move_visual_and_collision': True, 'neighbor_unchanged': True}
        else:
            sign = -1 if slot == 9 else 1
            variant = {'kind': 'initial_door_angle_offset', 'offset_deg': sign * rng.uniform(10., 20.)}
    elif category == 'C':
        variant = ({'kind': 'door_dimensions', 'right_width_scale': 1.1, 'left_width_scale': .9}
                   if slot <= 5 else {'kind': 'door_dimensions', 'right_height_scale': .9})
        variant['update_visual_collision_mass_inertia'] = True
    elif category == 'D':
        shoulder, elbow = ((5., 0.) if slot <= 2 else (-5., 0.) if slot <= 4 else
                           (0., 5.) if slot <= 6 else (0., -5.) if slot <= 8 else (-3., 3.))
        variant = {'kind': 'initial_arm_offset', 'right_shoulder_pitch_deg': shoulder, 'right_elbow_deg': elbow}
    elif category == 'E':
        variant = variant_for('A7', slot)
    effective_door = door_baseline + variant.get('offset_deg', 0.)
    return {'case_id': case_id, 'category': category, 'slot': slot, 'repeat': repeat,
            'scene_seed': scene_seed, 'inference_seed': MASTER_SEED, 'robot_offset': robot,
            'door_baseline_deg': door_baseline, 'target_door_initial_deg': effective_door,
            'variant': variant, 'duration_s': 30}


def ordinary_cases(*, count=50):
    cases = [_case(f'normal_{n:03d}', 'ordinary', 0, n) for n in range(1, count + 1)]
    manifest = Path(__file__).with_name('ordinary_20261128.json')
    rows = json.loads(manifest.read_text(encoding='utf-8'))
    if len(rows) != 50 or [row['index'] for row in rows] != list(range(50)):
        raise ValueError('Expected the complete historical A7 ordinary case manifest')
    for case, row in zip(cases, rows):
        offset = {'x_m': float(row['x']), 'y_m': float(row['y']), 'yaw_deg': float(row['yaw'])}
        angle = float(row['door'])
        seed = int(row['scene_seed'])
        if not (0 <= seed < 2**63 and 80 <= angle <= 100
                and abs(offset['x_m']) <= .10 and abs(offset['y_m']) <= .10
                and abs(offset['yaw_deg']) <= 20):
            raise ValueError(f'Invalid historical A7 start at index {row["index"]}')
        case.update(scene_seed=seed, robot_offset=offset, door_baseline_deg=angle,
                    target_door_initial_deg=angle)
    return cases


def generalization_cases():
    return [_case(f'{category}{slot:02d}_r{repeat:02d}', category, slot, repeat)
            for category in CATEGORY_COUNTS for slot in range(1, 11)
            for repeat in range(1, (10 if category == 'A' else 5) + 1)]


def queue_rows(policy, cases):
    import re
    if not policy or any(not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', part) for part in policy.split('/')):
        raise ValueError('Invalid policy path')
    return [f"{policy} {case['scene_seed']} {policy}/{case['case_id']}" for case in cases]
