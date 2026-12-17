"""Generate the A10 generalization job files A-E (300 trials on top of the 50-seed base) and their inputs.

    python evaluation/a10_dr/gen_a10_350.py            # writes conditions/, task_configs/{b,c,e}, jobs/{A..E}_350.json

Protocol: every trial changes ONE factor against the base (task_configs/height0.json, seeds
2026111701..2026111750 as run by `dr_fast.py --seeds 50`), on a base seed, except B, whose layouts are its own.
B and E read their screened seed lists from screen_b.json / screen_e.json (written by screen_a10_350.py).
Deterministic: re-running reproduces every file.
"""
import copy
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BASE_SEED = 2026111700
SEEDS = [BASE_SEED + i for i in range(1, 51)]          # base s01..s50
BASE = json.loads((HERE / 'task_configs/height0.json').read_text())


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1) + '\n')


def seed_tag(seed):
    return f's{seed - BASE_SEED:02d}'


# ---------------------------------------------------------------- A: appearance (100)
LANE_LIGHT_XY = [-4.0, -2.8]   # the main light is the ceiling downlight nearest the pushing lane (downlight_07)
A1 = [  # main-light offset (m), main-light gain, global light gain, colour temperature (K), dome gain
    ([0.9, 0.6, 0.0], 2.5, 0.60, 3000, 0.30), ([-0.8, 0.7, 0.0], 3.0, 0.50, 3500, 0.20),
    ([0.7, -0.9, 0.0], 2.0, 1.40, 9000, 0.40), ([-1.0, -0.6, -0.3], 3.5, 0.45, 2700, 0.15),
    ([1.2, 0.0, 0.0], 2.2, 1.60, 11000, 0.50), ([0.0, 1.0, 0.0], 2.8, 0.70, 4200, 0.25),
    ([0.0, -1.1, -0.4], 1.8, 1.30, 7500, 0.60), ([-0.6, 0.9, 0.0], 3.2, 0.55, 3200, 0.20),
    ([0.8, 0.8, -0.3], 2.4, 1.50, 10000, 0.35), ([-1.1, 0.3, 0.0], 2.6, 0.65, 4800, 0.30),
    ([0.5, -0.7, 0.0], 3.0, 1.20, 8500, 0.45), ([-0.7, -0.9, 0.0], 2.0, 0.50, 2900, 0.15),
    ([1.0, -0.4, -0.2], 2.7, 1.45, 12000, 0.40), ([-0.9, 1.1, 0.0], 3.4, 0.60, 3800, 0.25),
    ([0.6, 0.5, 0.0], 2.1, 0.80, 5600, 0.20)]

# Display-only distractors that load in this checkout (most IKEA set USDs here are git-LFS pointers).
# radius = largest |x|,|y| of the asset bounds about its origin (m).
POOL = {
    'fridge_silver': ('object:project:modern_refrigerator_silver_001', .45),
    'fridge_black': ('object:project:modern_refrigerator_black_001', .40),
    'fridge_compact': ('object:project:compact_refrigerator_001', .42),
    'tote': ('object:project:plastic_tote_blue_lid_001', .33),
    'tote_half': ('object:project:plastic_tote_blue_lid_half_001', .17),
    'reserved': (None, .12),  # drawn but never placed, so the other objects keep their positions
    'side_table': ('object:project:eai_black_side_table_001', .22),
    'floor_washer': ('articulated:project:floor_washer_i6_001', .14),
    'bin': ('articulated:junpeng:garbage_bin', .23),
    'clothes_rack': ('object:project:eai_ekrar_hanging_clothes_001', .33),
}
# Free floor beside the lane (eai_room_fridge_001, from the placement-occupancy map): left of the lane and between
# the lane and the sofa. The lane itself (trolley +-0.2 m, robot half-disk 0.2 m, box) is y in [-3.30, -2.40]
# for x > -4.3 and the box strip y < -1.55 for x < -4.3; footprints stay >= 0.25 m clear of it.
REGIONS = {'L': (-4.35, -2.60, -4.75, -3.55), 'R': (-3.40, -2.30, -2.10, -1.20)}


def place(rng, radius, region):
    x0, x1, y0, y1 = REGIONS[region]
    if x1 - x0 < 2 * radius or y1 - y0 < 2 * radius:
        return None
    return [round(float(rng.uniform(x0 + radius, x1 - radius)), 3), round(float(rng.uniform(y0 + radius, y1 - radius)), 3)]


def distractor_sets(count=15, seed=20261128):
    rng = np.random.default_rng(seed)
    big = ['fridge_silver', 'fridge_black', 'fridge_compact', 'clothes_rack', 'tote', 'floor_washer', 'bin']
    small = ['tote_half', 'reserved', 'side_table', 'bin', 'tote', 'floor_washer']
    sets = []
    for k in range(count):
        chosen = [(big[k % len(big)], 'L'), (small[k % len(small)], 'R')]
        if k % 3 != 2:
            chosen.append((big[(k + 3) % len(big)] if k % 2 else small[(k + 2) % len(small)], 'L'))
        items = []
        for j, (key, region) in enumerate(chosen):
            asset, radius = POOL[key]
            for _ in range(200):
                xy = place(rng, radius, region)
                if xy and all(math.dist(xy, o['position_xy_m']) >= radius + POOL[o['_key']][1] + .1 for o in items):
                    break
            else:
                continue  # no room for it in this set
            items.append(dict(name=f'{key}_{j}', asset_id=asset, position_xy_m=xy,
                              yaw_deg=round(float(rng.uniform(-180, 180)), 1), _key=key))
        sets.append([{k: v for k, v in item.items() if k != '_key'} for item in items if item['asset_id']])
    return sets


TEXTURES = [  # repo-relative texture, natural repeat (m)
    ('evaluation/a10_dr/textures/wood_planks.png', 2.0), ('evaluation/a10_dr/textures/checker_tiles.png', 1.2),
    ('evaluation/a10_dr/textures/terracotta_tiles.png', 1.5), ('evaluation/a10_dr/textures/concrete.png', 2.5),
    ('evaluation/a10_dr/textures/blue_carpet.png', 1.0), ('evaluation/a10_dr/textures/white_marble.png', 1.5),
    ('assets/materials/ambientcg_rubber/Rubber004/Rubber004_1K-JPG_Color.jpg', 1.0)]
FLOOR_AREA = dict(center_xy_m=[-3.4, -2.85], size_m=[3.8, 2.1])   # robot start to past the box, lane width +-1.05 m

A4_GAINS = [[0.72, 0.92, 1.28], [1.28, 0.92, 0.72], [0.72, 1.28, 0.92], [1.28, 0.72, 0.92], [0.92, 0.72, 1.28],
            [0.92, 1.28, 0.72], [1.25, 1.25, 0.75], [0.75, 0.75, 1.25], [1.25, 0.75, 1.25], [0.75, 1.25, 0.75],
            [1.30, 1.00, 0.80], [0.80, 1.00, 1.30], [1.20, 0.80, 0.80], [0.80, 1.20, 1.20]]


def a1_scan_gain(global_gain, temperature):
    """The scan is emissive (unlit), so a light change reaches it only as a display gain: brightness follows the
    global light gain (gamma 0.3, clipped to [0.8, 1.15]) and a warm/cool tint of at most +-7 %, so A1 stays
    inside the training colour-cast range and does not duplicate A4."""
    grey = float(np.clip(global_gain ** .3, .8, 1.15))
    warm = float(np.clip((6500. - temperature) / 3500., -1., 1.))
    return [round(grey * (1 + .07 * warm), 4), round(grey, 4), round(grey * (1 - .07 * warm), 4)]


def build_a():
    out = HERE / 'conditions/A'
    rows, t = [], 0
    presets = {}

    def row(name, condition_file):
        nonlocal t
        seed = SEEDS[t % 50]
        t += 1
        rows.append([f'{name}_{seed_tag(seed)}', seed, '../task_configs/height0.json', None,
                     f'../conditions/A/{condition_file}'])

    for k, (offset, main_gain, gain, temperature, dome) in enumerate(A1, 1):
        name = f'a1_light_{k:02d}'
        presets[name] = dict(light_intensity_scale=1.0, light_temperature_k=None,
                             scan_rgb_gain=a1_scan_gain(gain, temperature), camera_exposure_ev=None)
        dump(out / f'{name}.json', dict(schema_version=1, name=name, category='A1',
             note='Main light (ceiling downlight nearest the lane) moved and boosted, all lights re-gained and '
                  're-coloured, dome lowered; the unlit scan follows through a mild display gain (a1_appearance.json).',
             appearance=dict(config='a1_appearance.json', preset=name),
             display=dict(lights=dict(intensity_scale=gain, temperature_k=temperature, dome_intensity_scale=dome,
                                      main_light=dict(nearest_xy_m=LANE_LIGHT_XY, offset_m=offset,
                                                      intensity_scale=main_gain)))))
        row(name, f'{name}.json')
    dump(out / 'a1_appearance.json', dict(schema_version=1, algorithm='scene_appearance_v1',
         description='A10 A1 lighting conditions: scan RGB gain only (lights are edited by the display conditions).',
         presets=presets))
    for k, items in enumerate(distractor_sets(), 1):
        name = f'a2_distractor_{k:02d}'
        dump(out / f'{name}.json', dict(schema_version=1, name=name, category='A2',
             note='Registered objects added to the render stage only (no collision), outside the pushing lane.',
             display=dict(distractors=items)))
        row(name, f'{name}.json')
    k = 0
    for variant in range(2):
        for texture, repeat in TEXTURES:
            k += 1
            name = f'a3_floor_{k:02d}'
            dump(out / f'{name}.json', dict(schema_version=1, name=name, category='A3',
                 note='Textured floor overlay along the pushing path, render stage only (4 mm above the scan floor).',
                 display=dict(floor_overlay=dict(texture=texture, repeat_m=repeat * (1. if variant == 0 else .5),
                                                 roughness=.6 if variant == 0 else .3, **FLOOR_AREA))))
            row(name, f'{name}.json')
    for k, gain in enumerate(A4_GAINS, 1):
        name = f'a4_colorcast_{k:02d}'
        dump(out / f'{name}.json', dict(schema_version=1, name=name, category='A4',
             note='Per-channel RGB gain on the policy frames, beyond the +-10 % training range.',
             image=dict(rgb_gain=gain)))
        row(name, f'{name}.json')
    dump(out / 'a5_overexposure.json', dict(schema_version=1, name='a5_overexposure', category='A5',
         note='+1 EV in linear light with highlight clipping, on the policy frames.', image=dict(exposure_ev=1.0)))
    for k in range(1, 15):
        row(f'a5_overexpose_{k:02d}', 'a5_overexposure.json')
    for k in range(1, 15):
        name = f'a6_blurnoise_{k:02d}'
        dump(out / f'{name}.json', dict(schema_version=1, name=name, category='A6',
             note='Gaussian blur sigma 2.5 px then Gaussian noise sigma 18/255 on the policy frames.',
             image=dict(blur_sigma_px=2.5, noise_sigma=18.0, noise_seed=k)))
        row(name, f'{name}.json')
    dump(out / 'a7_camera_pitch.json', dict(schema_version=1, name='a7_camera_pitch', category='A7',
         note='Head and chest camera mounts pitched 12 degrees further down.',
         display=dict(camera_pitch_deg=dict(head=-12.0, chest=-12.0))))
    for k in range(1, 15):
        row(f'a7_campitch_{k:02d}', 'a7_camera_pitch.json')
    assert len(rows) == 100 and len({r[0] for r in rows}) == 100
    dump(HERE / 'jobs/A_350.json', rows)


# ---------------------------------------------------------------- B: spatial layout (50)
B_MIN_DISTANCE_M = 1.0


def b_config():
    config = copy.deepcopy(BASE)
    config['randomization'] = {
        'limits': {'object_xy_m': 0.5, 'robot_xy_m': 0.5},
        'L1': {'objects': {'trolley': {'xy_m': [0.5, 0.5], 'yaw_deg': 2.0}}},
        'L3': {'robot': {'xy_m': [0.5, 0.5], 'yaw_deg': 3.0, 'position_distribution': 'forward_half_disk',
                         'radius_m': 0.5, 'face_object': 'trolley',
                         'min_object_distance_m': {'trolley': B_MIN_DISTANCE_M}}}}
    return config


def build_b():
    dump(HERE / 'task_configs/b_wide50.json', b_config())
    screen = json.loads((HERE / 'screen_b.json').read_text())
    rows = [[f'b_wide_{seed}', seed, '../task_configs/b_wide50.json'] for seed in screen['selected'][:50]]
    assert len(rows) == 50
    dump(HERE / 'jobs/B_350.json', rows)


# ---------------------------------------------------------------- C: trolley size (50)
def build_c():
    rows = []
    for scale, tag, seeds in ((1.15, '115', SEEDS[:25]), (0.85, '085', SEEDS[25:])):
        config = copy.deepcopy(BASE)
        config['layout']['add_instances'][0]['scale'] = scale
        dump(HERE / f'task_configs/c_scale{tag}.json', config)
        rows += [[f'c{tag}_{seed_tag(seed)}', seed, f'../task_configs/c_scale{tag}.json'] for seed in seeds]
    dump(HERE / 'jobs/C_350.json', rows)


# ---------------------------------------------------------------- D: initial arm posture (50)
def build_d():
    poses = sorted(p.name for p in (HERE / 'task_configs/d').glob('d0*.json'))
    assert len(poses) == 10, poses
    rows = [[f'{pose[:-5]}_{seed_tag(seed)}', seed, f'../task_configs/d/{pose}']
            for j, pose in enumerate(poses) for seed in SEEDS[5 * j:5 * j + 5]]
    dump(HERE / 'jobs/D_350.json', rows)


# ---------------------------------------------------------------- E: cross-scene (50)
E_TROLLEY_DISTANCE_M = 1.5   # robot -> trolley origin along the robot's heading, as in the base layout
# The released E: five kosmo_assets rooms, 10 seeds each (build_kosmo_e.py). The original HumanWorld matrix,
# configs/evaluation/a10_cross_scene.json (10 rooms x 5 seeds), is kept for the record; its rooms are not distributed.
E_MATRIX = 'configs/evaluation/a10_cross_scene_kosmo.json'


def e_config(scene_id):
    """The base task in another room: only the scene (and the rigidly moved robot/trolley/box frame) changes."""
    matrix = json.loads((REPO / E_MATRIX).read_text())
    source = json.loads((REPO / matrix['scenes'][scene_id]['task_config']).read_text())
    config = copy.deepcopy(BASE)
    config['scene'] = source['scene']
    layout = config['layout']
    start = source['layout']['robot_start']
    yaw = math.radians(start['yaw_deg'])
    trolley = layout['add_instances'][0]
    trolley['position_m'] = [start['position_xy_m'][0] + E_TROLLEY_DISTANCE_M * math.cos(yaw),
                             start['position_xy_m'][1] + E_TROLLEY_DISTANCE_M * math.sin(yaw), trolley['position_m'][2]]
    trolley['rotation_deg'] = [0.0, 0.0, start['yaw_deg']]
    layout['robot_start'] = copy.deepcopy(start)
    box = layout['add_fixed_objects'][0]
    box['position_m'] = list(next(i for i in source['layout']['add_fixed_objects'])['position_m'][:2]) + [0.0]
    box['rotation_deg'] = [0.0, 0.0, start['yaw_deg']]
    layout.pop('add_collision_corrections', None)   # the eai bar-table correction belongs to the base room
    for key, value in source['layout'].items():
        if key not in ('robot_start', 'add_instances', 'add_fixed_objects', 'add_collision_corrections'):
            layout[key] = copy.deepcopy(value)
    return config


def build_e():
    screen = json.loads((HERE / 'screen_e.json').read_text())
    rows = []
    for scene_id, seeds in screen['selected'].items():
        dump(HERE / f'task_configs/e/{scene_id}.json', e_config(scene_id))
        rows += [[f'e{scene_id.split("_")[-1]}_{seed_tag(seed)}', seed, f'../task_configs/e/{scene_id}.json'] for seed in seeds]
    assert len(rows) == 50, len(rows)
    dump(HERE / 'jobs/E_350.json', rows)


if __name__ == '__main__':
    import sys
    parts = sys.argv[1:] or ['A', 'B', 'C', 'D', 'E']
    for part in parts:
        globals()[f'build_{part.lower()}']()
        print('wrote', part)
