"""A29 a20_drawer_close: the evaluation job files, plain 50 + generalization A 100 / B 50 / C 50 / D 50 / E 50.

    python evaluation/a29_drawer/gen_a29.py [plain A B C D E]   # task_configs/, conditions/, jobs/*_350.json

The protocol and the shared builders are in evaluation/task_dr/suite_gen.py; this file holds what is specific to the
task and its room (eai_room_fridge_001: the robot 1.5 m north of the three-drawer cabinet beside the worktop, facing
it). Deterministic. The base seeds 2026120901..50 are disjoint from the expert dataset's (70003..70333).
E (cross scene): the cabinet and the robot start moved as one rigid frame into five kosmo_assets rooms, the cabinet's
back against a wall (e_rooms.json, tools/e_wall_search.py; five rooms, no cabinet in a walkway).
"""
import copy
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO/'src'), str(REPO/'evaluation/task_dr')]
from humanoid_newton.env.registry import load_task_config  # noqa: E402
from suite_gen import Suite  # noqa: E402

BASE = load_task_config('a20_drawer_close')
# Start posture: the A29 dataset was recorded from another start posture than SONIC's
# default (arms slightly forward, elbows ~30 deg, no shoulder yaw; the default has elbows ~60 deg and shoulder yaw
# +-32 deg, which B17 uses). The first ACT rollouts started from the default stood still. Held as the reset's
# commanded upper body (evaluation/runners/task_policy_eval.py layout.robot_initial_joints_deg): the median of the first
# frame of all 100 episodes of a29-drawer-close-black-marble-30hz-v2 @63a6474 trim3f, degrees. D's postures override
# single joints on top of it (suite_gen.Suite.build_d).
START_POSTURE_DEG = {
    'waist_yaw_joint': -0.3, 'waist_roll_joint': -0.1, 'waist_pitch_joint': 0.9,
    'left_shoulder_pitch_joint': 11.9, 'left_shoulder_roll_joint': 12.9, 'left_shoulder_yaw_joint': -0.8,
    'left_elbow_joint': 30.8, 'left_wrist_roll_joint': -1.9, 'left_wrist_pitch_joint': -0.5,
    'left_wrist_yaw_joint': -0.3,
    'right_shoulder_pitch_joint': 10.8, 'right_shoulder_roll_joint': -12.6, 'right_shoulder_yaw_joint': 2.9,
    'right_elbow_joint': 34.1, 'right_wrist_roll_joint': 3.5, 'right_wrist_pitch_joint': 1.0,
    'right_wrist_yaw_joint': -0.1,
}
BASE['layout']['robot_initial_joints_deg'] = dict(START_POSTURE_DEG)
# Render look: the A29 policies train on the black-marble 30 Hz replay
# (Humanoid_benchmark/results/a29_black_marble_30hz/convert.py on joey-5080, appearance black_marble_kitchen_fill_wall_cleanup_v1):
# the marble-counter background, an overlay layer (dome 340, the kitchen_replay_fill rect light, the locally corrected
# wall splat colours) and a fixed midtone lift on every view (approved_reference.image_response). The first ACT rollouts in
# the plain room look (darker cabinets) did not walk. Display-only: physics and collision are unchanged.
# A29 keeps the background every EAI task loads (visual_usd) and only adds the marble countertops,
# a29_marble_countertops_overlay_v1.usdc (tools/build_marble_overlay.py; the reflection-masking opacities and the two
# slabs of room_with_marble_countertops.usdc moved onto the stage path), so no background_field override any more.
LOOK = dict(display=dict(overlay_layers=['assets/bundles/user/eai_room_fridge_001/a29_black_marble_look_v1.usdc',
                                         'assets/bundles/user/eai_room_fridge_001/a29_marble_countertops_overlay_v1.usdc']),
            image=dict(midtone_lift=dict(gain=0.68, toe=0.12)))
LOOK_FILE = 'conditions/look/a29_black_marble.json'


def add_look(category):
    """Every job of a category renders with LOOK: rows without conditions get LOOK_FILE, condition files (A) get
    LOOK merged under their own keys (their light, appearance and image changes act on top of the replay look)."""
    import json
    from suite_gen import dump
    dump(HERE/LOOK_FILE, dict(schema_version=1, name='a29_black_marble_look', category='look',
                              note='The A29 training views\' render look (gen_a29.LOOK).', **LOOK))
    path = HERE/f'jobs/{category}_350.json'
    rows = json.loads(path.read_text())
    for row in rows:
        row += [None] * (5 - len(row))
        if not row[4]:
            row[4] = f'../{LOOK_FILE}'
            continue
        condition = (path.parent/row[4]).resolve()
        spec = json.loads(condition.read_text())
        for block, values in LOOK.items():
            spec[block] = {**values, **(spec.get(block) or {})}
        dump(condition, spec)
    dump(path, rows)
# Free floor from the room's collision boxes (0.15-1.4 m high). The robot walks south from (-5.45, -3.30) to the
# cabinet front (y -4.81, x -5.50..-5.00); the worktop block runs east of the walk (x >= -5.1). Display-only
# distractors go west of the walk (the robot's right, in view while it walks and pushes), clear of the B start
# footprints (x >= -6.10): W the floor from beside the cabinet to beside the walk (two fridges fit), N the floor
# west of the start (small items); the wall is at x -7.1.
REGIONS = {'W': (-7.00, -6.05, -5.65, -3.65), 'N': (-7.00, -6.05, -3.60, -2.95)}
FLOOR = dict(center_xy_m=[-5.65, -3.9], size_m=[1.1, 1.8])  # the open floor between the start and the cabinet
SUITE = Suite(HERE, BASE, 2026120900, regions=REGIONS, big_region='W', small_region='N', floor=FLOOR, has_lights=False)

DRAWER = ('lower_cabinets_side_1', 'top_drawer_slide')


def b_config():
    """Wider start: the robot within +-0.40 m and +-20 deg of its start (dataset: +-0.20 m, +-10 deg; 20 deg is the
    randomization's G1 limit); seeds screened on CPU for a start footprint clear of the room (screen.py)."""
    config = copy.deepcopy(BASE)
    r = config['randomization']
    r.setdefault('limits', {}).update(robot_xy_m=0.5)
    r['L3']['robot'].update(xy_m=[0.40, 0.40], yaw_deg=20.0, xy_limit_m=0.40)
    return config


def opened(open_m):
    """The top drawer starting open_m out (dataset 0.15 m; the slide's travel is 0.37 m). The cabinet is a fixed asset
    of the room and cannot be scaled, so C varies the task object's state instead. The layout field is in degrees
    and the loader converts with np.radians: degrees(open_m) gives exactly open_m metres on the prismatic slide."""
    config = copy.deepcopy(BASE)
    cabinet, joint = DRAWER
    config['layout']['fixed_object_initial_joint_deg'][cabinet][joint] = math.degrees(open_m)
    config['success']['drawer_initial_open_m'] = open_m
    return config


def build_c():
    rows = []
    for open_m, seeds in ((0.10, SUITE.seeds[:25]), (0.22, SUITE.seeds[25:])):
        tag = f'open{round(open_m*1000):03d}'
        path = HERE/f'task_configs/c_{tag}.json'
        from suite_gen import dump
        dump(path, opened(open_m))
        rows += [[f'c_{tag}_{SUITE.tag(s)}', s, f'../task_configs/c_{tag}.json'] for s in seeds]
    from suite_gen import dump
    dump(HERE/'jobs/C_350.json', rows)


CABINET = dict(name='lower_cabinets_side_1', asset_id='articulated:project:eai_lower_cabinets_side_1',
               loader='articulated_usd', position_m=[-5.25, -5.1173, 0.035], rotation_deg=[0, 0, 90.14])
# configs/scenes/eai_room_fridge_001.json fixed_objects: part of the eai room, so E adds it as the task's own


def e_config(scene_id, robot_xy, yaw_deg):
    """The base task in a kosmo room: the robot start and the cabinet (added as the task's own fixed object, the eai
    room's entry) moved as one rigid frame (rotation about the base start, then translation) to a placement of
    e_rooms.json. Everything else, the L3 start draw and the start posture included, is the base configuration's."""
    config = copy.deepcopy(BASE)
    config['scene'] = scene_id
    layout = config['layout']
    start = layout['robot_start']
    (x0, y0), yaw0 = start['position_xy_m'], start['yaw_deg']
    turn = yaw_deg - yaw0
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    (x, y, z) = CABINET['position_m']
    cabinet = copy.deepcopy(CABINET)
    cabinet['position_m'] = [round(robot_xy[0] + c*(x - x0) - s*(y - y0), 4),
                             round(robot_xy[1] + s*(x - x0) + c*(y - y0), 4), z]
    cabinet['rotation_deg'] = [0, 0, round((CABINET['rotation_deg'][2] + turn) % 360, 4)]
    layout['add_fixed_objects'] = [*layout.get('add_fixed_objects', []), cabinet]
    layout['robot_start'] = {**start, 'position_xy_m': [float(v) for v in robot_xy], 'yaw_deg': float(yaw_deg)}
    return config


def build_e():
    """E 50: the rooms of e_rooms.json, room['rows'] rollouts each, cycling its placements; the 50 rows take the 50
    base seeds in order. The render look keeps the image lift only: the marble overlays are the eai room's."""
    import json
    from suite_gen import dump
    rooms = json.loads((HERE/'e_rooms.json').read_text())['rooms']
    assert sum(room['rows'] for room in rooms) == 50
    dump(HERE/E_LOOK_FILE, dict(schema_version=1, name='a29_e_look', category='look',
                                note='The A29 image lift without the eai marble overlays (gen_a29.build_e).',
                                image=LOOK['image']))
    rows = []
    for room in rooms:
        for k in range(room['rows']):
            i = k % len(room['placements'])
            p = room['placements'][i]
            name = f"e_{room['kosmo_id']}_p{i}"
            dump(HERE/f'task_configs/e/{name}.json', e_config(room['scene'], p['robot_xy_m'], p['yaw_deg']))
            seed = SUITE.seeds[len(rows)]
            rows.append([f'{name}_{SUITE.tag(seed)}', seed, f'../task_configs/e/{name}.json', None, f'../{E_LOOK_FILE}'])
    dump(HERE/'jobs/E_350.json', rows)


E_LOOK_FILE = 'conditions/look/a29_e.json'


if __name__ == '__main__':
    for part in sys.argv[1:] or ['plain', 'A', 'B', 'C', 'D', 'E']:
        if part == 'E':
            build_e()
            print('wrote E')
            continue
        if part == 'B':
            SUITE.build_b(b_config())
        elif part == 'C':
            build_c()
        else:
            getattr(SUITE, f'build_{part.lower()}')()
        add_look(part)
        print('wrote', part)
