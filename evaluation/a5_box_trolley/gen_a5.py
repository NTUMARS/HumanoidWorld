"""A5 box_to_trolley_v2_factory: the evaluation job files, plain 50 + generalization A 100 / B / C / D / E 50 each.

    python evaluation/a5_box_trolley/gen_a5.py [plain A B C D E]   # task_configs/, conditions/, jobs/*_350.json

The protocol and the shared builders are in evaluation/task_dr/suite_gen.py; this file holds what is specific to
the task and its room (factory_equipment_room_001, the open floor around (-8.4, -6.0)). Deterministic.
The base seeds 2026120901..50 are disjoint from the expert dataset's.
"""
import copy
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO/'src'), str(REPO/'evaluation/task_dr')]
from humanoid_newton.env.registry import load_task_config  # noqa: E402
from suite_gen import Suite, dump  # noqa: E402

BASE = load_task_config('box_to_trolley_v2_factory')
# The task stands on open floor >= 2 m from every obstacle of the room (task config). Robot start (-8.17, -7.08)
# facing +y, carton (-8.40, -6.00), trolley (-8.01, -5.29): display-only distractors go west and east of them, in view
# ahead of the robot, >= 0.6 m from the carton's and the trolley's randomized footprints.
REGIONS = {'W': (-10.20, -9.30, -6.60, -4.40), 'E': (-7.00, -6.40, -6.60, -4.40)}
FLOOR = dict(center_xy_m=[-8.3, -6.0], size_m=[3.0, 3.6])
SUITE = Suite(HERE, BASE, 2026120900, regions=REGIONS, big_region='W', small_region='E', floor=FLOOR, has_lights=False)


def b_config():
    """Wider start layout: carton and trolley +-20 cm across the robot (x) and +-15 deg, the robot within +-20 cm and
    +-15 deg (dataset: 10 cm, 10 deg each). Along the walk (y) the carton and the trolley keep the dataset's
    +-10 cm: the carton's far face stands a few cm from the deck's edge, so a wider y range would overlap them."""
    config = copy.deepcopy(BASE)
    r = config['randomization']
    r.setdefault('limits', {}).update(object_xy_m=0.5, robot_xy_m=0.5)
    for name in ('big_box', 'trolley'):
        r['L1']['objects'][name].update(xy_m=[0.20, 0.10], yaw_deg=15.0)
    r['L3']['robot'].update(xy_m=[0.20, 0.20], yaw_deg=15.0)
    return config


def scaled(scale):
    """The carton at a uniform scale about its asset origin (on one side face), standing on the floor: its centre
    moves (scale - 1) x 0.229 m across the robot (2.3 cm at +-10 %, inside the +-10 cm randomization)."""
    config = copy.deepcopy(BASE)
    box = next(i for i in config['layout']['add_instances'] if i['name'] == config['expert']['box'])
    box['scale'] = scale
    box['position_m'][2] = round(box['position_m'][2]*scale, 4)
    carton = config['expert']['carton']
    carton['centre_in_body_m'] = [round(v*scale, 4) for v in carton['centre_in_body_m']]
    for key in ('width_m', 'depth_m', 'height_m'):
        carton[key] = round(carton[key]*scale, 4)
    return config


def e_config(scene_id, robot_xy, yaw_deg):
    """The base task in another room: the robot start, carton and trolley moved as one rigid frame (rotation about
    the base start, then translation) to a screened placement of e_rooms.json; the expert's world approach heading
    turns with it. Everything else, the L1/L3 randomization included, is the base configuration's."""
    config = copy.deepcopy(BASE)
    config['scene'] = scene_id
    layout = config['layout']
    start = layout['robot_start']
    (x0, y0), yaw0 = start['position_xy_m'], start['yaw_deg']
    turn = yaw_deg - yaw0
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))

    def move(x, y):
        dx, dy = x - x0, y - y0
        return [round(robot_xy[0] + c*dx - s*dy, 4), round(robot_xy[1] + s*dx + c*dy, 4)]

    for item in layout['add_instances']:
        item['position_m'] = move(*item['position_m'][:2]) + [item['position_m'][2]]
        item['rotation_deg'] = [*item['rotation_deg'][:2], round((item['rotation_deg'][2] + turn) % 360, 4)]
    layout['robot_start'] = {**start, 'position_xy_m': [float(v) for v in robot_xy], 'yaw_deg': float(yaw_deg)}
    config['expert']['approach']['yaw_deg'] = float(yaw_deg)
    return config


def build_e():
    """E 50: the kosmo_assets rooms of e_rooms.json, room['rows'] rollouts each. A room with fewer placements than
    rows cycles them (the rows still differ by seed, hence by the L1/L3 draw); the 50 rows take the 50 base seeds in
    order."""
    rooms = json.loads((HERE/'e_rooms.json').read_text())['rooms']
    assert sum(room['rows'] for room in rooms) == 50
    rows = []
    for room in rooms:
        for k in range(room['rows']):
            p = room['placements'][k % len(room['placements'])]
            name = f"e_{room['kosmo_id']}_p{k % len(room['placements'])}"
            dump(HERE/f'task_configs/e/{name}.json', e_config(room['scene'], p['robot_xy_m'], p['yaw_deg']))
            seed = SUITE.seeds[len(rows)]
            rows.append([f'{name}_{SUITE.tag(seed)}', seed, f'../task_configs/e/{name}.json'])
    dump(HERE/'jobs/E_350.json', rows)


if __name__ == '__main__':
    for part in sys.argv[1:] or ['plain', 'A', 'B', 'C', 'D', 'E']:
        if part == 'E':
            build_e()
            print('wrote E')
            continue
        builder = getattr(SUITE, f'build_{part.lower()}')
        builder(b_config()) if part == 'B' else builder(scaled) if part == 'C' else builder()
        print('wrote', part)
