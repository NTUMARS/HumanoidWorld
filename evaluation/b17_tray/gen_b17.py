"""B17 tray_carry_bar: the evaluation job files, plain 50 + generalization A 100 / B 50 / C 50 / D 50 / E 50.

    python evaluation/b17_tray/gen_b17.py [plain A B C D E]   # task_configs/, conditions/, jobs/*_350.json

The protocol and the shared builders are in evaluation/task_dr/suite_gen.py; this file holds what is specific to
the task and its room (office_break_bar_001). Deterministic: re-running reproduces every file.
The base seeds 2026120901..50 are disjoint from the expert dataset's (20000..21399).
E (cross scene, e_rooms.json; only A29's drawer cabinet, made a complete cabinet): the eai room with
the tray on the side counter over A29's three-drawer cabinet and the desk of tray_carry, and four kosmo rooms with that
drawer cabinet carrying its own countertop (articulated:project:eai_lower_cabinets_side_1_counter, the start) and the
eai desk (the target), both against a wall (tools/e_frame_search.py).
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
from suite_gen import Suite  # noqa: E402

BASE = load_task_config('tray_carry_bar')
# Free floor of the room from the collision boxes (0.15-1.4 m high), away from the robot's path (start (0, 1.4) ->
# island stance near (-1.0, 1.0) -> booth table near (1.3, 1.2)): W, the floor behind the island (in the head view
# from the first frame, over the counter) and S, the aisle south of the path (in view while turning to the table).
REGIONS = {'W': (-3.80, -2.70, 0.00, 1.00), 'S': (-0.60, 1.00, -1.00, -0.05)}
FLOOR = dict(center_xy_m=[-0.1, 1.0], size_m=[1.9, 2.6])  # the open floor between the island and the booths
SUITE = Suite(HERE, BASE, 2026120900, regions=REGIONS, big_region='W', small_region='S', floor=FLOOR, has_lights=False)

# C: the tray's own dimensions in the expert block, read by the checker (tray_state, the hands' clearance).
TRAY_LENGTHS = ('lip_under_z_m', 'lip_top_z_m', 'end_face_x_m', 'lip_tip_x_m', 'lip_half_width_m')


def b_config():
    """Wider start layout: the tray +-6 cm (it stays >= 0.1 m inside the island's edge) and +-25 deg on the island
    with its mugs, the robot anywhere within 0.4 m of its start (dataset: 5 cm / 15 deg, 0.2 m); the robot's
    +-20 deg start yaw is already the G1 limit of the randomization."""
    config = copy.deepcopy(BASE)
    r = config['randomization']
    r.setdefault('limits', {}).update(object_xy_m=0.5, robot_xy_m=0.5)
    r['L1']['objects']['tray_001'].update(xy_m=[0.06, 0.06], yaw_deg=25.0)
    r['L3']['robot'].update(xy_m=[0.4, 0.4], xy_limit_m=0.4)
    return config


def scaled(scale):
    """The tray at a uniform scale about its origin (its underside's centre), its mugs at the same relative spots."""
    config = copy.deepcopy(BASE)
    items = {item['name']: item for item in config['layout']['add_instances']}
    tray = items['tray_001']
    tray['scale'] = scale
    for name in config['expert']['mugs']:
        for axis in (0, 1, 2):
            items[name]['position_m'][axis] = round(tray['position_m'][axis] + scale*(
                items[name]['position_m'][axis] - tray['position_m'][axis]), 4)
    for key in TRAY_LENGTHS:
        config['expert'][key] = round(config['expert'][key]*scale, 4)
    return config


CABINET = 'articulated:project:eai_lower_cabinets_side_1_counter'  # A29's drawer cabinet with its own countertop
CABINET_TOP_M = 0.8174  # its countertop (= the eai side counter's), the cabinet origin at z 0.035 as in the eai room
TRAY_IN_M = 0.22        # the tray's centre this far in from the drawer fronts (e_frame_search.py)
EAI_DRAWERS = (-5.25, -5.1173)  # the eai room's drawer cabinet: centre x, drawer-front y (it faces +y)
DESK = 'object:project:eai_b3_desk_75cm_001'  # top 1.2 x 0.75 m at 0.75 m, package front at -y


def _items(config):
    return {item['name']: item for item in config['layout']['add_instances']}


def _tray(config, xy, yaw_deg, z):
    """The tray at xy / yaw (its long axis), the mugs on it as on the base tray (0.09 / 0.095 m along it, handles
    across), z the surface top."""
    items = _items(config)
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    items['tray_001'].update(position_m=[round(xy[0], 4), round(xy[1], 4), round(z + .001, 4)],
                             rotation_deg=[0.0, 0.0, round(yaw_deg, 2)])
    for name, along, turn in (('mug_a_001', -.09, 90.), ('mug_b_001', .095, -90.)):
        items[name].update(position_m=[round(xy[0] + c*along, 4), round(xy[1] + s*along, 4), round(z + .012, 4)],
                           rotation_deg=[0.0, 0.0, round(yaw_deg + turn, 2)])


def _desk_success(config, centre, rot_deg, top_z=0.75):
    success = config['success']
    for key in ('table_min_xy_m', 'table_max_xy_m'):
        success.pop(key, None)
    success.update(table_top_z_m=top_z, table_centre_xy_m=[round(centre[0], 4), round(centre[1], 4)],
                   table_size_xy_m=[1.2, 0.75], table_yaw_deg=round(rot_deg, 2))


def e_config_eai(robot_xy, yaw_deg):
    """The eai room: tray_carry's layout (desk, physics profile), the tray and mugs on the side counter (top 0.8174 m)
    over A29's drawer cabinet, TRAY_IN_M in from its fronts, the robot 1.5 m from the tray facing it (B17's distance)."""
    config = copy.deepcopy(BASE)
    eai = load_task_config('tray_carry')
    config['scene'], config['physics_profile'] = eai['scene'], eai['physics_profile']
    config['layout'] = copy.deepcopy(eai['layout'])
    config['layout']['robot_start'] = {'position_xy_m': list(robot_xy), 'yaw_deg': float(yaw_deg)}
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    _tray(config, [robot_xy[0] + 1.5*c, robot_xy[1] + 1.5*s], yaw_deg + 90., CABINET_TOP_M)
    desk = next(o for o in config['layout']['add_fixed_objects'] if o['name'] == 'table_001')
    _desk_success(config, desk['position_m'][:2], desk['rotation_deg'][2])
    return config


def e_config(scene_id, robot_xy, yaw_deg, desk_xy, desk_facing_deg):
    """A kosmo room: the drawer cabinet in front of the robot (its fronts 1.5 - TRAY_IN_M m out, facing it), the tray
    on it 1.5 m out on the robot's axis, long axis across it (as the base: tray yaw = robot yaw + 90), the desk at
    desk_xy with its front facing desk_facing_deg (package rotation = facing + 90)."""
    config = copy.deepcopy(BASE)
    config['scene'] = scene_id
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    front = [robot_xy[0] + c*(1.5 - TRAY_IN_M), robot_xy[1] + s*(1.5 - TRAY_IN_M)]
    rot = (desk_facing_deg + 90.) % 360
    config['layout']['add_fixed_objects'] = [
        dict(name='start_cabinet', asset_id=CABINET, loader='articulated_usd',
             position_m=[round(front[0], 4), round(front[1], 4), 0.035], rotation_deg=[0, 0, round((yaw_deg + 180) % 360, 2)]),
        dict(name='table_001', asset_id=DESK, loader='rigid_usd', position_m=[desk_xy[0], desk_xy[1], 0.0],
             rotation_deg=[0.0, 0.0, rot])]
    config['layout']['robot_start'] = {'position_xy_m': [float(v) for v in robot_xy], 'yaw_deg': float(yaw_deg)}
    _tray(config, [robot_xy[0] + 1.5*c, robot_xy[1] + 1.5*s], yaw_deg + 90., CABINET_TOP_M)
    _desk_success(config, desk_xy, rot)
    return config


def build_e():
    """E 50: the rooms of e_rooms.json, room['rows'] rollouts each, cycling its placements; the 50 rows take the 50
    base seeds in order."""
    from suite_gen import dump
    rooms = json.loads((HERE/'e_rooms.json').read_text())['rooms']
    assert sum(room['rows'] for room in rooms) == 50
    rows = []
    for room in rooms:
        for k in range(room['rows']):
            i = k % len(room['placements'])
            p = room['placements'][i]
            name = f"e_{room['kosmo_id']}_p{i}"
            config = (e_config_eai(p['robot_xy_m'], p['yaw_deg']) if room['scene'] == 'eai_room_fridge_001' else
                      e_config(room['scene'], p['robot_xy_m'], p['yaw_deg'], p['desk_xy_m'], p['desk_facing_deg']))
            dump(HERE/f'task_configs/e/{name}.json', config)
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
