"""A4 generalization suite.
The trained a4 policies (walk to the drying rack by the window, take the hanging garment down with the right hand),
frozen, evaluated under conditions the v2 training data never showed, applied at deployment only, in the closed-loop
runner a4_policy_eval.py (through a4_gen_eval.py). Standard pipeline
(evaluation/README.md#standard-evaluation-pipeline): A 100 + B 50 + C 50 + D 50 + E 50 = 300 rollouts per checkpoint,
seeds SUITE_FIRST..SUITE_FIRST+299 (``PIPELINE``); a seed's case is fixed by its offset. Five blocks of 60 (A 20,
B/C/D/E 10 each), every sub-kind and every variant of a sub-kind used evenly (counts differ by at most one). A
category's cases depend only on that category's own list. The structure is a9_generalization.py's.

Training randomization of the v2 dataset (configs/tasks/a4.yaml): the robot start (-5.521, -0.567), yaw 165 deg,
+-0.15 m in x and y, +-20 deg; the rack (the free rigid ``clothes_rack`` with the garment on its hook, layout place
(-7.121, 0.196), turned -9.1 deg: square to the room) +-5 cm in x and y, turned +-30 deg; arms in the ready posture
(upper arms hanging, forearms level). The room stands at -9.1 deg to the world axes; places below are in its wall
frame (configs/scenes/sharpa90_laundry_075.json laundry_authoring: origin (-5.3, -0.45), u along the washer wall,
v into the room): the robot starts at (u -0.20, v -0.15) facing -u, the window wall's inner face is at u -2.4, the
rack stands 0.5 m before it at (u -1.90, v 0.35); the washers' plinth is on the robot's left (front v -0.95), the
other machines' plinth on its right (front v +1.3). ``back`` is +u (away from the rack), ``forward`` -u, ``right`` +v.
The baselines train with the augmentation (exposure +-0.22 EV, colour temperature +-0.066, single-channel white
balance +-10 %, noise sigma 4/255, blur sigma <= 0.65 px at 224 px; b6_generalization.py): A's magnitudes are b6's,
outside it. Where a case draws a value from a range (B), the draw is fixed by the seed (``draw``); a quantity the
case does not set keeps the training randomization.

  A visual appearance (100): the unified A of b6_generalization.py (b6, b7, b1, a9), the same seven sub-kinds and
    magnitudes: A1 lighting (image gain 0.25 / 0.30 / 0.35), A2 distractors (3 sets of registered furniture on this
    room's free floor, ``DISTRACTOR_SETS``: beside the rack along the window wall and along the side walls, clear
    of the walk), A3 floor texture (wood / tiles / carpet over the room's open floor, ``FLOOR_REGION_UV``), A4 colour
    cast (cool / warm / green), A5 overexposure +2 EV, A6 noise 10/255 + blur 1 px at 224, A7 camera pose (head and
    chest mounts pitched +12 / -12 deg).
  B spatial layout (50): B1 robot position (back, forward or right 0.25-0.45 m; training +-0.15 m; heading keeps
    +-20 deg; not left: the washers' plinth is 0.8 m to the left of the start), B2 robot heading (+-25..40 deg off
    165; position keeps +-0.15 m), B3 rack along the window wall (towards the washers -v or away +v, 0.20-0.35 m),
    B4 rack off the window wall (+u, towards the robot, 0.20-0.35 m; nearer the wall there is no room: the rack's
    feet reach 0.31 m and it stands 0.5 m before it), B5 rack turn (+-40..60 deg; training +-30). In B3 and B4 the
    rack keeps the training's +-5 cm and +-30 deg about its moved place, in B5 its +-5 cm.
  C object geometry (50): the garment larger (uniform x1.15) or smaller (x0.85), the same factors as A18's kettle, A1's
    bread, A8's microwave and a9. Measured here (tools/generalization/README.md): the task's success line is the
    held garment's lowest point at least 5 cm off the floor, and the larger garment's hem comes near it.
    The garment is the one-way cloth of engine/home_soft/garment.py: the scaled physics file is derived at run
    time into cache/scaled_assets (evaluation/runners/task_data/a4/tools/generalization/scaled_garment.py; no asset file, no registry
    entry): the same fabric cut to another size on the same rack (rest shape and settled hang x s about the top on
    the hook, mass x s^2, materials unchanged).
  D robot state (50): the initial arm posture (b6's five postures: right / left shoulder forward 30 deg, both elbows
    30 deg, arms out 20 deg, a mixed one), the offsets added to the ready posture (episode.ready_arms.left / right).
  E cross scene (50): five environments of hf://datasets/humanoid-benchmark/kosmo_assets (E draws from
    these 25), 10 rollouts each, ``E_SCENES``. A
    visual swap (a4_gen_cameras.py): the room's Gaussians and the room's washer are hidden, the environment's full
    capture (gaussian.usdz) is shown at a4's placement (tools/generalization/place_kosmo.py ->
    evaluation/task_suites/a4/kosmo_placements.json: the start area, the walk and the rack clear of the
    scene's furniture, a wall behind the rack where there is one); the rack, the garment, the robot, the room's
    physics and lights stay. 17_075_communal_laundry is the training room itself and is excluded.

Where each condition acts (a4_gen_eval.py): config before the scene builds (A2, B, C, D: ``edit_config``), the live
renderer's stage and camera mounts (A3, A7, E: ``render_options`` through a4_gen_cameras.py), the policy's images
after rendering (A1, A4, A5, A6: ``post_image``, b6's).
"""
import json
import math
import os
from pathlib import Path

import numpy as np

import b6_generalization as b6  # the unified A: cases, post_image, floor textures

REPO = Path(__file__).resolve().parents[2]
SUITE_FIRST = 235000
PLAIN_SEEDS = range(230000, 230050)  # the plain 50 (the training randomization only): a4_policy_eval.py unchanged
NOMINAL_START = (-5.521, -0.567, 165.)  # configs/tasks/a4.yaml robot_start (x, y, yaw deg)
RACK = 'clothes_rack'
RACK_PLACE = (-7.121, 0.196, -9.1)  # the layout's rack: x, y, rotation about z (deg)
NOT_WIRED = ()

# the room's wall frame (configs/scenes/sharpa90_laundry_075.json laundry_authoring)
WALL_ORIGIN = np.array([-5.3, -.45])
WALL_DEG = -9.1
U = np.array([math.cos(math.radians(WALL_DEG)), math.sin(math.radians(WALL_DEG))])
V = np.array([-U[1], U[0]])


def to_world(uv):
    """Wall-frame (u, v) -> world (x, y)."""
    uv = np.asarray(uv, float)
    return WALL_ORIGIN + uv[..., :1]*U + uv[..., 1:2]*V


def to_uv(xy):
    d = np.asarray(xy, float) - WALL_ORIGIN
    return np.stack([d @ U, d @ V], -1)


# A: b6's A cases verbatim; the distractors and the floor region are this room's
_A = [c for c in b6.CASES if c[0] == 'A']
# A2: registered furniture on the room's free floor (asset id, loader, (u, v), yaw in the wall frame deg). The walk
# runs from the start (u -0.20, v -0.15) through (u -0.80, v -0.14) to the pick stance near (u -1.36, v 0.20), facing
# 140 deg; every piece stands 0.6 m or more from it and from the rack's feet, against a wall, and in the head or the
# chest view on the way. The office chair of b6's sets (0.86 x 0.96 m) has no such place in this room and is left out
DISTRACTOR_SETS = (
    [('object:project:eai_beige_hamper_001', 'rigid_usd', (-2.02, 1.02), 0.)],
    [('object:project:eai_black_side_table_001', 'rigid_usd', (-2.05, -.52), 0.),
     ('object:project:plastic_tote_blue_lid_001', 'rigid_usd', (-1.97, 1.02), 0.)],
    [('object:project:eai_beige_hamper_001', 'rigid_usd', (-2.05, -.52), 0.),
     ('object:project:plastic_tote_blue_lid_half_001', 'rigid_usd', (-1.15, -.80), 0.),
     ('object:project:eai_black_side_table_001', 'rigid_usd', (-1.50, 1.05), 0.)],
)
# A3: the room's open floor in the wall frame (u range, v range): from the window wall to past the start, between the
# two plinths; a quad turned with the room (b6's overlay is world-axis aligned)
FLOOR_REGION_UV = ((-2.45, 3.3), (-1.0, 1.35))
# B: ranges (m, deg) of the one component a case moves; the draw is fixed by the seed (draw())
AXES = {'back': (1., 0.), 'forward': (-1., 0.), 'right': (0., 1.), 'left': (0., -1.),
        '+u': (1., 0.), '-u': (-1., 0.), '+v': (0., 1.), '-v': (0., -1.)}
_B = ([('B', 'robot_position', dict(axis=a, range_m=(.25, .45))) for a in ('back', 'forward', 'right')]
      + [('B', 'robot_heading', dict(sign=s, range_deg=(25., 40.))) for s in (1, -1)]
      + [('B', 'rack_along_wall', dict(axis=a, range_m=(.20, .35))) for a in ('+v', '-v')]
      + [('B', 'rack_off_wall', dict(axis='+u', range_m=(.20, .35)))]
      + [('B', 'rack_turn', dict(sign=s, range_deg=(40., 60.))) for s in (1, -1)])
GARMENT_SCALES = dict(larger_garment=1.15, smaller_garment=.85)
_C = [('C', kind, dict(scale=scale)) for kind, scale in GARMENT_SCALES.items()]
GARMENT_SOURCE = 'assets/objects/project/sharpa90_laundry_garment_001/GreenLinen.npz'
_D = [('D', 'arm_posture', dict(name=n, offsets_deg=o)) for n, o in b6._POSTURES]
# E: the kosmo_assets environments, placed for a4's footprint by tools/generalization/place_kosmo.py
KOSMO_PLACEMENTS = REPO/'evaluation/task_suites/a4/kosmo_placements.json'
KOSMO_DIR_ENV = 'HB_KOSMO_ASSETS_DIR'  # the local kosmo_assets download at the placement file's revision
TRAINING_SCENE = '17_075_communal_laundry'  # the room of the training data itself: not a new scene


def kosmo_placements():
    return json.loads(KOSMO_PLACEMENTS.read_text())


# five of the placed ones, chosen on their previews
E_SCENES = ('10_080_residential_interior', '11_002_industrial_equipment_room', '12_003_open_plan_office',
            '25_024_building_materials_showroom_and_storage', '20_051_tiered_screening_room')
_E = [('E', 'cross_scene', dict(scene=s)) for s in E_SCENES]

PIPELINE_COUNTS = dict(A=100, B=50, C=50, D=50, E=50)
PIPELINE_SIZE = sum(PIPELINE_COUNTS.values())  # 300
BLOCKS = 5
CATEGORY_CASES = dict(A=_A, B=_B, C=_C, D=_D, E=_E)
IMAGE_KINDS = ('lighting', 'colour_cast', 'overexposure', 'noise_blur')


def variants(category):
    """[(kind, [params of each distinct variant])] of a category, in order."""
    out = []
    for _, kind, params in CATEGORY_CASES[category]:
        entry = next((k for k in out if k[0] == kind), None)
        if entry is None:
            entry = (kind, [])
            out.append(entry)
        if params not in entry[1]:
            entry[1].append(params)
    return out


def _even(total, n):
    return [total//n + (1 if k < total % n else 0) for k in range(n)]


def _category(category):
    """The category's rollouts: every sub-kind, and every variant of a sub-kind, an even share, interleaved so that
    each of the BLOCKS consecutive slices holds a near-even mix (b1_generalization.py)."""
    want = []
    kinds = variants(category)
    for (kind, params_list), n_kind in zip(kinds, _even(PIPELINE_COUNTS[category], len(kinds))):
        for params, n in zip(params_list, _even(n_kind, len(params_list))):
            want.append([(category, kind, params), n])
    order, placed = [], [0]*len(want)
    while len(order) < PIPELINE_COUNTS[category]:
        j = min((j for j in range(len(want)) if placed[j] < want[j][1]), key=lambda j: ((placed[j]+1)/want[j][1], j))
        placed[j] += 1
        order.append(want[j][0])
    return order


def _build_pipeline():
    per = {c: _category(c) for c in PIPELINE_COUNTS}
    out = []
    for b in range(BLOCKS):
        for c in PIPELINE_COUNTS:
            n = PIPELINE_COUNTS[c]//BLOCKS
            out += per[c][b*n:(b+1)*n]
    assert len(out) == PIPELINE_SIZE
    return out


PIPELINE = _build_pipeline()


def in_suite(seed):
    return SUITE_FIRST <= seed < SUITE_FIRST + PIPELINE_SIZE


def suite_case(seed):
    if not in_suite(seed):
        raise ValueError(f'seed {seed} is outside the a4 generalization pipeline {SUITE_FIRST}-'
                         f'{SUITE_FIRST+PIPELINE_SIZE-1}')
    category, kind, params = PIPELINE[seed - SUITE_FIRST]
    return dict(category=category, kind=kind, params=dict(params), seed=seed)


def forced_case(spec, seed):
    """CATEGORY/KIND/VARIANT (e.g. B/robot_position/0) on any seed, for previews; E/cross_scene/<environment name>
    previews any placed environment, also one outside E_SCENES."""
    category, kind, variant = spec.split('/')
    if (category, kind) == ('E', 'cross_scene') and not variant.isdigit():
        if variant not in kosmo_placements()['scenes']:
            raise ValueError(f'no placement for the environment {variant}')
        return dict(category=category, kind=kind, params=dict(scene=variant), seed=seed, forced_on_seed=seed)
    found = [p for k, ps in variants(category) if k == kind for p in ps]
    if not found:
        raise ValueError(f'no generalization sub-kind {category}/{kind}')
    return dict(category=category, kind=kind, params=dict(found[int(variant)]), seed=seed, forced_on_seed=seed)


def describe(case):
    return f"{case['category']}/{case['kind']} {case['params']}"


def draw(case):
    """The case's drawn value (B ranges), fixed by the seed: metres or degrees, or None."""
    p = case['params']
    r = p.get('range_m') or p.get('range_deg')
    if r is None:
        return None
    rng = np.random.default_rng([0xA4, int(case['seed'])])
    return round(float(rng.uniform(*r)), 4)


def garment_scale(case):
    """The garment's uniform scale of a C case, else None."""
    return float(case['params']['scale']) if case['category'] == 'C' else None


def scaled_garment_file(scale):
    """The derived physics file of the garment at ``scale`` (built on first use), relative to the repository."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        'a4_gen_tool_scaled_garment', REPO/'evaluation/runners/task_data/a4/tools/generalization/scaled_garment.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return str(module.scaled_garment(REPO/GARMENT_SOURCE, scale).relative_to(REPO))


def distractors(index):
    """The layout entries of distractor set ``index`` (world places from the wall frame)."""
    out = []
    for k, (asset, loader, uv, yaw) in enumerate(DISTRACTOR_SETS[index]):
        x, y = to_world(uv)
        out.append(dict(name=f'distractor_{k}_{asset.rsplit(":", 1)[1]}', asset_id=asset, loader=loader,
                        position_m=[round(float(x), 4), round(float(y), 4), 0.],
                        rotation_deg=[0., 0., round(float(yaw) + WALL_DEG, 3)]))
    return out


def edit_config(config, case):
    """The configuration-level conditions on an a4 task config (in place, before the scene builds); returns a record
    of what was applied. A2 distractors, B robot start / rack place, C the garment's file, D ready arm posture."""
    layout, kind, p = config['layout'], case['kind'], case['params']
    rand = config.setdefault('randomization', {})
    record = {}
    value = draw(case)
    if value is not None:
        record['drawn'] = value
    rack = next(i for i in layout['add_instances'] if i['name'] == RACK)
    if kind == 'robot_position':
        shift = value*(AXES[p['axis']][0]*U + AXES[p['axis']][1]*V)
        start = layout['robot_start']
        start['position_xy_m'] = [round(float(a + b), 4) for a, b in zip(start['position_xy_m'], shift)]
        rand['L3']['robot']['xy_m'] = [0., 0.]  # this case sets the position; the heading keeps +-20 deg
        record['robot_start'] = dict(start)
    elif kind == 'robot_heading':
        start = layout['robot_start']
        start['yaw_deg'] = round(start['yaw_deg'] + p['sign']*value, 3)
        rand['L3']['robot']['yaw_deg'] = 0.  # this case sets the heading; the position keeps +-0.15 m
        record['robot_start'] = dict(start)
    elif kind in ('rack_along_wall', 'rack_off_wall'):
        # the rack's layout place moves (the garment hangs on it: the loader places it with its stand); L1 keeps the
        # training's +-5 cm and +-30 deg about the moved place
        shift = value*(AXES[p['axis']][0]*U + AXES[p['axis']][1]*V)
        rack['position_m'] = [round(float(rack['position_m'][0] + shift[0]), 4),
                              round(float(rack['position_m'][1] + shift[1]), 4), *rack['position_m'][2:]]
        record['rack'] = dict(position_m=list(rack['position_m']), rotation_deg=list(rack['rotation_deg']))
    elif kind == 'rack_turn':
        rack['rotation_deg'] = [*rack['rotation_deg'][:2], round(float(rack['rotation_deg'][2]) + p['sign']*value, 3)]
        rand['L1']['objects'][RACK]['yaw_deg'] = 0.  # this case sets the turn; the place keeps +-5 cm
        record['rack'] = dict(position_m=list(rack['position_m']), rotation_deg=list(rack['rotation_deg']))
    elif kind in ('larger_garment', 'smaller_garment'):
        garments = layout['add_garments']
        for garment in garments:
            if garment['file'] == GARMENT_SOURCE:
                garment['file'] = scaled_garment_file(p['scale'])
        record['garments'] = [dict(name=g['name'], file=g['file']) for g in garments]
        record['rule'] = ('the same fabric at another size on the same rack: rest shape and settled hang x s about '
                          'the top on the hook, mass x s^2, materials unchanged (tools/generalization/scaled_garment.py)')
    elif kind == 'distractors':
        fixed = layout.setdefault('add_fixed_objects', [])
        fixed += distractors(p['set'])
        record['distractors'] = [d for d in fixed if d['name'].startswith('distractor_')]
    elif kind == 'arm_posture':
        # a4.start_upper_body reads the ready posture from the config, and the reset's stable standing holds it
        arms = config['episode']['ready_arms']
        for joint, offset in p['offsets_deg'].items():
            side, name = joint.split('_', 1)
            arms[side][name] = round(float(arms[side][name]) + math.radians(offset), 4)
        record['ready_posture'] = {side: dict(arms[side]) for side in ('left', 'right')}
    return record


def floor_corners():
    """A3: the overlay's four corners (world x, y), counter-clockwise, and their texture coordinates in metres."""
    (u0, u1), (v0, v1) = FLOOR_REGION_UV
    uv = np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]], float)
    return to_world(uv).round(4).tolist(), uv.tolist()


def render_options(case, scene_dir=None):
    """The live renderer's conditions (a4_gen_cameras.py): A3 floor, A7 camera pitch, E scene (a4's placement);
    ``scene_dir``: the kosmo_assets download (default $HB_KOSMO_ASSETS_DIR)."""
    kind, p = case['kind'], case['params']
    if kind == 'cross_scene':  # the capture under its Z-up transform, then the placement
        doc = kosmo_placements()
        place = doc['scenes'][p['scene']]
        root = Path(scene_dir or os.environ.get(KOSMO_DIR_ENV) or '')
        return dict(scene=dict(usd=str(root/place['usd']), prim=place['prim'],
                               capture_to_z_up=place['capture_to_z_up'], yaw_deg=place['yaw_deg'],
                               translate_m=[*place['translate_xy_m'], -place['floor_z']], scene_id=p['scene'],
                               start_xy_in_scene=place['start_xy'], heading_in_scene_deg=place['heading_deg'],
                               revision=doc['revision'], gaussian_sha256=place.get('gaussian_sha256'), keep=[RACK]))
    if kind == 'floor_texture':
        corners, st = floor_corners()
        return dict(floor=dict(texture=b6.FLOOR_TEXTURES[p['texture']], corners_xy=corners, st_m=st,
                               region_uv=FLOOR_REGION_UV, tile_m=b6.FLOOR_TILE_M))
    if kind == 'camera_pose':
        return dict(camera_pitch_deg=dict(ego_view=p['pitch_deg'], chest=p['pitch_deg']))
    return {}


def post_image(case, view, image, seed, frame):
    """A1/A4/A5/A6 on one rendered policy view: b6_generalization.post_image (the unified A)."""
    return b6.post_image(case, view, image, seed, frame)


if __name__ == '__main__':  # the plan: every seed's case
    for s in range(SUITE_FIRST, SUITE_FIRST + PIPELINE_SIZE):
        c = suite_case(s)
        print(s, describe(c), '' if draw(c) is None else f'drawn {draw(c)}')
