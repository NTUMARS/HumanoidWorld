"""B1 generalization suite: the trained b1 policies (rice ball into the microwave, door closed), frozen,
evaluated under conditions the v2 training data never showed, applied at deployment only, in the closed-loop runner
b1_policy_eval.py (through b1_gen_eval.py). Standard pipeline (evaluation/README.md#standard-evaluation-pipeline):
A 100 + B 50 + C 50 + D 50 + E 50 = 300 rollouts per checkpoint, seeds SUITE_FIRST..SUITE_FIRST+299 (``PIPELINE``); a
seed's case is fixed by its offset. Five blocks of 60 (A 20, B/C/D/E 10 each), every sub-kind and every variant of a
sub-kind used evenly (counts differ by at most one).

Training randomization of the v2 dataset (configs/tasks/b1.yaml): the robot start (-2.594, -4.601), yaw -90 deg (it
faces -y, the desk; its left is +x, the microwave side) +-0.15 m in x and y, +-20 deg; the rice ball +-5 cm in x and y,
+-20 deg yaw; desk and microwave fixed; no image augmentation beyond the dataset's own views. Where a case draws a
value from a range (B), the draw is fixed by the seed (``draw``); a quantity the case does not set keeps the training
randomization (L1 rice ball, L3 robot start), the A7 rule: only the component a case changes leaves the training range.

  A visual appearance (100): the unified A of b6_generalization.py (b6 and b7 use the same), the same seven sub-kinds
    and magnitudes: A1 lighting (image gain 0.25 / 0.30 / 0.35), A2 distractors (3 sets of project objects on the
    desk's back half, behind the rice ball and beside the microwave, off the carry path), A3 floor texture (wood /
    tiles / carpet over the floor in front of the desk), A4 colour cast (cool / warm / green), A5 overexposure +2 EV,
    A6 noise 10/255 + blur 1 px at 224, A7 camera pose (head and chest mounts pitched +12 / -12 deg).
  B spatial layout (50): B1 robot position (1 component outside the training +-0.15 m: right -x 0.25-0.40 m, left +x
    0.25-0.40 m, back +y 0.25-0.50 m; 0.4 m ahead is the desk), B2 robot heading (+-25..40 deg off -90), B3 microwave
    position (toward the rice ball -x 5-10 cm, or back on the desk -y 10-20 cm; its cavity, the success box, moves
    with it), B4 rice ball placement (beyond L1: toward the microwave +x 8-15 cm, back -y 8-15 cm, front +y 6-9 cm;
    yaw keeps L1).
  C object geometry (50): the rice ball scaled x1.5 in height (C1 taller) or x1.3 in its two horizontal axes (C2 wider),
    mass and inertia with the volume (tools/generalization/make_scaled_rice.py), placed on the desk at its own bottom;
    its L1 randomization kept.
  D robot state (50): the initial arm posture (b6's five postures: right / left shoulder forward 30 deg, both elbows
    bent 30 deg, arms out 20 deg, a mixed one), the offsets added to the task's neutral standing arms.
  E cross scene (50): five Kosmo environments, ten seeds per room, with the original desk, microwave and rice ball.
    The shared A1 placement bounds contain the entire B1 footprint in the same world frame.

Where each condition acts (b1_gen_eval.py): config before the scene builds (A2, B, C: ``edit_config``), the start arm
posture (D: ``arm_offsets_rad``), the live renderer's stage and camera mounts (A3, A7, E: ``render_options`` through
b1_gen_cameras.py), the policy's images after rendering (A1, A4, A5, A6: ``post_image``, b6's).
"""
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

import b6_generalization as b6  # the unified A: cases, post_image, floor textures

SUITE_FIRST = 210000
RICE, DESK, MICROWAVE = 'rice_ball', 'b3_desk', 'microwave'
KEEP_OBJECTS = (RICE, DESK, MICROWAVE)  # E: the task's own objects stay visible
DESK_TOP_Z = .754
RICE_HALF_HEIGHT_M = .0282  # the rice ball's vertical half extent (its local y, world z at the layout rotation)

# A: b6's A cases verbatim except where a position is b6's room (A2 distractor sets, A3 floor region)
_A = [c for c in b6.CASES if c[0] == 'A']
# A2: project objects on the desk's back half (desk top x -2.5..-1.3, y -5.65..-4.9; the rice ball at x -2.35, y -5.10
# +-5 cm, carried toward the microwave x -1.82..-1.38, y -5.27..-4.93 along the desk front): a row just behind the rice
# ball (close to the target), front edges at y -5.27..-5.28, about 13 cm behind the nominal rice
# ball's back edge (y -5.144) and 8 cm behind its farthest drawn back edge (y -5.194: +-5 cm, +-20 deg), x -2.47..-2.0;
# never beside it on the +x carry path (asset id, xyz, yaw)
DISTRACTOR_SETS = (
    [('object:project:chip_barrel_scan_001', (-2.36, -5.31, DESK_TOP_Z), 0.),           # rim r 4.1 cm
     ('object:project:square_tea_bottle_500ml_001', (-2.18, -5.32, DESK_TOP_Z), 20.)],  # ~6.5 cm square
    [('object:project:ceramic_studio_pitcher_001', (-2.40, -5.31, DESK_TOP_Z), 0.),     # r 3.7 cm, spout/handle along x
     ('object:project:ceramic_studio_glaze_bottle_002', (-2.24, -5.31, DESK_TOP_Z), 0.),
     ('object:project:ceramic_studio_glaze_bottle_001', (-2.10, -5.32, DESK_TOP_Z), 0.)],
    [('object:project:workshop_hammer_stand_001', (-2.38, -5.33, DESK_TOP_Z), 90.),     # 18 x 11 cm at yaw 90
     ('object:project:chip_barrel_scan_001', (-2.18, -5.31, DESK_TOP_Z), 0.),
     ('object:project:square_tea_bottle_500ml_001', (-2.04, -5.32, DESK_TOP_Z), -30.)],
)
FLOOR_REGION_XY = ((-3.1, -1.2), (-5.6, -3.8))  # x range, y range (m): the start area and the floor under the desk (in the head view)
# B: ranges (m, deg) of the one component a case moves; the draw is fixed by the seed (draw())
_B = ([('B', 'robot_position', dict(axis=a, range_m=r)) for a, r in (('-x', (.25, .40)), ('+x', (.25, .40)),
                                                                     ('+y', (.25, .50)))]
      + [('B', 'robot_heading', dict(sign=s, range_deg=(25., 40.))) for s in (1, -1)]
      + [('B', 'microwave_position', dict(axis=a, range_m=r)) for a, r in (('-x', (.05, .10)), ('-y', (.10, .20)))]
      + [('B', 'rice_placement', dict(axis=a, range_m=r)) for a, r in (('+x', (.08, .15)), ('-y', (.08, .15)),
                                                                       ('+y', (.06, .09)))])
_C = [('C', 'taller_rice', dict(scale_z=1.5)), ('C', 'wider_rice', dict(scale_xy=1.3))]
SCALED_RICE = dict(taller_rice='object:project:rice_roll_scan_big_1101_002_tall150',
                   wider_rice='object:project:rice_roll_scan_big_1101_002_wide130')
_D = [('D', 'arm_posture', dict(name=n, offsets_deg=o)) for n, o in b6._POSTURES]
# The A1 placement search uses the same world frame. Its verified rectangle extends 30 cm beyond
# B1 towards +y. Reuse the *world transforms*, not A1's nominal robot start or seed distribution.
PLACEMENTS = Path(__file__).resolve().parents[2]/'evaluation/task_suites/a1/kosmo_placements.json'
KOSMO_REVISION = 'dc5c9a37dd2c2bc63befac400cd0c91abec0f0e6'
KOSMO_DIR_ENV = 'HB_KOSMO_ASSETS_DIR'
E_SCENES = ('02_Kosmo_multi_room_residence', '11_002_industrial_equipment_room', '12_003_open_plan_office',
            '14_047_fresh_produce_market', '20_051_tiered_screening_room')
_E = [('E', 'cross_scene', dict(scene=s)) for s in E_SCENES]


def kosmo_manifest():
    data = json.loads(PLACEMENTS.read_text(encoding='utf-8'))
    if (data['source'] != 'hf://datasets/humanoid-benchmark/kosmo_assets' or data['revision'] != KOSMO_REVISION
            or any(a > lo or b < hi for (a, b), (lo, hi) in
                   zip(data['footprint_xy_m'], ((-3.1, -1.1), (-5.8, -3.9)), strict=True))):
        raise ValueError('B1 requires the pinned Kosmo placements covering its full footprint')
    return {s: data['scenes'][s] for s in E_SCENES}


def kosmo_scene(sid, scene_dir=None):
    place = kosmo_manifest()[sid]
    root = scene_dir or os.environ.get(KOSMO_DIR_ENV)
    if not root:
        raise ValueError(f'Set {KOSMO_DIR_ENV} to the kosmo_assets root containing environments/')
    path = (Path(root)/place['usd']).resolve()
    if not path.is_file():
        raise FileNotFoundError(f'Missing B1 E scene {path}. Run evaluation/runners/task_data/b1/tools/generalization/place_scenes.py')
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != place['gaussian_sha256'] or place['footprint_obstacle_points'] != 0:
        raise ValueError(f'Unverified B1 scene or obstructed placement: {sid}')
    return dict(usd=str(path), prim=place['prim'], capture_to_z_up=place['capture_to_z_up'],
                yaw_deg=place['yaw_deg'], translate_m=[*place['translate_xy_m'], -place['floor_z']],
                scene_id=sid, revision=KOSMO_REVISION, sha256=digest, keep=list(KEEP_OBJECTS))


PIPELINE_COUNTS = dict(A=100, B=50, C=50, D=50, E=50)
PIPELINE_SIZE = sum(PIPELINE_COUNTS.values())  # 300
BLOCKS = 5
CATEGORY_CASES = dict(A=_A, B=_B, C=_C, D=_D, E=_E)
AXES = {'+x': (1., 0.), '-x': (-1., 0.), '+y': (0., 1.), '-y': (0., -1.)}


def _variants(cases):
    """[(kind, [params of each distinct variant])] in order."""
    out = []
    for _, kind, params in cases:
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
    each of the BLOCKS consecutive slices holds a near-even mix (b7_generalization.py)."""
    want = []
    kinds = _variants(CATEGORY_CASES[category])
    for (kind, variants), n_kind in zip(kinds, _even(PIPELINE_COUNTS[category], len(kinds))):
        for params, n in zip(variants, _even(n_kind, len(variants))):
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
        raise ValueError(f'seed {seed} is outside the b1 generalization pipeline {SUITE_FIRST}-'
                         f'{SUITE_FIRST+PIPELINE_SIZE-1}')
    category, kind, params = PIPELINE[seed - SUITE_FIRST]
    return dict(category=category, kind=kind, params=dict(params), seed=seed)


def forced_case(spec, seed):
    """CATEGORY/KIND/VARIANT (e.g. B/robot_position/0) on any seed, for previews."""
    category, kind, variant = spec.split('/')
    variants = [p for k, ps in _variants(CATEGORY_CASES[category]) if k == kind for p in ps]
    if not variants:
        raise ValueError(f'no generalization sub-kind {category}/{kind}')
    return dict(category=category, kind=kind, params=dict(variants[int(variant)]), seed=seed, forced_on_seed=seed)


def describe(case):
    return f"{case['category']}/{case['kind']} {case['params']}"


def draw(case):
    """The case's drawn value (B ranges), fixed by the seed: metres or degrees, or None."""
    p = case['params']
    r = p.get('range_m') or p.get('range_deg')
    if r is None:
        return None
    rng = np.random.default_rng([0xB1, int(case['seed'])])
    return round(float(rng.uniform(*r)), 4)


def levels_for(case, levels):
    """The randomization levels: the plain evaluation's (L1 L3); a case narrows the level's range it overrides in
    ``edit_config`` instead of dropping the level."""
    return tuple(levels)


def _item(layout, name):
    for key in ('add_instances', 'add_fixed_objects'):
        for item in layout.get(key, []):
            if item['name'] == name:
                return item
    raise KeyError(name)


def edit_config(config, case):
    """The configuration-level conditions on a b1 task config (in place, before the scene builds); returns a record of
    what was applied. A2 distractors, B robot start / microwave / rice ball, C scaled rice ball."""
    layout, kind, p = config['layout'], case['kind'], case['params']
    rand = config.setdefault('randomization', {})
    record = {}
    value = draw(case)
    if value is not None:
        record['drawn'] = value
    if kind == 'robot_position':
        dx, dy = AXES[p['axis']]
        start = layout['robot_start']
        start['position_xy_m'] = [round(start['position_xy_m'][0] + dx*value, 4),
                                  round(start['position_xy_m'][1] + dy*value, 4)]
        rand['L3']['robot']['xy_m'] = [0., 0.]  # this case sets the position; the heading keeps +-20 deg
        record['robot_start'] = start
    elif kind == 'robot_heading':
        start = layout['robot_start']
        start['yaw_deg'] = round(start['yaw_deg'] + p['sign']*value, 3)
        rand['L3']['robot']['yaw_deg'] = 0.  # this case sets the heading; the position keeps +-0.15 m
        record['robot_start'] = start
    elif kind == 'microwave_position':
        dx, dy = AXES[p['axis']]
        item = _item(layout, MICROWAVE)
        item['position_m'] = [round(item['position_m'][0] + dx*value, 4), round(item['position_m'][1] + dy*value, 4),
                              item['position_m'][2]]
        record['microwave_position_m'] = item['position_m']
    elif kind == 'rice_placement':
        dx, dy = AXES[p['axis']]
        item = _item(layout, RICE)
        item['position_m'] = [item['position_m'][0] + dx*value, item['position_m'][1] + dy*value, item['position_m'][2]]
        rand['L1']['objects'][RICE]['xy_m'] = [0., 0.]  # this case sets the position; the yaw keeps +-20 deg
        record['rice_position_m'] = [round(v, 4) for v in item['position_m']]
    elif kind in SCALED_RICE:
        item = _item(layout, RICE)
        item['asset_id'] = SCALED_RICE[kind]
        if kind == 'taller_rice':  # scaled about its centre: lift it by the added half height to stand on the desk
            item['position_m'] = [*item['position_m'][:2], item['position_m'][2] + RICE_HALF_HEIGHT_M*(p['scale_z'] - 1)]
        record['rice_asset'] = item['asset_id']
        record['rice_position_m'] = [round(v, 4) for v in item['position_m']]
    elif kind == 'distractors':
        fixed = layout.setdefault('add_fixed_objects', [])
        for k, (asset, xyz, yaw) in enumerate(DISTRACTOR_SETS[p['set']]):
            fixed.append(dict(name=f'distractor_{k}_{asset.rsplit(":", 1)[1]}', asset_id=asset, loader='rigid_usd',
                              position_m=list(xyz), rotation_deg=[0., 0., float(yaw)]))
        record['distractors'] = [d for d in fixed if d['name'].startswith('distractor_')]
    return record


def arm_offsets_rad(case):
    """D: {joint name: offset rad} added to the neutral standing arms."""
    if case['kind'] != 'arm_posture':
        return {}
    return {f'{k}_joint': math.radians(v) for k, v in case['params']['offsets_deg'].items()}


def render_options(case, scene_dir=None):
    """The live renderer's conditions (b1_gen_cameras.py): A3 floor, A7 camera pitch, E scene (b1 placement)."""
    kind, p = case['kind'], case['params']
    if kind == 'floor_texture':
        return dict(floor=dict(texture=b6.FLOOR_TEXTURES[p['texture']], region_xy=FLOOR_REGION_XY,
                               tile_m=b6.FLOOR_TILE_M))
    if kind == 'camera_pose':
        return dict(camera_pitch_deg=dict(ego_view=p['pitch_deg'], chest=p['pitch_deg']))
    if kind == 'cross_scene':
        return dict(scene=kosmo_scene(p['scene'], scene_dir))
    return {}


def post_image(case, view, image, seed, frame):
    """A1/A4/A5/A6 on one rendered policy view: b6_generalization.post_image (the unified A)."""
    return b6.post_image(case, view, image, seed, frame)
