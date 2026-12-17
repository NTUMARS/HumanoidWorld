"""A1 generalization suite: the trained a1_bread_microwave policies (bread from the desk into the open
microwave), frozen, evaluated under conditions the A1 expert dataset never showed, applied at deployment only, in the
closed-loop runner a1_policy_eval.py (through a1_gen_eval.py). Standard pipeline (evaluation/README.md#standard-
evaluation-pipeline): A 100 + B 50 + C 50 + D 50 + E 50 = 300 rollouts per checkpoint, seeds SUITE_FIRST..+299
(``PIPELINE``); a seed's case is fixed by its offset. Five blocks of 60 (A 20, B/C/D/E 10 each), every sub-kind and
every variant of a sub-kind used evenly (counts differ by at most one). Built as b1_generalization.py (the same desk and
microwave in the same room), with A1's own start, bread and arms.

Training randomization of the A1 dataset (configs/tasks/a1_bread_microwave.yaml): the robot start (-2.47, -3.95), yaw
-90 deg (it faces -y, the desk; its left is +x, the microwave side) +-0.15 m in x and y, +-20 deg; the bread (a 13 x 6.6
x 4.1 cm roll) at (-2.30, -5.00) +-5 cm in x and y, +-20 deg; desk and microwave fixed (door open at -105 deg); the
start pose b6's real teleop start (both forearms raised in front, expert.start_arms). Where a case draws a value from a
range (B), the draw is fixed by the seed (``draw``); a quantity the case does not set keeps the training randomization
(the A7 rule: only the component a case changes leaves the training range), drawn exactly as in the plain run of the
same seed (``edit_config``).

  A visual appearance (100): b6's unified A (b6_generalization.py, also b1's), the same seven sub-kinds and magnitudes:
    A1 lighting (image gain 0.25 / 0.30 / 0.35), A2 distractors (3 sets of project objects in a row on the desk's back
    half, behind the bread, off the carry path), A3 floor texture (wood / tiles / carpet over the start area and the
    floor under the desk), A4 colour cast (cool / warm / green), A5 overexposure +2 EV, A6 noise 10/255 + blur 1 px
    at 224, A7 camera pose (head and chest mounts pitched +12 / -12 deg).
  B spatial layout (50): B1 robot position (one component outside the training +-0.15 m: right -x 0.25-0.40 m, left +x
    0.25-0.40 m, back +y 0.25-0.40 m), B2 robot heading (+-25..40 deg off -90), B3 microwave position (toward the bread
    -x 5-10 cm, or back on the desk -y 10-20 cm; its cavity, the success box, moves with it), B4 bread placement
    (beyond L1: toward the microwave +x 8-15 cm, back -y 8-15 cm, away from the microwave -x 7-10 cm; its yaw keeps
    L1; no +y draw: the roll already sits 10 cm from the desk's front edge).
  C object geometry (50): the bread scaled uniformly about its base x1.15 (C1 larger) or x0.85 (C2 smaller); mass
    x s^3, inertia x s^5 (tools/generalization/make_scaled_bread.py); its L1 randomization kept.
  D robot state (50): the start arm posture (b6's five: right / left shoulder forward 30 deg, both elbows bent 30 deg,
    arms out 20 deg, a mixed one), the offsets added to the task's start arms (expert.start_arms, the raised forearms
    the reset settles to before frame 0).
  E cross scene (50): five kosmo_assets environments (hf://datasets/humanoid-benchmark/kosmo_assets,
    five of the 25), 10 rollouts each, ``E_SCENES``: a home,
    an industrial room, an office, a market and a screening room, chosen from the 17 whose best placement holds the
    A1 footprint (start area, desk, microwave) on the floor clear of furniture (01_EAI_single_room_apartment is the
    training room; seven others have furniture in it). Visual swap: the environment's full Gaussian capture at that
    placement (tools/generalization/place_kosmo.py -> evaluation/task_suites/a1/kosmo_placements.json); desk,
    microwave and bread stay, physics unchanged.
Where each condition acts (a1_gen_eval.py): config before the scene builds (A2, B, C, D: ``edit_config``), the live
renderer's stage and camera mounts (A3, A7, E: ``render_options`` through b1_gen_cameras.py), the policy's images
after rendering (A1, A4, A5, A6: ``post_image``, b6's).
"""
import copy
import json
import math
import os
from pathlib import Path

import numpy as np

import b6_generalization as b6  # the unified A: cases, post_image, floor textures, scenes, postures

SUITE_FIRST = 260000
PLAIN_SEEDS = range(230000, 230050)  # the standard pipeline's plain 50 of A1 (a1_policy_eval.py)
NOMINAL_START = (-2.47, -3.95, -90.)  # configs/tasks/a1_bread_microwave.yaml robot_start (x, y, yaw deg)
BREAD, DESK, MICROWAVE = 'bread', 'b3_desk', 'microwave'
KEEP_OBJECTS = (BREAD, DESK, MICROWAVE)  # E: the task's own objects stay visible
DESK_TOP_Z = .754

# A: b6's A cases verbatim except where a position is b6's room (A2 distractor sets, A3 floor region)
_A = [c for c in b6.CASES if c[0] == 'A']
# A2: project objects in a row on the desk's back half (desk top x -2.5..-1.3, y -5.65..-4.9; the bread at x -2.30,
# y -5.00 +-5 cm, its 6.6 cm width across y: the farthest drawn back edge about y -5.11; carried toward the microwave,
# x -1.85..-1.35, along the desk front): front edges at y -5.21..-5.23, about 10 cm behind the farthest bread draw,
# x -2.37..-1.95; never on the +x carry path in front (asset id, xyz, yaw)
DISTRACTOR_SETS = (
    [('object:project:chip_barrel_scan_001', (-2.31, -5.26, DESK_TOP_Z), 0.),           # rim r 4.1 cm
     ('object:project:square_tea_bottle_500ml_001', (-2.13, -5.27, DESK_TOP_Z), 20.)],  # ~6.5 cm square
    [('object:project:ceramic_studio_pitcher_001', (-2.35, -5.26, DESK_TOP_Z), 0.),     # r 3.7 cm
     ('object:project:ceramic_studio_glaze_bottle_002', (-2.19, -5.26, DESK_TOP_Z), 0.),
     ('object:project:ceramic_studio_glaze_bottle_001', (-2.05, -5.27, DESK_TOP_Z), 0.)],
    [('object:project:workshop_hammer_stand_001', (-2.33, -5.28, DESK_TOP_Z), 90.),     # 18 x 11 cm at yaw 90
     ('object:project:chip_barrel_scan_001', (-2.13, -5.26, DESK_TOP_Z), 0.),
     ('object:project:square_tea_bottle_500ml_001', (-1.99, -5.27, DESK_TOP_Z), -30.)],
)
FLOOR_REGION_XY = ((-3.1, -1.2), (-5.6, -3.6))  # x, y ranges (m): the start area and the floor under the desk
# B: ranges (m, deg) of the one component a case moves; the draw is fixed by the seed (draw())
_B = ([('B', 'robot_position', dict(axis=a, range_m=r)) for a, r in (('-x', (.25, .40)), ('+x', (.25, .40)),
                                                                     ('+y', (.25, .40)))]
      + [('B', 'robot_heading', dict(sign=s, range_deg=(25., 40.))) for s in (1, -1)]
      + [('B', 'microwave_position', dict(axis=a, range_m=r)) for a, r in (('-x', (.05, .10)), ('-y', (.10, .20)))]
      + [('B', 'bread_placement', dict(axis=a, range_m=r)) for a, r in (('+x', (.08, .15)), ('-y', (.08, .15)),
                                                                        ('-x', (.07, .10)))])
_C = [('C', 'larger_bread', dict(scale=1.15)), ('C', 'smaller_bread', dict(scale=.85))]
SCALED_BREAD = dict(larger_bread='object:project:butter_roll_okajima_001_s115',
                    smaller_bread='object:project:butter_roll_okajima_001_s085')
_D = [('D', 'arm_posture', dict(name=n, offsets_deg=o)) for n, o in b6._POSTURES]
# E: the kosmo_assets environments (E draws from the 25 open-sourced ones, minus the training room)
# placed for the A1 footprint by tools/generalization/place_kosmo.py; the placement file is versioned in the suite
KOSMO_PLACEMENTS = Path(__file__).resolve().parents[2]/'evaluation/task_suites/a1/kosmo_placements.json'
KOSMO_DIR_ENV = 'HB_KOSMO_ASSETS_DIR'  # the local kosmo_assets download at the placement file's revision


def kosmo_placements():
    return json.loads(KOSMO_PLACEMENTS.read_text())


# the five E environments (five of the 25), one per kind of place, all placed clear of furniture
E_SCENES = ('02_Kosmo_multi_room_residence', '11_002_industrial_equipment_room', '12_003_open_plan_office',
            '14_047_fresh_produce_market', '20_051_tiered_screening_room')
assert set(E_SCENES) <= set(kosmo_placements()['scenes']), 'an E environment without a clear placement'
_E = [('E', 'cross_scene', dict(scene=s)) for s in E_SCENES]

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
    each of the BLOCKS consecutive slices holds a near-even mix (b1/b7_generalization.py)."""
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
        raise ValueError(f'seed {seed} is outside the A1 generalization pipeline {SUITE_FIRST}-'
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


def all_variants():
    """Every CATEGORY/KIND/VARIANT spec (the preview list)."""
    return [f'{c}/{k}/{i}' for c in PIPELINE_COUNTS for k, ps in _variants(CATEGORY_CASES[c]) for i in range(len(ps))]


def describe(case):
    return f"{case['category']}/{case['kind']} {case['params']}"


def draw(case):
    """The case's drawn value (B ranges), fixed by the seed: metres or degrees, or None."""
    p = case['params']
    r = p.get('range_m') or p.get('range_deg')
    if r is None:
        return None
    rng = np.random.default_rng([0xA1, int(case['seed'])])
    return round(float(rng.uniform(*r)), 4)


def _item(layout, name):
    for key in ('add_instances', 'add_fixed_objects'):
        for item in layout.get(key, []):
            if item['name'] == name:
                return item
    raise KeyError(name)


def _resolve(config, seed, levels):
    from humanoid_newton.env.seed import resolve_episode
    return resolve_episode(copy.deepcopy(config), seed, levels)


def edit_config(config, case, seed, levels):
    """The configuration-level conditions on an A1 task config (in place, before the scene builds); returns a record of
    what was applied. A2 distractors, B robot start / microwave / bread, C scaled bread, D start arms.

    B robot position / heading and bread placement set one component to its target exactly while every random draw of
    the episode stays the same as the plain run of the seed (zeroing a range would drop its draw from the level's
    stream and shift every later draw, e.g. the heading): the
    training ranges stay, and the layout pose moves by the target minus the seed's own draw of that component, so
    pose = layout + draw = target. Checked by resolving the edited config (``ValueError`` otherwise); the record has
    the plain and the edited episode values."""
    layout, kind, p = config['layout'], case['kind'], case['params']
    record = {}
    value = draw(case)
    if value is not None:
        record['drawn'] = value
    plain = _resolve(config, seed, levels) if kind in ('robot_position', 'robot_heading', 'bread_placement') else None
    if kind == 'robot_position':
        dx, dy = AXES[p['axis']]
        start, l3 = layout['robot_start'], plain['values']['L3']
        nominal = list(start['position_xy_m'])
        target = [nominal[0] + dx*value, nominal[1] + dy*value]
        start['position_xy_m'] = [target[0] - l3['dx_m'], target[1] - l3['dy_m']]
        record.update(robot_start_target_xy_m=[round(v, 4) for v in target], plain_L3=l3)
    elif kind == 'robot_heading':
        start, l3 = layout['robot_start'], plain['values']['L3']
        target = start['yaw_deg'] + p['sign']*value
        start['yaw_deg'] = target - l3['dyaw_deg']
        record.update(robot_start_target_yaw_deg=round(target, 3), plain_L3=l3)
    elif kind == 'microwave_position':
        dx, dy = AXES[p['axis']]
        item = _item(layout, MICROWAVE)
        item['position_m'] = [round(item['position_m'][0] + dx*value, 4), round(item['position_m'][1] + dy*value, 4),
                              item['position_m'][2]]
        record['microwave_position_m'] = item['position_m']
    elif kind == 'bread_placement':
        dx, dy = AXES[p['axis']]
        item, l1 = _item(layout, BREAD), plain['values']['L1'][BREAD]
        target = [item['position_m'][0] + dx*value, item['position_m'][1] + dy*value]
        item['position_m'] = [target[0] - l1['dx_m'], target[1] - l1['dy_m'], item['position_m'][2]]
        record.update(bread_target_xy_m=[round(v, 4) for v in target], plain_L1=l1)
    elif kind in SCALED_BREAD:  # scaled about its base centre (the asset origin): it still stands on the desk
        item = _item(layout, BREAD)
        item['asset_id'] = SCALED_BREAD[kind]
        record['bread_asset'] = item['asset_id']
    elif kind == 'distractors':
        fixed = layout.setdefault('add_fixed_objects', [])
        for k, (asset, xyz, yaw) in enumerate(DISTRACTOR_SETS[p['set']]):
            fixed.append(dict(name=f'distractor_{k}_{asset.rsplit(":", 1)[1]}', asset_id=asset, loader='rigid_usd',
                              position_m=list(xyz), rotation_deg=[0., 0., float(yaw)]))
        record['distractors'] = [d for d in fixed if d['name'].startswith('distractor_')]
    elif kind == 'arm_posture':
        arms = config['expert']['start_arms']
        applied = {}
        for name, deg in p['offsets_deg'].items():
            side, joint = name.split('_', 1)
            arms[side][joint] = round(float(arms[side][joint]) + math.radians(deg), 4)
            applied[name] = arms[side][joint]
        record['start_arms'] = dict(left=dict(arms['left']), right=dict(arms['right']), changed=applied)
    if plain is not None:
        record['check'] = _check_one_factor(kind, plain, _resolve(config, seed, levels), record)
    return record


def _check_one_factor(kind, plain, edited, record):
    """The edited episode against the plain one: the case's component at its target, every other draw unchanged."""
    a, b = plain['robot_start'], edited['robot_start']
    pa, pb = plain['free_bodies'][BREAD], edited['free_bodies'][BREAD]
    out = dict(robot_xy_m=[round(v, 4) for v in b['position_xy_m']], robot_yaw_deg=round(b['yaw_deg'], 3),
               bread_xy_m=[round(v, 4) for v in pb['position_m'][:2]], bread_yaw_deg=round(pb['rotation_deg'][2], 3))
    same = lambda u, v: np.allclose(u, v, atol=1e-6)
    ok = {
        'robot_position': (same(b['position_xy_m'], record.get('robot_start_target_xy_m', [0, 0]))
                           and same(b['yaw_deg'], a['yaw_deg']) and same(pb['position_m'], pa['position_m'])),
        'robot_heading': (same(b['yaw_deg'], record.get('robot_start_target_yaw_deg', 0.))
                          and same(b['position_xy_m'], a['position_xy_m']) and same(pb['position_m'], pa['position_m'])),
        'bread_placement': (same(pb['position_m'][:2], record.get('bread_target_xy_m', [0, 0]))
                            and same(pb['rotation_deg'], pa['rotation_deg'])
                            and same(b['position_xy_m'], a['position_xy_m']) and same(b['yaw_deg'], a['yaw_deg'])),
    }[kind]
    if not ok:
        raise ValueError(f'{kind}: the edited episode is not the plain one with only this component moved: {out}')
    return out


def render_options(case, scene_dir=None):
    """The live renderer's conditions (a1_gen_cameras.py): A3 floor, A7 camera pitch, E scene (A1 placement);
    ``scene_dir``: the kosmo_assets download (default $HB_KOSMO_ASSETS_DIR)."""
    kind, p = case['kind'], case['params']
    if kind == 'floor_texture':
        return dict(floor=dict(texture=b6.FLOOR_TEXTURES[p['texture']], region_xy=FLOOR_REGION_XY,
                               tile_m=b6.FLOOR_TILE_M))
    if kind == 'camera_pose':
        return dict(camera_pitch_deg=dict(ego_view=p['pitch_deg'], chest=p['pitch_deg']))
    if kind == 'cross_scene':  # a1_gen_cameras.py: the capture under its Z-up transform, then the placement
        place = kosmo_placements()['scenes'][p['scene']]
        root = Path(scene_dir or os.environ.get(KOSMO_DIR_ENV) or '')
        return dict(scene=dict(usd=str(root/place['usd']), prim=place['prim'],
                               capture_to_z_up=place['capture_to_z_up'], yaw_deg=place['yaw_deg'],
                               translate_m=[*place['translate_xy_m'], -place['floor_z']], scene_id=p['scene'],
                               start_xy_in_scene=place['start_xy'], heading_in_scene_deg=place['heading_deg'],
                               keep=list(KEEP_OBJECTS)))
    return {}


def post_image(case, view, image, seed, frame):
    """A1/A4/A5/A6 on one rendered policy view: b6_generalization.post_image (the unified A)."""
    return b6.post_image(case, view, image, seed, frame)
