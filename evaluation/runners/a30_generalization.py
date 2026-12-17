"""A30 generalization suite: the trained a30 policies (walk round the shoe cabinet, umbrella into the stand
tip first, let go; 079 home entrance), frozen, evaluated under conditions the c13 training data never showed, applied
at deployment only, in the closed-loop runner a30_policy_eval.py (through a30_gen_eval.py). Standard pipeline
(evaluation/README.md#standard-evaluation-pipeline): A 100 + B 50 + C 50 + D 50 + E 50 = 300 rollouts per checkpoint,
seeds SUITE_FIRST..SUITE_FIRST+299 (``PIPELINE``); a seed's case is fixed by its offset. Five blocks of 60 (A 20,
B/C/D/E 10 each), every sub-kind and every variant of a sub-kind used evenly (counts differ by at most one), as
b1_generalization.py.

Training randomization of the c13 dataset (configs/tasks/a30.yaml, recipe v4a): the robot start (5.86, -1.07), yaw
-73 deg (it faces about -y, toward the stand; its left is about +x, the cabinet side) +-0.15 m in x and y, +-15 deg;
the umbrella stand (6.86, -2.613) x +-10 cm (front = -x, toward the room), y 0..-10 cm (away from the shoe cabinet it
leans on), no yaw; the umbrella always starts in the right fist (a30.reset). A quantity a case does not set keeps the
training randomization (L1 stand, L3 robot start).

  A visual appearance (100): the unified A of b6_generalization.py (b1, b6, b7 use the same), the same seven sub-kinds
    and magnitudes: A1 lighting (image gain 0.25 / 0.30 / 0.35), A2 distractors (3 sets of the installed project floor
    objects in the entrance, in the start view, 0.5 m or more off the walk; ``DISTRACTOR_SETS``), A3 floor texture
    (wood / tiles / carpet over the entrance floor), A4 colour cast (cool / warm / green), A5 overexposure +2 EV, A6
    noise 10/255 + blur 1 px at 224, A7 camera pose (head and chest mounts pitched +12 / -12 deg).
  B spatial layout (50): B1 robot position (one component outside the training +-0.15 m: -x / +x 0.25-0.40 m, back
    +y 0.25-0.40 m; the entrance floor is clear 0.6 m or more there, occupancy.npz), B2 robot heading (+-25..35 deg off
    -73), B3 stand position (beyond L1: front -x 13-20 cm, or right -y 12-20 cm from the layout pose; not back +x nor
    left +y, the cabinet; the success test follows the stand).
  C object geometry (50): the stand scaled x1.2 in height (C1 taller: rim 0.60 m) or x0.85 in its two horizontal axes
    (C2 narrower: bore radius 5.87 cm), mass and inertia with the volume (evaluation/runners/task_data/a30/tools/generalization/
    make_scaled_stands.py); the success test uses the scaled rim and bore; its L1 randomization kept. Not wider: the
    stand stands 8 cm from the cabinet.
  D robot state (50): the initial arm posture (b6's five postures: right / left shoulder forward 30 deg, both elbows
    bent 30 deg, arms out 20 deg, a mixed one), the offsets added to the task's start upper body before reset's settle
    (the umbrella is put into the right fist from the measured wrist, so it follows the posture).
  E cross scene (50): 5 Kosmo environments x 10 (``KOSMO_E_SCENES``), from those of HF
    humanoid-benchmark/kosmo_assets that admit a sensible a30 placement (21 of 25, ``KOSMO_PLACED``): the five best
    placement scores, 03_079 left out (the 079 capture itself, not another scene). The physics stays the 079 entrance (visual swap,
    b1_gen_cameras.py), so the room is placed to agree with it, not just as another background: its
    furniture and walls where 079 has the shoe cabinet, the walls and the dining table, the robot's path on clear
    captured floor, the stand on floor against something (evaluation/runners/task_data/a30/tools/generalization/kosmo_place.py); the
    full Gaussian capture cropped round it (kosmo_scenes.py -> A30_KOSMO_DIR/<env>/scene_a30.usdc; the placements are
    fixed in evaluation/runners/task_data/a30/tools/generalization/placements_kosmo_a30.json, committed); the umbrella and the stand stay visible, the 079 splat is hidden. The short test (10 per
    sub-kind) draws its 10 scenes at random from the placed ones (``QUICK_E_SCENES``). Needs the built scenes.

Where each condition acts (a30_gen_eval.py): config before the scene builds (A2, B, C: ``edit_config``), the start
upper body (D: ``arm_offsets_rad``), the live renderer's stage and camera mounts (A3, A7, E: ``render_options`` through
b1_gen_cameras.py), the policy's images after rendering (A1, A4, A5, A6: ``post_image``, b6's).
"""
import math
from pathlib import Path

import numpy as np

import b6_generalization as b6  # the unified A: cases, post_image, floor textures, scenes, postures

SUITE_FIRST = 240000
PLAIN_FIRST, PLAIN_SIZE = 230000, 50  # the standard pipeline's plain 50 of task a30
NOMINAL_START = (5.86, -1.07, -73.)  # configs/tasks/a30.yaml robot_start (x, y, yaw deg)
STAND, UMBRELLA = 'umbrella_stand', 'umbrella'
KEEP_OBJECTS = (STAND, UMBRELLA)  # E: the task's own objects stay visible

# A: b6's A cases verbatim except where a position is b6's room (A2 distractor sets, A3 floor region)
_A = [c for c in b6.CASES if c[0] == 'A']
# A2: installed project floor objects (assets/index.json entries) on clear entrance
# floor (hws_079 occupancy.npz: 0.2 m or more from the walls, the cabinet and the low furniture west of the walk), all
# 0.5 m or more from the walk (start (5.86, -1.07) -> via (6.3, -2.3) -> stance (6.52, -2.585)) and 0.4 m or more
# from the stand: P1 (5.50, -1.60) front-right of the start, P2 (6.60, -1.45) front-left, P3 (6.25, -3.05) by the
# south wall (asset id, loader, xyz, yaw deg)
DISTRACTOR_SETS = (  # only floor objects that load (newton_usd present, the stage composes)
    [('object:project:plastic_tote_blue_lid_001', 'rigid_usd', (6.60, -1.45, 0.), 0.)],
    [('object:project:plastic_tote_blue_lid_001', 'rigid_usd', (6.25, -3.05, 0.), 0.),
     ('object:project:parcel_light_grip_001', 'rigid_usd', (5.50, -1.60, 0.), 20.)],
    [('object:project:parcel_light_grip_001', 'rigid_usd', (5.50, -1.60, 0.), 30.),
     ('object:project:plastic_tote_blue_lid_half_001', 'rigid_usd', (6.25, -3.05, 0.), 0.),
     ('object:project:plastic_tote_blue_lid_001', 'rigid_usd', (6.60, -1.45, 0.), 90.)],
)
FLOOR_REGION_XY = ((5.3, 7.0), (-3.2, -0.6))  # x range, y range (m): the start area, the walk and the stand
# B: ranges (m, deg) of the one component a case moves; the draw is fixed by the seed (draw())
_B = ([('B', 'robot_position', dict(axis=a, range_m=(.25, .40))) for a in ('-x', '+x', '+y')]
      + [('B', 'robot_heading', dict(sign=s, range_deg=(25., 35.))) for s in (1, -1)]
      + [('B', 'stand_position', dict(axis=a, range_m=r)) for a, r in (('-x', (.13, .20)), ('-y', (.12, .20)))])
_C = [('C', 'taller_stand', dict(scale_z=1.2)), ('C', 'narrower_stand', dict(scale_xy=.85))]
SCALED_STANDS = dict(taller_stand='object:project:umbrella_stand_ceramic_001_tall120',
                     narrower_stand='object:project:umbrella_stand_ceramic_001_narrow085')
_D = [('D', 'arm_posture', dict(name=n, offsets_deg=o)) for n, o in b6._POSTURES]
KOSMO_SCENES = (  # kosmo_assets environments/ (README order)
    '01_EAI_single_room_apartment', '02_Kosmo_multi_room_residence', '03_079_residential_interior',
    '04_085_residential_interior', '05_089_residential_interior', '06_081_furnished_residential_interior',
    '07_082_furnished_residential_interior', '08_086_furnished_residential_interior', '09_087_residential_interior',
    '10_080_residential_interior', '11_002_industrial_equipment_room', '12_003_open_plan_office',
    '13_008_office_break_area', '14_047_fresh_produce_market', '15_041_multi_level_commercial_space',
    '16_040_sofa_showroom', '17_075_communal_laundry', '18_067_restaurant_dining_room', '19_058_hotel_guest_room',
    '20_051_tiered_screening_room', '21_029_reception_and_service_area', '22_045_medical_clinic_and_waiting_area',
    '23_035_beauty_treatment_room', '24_044_hair_salon', '25_024_building_materials_showroom_and_storage')
# no sensible a30 placement (evaluation/runners/task_data/a30/tools/generalization/kosmo_place.py: the room's furniture and walls where
# 079 has its obstacles, the path clear captured floor, the stand on floor against something; a placement counts when
# 55 % or more of the 079 obstacle cells are matched): 09 and 14 no candidate meets the hard constraints; 20 only a
# wall matches (the robot would walk round the cabinet in open floor); 23 the stand half on uncaptured floor
KOSMO_EXCLUDED = ('09_087_residential_interior', '14_047_fresh_produce_market', '20_051_tiered_screening_room',
                  '23_035_beauty_treatment_room')
KOSMO_PLACED = tuple(s for s in KOSMO_SCENES if s not in KOSMO_EXCLUDED)  # 21
# the short test's 10 E scenes: drawn at random from the placed ones, without replacement, seed 240500
QUICK_E_SCENES = tuple(KOSMO_PLACED[i] for i in np.random.default_rng(240500).choice(len(KOSMO_PLACED), 10,
                                                                                     replace=False))
# the suite's E: 5 scenes x 10, the five best placement scores (kosmo_place.py) of the placed ones,
# 03_079 left out (the 079 capture itself): hotel room 0.70, hair salon 0.69, multi-room residence 0.69, reception
# 0.67, residential 089 0.66
KOSMO_E_SCENES = ('19_058_hotel_guest_room', '24_044_hair_salon', '02_Kosmo_multi_room_residence',
                  '21_029_reception_and_service_area', '05_089_residential_interior')
_E = [('E', 'cross_scene', dict(scene=s)) for s in KOSMO_E_SCENES]
_REPO = Path(__file__).resolve().parents[2]
# the built scenes (kosmo_scenes.py OUT_DIR; git-ignored); override: A30_KOSMO_DIR
KOSMO_DIR = str(_REPO/'cache/a30_kosmo')
# the fixed placements (kosmo_place.py, committed): render_options and kosmo_scenes.py read them, nothing re-places
PLACEMENTS = _REPO/'evaluation/runners/task_data/a30/tools/generalization/placements_kosmo_a30.json'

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
    each of the BLOCKS consecutive slices holds a near-even mix (b1_generalization.py)."""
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


def is_plain(seed):
    return PLAIN_FIRST <= seed < PLAIN_FIRST + PLAIN_SIZE


def suite_case(seed):
    if not in_suite(seed):
        raise ValueError(f'seed {seed} is outside the a30 generalization pipeline {SUITE_FIRST}-'
                         f'{SUITE_FIRST+PIPELINE_SIZE-1}')
    category, kind, params = PIPELINE[seed - SUITE_FIRST]
    return dict(category=category, kind=kind, params=dict(params), seed=seed)


def forced_case(spec, seed):
    """CATEGORY/KIND/VARIANT (e.g. B/stand_position/0) on any seed, for previews and the short test; E/cross_scene/
    quickK: the short test's K-th scene (QUICK_E_SCENES)."""
    category, kind, variant = spec.split('/')
    if variant.startswith('quick'):
        return dict(category='E', kind='cross_scene', params=dict(scene=QUICK_E_SCENES[int(variant[5:])]), seed=seed,
                    forced_on_seed=seed)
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
    rng = np.random.default_rng([0xA30, int(case['seed'])])
    return round(float(rng.uniform(*r)), 4)


def _item(layout, name):
    for key in ('add_instances', 'add_fixed_objects'):
        for item in layout.get(key, []):
            if item['name'] == name:
                return item
    raise KeyError(name)


def edit_config(config, case):
    """The configuration-level conditions on an a30 task config (in place, before the scene builds); returns a record
    of what was applied. A2 distractors, B robot start / stand position, C scaled stand (and its success geometry)."""
    layout, kind, p = config['layout'], case['kind'], case['params']
    rand = config.setdefault('randomization', {})
    success = config['success']
    record = {}
    value = draw(case)
    if value is not None:
        record['drawn'] = value
    if kind == 'robot_position':
        dx, dy = AXES[p['axis']]
        start = layout['robot_start']
        start['position_xy_m'] = [round(start['position_xy_m'][0] + dx*value, 4),
                                  round(start['position_xy_m'][1] + dy*value, 4)]
        rand['L3']['robot']['xy_m'] = [0., 0.]  # this case sets the position; the heading keeps +-15 deg
        record['robot_start'] = start
    elif kind == 'robot_heading':
        start = layout['robot_start']
        start['yaw_deg'] = round(start['yaw_deg'] + p['sign']*value, 3)
        rand['L3']['robot']['yaw_deg'] = 0.  # this case sets the heading; the position keeps +-0.15 m
        record['robot_start'] = start
    elif kind == 'stand_position':
        dx, dy = AXES[p['axis']]
        item = _item(layout, STAND)
        item['position_m'] = [round(item['position_m'][0] + dx*value, 4), round(item['position_m'][1] + dy*value, 4),
                              item['position_m'][2]]
        rand['L1']['objects'][STAND]['xy_m'] = [0., 0.]  # this case sets the position (no yaw in training either)
        success['stand_xy_m'] = item['position_m'][:2]
        record['stand_position_m'] = item['position_m']
    elif kind in SCALED_STANDS:
        item = _item(layout, STAND)
        item['asset_id'] = SCALED_STANDS[kind]
        success['stand_height_m'] = round(success['stand_height_m']*p.get('scale_z', 1.), 5)
        success['stand_inner_radius_m'] = round(success['stand_inner_radius_m']*p.get('scale_xy', 1.), 5)
        record['stand_asset'] = item['asset_id']
        record['success_geometry'] = dict(stand_height_m=success['stand_height_m'],
                                          stand_inner_radius_m=success['stand_inner_radius_m'])
    elif kind == 'distractors':
        fixed = layout.setdefault('add_fixed_objects', [])
        for k, (asset, loader, xyz, yaw) in enumerate(DISTRACTOR_SETS[p['set']]):
            fixed.append(dict(name=f'distractor_{k}_{asset.rsplit(":", 1)[1]}', asset_id=asset, loader=loader,
                              position_m=list(xyz), rotation_deg=[0., 0., float(yaw)]))
        record['distractors'] = [d for d in fixed if d['name'].startswith('distractor_')]
    return record


def arm_offsets_rad(case):
    """D: {joint name: offset rad} added to the start upper body."""
    if case['kind'] != 'arm_posture':
        return {}
    return {f'{k}_joint': math.radians(v) for k, v in case['params']['offsets_deg'].items()}


def render_options(case, scene_dir=None):
    """The live renderer's conditions (b1_gen_cameras.py): A3 floor, A7 camera pitch, E scene (a30 placement)."""
    kind, p = case['kind'], case['params']
    if kind == 'floor_texture':
        return dict(floor=dict(texture=b6.FLOOR_TEXTURES[p['texture']], region_xy=FLOOR_REGION_XY,
                               tile_m=b6.FLOOR_TILE_M))
    if kind == 'camera_pose':
        return dict(camera_pitch_deg=dict(ego_view=p['pitch_deg'], chest=p['pitch_deg']))
    if kind == 'cross_scene':
        # the placement's scene start goes to the nominal start, its heading to the nominal heading, its floor to z 0
        import json
        import os
        root = scene_dir or os.environ.get('A30_KOSMO_DIR', KOSMO_DIR)
        sid = p['scene']
        place = json.loads(PLACEMENTS.read_text())[sid]
        if not Path(f'{root}/{sid}/scene_a30.usdc').is_file():
            raise FileNotFoundError(f'{root}/{sid}/scene_a30.usdc: build the E scenes first (docs/a30_evaluation.md, '
                                    'E scenes; or set A30_KOSMO_DIR)')
        start = np.asarray(place['start_xy'], float)
        phi = NOMINAL_START[2] - place['heading_deg']
        c, s_ = math.cos(math.radians(phi)), math.sin(math.radians(phi))
        t = np.asarray(NOMINAL_START[:2]) - np.array([[c, -s_], [s_, c]]) @ start
        return dict(scene=dict(usd=f'{root}/{sid}/scene_a30.usdc', prim='/World/Background/Gaussians', yaw_deg=phi,
                               translate_m=[float(t[0]), float(t[1]), -float(place['floor_z'])],
                               footprint_cells=place.get('inside'), floor_fraction=place.get('floor_fraction'),
                               scene_id=sid, keep=list(KEEP_OBJECTS)))
    return {}


def post_image(case, view, image, seed, frame):
    """A1/A4/A5/A6 on one rendered policy view: b6_generalization.post_image (the unified A)."""
    return b6.post_image(case, view, image, seed, frame)
