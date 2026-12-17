"""A8 generalization suite: the trained a8 policies (turn the microwave power knob to Med, 90 deg, with a right-hand
pinch; 079 dining table), frozen, evaluated under conditions the a8 training data never showed, applied at deployment
only, in the closed-loop runner a8_policy_eval.py (through a8_gen_eval.py). Standard pipeline
(evaluation/README.md#standard-evaluation-pipeline): A 100 + B 50 + C 50 + D 50 + E 50 = 300 rollouts per checkpoint,
seeds SUITE_FIRST..SUITE_FIRST+299 (``PIPELINE``); a seed's case is fixed by its offset. Five blocks of 60 (A 20,
B/C/D/E 10 each), every sub-kind and every variant of a sub-kind used evenly (counts differ by at most one), as
b1_generalization.py / a30_generalization.py. Short test: 10 rollouts per category
(``QUICK_SPLIT`` over its sub-kinds) with --gen-case CATEGORY/KIND/VARIANT, plain 10, E on 10 of the 25 Kosmo
environments drawn at random.

Training randomization of the a8 dataset (configs/tasks/a8.yaml): the robot start (-1.505, -0.606), yaw -90 deg (it
faces -y, the dining table; its right is -x) +-0.10 m in x and y, +-15 deg; the microwave on the table at (-1.53, -1.48)
(knobs facing the robot) x +-5 cm, y -5..+1 cm, yaw +-15 deg. A quantity a case does not set keeps the training
randomization (L1 microwave, L3 robot start): only the component a case changes leaves the training range.

  A visual appearance (100): the unified A of b6_generalization.py (b1, b6, b7, a30 use the same), the same seven
    sub-kinds and magnitudes: A1 lighting (image gain 0.25 / 0.30 / 0.35), A2 distractors (3 sets of project tabletop
    objects on the dining table: the strip on the robot's left of the microwave and the table behind it, never in
    front of it or on the right-arm side; ``DISTRACTOR_SETS``), A3 floor texture (wood / tiles / carpet over the floor
    from the robot start to the table), A4 colour cast (cool / warm / green), A5 overexposure +2 EV, A6 noise 10/255 +
    blur 1 px at 224, A7 camera pose (head and chest mounts pitched +12 / -12 deg).
  B spatial layout (50): B1 robot position (one component outside the training +-0.10 m: right -x / left +x 0.15-0.25
    m, back +y 0.15-0.30 m; ahead is the table), B2 robot heading (+-20..30 deg off -90; training +-15), B3 microwave
    position (beyond L1 on the table: -x / +x 7-10 cm, back -y 7-12 cm; training x +-5, y -5..+1 cm; its yaw keeps L1).
  C object geometry (50): the microwave scaled uniformly about its base x1.15 (C1 larger: the power knob about 2 cm
    higher and wider) or x0.85 (C2 smaller), the A18 kettle's factors (layout ``scale``, engine/scene_objects.py); its
    L1 randomization kept.
  D robot state (50): the initial arm posture (b6's five postures: right / left shoulder forward 30 deg, both elbows
    bent 30 deg, arms out 20 deg, a mixed one), the offsets added to the task's start upper body before reset's settle.
  E cross scene (50): the 25 Kosmo environments (HF humanoid-benchmark/kosmo_assets), two
    rollouts each; the scene's Gaussian capture placed so that the a8 footprint (start area, the walk and the table;
    ``A8_BOX``) stands on clear captured floor (evaluation/runners/task_data/a8/tools/generalization/kosmo_place_a8.py ->
    A8_KOSMO_DIR/placements_kosmo_a8.json). Visual swap: the physics stays the 079 dining room; the renderer hides the 079
    Gaussians (the dining table is part of them) and shows the microwave on a visual-only table (USD cubes in the dining table footprint
    with its 0.772 m white top, a8_gen_cameras.py ``E_TABLE``). The short test draws its 10 scenes at
    random from the 25 (``QUICK_E_SCENES``, seed 240500 as a30's).

Where each condition acts (a8_gen_eval.py): config before the scene builds (A2, B, C: ``edit_config``), the start
upper body (D: ``arm_offsets_rad``), the live renderer's stage and camera mounts (A3, A7, E: ``render_options``
through a8_gen_cameras.py), the policy's images after rendering (A1, A4, A5, A6: ``post_image``, b6's).
"""
import math

import numpy as np

import b6_generalization as b6  # the unified A: cases, post_image, floor textures, postures

SUITE_FIRST = 920000
PLAIN_FIRST, PLAIN_SIZE = 910000, 50  # the standard pipeline's plain 50 of task a8 (a8_policy_eval.PLAIN_FIRST)
NOMINAL_START = (-1.505, -0.606, -90.)  # configs/tasks/a8.yaml robot_start (x, y, yaw deg)
MICROWAVE = 'microwave'
KEEP_OBJECTS = (MICROWAVE,)  # E: the task's own objects stay visible
MICROWAVE_XY = (-1.53, -1.48)  # configs/tasks/a8.yaml: the microwave's nominal centre (E anchor)
TABLE_TOP_Z = .772  # the dining table's top (its splats; a8.yaml places the microwave there)

# A: b6's A cases verbatim except where a position is b6's room (A2 distractor sets, A3 floor region)
_A = [c for c in b6.CASES if c[0] == 'A']
# A2: installed project tabletop objects (assets/index.json entries) on the dining
# table (top x -1.925..-1.115, y -2.522..-1.218 at z 0.772). The microwave (0.44 x 0.324 m about (-1.53, -1.48), L1
# x +-5 cm, y -5..+1 cm, yaw +-15 deg) spans at most x -1.835..-1.225, y -1.72..-1.25; its power knob is on the front
# at x about -1.70, reached by the right hand from the north. Objects go on the strip east of it (x -1.165, the robot's
# left; 2 cm or more from the microwave's farthest draw) and behind it (y -1.85 or farther); nothing in front of it
# or on its west (right-arm) side. (asset id, xyz, yaw deg)
DISTRACTOR_SETS = (  # only assets whose USD composes without errors
    [('object:project:ceramic_studio_glaze_bottle_002', (-1.165, -1.40, TABLE_TOP_Z), 0.),
     ('object:project:ceramic_studio_glaze_bottle_003', (-1.165, -1.58, TABLE_TOP_Z), 0.),
     ('object:project:square_tea_bottle_500ml_001', (-1.48, -1.95, TABLE_TOP_Z), 20.),
     ('object:project:ceramic_studio_pitcher_001', (-1.75, -1.95, TABLE_TOP_Z), 0.)],
    [('object:project:ceramic_studio_glaze_bottle_003', (-1.165, -1.45, TABLE_TOP_Z), 0.),
     ('object:project:ceramic_studio_pitcher_001', (-1.40, -1.95, TABLE_TOP_Z), 0.),
     ('object:project:square_tea_bottle_500ml_001', (-1.70, -1.95, TABLE_TOP_Z), 0.)],
    [('object:project:square_tea_bottle_500ml_001', (-1.165, -1.45, TABLE_TOP_Z), -30.),
     ('object:project:ceramic_studio_glaze_bottle_002', (-1.35, -2.05, TABLE_TOP_Z), 0.),
     ('object:project:ceramic_studio_glaze_bottle_001', (-1.62, -1.95, TABLE_TOP_Z), 0.)],
)
FLOOR_REGION_XY = ((-2.3, -0.7), (-2.7, 0.2))  # x range, y range (m): the start area, the walk and the floor under the table
# B: ranges (m, deg) of the one component a case moves; the draw is fixed by the seed (draw())
_B = ([('B', 'robot_position', dict(axis=a, range_m=r)) for a, r in (('-x', (.15, .25)), ('+x', (.15, .25)),
                                                                     ('+y', (.15, .30)))]
      + [('B', 'robot_heading', dict(sign=s, range_deg=(20., 30.))) for s in (1, -1)]
      + [('B', 'microwave_position', dict(axis=a, range_m=r)) for a, r in (('-x', (.07, .10)), ('+x', (.07, .10)),
                                                                         ('-y', (.07, .12)))])
_C = [('C', 'larger_microwave', dict(scale=1.15)), ('C', 'smaller_microwave', dict(scale=.85))]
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
# scenes without a plausible placement of the a8 table and robot, left out of E: the laundry is lined with machines,
# the clinic's candidates are all in its waiting corridor or entrance, and in 08 / 09 the remaining candidates stand
# before a door
NO_PLACEMENT = ('17_075_communal_laundry', '22_045_medical_clinic_and_waiting_area',
                '08_086_furnished_residential_interior', '09_087_residential_interior')
# the training room itself (the 079 capture, hws_079_a8): not a cross-scene case
TRAINING_SCENE = ('03_079_residential_interior',)
# spares without a chosen placement (not built for a8); skipped in the spare order
NOT_PREPARED = ('11_002_industrial_equipment_room', '23_035_beauty_treatment_room', '12_003_open_plan_office',
                '25_024_building_materials_showroom_and_storage', '10_080_residential_interior',
                '07_082_furnished_residential_interior', '19_058_hotel_guest_room', '20_051_tiered_screening_room')
# the short test's 10 E scenes: drawn at random from the 25, without replacement, seed 240500 (the same draw as
# a30_generalization.QUICK_E_SCENES); a scene in NO_PLACEMENT is replaced by the next scene of a second random order of
# the other 15 (seed 240501)
_DRAW = [KOSMO_SCENES[i] for i in np.random.default_rng(240500).choice(len(KOSMO_SCENES), 10, replace=False)]
_REST = [s for s in KOSMO_SCENES if s not in _DRAW]
_SPARE = [_REST[i] for i in np.random.default_rng(240501).permutation(len(_REST)) if _REST[i] not in NO_PLACEMENT + NOT_PREPARED + TRAINING_SCENE]
QUICK_E_SCENES = tuple(s if s not in NO_PLACEMENT else _SPARE.pop(0) for s in _DRAW)
# E: the first 5 of the draw above, 10 rollouts each in the standard pipeline
# (E 50), 2 each in the short test (E 10)
E_SCENES = QUICK_E_SCENES[:5]
_E = [('E', 'cross_scene', dict(scene=s)) for s in E_SCENES]
_REPO = __import__('pathlib').Path(__file__).resolve().parents[2]
# the built E backgrounds (evaluation/runners/task_data/a8/tools/generalization/kosmo_build_a8.py, from HF kosmo_assets at a pinned
# revision; git-ignored cache/); override: A8_KOSMO_DIR
KOSMO_DIR = str(_REPO/'cache/kosmo_a8')
# the placements (in the repository): {'scenes': {ENV: placement or null}}
PLACEMENTS = str(_REPO/'evaluation/runners/task_data/a8/tools/generalization/placements_kosmo_a8.json')

PIPELINE_COUNTS = dict(A=100, B=50, C=50, D=50, E=50)
PIPELINE_SIZE = sum(PIPELINE_COUNTS.values())  # 300
BLOCKS = 5
CATEGORY_CASES = dict(A=_A, B=_B, C=_C, D=_D, E=_E)
AXES = {'+x': (1., 0.), '-x': (-1., 0.), '+y': (0., 1.), '-y': (0., -1.)}
QUICK_N = 10  # the short test: rollouts per sub-kind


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
        raise ValueError(f'seed {seed} is outside the a8 generalization pipeline {SUITE_FIRST}-'
                         f'{SUITE_FIRST+PIPELINE_SIZE-1}')
    category, kind, params = PIPELINE[seed - SUITE_FIRST]
    return dict(category=category, kind=kind, params=dict(params), seed=seed)


def forced_case(spec, seed):
    """CATEGORY/KIND/VARIANT (e.g. B/microwave_position/0) on any seed, for previews and the short test;
    E/cross_scene/quickK: E_SCENES[K % 5] (the short test runs K = 0..9)."""
    category, kind, variant = spec.split('/')
    if variant.startswith('quick'):
        return dict(category='E', kind='cross_scene', params=dict(scene=E_SCENES[int(variant[5:]) % len(E_SCENES)]), seed=seed,
                    forced_on_seed=seed)
    variants = [p for k, ps in _variants(CATEGORY_CASES[category]) if k == kind for p in ps]
    if not variants:
        raise ValueError(f'no generalization sub-kind {category}/{kind}')
    return dict(category=category, kind=kind, params=dict(variants[int(variant)]), seed=seed, forced_on_seed=seed)


# the short test: 10 rollouts per category, spread over its sub-kinds
QUICK_SPLIT = dict(A=dict(lighting=1, distractors=2, floor_texture=1, colour_cast=1, overexposure=1, noise_blur=2,
                          camera_pose=2),
                   B=dict(robot_position=4, robot_heading=3, microwave_position=3),
                   C=dict(larger_microwave=5, smaller_microwave=5),
                   D=dict(arm_posture=10))


def quick_runs():
    """The short test: [(name, seed, gen-case spec or None)]. Plain 910000-910009; A-D: 10 per category (QUICK_SPLIT),
    each sub-kind on seeds of its own block (SUITE_FIRST + 1000 + 100 * index of the sub-kind + j), its variants in
    turn; E: the 5 E scenes (E_SCENES) twice each."""
    rows = [(f'plain_{PLAIN_FIRST + j}', PLAIN_FIRST + j, None) for j in range(QUICK_N)]
    block = 0
    for category in 'ABCD':
        for kind, variants in _variants(CATEGORY_CASES[category]):
            for j in range(QUICK_SPLIT[category][kind]):
                seed = SUITE_FIRST + 1000 + 100*block + j
                rows.append((f'{category}_{kind}_{j}', seed, f'{category}/{kind}/{j % len(variants)}'))
            block += 1
    for j in range(QUICK_N):
        rows.append((f'E_cross_scene_{j}', SUITE_FIRST + 1000 + 100*block + j, f'E/cross_scene/quick{j}'))
    return rows


def describe(case):
    return f"{case['category']}/{case['kind']} {case['params']}"


def draw(case):
    """The case's drawn value (B ranges), fixed by the seed: metres or degrees, or None."""
    p = case['params']
    r = p.get('range_m') or p.get('range_deg')
    if r is None:
        return None
    rng = np.random.default_rng([0xA8, int(case['seed'])])
    return round(float(rng.uniform(*r)), 4)


def _item(layout, name):
    for key in ('add_instances', 'add_fixed_objects'):
        for item in layout.get(key, []):
            if item['name'] == name:
                return item
    raise KeyError(name)


def edit_config(config, case):
    """The configuration-level conditions on an a8 task config (in place, before the scene builds); returns a record of
    what was applied. A2 distractors, B robot start / microwave position, C scaled microwave."""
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
        rand['L3']['robot']['xy_m'] = [0., 0.]  # this case sets the position; the heading keeps +-15 deg
        record['robot_start'] = start
    elif kind == 'robot_heading':
        start = layout['robot_start']
        start['yaw_deg'] = round(start['yaw_deg'] + p['sign']*value, 3)
        rand['L3']['robot']['yaw_deg'] = 0.  # this case sets the heading; the position keeps +-0.10 m
        record['robot_start'] = start
    elif kind == 'microwave_position':
        dx, dy = AXES[p['axis']]
        item = _item(layout, MICROWAVE)
        item['position_m'] = [round(item['position_m'][0] + dx*value, 4), round(item['position_m'][1] + dy*value, 4),
                              item['position_m'][2]]
        xy = list(rand['L1']['objects'][MICROWAVE]['xy_m'])
        xy[0 if dx else 1] = 0.  # this case sets that axis; the other axis and the yaw keep L1
        rand['L1']['objects'][MICROWAVE]['xy_m'] = xy
        record['microwave_position_m'] = item['position_m']
        record['microwave_l1_xy_m'] = xy
    elif kind in ('larger_microwave', 'smaller_microwave'):
        item = _item(layout, MICROWAVE)
        item['scale'] = float(p['scale'])  # about the asset origin, the centre of its base: it stays on the table
        record['microwave_scale'] = item['scale']
    elif kind == 'distractors':
        fixed = layout.setdefault('add_fixed_objects', [])
        for k, (asset, xyz, yaw) in enumerate(DISTRACTOR_SETS[p['set']]):
            fixed.append(dict(name=f'distractor_{k}_{asset.rsplit(":", 1)[1]}', asset_id=asset, loader='rigid_usd',
                              position_m=list(xyz), rotation_deg=[0., 0., float(yaw)]))
        record['distractors'] = [d for d in fixed if d['name'].startswith('distractor_')]
    return record


def arm_offsets_rad(case):
    """D: {joint name: offset rad} added to the start upper body."""
    if case['kind'] != 'arm_posture':
        return {}
    return {f'{k}_joint': math.radians(v) for k, v in case['params']['offsets_deg'].items()}


def render_options(case, scene_dir=None):
    """The live renderer's conditions (a8_gen_cameras.py): A3 floor, A7 camera pitch, E scene (a8 placement) with the
    visual-only table under the microwave."""
    kind, p = case['kind'], case['params']
    if kind == 'floor_texture':
        return dict(floor=dict(texture=b6.FLOOR_TEXTURES[p['texture']], region_xy=FLOOR_REGION_XY,
                               tile_m=b6.FLOOR_TILE_M))
    if kind == 'camera_pose':
        return dict(camera_pitch_deg=dict(ego_view=p['pitch_deg'], chest=p['pitch_deg']))
    if kind == 'cross_scene':
        # kosmo_place_a8.py: the scene's microwave anchor goes to the nominal microwave centre, its robot heading to
        # the nominal -90 deg; scene_surface: the scene's surface to the 079 table top (no visual table);
        # against_wall: the scene floor to z 0 and the visual table (a8_gen_cameras.E_TABLE)
        import json
        import os
        root = scene_dir or os.environ.get('A8_KOSMO_DIR', KOSMO_DIR)
        sid = p['scene']
        place = json.load(open(PLACEMENTS, encoding='utf-8'))['scenes'][sid]
        anchor = np.asarray(place['anchor_xy'], float)
        phi = NOMINAL_START[2] - place['heading_deg']
        c, s_ = math.cos(math.radians(phi)), math.sin(math.radians(phi))
        t = np.asarray(MICROWAVE_XY) - np.array([[c, -s_], [s_, c]]) @ anchor
        surface = place['mode'] == 'scene_surface'
        z = TABLE_TOP_Z - place['surface_z'] if surface else -place['floor_z']
        return dict(scene=dict(usd=f'{root}/{sid}/scene.usdc', prim='/World/Background/Gaussians',
                               yaw_deg=phi, translate_m=[float(t[0]), float(t[1]), float(z)], mode=place['mode'],
                               h_rel=place.get('h_rel'), scene_id=sid, keep=list(KEEP_OBJECTS)),
                    e_table=not surface)
    return {}


def post_image(case, view, image, seed, frame):
    """A1/A4/A5/A6 on one rendered policy view: b6_generalization.post_image (the unified A)."""
    return b6.post_image(case, view, image, seed, frame)
