"""c6 generalization suite (2026-12-14). The trained c6 policies (open the ajar bathroom door, take the tea bottle from the
vanity, carry it to the dining table), frozen, evaluated under conditions the v1 training data never showed, applied at
deployment only, in the closed-loop runner c6_policy_eval.py (through c6_gen_eval.py). Standard pipeline
(evaluation/README.md#standard-evaluation-pipeline) without its E: A 100 + B 50 + C 50 + D 50 = 250 rollouts per checkpoint,
seeds SUITE_FIRST..SUITE_FIRST+249 (``PIPELINE``); a seed's case is fixed by its offset. Five blocks of 50 (A 20, B/C/D
10 each), every sub-kind and every variant of a sub-kind used evenly (counts differ by at most one). The structure is
a9_generalization.py's.

Training randomization of the v1 dataset (configs/tasks/c6.yaml): the robot start (-3.35, -0.20), yaw -110 deg (in the
corridor north of the bathroom door, facing the corridor's narrow gate) +-7 cm in x and y, +-10 deg; the tea bottle on
the vanity (-5.254, -1.533) +-2 cm, +-5 deg; the door 12 deg ajar; SONIC's own standing arms, both hands open. Where a
case draws a value from a range (B), the draw is fixed by the seed (``draw``). A quantity the case does not set keeps the
training randomization.

  A visual appearance (100): the unified A of b6_generalization.py, the same seven sub-kinds and magnitudes: A1 lighting
    (image gain 0.25 / 0.30 / 0.35), A2 distractors (3 sets of furniture and small objects, placed for this home beside
    the route: ``DISTRACTOR_SETS``), A3 floor texture (wood / tiles / carpet, the whole home's floor), A4 colour cast
    (cool / warm / green), A5 overexposure +2 EV, A6 noise 10/255 + blur 1 px at 224, A7 camera pose (head and chest
    mounts pitched +12 / -12 deg).
  B spatial layout (50): B1 robot position (+x 0.20-0.40 m towards the living room or +y 0.15-0.30 m back into the
    corridor; not -x: from x -3.45 the right hand meets the west wall on the first step, and not -y: the gate), B2 robot
    heading (+-15..30 deg off -110), B3 bottle place on the counter (5-12 cm along it away from the basin, or 4-7 cm
    deeper), B4 door opening at the start (4-7 deg or 18-28 deg instead of 12).
  C object geometry (50): the tea bottle larger (uniform x1.15) or smaller (x0.85), the values of A1's, A9's and A4's C;
    the project's rule for a scaled prop (assets/scaled_usd.py): lengths x s, mass unchanged; it still stands on the
    counter (its origin is the centre of its base).
  D robot state (50): the initial arm posture, b6's five postures (right / left shoulder forward 30 deg, both elbows
    30 deg, arms out 20 deg, a mixed one): the reset settles as the plain one does, the offsets
    are added to the upper body the robot then stands with, waist included, and it holds that posture D_SETTLE_S, so that
    it stands still before SONIC takes the policy's tokens.
The fixed C6 suite uses one home scene and has no E category.

Where each condition acts (c6_gen_eval.py): config before the scene builds (A2, B, C: ``edit_config``), the reset's
standing arms (D: ``arm_offsets_rad``), the live renderer's stage and camera mounts (A3, A7: ``render_options``
through c6_gen_cameras.py), the policy's images after rendering (A1, A4, A5, A6: ``post_image``, b6's).
"""
import math

import numpy as np

import b6_generalization as b6  # the unified A: cases, post_image, floor textures; D's postures

SUITE_FIRST = 190000
PLAIN_SEEDS = range(180000, 180050)  # the plain 50 (the training randomization only): c6_policy_eval.py unchanged
BOTTLE, DOOR = 'tea_bottle', 'bathroom_door'
# The counter's axes (configs/scenes/kosmo_home_crossroom_001.json vanity): u along it towards the basin, n into it
COUNTER_U, COUNTER_N = (0.9703, -0.2420), (-0.2420, -0.9703)

_A = [c for c in b6.CASES if c[0] == 'A']
# A2: (asset id, loader, xyz, yaw) beside the route (c6.yaml's stances: start (-3.35, -0.20), door (-3.98, -1.26), vanity
# (-5.02, -1.12), out again, dining table (0.46, 1.02)) and in the head / chest views along it (checked on renders of an
# expert episode's camera poses, 2026-12-14): the far end of the counter beside the bottle, the table's far half, the
# living room's floor right of the table. Not the bathroom's floor: the open door leaf hides it on the whole route. Only
# assets that are complete in the repository
DISTRACTOR_SETS = (
    [('object:project:sansevieria_plant_001', 'rigid_usd', (-5.483, -1.625, .848), 0.),
     ('object:project:stigbygel_swivel_chair_001', 'rigid_usd', (1.20, 0.35, 0.), 140.)],
    [('object:project:plastic_tote_blue_lid_half_001', 'rigid_usd', (0.62, 2.00, .744), 75.),
     ('object:project:ceramic_studio_pitcher_001', 'rigid_usd', (-5.483, -1.625, .848), -14.),
     ('object:project:fejka_monstera_001', 'rigid_usd', (1.25, 0.45, 0.), 0.)],
    [('object:project:fejka_rosemary_001', 'rigid_usd', (-5.483, -1.625, .848), 0.),
     ('object:project:fjaderharv_lidded_box_001', 'rigid_usd', (0.62, 2.00, .744), 75.),
     ('object:project:strandmon_wing_chair_001', 'rigid_usd', (1.45, 0.20, 0.), 150.)],
)
# A3: the overlay covers the home's floor: the walk crosses half of it and the views see the rest
FLOOR_REGION_XY = ((-7.0, 4.1), (-10.0, 4.5))
# The home's floor splats reach 5-8 cm up in the corridor and by the table and would show through the overlay in patches:
# those centred below this height are made transparent under it (c6_gen_cameras.clear_floor)
FLOOR_CLEAR_M = .05
# B: ranges (m, deg) of the one component a case moves; the draw is fixed by the seed (draw())
_B = ([('B', 'robot_position', dict(axis='+x', range_m=(.20, .40))),
       ('B', 'robot_position', dict(axis='+y', range_m=(.15, .30)))]
      + [('B', 'robot_heading', dict(sign=s, range_deg=(15., 30.))) for s in (1, -1)]
      + [('B', 'bottle_place', dict(direction='along_counter', range_m=(.05, .12))),
         ('B', 'bottle_place', dict(direction='deeper', range_m=(.04, .07)))]
      + [('B', 'door_opening', dict(start='nearly_closed', range_deg=(4., 7.))),
         ('B', 'door_opening', dict(start='wider', range_deg=(18., 28.)))])
_C = [('C', 'larger_bottle', dict(scale=1.15)), ('C', 'smaller_bottle', dict(scale=.85))]
_D = [('D', 'arm_posture', dict(name=n, offsets_deg=o)) for n, o in b6._POSTURES]
D_SETTLE_S = 3.
PIPELINE_COUNTS = dict(A=100, B=50, C=50, D=50)
PIPELINE_SIZE = sum(PIPELINE_COUNTS.values())  # 250
BLOCKS = 5
CATEGORY_CASES = dict(A=_A, B=_B, C=_C, D=_D)
AXES = {'+x': (1., 0.), '+y': (0., 1.)}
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
        raise ValueError(f'seed {seed} is outside the c6 generalization pipeline {SUITE_FIRST}-'
                         f'{SUITE_FIRST+PIPELINE_SIZE-1}')
    category, kind, params = PIPELINE[seed - SUITE_FIRST]
    return dict(category=category, kind=kind, params=dict(params), seed=seed)


def forced_case(spec, seed):
    """CATEGORY/KIND/VARIANT (e.g. B/robot_position/0) on any seed, for previews."""
    category, kind, variant = spec.split('/')
    found = [p for k, ps in (variants(category) if category in CATEGORY_CASES else ()) if k == kind for p in ps]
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
    rng = np.random.default_rng([0xC6, int(case['seed'])])
    return round(float(rng.uniform(*r)), 4)


def arm_offsets_rad(case):
    """D: {joint name: offset rad} added to the standing arms; empty otherwise."""
    if case['kind'] != 'arm_posture':
        return {}
    return {f'{joint}_joint': math.radians(value) for joint, value in case['params']['offsets_deg'].items()}


def _bottle(config):
    return next(i for i in config['layout']['add_instances'] if i['name'] == BOTTLE)


def edit_config(config, case):
    """The configuration-level conditions on a c6 task config (in place, before the scene builds); returns a record of
    what was applied. A2 distractors, B robot start / bottle place / door opening, C bottle size."""
    layout, kind, p = config['layout'], case['kind'], case['params']
    robot = config['randomization']['L3']['robot']
    record = {}
    value = draw(case)
    if value is not None:
        record['drawn'] = value
    if kind == 'robot_position':
        dx, dy = AXES[p['axis']]
        start = layout['robot_start']
        start['position_xy_m'] = [round(start['position_xy_m'][0] + dx*value, 4),
                                  round(start['position_xy_m'][1] + dy*value, 4)]
        robot['xy_m'] = [0., 0.]  # this case sets the position; the heading keeps +-10 deg
        record['robot_start'] = dict(start)
    elif kind == 'robot_heading':
        start = layout['robot_start']
        start['yaw_deg'] = round(start['yaw_deg'] + p['sign']*value, 3)
        robot['yaw_deg'] = 0.  # this case sets the heading; the position keeps +-7 cm
        record['robot_start'] = dict(start)
    elif kind == 'bottle_place':
        axis = np.asarray(COUNTER_N if p['direction'] == 'deeper' else COUNTER_U)*(1. if p['direction'] == 'deeper' else -1.)
        item = _bottle(config)  # the training's +-2 cm and +-5 deg stay on top: the ranges start beyond them
        item['position_m'] = [round(float(item['position_m'][0] + axis[0]*value), 4),  # float: the scene check refuses
                              round(float(item['position_m'][1] + axis[1]*value), 4),  # numpy numbers
                              item['position_m'][2]]
        record['bottle_position_m'] = list(item['position_m'])
    elif kind == 'door_opening':
        layout['fixed_object_joints'][DOOR]['hinge'] = -value  # negative: into the bathroom; the latch engages at 1.5
        record['door_hinge_deg'] = -value
    elif kind in ('larger_bottle', 'smaller_bottle'):
        _bottle(config)['scale'] = float(p['scale'])  # engine/scene_objects.py: one scaled USD for physics and display
        record['bottle_scale'] = float(p['scale'])
    elif kind == 'distractors':
        fixed = layout.setdefault('add_fixed_objects', [])
        for k, (asset, loader, xyz, yaw) in enumerate(DISTRACTOR_SETS[p['set']]):
            fixed.append(dict(name=f'distractor_{k}_{asset.rsplit(":", 1)[1]}', asset_id=asset, loader=loader,
                              position_m=list(xyz), rotation_deg=[0., 0., float(yaw)]))
        record['distractors'] = [d for d in fixed if d['name'].startswith('distractor_')]
    return record


def render_options(case):
    """The live renderer's conditions (c6_gen_cameras.py): A3 floor, A7 camera pitch."""
    kind, p = case['kind'], case['params']
    if kind == 'floor_texture':
        return dict(floor=dict(texture=b6.FLOOR_TEXTURES[p['texture']], region_xy=FLOOR_REGION_XY,
                               tile_m=b6.FLOOR_TILE_M, clear_below_m=FLOOR_CLEAR_M))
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
