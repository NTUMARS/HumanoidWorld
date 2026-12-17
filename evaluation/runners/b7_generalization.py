"""B7 generalization suite: the trained B7 policies (black and green garment), frozen, evaluated
under conditions the training data never showed, applied at deployment only, in the closed-loop runners
b7_policy_eval.py (BlackLinen) / b7green_policy_eval.py (GreenLinen). Standard pipeline (evaluation/README.md
#standard-evaluation-pipeline): A 100 + B 50 + C 50 + D 50 + E 50 = 300 rollouts per checkpoint, seeds
SUITE_FIRST..SUITE_FIRST+299 (``PIPELINE``, the same seeds and cases for both garments); a seed's case is fixed by its
offset. Five blocks of 60 (A 20, B/C/D/E 10 each), every sub-kind and every variant of a sub-kind used evenly.

  A visual appearance (100): the unified A of b6_generalization.py, the same seven sub-kinds and
    magnitudes: A1 lighting (image gain 0.25 / 0.30 / 0.35), A2 distractors (3 furniture sets beside the walk), A3 floor
    texture (wood / tiles / carpet over the walking area), A4 colour cast (cool / warm / green), A5 overexposure +2 EV,
    A6 noise 10/255 + blur 1 px at 224, A7 camera pose (head and chest mounts pitched +12 / -12 deg)
  B spatial layout (50): B1 robot start 1 m off the nominal start (back, left, right, back-left,
    back-right; 1 m ahead is the side table), heading +-45 deg (no start randomization); B2 the hamper and the clothes
    stand moved together (their relative pose fixed) 0.5 m along the wall towards the bed and 0.5 m off the wall
  C object geometry (50): the task garment (and the other garment, the package scales them as one
    set) scaled x1.5 / x0.5 about its hook
  D robot state (50): the initial standing arm posture offset (larger than b6's: 45 deg pitch / elbows, 35 deg roll),
    5 postures
  E cross scene (50): the 10 kosmo_assets environments of b6 (visual swap), placed for the b7 footprint
  (evaluation/runners/task_data/b6/kosmo_placements_b7.json)

Training randomization of both datasets: the robot start x -2.28 + U(-0.15, 0.25), y -3.058 +- 0.12, yaw +-8 deg; the
stand, hamper, side table and garments fixed; image augmentation as in docs/augmentation.md. Every case is outside that.
"""
import math

import numpy as np

import b6_generalization as b6  # the unified A: post_image, floor textures, scenes

SUITE_FIRST = 701000
NOMINAL_START = (-2.25, -3.058, 0.)  # the b9 layout's robot start (x, y, yaw deg): the dataset draw's centre
STAND, HAMPER = 'ekrar_hanging_clothes', 'beige_hamper'
KEEP_OBJECTS = (STAND, HAMPER, 'black_side_table')  # E: the task's own props stay visible

# A: b6's A cases verbatim except where a position is b6's room (A2 distractor sets, A3 floor region)
_A = [c for c in b6.CASES if c[0] == 'A']
# A2: project furniture beside the b7 walk (start (-2.25, -3.06) -> side table (-0.89, -3.04) -> stand (0.63, -3.04);
# black passes the side table on its north side, green on its south side): 0.85-1.1 m off the walk's line, behind the
# side table's detours, in the head/chest views; b6's beige hamper is replaced (it is b7's receptacle)
DISTRACTOR_SETS = (
    [('articulated:project:eai_black_office_chair_001', 'articulated_usd', (-1.55, -2.05, 0.), 30.)],
    [('object:project:eai_black_side_table_001', 'rigid_usd', (-1.70, -4.10, 0.), 0.),
     ('object:project:plastic_tote_blue_lid_001', 'rigid_usd', (-1.30, -2.00, 0.), 15.)],
    [('articulated:project:eai_black_office_chair_001', 'articulated_usd', (-1.40, -4.15, 0.), 160.),
     ('object:project:plastic_tote_blue_lid_001', 'rigid_usd', (-1.75, -2.00, 0.), -20.),
     ('object:project:plastic_tote_blue_lid_half_001', 'rigid_usd', (-0.40, -2.15, 0.), 0.)],
)
FLOOR_REGION_XY = ((-2.9, 0.95), (-4.0, -2.1))  # x range, y range (m): the start, the walk and the stand area
# B1: 1 m off the nominal start, heading +-45 deg; forward (+x) is out: 1 m ahead the robot stands on
# the side table (preview: the table pushed 85 cm), so back, left, right and the two back diagonals
_D45 = math.sqrt(.5)
_B1 = [('B', 'robot_start', dict(dxy_m=d, dyaw_deg=y)) for d, y in (((-1., 0.), 45.), ((0., 1.), 45.), ((0., -1.), -45.),
                                                                     ((-_D45, _D45), -45.), ((-_D45, -_D45), 45.))]
# B2: the stand and the hamper together 0.5 m; the wall is behind them (+x) and the shelf 0.5 m to
# their +y (preview: contact overflow), so 0.5 m along the wall towards the bed (-y) and 0.5 m off the wall (-x)
_B2 = [('B', 'stand_hamper_position', dict(dxy_m=d)) for d in ((0., -.50), (-.50, 0.))]
_C = [('C', 'larger_garment', dict(scale=1.5)), ('C', 'smaller_garment', dict(scale=.5))]
_POSTURES = (('right_forward_45', dict(right_shoulder_pitch=-45.)),
             ('left_forward_45', dict(left_shoulder_pitch=-45.)),
             ('elbows_bent_45', dict(left_elbow=-45., right_elbow=-45.)),
             ('arms_out_35', dict(left_shoulder_roll=35., right_shoulder_roll=-35.)),
             ('mixed', dict(right_shoulder_pitch=-35., left_shoulder_roll=25., right_elbow=-45.)))
_D = [('D', 'arm_posture', dict(name=n, offsets_deg=o)) for n, o in _POSTURES]
_E = [('E', 'cross_scene', dict(scene=s)) for s in b6.SCENES]

PIPELINE_COUNTS = dict(A=100, B=50, C=50, D=50, E=50)
PIPELINE_SIZE = sum(PIPELINE_COUNTS.values())  # 300
BLOCKS = 5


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


def _category(category, cases):
    """The category's PIPELINE_COUNTS rollouts: every sub-kind, and every variant of a sub-kind, an even share,
    interleaved so that each of the BLOCKS consecutive slices holds a near-even mix."""
    want = []
    kinds = _variants(cases)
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
    per = {c: _category(c, cs) for c, cs in (('A', _A), ('B', _B1 + _B2), ('C', _C), ('D', _D), ('E', _E))}
    out = []
    for b in range(BLOCKS):
        for c in ('A', 'B', 'C', 'D', 'E'):
            n = PIPELINE_COUNTS[c]//BLOCKS
            out += per[c][b*n:(b+1)*n]
    assert len(out) == PIPELINE_SIZE
    return out


PIPELINE = _build_pipeline()


def in_suite(seed):
    return SUITE_FIRST <= seed < SUITE_FIRST + PIPELINE_SIZE


def suite_case(seed):
    if not in_suite(seed):
        raise ValueError(f'seed {seed} is outside the b7 generalization pipeline {SUITE_FIRST}-{SUITE_FIRST+PIPELINE_SIZE-1}')
    category, kind, params = PIPELINE[seed - SUITE_FIRST]
    return dict(category=category, kind=kind, params=dict(params), seed=seed)


def describe(case):
    return f"{case['category']}/{case['kind']} {case['params']}"


def robot_start(case, drawn):
    """B1: the nominal start moved (no randomization); else the drawn start."""
    if case['kind'] != 'robot_start':
        return drawn
    p = case['params']
    return (round(NOMINAL_START[0] + p['dxy_m'][0], 3), round(NOMINAL_START[1] + p['dxy_m'][1], 3),
            round(NOMINAL_START[2] + p['dyaw_deg'], 1))


def prop_shift(case):
    """B2: the (dx, dy, dz) by which the stand and the hamper move together, or None."""
    return [*case['params']['dxy_m'], 0.] if case['kind'] == 'stand_hamper_position' else None


def edit_layout(config, case):
    """The layout conditions on a scene config (the physics scene and the cameras' config alike, in place): B2 the
    stand and hamper instances moved, A2 the distractors as fixed objects. Returns a record."""
    record = {}
    shift = prop_shift(case)
    if shift is not None:
        for item in config['instances']:
            if item['name'] in (STAND, HAMPER):
                item['position_m'] = [a + b for a, b in zip(item['position_m'], shift)]
                record[f'{item["name"]}_position_m'] = item['position_m']
    if case['kind'] == 'distractors':
        fixed = config.setdefault('fixed_objects', [])
        for k, (asset, loader, xyz, yaw) in enumerate(DISTRACTOR_SETS[case['params']['set']]):
            name = f'distractor_{k}_{asset.rsplit(":", 1)[1]}'
            if not any(f.get('name') == name for f in fixed):
                fixed.append(dict(name=name, asset_id=asset, loader=loader, position_m=list(xyz),
                                  rotation_deg=[0., 0., float(yaw)]))
        record['distractors'] = [f for f in fixed if f['name'].startswith('distractor_')]
    return record


def arm_offsets_rad(case):
    if case['kind'] != 'arm_posture':
        return {}
    return {f'{k}_joint': math.radians(v) for k, v in case['params']['offsets_deg'].items()}


def garment_scale(case):
    return case['params']['scale'] if case['kind'] in ('larger_garment', 'smaller_garment') else None


def render_options(case):
    """The cameras' render-stage conditions: A3 floor, A7 camera pitch, E scene (b7 placement)."""
    kind, p = case['kind'], case['params']
    if kind == 'floor_texture':
        return dict(floor=dict(texture=b6.FLOOR_TEXTURES[p['texture']], region_xy=FLOOR_REGION_XY, tile_m=b6.FLOOR_TILE_M))
    if kind == 'camera_pose':
        return dict(camera_pitch_deg=p['pitch_deg'])
    if kind == 'cross_scene':
        return dict(scene=b6.kosmo_scene('b7', p['scene'], keep=KEEP_OBJECTS))
    return {}


def post_image(case, view, image, seed, frame):
    """A1/A4/A5/A6 on one view after the dataset look: b6_generalization.post_image (the unified A)."""
    return b6.post_image(case, 'ego_view' if view == 'head' else view, image, seed, frame)
