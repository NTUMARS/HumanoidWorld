"""A9 generalization suite.
The trained a9 policies (walk to
the pedal bin, press the pedal with the left foot, the lid open for 1 s), frozen, evaluated under conditions the v2
training data never showed, applied at deployment only, in the closed-loop runner a9_policy_eval.py (through
a9_gen_eval.py). Standard pipeline (evaluation/README.md#standard-evaluation-pipeline): A 100 + B 50 + C 50 + D 50 +
E 50 = 300 rollouts per checkpoint, seeds SUITE_FIRST..SUITE_FIRST+299 (``PIPELINE``); a seed's case is fixed by its
offset. Five blocks of 60 (A 20, B/C/D/E 10 each), every sub-kind and every variant of a sub-kind used evenly (counts
differ by at most one). A category's cases depend only on that category's own list.

Training randomization of the v2 dataset (configs/tasks/a9.yaml): the robot start (-3.189, -1.85), yaw 180 deg (it
faces -x, the bin; +x is back, -y its left, +y its right) +-0.30 m in x and y, +-20 deg; the bin (the scene's
articulated ``garbage_bin``, layout place (-5.16, -1.988), its back on the wall face x -5.306 that runs from the open
corner y -2.18 to the door frame y -1.06) anywhere in the +-15 cm square that overlaps nothing (so never nearer the
wall), no turn; arms in the real teleop's ready posture. The baselines train with the augmentation (exposure +-0.22 EV, colour
temperature +-0.066, single-channel white balance +-10 %, noise sigma 4/255, blur sigma <= 0.65 px at 224 px;
b6_generalization.py): A's magnitudes are b6's, outside it. Where a
case draws a value from a range (B), the draw is fixed by the seed (``draw``); a quantity the case does not set keeps
the training randomization (b1's rule: only the component a case changes leaves the training range).

  A visual appearance (100): the unified A of b6_generalization.py (b6, b7 and b1 use the same; a9 stands in b6's
    room), the same seven sub-kinds and magnitudes: A1 lighting (image gain 0.25 / 0.30 / 0.35), A2 distractors (b6's
    3 furniture sets south of the walk), A3 floor texture (wood / tiles / carpet; b6's region, north to y 0), A4 colour cast (cool /
    warm / green), A5 overexposure +2 EV, A6 noise 10/255 + blur 1 px at 224, A7 camera pose (head and chest mounts
    pitched +12 / -12 deg).
  B spatial layout (50): B1 robot position (one component outside the training +-0.30 m: back +x, forward -x or
    left -y, each 0.45-0.75 m; heading keeps +-20 deg; not right +y: the centre sofa's front edge is at y -1.13,
    0.72 m from the start line, and a start 0.74 m to the right stood against it and never stood stable), B2 robot heading (+-25..40 deg off 180; position keeps +-0.30 m), B3 bin along its wall (north +y or
    south -y 0.25-0.45 m; its distance from the wall keeps the training's 0..+15 cm), B4 bin off the wall (+x
    0.25-0.45 m toward the robot; y keeps its training range).
  C object geometry (50): the pedal bin larger (uniform x1.15) or smaller (x0.85), the values of A18's and A1's C.
    The bin is the scene's articulated MJCF prop: the scaled model is derived at run time into cache/scaled_assets
    (evaluation/runners/task_data/a9/tools/generalization/scaled_bin.py; no asset file, no registry entry) by the project's rule for a
    scaled prop (assets/scaled_usd.py): lengths x s, masses unchanged, diagonal inertia x s^2; joints, the 4.25
    linkage, spring and damping unchanged; the display is scaled_usd() of the same visual. The bin is scaled about
    the bottom centre of its back (the loader moves the scaled instance BACK_M * (s - 1) towards the pedal): its back
    stands where the registered bin's does, so the place's ranges, the wall rule and the back's distance from the
    wall (0..15 cm) are the training's and the lid opens clear of the wall. MuJoCo press test at x1 / x1.15 / x0.85:
    pedal 20.7 / 20.4 / 20.9 deg, lid 86 / 85 / 86 deg, 41 N to open the lid past 45 deg at each (plate 14 x 5 /
    16.1 x 5.8 / 11.9 x 4.3 cm, its top 4.5 / 5.2 / 3.8 cm above the floor).
  D robot state (50): the initial arm posture (b6's five postures: right / left shoulder forward 30 deg, both elbows
    30 deg, arms out 20 deg, a mixed one), the offsets added to the ready posture (expert.real_arms.start_*).
  E cross scene (50): five environments of hf://datasets/humanoid-benchmark/kosmo_assets (five of the
    25), 10 rollouts each, ``E_SCENES``. A visual swap (a9_gen_cameras.py): the room's Gaussians and the
    room's layout objects are hidden, the environment's full capture (gaussian.usdz) is shown at a9's placement
    (tools/generalization/place_kosmo.py -> evaluation/task_suites/a9/kosmo_placements.json: the start area, the walk and
    the bin clear of the scene's furniture, a wall behind the bin where there is one); the bin, the robot, the
    room's physics and lights stay. 01 is the training room itself and is excluded; 20 of the other 24 place clear.

Where each condition acts (a9_gen_eval.py): config before the scene builds (A2, B, D: ``edit_config``),
the scene loader (C: the scaled bin, scaled_bin.install), the live renderer's stage and camera mounts (A3, A7, E:
``render_options`` through a9_gen_cameras.py), the policy's images after rendering (A1, A4, A5, A6: ``post_image``,
b6's).
"""
import json
import math
import os
from pathlib import Path

import numpy as np

import b6_generalization as b6  # the unified A: cases, post_image, floor textures, distractor sets

SUITE_FIRST = 250000
PLAIN_SEEDS = range(240000, 240050)  # the plain 50 (the training randomization only): a9_policy_eval.py unchanged
NOMINAL_START = (-3.189, -1.85, 180.)  # configs/tasks/a9.yaml robot_start (x, y, yaw deg)
BIN = 'garbage_bin'
NOT_WIRED = ()

# A: b6's A cases verbatim (same room: its distractor sets apply as they are)
_A = [c for c in b6.CASES if c[0] == 'A']
DISTRACTOR_SETS = b6.DISTRACTOR_SETS
# A3: b6's overlay (x -6.2..-1.8, y -3.5..-0.7) reaches north to y 0: a9 faces the wall from further north and its views
# show the floor in front of the door (y -1.06..-0.2), which b6's region left as carpet
FLOOR_REGION_XY = ((-6.2, -1.8), (-3.5, 0.))
# B: ranges (m, deg) of the one component a case moves; the draw is fixed by the seed (draw())
_B = ([('B', 'robot_position', dict(axis=a, range_m=(.45, .75))) for a in ('+x', '-x', '-y')]
      + [('B', 'robot_heading', dict(sign=s, range_deg=(25., 40.))) for s in (1, -1)]
      + [('B', 'bin_along_wall', dict(axis=a, range_m=(.25, .45))) for a in ('+y', '-y')]
      + [('B', 'bin_off_wall', dict(axis='+x', range_m=(.25, .45)))])
_C = [('C', 'larger_bin', dict(scale=1.15)), ('C', 'smaller_bin', dict(scale=.85))]
BIN_BACK_M = .145  # the bin's back from its origin at scale 1 (tools/generalization/scaled_bin.py BACK_M)
_D = [('D', 'arm_posture', dict(name=n, offsets_deg=o)) for n, o in b6._POSTURES]
# E: the kosmo_assets environments, placed for a9's footprint by tools/generalization/place_kosmo.py
KOSMO_PLACEMENTS = Path(__file__).resolve().parents[2]/'evaluation/task_suites/a9/kosmo_placements.json'
KOSMO_DIR_ENV = 'HB_KOSMO_ASSETS_DIR'  # the local kosmo_assets download at the placement file's revision


def kosmo_placements():
    return json.loads(KOSMO_PLACEMENTS.read_text())


# five of the placed ones, one per kind of place: a home, an industrial room, an office, a shop's storage, a screening
# room. Chosen on previews among twelve placed candidates: the bin stands in front of a wall or a
# large fixture (a home wall, an equipment cabinet, a glass partition, a goods rack, a wall), as a bin does, and it
# shows against its background. Not taken: 02 and 15 (the clear spot is in the middle of the room, in front of a
# table), 14 (in front of a stall, on its carpet), 24 (a black bin on a black floor against a black wall), 04 and 13
# (a second home, a second office)
E_SCENES = ('10_080_residential_interior', '11_002_industrial_equipment_room', '12_003_open_plan_office',
            '25_024_building_materials_showroom_and_storage', '20_051_tiered_screening_room')
_E = [('E', 'cross_scene', dict(scene=s)) for s in E_SCENES]

PIPELINE_COUNTS = dict(A=100, B=50, C=50, D=50, E=50)
PIPELINE_SIZE = sum(PIPELINE_COUNTS.values())  # 300
BLOCKS = 5
CATEGORY_CASES = dict(A=_A, B=_B, C=_C, D=_D, E=_E)
AXES = {'+x': (1., 0.), '-x': (-1., 0.), '+y': (0., 1.), '-y': (0., -1.)}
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
        raise ValueError(f'seed {seed} is outside the a9 generalization pipeline {SUITE_FIRST}-'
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
    rng = np.random.default_rng([0xA9, int(case['seed'])])
    return round(float(rng.uniform(*r)), 4)


def bin_scale(case):
    """The bin's uniform scale of a C case (the runner installs scaled_bin for it), else None."""
    return float(case['params']['scale']) if case['category'] == 'C' else None


def edit_config(config, case):
    """The configuration-level conditions on an a9 task config (in place, before the scene builds); returns a record
    of what was applied. A2 distractors, B robot start / bin place, D ready arm posture (C: only a record)."""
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
        record['robot_start'] = dict(start)
    elif kind == 'robot_heading':
        start = layout['robot_start']
        start['yaw_deg'] = round(start['yaw_deg'] + p['sign']*value, 3)
        rand['L3']['robot']['yaw_deg'] = 0.  # this case sets the heading; the position keeps +-0.30 m
        record['robot_start'] = dict(start)
    elif kind in ('bin_along_wall', 'bin_off_wall'):
        # a9._place_bin draws the bin's offset from expert.bin_place with level L1: the moved component becomes a
        # single value there, the other keeps its training range and the rule that the bin overlaps nothing
        dx, dy = AXES[p['axis']]
        place = config['expert']['bin_place']
        key = 'x_m' if dx else 'y_m'
        place[key] = [(dx + dy)*value]*2
        if kind == 'bin_along_wall':
            # the training's bins never stand nearer the wall than the layout place (the wall rejects those draws);
            # south of the wall's end (y -2.18) nothing rejects them, so the range itself starts at 0
            place['x_m'] = [max(0., float(place['x_m'][0])), float(place['x_m'][1])]
        record['bin_place'] = {k: list(place[k]) for k in ('x_m', 'y_m')}
    elif kind in ('larger_bin', 'smaller_bin'):
        # nothing in the configuration: the scene loader takes the scaled bin, moved BIN_BACK_M * (s - 1) towards the
        # pedal so that its back stands where the registered bin's does (scaled_bin.install); the place's ranges and
        # the rule that the bin overlaps nothing stay the training's
        record['bin_back_kept_at_wall_shift_m'] = round(BIN_BACK_M*(p['scale'] - 1.), 4)
    elif kind == 'distractors':
        fixed = layout.setdefault('add_fixed_objects', [])
        for k, (asset, loader, xyz, yaw) in enumerate(DISTRACTOR_SETS[p['set']]):
            fixed.append(dict(name=f'distractor_{k}_{asset.rsplit(":", 1)[1]}', asset_id=asset, loader=loader,
                              position_m=list(xyz), rotation_deg=[0., 0., float(yaw)]))
        record['distractors'] = [d for d in fixed if d['name'].startswith('distractor_')]
    elif kind == 'arm_posture':
        # a9.start_upper_body reads the ready posture from the config, and the reset's 5 s stable standing holds it
        arms = config['expert']['real_arms']
        for joint, offset in p['offsets_deg'].items():
            side, name = joint.split('_', 1)
            arms[f'start_{side}'][name] = round(float(arms[f'start_{side}'][name]) + math.radians(offset), 4)
        record['ready_posture'] = {side: dict(arms[f'start_{side}']) for side in ('left', 'right')}
    return record


def render_options(case, scene_dir=None):
    """The live renderer's conditions (a9_gen_cameras.py): A3 floor, A7 camera pitch, E scene (a9's placement);
    ``scene_dir``: the kosmo_assets download (default $HB_KOSMO_ASSETS_DIR)."""
    kind, p = case['kind'], case['params']
    if bin_scale(case) is not None:  # the renderer child loads the same scaled bin as the physics
        return dict(bin_scale=bin_scale(case))
    if kind == 'cross_scene':  # the capture under its Z-up transform, then the placement
        doc = kosmo_placements()
        place = doc['scenes'][p['scene']]
        root = Path(scene_dir or os.environ.get(KOSMO_DIR_ENV) or '')
        return dict(scene=dict(usd=str(root/place['usd']), prim=place['prim'],
                               capture_to_z_up=place['capture_to_z_up'], yaw_deg=place['yaw_deg'],
                               translate_m=[*place['translate_xy_m'], -place['floor_z']], scene_id=p['scene'],
                               start_xy_in_scene=place['start_xy'], heading_in_scene_deg=place['heading_deg'],
                               revision=doc['revision'], gaussian_sha256=place.get('gaussian_sha256'), keep=[]))
    if kind == 'floor_texture':
        return dict(floor=dict(texture=b6.FLOOR_TEXTURES[p['texture']], region_xy=FLOOR_REGION_XY,
                               tile_m=b6.FLOOR_TILE_M))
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
