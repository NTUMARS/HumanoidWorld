"""B6 generalization suite: the trained policies, frozen, evaluated under conditions the training
data never showed, applied at deployment only. The 60 cases below (``CASES``, seeds SUITE_FIRST..SUITE_FIRST+59) are
the base suite. The standard pipeline (evaluation/README.md#standard-evaluation-pipeline) runs
A 100 + B 50 + C 50 + D 50 + E 50 = 300 rollouts per checkpoint, seeds SUITE_FIRST..SUITE_FIRST+299 (``PIPELINE``):
the first 60 are the suite, the other 240 fill each category so that its sub-kinds, and each sub-kind's variants,
are used evenly (counts differ by at most one). The case of a seed is fixed by its offset (``suite_case``):

  A visual appearance (20): A1 lighting 3, A2 distractors 3, A3 floor texture 3, A4 colour cast 3, A5 overexposure 2,
    A6 sensor noise + blur 3, A7 camera pose 3 (head and chest cameras together, pitch +-)
  B spatial layout (10):   B1 robot start 4, B2 bin position 3, B3 barrel placement on the cart 3
  C object geometry (10):  C1 taller barrel 5, C2 wider barrel 5
  D robot state (10):      D1 initial arm posture, 5 postures x 2
  E cross scene (10):      the task moved to unseen scenes: ten kosmo_assets environments (SCENES, visual swap)

Magnitudes are outside the training distribution: the v5 dataset's own
randomization is the robot start +-0.15 m / +-7 deg and the barrel +-2 cm (b6.yaml L1/L3), the bin and cart fixed;
the augmentation trains with exposure +-0.22 EV, colour temperature +-0.066, single-channel white balance +-10 %,
noise sigma 4/255 and blur sigma <= 0.65 px at 224 px.

Where each condition acts:
- config (before the scene builds, ``apply_config``): B1 robot_start, B3 barrel position, A2 distractor fixed objects,
  C1/C2 the barrel asset swapped for a scaled build; B2 the scene's articulated bin moved (``bin_offset``).
- render stage (the live renderer, ``render_options``): A3 a textured floor overlay (the room
  is a baked Gaussian splat: its floor cannot change material, so a thin textured plane covers the walking area),
  A7 the camera mount pitch.
- image (after the dataset look, ``post_image``): A1 the dimmed scene (linear gain 0.25-0.35, -1.5..-2 EV), A4 colour gains, A5 exposure, A6
  noise + blur. Deterministic per seed.
- robot (``arm_offsets_rad``): D1 joint offsets added to the ready-start arm goal.
The training-time randomization stays as in the plain evaluation (L1 barrel, L3 robot start) except where a case sets
the same quantity (B1: no L3; B3/C: no L1).
"""
from pathlib import Path
import math

import numpy as np

SUITE_FIRST = 190000
SUITE_SIZE = 60
NOMINAL_START = dict(position_xy_m=[-3.075, -2.10], yaw_deg=172.0)  # b6.yaml v5 robot_start
BARREL = 'waste_can_001'
CART = 'three_tier_cart_001'

# (category, kind, params) in suite order
# A1: the renderer's auto exposure undoes dimmer scene lights, so the dim room is image-level
_A = ([('A', 'lighting', dict(image_gain=g)) for g in (.25, .30, .35)]
      + [('A', 'distractors', dict(set=i)) for i in range(3)]
      + [('A', 'floor_texture', dict(texture=t)) for t in ('wood_floor', 'tiles', 'carpet')]
      + [('A', 'colour_cast', dict(gains=g, name=n)) for n, g in (('cool', (.80, 1., 1.20)), ('warm', (1.20, 1., .80)),
                                                                   ('green', (1., 1.15, 1.)))]
      + [('A', 'overexposure', dict(ev=2.0)) for _ in range(2)]
      + [('A', 'noise_blur', dict(noise_sigma=10/255, blur_sigma_px224=1.0)) for _ in range(3)]
      + [('A', 'camera_pose', dict(pitch_deg=p)) for p in (12., -12., 12.)])
# B (on the v6 base: cart x/y -12..+20 cm, barrel on the cart x -9..+16 / y -2..+6 cm, robot
# +-0.15 m / +-7 deg): B1 the robot start 1 m off in each of the four directions (the robot faces about -x: +x is back,
# -x forward toward the cart, -y its left, +y its right), heading +-30 deg; B2 the pedal bin +-0.5 m along its wall;
# B3 the barrel beyond the v6 range on the cart's top tier (east +20 / +22 cm, north +9 / +11 cm; the tier ends at
# x +30.9 / y +17.2 cm; at +24 cm east the barrel tipped over at reset); B4 the cart beyond the v6
# range (x or y +26 / -18 cm, the barrel at its layout pose on it). The suite's 10 B slots hold the first variants;
# the rest are listed after E (_B_MORE) and enter through the pipeline's other blocks.
_B1 = [('B', 'robot_start', dict(dxy_m=d, dyaw_deg=y)) for d, y in (((1., 0.), 30.), ((-1., 0.), -30.),
                                                                     ((0., -1.), 30.), ((0., 1.), -30.))]
_B2 = [('B', 'bin_position', dict(dy_m=d)) for d in (.50, -.50)]
_B3 = [('B', 'barrel_placement', dict(dx_m=x, dy_m=y)) for x, y in ((.20, 0.), (.22, 0.), (0., .09), (0., .11))]
_B4 = [('B', 'cart_position', dict(dx_m=x, dy_m=y)) for x, y in ((.26, 0.), (0., .26), (-.18, 0.), (0., -.18))]
_B = _B1[:3] + _B2 + _B3[:3] + _B4[:2]
_B_MORE = _B1[3:] + _B3[3:] + _B4[2:]
# C: on the v6 base the cart and the barrel keep their L1 randomization, the barrel's
# own range narrowed where the bigger barrel would not stand on the tier (C_BARREL_XY_M)
_C = ([('C', 'taller_barrel', dict(scale_z=1.5)) for _ in range(5)]
      + [('C', 'wider_barrel', dict(scale_xy=1.3)) for _ in range(5)])
# D1: offsets (deg) on the ready-start arm goal; joint names as configs: <side>_shoulder_pitch/roll/elbow
_POSTURES = (('right_forward_30', dict(right_shoulder_pitch=-30.)),
             ('left_forward_30', dict(left_shoulder_pitch=-30.)),
             ('elbows_bent_30', dict(left_elbow=-30., right_elbow=-30.)),
             ('arms_out_20', dict(left_shoulder_roll=20., right_shoulder_roll=-20.)),
             ('mixed', dict(right_shoulder_pitch=-20., left_shoulder_roll=15., right_elbow=-30.)))
_D = [('D', 'arm_posture', dict(name=n, offsets_deg=o)) for n, o in _POSTURES for _ in range(2)]
# E: kosmo_assets environments (E rooms only from the 25 kosmo_assets environments), visual swap: the physics stays the v5 room (its floor, cart, barrel and
# bin; success unchanged); the renderer shows the environment's full capture Gaussians in place of the room's, placed by
# evaluation/runners/task_data/b6/tools/generalization/place_kosmo.py (the robot start on the scene's floor, no scene
# surface 5 cm-1.8 m above it in the task footprint: KOSMO_PLACEMENTS[task]); the room's other mesh fixtures (fridge,
# cabinets, doors) are hidden. b7 uses the same environments with its own footprint.
SCENES = ('04_085_residential_interior', '06_081_furnished_residential_interior', '10_080_residential_interior',
          '11_002_industrial_equipment_room', '13_008_office_break_area', '15_041_multi_level_commercial_space',
          '16_040_sofa_showroom', '21_029_reception_and_service_area', '24_044_hair_salon', '25_024_building_materials_showroom_and_storage')
# the 10 of the 24 (01_EAI, the training room, excluded) that hold both the b6 and the b7 footprint with no scene
# surface in it, the most scene in view (17_075 also fits both but shows mostly empty floor)
KOSMO_REVISION = 'dc5c9a37dd2c2bc63befac400cd0c91abec0f0e6'
KOSMO_DIR_ENV = 'HB_KOSMO_ASSETS_DIR'  # default: the checkout's assets/external/kosmo_assets
KOSMO_PLACEMENTS = {t: Path(__file__).resolve().parent/f'task_data/b6/kosmo_placements_{t}.json' for t in ('b6', 'b7')}
_E = [('E', 'cross_scene', dict(scene=SCENES[i])) for i in range(10)]
CASES = _A + _B + _C + _D + _E + _B_MORE  # CASES[:SUITE_SIZE]: the suite (one block of 60)
assert len(CASES) == SUITE_SIZE + len(_B_MORE) and len(_A) == 20 and len(_B) == len(_C) == len(_D) == len(_E) == 10
# C (v6 base): the barrel's L1 interval on the cart (m, from the layout pose; v6 x -9..+16, y -2..+6 cm). x from -5 cm
# for both (4 cm in from the west rim for the wider lip); the wider barrel (body +1.1 cm radius) also
# from y -0.5 cm: at -2 cm its wall would sit on the south rim (the 1x barrel's wall is 2.8 cm in at 0).
C_BARREL_XY_M = dict(taller_barrel=[[-0.05, 0.16], [-0.02, 0.06]], wider_barrel=[[-0.05, 0.16], [-0.005, 0.06]])

# A2: furniture from the project catalog, placed beside the walk (start [-3.1, -2.1] -> cart [-4.1, -1.4] -> bin
# [-5.2, -2.0]) south of it, within 1-2.5 m of the start and in the head/chest views, never on the path
# (asset id, loader, xyz, yaw): only assets whose files are installed (the IKEA chair/plant/lamp entries of the catalog
# are archived LFS pointers); the office chair as task b4 places it (articulated_usd fixed object)
DISTRACTOR_SETS = (
    [('articulated:project:eai_black_office_chair_001', 'articulated_usd', (-4.20, -2.75, 0.), 30.)],
    [('object:project:eai_black_side_table_001', 'rigid_usd', (-3.95, -2.70, 0.), 0.),
     ('object:project:plastic_tote_blue_lid_001', 'rigid_usd', (-4.75, -2.70, 0.), 15.)],
    [('articulated:project:eai_black_office_chair_001', 'articulated_usd', (-4.55, -2.85, 0.), 160.),
     ('object:project:eai_beige_hamper_001', 'rigid_usd', (-3.80, -2.80, 0.), 0.),
     ('object:project:plastic_tote_blue_lid_half_001', 'rigid_usd', (-5.00, -2.70, 0.), 0.)],
)
# procedural textures (evaluation/runners/task_data/b6/tools/generalization/gen_textures.py, built on first use by b6_gen_eval.py; the
# catalog's floor material images are uninstalled LFS pointers); repository-relative, under the git-ignored cache/
TEXTURE_DIR = 'cache/b6_generalization/textures'
FLOOR_TEXTURES = {name: f'{TEXTURE_DIR}/{name}.png' for name in ('wood_floor', 'tiles', 'carpet')}
FLOOR_REGION_XY = ((-6.2, -1.8), (-3.5, -0.7))  # x range, y range (m) of the overlay: start, cart and bin areas
FLOOR_TILE_M = 1.0
# C1/C2 use registered variants. The evaluator builds only the missing local geometry.
SCALED_BARRELS = dict(taller_barrel='object:project:chip_barrel_scan_tall150',
                      wider_barrel='object:project:chip_barrel_scan_wide130')


# Standard pipeline: rollouts per category in one complete generalization evaluation.
PIPELINE_COUNTS = dict(A=100, B=50, C=50, D=50, E=50)
PIPELINE_SIZE = sum(PIPELINE_COUNTS.values())  # 300


def _variants():
    """{category: [(kind, [CASES index of each distinct variant])]} in CASES order."""
    out = {}
    for i, (category, kind, params) in enumerate(CASES):
        kinds = out.setdefault(category, [])
        entry = next((k for k in kinds if k[0] == kind), None)
        if entry is None:
            entry = (kind, [])
            kinds.append(entry)
        if all(CASES[j][2] != params for j in entry[1]):
            entry[1].append(i)
    return out


def _even(total, n):
    return [total//n + (1 if k < total % n else 0) for k in range(n)]


def _build_pipeline():
    """CASES index of every pipeline offset: the 60 suite cases, then 4 blocks of 60 (A 20, B/C/D/E 10 each) whose
    cases bring every sub-kind, and every variant of a sub-kind, to an even share of its category's total."""
    extra = {}
    for category, kinds in _variants().items():
        order, left = [], {}
        for (kind, variants), kind_total in zip(kinds, _even(PIPELINE_COUNTS[category], len(kinds))):
            have = {v: sum(1 for j in range(SUITE_SIZE) if CASES[j][1] == kind and CASES[j][2] == CASES[v][2])
                    for v in variants}
            for v, target in zip(variants, _even(kind_total, len(variants))):
                left[v] = target - have[v]
                assert left[v] >= 0, (category, kind, v)
        # interleave evenly: next is the variant least advanced through its own share (ties: suite order), so that
        # each block below gets a near-even mix
        n = sum(left.values())
        assert n == PIPELINE_COUNTS[category] - sum(1 for c in CASES[:SUITE_SIZE] if c[0] == category)
        placed = {v: 0 for v in left}
        while len(order) < n:
            v = min((v for v in left if placed[v] < left[v]), key=lambda v: ((placed[v] + 1)/left[v], v))
            placed[v] += 1
            order.append(v)
        extra[category] = order
    out = list(range(SUITE_SIZE))
    blocks = (PIPELINE_SIZE - SUITE_SIZE)//SUITE_SIZE
    for b in range(blocks):
        for category in ('A', 'B', 'C', 'D', 'E'):
            per = len(extra[category])//blocks
            out += sorted(extra[category][b*per:(b + 1)*per])
    assert len(out) == PIPELINE_SIZE
    return out


PIPELINE = _build_pipeline()


def in_suite(seed):
    return SUITE_FIRST <= seed < SUITE_FIRST + PIPELINE_SIZE


def suite_case(seed):
    """The case of a pipeline seed: dict(category, kind, index (into CASES), params, seed)."""
    if not in_suite(seed):
        raise ValueError(f'seed {seed} is outside the generalization pipeline {SUITE_FIRST}-'
                         f'{SUITE_FIRST+PIPELINE_SIZE-1}')
    return case_by_index(PIPELINE[seed - SUITE_FIRST], seed)


def case_by_index(i, seed=None):
    """CASES[i] as a case dict (b6_gen_eval.py --gen-case)."""
    category, kind, params = CASES[i]
    return dict(category=category, kind=kind, index=i, params=dict(params), seed=seed)


def levels_for(case, levels):
    """The randomization levels of a case: the plain evaluation's minus the ones the case fixes itself."""
    drop = {'robot_start': {'L3'}, 'barrel_placement': {'L1'}, 'cart_position': {'L1'}}
    return tuple(l for l in levels if l not in drop.get(case['kind'], set()))


def apply_config(config, case, report):
    """The config-level conditions on a task config before the scene builds."""
    layout, kind, p = config['layout'], case['kind'], case['params']
    record = {}
    if kind == 'robot_start':
        x, y = NOMINAL_START['position_xy_m']
        layout['robot_start'] = dict(position_xy_m=[x + p['dxy_m'][0], y + p['dxy_m'][1]],
                                     yaw_deg=NOMINAL_START['yaw_deg'] + p['dyaw_deg'])
        record['robot_start'] = layout['robot_start']
    elif kind == 'barrel_placement':
        item = next(i for i in layout['add_instances'] if i['name'] == BARREL)
        item['position_m'] = [item['position_m'][0] + p['dx_m'], item['position_m'][1] + p.get('dy_m', 0.),
                              *item['position_m'][2:]]
        record['barrel_position_m'] = item['position_m']
    elif kind == 'cart_position':
        for name in (CART, BARREL):  # the barrel rides the cart: both move
            item = next(i for i in layout['add_instances'] if i['name'] == name)
            item['position_m'] = [item['position_m'][0] + p['dx_m'], item['position_m'][1] + p['dy_m'],
                                  *item['position_m'][2:]]
            record[f'{name}_position_m'] = item['position_m']
    elif kind in SCALED_BARRELS:
        item = next(i for i in layout['add_instances'] if i['name'] == BARREL)
        item['asset_id'] = SCALED_BARRELS[kind]
        item.pop('adapter_usd', None)
        record['barrel_asset'] = item['asset_id']
        objects = config.get('randomization', {}).get('L1', {}).get('objects', {})
        if BARREL in objects:
            objects[BARREL] = dict(objects[BARREL], xy_m=[list(r) for r in C_BARREL_XY_M[kind]])
            record['barrel_l1_xy_m'] = objects[BARREL]['xy_m']
    elif kind == 'distractors':
        fixed = layout.setdefault('add_fixed_objects', [])
        for k, (asset, loader, xyz, yaw) in enumerate(DISTRACTOR_SETS[p['set']]):
            fixed.append(dict(name=f'distractor_{k}_{asset.rsplit(":", 1)[1]}', asset_id=asset, loader=loader,
                              position_m=list(xyz), rotation_deg=[0., 0., float(yaw)]))
        record['distractors'] = [d for d in fixed if d['name'].startswith('distractor_')]
    report['generalization_config'] = record
    return record


def bin_offset(case):
    """B2: the translation (m) of the scene's articulated pedal bin, or None."""
    return [0., case['params']['dy_m'], 0.] if case['kind'] == 'bin_position' else None


def render_options(case):
    """Options of the live renderer (rigid_live_cameras.LiveCameras gen=...)."""
    kind, p = case['kind'], case['params']
    if kind == 'floor_texture':
        return dict(floor=dict(texture=FLOOR_TEXTURES[p['texture']], region_xy=FLOOR_REGION_XY, tile_m=FLOOR_TILE_M))
    if kind == 'camera_pose':
        return dict(camera_pitch_deg=dict(ego_view=p['pitch_deg'], chest=p['pitch_deg']))
    if kind == 'cross_scene':
        return dict(scene=kosmo_scene('b6', p['scene']))
    return {}


def kosmo_scene(task, sid, keep=None):
    """The E scene for the live renderer (b6_gen_cameras / b7_gen_cameras): the pinned kosmo_assets capture of ``sid``
    at ``task``'s placement (world = translate + Rz(yaw) * capture_to_z_up * capture, the scene floor at z 0)."""
    import hashlib
    import json
    import os
    data = json.loads(KOSMO_PLACEMENTS[task].read_text(encoding='utf-8'))
    if data['source'] != 'hf://datasets/humanoid-benchmark/kosmo_assets' or data['revision'] != KOSMO_REVISION:
        raise ValueError(f'{KOSMO_PLACEMENTS[task]}: not the pinned kosmo_assets revision {KOSMO_REVISION}')
    place = data['scenes'][sid]
    root = Path(os.environ.get(KOSMO_DIR_ENV) or Path(__file__).resolve().parents[2]/'assets/external/kosmo_assets')
    path = (root/place['usd']).resolve()
    if not path.is_file():
        raise FileNotFoundError(f'Missing {task} E scene {path} (evaluation/run.py --task {task} fetches it)')
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != place['gaussian_sha256'] or place['footprint_obstacle_points'] != 0:
        raise ValueError(f'Unverified {task} E scene or obstructed placement: {sid}')
    scene = dict(usd=str(path), prim=place['prim'], capture_to_z_up=place['capture_to_z_up'], yaw_deg=place['yaw_deg'],
                 translate_m=[*place['translate_xy_m'], -place['floor_z']], scene_id=sid, revision=KOSMO_REVISION,
                 sha256=digest)
    if keep is not None:
        scene['keep'] = list(keep)
    return scene


def arm_offsets_rad(case):
    """D1: {joint name: offset rad} added to the ready-start arm goal."""
    if case['kind'] != 'arm_posture':
        return {}
    return {f'{k}_joint': math.radians(v) for k, v in case['params']['offsets_deg'].items()}


def _srgb_to_linear(x):
    return np.where(x <= .04045, x/12.92, ((x + .055)/1.055)**2.4)


def _linear_to_srgb(x):
    x = np.clip(x, 0., 1.)
    return np.where(x <= .0031308, x*12.92, 1.055*x**(1/2.4) - .055)


def _gaussian_blur(img, sigma):
    import cv2
    k = int(2*math.ceil(3*sigma) + 1)
    return cv2.GaussianBlur(img, (k, k), sigma, borderType=cv2.BORDER_REFLECT)


def post_image(case, view, image, seed, frame):
    """The image-level conditions on one view (uint8 HxWx3 RGB after the dataset look) -> uint8. Deterministic in
    (seed, view, frame)."""
    kind, p = case['kind'], case['params']
    if kind not in ('lighting', 'colour_cast', 'overexposure', 'noise_blur'):
        return image
    x = image.astype(np.float32)/255.
    if kind in ('lighting', 'overexposure', 'colour_cast'):
        lin = _srgb_to_linear(x)
        if kind == 'lighting':
            lin = lin*p['image_gain']
        elif kind == 'overexposure':
            lin = lin*2.**p['ev']
        else:
            lin = lin*np.asarray(p['gains'], np.float32)
        x = _linear_to_srgb(lin)
    else:  # noise_blur: blur sigma given at the policies' 224 px input, scaled to this image's width
        sigma = p['blur_sigma_px224']*image.shape[1]/224.
        x = _gaussian_blur(x, sigma)
        rng = np.random.default_rng([seed, frame, 0 if view == 'ego_view' else 1])
        x = x + rng.normal(0., p['noise_sigma'], x.shape).astype(np.float32)
    return (np.clip(x, 0., 1.)*255. + .5).astype(np.uint8)


def describe(case):
    """One line for logs and reports."""
    return f"{case['category']}/{case['kind']} #{case['index']} {case['params']}"
