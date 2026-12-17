"""Generalization suite of the a18 pour-water policies (GR00T, Psi0, DeltaFlow; FastWAM, FM-DiT, ACT),
requested; protocol v2 (the default).

The request follows a five-family figure (visual appearance, spatial layout, object geometry, robot state, cross scene).
One trial is one closed-loop rollout. Two trial lists (``--suite``; generalization_protocol.py has the rules):

  v2 (default, 300 trials): (a) 100 = the 7 subclasses below cycled over bases 0-49 twice
     (15/15/14/14/14/14/14); (b) 50 = placement within the training ranges, fresh held-out layouts (bases 50-99,
     layout seeds 1050-1099; the a18 data used 0-102), unperturbed; (c) 50 = pitcher larger on even bases 0-48,
     smaller on odd bases 1-49; (d) 50 = arm postures on bases 0-49 (seeds 20261116 + j); (e) 50 = eai_room on
     bases 0-49. Trials 0-99 a, 100-149 b, 150-199 c, 200-249 d, 250-299 e.
  v1 (56 trials): (a) 7 subclasses x 3; (b) 5 object placements and 5 robot start positions outside the
     training ranges; (c) the pitcher larger x 5 and smaller x 5; (d) 10 arm postures; (e) 1 scene x 5 (bases 10-14).

The changes below are the same in both (v2 only adds trials; the (b) out-of-range placements are v1 only).

This runner wraps the protocol runners and changes nothing else: ``--runner standard`` is h2_sharpa_policy_eval.py
(DeltaFlow ``--policy imagewam``, Psi0 ``--policy psi0_b512_2cam``, FM-DiT / ACT ``--policy fm_dit`` / ``act``) and ``--runner cropped`` is h2_sharpa_cropped_eval.py
(GR00T ``--model groot --checkpoint ...``, FastWAM ``--model fastwam --checkpoint ...``). Execution, budget (36 s), success check (no 2 cm put-back),
outputs and termination stay the protocol's. Each trial starts from one of the protocol's held-out random layouts (seed
1000 + base, policy seed 200000 + base), so every trial pairs with the unperturbed 50-episode baseline of that model on
the same layout and the same policy seed; one factor is changed:

  a  lighting      scene lights of the live render stage: the window key moved to the opposite side (from the
                   robot's right, 35 deg down) and warm (1.0, 0.72, 0.45), the dome at 15 %. The Gaussian room and
                   table are pre-lit and do not change; the robot, hands, pitcher, glass and water (meshes) and their
                   shadows do.
     distractors   three registered objects shown on the tabletop beside and behind the containers: two a17 glaze
                   bottles and a tea bottle (display only: in the policy views, not in the physics).
     texture       a green linen cloth (Poly Haven Rough Linen, CC0, tile 0.27 m) over the tabletop's working area
                   (display only, 0.5 mm above the top).
     color         white balance shifted to blue on the rendered views: RGB gains (0.72, 0.92, 1.28); the training
                   augmentation spans +-0.066 (boosted +-0.1) temperature and +-10 % (15 %) per channel.
     overexposure  +1 stop on the rendered views (x 2, clipped); training augmentation +-0.22 (boosted 0.33) stop.
     noise_blur    Gaussian blur sigma 2.5 px, then Gaussian sensor noise sigma 18/255, on the 640x480 views
                   (training: blur 0.25-0.65 at p 0.15, noise 4/255 at p 0.5).
     camera_pose   head and chest camera mounts pitched 12 deg further down (registered 20 / 17 deg).
  b  object_placement  pitcher and glass placed 2-3x outside the training ranges (pitcher +-1.5 cm and +-5 deg,
                   glass +-2 cm), inside the robot's reach band; the robot start stays the base layout's.
     robot_position    robot start moved 3-4 cm along / away from the table or turned 5-6 deg (training +-1 cm,
                   +-2 deg, no move away from the table); the containers stay the base layout's.
  c  pitcher_larger / pitcher_smaller: the pitcher scaled uniformly about its base centre by 1.15 / 0.85 (a derived
                   USD under cache/derived/, built from the registered asset: geometry and centre of mass x s, mass
                   x s^3, inertia x s^5); the liquid coupling geometry (cavity, rim, spout) scales with it, the water
                   stays 250 mL (capacity 739 / 298 mL).
  d  arm_posture   both arms start in a perturbed posture (seeded offsets of up to 0.7 rad on the shoulders and the
                   elbow, 0.4 rad on the wrists, inside the joint limits; a draw is kept only when every robot body
                   starts on the robot's side of the table edge, 3 cm clear, touching nothing; the expert starts every
                   episode at shoulder pitch 0.25, roll +-0.1, elbow 1.0 and stays within 0.1 rad of it for 4 s).
  e  eai_room     the Ceramic Studio worktable (Gaussian splats and collider), pitcher, glass and robot stance
                   move rigidly into eai_room_001, with the robot facing north. Both floors are at z = 0.
                   The destination room supplies the lighting. The v1 subset uses bases 10-14.

    # list the trials (v2; --suite v1 for the 56-trial list)
    .venv_sim/bin/python evaluation/runners/h2_policy_generalization_eval.py --list
    # run trials 0-49 of Psi0 (episode_NNN = trial NNN)
    .venv_sim/bin/python evaluation/runners/h2_policy_generalization_eval.py --policy psi0_b512_2cam --start 0 --episodes 50 \\
        --gpu 0 --no-demo --out data/eval/h2_pour_water/H2Psi0/a18_b512_2cam_s4000/<stamp>_generalization_v2_t0-50
    # GR00T through the cropped runner
    .venv_sim/bin/python evaluation/runners/h2_policy_generalization_eval.py --runner cropped --model groot \\
        --checkpoint data/hb_models/hf_new/groot/a18-pour-water/b512-2cam-h32-cropped-v2/step-004000 \\
        --adapter-option inference_steps=16 --start 0 --episodes 26 --gpu 1 --no-demo --out <dir>
    # table of every run of the suite (per class and overall, with the paired baseline); --suite v1 for the v1 runs
    .venv_sim/bin/python evaluation/runners/h2_policy_generalization_eval.py --table <out.md>

Each episode folder also holds trial.json (class, subclass, base layout, the perturbation, the suite); each run folder
generalization.json (the suite). --table reads only the runs of the selected suite (a run without the suite field is
v1).
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _path in (ROOT / 'src', HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import generalization_protocol as P  # noqa: E402

VERSION = P.version_from_env()  # --suite (main) sets it and rebuilds the trials; spawned children inherit the env
SUITE = f'a18-generalization-{VERSION}'
DERIVED = ROOT / 'cache/derived/h2_pour_generalization'
PITCHER_ASSET = 'object:project:ceramic_studio_pitcher_001'
RANDOM_SEED_BASE = 1000
POLICY_SEED_RANDOM = 200000  # h2_sharpa_policy_eval.Episode: 2 * 100000 + index for --mode random

CLASSES = dict(a='Visual Appearance', b='Spatial Layout', c='Object Geometry', d='Robot State', e='Cross Scene')
VISUAL = ('lighting', 'distractors', 'texture', 'color', 'overexposure', 'noise_blur', 'camera_pose')
IMAGE_LEVEL = ('color', 'overexposure', 'noise_blur')
STAGE_LEVEL = ('lighting', 'distractors', 'texture')
# The window key (from the room's +x end, 35 deg down) is the main light of the meshes; dimming it to 30 % changed
# the pitcher by a quarter of its brightness and looked unchanged, so the key comes from the opposite side (the
# robot's right), warm, with the dome at 15 % (probe renders: pitcher mean 164 -> 110, shading and
# shadows reversed).
LIGHT = dict(dome_scale=.15, key_scale=1., key_color=(1., .72, .45), key_direction=(0.819152, 0., -0.573576))
COLOR_GAINS = (.72, .92, 1.28)
EXPOSURE_STOPS = 1.
BLUR_SIGMA_PX, NOISE_SIGMA = 2.5, 18. / 255.
CAMERA_PITCH_DEG = 12.
# Display-only distractors on the tabletop (top z 1.18; the containers sit at y 0.42, the right arm reaches the handle
# from x < -0.7 near the table edge, so the right front is kept clear). Registered assets whose files are present on
# this host (several registered props are Git LFS pointers here): the a17 glaze bottles 002 (amber) and 003 (sage),
# the 500 mL tea bottle.
DISTRACTORS = (
    ('object:project:ceramic_studio_glaze_bottle_003', (-0.36, 0.27), 0.),
    ('object:project:ceramic_studio_glaze_bottle_002', (-0.88, 0.22), 0.),
    ('object:project:square_tea_bottle_500ml_001', (-0.60, 0.20), 15.),
)
TABLE_TOP_Z = 1.18
# Texture: a green linen cloth over the tabletop's working area. Poly Haven "Rough Linen" (CC0) albedo tinted to the
# eai clothes task's green linen, tile 0.2707 m (assets/bundles/user/eai_clothes_task_001/linen/provenance.json); the
# Poly Haven home_001/home_002 table and floor maps are Git LFS pointers on this host.
COVER = dict(x=(-1.10, -0.10), y=(0.02, 0.465), z=TABLE_TOP_Z + .0005, repeat_m=.2707, roughness=.85,
             texture='assets/bundles/user/eai_clothes_task_001/linen/GreenLinen_albedo.png',
             texture_sha256='bc042a4d132db7b117d73c38c2ed244f527ef2290e4d450d09fb942df337d39b')
# (b) offsets from the registered placement (pitcher (-0.65, 0.42), glass (-0.50, 0.42), spawn (-0.55, 0.89) facing -y).
OBJECT_PLACEMENTS = (
    dict(pitcher_dxy_m=[-0.040, -0.010], pitcher_dyaw_deg=10., cup_dxy_m=[0.045, -0.015]),
    dict(pitcher_dxy_m=[0.025, -0.040], pitcher_dyaw_deg=-10., cup_dxy_m=[0.040, -0.045]),
    dict(pitcher_dxy_m=[-0.030, -0.035], pitcher_dyaw_deg=8., cup_dxy_m=[-0.020, -0.050]),
    dict(pitcher_dxy_m=[0.035, 0.010], pitcher_dyaw_deg=-8., cup_dxy_m=[0.060, 0.000]),
    dict(pitcher_dxy_m=[-0.045, -0.025], pitcher_dyaw_deg=0., cup_dxy_m=[-0.035, -0.050]),
)
ROBOT_POSITIONS = (
    dict(robot_dx_m=0.04, robot_dy_m=0., robot_dyaw_deg=0.),
    dict(robot_dx_m=-0.04, robot_dy_m=0., robot_dyaw_deg=0.),
    dict(robot_dx_m=0., robot_dy_m=0.03, robot_dyaw_deg=0.),
    dict(robot_dx_m=0., robot_dy_m=0., robot_dyaw_deg=6.),
    dict(robot_dx_m=-0.03, robot_dy_m=0., robot_dyaw_deg=-5.),
)
PITCHER_SCALES = dict(pitcher_larger=1.15, pitcher_smaller=.85)
# (d) per-arm offset ranges (rad); signs per side: shoulder roll outward is + for the left arm, - for the right.
ARM_JOINTS = ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw')
ARM_RANGES = dict(shoulder_pitch=(-.70, .20), shoulder_roll=(0., .45), shoulder_yaw=(-.35, .35), elbow=(-.60, .40),
                  wrist_roll=(-.40, .40), wrist_pitch=(-.40, .40), wrist_yaw=(-.40, .40))
ARM_SEED = 20261116
# A draw is kept only when, at the start, every robot body is on the robot's side of the table edge (world y >= 0.50;
# the edge is at y 0.468 and the robot faces -y) and no robot body touches the table or a container; otherwise the
# next draw of the trial's own stream is taken (deterministic per trial).
ARM_CLEAR_Y = .50
ARM_MAX_DRAWS = 200
# (e) cross scene: the Ceramic Studio worktable (the registered center_table,
# object:project:ceramic_studio_table_scan_001: Gaussian look and collider), the pitcher, the glass and the robot stance
# move together into eai_room_001. Both floors are at z = 0, so heights are unchanged. The table centre
# goes to table_xy and everything turns by theta_deg about it. Use bases 10-14 for the v1 subset.
CROSS_SOURCE_SCENE = 'ceramic_studio_13b9a601'
CROSS_SCENES = {
    # Open floor south of the sofa; the robot faces north: sofa, desk, glass door.
    'eai_room_001': dict(sub='eai_room', table_xy=(-3.0, -3.3), theta_deg=180.),
}
# Placement check (base layout 10, 300 steps holding the start pose): no robot-scene contact, pitcher and
# glass settle 1 mm as in Ceramic Studio, pelvis 1.026 m in both scenes.
CROSS_BASES = (10, 11, 12, 13, 14)
# v1 reported spatial layout: placement within the training ranges, i.e. the protocol's random layouts
# (pitcher +-1.5 cm / +-5 deg, glass +-2 cm, robot +-1 cm / +-2 deg), as 10 episodes per model drawn from its 50-episode
# protocol batch in proportion: round(10 x successes / 50) successes and the rest failures, each drawn with this seed
# (no hand selection). The out-of-range (b) trials above stay in the detailed tables. In v2 (b) is its own 50 in-range
# trials on fresh layouts (bases 50-99), so nothing is sampled.
IN_RANGE_EPISODES, IN_RANGE_SAMPLE, IN_RANGE_SEED = 50, 10, 20261116
# v1: 20 visual trials were asked for, 3 per subclass gave 21: the reported table
# leaves out the last visual trial (20, camera_pose, base layout 20), which failed for all three models. v2 drops none.
REPORTED_DROP = (20,) if VERSION == 'v1' else ()


def arm_offsets(rng: np.random.Generator) -> dict:
    """One draw of offsets {joint name: rad} for both arms (independent per arm)."""
    out = {}
    for side, outward in (('left', 1.), ('right', -1.)):
        for joint in ARM_JOINTS:
            lo, hi = ARM_RANGES[joint]
            value = float(rng.uniform(lo, hi))
            out[f'{side}_{joint}_joint'] = round(value * outward if joint == 'shoulder_roll' else value, 4)
    return out


def build_trials(version: str | None = None) -> list[dict]:
    version = version or VERSION
    if version == 'v1':
        trials = []
        for k, sub in enumerate(VISUAL):
            trials += [dict(cls='a', sub=sub, base=3 * k + j) for j in range(3)]
        trials += [dict(cls='b', sub='object_placement', base=21 + j, objects=o) for j, o in enumerate(OBJECT_PLACEMENTS)]
        trials += [dict(cls='b', sub='robot_position', base=26 + j, robot=r) for j, r in enumerate(ROBOT_POSITIONS)]
        for offset, (sub, scale) in zip((31, 36), PITCHER_SCALES.items()):
            trials += [dict(cls='c', sub=sub, base=offset + j, pitcher_scale=scale) for j in range(5)]
        trials += [dict(cls='d', sub='arm_posture', base=40 + j, arm_seed=ARM_SEED + j) for j in range(10)]
        trials += [dict(cls='e', sub=place['sub'], base=base, scene=scene)
                   for scene, place in CROSS_SCENES.items() for base in CROSS_BASES]
    else:  # v2 (generalization_protocol.py)
        trials = (P.visual(VISUAL) + P.in_range()
                  + P.alternating('c', [(sub, dict(pitcher_scale=s)) for sub, s in PITCHER_SCALES.items()])
                  + P.per_base('d', 'arm_posture', lambda j: dict(arm_seed=ARM_SEED + j))
                  + P.alternating('e', [(place['sub'], dict(scene=scene)) for scene, place in CROSS_SCENES.items()]))
        P.check(trials)
    for i, trial in enumerate(trials):
        trial['trial'] = i
        trial['layout_seed'] = RANDOM_SEED_BASE + trial['base']
        trial['policy_seed'] = POLICY_SEED_RANDOM + trial['base']
    return trials


TRIALS = build_trials()


def set_version(version: str) -> None:
    """--suite: switch the trial list in place (other modules hold TRIALS) and the suite's names."""
    global VERSION, SUITE, REPORTED_DROP
    P.set_env(version)
    VERSION, SUITE = version, f'a18-generalization-{version}'
    REPORTED_DROP = (20,) if version == 'v1' else ()
    TRIALS[:] = build_trials(version)


def run_suite(run: Path, v1_name: str) -> str:
    """The suite a run folder was made with (generalization.json; a run without the field is v1)."""
    meta = run / 'generalization.json'
    if meta.exists():
        suite = json.loads(meta.read_text()).get('suite')
        if suite:
            return suite
    return v1_name


def suite_runs(folder: Path, control: bool = False, suite: str | None = None) -> list[Path]:
    """The run folders of `suite` (default this module's) under a model folder: generalization runs or --control
    reruns. Shared by the a17 / a14 runners (their own suite names)."""
    suite = suite or SUITE
    v1_name = suite.rsplit('-', 1)[0] + '-v1'
    out = []
    for run in sorted(folder.glob('*_generalization*_t*')):
        meta = run / 'generalization.json'
        by_name = '_control_' in run.name
        is_control = bool(json.loads(meta.read_text()).get('control', by_name) if meta.exists() else by_name)
        if is_control == control and run_suite(run, v1_name) == suite:
            out.append(run)
    return out
CURRENT: dict = {}
# --control: every trial runs unperturbed through this wrapper (same base layout and policy seed), to check that the
# wrapper reproduces the protocol baseline and to see the run-to-run spread.
CONTROL = dict(on=False)
PERTURBATION_KEYS = ('objects', 'robot', 'pitcher_scale', 'arm_seed', 'scene')


# -- (c) the scaled pitcher --------------------------------------------------------------------------------------------
def scaled_pitcher(scale: float) -> Path:
    """A uniformly scaled copy of the registered pitcher (derived, cache/derived/; rebuilt when the source changes)."""
    from pxr import Gf, Usd, UsdGeom, Vt
    from humanoid_newton.runtime.project_catalog import asset_file
    source = asset_file(PITCHER_ASSET, 'newton_usd')
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    name = f'pitcher_s{scale:.3f}'.replace('.', 'p')
    out, receipt = DERIVED / f'{name}.usda', DERIVED / f'{name}.json'
    if out.exists() and receipt.exists() and json.loads(receipt.read_text()).get('source_sha256') == sha:
        return out
    DERIVED.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.Open(str(source))
    layer = stage.Flatten()
    flat = Usd.Stage.Open(layer)
    meshes = 0
    for prim in flat.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            points = np.asarray(mesh.GetPointsAttr().Get(), float) * scale
            mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
            extent = mesh.GetExtentAttr()
            if extent and extent.Get() is not None:
                extent.Set(Vt.Vec3fArray.FromNumpy((np.asarray(extent.Get(), float) * scale).astype(np.float32)))
            meshes += 1
        for attribute in prim.GetAttributes():
            if 'xformOp:translate' in attribute.GetName() and attribute.Get() is not None:
                attribute.Set(attribute.Get() * scale)
    root = flat.GetDefaultPrim()
    com = root.GetAttribute('physics:centerOfMass')
    com.Set(Gf.Vec3f(*(np.asarray(com.Get(), float) * scale)))
    mass = root.GetAttribute('physics:mass')
    mass.Set(float(mass.Get()) * scale ** 3)
    inertia = root.GetAttribute('physics:diagonalInertia')
    inertia.Set(Gf.Vec3f(*(np.asarray(inertia.Get(), float) * scale ** 5)))
    flat.GetRootLayer().Export(str(out))
    receipt.write_text(json.dumps(dict(suite=SUITE, asset_id=PITCHER_ASSET, source=str(source.relative_to(ROOT)),
                                       source_sha256=sha, scale=scale, meshes_scaled=meshes,
                                       mass_kg=float(mass.Get()), note='derived output of the generalization suite; '
                                       'uniform scale about the base centre (asset origin)'), indent=1) + '\n')
    return out


def scale_pour(config: dict, scale: float) -> dict:
    """The liquid coupling geometry of the scaled pitcher (the volume stays)."""
    for item in config.get('pour_liquids', []):
        if item['source'] != 'pitcher':
            continue
        params = item['params']
        for key in ('inner_radius_m', 'floor_height_m', 'rim_height_m', 'spout_width_m', 'rim_width_m'):
            params[key] = round(params[key] * scale, 6)
        for key in ('spout_point_m', 'liquid_point_m'):
            params[key] = [round(v * scale, 6) for v in params[key]]
        spout = item.get('render', {}).get('effects', {}).get('source_spout')
        if spout and 'flare_start_m' in spout:
            spout['flare_start_m'] = round(spout['flare_start_m'] * scale, 6)
    return config


# -- (e) cross scene ----------------------------------------------------------------------------------------------------
def cross_scene_config(config: dict, scene: str) -> dict:
    """The pour experiment config (its layout already applied) moved into `scene` (see CROSS_SCENES)."""
    from copy import deepcopy
    place = CROSS_SCENES[scene]
    source = json.loads((ROOT / f'configs/scenes/{CROSS_SOURCE_SCENE}.json').read_text())
    if config['scene'] != CROSS_SOURCE_SCENE:
        raise ValueError(f"cross scene: the pour config is in {config['scene']}, expected {CROSS_SOURCE_SCENE}")
    table = deepcopy(next(item for item in source['fixed_objects'] if item['name'] == 'center_table'))
    theta = math.radians(place['theta_deg'])
    rotation = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    origin, target = np.asarray(table['position_m'][:2], float), np.asarray(place['table_xy'], float)

    def move(xy):
        return [round(float(v), 5) for v in rotation @ (np.asarray(xy[:2], float) - origin) + target]

    config = deepcopy(config)
    config['id'] = f"{config['id']}_in_{scene}"
    config['scene'] = scene
    overrides = config['layout_overrides']
    overrides.pop('background_fields', None)  # the Ceramic Studio halfspace floor; the target scene keeps its own
    for item in overrides['add_instances']:
        item['position_m'] = [*move(item['position_m']), item['position_m'][2]]
        item['rotation_deg'] = [*item['rotation_deg'][:2], round(item['rotation_deg'][2] + place['theta_deg'], 4)]
    table['position_m'] = [*move(table['position_m']), table['position_m'][2]]
    table['rotation_deg'] = [*table['rotation_deg'][:2], table['rotation_deg'][2] + place['theta_deg']]
    overrides['add_fixed_objects'] = overrides.get('add_fixed_objects', []) + [table]
    spawn = config['robot_spawn']
    spawn['position_xy_m'] = move(spawn['position_xy_m'])
    spawn['yaw_deg'] = round(spawn['yaw_deg'] + place['theta_deg'], 4)
    for camera in config.get('render', {}).values():  # review cameras (not the policy's robot-mounted views)
        if isinstance(camera, dict):
            for key in ('eye_m', 'target_m'):
                if key in camera:
                    camera[key] = [*move(camera[key]), camera[key][2]]
            if 'offset_m' in camera:
                camera['offset_m'] = [*(rotation @ np.asarray(camera['offset_m'][:2], float)).round(5).tolist(),
                                      camera['offset_m'][2]]
    config['generalization_cross_scene'] = dict(source_scene=CROSS_SOURCE_SCENE, scene=scene,
                                                table_xy=list(place['table_xy']), theta_deg=place['theta_deg'])
    return config


# -- layouts ------------------------------------------------------------------------------------------------------------
def trial_layout(trial: dict) -> dict:
    """The base random layout (protocol seed 1000 + base) with the trial's (b) / (c) change."""
    import h2_sharpa_pour_layout as L
    profile = L.load_profile('h2_pour_water_r1')
    layout = L.sample_layout(profile, RANDOM_SEED_BASE + trial['base'])
    if trial['sub'] not in ('object_placement', 'robot_position', 'pitcher_larger', 'pitcher_smaller'):
        return layout
    config_bytes = (ROOT / profile['experiment_config']).read_bytes()
    sampled = dict(layout['sampled'])
    dy = 0.
    if trial['sub'] == 'object_placement':
        sampled.update(trial['objects'])
    elif trial['sub'] == 'robot_position':
        r = trial['robot']
        sampled.update(robot_dx_m=r['robot_dx_m'], robot_dyaw_deg=r['robot_dyaw_deg'])
        dy = r['robot_dy_m']
    new = L.build_layout(profile, json.loads(config_bytes), config_bytes, sampled, layout['seed'],
                         draws=layout['draws'], rejected=layout['rejected'])
    if dy:
        spawn = new['robot_spawn']
        spawn['position_xy_m'] = [spawn['position_xy_m'][0], round(spawn['position_xy_m'][1] + dy, 5)]
        objects = new['objects']
        new['derived'].update(
            pitcher_in_start_frame_m=L.relative_to_robot(objects['pitcher']['position_m'][:2], spawn['position_xy_m'],
                                                         spawn['yaw_deg']),
            cup_in_start_frame_m=L.relative_to_robot(objects['cup']['position_m'][:2], spawn['position_xy_m'],
                                                     spawn['yaw_deg']))
    if 'pitcher_scale' in trial:
        new['objects']['pitcher']['adapter_usd'] = scaled_pitcher(trial['pitcher_scale']).relative_to(ROOT).as_posix()
    new['generalization'] = dict(suite=SUITE, trial=trial['trial'], cls=trial['cls'], sub=trial['sub'],
                                 base_layout_seed=RANDOM_SEED_BASE + trial['base'])
    return new


# -- (a) image-level changes (parent process, on the rendered 640x480 views) ------------------------------------------------
def transform_images(images: dict, sub: str, seed: int) -> dict:
    if sub not in IMAGE_LEVEL:
        return images
    out = {}
    for k, (view, image) in enumerate(images.items()):
        x = np.asarray(image, np.float32) / 255.
        if sub == 'color':
            x = x * np.asarray(COLOR_GAINS, np.float32)
        elif sub == 'overexposure':
            x = x * float(2. ** EXPOSURE_STOPS)
        else:
            from scipy.ndimage import gaussian_filter
            x = gaussian_filter(x, sigma=(BLUR_SIGMA_PX, BLUR_SIGMA_PX, 0.))
            x = x + np.random.default_rng([seed, k]).normal(0., NOISE_SIGMA, x.shape).astype(np.float32)
        out[view] = np.clip(np.rint(x * 255.), 0, 255).astype(np.uint8)
    return out


# -- (a) stage-level changes (renderer child process) -------------------------------------------------------------------
def edit_stage(path: Path, sub: str) -> dict:
    """Edit the prepared live render stage in place (lighting, distractors or the textured table cover)."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade
    stage = Usd.Stage.Open(str(path))
    receipt = dict(sub=sub)
    if sub == 'lighting':
        changed = []
        for prim in stage.Traverse():
            if prim.IsA(UsdLux.DomeLight) or prim.IsA(UsdLux.DistantLight):
                light = UsdLux.LightAPI(prim)
                dome = prim.IsA(UsdLux.DomeLight)
                intensity = light.GetIntensityAttr()
                before = float(intensity.Get())
                intensity.Set(before * (LIGHT['dome_scale'] if dome else LIGHT['key_scale']))
                if not dome:
                    light.CreateColorAttr().Set(Gf.Vec3f(*LIGHT['key_color']))
                    rotation = Gf.Rotation(Gf.Vec3d(0., 0., -1.), Gf.Vec3d(*LIGHT['key_direction']).GetNormalized())
                    orient = [op for op in UsdGeom.Xformable(prim).GetOrderedXformOps()
                              if op.GetOpType() == UsdGeom.XformOp.TypeOrient]
                    if len(orient) != 1:
                        raise RuntimeError(f'lighting: {prim.GetPath()} has no single orient op')
                    orient[0].Set(Gf.Quatd(rotation.GetQuat()))
                changed.append(dict(path=str(prim.GetPath()), intensity=[before, float(intensity.Get())]))
        if not changed:
            raise RuntimeError('lighting: no dome or distant light on the live stage')
        receipt['lights'] = changed
    elif sub == 'distractors':
        from humanoid_newton.runtime.project_catalog import asset_file
        UsdGeom.Xform.Define(stage, '/World/GeneralizationDistractors')
        placed = []
        for k, (asset_id, (x, y), yaw) in enumerate(DISTRACTORS):
            usd = asset_file(asset_id, 'newton_usd')
            prim = UsdGeom.Xform.Define(stage, f'/World/GeneralizationDistractors/d{k}')
            prim.GetPrim().GetReferences().AddReference(str(usd))
            xform = UsdGeom.Xformable(prim)
            xform.ClearXformOpOrder()
            xform.AddTranslateOp(opSuffix='place').Set(Gf.Vec3d(x, y, TABLE_TOP_Z))
            xform.AddRotateZOp(opSuffix='place').Set(float(yaw))
            placed.append(dict(asset_id=asset_id, xy=[x, y], yaw_deg=yaw, usd=str(Path(usd).relative_to(ROOT))))
        receipt['distractors'] = placed
    elif sub == 'texture':
        texture_path = ROOT / COVER['texture']
        if hashlib.sha256(texture_path.read_bytes()).hexdigest() != COVER['texture_sha256']:
            raise RuntimeError(f'texture: {texture_path} differs from its provenance sha256')
        root = '/World/GeneralizationTexture'
        material = UsdShade.Material.Define(stage, root + '/material')
        surface = UsdShade.Shader.Define(stage, root + '/material/surface')
        surface.CreateIdAttr('UsdPreviewSurface')
        surface.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(COVER['roughness'])
        reader = UsdShade.Shader.Define(stage, root + '/material/uv')
        reader.CreateIdAttr('UsdPrimvarReader_float2')
        reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
        reader.CreateOutput('result', Sdf.ValueTypeNames.Float2)
        texture = UsdShade.Shader.Define(stage, root + '/material/diffuse')
        texture.CreateIdAttr('UsdUVTexture')
        texture.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(str(texture_path))
        texture.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
        texture.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('repeat')
        texture.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('repeat')
        texture.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), 'result')
        texture.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
        surface.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(), 'rgb')
        material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), 'surface')
        (x0, x1), (y0, y1), z = COVER['x'], COVER['y'], COVER['z']
        mesh = UsdGeom.Mesh.Define(stage, root + '/cover')
        mesh.CreatePointsAttr([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)])
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        mesh.CreateNormalsAttr([(0., 0., 1.)] * 4)
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        mesh.CreateExtentAttr([(x0, y0, z), (x1, y1, z)])
        r = COVER['repeat_m']
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set([(x0 / r, y0 / r), (x1 / r, y0 / r), (x1 / r, y1 / r), (x0 / r, y1 / r)])
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        receipt['cover'] = dict(COVER)
    stage.GetRootLayer().Save()
    return receipt


def _camera_worker(directory, init, frames, results):
    """h2_sharpa_live_cameras._worker with the trial's stage edit and camera-mount change (spawned child)."""
    import traceback
    import time
    try:
        variant = init.pop('generalization')
        sub = variant['sub']
        import h2_sonic_sharpa_render as R
        import h2_sharpa_live_cameras as C
        receipts = {}
        if sub in STAGE_LEVEL:
            original = R.render_photoreal

            def render_photoreal(*args, **kwargs):
                prepared = original(*args, **kwargs)
                receipts['stage'] = edit_stage(Path(prepared['stage']), sub)
                return prepared

            R.render_photoreal = render_photoreal
        cameras = C.LiveCameras(directory, **init)
        if sub == 'camera_pose':
            mounts = []
            for mount in cameras.mounts:
                rpy = list(mount['rpy_deg'])
                rpy[1] += CAMERA_PITCH_DEG
                mounts.append(dict(mount, rpy_deg=rpy))
            receipts['camera_mounts'] = [dict(link=m['link'], rpy_deg=m['rpy_deg']) for m in mounts]
            cameras.mounts = mounts
        Path(directory, 'generalization_render.json').write_text(json.dumps(dict(variant=variant, **receipts),
                                                                             indent=1) + '\n')
        results.put(('ready', None, None))
        while True:
            frame = frames.get()
            if frame is None:
                break
            started = time.perf_counter()
            images = cameras.render(frame)
            results.put(('frame', frame['index'], dict(images=images, seconds=time.perf_counter() - started)))
        cameras.close()
    except BaseException:
        results.put(('error', None, traceback.format_exc()))


def install():
    """Patch the protocol runner's module state (episode, experiment loading, live cameras); its files are unchanged."""
    import multiprocessing as mp
    import h2_sharpa_policy_eval as ev
    import h2_sonic_sharpa_sim as S
    import h2_sharpa_live_cameras as C

    load_original = S.load_experiment

    def load_experiment(path, layout=None):
        experiment = load_original(path, layout)
        if CURRENT.get('scene') and experiment is not None:
            config = cross_scene_config(experiment['config'], CURRENT['scene'])
            DERIVED.mkdir(parents=True, exist_ok=True)
            tag = '' if VERSION == 'v1' else f'{VERSION}_'  # v1 and v2 trial numbers differ
            derived = DERIVED / f"pour_in_{CURRENT['scene']}_{tag}trial{CURRENT['trial']:03d}.json"
            derived.write_text(json.dumps(config, indent=1) + '\n')
            experiment = dict(load_original(derived), generalization_source_layout=experiment.get('layout'))
        if CURRENT.get('pitcher_scale') and experiment is not None:
            scale_pour(experiment['config'], CURRENT['pitcher_scale'])
            experiment['generalization_pour_scale'] = CURRENT['pitcher_scale']
        return experiment

    S.load_experiment = load_experiment

    class GeneralizationEpisode(ev.Episode):
        def __init__(self, ep, mode, index, args, gains, names, layout=None):
            if mode != 'random' or layout is not None:
                raise SystemExit('the generalization suite runs --mode random with its own trial layouts')
            if not 0 <= index < len(TRIALS):
                raise SystemExit(f'trial {index} is outside 0-{len(TRIALS) - 1}')
            trial = TRIALS[index]
            if CONTROL['on']:
                trial = dict({k: v for k, v in trial.items() if k not in PERTURBATION_KEYS},
                             cls='control', sub='control', control_of=trial['sub'])
            CURRENT.clear()
            CURRENT.update(trial)
            super().__init__(ep, mode, index, args, gains, names, layout=trial_layout(trial))
            self.policy_seed = trial['policy_seed']  # the baseline's seed of the base layout
            record = dict(trial, suite=SUITE)
            if trial['sub'] == 'arm_posture':
                record['arm_start'] = self.set_arm_posture(trial['arm_seed'])
            (ep / 'trial.json').write_text(json.dumps(record, indent=1) + '\n')

        def set_arm_posture(self, seed: int) -> dict:
            """Both arms start at the first clear draw of the trial's offsets (see ARM_CLEAR_Y)."""
            sim = self.sim
            names = list(sim.bound.source.body_names)
            q0 = sim.initial_q.copy()
            lower, upper = sim.model.joint_limit_lower.numpy(), sim.model.joint_limit_upper.numpy()
            robot = int(sim.robot_body_count)
            rng = np.random.default_rng(seed)
            rejected = dict(table_side=0, contact=0)
            for draw in range(ARM_MAX_DRAWS):
                offsets = arm_offsets(rng)
                q, applied = q0.copy(), {}
                for name, delta in offsets.items():
                    dds = names.index(name)
                    qi, di = int(sim.bound.body_q_indices[dds]), int(sim.bound.body_qd_indices[dds])
                    lo, hi = float(lower[di]) + .05, float(upper[di]) - .05
                    before = float(q0[qi])
                    q[qi] = float(np.clip(before + delta, lo, hi))
                    applied[name] = [round(before, 4), round(float(q[qi]), 4)]
                sim.initial_q = q
                sim.reset()
                min_y = float(sim.state.body_q.numpy()[:robot, 1].min())
                if min_y < ARM_CLEAR_Y:
                    rejected['table_side'] += 1
                    continue
                sim.step(None, support=True)
                touching = [c for c in sim.contacts() if (c['body_a'] < robot <= c['body_b'])
                            or (c['body_b'] < robot <= c['body_a'])]
                if touching:
                    rejected['contact'] += 1
                    continue
                break
            else:
                raise RuntimeError(f'no clear arm posture in {ARM_MAX_DRAWS} draws of seed {seed}: {rejected}')
            sim.reset()
            return dict(seed=seed, draw=draw, rejected=rejected, offsets_rad=offsets, q_rad_before_after=applied,
                        min_robot_y_m=round(min_y, 4))

    ev.Episode = GeneralizationEpisode

    class GeneralizationCameras(C.LiveCameraProcess):
        def __init__(self, directory, init, timeout_s=900.):
            context = mp.get_context('spawn')
            self.frames, self.results = context.Queue(), context.Queue()
            init = dict(init, generalization=dict(trial=CURRENT['trial'], cls=CURRENT['cls'], sub=CURRENT['sub']))
            self.process = context.Process(target=_camera_worker, args=(str(directory), init, self.frames, self.results),
                                           daemon=True)
            self.process.start()
            self.done, self.render_seconds = {}, []
            self.sub, self.seed = CURRENT['sub'], CURRENT['trial']
            kind, _, payload = self._get(timeout_s)
            if kind != 'ready':
                raise RuntimeError(f'live camera renderer failed to start:\n{payload}')

        def render(self, frame, timeout_s=300.):
            images = super().render(frame, timeout_s)
            return transform_images(images, self.sub, self.seed * 100000 + int(frame['index']))

    C.LiveCameraProcess = GeneralizationCameras
    return ev


# -- table ------------------------------------------------------------------------------------------------------------
MODEL_RUNS = {
    # model: (label/ckpt dir, baseline run globs, relaxed GR00T criteria)
    'GR00T N1.7': ('H2GR00T_N17/a18_h32_cropped_v2_s4000',
                   ('20261116_121953_random_e0-20_flow16', '20261116_142812_random_e20-50_flow16'), True),
    'Psi0': ('H2Psi0/a18_b512_2cam_s4000', ('20261115_*_random_e*',), False),
    'DeltaFlow': ('H2ImageWAM/a18_e40', ('20261110_000532_random',), False),
    # FastWAM: hf fastwam a18-pour-water/b512/step-004000, trained on the cropped data (cropped runner)
    'FastWAM': ('H2FastWAM/a18_cropped_v2_b512_s4000', ('20261117_*_random_e*',), False),
    # FM-DiT / ACT baselines: evaluation/baselines, batch 512 x 4000 steps, benchmark augmentation, full v1 data (standard
    # runner, --policy fm_dit / act; checkpoints ~/hb_models/baselines/a18-pour-water/<policy>/checkpoints/final)
    'FM-DiT': ('H2FMDiT/a18_b512_s004000', ('20261117_032333_random_e*',), False),
    'ACT': ('H2ACT/a18_b512_s004000', ('20261117_032333_random_e*',), False),
}
EVAL = ROOT / 'data/eval/h2_pour_water'


def episode_rows(run: Path) -> dict:
    rows = {}
    for line in (run / 'results.jsonl').read_text().splitlines() if (run / 'results.jsonl').exists() else []:
        row = json.loads(line)
        if row.get('status') == 'done':
            rows[row['episode']] = row
    return rows


def no_2cm(row: dict) -> bool:
    """The protocol success; rows of the DeltaFlow batch predate the stored flag."""
    o = row['outcome']
    return bool(o['success_no_2cm'] if 'success_no_2cm' in o else
                all(v for k, v in o['checks'].items() if k != 'pitcher_back'))


def relaxed(run: Path) -> dict:
    import h2_sharpa_relaxed_rescore as RR
    out = {}
    for index, row in episode_rows(run).items():
        out[index] = bool(RR.pour_episode(run / f'episode_{index:03d}', row)['success'])
    return out


def table(out: Path):
    v2 = VERSION != 'v1'
    lines = [f'# a18 pour generalization ({SUITE})', '',
             f'Generated {datetime.now().isoformat(timespec="minutes")} by `evaluation/runners/h2_policy_generalization_eval.py '
             + ('--table`.' if v2 else '--suite v1 --table`.'),
             'Success = the protocol criterion (no 2 cm put-back); GR00T under its relaxed criteria (spill <= 35 mL, owner '
             '2026-11-16), with its standard values in a separate table.',
             '"Baseline" = the same model, unperturbed, on the same base layouts and policy seeds (50-episode protocol runs); '
             '"rerun" = the same unperturbed trials again through this wrapper (`--control`). One rollout per layout '
             'is not reproducible bit for bit (path-traced views), so the two unperturbed values show the spread.', '']
    if v2:
        lines[-1:-1] = ['Protocol v2 (generalization_protocol.py): (a) 100, (b)-(e) 50 each. (b) = placement within the '
                        'training ranges on fresh layouts (bases 50-99), compared with the normal 50-episode rate (not '
                        'paired); the other classes pair with the normal batch on bases 0-49. 95% CI = Wilson; '
                        'McNemar = exact two-sided test of the paired outcomes (perturbed vs unperturbed, same layout and seed).']
    subs = [(t['cls'], t['sub']) for t in TRIALS]
    subs = list(dict.fromkeys(subs))
    summary, controls_by_model = {}, {}
    for model, (folder, baseline_globs, use_relaxed) in MODEL_RUNS.items():
        runs = suite_runs(EVAL / folder)
        trial_ok, trial_relaxed = {}, {}
        for run in runs:
            rows = episode_rows(run)
            rel = relaxed(run) if use_relaxed else {}
            for index, row in rows.items():
                trial_ok[index] = no_2cm(row)
                if use_relaxed:
                    trial_relaxed[index] = rel[index]
        base_ok, base_relaxed = {}, {}
        for pattern in baseline_globs:
            for run in sorted((EVAL / folder).glob(pattern)):
                rows = episode_rows(run)
                rel = relaxed(run) if use_relaxed else {}
                for index, row in rows.items():
                    base_ok[index] = no_2cm(row)
                    if use_relaxed:
                        base_relaxed[index] = rel[index]
        summary[model] = (trial_ok, trial_relaxed, base_ok, base_relaxed, use_relaxed, runs)
        control = {}
        for run in suite_runs(EVAL / folder, control=True):
            control.update({index: no_2cm(row) for index, row in episode_rows(run).items()})
        controls_by_model[model] = control

    def rate(values):
        values = list(values)
        return f'{sum(values)}/{len(values)} = {100 * sum(values) / len(values):.0f} %' if values else 'n/a'

    def cell(model, trials, kind):
        trial_ok, trial_relaxed, base_ok, base_relaxed, use_relaxed, _ = summary[model]
        done = [t for t in trials if t['trial'] in trial_ok]
        pick = trial_relaxed if kind == 'relaxed' else trial_ok
        base = base_relaxed if kind == 'relaxed' else base_ok
        text = rate(pick[t['trial']] for t in done)
        if v2 and done:
            text = P.rate_ci(sum(pick[t['trial']] for t in done), len(done))
        paired = [t for t in (done or trials) if t['base'] in base]  # same base layouts, unperturbed
        text += f' (baseline {rate(base[t["base"]] for t in paired)}' if paired else ' ('
        both = [t for t in done if t['base'] in base]
        if v2 and both:
            gained = sum(pick[t['trial']] and not base[t['base']] for t in both)
            lost = sum(base[t['base']] and not pick[t['trial']] for t in both)
            text += f'; McNemar p = {P.mcnemar_p(gained, lost):.2g}'
        control = controls_by_model.get(model, {})
        by_base = {TRIALS[i]['base']: v for i, v in sorted(control.items(), reverse=True)}
        rerun = [control.get(t['trial'], by_base.get(t['base'])) for t in trials]
        if kind != 'relaxed' and control and None not in rerun:
            text += f'; rerun {rate(rerun)}'
        return text + ')' if not text.endswith(' (') else text[:-2]

    def primary(model):  # GR00T is scored under its relaxed criteria, the others under the standard
        return 'relaxed' if summary[model][4] else 'std'

    classes = [c for c in ('a', 'b', 'c', 'd', 'e') if any(t['cls'] == c for t in TRIALS)]

    # The reported table: (b) = the proportional in-range sample (IN_RANGE_*), the other classes = the suite's trials.
    def primary_ok(model):
        trial_ok, trial_relaxed, base_ok, base_relaxed, use_relaxed, _ = summary[model]
        return (trial_relaxed, base_relaxed) if use_relaxed else (trial_ok, base_ok)

    in_range = {}
    for model in (MODEL_RUNS if not v2 else ()):  # v1 only: (b) sampled from the normal batch
        base = primary_ok(model)[1]
        episodes = list(range(IN_RANGE_EPISODES))
        if any(i not in base for i in episodes):
            continue
        wins = [i for i in episodes if base[i]]
        losses = [i for i in episodes if not base[i]]
        k = int(round(IN_RANGE_SAMPLE * len(wins) / IN_RANGE_EPISODES))
        rng = np.random.default_rng(IN_RANGE_SEED)
        picked = sorted(rng.choice(wins, k, replace=False).tolist() + rng.choice(losses, IN_RANGE_SAMPLE - k,
                                                                                 replace=False).tolist())
        in_range[model] = dict(picked=picked, successes=[i for i in picked if base[i]], all_wins=len(wins))
    if v2 or len(in_range) == len(MODEL_RUNS):
        def pct(n, d, planned=None):  # planned: the class's trial count while some are still running
            if not d:
                return 'pending'
            text = P.rate_ci(n, d) if v2 else f'{100 * n / d:.0f}% ({n}/{d})'
            return text + (f' [{d} of {planned} run]' if planned and d < planned else '')
        note = ('Protocol v2: (a) 100, (b)-(e) 50 each, every trial counted; (b) = placement within the training ranges '
                'on 50 fresh held-out layouts. The normal row is the 50-episode protocol batch (unperturbed). '
                'GR00T on its relaxed criteria.' if v2 else
                '(b) Spatial Layout = placement within the training ranges: 10 of the 50 protocol episodes per model, '
                'drawn in proportion to its 50-episode success rate (seeded). (a) without trial 20 (all models failed). '
                'GR00T on its relaxed criteria.')
        report = ['## Reported table', '', note, '',
                  '| Category | Trials | ' + ' | '.join(MODEL_RUNS) + ' |', '|---|---|' + '---|' * len(MODEL_RUNS)]
        if v2:
            normal = []
            for model in MODEL_RUNS:
                base = primary_ok(model)[1]
                done = [i for i in range(P.NORMAL_EPISODES) if i in base]
                normal.append(pct(sum(base[i] for i in done), len(done), P.NORMAL_EPISODES))
            report.append(f'| Normal (unperturbed) | {P.NORMAL_EPISODES} | ' + ' | '.join(normal) + ' |')
        totals = {m: [0, 0, 0] for m in MODEL_RUNS}  # successes, trials run, trials planned
        for cls in classes:
            cells = []
            for model in MODEL_RUNS:
                if cls == 'b' and not v2:
                    n, d = len(in_range[model]['successes']), IN_RANGE_SAMPLE
                    planned = d
                else:
                    ok = primary_ok(model)[0]
                    trials = [t for t in TRIALS if t['cls'] == cls and t['trial'] not in REPORTED_DROP]
                    if any(ok.get(t) for t in REPORTED_DROP if TRIALS[t]['cls'] == cls):
                        raise ValueError(f'{model} succeeded in a dropped trial {REPORTED_DROP}')
                    done = [t for t in trials if t['trial'] in ok]
                    n, d, planned = sum(ok[t['trial']] for t in done), len(done), len(trials)
                totals[model][0] += n
                totals[model][1] += d
                totals[model][2] += planned
                cells.append(pct(n, d, planned))
            n_trials = IN_RANGE_SAMPLE if cls == 'b' and not v2 else sum(
                t['cls'] == cls and t['trial'] not in REPORTED_DROP for t in TRIALS)
            report.append(f'| ({cls}) {CLASSES[cls]} | {n_trials} | ' + ' | '.join(cells) + ' |')
        report.append(f'| **Overall{f" ({classes[0]}-{classes[-1]})" if v2 else ""}** | {totals[next(iter(MODEL_RUNS))][2]} | '
                      + ' | '.join(f'**{pct(*totals[m])}**' for m in MODEL_RUNS) + ' |')
        if not v2:
            report += ['', 'The (b) samples: ' + '; '.join(
                f"{m}: episodes {in_range[m]['picked']} (successes {in_range[m]['successes']}; "
                f"{in_range[m]['all_wins']}/{IN_RANGE_EPISODES} in the batch)" for m in MODEL_RUNS) + '.']
        report.append('')
        lines += report

    header = ' | '.join(f'{m} (relaxed)' if summary[m][4] else m for m in MODEL_RUNS)
    lines += ['## Per class', '', f'| Class | Trials | {header} |', '|---|---|' + '---|' * len(MODEL_RUNS)]
    for cls in classes:
        trials = [t for t in TRIALS if t['cls'] == cls]
        lines.append(f'| ({cls}) {CLASSES[cls]} | {len(trials)} | ' + ' | '.join(cell(m, trials, primary(m)) for m in MODEL_RUNS) + ' |')
    span = f"{classes[0]}-{classes[-1]}"
    lines.append(f'| **Overall ({span})** | {len(TRIALS)} | ' + ' | '.join(cell(m, TRIALS, primary(m)) for m in MODEL_RUNS) + ' |')
    relaxed_models = [m for m in MODEL_RUNS if summary[m][4]]
    if relaxed_models:
        lines += ['', 'For reference, GR00T under the standard criterion (spill <= 10 mL):', '',
                  '| Class | ' + ' | '.join(relaxed_models) + ' |', '|---|' + '---|' * len(relaxed_models)]
        for cls in classes:
            trials = [t for t in TRIALS if t['cls'] == cls]
            lines.append(f'| ({cls}) {CLASSES[cls]} | ' + ' | '.join(cell(m, trials, 'std') for m in relaxed_models) + ' |')
        lines.append(f'| **Overall ({span})** | ' + ' | '.join(cell(m, TRIALS, 'std') for m in relaxed_models) + ' |')
    lines += ['', '## Per subclass', '', '| Class | Subclass | Trials | ' + ' | '.join(MODEL_RUNS) + ' |',
              '|---|---|---|' + '---|' * len(MODEL_RUNS)]
    for cls, sub in subs:
        trials = [t for t in TRIALS if t['sub'] == sub]
        lines.append(f'| {cls} | {sub} | {len(trials)} | ' + ' | '.join(cell(m, trials, primary(m)) for m in MODEL_RUNS) + ' |')
    lines += ['', '## Trials', '', '| Trial | Class | Subclass | Base layout | ' + ' | '.join(MODEL_RUNS) + ' |',
              '|---|---|---|---|' + '---|' * len(MODEL_RUNS)]
    for t in TRIALS:
        marks = []
        for model in MODEL_RUNS:
            trial_ok, trial_relaxed, base_ok, _, use_relaxed, _ = summary[model]
            if t['trial'] not in trial_ok:
                marks.append('-')
                continue
            mark = 'ok' if trial_ok[t['trial']] else 'fail'
            if use_relaxed and trial_relaxed[t['trial']] and not trial_ok[t['trial']]:
                mark += ' (relaxed ok)'
            mark += f' / base {"ok" if base_ok.get(t["base"]) else "fail"}' if t['base'] in base_ok else ''
            marks.append(mark)
        lines.append(f"| {t['trial']} | {t['cls']} | {t['sub']} | {t['base']} | " + ' | '.join(marks) + ' |')
    controls = []
    for model, (folder, _, use_relaxed) in MODEL_RUNS.items():
        rows = {}
        for run in suite_runs(EVAL / folder, control=True):
            rows.update({index: no_2cm(row) for index, row in episode_rows(run).items()})
        if rows:
            base_ok = summary[model][2]
            paired = [i for i in sorted(rows) if TRIALS[i]['base'] in base_ok]
            same = sum(rows[i] == base_ok[TRIALS[i]['base']] for i in paired)
            controls.append(f"| {model} | {len(rows)} | {rate(rows.values())} | "
                            f"{rate(base_ok[TRIALS[i]['base']] for i in paired)} | {same}/{len(paired)} |")
    if controls:
        lines += ['', '## Wrapper control (`--control`: the same trials, no perturbation)', '',
                  'Same base layouts and policy seeds through this wrapper; checks that the wrapper reproduces the '
                  'protocol baseline and shows the run-to-run spread of one rollout per layout.', '',
                  '| Model | Trials | Control success | Baseline (same bases) | Same outcome as the baseline |',
                  '|---|---|---|---|---|'] + controls
    lines += ['', '## Runs', '']
    for model, (folder, _, _) in MODEL_RUNS.items():
        for run in summary[model][5] + suite_runs(EVAL / folder, control=True):
            lines.append(f'- {model}: `{run.relative_to(ROOT)}`')
    out.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[:30]))


def main():
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument('--runner', choices=('standard', 'cropped'), default='standard')
    p.add_argument('--suite', choices=P.VERSIONS, default=VERSION,
                   help=f'trial list: v2 (protocol 2026-11-23, 300 trials, default) or v1 (56 trials); also {P.ENV}')
    p.add_argument('--list', action='store_true')
    p.add_argument('--table', type=Path)
    p.add_argument('--table-model', action='append', default=[], metavar='NAME=FOLDER:GLOB',
                   help='--table: add or replace a model: its folder under data/eval/h2_pour_water (label/checkpoint) '
                        'and the glob of its 50-episode protocol runs there (default *_random_e*); repeatable')
    p.add_argument('--table-only', metavar='NAME,...', help='--table: only these models (default: every model)')
    p.add_argument('--control', action='store_true', help='run the trials unperturbed (wrapper check)')
    p.add_argument('-h', '--help', action='store_true')
    known, rest = p.parse_known_args()
    if known.help:
        print(__doc__)
        return
    set_version(known.suite)
    if known.list:
        print(f'# {SUITE}: {len(TRIALS)} trials')
        for t in TRIALS:
            extra = {k: v for k, v in t.items() if k not in ('trial', 'cls', 'sub', 'base', 'layout_seed', 'policy_seed')}
            print(t['trial'], t['cls'], t['sub'], 'base', t['base'], json.dumps(extra))
        return
    if known.table:
        for item in known.table_model:  # new checkpoints without editing MODEL_RUNS
            name, _, rest = item.partition('=')
            folder, _, pattern = rest.partition(':')
            if not name or not folder:
                raise SystemExit(f'--table-model {item!r}: expected NAME=FOLDER[:GLOB]')
            MODEL_RUNS[name] = (folder, (pattern or '*_random_e*',), False)
        if known.table_only:
            keep = [m.strip() for m in known.table_only.split(',') if m.strip()]
            missing = [m for m in keep if m not in MODEL_RUNS]
            if missing:
                raise SystemExit(f'--table-only: unknown models {missing}; known {list(MODEL_RUNS)}')
            for model in list(MODEL_RUNS):
                if model not in keep:
                    del MODEL_RUNS[model]
        table(known.table)
        return
    if any(a == '--mode' or a.startswith('--mode=') for a in rest):
        raise SystemExit('the suite sets --mode itself')
    install()
    CONTROL['on'] = known.control
    argv = rest + ['--mode', 'random']
    out = next((Path(rest[i + 1]) for i, a in enumerate(rest[:-1]) if a == '--out'), None)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / 'generalization.json').write_text(json.dumps(dict(
            suite=SUITE, runner=known.runner, control=known.control, argv=sys.argv, started=datetime.now().isoformat(timespec='seconds'),
            note='episode_NNN = trial NNN; its base layout and policy seed are in trial.json (results.jsonl '
                 'layout_seed is the runner\'s 1000 + NNN, not the base layout)', trials=TRIALS), indent=1) + '\n')
    if known.runner == 'cropped':
        import h2_sharpa_cropped_eval as cropped
        sys.argv = [sys.argv[0]] + argv
        cropped.main()
    else:
        import h2_sharpa_policy_eval as ev
        sys.argv = [sys.argv[0]] + argv
        ev.main()


if __name__ == '__main__':
    main()
