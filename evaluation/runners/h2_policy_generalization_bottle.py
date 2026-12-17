"""Generalization suite of the a17 bottle-cap policies: the a17 counterpart of
the a18 pour suite ``h2_policy_generalization_eval.py`` (same five families, same trial counts, same pairing).

Trial lists (``--suite``, rules in generalization_protocol.py): v2 (default) 300 trials = (a) 100, the 7
subclasses cycled over bases 0-49 twice; (b) 50 in-range layouts on fresh bases 50-99 (layout seeds 1050-1099; the a17
data used 1-104), unperturbed; (c) larger on even / smaller on odd bases 0-49; (d) 50 arm postures on bases 0-49; (e)
eai_room on bases 0-49. v1 (below): 56 trials. The changes are the same in both, except that v2
has no out-of-range (b) placements.

v1: 56 trials, one closed-loop rollout each, through the protocol runner ``h2_sharpa_policy_eval.py --task bottle --mode
random`` (offline PD with the torso support, live head + chest renders, 16 executed rows per query, the 60 s budget, the
trusted cap-off scorer ``Episode.outcome_bottle`` and its termination; nothing else changed). Every trial starts from
one of the protocol's held-out random layouts (layout seed 1000 + base, policy seed 200000 + base), so each trial pairs
with the unperturbed 50-episode batch of the same model on the same layout and seed; one factor is changed:

  a  lighting      the a18 change: window key from the robot's right, 35 deg down, warm (1.0, 0.72, 0.45), dome 15 %.
     distractors   three registered objects on the tabletop, display only (policy views, not physics): the a18 pitcher,
                   the a18 glass tumbler and the 500 mL tea bottle, all >= 0.23 m from the bottle and
                   off both arms' paths (the glaze bottles of the a18 list are the task object here, so not used).
     texture       the a18 green linen cloth (Poly Haven Rough Linen, CC0, tile 0.27 m), moved over this task's
                   working area (x -0.85..0.15, y 0.02..0.465), display only.
     color / overexposure / noise_blur / camera_pose: the a18 values (RGB gains (0.72, 0.92, 1.28); +1 stop; blur
                   2.5 px + noise 18/255; head and chest mounts pitched 12 deg further down).
  b  object_placement  the capped bottle 3.8-4.2 cm off its registered placement (training: +-1.5 cm per axis), inside
                   the arms' reach; the robot start stays the base layout's.
     robot_position    the a18 robot changes: start +-4 cm along the table, 3 cm farther from it, +6 / -5 deg
                   (training +-1 cm, +-2 deg, never farther).
  c  bottle_larger / bottle_smaller: bottle 003 and cap 002 scaled uniformly about their origins by 1.15 / 0.85 (derived
                   USDs under cache/derived/: geometry and centre of mass x s, mass x s^3, inertia x s^5), the cap seated
                   at s x the registered seat height, the task's virtual thread scaled as the bulb variants are
                   (h2_sharpa_bulb_handover_layout.thread_params: lengths x s, lateral / axial springs and dampers
                   x s^2, tilt x s^4, spin friction / damping / seat stop x s; turns_to_seat unchanged, so the lead
                   scales), and the scorer's unscrewed cap height x s (the other thresholds unchanged).
  d  arm_posture   the a18 draws (both arms, up to 0.7 rad shoulders / elbow, 0.4 rad wrists, seed 20261116 + j), kept
                   only when every robot body starts on the robot's side of the table edge (y >= 0.50), touching nothing.
  e  eai_room     move the worktable, bottle, cap and robot stance rigidly into eai_room_001, with the robot
                   facing north. The scorer's tabletop rectangle moves with the table. The v1 subset uses bases 10-14.

Reported table (as a18): (b) = placement within the training ranges, 10 of the 50 protocol episodes drawn in
proportion to the batch's success rate (seed 20261116); (a) reported without its last trial (20) -> 55 trials.

    # list the trials / start-state checks of (c) and (e) (no policy, no render)
    .venv_sim/bin/python evaluation/runners/h2_policy_generalization_bottle.py --list
    .venv_sim/bin/python evaluation/runners/h2_policy_generalization_bottle.py --start-check 31,36,51,55
    # one shard (episode_NNN = trial NNN)
    HB_MODELS=... .venv_sim/bin/python evaluation/runners/h2_policy_generalization_bottle.py --policy fm_dit --start 0 \\
        --episodes 21 --gpu 0 --no-demo --out data/eval/h2_unscrew_bottle_cap/H2FMDiT/a17_b512_s080000/<stamp>_generalization_t0-21
    # table (every *_generalization_t* run with the paired 50-episode protocol batch)
    .venv_sim/bin/python evaluation/runners/h2_policy_generalization_bottle.py --table data/eval/h2_unscrew_bottle_cap/generalization_<stamp>.md

Each episode folder adds trial.json and live/generalization_render.json.

Runners:
  --runner standard   h2_sharpa_policy_eval.py (default).
  --runner cropped    the models trained on the cropped-v2 data (GR00T b512-2cam-cropped-v2, FastWAM) go through
                      h2_sharpa_cropped_eval.py (--model groot|fastwam --checkpoint DIR, arm feed-forward from the
                      trimmed medians 3.77 / 9.43 s), exactly as the a18 suite's --runner cropped. --dataset defaults
                      to the task's lerobot_cropped_v2 (it needs meta/trim.json); pass --dataset for another copy.
  --policy act_hf     hf://humanoid-benchmark/act a17-unscrew-bottle/epoch-020 (Psi0 baselines/act, 3315 steps,
                      head + chest, uncropped v1 data) through h2_policy_adapters/act_psi0.py; the stack setup
                      writes $HB_MODELS/stacks/Psi0/act_hf_spec.json.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _path in (ROOT / 'src', HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import h2_policy_generalization_eval as G  # noqa: E402  (a18 suite: image / stage edits, arm draws, cross scene)
import generalization_protocol as P  # noqa: E402

VERSION = P.version_from_env()  # --suite (main) sets it; spawned children inherit the env
SUITE = f'a17-generalization-{VERSION}'
TASK = 'bottle'
PROFILE = 'h2_unscrew_bottle_cap_r1'
DERIVED = ROOT / 'cache/derived/h2_bottle_generalization'
BOTTLE_ASSET = 'object:project:ceramic_studio_glaze_bottle_003'
CAP_ASSET = 'object:project:ceramic_studio_glaze_bottle_cap_002'
RANDOM_SEED_BASE, POLICY_SEED_RANDOM = G.RANDOM_SEED_BASE, G.POLICY_SEED_RANDOM
CLASSES, VISUAL = G.CLASSES, G.VISUAL

# (a) distractors, display only (registered assets whose files are on this host). The bottle stands at (-0.33, 0.42),
# the robot at (-0.55, 0.89) facing -y: the left fist comes from x ~ -0.35 straight down -y to the bottle, the right
# hand crosses from x ~ -0.75 to the cap above it, both over y >= 0.38; grasp_bottle lifts it 4 cm and draws it 4 cm
# toward the body. Every distractor is >= 0.23 m from the bottle centre and behind (y <= 0.27) or beside it.
DISTRACTORS = (
    ('object:project:ceramic_studio_pitcher_001', (-0.72, 0.22), 0.),
    ('object:project:ceramic_studio_glass_tumbler_001', (-0.50, 0.24), 0.),
    ('object:project:square_tea_bottle_500ml_001', (-0.14, 0.24), 15.),
)
COVER = dict(G.COVER, x=(-0.85, 0.15), y=(0.02, 0.465))
# (b) offsets of the capped bottle from the registered placement (bottle + cap move together; no yaw: axisymmetric).
BOTTLE_PLACEMENTS = (
    dict(bottle_dxy_m=[-0.035, 0.015]),
    dict(bottle_dxy_m=[0.030, 0.030]),
    dict(bottle_dxy_m=[-0.030, -0.025]),
    dict(bottle_dxy_m=[0.040, -0.010]),
    dict(bottle_dxy_m=[-0.010, 0.040]),
)
ROBOT_POSITIONS = G.ROBOT_POSITIONS
BOTTLE_SCALES = dict(bottle_larger=1.15, bottle_smaller=0.85)
SCALE_VERSION = 'bottle-scale-v1'
CROSS_BASES = G.CROSS_BASES
# v1 reported table (a18 rules): (b) in-range sample, (a) without its last trial. v2: every trial, (b) its own.
IN_RANGE_EPISODES, IN_RANGE_SAMPLE, IN_RANGE_SEED = 50, 10, 20261116
REPORTED_DROP = (20,) if VERSION == 'v1' else ()


def _patch_g():
    """The a18 module's stage edits read its module constants: point them at this task's (also in the spawned
    renderer child, which re-imports the modules)."""
    G.DISTRACTORS = DISTRACTORS
    G.COVER = COVER


_patch_g()


def build_trials(version: str | None = None) -> list[dict]:
    version = version or VERSION
    if version == 'v1':
        trials = []
        for k, sub in enumerate(VISUAL):
            trials += [dict(cls='a', sub=sub, base=3 * k + j) for j in range(3)]
        trials += [dict(cls='b', sub='object_placement', base=21 + j, objects=o) for j, o in enumerate(BOTTLE_PLACEMENTS)]
        trials += [dict(cls='b', sub='robot_position', base=26 + j, robot=r) for j, r in enumerate(ROBOT_POSITIONS)]
        for offset, (sub, scale) in zip((31, 36), BOTTLE_SCALES.items()):
            trials += [dict(cls='c', sub=sub, base=offset + j, bottle_scale=scale) for j in range(5)]
        trials += [dict(cls='d', sub='arm_posture', base=40 + j, arm_seed=G.ARM_SEED + j) for j in range(10)]
        trials += [dict(cls='e', sub=place['sub'], base=base, scene=scene)
                   for scene, place in G.CROSS_SCENES.items() for base in CROSS_BASES]
    else:  # v2 (generalization_protocol.py)
        trials = (P.visual(VISUAL) + P.in_range()
                  + P.alternating('c', [(sub, dict(bottle_scale=s)) for sub, s in BOTTLE_SCALES.items()])
                  + P.per_base('d', 'arm_posture', lambda j: dict(arm_seed=G.ARM_SEED + j))
                  + P.alternating('e', [(place['sub'], dict(scene=scene)) for scene, place in G.CROSS_SCENES.items()]))
        P.check(trials)
    for i, trial in enumerate(trials):
        trial['trial'] = i
        trial['layout_seed'] = RANDOM_SEED_BASE + trial['base']
        trial['policy_seed'] = POLICY_SEED_RANDOM + trial['base']
    return trials


TRIALS = build_trials()


def set_version(version: str) -> None:
    """--suite: switch the trial list in place and the suite's names (the a18 module follows)."""
    global VERSION, SUITE, REPORTED_DROP
    G.set_version(version)
    VERSION, SUITE = version, f'a17-generalization-{version}'
    REPORTED_DROP = (20,) if version == 'v1' else ()
    TRIALS[:] = build_trials(version)
CURRENT: dict = {}
CONTROL = dict(on=False)
PERTURBATION_KEYS = ('objects', 'robot', 'bottle_scale', 'arm_seed', 'scene')


# -- (c) scaled bottle and cap -------------------------------------------------------------------------------------------
def scaled_asset(asset_id: str, scale: float, tag: str) -> Path:
    """A uniformly scaled copy of a registered rigid object about its origin (derived, cache/derived/; rebuilt when the
    source changes). Relative asset paths (the label texture) are anchored to the source folder."""
    from pxr import Gf, Sdf, Usd, UsdGeom, Vt
    from humanoid_newton.runtime.project_catalog import asset_file
    source = asset_file(asset_id, 'newton_usd')
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    name = f'{tag}_s{scale:.3f}'.replace('.', 'p')
    out, receipt = DERIVED / f'{name}.usda', DERIVED / f'{name}.json'
    if out.exists() and receipt.exists():
        r = json.loads(receipt.read_text())
        if r.get('source_sha256') == sha and r.get('version') == SCALE_VERSION:
            return out
    DERIVED.mkdir(parents=True, exist_ok=True)
    flat = Usd.Stage.Open(Usd.Stage.Open(str(source)).Flatten())
    meshes, anchored = 0, []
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
            name_ = attribute.GetName()
            value = attribute.Get()
            if value is None:
                continue
            if 'xformOp:translate' in name_:
                attribute.Set(value * scale)
            elif attribute.GetTypeName() == Sdf.ValueTypeNames.Asset and value.path and not os.path.isabs(value.path):
                absolute = (source.parent / value.path).resolve()
                attribute.Set(Sdf.AssetPath(str(absolute)))
                anchored.append(dict(attribute=str(attribute.GetPath()), path=str(absolute), exists=absolute.exists()))
    root = flat.GetDefaultPrim()
    com = root.GetAttribute('physics:centerOfMass')
    com.Set(Gf.Vec3f(*(np.asarray(com.Get(), float) * scale)))
    mass = root.GetAttribute('physics:mass')
    mass.Set(float(mass.Get()) * scale ** 3)
    inertia = root.GetAttribute('physics:diagonalInertia')
    inertia.Set(Gf.Vec3f(*(np.asarray(inertia.Get(), float) * scale ** 5)))
    flat.GetRootLayer().Export(str(out))
    receipt.write_text(json.dumps(dict(suite=SUITE, version=SCALE_VERSION, asset_id=asset_id,
                                       source=str(source.relative_to(ROOT)), source_sha256=sha, scale=scale,
                                       meshes_scaled=meshes, mass_kg=float(mass.Get()), anchored_assets=anchored,
                                       note='derived output of the a17 generalization suite; uniform scale about the '
                                            'asset origin (bottom centre)'), indent=1) + '\n')
    return out


def thread_params(params: dict, scale: float) -> dict:
    """cap_thread at ``scale``, as h2_sharpa_bulb_handover_layout.thread_params scales the bulb thread."""
    s, out = float(scale), dict(params)
    for key in ('mouth_height_m', 'seat_height_m', 'capture_radius_m', 'capture_above_m', 'release_radius_m'):
        out[key] = round(out[key] * s, 6)
    out['thread_point_m'] = [round(v * s, 6) for v in out['thread_point_m']]
    for key, power in (('lateral_stiffness_n_m', 2), ('lateral_damping_n_s_m', 2), ('axial_stiffness_n_m', 2),
                       ('axial_damping_n_s_m', 2), ('tilt_stiffness_nm_rad', 4), ('tilt_damping_nm_s_rad', 4),
                       ('spin_damping_nm_s_rad', 1), ('spin_friction_nm', 1), ('seat_stop_stiffness_nm_rad', 1)):
        if key in out:
            out[key] = round(out[key] * s ** power, 8)
    return out


def scale_threads(config: dict, scale: float) -> dict:
    for item in config.get('screw_threads', []):
        if item['name'] == 'cap_thread':
            item['params'] = thread_params(item['params'], scale)
    return config


# -- (e) cross scene: the scorer's tabletop rectangle moves with the table ----------------------------------------------
def moved_rectangle(rect, scene: str):
    place = G.CROSS_SCENES[scene]
    source = json.loads((ROOT / f'configs/scenes/{G.CROSS_SOURCE_SCENE}.json').read_text())
    table = next(item for item in source['fixed_objects'] if item['name'] == 'center_table')
    theta = math.radians(place['theta_deg'])
    rotation = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    origin, target = np.asarray(table['position_m'][:2], float), np.asarray(place['table_xy'], float)
    (x0, y0), (x1, y1) = rect
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
    moved = (rotation @ (corners - origin).T).T + target
    return (tuple(np.round(moved.min(0), 5).tolist()), tuple(np.round(moved.max(0), 5).tolist()))


# -- layouts ------------------------------------------------------------------------------------------------------------
def trial_layout(trial: dict) -> dict:
    """The base random layout (protocol seed 1000 + base) with the trial's (b) / (c) change."""
    import h2_sharpa_bottle_cap_layout as L
    profile = L.load_profile(PROFILE)
    layout = L.sample_layout(profile, RANDOM_SEED_BASE + trial['base'])
    if trial['sub'] not in ('object_placement', 'robot_position', *BOTTLE_SCALES):
        return layout
    config_bytes = (ROOT / profile['experiment_config']).read_bytes()
    config = json.loads(config_bytes)
    sampled = dict(layout['sampled'])
    dy = 0.
    if trial['sub'] == 'object_placement':
        sampled.update(trial['objects'])
    elif trial['sub'] == 'robot_position':
        r = trial['robot']
        sampled.update(robot_dx_m=r['robot_dx_m'], robot_dyaw_deg=r['robot_dyaw_deg'])
        dy = r['robot_dy_m']
    new = L.build_layout(profile, config, config_bytes, sampled, layout['seed'], draws=layout['draws'],
                         rejected=layout['rejected'])
    if dy:
        spawn = new['robot_spawn']
        spawn['position_xy_m'] = [spawn['position_xy_m'][0], round(spawn['position_xy_m'][1] + dy, 5)]
        new['derived'].update(bottle_in_start_frame_m=L.relative_to_robot(
            new['objects']['bottle']['position_m'][:2], spawn['position_xy_m'], spawn['yaw_deg']))
    if 'bottle_scale' in trial:
        s = trial['bottle_scale']
        objects = new['objects']
        seat = float(objects['cap']['position_m'][2] - objects['bottle']['position_m'][2])
        objects['bottle']['adapter_usd'] = scaled_asset(BOTTLE_ASSET, s, 'bottle003').relative_to(ROOT).as_posix()
        objects['cap']['adapter_usd'] = scaled_asset(CAP_ASSET, s, 'cap002').relative_to(ROOT).as_posix()
        objects['cap']['position_m'][2] = round(objects['bottle']['position_m'][2] + seat * s, 6)
        new['derived']['cap_above_bottle_m'] = round(seat * s, 6)
    new['generalization'] = dict(suite=SUITE, trial=trial['trial'], cls=trial['cls'], sub=trial['sub'],
                                 base_layout_seed=RANDOM_SEED_BASE + trial['base'])
    return new


# -- renderer child (spawned): the a18 worker with this task's constants --------------------------------------------------
def _camera_worker(directory, init, frames, results):
    _patch_g()
    G._camera_worker(directory, init, frames, results)


def install():
    """Patch the protocol runner's module state (experiment loading, episode, live cameras); its files are unchanged."""
    import multiprocessing as mp
    import h2_sharpa_policy_eval as ev
    import h2_sonic_sharpa_sim as S
    import h2_sharpa_live_cameras as C

    load_original = S.load_experiment

    def load_experiment(path, layout=None):
        experiment = load_original(path, layout)
        if CURRENT.get('scene') and experiment is not None:
            config = G.cross_scene_config(experiment['config'], CURRENT['scene'])
            DERIVED.mkdir(parents=True, exist_ok=True)
            tag = '' if VERSION == 'v1' else f'{VERSION}_'  # v1 and v2 trial numbers differ
            derived = DERIVED / f"bottle_in_{CURRENT['scene']}_{tag}trial{CURRENT['trial']:03d}.json"
            derived.write_text(json.dumps(config, indent=1) + '\n')
            experiment = dict(load_original(derived), generalization_source_layout=experiment.get('layout'))
        if CURRENT.get('bottle_scale') and experiment is not None:
            scale_threads(experiment['config'], CURRENT['bottle_scale'])
            experiment['generalization_bottle_scale'] = CURRENT['bottle_scale']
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
            scorer = dict(ev.Episode.BOTTLE)
            if trial.get('bottle_scale'):
                scorer['unscrewed_cap_height_m'] = round(scorer['unscrewed_cap_height_m'] * trial['bottle_scale'], 6)
            if trial.get('scene'):
                scorer['tabletop_xy_m'] = moved_rectangle(scorer['tabletop_xy_m'], trial['scene'])
            self.BOTTLE = scorer
            record = dict(trial, suite=SUITE, scorer=scorer)
            if trial['sub'] == 'arm_posture':
                record['arm_start'] = self.set_arm_posture(trial['arm_seed'])
            (ep / 'trial.json').write_text(json.dumps(record, indent=1) + '\n')

        def set_arm_posture(self, seed: int) -> dict:
            """Both arms start at the first clear draw of the trial's offsets (a18 rule: every robot body on the
            robot's side of the table edge, y >= 0.50, and touching nothing)."""
            sim = self.sim
            names = list(sim.bound.source.body_names)
            q0 = sim.initial_q.copy()
            lower, upper = sim.model.joint_limit_lower.numpy(), sim.model.joint_limit_upper.numpy()
            robot = int(sim.robot_body_count)
            rng = np.random.default_rng(seed)
            rejected = dict(table_side=0, contact=0)
            for draw in range(G.ARM_MAX_DRAWS):
                offsets = G.arm_offsets(rng)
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
                if min_y < G.ARM_CLEAR_Y:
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
                raise RuntimeError(f'no clear arm posture in {G.ARM_MAX_DRAWS} draws of seed {seed}: {rejected}')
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
            return G.transform_images(images, self.sub, self.seed * 100000 + int(frame['index']))

    C.LiveCameraProcess = GeneralizationCameras
    return ev


# -- start-state check of (c) / (e) trials (no policy, no render) ----------------------------------------------------------
def start_check(indices, steps=500):
    """Build each trial's simulation, hold the start pose (the expert's gains, torso support) for ``steps`` steps
    (1 s at 500 Hz) and report the bottle / cap settle, the thread state and every robot contact."""
    import h2_sharpa_policy_eval as ev
    from h2_sonic_sharpa_sim import CombinedSimulation
    install()
    S = sys.modules['h2_sonic_sharpa_sim']
    task = ev.TASKS[TASK]
    body_names, kp, kd = ev.expert_gains(task['data'])
    out = []
    for index in indices:
        trial = TRIALS[index]
        CURRENT.clear()
        CURRENT.update(trial)
        layout = trial_layout(trial)
        path = DERIVED / f'start_check_layout_t{index:03d}.json'
        DERIVED.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(layout, indent=1) + '\n')
        experiment = S.load_experiment(task['config'], path)
        sim = CombinedSimulation(ev.FREQUENCY, 'cpu', experiment=experiment)
        for _ in range(10):
            sim.step(support=True)
        sim.reset()
        q0, _ = sim.bound.body_state(sim.state.joint_q.numpy(), sim.state.joint_qd.numpy())
        fields = np.zeros((31, 5))
        fields[:, 0], fields[:, 2], fields[:, 3] = q0, kp, kd
        labels = [str(label).rsplit('/', 1)[-1] for label in sim.body_labels]
        robot = int(sim.robot_body_count)
        b = sim.object_bodies['bottle'][0]
        c = sim.object_bodies['cap'][0]
        p0 = sim.state.body_q.numpy().copy()
        pairs = {}
        for k in range(steps):
            sim.step(fields, support=True)
            if k % 50 == 49:
                for row in sim.contacts():
                    a, bb = row['body_a'], row['body_b']
                    if (0 <= a < robot) != (0 <= bb < robot):
                        r_, o_ = (a, bb) if 0 <= a < robot else (bb, a)
                        name = (labels[r_], 'static' if o_ < 0 else labels[o_])
                        pairs[name] = pairs.get(name, 0) + 1
        p1 = sim.state.body_q.numpy()
        thread = sim.screw_states().get('cap_thread', {})
        cap_rel = float(p1[c, 2] - p1[b, 2])
        params = next(i['params'] for i in experiment['config']['screw_threads'] if i['name'] == 'cap_thread')
        feet = {n for n in pairs if 'ankle' in n[0] or 'foot' in n[0]}
        row = dict(trial=index, sub=trial['sub'], scene=experiment['config']['scene'],
                   bottle_drift_mm=round(1000 * float(np.linalg.norm(p1[b, :3] - p0[b, :3])), 2),
                   cap_drift_mm=round(1000 * float(np.linalg.norm(p1[c, :3] - p0[c, :3])), 2),
                   bottle_z_m=round(float(p1[b, 2]), 4), cap_above_bottle_m=round(cap_rel, 5),
                   seat_height_m=params['seat_height_m'], thread_engaged=thread.get('engaged'),
                   thread_turns=thread.get('turns'), pelvis_z_m=round(float(p1[[i for i, l in enumerate(labels)
                                                                                 if l == 'pelvis'][0], 2]), 4),
                   robot_contacts={f'{r}-{o}': n for (r, o), n in sorted(pairs.items())},
                   non_foot_robot_contacts=sorted(f'{r}-{o}' for (r, o) in pairs if (r, o) not in feet))
        print(json.dumps(row), flush=True)
        out.append(row)
    return out


# -- table ------------------------------------------------------------------------------------------------------------
MODEL_RUNS = {
    # model: (label/ckpt folder under EVAL, 50-episode protocol run globs)
    'FM-DiT 80k': ('H2FMDiT/a17_b512_s080000', ('20261123_proto_random_e*',)),
}
EVAL = ROOT / 'data/eval/h2_unscrew_bottle_cap'


def table(out: Path):
    v2 = VERSION != 'v1'
    lines = [f'# a17 bottle-cap generalization ({SUITE})', '',
             f'Generated {datetime.now().isoformat(timespec="minutes")} by '
             '`evaluation/runners/h2_policy_generalization_bottle.py ' + ('--table`.' if v2 else '--suite v1 --table`.'),
             'Success = the protocol criterion (trusted cap-off scorer: cap unscrewed and lifted >= 2 cm with >= 2 '
             'right-hand digits, bottle in the left fist off the table, robot standing, table unmoved). "Baseline" = '
             'the same model, unperturbed, on the same base layouts and policy seeds (50-episode protocol runs).']
    if v2:
        lines.append('Protocol v2 (generalization_protocol.py): (a) 100, (b)-(e) 50 each, every trial counted. (b) = '
                     'placement within the training ranges on fresh layouts (bases 50-99), compared with the normal '
                     '50-episode rate (not paired); the other classes pair with the normal batch on bases 0-49. 95% CI = '
                     'Wilson; McNemar = exact two-sided test of the paired outcomes.')
    lines.append('')
    summary = {}
    for model, (folder, globs) in MODEL_RUNS.items():
        trial_ok, base_ok, runs = {}, {}, G.suite_runs(EVAL / folder, suite=SUITE)
        for run in runs:
            trial_ok.update({i: bool(r['outcome']['success']) for i, r in G.episode_rows(run).items()})
        for pattern in globs:
            for run in sorted((EVAL / folder).glob(pattern)):
                base_ok.update({i: bool(r['outcome']['success']) for i, r in G.episode_rows(run).items()})
        summary[model] = (trial_ok, base_ok, runs)

    def rate(values):
        values = list(values)
        return f'{sum(values)}/{len(values)} = {100 * sum(values) / len(values):.0f} %' if values else 'n/a'

    def pct(n, d, planned=None):
        if not d:
            return 'pending'
        text = P.rate_ci(n, d) if v2 else f'{100 * n / d:.0f}% ({n}/{d})'
        return text + (f' [{d} of {planned} run]' if planned and d < planned else '')

    classes = ('a', 'b', 'c', 'd', 'e')
    note = ('Protocol v2: (a) 100, (b)-(e) 50 each, every trial counted; (b) = placement within the training ranges '
            'on 50 fresh held-out layouts. The normal row is the 50-episode protocol batch (unperturbed).' if v2 else
            '(b) Spatial Layout = placement within the training ranges: 10 of the 50 protocol episodes, drawn in '
            'proportion to the 50-episode success rate (seed 20261116). (a) without trial 20.')
    report = ['## Reported table', '', note, '',
              '| Category | Trials | ' + ' | '.join(MODEL_RUNS) + ' |', '|---|---|' + '---|' * len(MODEL_RUNS)]
    if v2:
        normal = []
        for model in MODEL_RUNS:
            base_ok = summary[model][1]
            done = [i for i in range(P.NORMAL_EPISODES) if i in base_ok]
            normal.append(pct(sum(base_ok[i] for i in done), len(done), P.NORMAL_EPISODES))
        report.append(f'| Normal (unperturbed) | {P.NORMAL_EPISODES} | ' + ' | '.join(normal) + ' |')
    totals = {m: [0, 0, 0] for m in MODEL_RUNS}
    notes = []
    for cls in classes:
        cells = []
        for model in MODEL_RUNS:
            trial_ok, base_ok, _ = summary[model]
            if cls == 'b' and not v2:
                episodes = list(range(IN_RANGE_EPISODES))
                done = [i for i in episodes if i in base_ok]
                if len(done) < IN_RANGE_EPISODES:
                    cells.append(f'pending (protocol batch {sum(base_ok[i] for i in done)}/{len(done)} so far)')
                    totals[model][2] += IN_RANGE_SAMPLE
                    continue
                wins = [i for i in episodes if base_ok[i]]
                losses = [i for i in episodes if not base_ok[i]]
                k = int(round(IN_RANGE_SAMPLE * len(wins) / IN_RANGE_EPISODES))
                rng = np.random.default_rng(IN_RANGE_SEED)
                # the a18 draw, verbatim (same seed, same order)
                picked = sorted(rng.choice(wins, k, replace=False).tolist() + rng.choice(losses, IN_RANGE_SAMPLE - k,
                                                                                         replace=False).tolist())
                n, d, planned = k, IN_RANGE_SAMPLE, IN_RANGE_SAMPLE
                notes.append(f'{model} (b) sample: protocol episodes {sorted(picked)} ({len(wins)}/50 successes '
                             f'in the batch)')
            else:
                trials = [t for t in TRIALS if t['cls'] == cls and t['trial'] not in REPORTED_DROP]
                done = [t for t in trials if t['trial'] in trial_ok]
                n, d, planned = sum(trial_ok[t['trial']] for t in done), len(done), len(trials)
                for t in REPORTED_DROP:
                    if TRIALS[t]['cls'] == cls and trial_ok.get(t):
                        notes.append(f'{model} succeeded in the dropped trial {t}')
            totals[model][0] += n
            totals[model][1] += d
            totals[model][2] += planned
            cells.append(pct(n, d, planned))
        n_trials = IN_RANGE_SAMPLE if cls == 'b' and not v2 else sum(
            t['cls'] == cls and t['trial'] not in REPORTED_DROP for t in TRIALS)
        report.append(f'| ({cls}) {CLASSES[cls]} | {n_trials} | ' + ' | '.join(cells) + ' |')
    report.append(f'| **Overall{" (a-e)" if v2 else ""}** | {totals[next(iter(MODEL_RUNS))][2]} | '
                  + ' | '.join(f'**{pct(totals[m][0], totals[m][1], totals[m][2])}**' for m in MODEL_RUNS) + ' |')
    lines += report + [''] + [f'- {n}' for n in notes] + ['']

    def cell(model, trials):
        trial_ok, base_ok, _ = summary[model]
        done = [t for t in trials if t['trial'] in trial_ok]
        text = rate(trial_ok[t['trial']] for t in done)
        if v2 and done:
            text = P.rate_ci(sum(trial_ok[t['trial']] for t in done), len(done))
        paired = [t for t in trials if t['base'] in base_ok]
        if not paired:
            return text
        extra = ''
        both = [t for t in done if t['base'] in base_ok]
        if v2 and both:
            gained = sum(trial_ok[t['trial']] and not base_ok[t['base']] for t in both)
            lost = sum(base_ok[t['base']] and not trial_ok[t['trial']] for t in both)
            extra = f'; McNemar p = {P.mcnemar_p(gained, lost):.2g}'
        return text + f' (baseline {rate(base_ok[t["base"]] for t in paired)}{extra})'

    lines += [(f'## Per class (all {len(TRIALS)} trials)' if v2 else
               '## Per class (all 56 trials; (b) = the out-of-range placements)'), '',
              '| Class | Trials | ' + ' | '.join(MODEL_RUNS) + ' |', '|---|---|' + '---|' * len(MODEL_RUNS)]
    for cls in classes:
        trials = [t for t in TRIALS if t['cls'] == cls]
        lines.append(f'| ({cls}) {CLASSES[cls]} | {len(trials)} | ' + ' | '.join(cell(m, trials) for m in MODEL_RUNS) + ' |')
    lines.append(f'| **Overall (a-e)** | {len(TRIALS)} | ' + ' | '.join(cell(m, TRIALS) for m in MODEL_RUNS) + ' |')
    lines += ['', '## Per subclass', '', '| Class | Subclass | Trials | ' + ' | '.join(MODEL_RUNS) + ' |',
              '|---|---|---|' + '---|' * len(MODEL_RUNS)]
    for cls, sub in dict.fromkeys((t['cls'], t['sub']) for t in TRIALS):
        trials = [t for t in TRIALS if t['sub'] == sub]
        lines.append(f'| {cls} | {sub} | {len(trials)} | ' + ' | '.join(cell(m, trials) for m in MODEL_RUNS) + ' |')
    lines += ['', '## Trials', '', '| Trial | Class | Subclass | Base layout | ' + ' | '.join(MODEL_RUNS) + ' |',
              '|---|---|---|---|' + '---|' * len(MODEL_RUNS)]
    for t in TRIALS:
        marks = []
        for model in MODEL_RUNS:
            trial_ok, base_ok, _ = summary[model]
            mark = ('ok' if trial_ok[t['trial']] else 'fail') if t['trial'] in trial_ok else '-'
            if t['base'] in base_ok:
                mark += f' / base {"ok" if base_ok[t["base"]] else "fail"}'
            marks.append(mark)
        lines.append(f"| {t['trial']} | {t['cls']} | {t['sub']} | {t['base']} | " + ' | '.join(marks) + ' |')
    lines += ['', '## Runs', '']
    for model, (folder, globs) in MODEL_RUNS.items():
        for run in summary[model][2]:
            lines.append(f'- {model}: `{run.relative_to(ROOT)}`')
        for pattern in globs:
            for run in sorted((EVAL / folder).glob(pattern)):
                lines.append(f'- {model} (protocol): `{run.relative_to(ROOT)}`')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[:24]))


def main():
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument('--suite', choices=P.VERSIONS, default=VERSION,
                   help=f'trial list: v2 (protocol 2026-11-23, 300 trials, default) or v1 (56 trials); also {P.ENV}')
    p.add_argument('--list', action='store_true')
    p.add_argument('--table', type=Path)
    p.add_argument('--table-model', action='append', default=[], metavar='NAME=FOLDER:GLOB',
                   help='--table: add or replace a model: its folder under data/eval/h2_unscrew_bottle_cap and the glob '
                        'of its 50-episode protocol runs there (default *_random_e*); repeatable')
    p.add_argument('--start-check', metavar='TRIALS', help='comma-separated trials: start-state check, no policy')
    p.add_argument('--control', action='store_true', help='run the trials unperturbed (wrapper check)')
    p.add_argument('--runner', choices=('standard', 'cropped'), default='standard')
    p.add_argument('-h', '--help', action='store_true')
    known, rest = p.parse_known_args()
    if known.help:
        print(__doc__)
        return
    set_version(known.suite)
    if known.list:
        for t in TRIALS:
            extra = {k: v for k, v in t.items() if k not in ('trial', 'cls', 'sub', 'base', 'layout_seed', 'policy_seed')}
            print(t['trial'], t['cls'], t['sub'], 'base', t['base'], json.dumps(extra))
        print(f'{len(TRIALS)} trials')
        return
    if known.start_check:
        start_check([int(x) for x in known.start_check.split(',') if x.strip()])
        return
    if known.table:
        for item in known.table_model:
            name, _, spec = item.partition('=')
            folder, _, pattern = spec.partition(':')
            if not name or not folder:
                raise SystemExit(f'--table-model {item!r}: expected NAME=FOLDER[:GLOB]')
            MODEL_RUNS[name] = (folder, (pattern or '*_random_e*',))
        table(known.table)
        return
    if any(a in ('--mode', '--task') or a.startswith(('--mode=', '--task=')) for a in rest):
        raise SystemExit('the suite sets --task bottle --mode random itself')
    install()
    CONTROL['on'] = known.control
    argv = rest + ['--task', TASK, '--mode', 'random']
    out = next((Path(rest[i + 1]) for i, a in enumerate(rest[:-1]) if a == '--out'), None)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / 'generalization.json').write_text(json.dumps(dict(
            suite=SUITE, task=TASK, runner=known.runner, control=known.control, argv=sys.argv,
            started=datetime.now().isoformat(timespec='seconds'),
            note='episode_NNN = trial NNN; its base layout and policy seed are in trial.json (results.jsonl '
                 'layout_seed is the runner\'s 1000 + NNN, not the base layout)', trials=TRIALS), indent=1) + '\n')
    import h2_sharpa_policy_eval as ev
    register_act_hf(ev)
    sys.argv = [sys.argv[0]] + argv
    if known.runner == 'cropped':
        import h2_sharpa_cropped_eval as cropped
        cropped.main()
    else:
        ev.main()


# -- hf ACT (Psi0 baselines/act) ----------------------------------------------------------------------------------------
ACT_HF = dict(sub='a17-unscrew-bottle/epoch-020', ckpt='a17_e20')


def register_act_hf(ev):
    """`--policy act_hf`: the hf ACT checkpoint through h2_policy_adapters/act_psi0.py in the Psi0 stack (module state
    of h2_sharpa_policy_eval only; its file is unchanged)."""
    original = ev.policy_spec

    def policy_spec(name, task, checkpoint=None):
        if name != 'act_hf':
            return original(name, task, checkpoint) if checkpoint is not None else original(name, task)
        t = ev.TASKS[task]
        path = Path(checkpoint) if checkpoint is not None else ev.MODELS / 'act' / ACT_HF['sub']
        setup = json.loads((ev.STACKS / 'Psi0/act_hf_spec.json').read_text())  # written by the stack setup
        return dict(label='H2ACT_HF', checkpoint=ACT_HF['ckpt'], python=Path(setup.get('python', ev.STACKS / 'Psi0/.venv/bin/python')),
                    adapter=ev.ADAPTERS / 'act_psi0.py', path=path, views=('head', 'chest'),
                    config=dict(setup.get('config', {}), prompt=t['prompt']))

    ev.policy_spec = policy_spec
    if 'act_hf' not in ev.POLICY_NAMES:
        ev.POLICY_NAMES = tuple(ev.POLICY_NAMES) + ('act_hf',)


if __name__ == '__main__':
    main()
