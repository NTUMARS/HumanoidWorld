"""Closed-loop evaluation of a registered policy on task c6 (cross-room fetch, scene kosmo_home_crossroom_001: push the
ajar bathroom door open, take the tea bottle from the vanity with the right hand, carry it to the dining table, put it
down): the policy (evaluation/policy/<Policy>/deploy.yml, served by evaluation/serve_policy.py) drives the G1 + INSPIRE
in the task's own environment instead of the scripted expert, as b6_policy_eval.py --protocol v5_ready_start does for b6
(its generic helpers are imported from there). One episode per process, a fresh scene each (TaskEnv.setup, then one
reset). The standard pipeline (evaluation/README.md) runs this file for the plain 50 and c6_gen_eval.py, which fills the
``configure`` and ``post_image`` hooks of ``Run``, for the generalization 250.

The episode starts as the c6 v1 expert dataset's episodes did (hf://datasets/humanoid-benchmark/
c6-bathroom-door-fetch-expert-v1 @3afba69e, 100 episodes, the training data of the registered c6 checkpoints):
- `tasks/c6.py` from the registered recipe (config hash C6_TASK_SHA256: recorded, a NOTICE if it differs), `reset(seed, L1 L3)`: the levels of `hb collect c6 demo_randomized` (configs/collect/
  demo_randomized.yaml; c6.yaml: L1 bottle +-2 cm / +-5 deg, L3 robot +-7 cm / +-10 deg), so the robot and the bottle
  stand where that seed's expert episode would have started. The 100 dataset seeds are refused (C6_SEEDS): an
  evaluation seed is a new layout (plain 180000-180049, generalization 190000-190249; the c6 collections used seeds
  below 11000 and 300000-999999).
- The dataset's frame 0 is the reset's state (meta/cutpoints.jsonl: "no ready-start cut: the recording starts from the
  registered standing pose"; first motion walk_to_door at frame 1): SONIC standing in its planner (mode 0) with its own
  arms, both hands at the vendor open hand HAND_OPEN (INSPIRE [1]*6: measured [1, 1, 1, 1, 0.99-1.0, 1.0] in every
  approved local episode, thumb NOT rotated). This runner keeps exactly that (no ready start, no thumb turn), then
  switches SONIC into streamed motion with its own current token (g1_debug token_state), held SWITCH_TICKS (0.5 s), and
  the policy starts at its frame 0 (30 fps). `start_check` in policy_result.json measures what the 0.5 s changed
  (joints, hands, pelvis) between the reset frame (= the dataset's frame 0) and policy frame 0.
- Inputs as the training saw them: state44 (body 29, measured DFX6 left + right, projected gravity; policy_client.state44);
  ego_view and chest rendered by rigid_live_cameras.py (episode_render.build_stage of this episode: the registered room,
  the door leaf and lever, the bottle, the G1 display, the two D455 mounts) and mapped through each mount's colour LUT,
  the look every c6 dataset video went through (episode_render -> robot_cameras.view_colour_look; cameras.json
  colour_look 'lut' in the approved episodes; the files pinned in assets/runtime_distribution.json since 2026-11-07,
  checked against C6_LUT_SHA256); the dataset instruction C6_INSTRUCTION.
- Control as b6: policy frames at the dataset's 30 Hz (frame_fps), a query every REPLAN frames (0.4 s), each 20 ms SONIC tick takes its frame's row of the chunk
  (token, ZMQ protocol v4), the hands take that row's predicted measured openings (RobotManager.set_hands).

Stages (first occurrence, sim time and policy frame): switch, door_moved (leaf DOOR_MOVED_DEG off its start),
hand_touches_door (either hand on the leaf or lever), door_opened (hinge
DOOR_OPEN_DEG open, the task's HINGE and sign as run_reward), hand_touches_bottle (either hand), bottle_lifted (held by
thumb + finger of one hand with its lowest collision corner LIFT_M above the start's on every frame of LIFT_HOLD_S,
stamped at the window's first frame, as b6's barrel_lifted), bottle_knocked_over (its start up axis KNOCKED_DEG off
vertical), bottle_out_of_bathroom (its origin OUT_OF_BATHROOM_M on the corridor side of the closed leaf's plane:
c6._door_frame's corridor-face normal; the scene defines no bathroom region, and the bathroom is reached only through
the door), bottle_on_table (the task's run_reward bottle_on_table terms: base within 1 cm of the table top, tilt <= 10
deg, on the table footprint), released (on the table, touched by neither hand), success, robot_fell, bottle_on_floor
(origin below FLOOR_Z_M; the run stops after --floor-stop-s, the timer reset whenever the bottle is back above it).

Policy success uses the terminal bottle placement and release checks.
SUCCESS_RULE, checked every policy second; the task's full run_reward (door open >= 30 deg, bottle on table, released
by the right hand, standing) is recorded beside it as task_success, its predicates as reward. The episode ends at
success, the budget (--budget-s, default 120 policy seconds; the dataset episodes last 65-86 s), --floor-stop-s after
the bottle reaches the floor, the task's 160 s limit, or a fall. Outputs in --output: episode/ (states.jsonl,
frames.jsonl, metadata.json, result.json: the expert recorder's, so the task's review tools read it),
policy_cameras.mp4 (query frames, head | chest, as the policy saw them), policy_trace.jsonl, policy_arrays.npz,
policy_result.json, smoke_result.json, policy_server.log, live_cameras/, SONIC's logs. A rollout with an error
(``error``) or with a splatless policy view (``grey_frames``; ``invalid``) does not count: run the same seed again.

Sampling: without --inference-seed every query has its own seed (seed*100000 + frame); the fixed suite
(evaluation/task_suites/run_suite.py --task C6) passes one seed for all queries of a rollout, as for every task.

Not identical to the dataset (also in policy_result.json protocol.known_differences): SONIC decodes the policy's
streamed tokens where the expert drove its planner (the dataset tokens are the planner's own encoder tokens); policy
frame 0 is 0.53 s after the reset frame (the switch hold); the policy sees uncompressed LUT renders of the query frames
only (8 renderer steps after each jump), the dataset videos are H.264 yuv420p of a continuous one-step-per-frame render.

    PXR_WORK_THREAD_LIMIT=1 \\
      PYTHONPATH=src:whole_body_controller:whole_body_controller/external_dependencies/unitree_sdk2_python:evaluation/runners:evaluation \\
      "$HB_PYTHON" evaluation/runners/c6_policy_eval.py --policy FLASH/c6_b512_s12000 --seed 180000

--dry-run (CPU only) prints the resolved protocol, the config hash and the seed's layout without a policy server,
simulation or renderer. Many rollouts: evaluation/task_suites/run_suite.py.
"""
import argparse
from datetime import datetime
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO/'evaluation'))
sys.path.insert(0, str(Path(__file__).parent))

from b6_policy_eval import (FPS, GREY_VOID, HISTORY_ROWS, REPLAN, SWITCH_TICKS, V5_LUT_SHA256,  # noqa: E402
                            grey_share, reset_pose, sonic_token)

TASK = 'c6'
C6_INSTRUCTION = 'Open the bathroom door, take the tea bottle from the bathroom vanity and put it on the dining table.'
C6_TASK_SHA256 = '39b5620255982af307e308f828ff9a3e2e033d890ca6c1922dc0a674e53ca6c6'  # the v1 dataset's recipe
C6_DATASET = ('hf://datasets/humanoid-benchmark/c6-bathroom-door-fetch-expert-v1 @3afba69e '
              '(100 approved v1 episodes, 221,805 frames, 1955-2591 frames each)')
# Episode seeds in episode_index order 0-99: meta/cutpoints.jsonl `seed` of the dataset at revision 3afba69e (the
# GR00T checkpoints' training_data "c6-bathroom-door-fetch-expert-v1 @3afba69e"; copied 2026-11-14).
C6_SEEDS = (
    1625, 1797, 1962, 2185, 2277, 2397, 2421, 2811, 300066, 300399, 300529, 300951, 302449, 303699, 303791, 303980,
    350603, 350916, 351558, 305318, 351960, 352090, 352004, 400233, 400854, 401110, 401128, 401943, 450020, 451505,
    450817, 600971, 700210, 850074, 900100, 306005, 307059, 307868, 308193, 308913, 309105, 309194, 309203, 309495,
    352095, 352649, 352738, 352780, 353195, 353338, 353425, 353466, 353832, 390657, 390899, 390935, 391629, 402738,
    403214, 403613, 403747, 404467, 451015, 451381, 501110, 601618, 680267, 700661, 701002, 800293, 800674, 800764,
    802829, 803185, 804308, 850387, 850590, 850647, 850969, 851203, 851236, 852632, 853621, 853742, 900096, 900508,
    900548, 900843, 901159, 901232, 901776, 902285, 902620, 903607, 904480, 951019, 951201, 951384, 952233, 952435)
C6_LEVELS = ('L1', 'L3')  # configs/collect/demo_randomized.yaml randomization.levels (hb collect c6 demo_randomized)
EVAL_SEEDS = (180000, 190250)  # [first, end): no c6 collection used them (< 11000 and 300000-999999)
PLAIN_SEEDS = range(180000, 180050)  # the standard pipeline's plain 50
# The per-view LUTs of the c6 dataset videos: the delivered G1 runtime's files (assets/runtime_distribution.json, pinned
# 2026-11-07, unchanged through the c6 renders of 2026-11-10..13), the same files as b6 v5's.
C6_LUT_SHA256 = dict(V5_LUT_SHA256)
BUDGET_S = 120.          # policy seconds; the dataset episodes are 65-86 s
DOOR_OPEN_DEG = 30.      # tasks/c6.py run_reward door_open
DOOR_MOVED_DEG = 2.      # the leaf this far off its start angle (12 deg ajar): moved
LIFT_M, LIFT_HOLD_S = .03, .5  # bottle_lifted: held and its lowest point LIFT_M up on every frame this long (b6's rule)
OUT_OF_BATHROOM_M = .15  # the bottle's origin this far on the corridor side of the closed leaf's plane
FLOOR_Z_M = .3           # the bottle's origin (its base) below this: on the floor (vanity top 0.847 m, table 0.743 m)
KNOCKED_DEG = 30.        # the bottle's start up axis this far from vertical: knocked over
FLOOR_STOP_S = 3.
SUCCESS_RULE = ('bottle on the dining table (tasks/c6 run_reward bottle_on_table: base within 1 cm of the table top, '
                'tilt <= 10 deg, on the footprint) and touched by neither hand')
GREY_E, GREY_E_TOL = 90, 8  # Detect the darker empty stage as well as the home background.
KNOWN_DIFFERENCES = (
    'SONIC decodes the policy\'s streamed tokens (ZMQ protocol v4) where the expert drove its planner (mode 0 and '
    'upper-body commands); the dataset tokens are the planner\'s own encoder tokens',
    'policy frame 0 is 0.53 s (16 frames) after the reset frame, the dataset\'s frame 0: the 0.5 s switch hold on SONIC\'s '
    'own token (start_check measures it)',
    'the policy sees uncompressed LUT renders of the query frames only (8 renderer steps after each jump); the dataset '
    'videos are H.264 yuv420p of a continuous one-renderer-step-per-frame render',
    'the policy\'s hand rows (trained on measured openings) are executed as INSPIRE commands through the real hand '
    'model; the expert commanded its own targets',
    'run_reward\'s released checks the right hand only; the evaluation success requires neither hand on the bottle')


def void_share(image):
    """Share of a view's pixels that are the splatless background: the home stage's grey (162) or dark grey (90)."""
    a = np.asarray(image, int)
    neutral = (np.abs(a[..., 0] - a[..., 1]) < 4) & (np.abs(a[..., 1] - a[..., 2]) < 4)
    return max(grey_share(image), float((neutral & (np.abs(a[..., 0] - GREY_E) <= GREY_E_TOL)).mean()))


def seed_split(seed):
    """The seed's place against the dataset: 'unseen', or the dataset episode whose layout it is."""
    return 'unseen' if seed not in C6_SEEDS else f'dataset episode {C6_SEEDS.index(seed)}'


def view_looks(mode):
    """The policy views' colour look: 'lut' (each mount's per-view LUT, as the c6 dataset videos) or 'raw' (the
    renderer's LDR output). Returns ({view: float RGB -> float RGB} or None, record)."""
    if mode == 'raw':
        return None, dict(look='raw')
    from humanoid_newton.rendering.robot_cameras import view_colour_look
    from rigid_live_cameras import VIEWS
    looks, record = {}, dict(look=mode, hb_view_look_env=os.environ.get('HB_VIEW_LOOK'))
    for view in VIEWS:
        looks[view], info = view_colour_look(view)  # no task id: c6.yaml has no camera_look (the renders' mount LUT)
        path = REPO/info['colour_lut'] if info.get('colour_lut') else None
        sha = hashlib.sha256(path.read_bytes()).hexdigest() if path is not None and path.is_file() else None
        record[view] = dict(info, sha256=sha, c6_dataset_lut=sha == C6_LUT_SHA256[view])
        if not record[view]['c6_dataset_lut']:
            print(f'NOTICE {view} look {info} (sha256 {sha}) is not the c6 dataset videos\' LUT', flush=True)
    return looks, record


def bottle_low_point(env, shapes, row):
    """The bottle's lowest point (world z) as a function of its body pose (x y z qx qy qz qw): the corners of its
    collision boxes (expert.reach.collision_shapes, fixed in the body frame; the square bottle tips onto a corner, not a
    rim). Returns (function, record)."""
    from humanoid_newton.expert.grasp_pose import quat_xyzw_to_rotation
    rows = [i for i in range(len(shapes.labels)) if int(shapes.body[i]) == int(row)]
    if not rows:
        raise RuntimeError(f'the bottle body {row} has no colliding shape')
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    corners = np.vstack([shapes.center[i] + (signs*shapes.half[i]) @ quat_xyzw_to_rotation(shapes.quat_xyzw[i]).T
                         for i in rows])  # body frame

    def low(body_pose):
        body_pose = np.asarray(body_pose, float)
        return float(body_pose[2] + (corners @ quat_xyzw_to_rotation(body_pose[3:7]).T)[:, 2].min())
    pose = env.scene.body_q()[row]
    return low, dict(shapes=len(rows), extent_m=(corners.max(0) - corners.min(0)).round(4).tolist(),
                     start_low_z_m=round(low(pose), 4))


def bottle_on_table(env, shapes=None):
    """tasks/c6.py run_reward's bottle_on_table, its terms verbatim (base from object_geometry, tilt of the start up
    axis _bottle_up, table footprint), with the collision shapes cached (fixed in their bodies; collision_shapes over
    the 11k scene boxes per frame would cost more than the frame). Returns (bool, evidence)."""
    from humanoid_newton.expert.grasp import object_geometry
    from humanoid_newton.tasks.c6 import BOTTLE
    place = env.config['expert']['place']
    base = np.asarray(object_geometry(env, BOTTLE, shapes)['base'], float)
    tilt = math.degrees(math.acos(max(-1., min(1., float(env._bottle_up()[2])))))
    on = abs(float(base[2]) - place['table_top_z_m']) <= .01 and tilt <= 10. and env._on_table_footprint(base)
    return bool(on), dict(base=base.round(4).tolist(), tilt_deg=round(tilt, 2))


def hands_on(env, rows):
    """Both hands' contacts with ``rows`` in the latest control period, and whether either touches."""
    from humanoid_newton.expert.grasp import hand_contacts
    contacts = {side: hand_contacts(env, side, rows) for side in ('right', 'left')}
    return contacts, any(c['thumb'] or c['fingers'] or c['palm'] for c in contacts.values())


def eval_success(env, shapes=None):
    """Score the final placement and release of the bottle."""
    from humanoid_newton.expert.grasp import object_bodies
    from humanoid_newton.tasks.c6 import BOTTLE
    on, _ = bottle_on_table(env, shapes)
    return on and not hands_on(env, object_bodies(env, BOTTLE))[1]


def check_policy(policy, report):
    """The connected policy against this runner (raises), its server's load report into ``report``."""
    if policy.layout != 'feedback76':
        raise RuntimeError(f'c6 drives SONIC tokens and measured INSPIRE openings (sonic_dfx6), not {policy.layout}')
    report['policy_server'] = policy.report
    history, video = int(policy.report.get('history_length') or 1), int(policy.report.get('video_frames') or 0)
    current_only = policy.report.get('image_inputs') == 'current'
    if video > 1 or ((history > 1 or video) and not current_only):  # only the current query frame is rendered
        raise RuntimeError(f"history_length {policy.report.get('history_length')}, video_frames "
                           f"{policy.report.get('video_frames')}: c6_policy_eval.py feeds one current frame")


def dry_run(args, levels, protocol):
    """--dry-run (CPU only): the task config's hash against the v1 recipe's, the seed's robot start and bottle placement
    (env/seed.resolve_episode, as reset() places them), the views' look; no policy, simulation or renderer."""
    from types import SimpleNamespace
    from humanoid_newton.collect.loop import _sha256_json
    from humanoid_newton.env.registry import load_task
    from humanoid_newton.env.scene import resolve_scene
    from humanoid_newton.env.seed import resolve_episode
    env = load_task(TASK, dict(name='dry_run'))
    sha = _sha256_json(env.config)
    episode = resolve_episode(env.config, args.seed, levels)
    _, look = view_looks(args.view_look)
    _, definition = resolve_scene(env.config)  # no GPU work; the door frame as tasks/c6.py _door_frame reads it
    origin, _, normal = type(env)._door_frame(SimpleNamespace(scene=SimpleNamespace(definition=definition)))
    side = lambda xy: round(float((np.asarray(xy[:2], float) - origin[:2]) @ normal[:2]), 3)
    bottle = episode['free_bodies'].get('tea_bottle')
    print(json.dumps(dict(protocol, policy=args.policy, seed=args.seed, task_config_sha256=sha,
                          v1_recipe=sha == C6_TASK_SHA256, instruction=env.config['instruction'],
                          physics_profile=env.config.get('physics_profile'),
                          max_duration_s=(env.config.get('episode') or {}).get('max_duration_s'),
                          robot_start=episode['robot_start'], bottle=bottle,
                          door_layout=env.config['layout'].get('fixed_object_joints'),
                          door_plane=dict(origin_xy=origin[:2].round(4).tolist(), corridor_normal=normal[:2].round(4).tolist(),
                                          out_of_bathroom_m=OUT_OF_BATHROOM_M,
                                          bottle_start_corridor_side_m=side(bottle['position_m']) if bottle else None,
                                          robot_start_corridor_side_m=side(episode['robot_start']['position_xy_m'])),
                          randomization_values=episode['values'], randomization_notices=episode['notices'],
                          view_look_record=look), indent=1, default=float))
    if sha != C6_TASK_SHA256:
        print(f'NOTICE task config {sha} is not the v1 recipe\'s {C6_TASK_SHA256}', flush=True)


def setup_env(protocol, output, configure):
    """The task environment, set up (scene built, SONIC started; logs under ``output``); the registered config's hash is
    recorded, then ``configure(env)`` may change the config (the generalization cases) before the scene builds."""
    from humanoid_newton.collect.loop import _sha256_json
    from humanoid_newton.env.registry import load_task
    env = load_task(TASK, dict(name='policy', output_dir=str(output), frame_fps=FPS))
    protocol['task_config_sha256'] = _sha256_json(env.config)
    protocol['v1_recipe'] = protocol['task_config_sha256'] == C6_TASK_SHA256
    if not protocol['v1_recipe']:
        print(f"NOTICE task config {protocol['task_config_sha256']} is not the v1 recipe's {C6_TASK_SHA256}", flush=True)
    configure(env)
    env.setup()
    return env


class Run:
    """One policy episode and its outputs in ``output``: play() resets and runs it, finish() writes the outputs (also
    after an error). c6_gen_eval.py overrides ``configure`` (the task config, before the scene builds) and
    ``post_image`` (one view before the policy and the video get it)."""

    def __init__(self, args, levels, protocol, output, looks):
        self.args, self.levels, self.protocol, self.looks = args, tuple(levels), protocol, looks
        self.output, self.seed = Path(output), args.seed
        self.output.mkdir(parents=True)
        self.report = dict(task=TASK, policy=args.policy, seed=args.seed, levels=list(levels), task_text=args.task_text,
                           replan=REPLAN, render_steps=args.render_steps, budget_s=args.budget_s,
                           floor_stop_s=args.floor_stop_s, frame_fps=FPS, inference_seed=args.inference_seed,
                           protocol=protocol, success_rule=SUCCESS_RULE, stages=[])
        self.trace = (self.output/'policy_trace.jsonl').open('x')
        self.frames = dict(state={}, dfx={}, token={})  # per policy frame
        self.chunks, self.queries = [], []
        self.env = self.policy = self.recorder = self.cameras = self.writer = self.shapes = None
        self.walls = dict(started=time.monotonic())
        self.task = dict(max_open_deg=0., max_lever_deg=0., max_low_lift_held_m=0., max_tilt_deg=0.,
                         max_corridor_side_m=None, bottle_moved_before_touch_m=0., floor_landings=0)
        self.seen = set()
        self.bottle_row = self.hand_row = self.xyz0 = self.door = None
        self.tokens, self.streaming = dict(sent=0), False

    def configure(self, env):
        """Nothing here: the registered task."""

    def post_image(self, view, image, k):
        """The view (uint8 RGB after the dataset look) the policy gets at policy frame ``k``: unchanged here."""
        return image

    def stage(self, name, at=None, **evidence):
        entry = dict(name=name, t=round(self.env.scene.sim_time_s if at is None else at, 3), **evidence)
        self.report['stages'].append(entry)
        print(json.dumps(entry, default=float), flush=True)

    def send_token(self, token, enter=False):
        """SONIC's next tick takes ``token`` (ZMQ protocol v4); ``enter``: also the command that enters streamed motion
        (repeated for the first ticks: PUB may drop the very first message). b6_policy_eval.EpisodeRun.send_token."""
        from gear_sonic.utils.teleop.zmq.zmq_planner_sender import build_command_message, pack_pose_message
        robot = self.env.robot
        packet = pack_pose_message(dict(token_state=np.asarray(token, np.float32).reshape(1, -1),
                                        frame_index=np.array([self.tokens['sent']], np.int64)), topic='pose', version=4)
        self.tokens['sent'] += 1
        if enter:
            robot._send(build_command_message(start=True, stop=False, planner=False))
            self.streaming = True
        with robot.lock:  # sent by this period's begin_period; the heartbeat resends it while physics pauses
            robot._packet, robot._packet_new = packet, True

    def corridor_side(self, xyz):
        """Signed distance (m) of a world point from the closed leaf's plane, positive on the corridor side."""
        origin, _, normal = self.door
        return float((np.asarray(xyz, float) - origin)[:2] @ normal[:2])

    def task_summary(self):
        from humanoid_newton.tasks.c6 import HINGE, LEVER
        if self.bottle_row is None:
            raise RuntimeError('the episode did not start (no bottle watched)')
        env, scene = self.env, self.env.scene
        body = scene.body_q()
        bottle = np.asarray(body[self.bottle_row][:3], float)
        on, evidence = bottle_on_table(env, self.shapes)
        return dict(self.task, bottle_xyz=bottle.round(3).tolist(),
                    bottle_moved_m=round(float(np.linalg.norm(bottle - self.xyz0)), 3),
                    bottle_tilt_deg=round(math.degrees(math.acos(max(-1., min(1., float(env._bottle_up()[2]))))), 1),
                    bottle_on_table=on, on_table_evidence=evidence,
                    corridor_side_m=round(self.corridor_side(bottle), 3),
                    hand_to_bottle_m=round(float(np.linalg.norm(np.asarray(body[self.hand_row][:3], float) - bottle)), 3),
                    door_open_deg=round(-math.degrees(scene.joint_q(HINGE)), 1),
                    lever_deg=round(-math.degrees(scene.joint_q(LEVER)), 1))

    def play(self, env, policy):
        """Reset to the seed's start (the dataset's frame 0), the switch to streamed motion, then the policy until a
        stop; the outputs are written by finish(), also after an error."""
        from humanoid_newton.collect.recorder import EpisodeRecorder
        from humanoid_newton.env.task_env import EpisodeTimeout, ExpertFailure
        from humanoid_newton.expert.grasp import object_bodies, opposed
        from humanoid_newton.expert.reach import CollisionShapes, collision_shapes
        from humanoid_newton.rendering.episode_render import VideoWriter, to_uint8
        from humanoid_newton.tasks.c6 import BOTTLE, DOOR, HINGE, LEVER
        from rigid_live_cameras import SIZE, VIEWS, LiveCameraProcess
        from policy_client import state44
        args, report, frames, chunks, queries = self.args, self.report, self.frames, self.chunks, self.queries
        task, seen, looks, seed, levels, output, trace = (self.task, self.seen, self.looks, self.seed, self.levels,
                                                         self.output, self.trace)
        stage, send_token, walls = self.stage, self.send_token, self.walls
        self.env, self.policy = env, policy
        robot, scene = env.robot, env.scene
        env.reset(seed, levels)
        walls['reset'] = time.monotonic()
        env._bottle_up_index = None
        env._bottle_up()  # the bottle's up axis at the start, as c6.play_expert takes it before anything moves
        report['randomization'] = env.episode['randomization']
        report['reset_pose'] = reset_pose(env)
        recorder = self.recorder = EpisodeRecorder(output/'episode', task_id=TASK, config_name='policy', seed=seed,
                                                   levels=levels)
        recorder.begin(env)
        bottle_rows = object_bodies(env, BOTTLE)
        bottle_row = self.bottle_row = bottle_rows[0]
        # the bottle's collision boxes only (fixed in its body): object_geometry selects them by body, so the result is
        # run_reward's, without its per-call pass over the scene's 11k boxes
        every = collision_shapes(scene.model)
        keep = [i for i in range(len(every.labels)) if int(every.body[i]) == bottle_row]
        shapes = self.shapes = CollisionShapes(labels=[every.labels[i] for i in keep], body=every.body[keep],
                                               center=every.center[keep], quat_xyzw=every.quat_xyzw[keep],
                                               half=every.half[keep])
        door_rows = object_bodies(env, f'{DOOR}/leaf') + object_bodies(env, f'{DOOR}/handle')
        self.hand_row = scene.body_index('env_0/g1/right_hand_base_link')
        self.door = env._door_frame()
        low_point, report['bottle_low_point'] = bottle_low_point(env, shapes, bottle_row)
        body0 = scene.body_q()
        self.xyz0 = np.asarray(body0[bottle_row][:3], float)
        low0 = low_point(body0[bottle_row])
        open0 = -math.degrees(scene.joint_q(HINGE))
        hands0 = robot.hand_state()
        reset_state = state44(robot.obs['body_q'], hands0['left'], hands0['right'], robot.obs['floating_base_pose'][3:7])
        reset_pelvis = robot.pelvis_pose()[0].copy()
        reset_yaw = robot.yaw()
        report['door_plane'] = dict(origin=self.door[0].round(4).tolist(), corridor_normal=self.door[2].round(4).tolist(),
                                    out_of_bathroom_m=OUT_OF_BATHROOM_M)
        report['reset_frame'] = dict(hands={side: np.round(v, 3).tolist() for side, v in hands0.items()},
                                     door_open_deg=round(open0, 2), bottle_xyz=self.xyz0.round(4).tolist(),
                                     corridor_side_m=round(self.corridor_side(self.xyz0), 3))
        cameras = self.cameras = LiveCameraProcess(output/'live_cameras', dict(
            metadata=scene.metadata(), first=dict(body_q=scene.body_q()), steps_per_frame=args.render_steps))
        walls['cameras'] = time.monotonic()
        writer = self.writer = VideoWriter(output/'policy_cameras.mp4', (SIZE[0]*len(VIEWS), SIZE[1]), FPS//REPLAN)

        # the dataset's frame 0 is this standing reset state (hands HAND_OPEN, SONIC's planner arms): SONIC enters
        # streamed motion with its own current token, held SWITCH_TICKS, as b6_policy_eval.py's switch
        token0 = sonic_token(env)
        report['start_hands'] = {side: np.round(v, 3).tolist() for side, v in robot.hand_state().items()}
        env.stage = 'switch'
        for i in range(SWITCH_TICKS):
            send_token(token0, enter=i < 5)
            env.control_period(1)
        stage('switch', seed_token_absmax=round(float(np.abs(token0).max()), 4),
              pelvis=robot.pelvis_pose()[0].round(3).tolist())
        report['seed_token'] = [round(float(v), 6) for v in np.asarray(token0, float).ravel()]
        walls['switch'] = time.monotonic()

        env.stage = 'policy'
        start_frame = env._frame_index + 1  # policy frame k = episode frame start_frame + k
        report['policy_frame0_episode_frame'] = start_frame
        chunk = dict(start=None, action=None, next=0)
        state = dict(k=-1, floor_at=None, success=False, floor_low=False)
        lift = dict(start=None, frames=0)
        lift_frames = int(round(LIFT_HOLD_S*FPS))
        names = list(robot.names)

        def first(name, k, at=None, **evidence):
            seen.add(name)
            stage(name, at=at, frame=k, **evidence)

        def start_check(obs, dfx):
            body = np.asarray(obs['body_q'], float)
            change = np.degrees(np.abs(body - reset_state[:29]))
            gravity = state44(body, dfx[:6], dfx[6:], obs['floating_base_pose'][3:7])[41:]
            from humanoid_newton.env.robot import wrap_angle
            report['start_check'] = dict(
                note='reset frame = the dataset\'s frame 0; policy frame 0 after the 0.5 s switch hold',
                body_change_max_deg=round(float(change.max()), 3), body_change_joint=names[int(change.argmax())],
                hands_change_max=round(float(np.abs(dfx - reset_state[29:41]).max()), 4),
                gravity_change_max=round(float(np.abs(gravity - reset_state[41:]).max()), 4),
                pelvis_moved_m=round(float(np.linalg.norm(robot.pelvis_pose()[0][:2] - reset_pelvis[:2])), 4),
                yaw_change_deg=round(math.degrees(wrap_angle(robot.yaw() - reset_yaw)), 3),
                hands_frame0=np.round(dfx, 3).tolist())

        def watch_task(k):
            body = scene.body_q()
            pose = body[bottle_row]
            xyz = np.asarray(pose[:3], float)
            low = low_point(pose) - low0
            tilt = math.degrees(math.acos(max(-1., min(1., float(env._bottle_up()[2])))))
            contacts, touched = hands_on(env, bottle_rows)
            held = next((side for side in ('right', 'left') if opposed(contacts[side])), None)
            door_contacts, door_touched = hands_on(env, door_rows)
            open_deg, lever_deg = -math.degrees(scene.joint_q(HINGE)), -math.degrees(scene.joint_q(LEVER))
            side_m = self.corridor_side(xyz)
            on_table, table_evidence = bottle_on_table(env, shapes)
            task['max_open_deg'] = round(max(task['max_open_deg'], open_deg), 1)
            task['max_lever_deg'] = round(max(task['max_lever_deg'], lever_deg), 1)
            task['max_tilt_deg'] = round(max(task['max_tilt_deg'], tilt), 1)
            task['max_corridor_side_m'] = round(side_m if task['max_corridor_side_m'] is None
                                                else max(task['max_corridor_side_m'], side_m), 3)
            if held:
                task['max_low_lift_held_m'] = round(max(task['max_low_lift_held_m'], low), 3)
            if 'hand_touches_bottle' not in seen:
                task['bottle_moved_before_touch_m'] = round(max(task['bottle_moved_before_touch_m'],
                                                                float(np.linalg.norm(xyz - self.xyz0))), 4)
            if 'door_moved' not in seen and abs(open_deg - open0) > DOOR_MOVED_DEG:
                first('door_moved', k, open_deg=round(open_deg, 1))
            if 'hand_touches_door' not in seen and door_touched:
                first('hand_touches_door', k, open_deg=round(open_deg, 1), **door_contacts)
            if 'door_opened' not in seen and open_deg >= DOOR_OPEN_DEG:
                first('door_opened', k, open_deg=round(open_deg, 1))
            if 'hand_touches_bottle' not in seen and touched:
                first('hand_touches_bottle', k, moved_m=task['bottle_moved_before_touch_m'], **contacts)
            if held and low >= LIFT_M:  # held and clear: the window grows from its first frame
                if lift['start'] is None:
                    lift['start'] = (k, scene.sim_time_s, dict(lift_low_m=round(low, 3), tilt_deg=round(tilt, 1),
                                                               hand=held, **contacts[held]))
                lift['frames'] += 1
                if 'bottle_lifted' not in seen and lift['frames'] >= lift_frames:
                    k0, t0, evidence = lift['start']
                    first('bottle_lifted', k0, at=t0, confirmed_frame=k, **evidence)
            else:
                lift.update(start=None, frames=0)
            if 'bottle_knocked_over' not in seen and tilt > KNOCKED_DEG:
                first('bottle_knocked_over', k, tilt_deg=round(tilt, 1), xyz=xyz.round(3).tolist(), held=held)
            if 'bottle_out_of_bathroom' not in seen and side_m >= OUT_OF_BATHROOM_M:
                first('bottle_out_of_bathroom', k, corridor_side_m=round(side_m, 3), held=held, open_deg=round(open_deg, 1))
            if 'bottle_on_table' not in seen and on_table:
                first('bottle_on_table', k, held=held, **table_evidence)
            if 'released' not in seen and on_table and not touched:
                first('released', k, **table_evidence)
            if xyz[2] >= FLOOR_Z_M:  # off the floor again (held, or on a surface): the floor timer restarts
                state['floor_at'], state['floor_low'] = None, False
            elif not state['floor_low']:
                state['floor_at'], state['floor_low'] = scene.sim_time_s, True
                task['floor_landings'] += 1
                if 'bottle_on_floor' not in seen:
                    first('bottle_on_floor', k, z_m=round(float(xyz[2]), 3), tilt_deg=round(tilt, 1))
                else:
                    print(f'NOTICE bottle on the floor again at frame {k} (landing {task["floor_landings"]})', flush=True)

        def query(k):
            images = cameras.render(dict(index=k, body_q=scene.body_q()))
            grey = max(void_share(images[v]) for v in VIEWS)  # on the renderer's own output
            if looks is not None:  # the dataset videos' colour look, as episode_render writes them
                images = {v: to_uint8(looks[v](images[v])) for v in VIEWS}
            images = {v: self.post_image(v, images[v], k) for v in VIEWS}
            writer.write(np.concatenate([images[v] for v in VIEWS], axis=1))
            if grey > GREY_VOID:  # OVRTX drew no splats (too little GPU memory): the rollout is invalid
                report.setdefault('grey_frames', []).append(dict(frame=k, share=round(grey, 2)))
                print(f'NOTICE live frame {k}: {grey:.2f} of a view renderer-background grey (splats missing?)', flush=True)
            past = np.zeros((HISTORY_ROWS, 76), np.float32)
            valid = np.zeros(HISTORY_ROWS, np.float32)
            for row, f in enumerate(range(k-HISTORY_ROWS, k)):
                if f in frames['token'] and f in frames['dfx']:
                    past[row] = np.r_[frames['token'][f], frames['dfx'][f]]
                    valid[row] = 1.
            t0 = time.monotonic()
            meta, out = policy.predict(frame=k, history_frame=k, current=images, history=images,
                                       state=frames['state'][k], past_actions=past, history_valid=valid,
                                       seed=seed*100000+k if args.inference_seed is None else args.inference_seed)
            action = out['action']
            rows = int(meta['execution_steps'])
            hands = action[:rows, 64:76]
            entry = dict(frame=k, sim_time=round(scene.sim_time_s, 3), execution_steps=rows,
                         wall_s=round(time.monotonic()-t0, 3), head_s=meta.get('head_s'), history_rows=int(valid.sum()),
                         token_absmax=round(float(np.abs(action[:rows, :64]).max()), 4),
                         hand_out_of_range=int(((hands < 0) | (hands > 1)).sum()),
                         right_hand_mean=round(float(hands[:, 6:10].mean()), 3),
                         left_hand_mean=round(float(hands[:, 0:4].mean()), 3),
                         pelvis=robot.pelvis_pose()[0].round(3).tolist(), door_deg=task['max_open_deg'],
                         bottle_lift=task['max_low_lift_held_m'], grey=round(grey, 3))
            queries.append(entry)
            trace.write(json.dumps(entry)+'\n')
            chunks.append((k, action[:rows].copy()))
            chunk.update(start=k, action=action[:rows], next=k+max(1, min(REPLAN, rows)))

        def on_frame(frame_state):
            k = frame_state['frame_index'] - start_frame
            if k < 0:
                return
            obs = robot.obs
            dfx = np.r_[frame_state['inspire_state']['left'], frame_state['inspire_state']['right']]
            frames['dfx'][k] = dfx.astype(np.float32)
            frames['state'][k] = state44(obs['body_q'], dfx[:6], dfx[6:], obs['floating_base_pose'][3:7])
            state['k'] = k
            if k == 0:
                start_check(obs, dfx)
            watch_task(k)
            if k == chunk['next']:
                query(k)

        env.on_frame.append(on_frame)
        # No garbage collection during the policy: a full collection holds the GIL long enough to starve the LowState
        # heartbeat (b6_policy_eval.py)
        gc.freeze()
        gc.disable()
        budget_frames = int(round(args.budget_s*FPS))
        while True:
            k = max(state['k'], 0)
            if chunk['action'] is None:  # frame 0 not yet emitted: SONIC's own token
                send_token(token0)
            else:
                row = int(np.clip(k - chunk['start'], 0, len(chunk['action'])-1))
                token, hands = chunk['action'][row, :64], np.clip(chunk['action'][row, 64:76], 0., 1.)
                frames['token'][k] = token.astype(np.float32)
                send_token(token)
                robot.set_hands(left=hands[:6], right=hands[6:])
            try:
                env.control_period(1)
            except EpisodeTimeout as stop:
                report['stop_reason'] = f'timeout: {stop}'
                break
            except ExpertFailure as stop:
                report['stop_reason'] = f'failure: {stop}'
                if 'robot fell' in str(stop):  # TaskEnv._check_period: pelvis tilted over fall_tilt_deg (60)
                    first('robot_fell', state['k'], reason=str(stop))
                break
            if state['floor_at'] is not None and scene.sim_time_s - state['floor_at'] >= args.floor_stop_s:
                report['stop_reason'] = 'bottle on the floor'
                break
            if state['k'] > 0 and state['k'] % FPS == 0 and eval_success(env, shapes):
                state['success'] = True
                stage('success', frame=state['k'], **self.task_summary())
                report['success_time_s'] = round(state['k']/FPS, 2)  # policy seconds
                report['stop_reason'] = 'success'
                break
            if state['k'] >= budget_frames:
                report['stop_reason'] = f'budget: {args.budget_s:g} policy seconds'
                break

    def finish(self):
        """The outputs, also after an error: success, the task's reward, the recorder's result, the trace, arrays,
        policy_result.json and smoke_result.json; the environment and the policy client closed. Returns the report."""
        args, report, walls, env = self.args, self.report, self.walls, self.env
        gc.enable()
        walls['ended'] = time.monotonic()
        if env is not None and env.scene is not None and self.bottle_row is not None:
            try:
                task_success = bool(env.run_reward())  # the task's full check (its predicates: reward)
                reward = env.reward.summary()
                success = eval_success(env, self.shapes)
                task = self.task_summary()
                task_pred = next((p for p in reward.get('predicates') or [] if p.get('name') == 'bottle_on_table'), None)
                if task_pred is not None and bool(task_pred['value']) != bool(task['bottle_on_table']):
                    env.notices.append(f"bottle_on_table: run_reward {task_pred['value']}, this runner's copy "
                                       f"{task['bottle_on_table']} (tasks/c6.py changed?)")
                report.update(success=success, task_success=task_success, reward=reward, score=float(env.get_score()),
                              task=task, sim_time_s=float(env.scene.sim_time_s), timing=env.timing_summary(),
                              notices=list(env.notices))
            except Exception as error:  # still write what was recorded
                report['reward_error'] = f'{type(error).__name__}: {error}'
        if self.recorder is not None:
            self.recorder.finish(dict(success=report.get('success'), stop_reason=report.get('stop_reason'),
                                      policy=args.policy, instruction=args.task_text,
                                      task_config_sha256=self.protocol.get('task_config_sha256'),
                                      notices=report.get('notices', [])))
        if report.get('grey_frames'):
            report['invalid'] = f"splatless policy views at {len(report['grey_frames'])} query frame(s): re-run the seed"
        report['wall_s'] = {k: round(v-walls['started'], 1) for k, v in walls.items()}
        report['queries'] = len(self.queries)
        if self.cameras is not None:
            report['mean_render_s'] = round(float(np.mean(self.cameras.render_seconds or [0.])), 3)
        report['oom_retries'] = getattr(self.policy, 'oom_retries', None)
        self.trace.close()
        view = getattr(getattr(env, 'robot', None), 'view', None)  # before env.close() releases it
        report['actuator_execution_applied'] = sorted(getattr(view, 'gain_factors', None) or {})
        profile = getattr(getattr(env, 'scene', None), 'profile', None) or {}
        report['sonic_motor_gain_scales'] = profile.get('sonic_motor_gain_scales')  # as launched
        for closer in (self.writer.close if self.writer is not None else None,
                       self.cameras.close if self.cameras is not None else None,
                       env.close if env is not None else None,
                       self.policy.close if self.policy is not None else None):
            if closer is not None:
                try:
                    closer()
                except Exception as error:
                    print('close failed:', error, flush=True)
        frames, chunks = self.frames, self.chunks
        if frames['state']:
            order = sorted(frames['state'])  # policy frames (k >= 0)
            np.savez_compressed(self.output/'policy_arrays.npz', frame=np.array(order),
                                state44=np.stack([frames['state'][f] for f in order]),
                                dfx12=np.stack([frames['dfx'][f] for f in order]),
                                token=np.stack([frames['token'].get(f, np.full(64, np.nan)) for f in order]),
                                query_frame=np.array([f for f, _ in chunks]),
                                chunk=np.stack([a for _, a in chunks]) if chunks else np.zeros((0, 16, 76)))
        (self.output/'policy_result.json').write_text(json.dumps(report, indent=1, default=float))
        if 'reward' in report:  # hb smoke's result file
            (self.output/'smoke_result.json').write_text(json.dumps(dict(
                task=TASK, seed=self.seed, levels=' '.join(self.levels), output_dir=str(self.output),
                expert=f"policy {args.policy}: {report.get('stop_reason')}", success=report.get('success'),
                reward=report['reward'], score=report.get('score'), sim_time_s=report.get('sim_time_s'),
                notices=report.get('notices', []), timing=report.get('timing'),
                episode_dir=str(self.output/'episode')), indent=1, default=float))
        print(json.dumps({k: report.get(k) for k in ('success', 'task_success', 'stop_reason', 'sim_time_s', 'queries',
                                                     'task', 'wall_s', 'mean_render_s')}, default=float))
        print('output', self.output)
        return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--policy', required=True, help='<Policy>/<checkpoint> of a deploy.yml')
    p.add_argument('--seed', type=int, default=EVAL_SEEDS[0], help='episode seed (L1 bottle, L3 robot start) and '
                   f'sampling seed base (per query seed*100000 + frame); evaluation seeds {EVAL_SEEDS[0]}-{EVAL_SEEDS[1]-1}')
    p.add_argument('--inference-seed', type=int, help='fixed suite sampling seed, reused on every policy query')
    p.add_argument('--allow-dataset-seed', action='store_true', help='allow one of the 100 dataset seeds (replays a '
                   'training layout); otherwise refused')
    p.add_argument('--dry-run', action='store_true', help='print the resolved protocol and the seed\'s layout (CPU '
                   'only: no policy server, simulation or renderer) and exit')
    p.add_argument('--levels', default=' '.join(C6_LEVELS), help="randomization levels (the dataset's L1 L3)")
    p.add_argument('--task-text', default=C6_INSTRUCTION, help="the policy's instruction (default: the dataset's)")
    p.add_argument('--render-steps', type=int, default=8, help='renderer steps per query frame after the first')
    p.add_argument('--budget-s', type=float, default=BUDGET_S, help='policy seconds before the episode stops')
    p.add_argument('--view-look', choices=('raw', 'lut'), default='lut', help="the policy views' colour look (lut: the "
                   'per-view LUT of the dataset videos); policy_cameras.mp4 shows what the policy saw')
    p.add_argument('--floor-stop-s', type=float, default=FLOOR_STOP_S, help='stop this long after the bottle reaches '
                   'the floor (the timer restarts when it is back above FLOOR_Z_M)')
    p.add_argument('--output', type=Path, help='run directory (new); default results/c6/<time>_policy<seed>')
    args = p.parse_args()
    if args.seed in C6_SEEDS and not args.allow_dataset_seed:
        p.error(f'--seed {args.seed} is the seed of c6 v1 dataset episode {C6_SEEDS.index(args.seed)} (a training '
                f'layout); evaluation seeds: {EVAL_SEEDS[0]}-{EVAL_SEEDS[1] - 1} (--allow-dataset-seed to replay it)')
    levels = tuple(level for level in args.levels.replace(',', ' ').split() if level)
    protocol = dict(name='c6_v1', dataset=C6_DATASET, instruction=C6_INSTRUCTION, task_text=args.task_text,
                    view_look=args.view_look, levels=list(levels), budget_s=args.budget_s, seed_split=seed_split(args.seed),
                    start='reset standing pose (the dataset\'s frame 0: hands HAND_OPEN, SONIC planner arms), then '
                          f'{SWITCH_TICKS*0.02:g} s of streamed motion on SONIC\'s own token',
                    success_rule=SUCCESS_RULE, known_differences=list(KNOWN_DIFFERENCES))
    deviations = {}
    if args.task_text != C6_INSTRUCTION:
        deviations['task_text'] = args.task_text
    if args.view_look != 'lut':
        deviations['view_look'] = args.view_look
    if sorted(part for level in levels for part in level.split('+')) != list(C6_LEVELS):
        deviations['levels'] = list(levels)
    if os.environ.get('HB_VIEW_LOOK'):
        deviations['HB_VIEW_LOOK'] = os.environ['HB_VIEW_LOOK']
    if args.seed in C6_SEEDS:
        deviations['seed'] = f'{args.seed}: {seed_split(args.seed)}'
    elif not EVAL_SEEDS[0] <= args.seed < EVAL_SEEDS[1]:
        print(f'NOTICE seed {args.seed} is outside the evaluation range {EVAL_SEEDS[0]}-{EVAL_SEEDS[1] - 1}', flush=True)
    protocol['deviations'] = deviations
    for k, v in deviations.items():
        print(f'NOTICE c6 protocol with {k} = {v!r}: ' + ('a training layout, not an unseen evaluation layout'
                                                         if k == 'seed' else 'not the training episodes\' condition'),
              flush=True)
    output = (args.output or REPO/'results/c6'/f'{datetime.now():%Y%m%d_%H%M%S}_policy{args.seed}').resolve()
    # PolicyClient uses a short socket path when the output directory is long.
    if args.dry_run:
        dry_run(args, levels, dict(protocol, output=str(output)))
        return
    import importlib
    for module in ('av', 'gear_sonic.utils.teleop.zmq.zmq_planner_sender', 'humanoid_newton.collect.recorder',
                   'humanoid_newton.env.registry', 'humanoid_newton.env.task_env', 'humanoid_newton.expert.grasp',
                   'humanoid_newton.expert.reach', 'humanoid_newton.rendering.episode_render', 'humanoid_newton.tasks.c6',
                   'rigid_live_cameras'):
        importlib.import_module(module)  # every module the run uses, before its directory exists
    from policy_client import PolicyClient
    looks, protocol['view_look_record'] = view_looks(args.view_look)
    run = Run(args, levels, protocol, output, looks)
    report = run.report
    try:
        run.policy = PolicyClient(output, policy=args.policy, task=args.task_text)  # loads before SONIC starts
        check_policy(run.policy, report)
        run.walls['policy_loaded'] = time.monotonic()
        # Import codecs and collect old cycles before the simulation starts its state heartbeat.
        gc.collect()
        run.env = setup_env(protocol, output, run.configure)
        run.walls['setup'] = time.monotonic()
        run.play(run.env, run.policy)
    except BaseException as error:
        report['error'] = f'{type(error).__name__}: {error}'
        report['stop_reason'] = f"error: {report['error']}"
        raise
    finally:
        run.finish()


if __name__ == '__main__':
    main()
