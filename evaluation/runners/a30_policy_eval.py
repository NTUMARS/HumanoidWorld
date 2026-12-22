"""Closed-loop test of a policy on task a30 (walk round the shoe cabinet, put the held umbrella into the stand tip first
and let go; 079 home entrance), and the replay of an episode of the simulated expert dataset (c13, recipe v4a) on the
same environment. The evaluation interface's simulation side for a30, built as b1_policy_eval.py: a registered policy
(evaluation/policy/<Policy>/deploy.yml, served by evaluation/serve_policy.py, or the shared server of
evaluation/eval_queue.py through HB_POLICY_SERVER_DIR) drives the G1 + INSPIRE in the task's own environment.

Episode (`tasks/a30.py`, `configs/tasks/a30.yaml`, the dataset's recipe v4a): `reset(seed, L1 L3)` places the robot
(L3: +-0.15 m, +-15 deg about (5.86, -1.07), yaw -73 deg) and the stand (L1: x +-10 cm, y 0..-10 cm about (6.86,
-2.613)), settles the robot in the dataset's start posture, puts the umbrella into the right fist and closes it (the
dataset's frame 0 starts there). SONIC enters streamed motion with its own current token (g1_debug) for 0.5 s, then
the policy starts at its frame 0 (30 fps, the dataset's rate):

- at a query frame (every REPLAN frames, earlier when the chunk is shorter) physics pauses, the head and chest views
  render (rigid_live_cameras.py: 640 x 480, the project's splat profile, with the task's camera look: a30.yaml
  `camera_look: auto_exposure`, as the dataset's offline renders; its time constant runs on the rendered frames'
  spacing) and the policy gets them with state44 (body 29, measured INSPIRE openings 6 + 6, projected gravity) and the
  executed rows before the frame (token, measured openings); the request's sampling seed is S * 100000 + frame, S = --inference-seed (the fixed suite's, as A3/A7) or the seed;
- each 20 ms SONIC tick takes its frame's chunk row (ZMQ protocol v4): token 64, and the row's INSPIRE openings
  (columns 64-75) as the hand command (RobotManager.set_hands).

Start state (--start-dataset, or $A30_START_DATASET: the start table evaluation/task_suites/a30/starts.json, or a
dataset folder of the trimmed training release): after reset and the switch, the
robot's 29 joints, pelvis height and tilt and the umbrella in the fist are placed at the frame 0 of a training episode
(episode = seed modulo the episodes; the trimmed data's last ready frame before the expert moves), carried onto this
seed's randomized robot start, and held 10 ticks with that episode's start token and hand commands, so the policy starts
from a state of its training data whatever reset's settle left (the c13 collection started recording after a fixed
2.3 s settle, the robot and the umbrella not yet still). The stand keeps the seed's placement. Unset: reset's own start.

Success (judged at every frame, ends the episode): the task's run_reward (umbrella tip inside the stand's bore below
its rim, umbrella tilt <= 15 deg, stand upright, standing) AND the umbrella let go: the right hand's four fingers
measured open (mean opening >= RELEASE_OPEN, the dataset's episodes end at 0.8-1.0; the held fist reads about 0.25).
Other stops: the budget (--budget-s, 30 policy seconds, about 3 x the dataset's 10.1-11.4 s), 2 s after the umbrella
is dropped (tilted beyond DROP_TILT_DEG while not in the stand: lying), the robot
falling. Stage events, each at its first frame: walk_started (pelvis 0.2 m from its start), at_stand (pelvis within
AT_STAND_M of the stand), umbrella_raised (tip above the stand's rim + 5 cm), tip_over_mouth (tip within the bore
radius + 2 cm of the stand's axis, below the rim + 15 cm), umbrella_in_stand, released, success; umbrella_dropped and
robot_fell when they happen.

Outputs (as b1_policy_eval.py): policy_result.json (written last: eval_queue.py's completion mark), episode/ (the
recorder's states.jsonl, frames.jsonl, metadata.json, result.json), policy_cameras.mp4 (the query frames, head |
chest), policy_trace.jsonl (per query), policy_arrays.npz, policy_server.log / .json. A rollout whose policy views have
grey (splatless) frames is marked invalid (re-run the same seed).

    PYTHONPATH=src:whole_body_controller:whole_body_controller/external_dependencies/unitree_sdk2_python:evaluation/runners:evaluation \\
      .venv_sim/bin/python evaluation/runners/a30_policy_eval.py --policy ACT/<checkpoint> --seed 230000 \\
        --output data/eval/a30/ACT/<checkpoint>/plain/s230000

Many rollouts: evaluation/eval_queue.py with --runner 'evaluation/runners/a30_policy_eval.py --policy {policy} --seed {seed}
--task-text {task} --output {output}' (plain seeds 230000-230049; with a30_gen_eval.py also the generalization seeds
240000-240299, docs/a30_evaluation.md).

Dataset replay (--replay-episode E --dataset <c13 LeRobot root, untrimmed>): the episode's own seed, so the same start
(reset is deterministic in the seed: the robot, the stand, the umbrella in the fist); the robot's whole body and the
umbrella are then placed at the episode's recorded first frame and held 10 ticks (b1_policy_eval.py; reset's own
settle ends about 2 cm away), then each tick the episode's
30 Hz row token and hand opening of the next frame (the dataset's row k is what SONIC executed up to frame k, so the
ticks after frame k take row k + 1; --replay-lead 0 replays as a policy executes row k, about 33 ms later; on c13
episode 0, lead 1 reproduced the success at 9.6 s with the pelvis 1.6 cm and the umbrella 2.0 cm from the
recording on average, lead 0 drifted to 2.8 / 7.4 cm and dropped the umbrella beside the stand), with
the same stop rules and outputs, plus the deviation from the episode's recorded simulation states (replay_comparison).
--hand-column command|measured picks the hand openings replayed (teleop.inspire_*_hand_cmd, the g1_sonic_cmd
contract; or observation.inspire_*_hand_state, the dataset's action.wbc hand slots).
"""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import time

import numpy as np

if __package__:
    from .rigid_live_cameras import GREY_VOID, flat_background_fraction as grey_share
else:
    from rigid_live_cameras import GREY_VOID, flat_background_fraction as grey_share

FPS = 30
REPLAN = 12          # rows between queries (b1/b6_policy_eval.py: the real client's 2.5 Hz)
HISTORY_ROWS = 40    # the interface's past_actions rows
SWITCH_TICKS = 25    # 0.5 s of the switch token before the first action
REPLAY_HOLD_TICKS = 10  # replay: kinematic hold at the recorded first frame (b1_policy_eval.py)
BUDGET_S = 30.       # policy seconds (about 3 x the c13 dataset's 10.1-11.4 s episodes)
RELEASE_OPEN = .6    # released: mean measured opening of the right pinky..index (held fist about 0.25; data ends >= 0.8)
DROP_TILT_DEG, DROP_STOP_S = 60., 2.  # umbrella_dropped: outside the stand and lying (the carried tip runs 0.1-0.2 m above the floor)
WALK_M, AT_STAND_M = .2, .8
RAISE_CLEAR_M, MOUTH_MARGIN_M, MOUTH_ABOVE_M = .05, .02, .15
SUCCESS_RULE = ('tasks/a30.py run_reward (umbrella tip in the stand bore below the rim, umbrella tilt <= '
                'success.umbrella_tilt_max_deg, stand upright, standing) and the umbrella let go (right pinky..index '
                f'measured opening mean >= {RELEASE_OPEN}); judged at every frame')


def parquet_columns(path, names):
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=list(names))
    out = {}
    for n in names:
        col = t[n].combine_chunks()
        if hasattr(col.type, 'list_size'):
            out[n] = col.flatten().to_numpy(zero_copy_only=False).reshape(t.num_rows, col.type.list_size).astype(np.float64)
        elif hasattr(col.type, 'value_type'):  # variable-size lists (a re-written parquet)
            out[n] = np.asarray(col.to_pylist(), np.float64)
        else:
            out[n] = col.to_numpy(zero_copy_only=False)
    return out


def load_replay(args):
    """A dataset episode: its seed and randomization, its 30 Hz rows (token, hand openings) and its recorded simulation
    states (pelvis, umbrella)."""
    root, ep = Path(args.dataset), args.replay_episode
    meta = {json.loads(l)['episode_index']: json.loads(l) for l in (root/'meta/sim_episodes.jsonl').open()}[ep]
    hands = (['teleop.inspire_left_hand_cmd', 'teleop.inspire_right_hand_cmd'] if args.hand_column == 'command' else
             ['observation.inspire_left_hand_state', 'observation.inspire_right_hand_state'])
    rows = parquet_columns(root/f'data/chunk-000/episode_{ep:06d}.parquet',
                           ['action.motion_token', 'observation.state', *hands])
    sim = parquet_columns(root/f'sim/chunk-000/episode_{ep:06d}.parquet',
                          ['sim.base_pose_world', 'sim.object_pose.objects/umbrella', 'sim.success'])
    return dict(seed=int(meta['seed']), meta=meta, token30=rows['action.motion_token'].astype(np.float32),
                hands=np.c_[rows[hands[0]], rows[hands[1]]].astype(np.float32), body_q=rows['observation.state'][:, :29],
                sim=dict(base=sim['sim.base_pose_world'], umbrella=sim['sim.object_pose.objects/umbrella'],
                         success=sim['sim.success']))


def load_start(root, episode):
    """The start state of a training episode (its frame 0: the trimmed data's last ready frame before the expert
    moves): pelvis pose, 29 body joints, umbrella pose, token, hand commands, and the episode's randomized robot
    start (to carry the state onto another start). root is the start table (evaluation/task_suites/a30/starts.json,
    these values for the 150 episodes) or a dataset folder in the training release's layout."""
    root = Path(root)
    if root.is_file():
        table = json.loads(root.read_text())
        rows = table['episodes']
        s = rows[int(episode) % len(rows)]
        types = table.get('dtypes', {})
        arr = lambda k: np.asarray(s[k], types.get(k, 'float64'))
        return dict(root=str(root), episode=s['episode'], seed=s['seed'], base=arr('base'), umbrella=arr('umbrella'),
                    body_q=arr('body_q'), token=arr('token'), hands=arr('hands'), start_xy=arr('start_xy'),
                    start_yaw_deg=float(s['start_yaw_deg']))
    n = sum(1 for _ in (root/'meta/sim_episodes.jsonl').open())
    episode = int(episode) % n
    ns = argparse.Namespace(dataset=root, replay_episode=episode, hand_column='command')
    ep = load_replay(ns)
    start = ep['meta']['randomization']['robot_start']
    return dict(root=str(root), episode=episode, seed=ep['seed'], base=np.asarray(ep['sim']['base'][0], float),
                umbrella=np.asarray(ep['sim']['umbrella'][0], float), body_q=np.asarray(ep['body_q'][0], float),
                token=ep['token30'][0], hands=np.clip(ep['hands'][0], 0., 1.),
                start_xy=np.asarray(start['position_xy_m'], float), start_yaw_deg=float(start['yaw_deg']))


def carry_pose(position, quat_wxyz, from_xy, from_yaw_deg, to_xy, to_yaw_deg):
    """A world pose moved with the robot start: rotated about z by the yaw change about the old start, translated to
    the new start (z unchanged)."""
    d = math.radians(to_yaw_deg - from_yaw_deg)
    c, s = math.cos(d), math.sin(d)
    xy = np.array([[c, -s], [s, c]]) @ (np.asarray(position[:2], float) - from_xy) + to_xy
    w, x, y, z = quat_wxyz
    qw, qz = math.cos(d/2), math.sin(d/2)  # q_z(d) * q
    rotated = np.array([qw*w - qz*z, qw*x - qz*y, qw*y + qz*x, qw*z + qz*w])
    return np.r_[xy, position[2]], rotated/np.linalg.norm(rotated)


def replay_comparison(track, ep):
    """Deviation of the replay from the episode's recorded simulation states, frame by frame."""
    sim = ep['sim']
    n = min(len(track), len(sim['base']))
    if not n:
        return None
    base = np.array([t['base'] for t in track[:n]]); q = np.array([t['body_q'] for t in track[:n]])
    umb = np.array([t['umbrella'] for t in track[:n]])

    def stats(x):
        return dict(mean=round(float(np.mean(x)), 4), max=round(float(np.max(x)), 4), end=round(float(x[-1]), 4))
    return dict(frames=n, recorded_frames=len(sim['base']),
                base_xy_err_m=stats(np.linalg.norm(base[:, :2] - sim['base'][:n, :2], axis=1)),
                body_q_err_rad=stats(np.abs(q - ep['body_q'][:n]).max(1)),
                umbrella_err_m=stats(np.linalg.norm(umb - sim['umbrella'][:n, :3], axis=1)))


class Run:
    """One a30 episode and its outputs in ``output``; ``replay``: a loaded dataset episode instead of a policy."""
    use_dataset_start = True  # a30_gen_eval.py turns it off for D (the initial arm posture is the condition)

    def __init__(self, args, output, replay=None):
        self.args, self.output, self.replay = args, Path(output), replay
        self.output.mkdir(parents=True)
        self.seed = replay['seed'] if replay is not None else args.seed
        self.inference_seed = args.inference_seed if args.inference_seed is not None else self.seed
        self.levels = ['L1', 'L3']  # the c13 dataset's randomization (a30_gen_eval.py may narrow a level's range)
        self.report = dict(task='a30', mode='replay' if replay is not None else 'policy', policy=args.policy,
                           seed=self.seed, inference_seed=self.inference_seed, levels=self.levels,
                           task_text=args.task_text, replan=REPLAN,
                           render_steps=args.render_steps, budget_s=args.budget_s, stages=[],
                           success_rule=SUCCESS_RULE)
        if replay is not None:
            self.report.update(replay_episode=args.replay_episode, dataset=str(args.dataset),
                               hand_column=args.hand_column, replay_lead=args.replay_lead, randomization_dataset=replay['meta']['randomization'])
        self.trace = (self.output/'policy_trace.jsonl').open('x')
        self.frames = dict(state={}, dfx={}, token={})
        self.chunks, self.queries, self.track = [], [], []
        self.env = self.policy = self.recorder = self.cameras = self.writer = None
        self.walls = dict(started=time.monotonic())
        self.seen, self.sent, self.token0 = set(), 0, None
        self.state = dict(k=-1, stop=None, drop_at=None, success_frame=None)
        self.task = dict(max_tip_z_m=0., min_tip_off_m=9., min_right_open=1., max_right_open=0.)

    # hooks (a30_gen_eval.py overrides them for the generalization suite) --------------------------------------------

    def configure(self, env):
        """The loaded task before its scene builds (its ``config`` may still change)."""

    def post_image(self, view, image, k):
        """A rendered policy view (uint8 HxWx3) before the policy and the video get it."""
        return image

    def camera_init(self):
        """Keyword arguments of the live renderer's LiveCameras (the task's camera look on both views)."""
        return dict(colour_look_views=('ego_view', 'chest'), colour_look_dt_s=REPLAN/FPS)

    # helpers --------------------------------------------------------------------------------------------------------

    def stage(self, name, k, **evidence):
        if name in self.seen:
            return
        self.seen.add(name)
        entry = dict(name=name, frame=int(k), t=round(k/FPS, 3), **evidence)
        self.report['stages'].append(entry)
        print(json.dumps(entry, default=float), flush=True)

    def send_token(self, token, enter=False):
        """SONIC's next tick takes ``token`` (ZMQ protocol v4); ``enter`` also sends the command entering streamed
        motion (b6_policy_eval.py)."""
        from gear_sonic.utils.teleop.zmq.zmq_planner_sender import build_command_message, pack_pose_message
        robot = self.env.robot
        packet = pack_pose_message(dict(token_state=np.asarray(token, np.float32).reshape(1, -1),
                                        frame_index=np.array([self.sent], np.int64)), topic='pose', version=4)
        self.sent += 1
        if enter:
            robot._send(build_command_message(start=True, stop=False, planner=False))
        with robot.lock:
            robot._packet, robot._packet_new = packet, True

    def sonic_token(self, timeout_s=10.):
        env, deadline = self.env, time.monotonic() + timeout_s
        while True:
            message = env.robot.latest_debug()
            if message is not None and np.asarray(message.get('token_state', [])).size == 64:
                return np.asarray(message['token_state'], np.float32).ravel()
            if time.monotonic() > deadline:
                raise RuntimeError('SONIC published no 64-d token_state on g1_debug')
            env.control_period(1)

    def released(self):
        right = np.asarray(self.env.robot.hand_state()['right'], float)
        return float(right[:4].mean())

    # episode --------------------------------------------------------------------------------------------------------

    def setup(self):
        from humanoid_newton.env.registry import load_task
        env = self.env = load_task('a30', dict(name='policy', output_dir=str(self.output), frame_fps=FPS))
        env.config['episode']['max_duration_s'] = self.args.budget_s + 15.  # the start (about 3 s) runs before frame 0
        self.configure(env)
        if self.replay is None:
            from policy_client import PolicyClient
            self.policy = PolicyClient(self.output, policy=self.args.policy, task=self.args.task_text)  # before SONIC
            self.report['policy_server'] = self.policy.report
            self.walls['policy'] = time.monotonic()
            # Load the camera and video backends before SONIC starts its state heartbeat.
            import av  # noqa: F401
            import rigid_live_cameras  # noqa: F401
            import humanoid_newton.rendering.episode_render  # noqa: F401
            self.dataset_start()  # cache the selected Parquet row before the controller starts
            gc.collect()
        env.setup()
        self.walls['setup'] = time.monotonic()
        env.reset(self.seed, self.levels)
        self.walls['reset'] = time.monotonic()
        self.report['randomization'] = env.episode['randomization']['values']
        self.report['start_umbrella'] = env.episode.get('start_umbrella')

    def start(self):
        """Up to the policy's (the replay's) frame 0: SONIC in streamed motion with the start token. The robot, the
        stand and the umbrella in the fist are as reset left them, which is the dataset's frame 0 (a30.reset)."""
        env, scene = self.env, self.env.scene
        if self.replay is None:
            from rigid_live_cameras import SIZE, VIEWS, LiveCameraProcess
            from humanoid_newton.rendering.episode_render import VideoWriter
            self.cameras = LiveCameraProcess(self.output/'live_cameras', dict(
                metadata=scene.metadata(), first=dict(body_q=scene.body_q()), steps_per_frame=self.args.render_steps,
                **self.camera_init()))
            self.writer = VideoWriter(self.output/'policy_cameras.mp4', (SIZE[0]*len(VIEWS), SIZE[1]), FPS//REPLAN)
            self.walls['cameras'] = time.monotonic()
            token0 = self.token0 = self.sonic_token()
            start = self.dataset_start()
            if start is not None:  # the training episode's start token and hand commands
                token0 = self.token0 = np.asarray(start['token'], np.float32)
                env.robot.set_hands(left=start['hands'][:6], right=start['hands'][6:])
        else:
            token0 = self.replay['token30'][0]
        for i in range(SWITCH_TICKS):
            self.send_token(token0, enter=i < 5)
            env.control_period(1)
        if self.replay is not None and self.args.place_first_frame:
            ep = self.replay
            self.place_state(ep['sim']['base'][0], ep['sim']['umbrella'][0], ep['body_q'][0], ep['token30'][0])
        elif self.replay is None and start is not None:
            self.place_dataset_start(start)
        self.walls['switch'] = time.monotonic()

    def dataset_start(self):
        """Closed loop: the training episode whose frame 0 starts this rollout (--start-dataset, episode = seed modulo
        the episodes, or --start-episode), or None (reset's own start)."""
        if not (self.args.start_dataset and self.use_dataset_start):
            return None
        if getattr(self, '_start', None) is None:
            episode = self.args.start_episode if self.args.start_episode is not None else self.seed
            self._start = load_start(self.args.start_dataset, episode)
        return self._start

    def place_dataset_start(self, start):
        """The training episode's frame 0 (body joints, pelvis height and tilt, the umbrella in the fist) carried onto
        this seed's robot start (its randomized position and heading); the stand keeps this seed's placement."""
        rs = self.env.episode['randomization']['robot_start']
        to_xy, to_yaw = np.asarray(rs['position_xy_m'], float), float(rs['yaw_deg'])
        base = carry_pose(start['base'][:3], start['base'][3:7], start['start_xy'], start['start_yaw_deg'], to_xy, to_yaw)
        umb = carry_pose(start['umbrella'][:3], start['umbrella'][3:7], start['start_xy'], start['start_yaw_deg'],
                         to_xy, to_yaw)
        self.place_state(np.r_[base[0], base[1]], np.r_[umb[0], umb[1]], start['body_q'], start['token'])
        self.report['dataset_start'] = dict(dataset=start['root'], episode=start['episode'], episode_seed=start['seed'],
                                            robot_start_xy=to_xy.round(4).tolist(), robot_start_yaw_deg=round(to_yaw, 3),
                                            **self.report.pop('first_frame_placement'))

    def place_state(self, base, umbrella, body_q, token):
        """The robot's whole body (pelvis pose, 29 joints, velocities zero) and the umbrella at a recorded state,
        written back after each of REPLAY_HOLD_TICKS ticks so SONIC's history holds it (b1_policy_eval.py's kinematic
        hold; the umbrella moves with the fist)."""
        env, robot, scene = self.env, self.env.robot, self.env.scene
        base, umbrella = np.asarray(base, float), np.asarray(umbrella, float)
        q = scene.host('joint_q').copy()
        for j, name in enumerate(robot.names):
            q[scene.joint_q_index('g1/' + name)] = body_q[j]
        scene.write_joint_state(q)
        poses = {'g1/pelvis': (base[:3], base[3:7]), env._umbrella_label(): (umbrella[:3], umbrella[3:7])}
        scene.set_free_body_poses(poses)
        placed = scene.host('joint_q').copy()
        for _ in range(REPLAY_HOLD_TICKS):
            self.send_token(token)
            env.control_period(1)
            scene.write_joint_state(placed)
            robot.obs = robot.view.prepare_obs()
        self.report['first_frame_placement'] = dict(pelvis=base.round(4).tolist(), umbrella=umbrella.round(4).tolist(),
                                                    hold_ticks=REPLAY_HOLD_TICKS)

    def watch(self, k):
        """Stage events and stop conditions of policy frame k (the measured state)."""
        env, state, task = self.env, self.state, self.task
        su = env.config['success']
        tip, axis = env.umbrella_tip_axis()
        sp, _ = env.stand_pose()
        tilt = env._tilt(axis)
        off = float(np.linalg.norm(tip[:2] - sp[:2]))
        rim = float(sp[2] + su['stand_height_m'])
        pelvis = env.robot.pelvis_pose()[0]
        opening = self.released()
        task['max_tip_z_m'] = max(task['max_tip_z_m'], round(float(tip[2]), 4))
        task['min_tip_off_m'] = min(task['min_tip_off_m'], round(off, 4))
        task['min_right_open'] = min(task['min_right_open'], round(opening, 3))
        task['max_right_open'] = max(task['max_right_open'], round(opening, 3))
        if np.linalg.norm(pelvis[:2] - self.pelvis0[:2]) >= WALK_M:
            self.stage('walk_started', k)
        if np.linalg.norm(pelvis[:2] - sp[:2]) <= AT_STAND_M:
            self.stage('at_stand', k, pelvis_xy=pelvis[:2].round(3).tolist())
        if tip[2] >= rim + RAISE_CLEAR_M:
            self.stage('umbrella_raised', k, tip_z_m=round(float(tip[2]), 3))
        if off <= su['stand_inner_radius_m'] + MOUTH_MARGIN_M and tip[2] <= rim + MOUTH_ABOVE_M:
            self.stage('tip_over_mouth', k, tip_off_m=round(off, 3))
        inside = off < su['stand_inner_radius_m'] and tip[2] < rim
        if inside:
            self.stage('umbrella_in_stand', k, tip_off_m=round(off, 3), tip_z_m=round(float(tip[2]), 3))
        if inside and opening >= RELEASE_OPEN:
            self.stage('released', k, right_open=round(opening, 3))
        if not inside and tilt > DROP_TILT_DEG and k > 0:
            if state['drop_at'] is None:
                state['drop_at'] = k
                self.stage('umbrella_dropped', k, tip_z_m=round(float(tip[2]), 3), tilt_deg=round(tilt, 1))
            if k - state['drop_at'] >= int(DROP_STOP_S*FPS):
                state['stop'] = 'umbrella dropped'
        else:
            state['drop_at'] = None  # the stop needs DROP_STOP_S lying without a break (the event stays recorded)
        if k > 0 and opening >= RELEASE_OPEN and env.run_reward():
            state['success_frame'] = k
            self.stage('success', k)
            state['stop'] = 'success'

    def query(self, k, chunk):
        from rigid_live_cameras import VIEWS
        images = self.cameras.render(dict(index=k, body_q=self.env.scene.body_q()), timeout_s=900. if k == 0 else 300.)
        grey = max(grey_share(images[v]) for v in VIEWS)  # on the rendered views, before any image condition
        images = {v: self.post_image(v, images[v], k) for v in VIEWS}
        self.writer.write(np.concatenate([images[v] for v in VIEWS], axis=1))
        if grey > GREY_VOID:
            self.report.setdefault('grey_frames', []).append(dict(frame=k, share=round(grey, 2)))
        past = np.zeros((HISTORY_ROWS, 76), np.float32)
        valid = np.zeros(HISTORY_ROWS, np.float32)
        for row, f in enumerate(range(k - HISTORY_ROWS, k)):
            if f in self.frames['token'] and f in self.frames['dfx']:
                past[row], valid[row] = np.r_[self.frames['token'][f], self.frames['dfx'][f]], 1.
        t0 = time.monotonic()
        meta, out = self.policy.predict(frame=k, history_frame=k, current=images, history=images,
                                        state=self.frames['state'][k], past_actions=past, history_valid=valid,
                                        seed=self.inference_seed*100000 + k)
        action = np.asarray(out['action'], np.float32)
        rows = int(meta['execution_steps'])
        entry = dict(frame=k, execution_steps=rows, wall_s=round(time.monotonic() - t0, 3), head_s=meta.get('head_s'),
                     history_rows=int(valid.sum()), grey=round(grey, 3),
                     pelvis=self.env.robot.pelvis_pose()[0].round(3).tolist())
        self.queries.append(entry)
        self.trace.write(json.dumps(entry, default=float) + '\n')
        self.chunks.append((k, action[:rows].copy()))
        chunk.update(start=k, action=action[:rows], next=k + max(1, min(REPLAN, rows)),
                     poly=self.execution.query(meta, out), t0=self.env.scene.sim_time_s)

    def play(self):
        from humanoid_newton.collect.recorder import EpisodeRecorder
        from humanoid_newton.env.task_env import EpisodeTimeout, ExpertFailure
        from policy_client import state44
        import control_rate  # evaluation/control_rate.py (evaluation/ is on sys.path with policy_client)
        env, robot, state, replay = self.env, self.env.robot, self.state, self.replay
        self.recorder = EpisodeRecorder(self.output/'episode', task_id='a30', config_name=self.report['mode'],
                                        seed=self.seed, levels=self.levels)
        self.recorder.begin(env)
        self.pelvis0 = np.asarray(robot.pelvis_pose()[0], float)
        self.start()
        env.stage = self.report['mode']
        start_frame = env._frame_index + 1
        chunk = dict(start=None, action=None, next=0, poly=None, t0=None)
        self.execution = control_rate.Execution(FPS)  # control-rate execution (evaluation/control_rate.py)
        self.report['execution'] = self.execution.record

        def on_frame(frame_state):
            k = frame_state['frame_index'] - start_frame
            if k < 0 or state['stop']:
                return
            obs = robot.obs
            dfx = np.r_[frame_state['inspire_state']['left'], frame_state['inspire_state']['right']].astype(np.float32)
            self.frames['dfx'][k] = dfx
            self.frames['state'][k] = state44(obs['body_q'], dfx[:6], dfx[6:], obs['floating_base_pose'][3:7])
            state['k'] = k
            if replay is not None:
                position, quat = env.scene.body_pose('g1/pelvis')
                self.track.append(dict(base=[*map(float, position), *map(float, quat)],
                                       body_q=np.asarray(obs['body_q'], float)[:29].tolist(),
                                       umbrella=env.scene.body_pose(env._umbrella_label())[0].tolist()))
            self.watch(k)
            if state['stop']:
                return
            if replay is not None and k >= len(replay['token30']) + int(2*FPS):
                state['stop'] = 'replay ended'  # 2 s after the recorded episode's last row
                return
            if k >= int(round(self.args.budget_s*FPS)) - 1:
                state['stop'] = 'budget'
                return
            if replay is None and k == chunk['next']:
                self.query(k, chunk)

        env.on_frame.append(on_frame)
        gc.freeze()
        gc.disable()  # a full collection can starve SONIC's LowState heartbeat (b6_policy_eval.py)
        while not state['stop']:
            k = max(state['k'], 0)
            sent = None  # FLASH: the polynomial's token at this control period (the history keeps the 30 Hz row)
            if replay is not None:
                rows, j = len(replay['token30']), min(k + self.args.replay_lead, len(replay['token30']) - 1)
                token, hands = replay['token30'][j], np.clip(replay['hands'][j], 0., 1.)
            elif chunk['action'] is None:  # frame 0 not emitted yet: the switch token, hands as they are
                token, hands = self.token0, None
            else:
                row = int(np.clip(k - chunk['start'], 0, len(chunk['action']) - 1))
                token, hands = chunk['action'][row, :64], np.clip(chunk['action'][row, 64:76], 0., 1.)
                value = self.execution.period(chunk['poly'], env.scene.sim_time_s - chunk['t0'])
                if value is not None:  # FLASH: the polynomial at this 20 ms control period
                    sent, hands = value[:64].astype(np.float32), np.clip(value[64:76], 0., 1.)
            if state['k'] >= 0:
                self.frames['token'][k] = np.asarray(token, np.float32)
            self.send_token(token if sent is None else sent)
            if hands is not None:
                robot.set_hands(left=hands[:6], right=hands[6:])
            try:
                env.control_period(1)
            except EpisodeTimeout as stop:
                state['stop'] = f'timeout: {stop}'
            except ExpertFailure as stop:
                state['stop'] = f'failure: {stop}'
                if 'robot fell' in str(stop):
                    self.stage('robot_fell', state['k'], reason=str(stop))
        self.report['stop_reason'] = state['stop']
        env.on_frame.remove(on_frame)

    def finish(self):
        """policy_result.json (last: the queue's completion mark) and the other outputs, also after an error."""
        report, walls, env = self.report, self.walls, self.env
        gc.enable()
        walls['ended'] = time.monotonic()
        if env is not None and env.scene is not None:
            try:
                reward = bool(env.run_reward())
                opening = self.released()
                success = self.state['success_frame'] is not None
                report.update(success=success, task_success=success, reward_final=reward,
                              right_open_final=round(opening, 3), reward=env.reward.summary(),
                              score=float(env.get_score()),
                              success_time_s=(round(self.state['success_frame']/FPS, 3)
                                              if self.state['success_frame'] is not None else None),
                              episode_s=round(max(self.state['k'], 0)/FPS, 3), sim_time_s=float(env.scene.sim_time_s),
                              task=dict(self.task, **{k: (round(v, 4) if isinstance(v, float) else v)
                                                      for k, v in env.task_state().items()}),
                              timing=env.timing_summary(), notices=list(env.notices))
            except Exception as error:  # still write what was recorded
                report['reward_error'] = f'{type(error).__name__}: {error}'
            if self.recorder is not None:
                self.recorder.finish(dict(success=report.get('success'), stop_reason=report.get('stop_reason'),
                                          notices=report.get('notices', [])))
        if self.replay is not None:
            report['replay_comparison'] = replay_comparison(self.track, self.replay)
            report['dataset_success'] = bool(np.asarray(self.replay['sim']['success']).any())
        if report.get('grey_frames'):
            report['invalid'] = f"grey policy views at {len(report['grey_frames'])} query frame(s): re-run the seed"
        report['wall_s'] = {k: round(v - walls['started'], 1) for k, v in walls.items()}
        report['queries'] = len(self.queries)
        if self.cameras is not None:
            report['mean_render_s'] = round(float(np.mean(self.cameras.render_seconds or [0.])), 3)
        self.trace.close()
        for closer in (self.writer.close if self.writer is not None else None,
                       self.cameras.close if self.cameras is not None else None,
                       env.close if env is not None else None,
                       self.policy.close if self.policy is not None else None):
            if closer is not None:
                try:
                    closer()
                except Exception as error:  # noqa: BLE001
                    print('close failed:', error, flush=True)
        frames, chunks = self.frames, self.chunks
        if frames['state']:
            order = sorted(frames['state'])
            np.savez_compressed(self.output/'policy_arrays.npz', frame=np.array(order),
                                state44=np.stack([frames['state'][f] for f in order]),
                                dfx12=np.stack([frames['dfx'][f] for f in order]),
                                token=np.stack([frames['token'].get(f, np.full(64, np.nan, np.float32)) for f in order]),
                                query_frame=np.array([f for f, _ in chunks]),
                                chunk=np.stack([a for _, a in chunks]) if chunks else np.zeros((0, 16, 76)))
        (self.output/'policy_result.json').write_text(json.dumps(report, indent=1, default=float))
        print(json.dumps({k: report.get(k) for k in ('success', 'success_time_s', 'stop_reason', 'invalid', 'queries',
                                                     'task', 'replay_comparison', 'wall_s')}, default=float), flush=True)
        print('output', self.output, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--policy', help='<Policy>[/<checkpoint>] of evaluation/policy (closed loop)')
    p.add_argument('--seed', type=int, help='closed loop: the episode seed (L1 + L3 start); a30 plain seeds 230000-230049')
    p.add_argument('--inference-seed', type=int,
                   help="the policy's sampling seed S (requests S * 100000 + frame; default the seed); the fixed suite "
                        '(evaluation/task_suites/a30) gives 42-391 as A3/A7')
    p.add_argument('--task-text', default=None, help="the policy's instruction (default: configs/tasks/a30.yaml's)")
    p.add_argument('--budget-s', type=float, default=BUDGET_S, help='policy seconds (default %(default)s)')
    p.add_argument('--render-steps', type=int, default=8, help='renderer steps per query frame after the first')
    p.add_argument('--replay-episode', type=int, help='replay this dataset episode instead of a policy')
    p.add_argument('--dataset', help='replay: the untrimmed c13 LeRobot root (data/, sim/, meta/sim_episodes.jsonl)')
    p.add_argument('--hand-column', choices=('command', 'measured'), default='command',
                   help='replay: the hand openings replayed (default %(default)s, the g1_sonic_cmd contract)')
    p.add_argument('--replay-lead', type=int, default=1,
                   help='replay: the ticks after frame k take row k + LEAD (default %(default)s: row k holds the token '
                        'SONIC executed up to frame k, so the next ticks take row k + 1; 0 is the policy contract)')
    p.add_argument('--no-place-first-frame', dest='place_first_frame', action='store_false',
                   help="replay: start from reset's own state instead of the episode's recorded first frame")
    p.add_argument('--start-dataset', default=os.environ.get('A30_START_DATASET'),
                   help='closed loop: start from a training episode frame 0 carried onto the seed start (the start '
                        'table evaluation/task_suites/a30/starts.json or a training release folder; default '
                        '$A30_START_DATASET; unset: reset own start)')
    p.add_argument('--start-episode', type=int, help='closed loop: that episode (default: seed modulo the episodes)')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    replay = None
    if args.replay_episode is not None:
        if not args.dataset:
            p.error('--replay-episode needs --dataset')
        replay = load_replay(args)
    elif args.policy is None or args.seed is None:
        p.error('closed loop needs --policy and --seed (or --replay-episode)')
    if args.task_text is None:
        from humanoid_newton.env.registry import load_task_config
        args.task_text = load_task_config('a30')['instruction']
    run = Run(args, args.output, replay)
    try:
        run.setup()
        run.play()
    except Exception as error:
        run.report['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        run.finish()


if __name__ == '__main__':
    main()
