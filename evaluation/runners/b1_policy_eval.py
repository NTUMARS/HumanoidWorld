"""Closed-loop test of a policy on task b1 (rice ball into the microwave, door closed), and the replay of an episode of
the simulated expert dataset v2 on the same environment. The evaluation interface's simulation side for b1, built as
b6_policy_eval.py: a registered policy (evaluation/policy/<Policy>/deploy.yml, served by evaluation/serve_policy.py, or
the shared server of evaluation/eval_queue.py through HB_POLICY_SERVER_DIR) drives the G1 + INSPIRE in the task's own
environment.

Episode (`tasks/b1.py`, `configs/tasks/b1.yaml`): `reset(seed, L1 L3)` places the robot and the rice ball (the v2
dataset's randomization: env/seed.resolve_episode gives every v2 episode's recorded start for its seed), both hands
open, the arms in the v2 dataset's neutral standing pose. SONIC enters streamed motion with its own current token
(g1_debug) for 0.5 s, then the policy starts at its frame 0 (30 fps, the v2 dataset's rate):

- at a query frame (every REPLAN frames, earlier when the chunk is shorter) physics pauses, the head and chest views
  render (rigid_live_cameras.py: 640 x 480, the project's splat profile) and the policy gets them with state44 (body
  29, measured INSPIRE openings 6 + 6, projected gravity) and the executed rows before the frame (token, measured
  openings); the request's sampling seed is seed * 100000 + frame;
- each 20 ms SONIC tick takes its frame's chunk row (ZMQ protocol v4): token 64, and the row's measured INSPIRE
  openings as the hand command (RobotManager.set_hands), the action contract the v2 dataset was trained with.

The episode is judged at every frame and ends at the first frame of success (the task's run_reward: the rice ball's
centre in the cooking cavity, touched by neither hand, door within 2 deg of closed, desk unmoved, standing), at the
budget (--budget-s, 60 policy seconds), 2 s after the rice ball reaches the floor, or when the robot falls. Stage
events, each at its first frame: rice_touched (a hand on the rice ball), rice_lifted (its centre LIFT_M above the
start on every frame of LIFT_HOLD_S, a hand on it at the window's start: the grasp), rice_at_microwave (after the lift,
its centre within NEAR_M of the cavity box: the carry), rice_placed (centre inside the cavity box, no hand on it: the
place), door_closed, success; rice_on_floor and robot_fell when they happen.

Outputs (as b6_policy_eval.py): policy_result.json (written last: eval_queue.py's completion mark), episode/ (the
recorder's states.jsonl, frames.jsonl, metadata.json, result.json), policy_cameras.mp4 (the query frames, head |
chest), policy_trace.jsonl (per query), policy_arrays.npz, policy_server.log / .json. A rollout whose policy views have
grey (splatless) frames is marked invalid (re-run the same seed).

    bwrap --dev-bind / / --unshare-net -- bash -c 'PXR_WORK_THREAD_LIMIT=1 \\
      PYTHONPATH=src:whole_body_controller:whole_body_controller/external_dependencies/unitree_sdk2_python:evaluation/runners:evaluation \\
      .venv_sim/bin/python evaluation/runners/b1_policy_eval.py --policy ACT/b1v2_b512_s4000 --seed 200000 \\
        --output results/b1/ACT/b1v2_b512_s4000/plain/s200000'

Many rollouts: evaluation/eval_queue.py with --runner 'evaluation/runners/b1_policy_eval.py --policy {policy} --seed {seed}
--task-text {task} --output {output}' (evaluation/README.md#standard-evaluation-pipeline: b1 plain seeds 200000-200049).

Dataset replay (--replay-episode E --dataset30 <...-v2-30hz> --dataset50 <...-v2-50hz>): the episode's own seed and
start; the robot's whole body placed at the episode's recorded first frame and held 10 ticks with its first token, then
each tick takes the token SONIC executed at that tick in the dataset (50 Hz; --token-rate 30: the 30 Hz row token) and
the matching hand action (measured at 30 Hz or commanded at 50 Hz). Stop at the recording end or task stop.
Compare with the recorded simulation states (replay_comparison in policy_result.json).
"""
import argparse
import gc
import json
import math
from pathlib import Path
import time

import numpy as np

if __package__:
    from .rigid_live_cameras import GREY_VOID, flat_background_fraction as grey_share
else:
    from rigid_live_cameras import GREY_VOID, flat_background_fraction as grey_share

FPS = 30
REPLAN = 12          # rows between queries (b6_policy_eval.py: the real client's 2.5 Hz)
HISTORY_ROWS = 40    # the interface's past_actions rows
SWITCH_TICKS = 25    # 0.5 s of the switch token before the first action
BUDGET_S = 60.       # policy seconds (the standard budget, as b6)
LIFT_M, LIFT_HOLD_S = .03, .5   # rice_lifted: the centre this far up on every frame of this window
NEAR_M = .10         # rice_at_microwave: the centre within this of the cavity box
FLOOR_Z_M, FLOOR_STOP_S = .3, 2.  # rice_on_floor: centre below this; the episode stops this long after
REPLAY_HOLD_TICKS = 10           # replay: kinematic hold at the recorded first frame
SUCCESS_RULE = ('tasks/b1.py run_reward: rice ball centre in the cooking cavity, touched by neither hand, door within '
                'success.closed_deg of closed, desk unmoved, standing; judged at every frame')


def parquet_columns(path, names):
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=list(names))
    out = {}
    for n in names:
        col = t[n].combine_chunks()
        out[n] = (col.flatten().to_numpy().reshape(t.num_rows, col.type.list_size).astype(np.float64)
                  if hasattr(col.type, 'list_size') else col.to_numpy())
    return out


def replay_meta(root, ep, hz):
    info = json.loads((root/'meta/info.json').read_text(encoding='utf-8'))
    if info['fps'] != hz:
        raise ValueError(f'Expected {hz} Hz under {root}')
    with (root/'meta/sim_episodes.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            meta = json.loads(line)
            if meta['episode_index'] == ep:
                return meta
    raise ValueError(f'Episode {ep} absent from {root}')


def load_replay(args):
    """Read the paired untrimmed v2 exports. Never combine a pause-trimmed frame with an original tick."""
    d30, d50, ep = Path(args.dataset30), Path(args.dataset50), args.replay_episode
    meta, fast = replay_meta(d30, ep, 30), replay_meta(d50, ep, 50)
    if any(meta[k] != fast[k] for k in ('seed', 'randomization', 'task', 'scene')):
        raise ValueError(f'B1 replay {ep}: 30 and 50 Hz layouts differ')
    path = f'chunk-000/episode_{ep:06d}.parquet'
    indices = ['episode_index', 'frame_index']
    rows = parquet_columns(d30/'data'/path, indices + ['action.motion_token', 'observation.inspire_left_hand_state',
                                                      'observation.inspire_right_hand_state'])
    ticks = parquet_columns(d50/'data'/path, indices + ['action.motion_token', 'action.inspire_left_hand_cmd',
                                                       'action.inspire_right_hand_cmd', 'frame_index_30hz'])
    sim = parquet_columns(d30/'sim'/path, indices + ['base_pose_world', 'measured_body_q', 'rice_pose_world', 'door_deg'])
    for chunk, n in ((rows, meta['length']), (sim, meta['length']), (ticks, fast['length'])):
        if (not n or not np.all(chunk['episode_index'] == ep)
                or not np.array_equal(chunk['frame_index'], np.arange(n))
                or not all(np.isfinite(x).all() for x in chunk.values())):
            raise ValueError(f'B1 replay {ep}: wrong episode, incomplete sequence or non-finite data')
    mapping = ticks['frame_index_30hz']
    first = np.flatnonzero(np.r_[True, np.diff(mapping) != 0])
    token30, token50 = rows['action.motion_token'], ticks['action.motion_token']
    if (np.any(np.abs(mapping.astype(float) - np.arange(len(mapping))*FPS/50) >= 1)
            or not np.array_equal(mapping[first], np.arange(meta['length']))
            or not np.array_equal(token30, token50[first])):
        raise ValueError(f'B1 replay {ep}: time bases disagree; use the untrimmed 30 Hz revision b58f0434')
    measured = np.c_[rows['observation.inspire_left_hand_state'], rows['observation.inspire_right_hand_state']]
    commands = np.c_[ticks['action.inspire_left_hand_cmd'], ticks['action.inspire_right_hand_cmd']]
    if (token30.shape != (meta['length'], 64) or commands.shape != (fast['length'], 12)
            or measured.shape != (meta['length'], 12) or commands.min() < 0 or commands.max() > 1):
        raise ValueError(f'B1 replay {ep}: invalid SONIC or INSPIRE action')
    return dict(seed=int(meta['seed']), meta=meta, token30=token30.astype(np.float32),
                hands=measured.astype(np.float32), token50=token50.astype(np.float32),
                commands=commands.astype(np.float32), frame_at_tick=mapping, sim=sim)


def check_replay_layout(replay, values):
    for recorded, actual in [('robot', values['L3']), ('rice', values['L1']['rice_ball'])]:
        expected = replay['meta']['randomization'][recorded]
        for key in ('dx_m', 'dy_m', 'dyaw_deg'):
            if not math.isclose(expected[key], actual[key], rel_tol=0, abs_tol=1e-9):
                raise ValueError(f"B1 seed {replay['seed']}: {recorded} {key} differs from collection")


def replay_action(ep, tick, token_rate, hand_source):
    """Commands share the controller clock. Measured openings use the observation clock for legacy comparisons."""
    # A control tick precedes its frame callback. Use the verified export clock, not the previous callback.
    # The recorded phase can vary (episode 11 starts with a one-tick frame).
    frame = int(ep['frame_at_tick'][tick])
    token = ep['token50'][tick] if token_rate == 50 else ep['token30'][frame]
    hands = ep['commands'][tick] if hand_source == 'command50' else ep['hands'][frame]
    return token, np.clip(hands, 0., 1.)


def replay_comparison(track, sim):
    """Deviation of the replay from the episode's recorded simulation states, frame by frame."""
    n = min(len(track), len(sim['door_deg']))
    if not n:
        return None
    base = np.array([t['base'] for t in track[:n]]); q = np.array([t['body_q'] for t in track[:n]])
    rice = np.array([t['rice'] for t in track[:n]])

    def stats(x):
        return dict(mean=round(float(np.mean(x)), 4), max=round(float(np.max(x)), 4), end=round(float(x[-1]), 4))
    return dict(frames=n, base_xy_err_m=stats(np.linalg.norm(base[:, :2] - sim['base_pose_world'][:n, :2], axis=1)),
                body_q_err_rad=stats(np.abs(q - sim['measured_body_q'][:n]).max(1)),
                # The export stores opening magnitude. The simulated hinge opens towards negative angles.
                door_err_deg=stats(np.abs(np.abs([t['door_deg'] for t in track[:n]]) - np.abs(sim['door_deg'][:n]))),
                rice_err_m=stats(np.linalg.norm(rice - sim['rice_pose_world'][:n, :3], axis=1)))


class Run:
    """One b1 episode and its outputs in ``output``; ``replay``: a loaded v2 episode instead of a policy."""

    def __init__(self, args, output, replay=None):
        self.args, self.output, self.replay = args, Path(output), replay
        self.output.mkdir(parents=True)
        self.seed = replay['seed'] if replay is not None else args.seed
        self.levels = ['L1', 'L3']  # the v2 dataset's randomization (b1_gen_eval.py may narrow a level's range)
        self.report = dict(task='b1', mode='replay' if replay is not None else 'policy', policy=args.policy,
                           seed=self.seed, levels=self.levels, task_text=args.task_text, replan=REPLAN,
                           render_steps=args.render_steps, budget_s=args.budget_s, stages=[],
                           inference_seed=getattr(args, 'inference_seed', None), success_rule=SUCCESS_RULE)
        if replay is not None:
            self.replay_actions = np.empty((len(replay['token50']), 76), np.float32)
            self.report.update(replay_episode=args.replay_episode, token_rate=args.token_rate, frame_fps=FPS,
                               controller_hz=50, replayed_ticks=0,
                               hand_source=args.replay_hands, recorded_ticks=len(replay['token50']),
                               dataset30=str(args.dataset30), dataset50=str(args.dataset50),
                               randomization_dataset=replay['meta']['randomization'])
        self.trace = (self.output/'policy_trace.jsonl').open('x')
        self.frames = dict(state={}, dfx={}, token={})
        self.chunks, self.queries, self.track = [], [], []
        self.env = self.policy = self.recorder = self.cameras = self.writer = None
        self.walls = dict(started=time.monotonic())
        self.seen, self.sent, self.token0 = set(), 0, None
        self.state = dict(k=-1, stop=None, floor_at=None, lift_from=None, lift_frames=0, success_frame=None)
        self.task = dict(max_rice_lift_m=0., min_door_abs_deg=180.)

    # hooks (b1_gen_eval.py overrides them for the generalization suite) ---------------------------------------------

    def configure(self, env):
        """The loaded task before its scene builds (its ``config`` may still change)."""

    def post_image(self, view, image, k):
        """A rendered policy view (uint8 HxWx3) before the policy and the video get it."""
        return image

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

    # episode --------------------------------------------------------------------------------------------------------

    def setup(self):
        from humanoid_newton.env.registry import load_task
        env = self.env = load_task('b1', dict(name='policy', output_dir=str(self.output), frame_fps=FPS))
        env.config['episode']['max_duration_s'] = self.args.budget_s + 15.  # the start (about 5 s) runs before frame 0
        self.configure(env)
        if self.replay is None:
            from policy_client import PolicyClient
            self.policy = PolicyClient(self.output, policy=self.args.policy, task=self.args.task_text)  # before SONIC
            self.report['policy_server'] = self.policy.report
            self.walls['policy'] = time.monotonic()
        env.setup()
        self.walls['setup'] = time.monotonic()
        env.reset(self.seed, self.levels)
        self.walls['reset'] = time.monotonic()
        self.report['randomization'] = env.episode['randomization']['values']
        if self.replay is not None:
            check_replay_layout(self.replay, self.report['randomization'])
            self.report['layout_verified'] = True

    def start(self):
        """Up to the policy's (the replay's) frame 0: SONIC in streamed motion with the start token."""
        env, robot, scene = self.env, self.env.robot, self.env.scene
        if self.replay is None:
            from rigid_live_cameras import SIZE, VIEWS, LiveCameraProcess
            from humanoid_newton.rendering.episode_render import VideoWriter
            self.cameras = LiveCameraProcess(self.output/'live_cameras', dict(
                metadata=scene.metadata(), first=dict(body_q=scene.body_q()), steps_per_frame=self.args.render_steps))
            self.writer = VideoWriter(self.output/'policy_cameras.mp4', (SIZE[0]*len(VIEWS), SIZE[1]), FPS//REPLAN)
            self.walls['cameras'] = time.monotonic()
            token0 = self.token0 = self.sonic_token()
            for i in range(SWITCH_TICKS):
                self.send_token(token0, enter=i < 5)
                env.control_period(1)
        else:
            ep, names = self.replay, list(robot.names)
            robot.set_hands(left=np.clip(ep['hands'][0, :6], 0., 1.), right=np.clip(ep['hands'][0, 6:], 0., 1.))
            for _ in range(100):  # the recorded first-frame openings, at most 2 s
                env.control_period(1)
                if np.abs(np.r_[robot.hand_state()['left'], robot.hand_state()['right']] - ep['hands'][0]).max() < .02:
                    break
            for i in range(SWITCH_TICKS):
                self.send_token(ep['token30'][0], enter=i < 5)
                env.control_period(1)
            # the whole body at the recorded first frame (pelvis pose, 29 joints, velocities zero), written back after
            # each tick so SONIC's 10-tick history holds it (b6_policy_eval.py's kinematic hold)
            base = np.asarray(ep['sim']['base_pose_world'][0], float)
            q = scene.host('joint_q').copy()
            for j, name in enumerate(names):
                q[scene.joint_q_index('g1/' + name)] = ep['sim']['measured_body_q'][0, j]
            scene.write_joint_state(q)
            scene.set_free_body_poses({'g1/pelvis': (base[:3], base[3:7])})
            placed = scene.host('joint_q').copy()
            for _ in range(REPLAY_HOLD_TICKS):
                self.send_token(ep['token30'][0])
                env.control_period(1)
                scene.write_joint_state(placed)
                robot.obs = robot.view.prepare_obs()
            self.report['first_frame_placement'] = dict(pelvis=base.round(4).tolist(), hold_ticks=REPLAY_HOLD_TICKS)
        self.walls['switch'] = time.monotonic()

    def watch(self, k):
        """Stage events and stop conditions of policy frame k (the measured state)."""
        env, state, task = self.env, self.state, self.task
        rice = env.rice_position()
        local = env.rice_local(rice)
        touching = env.hands_touching_rice()
        touched = any(touching.values())
        door = env.door_deg()
        lift = float(rice[2] - self.rice_z0)
        task['max_rice_lift_m'] = max(task['max_rice_lift_m'], round(lift, 4))
        task['min_door_abs_deg'] = min(task['min_door_abs_deg'], round(abs(door), 2))
        if touched:
            self.stage('rice_touched', k, hands=[s for s, v in touching.items() if v])
        if lift >= LIFT_M:
            if state['lift_from'] is None:
                state['lift_from'], state['lift_touched'] = k, touched
            state['lift_frames'] += 1
            if state['lift_frames'] >= int(LIFT_HOLD_S*FPS) and state['lift_touched']:
                self.stage('rice_lifted', state['lift_from'])
        else:
            state['lift_from'], state['lift_frames'] = None, 0
        if 'rice_lifted' in self.seen and env.in_cavity(local, NEAR_M):
            self.stage('rice_at_microwave', k, local_m=local.round(3).tolist())
        if env.in_cavity(local) and not touched:
            self.stage('rice_placed', k, local_m=local.round(3).tolist())
        if abs(door) <= env.config['success']['closed_deg']:
            self.stage('door_closed', k, door_deg=round(door, 2))
        if rice[2] < FLOOR_Z_M and not env.in_cavity(local):
            if state['floor_at'] is None:
                state['floor_at'] = k
                self.stage('rice_on_floor', k, z_m=round(float(rice[2]), 3))
            if k - state['floor_at'] >= int(FLOOR_STOP_S*FPS):
                state['stop'] = 'rice on the floor'
        if k > 0 and env.run_reward():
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
        fixed = self.report['inference_seed']
        meta, out = self.policy.predict(frame=k, history_frame=k, current=images, history=images,
                                        state=self.frames['state'][k], past_actions=past, history_valid=valid,
                                        seed=fixed if fixed is not None else self.seed*100000 + k)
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
        self.recorder = EpisodeRecorder(self.output/'episode', task_id='b1', config_name=self.report['mode'],
                                        seed=self.seed, levels=self.levels)
        self.recorder.begin(env)
        self.rice_z0 = float(env.rice_position()[2])
        self.start()
        env.stage = self.report['mode']
        start_frame = env._frame_index + 1
        chunk = dict(start=None, action=None, next=0, poly=None, t0=None)
        self.execution = control_rate.Execution(FPS)  # control-rate execution (evaluation/control_rate.py, FLASH)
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
                                       rice=env.rice_position().tolist(), door_deg=env.door_deg()))
            self.watch(k)
            if state['stop']:
                return
            if k >= int(round(self.args.budget_s*FPS)) - 1:
                state['stop'] = 'budget'
                return
            if replay is None and k == chunk['next']:
                self.query(k, chunk)

        env.on_frame.append(on_frame)
        gc.freeze()
        gc.disable()  # a full collection can starve SONIC's LowState heartbeat (b6_policy_eval.py)
        tick = 0
        while not state['stop']:
            k = max(state['k'], 0)
            sent = None  # FLASH: the polynomial's token at this control period (the history keeps the 30 Hz row)
            if replay is not None:
                if tick >= len(replay['token50']):
                    state['stop'] = 'end of recording'
                    break
                token, hands = replay_action(replay, tick, self.args.token_rate, self.args.replay_hands)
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
            if replay is not None:
                self.replay_actions[tick, :64] = token
                self.replay_actions[tick, 64:] = hands
                self.report['replayed_ticks'] = tick + 1
            tick += 1
        self.report['stop_reason'] = state['stop']
        env.on_frame.remove(on_frame)

    def finish(self):
        """policy_result.json (last: the queue's completion mark) and the other outputs, also after an error."""
        report, walls, env = self.report, self.walls, self.env
        gc.enable()
        walls['ended'] = time.monotonic()
        if env is not None and env.scene is not None:
            try:
                success = bool(env.run_reward())
                report.update(success=success, task_success=success, reward=env.reward.summary(),
                              score=float(env.get_score()),
                              success_time_s=(round(self.state['success_frame']/FPS, 3)
                                              if self.state['success_frame'] is not None else None),
                              episode_s=round(max(self.state['k'], 0)/FPS, 3), sim_time_s=float(env.scene.sim_time_s),
                              task=dict(self.task, rice_local_m=env.rice_local().round(3).tolist(),
                                        door_deg=round(env.door_deg(), 2)),
                              timing=env.timing_summary(), notices=list(env.notices))
            except Exception as error:  # still write what was recorded
                report['reward_error'] = f'{type(error).__name__}: {error}'
            if self.recorder is not None:
                self.recorder.finish(dict(success=report.get('success'), stop_reason=report.get('stop_reason'),
                                          notices=report.get('notices', [])))
        if self.replay is not None:
            report['replay_comparison'] = replay_comparison(self.track, self.replay['sim'])
            n = report['replayed_ticks']
            if n:
                frame = self.replay['frame_at_tick'][:n]
                tokens = self.replay['token30'][frame] if self.args.token_rate == 30 else self.replay['token50'][:n]
                hands = (self.replay['hands'][frame] if self.args.replay_hands == 'measured30'
                         else self.replay['commands'][:n])
                report['actions_verified'] = bool(np.array_equal(self.replay_actions[:n],
                                                                  np.c_[tokens, np.clip(hands, 0., 1.)]))
                if not report['actions_verified']:
                    report['invalid'] = 'replay actions differ from the source'
                np.savez_compressed(self.output/'replay_actions.npz', action=self.replay_actions[:n],
                                    frame_index_30hz=frame)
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
                                                     'task', 'wall_s')}, default=float), flush=True)
        print('output', self.output, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--inference-seed', type=int, help='fixed suite sampling seed, reused on every policy query')
    p.add_argument('--policy', help='<Policy>[/<checkpoint>] of evaluation/policy (closed loop)')
    p.add_argument('--seed', type=int, help='closed loop: the episode seed (L1 + L3 start); b1 plain seeds 200000-200049')
    p.add_argument('--task-text', default=None, help="the policy's instruction (default: configs/tasks/b1.yaml's)")
    p.add_argument('--budget-s', type=float, default=BUDGET_S, help='policy seconds (default %(default)s)')
    p.add_argument('--render-steps', type=int, default=8, help='renderer steps per query frame after the first')
    p.add_argument('--replay-episode', type=int, help='replay this v2 dataset episode instead of a policy')
    p.add_argument('--dataset30', help='replay: the b1-riceball-microwave-expert-v2-30hz folder')
    p.add_argument('--dataset50', help='replay: the b1-riceball-microwave-expert-v2-50hz folder')
    p.add_argument('--token-rate', type=int, choices=(30, 50), default=50, help='replay: tokens per tick (50) or per frame (30)')
    p.add_argument('--replay-hands', choices=('command50', 'measured30'),
                   help='default: measured30 for 30 Hz tokens, command50 for 50 Hz tokens')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    replay = None
    if args.replay_episode is not None:
        if not (args.dataset30 and args.dataset50):
            p.error('--replay-episode needs --dataset30 and --dataset50')
        if args.policy is not None or args.seed is not None:
            p.error('replay takes its seed from the expert episode and does not use a policy')
        if args.replay_hands is None:
            args.replay_hands = 'measured30' if args.token_rate == 30 else 'command50'
        replay = load_replay(args)
    elif args.policy is None or args.seed is None:
        p.error('closed loop needs --policy and --seed (or --replay-episode)')
    if args.task_text is None:
        from humanoid_newton.env.registry import load_task_config
        args.task_text = load_task_config('b1')['instruction']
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
