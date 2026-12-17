"""Closed-loop test of a policy on task a8 (turn the microwave's power knob with the right hand: a pinch, 90 deg to Med,
the oven lamp lights; 079 dining table), and the replay of an episode of the a8 expert dataset on the same environment.
The evaluation interface's simulation side for a8, built as b1_policy_eval.py / a30_policy_eval.py: a registered policy
(evaluation/policy/<Policy>/deploy.yml, served by evaluation/serve_policy.py, or the shared server of
evaluation/eval_queue.py through HB_POLICY_SERVER_DIR) drives the G1 + INSPIRE in the task's own environment, the one
the expert dataset was collected in.

Episode (`tasks/a8.py`, `configs/tasks/a8.yaml`): `reset(seed, L1 L3)` places the microwave on the dining table (L1:
x +-5 cm, y -5..+1 cm, yaw +-15 deg about (-1.53, -1.48)) and the robot (L3: xy +-10 cm, yaw +-15 deg about (-1.505,
-0.606), facing -y), arms in the dataset's start pose, hands open, and stands until the robot and the microwave have been
still for 5 frames (a8.reset; the dataset's recording started there, so reset alone reproduces the training start state).
SONIC enters streamed motion with its own current token (g1_debug) for 0.5 s, then the policy starts at its frame 0
(30 fps, the dataset's rate):

- at a query frame (every REPLAN frames, earlier when the chunk is shorter) physics pauses, the head and chest views
  render (rigid_live_cameras.py: 640 x 480, the project's splat profile, with the task's camera look: a8.yaml
  `camera_look: auto_exposure`, as the dataset's offline renders; its time constant runs on the rendered frames'
  spacing) and the policy gets them with state44 (body 29, measured INSPIRE openings 6 + 6, projected gravity) and the
  executed rows before the frame (token, measured openings); the request's sampling seed is seed * 100000 + frame;
- each 20 ms SONIC tick takes its frame's chunk row (ZMQ protocol v4): token 64, and the row's INSPIRE openings
  (columns 64-75) as the hand command (RobotManager.set_hands; g1_sonic_cmd: the expert's commanded openings).

Success (judged at every frame, ends the episode): the task's run_reward: the power knob at the Med click stop
(success.power_level x 45 deg within success.tolerance_deg; the lamp lights above 85 deg), the right hand off the knob,
standing. Other stops: the budget (--budget-s, 30 policy seconds, about 2 x the dataset's at most 15 s), the robot
falling. Stage events, each at its first frame: walk_started (pelvis 5 cm from its start), knob_touched (a right-hand
contact with the power knob), knob_45 (the knob 45 deg past its start), knob_at_level (at the target stop), lamp_on,
released (at the stop, hand off the knob), success; timer_moved (the timer knob more than TIMER_DEG off its start) and
microwave_moved (the cabinet more than MW_MOVE_M / MW_MOVE_DEG off its start, the dataset's gates) and robot_fell when
they happen. policy_result.json keeps the largest knob angle, timer and cabinet deviations (task).

Outputs (as b1_policy_eval.py): policy_result.json (written last: eval_queue.py's completion mark), episode/ (the
recorder's states.jsonl, frames.jsonl, metadata.json, result.json), policy_cameras.mp4 (the query frames, head |
chest), policy_trace.jsonl (per query), policy_arrays.npz, policy_server.log / .json. A rollout whose policy views have
grey (splatless) frames is marked invalid (re-run the same seed).

    PYTHONPATH=src:whole_body_controller:whole_body_controller/external_dependencies/unitree_sdk2_python:evaluation/runners:evaluation \\
      .venv_sim/bin/python evaluation/runners/a8_policy_eval.py --policy ACT/a8_s120 --seed 910000 \\
        --output data/eval/a8/ACT/a8_s120/plain/s910000

Many rollouts: evaluation/eval_queue.py with --runner 'evaluation/runners/a8_policy_eval.py --policy {policy} --seed {seed}
--task-text {task} --output {output}' (plain seeds 910000-910049; with a8_gen_eval.py also the generalization seeds
920000-920299, docs/a8_evaluation.md).

Dataset replay (--replay-episode E --dataset <a8 LeRobot root>): the episode's own seed, so the same start (reset is
deterministic in the seed: microwave, robot, the 5 still frames); optionally (--place-first-frame) the robot's whole
body is then placed at the episode's recorded first frame and held 10 ticks (b1_policy_eval.py); then each tick the
episode's 30 Hz row token and hand command of the next frame (the dataset's row k is what SONIC executed up to frame k,
so the ticks after frame k take row k + 1, --replay-lead 1 as a30_policy_eval.py), with the same judge, stop rules and
outputs, plus the deviation from the episode's recorded states (replay_comparison). --hand-column command|measured picks
the hand openings replayed (teleop.inspire_*_hand_cmd, the g1_sonic_cmd contract; or observation.inspire_*_hand_state).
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
REPLAN = 12          # rows between queries (b1/b6_policy_eval.py: the real client's 2.5 Hz)
HISTORY_ROWS = 40    # the interface's past_actions rows
SWITCH_TICKS = 25    # 0.5 s of the switch token before the first action
REPLAY_HOLD_TICKS = 10  # replay: kinematic hold at the recorded first frame (b1_policy_eval.py)
BUDGET_S = 30.       # policy seconds (about 2 x the dataset's episodes, at most 15 s)
WALK_M = .05         # walk_started: the pelvis this far from its start (the expert walks about 0.25 m)
TIMER_DEG = 3.       # timer_moved: the timer knob this far off its start (the dataset's gate)
MW_MOVE_M, MW_MOVE_DEG = .005, 1.  # microwave_moved: the cabinet this far off its start (the dataset's gates)
PLAIN_FIRST, PLAIN_SIZE = 910000, 50  # the plain 50 of task a8 (the dataset's seeds: 500000-899999)
SUCCESS_RULE = ('tasks/a8.py run_reward: the power knob at the success.power_level click stop (x 45 deg, within '
                'success.tolerance_deg), the right hand off the knob, standing; judged at every frame')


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
    """A dataset episode: its seed and randomization, its 30 Hz rows (token, hand openings, body joints) and its recorded
    simulation states (pelvis, success flag) when the export has them (sim/)."""
    root, ep = Path(args.dataset), args.replay_episode
    meta = {json.loads(l)['episode_index']: json.loads(l) for l in (root/'meta/sim_episodes.jsonl').open()}[ep]
    hands = (['teleop.inspire_left_hand_cmd', 'teleop.inspire_right_hand_cmd'] if args.hand_column == 'command' else
             ['observation.inspire_left_hand_state', 'observation.inspire_right_hand_state'])
    rows = parquet_columns(root/f'data/chunk-{ep//1000:03d}/episode_{ep:06d}.parquet',
                           ['action.motion_token', 'observation.state', *hands])
    sim = {}
    path = root/f'sim/chunk-{ep//1000:03d}/episode_{ep:06d}.parquet'
    if path.is_file():
        import pyarrow.parquet as pq
        names = [n for n in ('sim.base_pose_world', 'sim.success') if n in pq.read_schema(path).names]
        got = parquet_columns(path, names)
        sim = dict(base=got.get('sim.base_pose_world'), success=got.get('sim.success'))
    return dict(seed=int(meta['seed']), meta=meta, token30=rows['action.motion_token'].astype(np.float32),
                hands=np.c_[rows[hands[0]], rows[hands[1]]].astype(np.float32), body_q=rows['observation.state'][:, :29],
                sim=sim)


def replay_comparison(track, ep):
    """Deviation of the replay from the episode's recorded states, frame by frame."""
    n = min(len(track), len(ep['body_q']))
    if not n:
        return None
    q = np.array([t['body_q'] for t in track[:n]])

    def stats(x):
        return dict(mean=round(float(np.mean(x)), 4), max=round(float(np.max(x)), 4), end=round(float(x[-1]), 4))
    out = dict(frames=n, recorded_frames=len(ep['body_q']), body_q_err_rad=stats(np.abs(q - ep['body_q'][:n]).max(1)))
    if ep['sim'].get('base') is not None:
        base = np.array([t['base'] for t in track[:n]])
        m = min(n, len(ep['sim']['base']))
        out['base_xy_err_m'] = stats(np.linalg.norm(base[:m, :2] - ep['sim']['base'][:m, :2], axis=1))
    return out


def _yaw_deg(quat_wxyz):
    w, x, y, z = map(float, quat_wxyz)
    return math.degrees(math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z)))


class Run:
    """One a8 episode and its outputs in ``output``; ``replay``: a loaded dataset episode instead of a policy."""

    def __init__(self, args, output, replay=None):
        self.args, self.output, self.replay = args, Path(output), replay
        self.output.mkdir(parents=True)
        self.seed = replay['seed'] if replay is not None else args.seed
        self.levels = ['L1', 'L3']  # the dataset's randomization (a8_gen_eval.py may narrow a level's range)
        self.report = dict(task='a8', mode='replay' if replay is not None else 'policy', policy=args.policy,
                           seed=self.seed, levels=self.levels, task_text=args.task_text, replan=REPLAN,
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
        self.state = dict(k=-1, stop=None, success_frame=None)
        self.task = dict(max_power_deg=-1e9, max_timer_dev_deg=0., max_mw_move_m=0., max_mw_yaw_deg=0.)

    # hooks (a8_gen_eval.py overrides them for the generalization suite) ---------------------------------------------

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

    def cabinet(self):
        """The microwave cabinet's world position and yaw (deg)."""
        from humanoid_newton.expert.grasp import object_bodies
        env = self.env
        p, q = env.scene.body_pose(list(env.scene.labels)[object_bodies(env, 'cabinet')[0]])
        return np.asarray(p, float), _yaw_deg(q)

    # episode --------------------------------------------------------------------------------------------------------

    def setup(self):
        from humanoid_newton.env.registry import load_task
        env = self.env = load_task('a8', dict(name='policy', output_dir=str(self.output), frame_fps=FPS))
        env.config['episode']['max_duration_s'] = self.args.budget_s + 15.  # the start (about 1-3 s) runs before frame 0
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
            gc.collect()
        env.setup()
        self.walls['setup'] = time.monotonic()
        env.reset(self.seed, self.levels)  # a8.reset: the 5 still frames of the dataset's recording start
        self.walls['reset'] = time.monotonic()
        self.report['randomization'] = env.episode['randomization']['values']
        self.report['start_stable_wait_s'] = env.episode.get('stable_wait_s')

    def start(self):
        """Up to the policy's (the replay's) frame 0: SONIC in streamed motion with the start token. The robot and the
        microwave are as reset left them, still for 5 frames: the dataset's frame 0 (a8.reset)."""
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
        else:
            token0 = self.token0 = self.replay['token30'][0]
            env.robot.set_hands(left=np.clip(self.replay['hands'][0, :6], 0., 1.),
                                right=np.clip(self.replay['hands'][0, 6:], 0., 1.))
        for i in range(SWITCH_TICKS):
            self.send_token(token0, enter=i < 5)
            env.control_period(1)
        if self.replay is not None and self.args.place_first_frame and self.replay['sim'].get('base') is not None:
            ep = self.replay
            self.place_state(ep['sim']['base'][0], ep['body_q'][0], ep['token30'][0])
        self.walls['switch'] = time.monotonic()

    def place_state(self, base, body_q, token):
        """The robot's whole body (pelvis pose, 29 joints, velocities zero) at a recorded state, written back after each
        of REPLAY_HOLD_TICKS ticks so SONIC's history holds it (b1_policy_eval.py's kinematic hold)."""
        env, robot, scene = self.env, self.env.robot, self.env.scene
        base = np.asarray(base, float)
        q = scene.host('joint_q').copy()
        for j, name in enumerate(robot.names):
            q[scene.joint_q_index('g1/' + name)] = body_q[j]
        scene.write_joint_state(q)
        scene.set_free_body_poses({'g1/pelvis': (base[:3], base[3:7])})
        placed = scene.host('joint_q').copy()
        for _ in range(REPLAY_HOLD_TICKS):
            self.send_token(token)
            env.control_period(1)
            scene.write_joint_state(placed)
            robot.obs = robot.view.prepare_obs()
        self.report['first_frame_placement'] = dict(pelvis=base.round(4).tolist(), hold_ticks=REPLAY_HOLD_TICKS)

    def watch(self, k):
        """Stage events and stop conditions of policy frame k (the measured state)."""
        env, state, task = self.env, self.state, self.task
        power, timer = env.power_deg(), env.timer_deg()
        pos, yaw = self.cabinet()
        pelvis = env.robot.pelvis_pose()[0]
        task['max_power_deg'] = max(task['max_power_deg'], round(power, 2))
        task['max_timer_dev_deg'] = max(task['max_timer_dev_deg'], round(abs(timer - self.timer0), 2))
        task['max_mw_move_m'] = max(task['max_mw_move_m'], round(float(np.linalg.norm(pos - self.mw0[0])), 4))
        task['max_mw_yaw_deg'] = max(task['max_mw_yaw_deg'], round(abs((yaw - self.mw0[1] + 180.) % 360. - 180.), 2))
        if np.linalg.norm(pelvis[:2] - self.pelvis0[:2]) >= WALK_M:
            self.stage('walk_started', k)
        contacts = env._knob_contacts()
        touching = bool(contacts['thumb'] or contacts['fingers'] or contacts['palm'])
        if touching:
            self.stage('knob_touched', k, contacts=contacts)
        if power - self.power0 >= 45.:
            self.stage('knob_45', k, power_deg=round(power, 2))
        su = env.config['success']
        if abs(power - su['power_level']*45.) <= su['tolerance_deg']:
            self.stage('knob_at_level', k, power_deg=round(power, 2))
            if not touching:
                self.stage('released', k, power_deg=round(power, 2))
        if env.lamp_on():
            self.stage('lamp_on', k, power_deg=round(power, 2))
        if abs(timer - self.timer0) > TIMER_DEG:
            self.stage('timer_moved', k, timer_deg=round(timer, 2))
        if task['max_mw_move_m'] > MW_MOVE_M or task['max_mw_yaw_deg'] > MW_MOVE_DEG:
            self.stage('microwave_moved', k, move_m=task['max_mw_move_m'], yaw_deg=task['max_mw_yaw_deg'])
        if k > 0 and env.run_reward():
            state['success_frame'] = k
            self.stage('success', k, power_deg=round(power, 2))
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
                                        seed=self.seed*100000 + k)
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
        self.recorder = EpisodeRecorder(self.output/'episode', task_id='a8', config_name=self.report['mode'],
                                        seed=self.seed, levels=self.levels)
        self.recorder.begin(env)
        self.pelvis0 = np.asarray(robot.pelvis_pose()[0], float)
        self.power0, self.timer0, self.mw0 = env.power_deg(), env.timer_deg(), self.cabinet()
        self.report['start'] = dict(power_deg=round(self.power0, 2), timer_deg=round(self.timer0, 2),
                                    microwave_xy_m=self.mw0[0][:2].round(4).tolist(),
                                    microwave_yaw_deg=round(self.mw0[1], 2), pelvis=self.pelvis0.round(4).tolist())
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
                                       body_q=np.asarray(obs['body_q'], float)[:29].tolist()))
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
                success = self.state['success_frame'] is not None
                report.update(success=success, task_success=success, reward_final=reward, reward=env.reward.summary(),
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
            if self.replay['sim'].get('success') is not None:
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
    p.add_argument('--seed', type=int, help='closed loop: the episode seed (L1 + L3 start); a8 plain seeds 910000-910049')
    p.add_argument('--task-text', default=None, help="the policy's instruction (default: configs/tasks/a8.yaml's)")
    p.add_argument('--budget-s', type=float, default=BUDGET_S, help='policy seconds (default %(default)s)')
    p.add_argument('--render-steps', type=int, default=8, help='renderer steps per query frame after the first')
    p.add_argument('--replay-episode', type=int, help='replay this dataset episode instead of a policy')
    p.add_argument('--dataset', help='replay: an a8 LeRobot root (data/, sim/, meta/sim_episodes.jsonl)')
    p.add_argument('--hand-column', choices=('command', 'measured'), default='command',
                   help='replay: the hand openings replayed (default %(default)s, the g1_sonic_cmd contract)')
    p.add_argument('--replay-lead', type=int, default=1,
                   help='replay: the ticks after frame k take row k + LEAD (default %(default)s: row k holds the token '
                        'SONIC executed up to frame k, so the next ticks take row k + 1; 0 is the policy contract)')
    p.add_argument('--place-first-frame', action='store_true',
                   help="replay: place the robot at the episode's recorded first frame (default: reset's own start, "
                        "which is the dataset's: a8 records from 5 still frames)")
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
        args.task_text = load_task_config('a8')['instruction']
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
