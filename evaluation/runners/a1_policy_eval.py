"""Closed-loop test of a policy on task a1_bread_microwave (bread from the desk into the open microwave), and the replay
of an episode of the A1 expert dataset on the same environment. The evaluation interface's simulation side for A1,
built as b1_policy_eval.py (same scene, desk and microwave; the same interface): a registered policy
(evaluation/policy/<Policy>/deploy.yml, served by evaluation/serve_policy.py, or the shared server of
evaluation/eval_queue.py through HB_POLICY_SERVER_DIR) drives the G1 + INSPIRE in the task's own environment.

Episode (`tasks/a1_bread_microwave.py`, `configs/tasks/a1_bread_microwave.yaml`): `reset(seed, L1 L3)` places the
robot and the bread as the expert dataset did (L1 bread +-5 cm, +-20 deg; L3 robot start +-15 cm, +-20 deg), and the
reset's unrecorded settle brings the robot to the dataset's start pose (both forearms raised in front, hands open with
the thumbs opposed: expert.start_arms, the dataset's frame 0). SONIC enters streamed motion with its own current token
(g1_debug) for 0.5 s, then the policy starts at its frame 0 (30 fps, the dataset's rate):

- at a query frame (every REPLAN frames, earlier when the chunk is shorter) physics pauses, the head and chest views
  render (rigid_live_cameras.py: 640 x 480, the project's splat profile and the robot views' colour look) and the
  policy gets them with state44 (body 29, measured INSPIRE openings 6 + 6, projected gravity) and the executed rows
  before the frame (token, measured openings); the request's sampling seed is seed * 100000 + frame, or with
  --inference-seed that one seed on every query (the fixed suites' rule, evaluation/task_suites: A3/A7/A1 42-391);
- each 20 ms SONIC tick takes its frame's chunk row (ZMQ protocol v4): token 64, and the row's INSPIRE openings 12 as
  the hand command (RobotManager.set_hands). A policy trained with the contract g1_sonic_cmd predicts the expert's
  commanded openings (teleop.inspire_*_hand_cmd), the one the A1 dataset's ACT baseline uses.

The episode is judged at every frame and ends at the first frame of success (the task's run_reward: the bread resting
inside the cooking cavity, no hand on it, the door within success.door_tol_deg of its start, desk and microwave
unmoved, standing), at the budget (--budget-s, 60 policy seconds), 2 s after the bread reaches the floor, or when the
robot falls. Stage events, each at its first frame: bread_touched (a hand on the bread), bread_lifted (its centre
LIFT_M above the start on every frame of LIFT_HOLD_S, a hand on it at the window's start: the grasp),
bread_at_microwave (after the lift, its centre within NEAR_M of the cavity box: the carry), bread_placed (centre inside
the cavity box, no hand on it: the place), success; bread_on_floor and robot_fell when they happen.

Outputs (as b1_policy_eval.py): policy_result.json (written last: eval_queue.py's completion mark), episode/ (the
recorder's states.jsonl, frames.jsonl, metadata.json, result.json), policy_cameras.mp4 (the query frames, head |
chest), policy_trace.jsonl (per query), policy_arrays.npz, policy_server.log / .json. A rollout whose policy views have
grey (splatless) frames is marked invalid (re-run the same seed).

    bwrap --dev-bind / / --unshare-net -- bash -c 'PXR_WORK_THREAD_LIMIT=1 \\
      PYTHONPATH=src:whole_body_controller:whole_body_controller/external_dependencies/unitree_sdk2_python:evaluation/runners:evaluation \\
      .venv_sim/bin/python evaluation/runners/a1_policy_eval.py --policy ACT/a1_b512_s4000 --seed 230000 \\
        --output data/eval/a1_bread_microwave/ACT/a1_b512_s4000/plain/s230000'

Many rollouts: evaluation/eval_queue.py with --runner 'evaluation/runners/a1_policy_eval.py --policy {policy} --seed {seed}
--task-text {task} --output {output}' (A1 plain seeds 230000-230049; the generalization 300: a1_gen_eval.py, seeds
260000-260299).

Dataset replay (--replay-episode E --dataset <A1 LeRobot dataset, untrimmed>): the episode's own seed and start (the
same reset), then each frame takes the episode's recorded SONIC token (the 30 Hz row: the dataset holds no 50 Hz
ticks) and its recorded hand command (--replay-hands cmd: teleop.inspire_*_hand_cmd, the g1_sonic_cmd action;
measured: observation.inspire_*_hand_state); the same stop rules and outputs, plus the deviation from the episode's
recorded simulation states (replay_comparison in policy_result.json). Use the untrimmed export: the stall-trimmed
release jumps over the removed frames. The replay checks the environment and interface before testing a model.
"""
import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np

if __package__:
    from .rigid_live_cameras import GREY_VOID, flat_background_fraction as grey_share
else:
    from rigid_live_cameras import GREY_VOID, flat_background_fraction as grey_share

TASK = 'a1_bread_microwave'
FPS = 30
REPLAN = 12          # rows between queries (b6/b1_policy_eval.py: the real client's 2.5 Hz)
HISTORY_ROWS = 40    # the interface's past_actions rows
SWITCH_TICKS = 25    # 0.5 s of the switch token before the first action
BUDGET_S = 60.       # policy seconds (the standard budget, as b6 / b1; the expert's episodes take 21-28 s)
LIFT_M, LIFT_HOLD_S = .03, .5   # bread_lifted: the centre this far up on every frame of this window
NEAR_M = .10         # bread_at_microwave: the centre within this of the cavity box
FLOOR_Z_M, FLOOR_STOP_S = .3, 2.  # bread_on_floor: centre below this; the episode stops this long after
SUCCESS_RULE = ('tasks/a1_bread_microwave.py run_reward: the bread resting inside the cooking cavity (margin '
                'success.cavity_margin_m), touched by no hand, the door within success.door_tol_deg of its start, desk '
                'and microwave unmoved, standing; judged at every frame')
PLAIN_SEEDS = range(230000, 230050)  # the standard pipeline's plain 50 of A1 (evaluation/README.md)


def parquet_columns(path, names):
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=list(names))
    out = {}
    for n in names:
        col = t[n].combine_chunks()
        out[n] = (col.flatten().to_numpy().reshape(t.num_rows, col.type.list_size).astype(np.float64)
                  if hasattr(col.type, 'list_size') else col.to_numpy())
    return out


def load_replay(args):
    """An A1 dataset episode: its seed, 30 Hz rows (token, hand command or measured openings) and its recorded
    simulation states (pelvis pose, bread pose)."""
    root, ep = Path(args.dataset), args.replay_episode
    meta = {json.loads(l)['episode_index']: json.loads(l) for l in (root/'meta/sim_episodes.jsonl').open()}[ep]
    info = json.loads((root/'meta/info.json').read_text())
    chunk = ep//info['chunks_size']
    hand_cols = (['teleop.inspire_left_hand_cmd', 'teleop.inspire_right_hand_cmd'] if args.replay_hands == 'cmd'
                 else ['observation.inspire_left_hand_state', 'observation.inspire_right_hand_state'])
    rows = parquet_columns(root/f'data/chunk-{chunk:03d}/episode_{ep:06d}.parquet', ['action.motion_token', *hand_cols])
    sim = parquet_columns(root/f'sim/chunk-{chunk:03d}/episode_{ep:06d}.parquet',
                          ['sim.base_pose_world', 'sim.object_pose.objects/bread'])
    return dict(seed=int(meta['seed']), meta=meta, token30=rows['action.motion_token'].astype(np.float32),
                hands=np.c_[rows[hand_cols[0]], rows[hand_cols[1]]].astype(np.float32), sim=sim,
                trimmed='stall_trim_3factor' in meta)


def replay_comparison(track, sim):
    """Deviation of the replay from the episode's recorded simulation states, frame by frame."""
    n = min(len(track), len(sim['sim.base_pose_world']))
    if not n:
        return None
    base = np.array([t['base'] for t in track[:n]])
    bread = np.array([t['bread'] for t in track[:n]])

    def stats(x):
        return dict(mean=round(float(np.mean(x)), 4), max=round(float(np.max(x)), 4), end=round(float(x[-1]), 4))
    return dict(frames=n, base_xy_err_m=stats(np.linalg.norm(base[:, :2] - sim['sim.base_pose_world'][:n, :2], axis=1)),
                bread_err_m=stats(np.linalg.norm(bread - sim['sim.object_pose.objects/bread'][:n, :3], axis=1)))


class Run:
    """One A1 episode and its outputs in ``output``; ``replay``: a loaded dataset episode instead of a policy."""

    def __init__(self, args, output, replay=None):
        self.args, self.output, self.replay = args, Path(output), replay
        self.output.mkdir(parents=True)
        self.seed = replay['seed'] if replay is not None else args.seed
        self.levels = ['L1', 'L3']  # the expert dataset's randomization (a1_gen_eval.py may narrow a level's range)
        self.report = dict(task=TASK, mode='replay' if replay is not None else 'policy', policy=args.policy,
                           seed=self.seed, levels=self.levels, task_text=args.task_text, replan=REPLAN,
                           render_steps=args.render_steps, budget_s=args.budget_s, stages=[],
                           inference_seed=getattr(args, 'inference_seed', None),
                           success_rule=SUCCESS_RULE)
        if replay is not None:
            self.report.update(replay_episode=args.replay_episode, replay_hands=args.replay_hands,
                               dataset=str(args.dataset), randomization_dataset=replay['meta'].get('randomization'))
            if replay['trimmed']:
                self.report['replay_note'] = 'stall-trimmed episode: the replay skips the removed frames'
        self.trace = (self.output/'policy_trace.jsonl').open('x')
        self.frames = dict(state={}, dfx={}, token={})
        self.chunks, self.queries, self.track = [], [], []
        self.env = self.policy = self.recorder = self.cameras = self.writer = None
        self.walls = dict(started=time.monotonic())
        self.seen, self.sent, self.token0 = set(), 0, None
        self.state = dict(k=-1, stop=None, floor_at=None, lift_from=None, lift_frames=0, success_frame=None)
        self.task = dict(max_bread_lift_m=0., max_door_change_deg=0.)

    # hooks (a1_gen_eval.py overrides them for the generalization suite) ---------------------------------------------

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

    def bread_origin(self):
        """The bread body's origin (the pose the dataset's sim.object_pose.objects/bread records)."""
        from humanoid_newton.expert.grasp import object_bodies
        env = self.env
        row = getattr(self, '_bread_row', None)
        if row is None:
            row = self._bread_row = object_bodies(env, env.config['expert']['object'])[0]
        return np.asarray(env.scene.body_q()[row][:3], float)

    # episode --------------------------------------------------------------------------------------------------------

    def setup(self):
        from humanoid_newton.env.registry import load_task
        env = self.env = load_task(TASK, dict(name='policy', output_dir=str(self.output), frame_fps=FPS))
        # the start (the switch, and the standing while the renderer starts) runs before frame 0; the policy budget is
        # counted in policy frames (--budget-s), this is only the task's own sim-time guard
        env.config['episode']['max_duration_s'] = self.args.budget_s + 600.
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
        self.door0 = env.door_deg()

    def start(self):
        """Up to the policy's (the replay's) frame 0: SONIC in streamed motion with the start token."""
        env, scene = self.env, self.env.scene
        if self.replay is None:
            import threading
            import rigid_live_cameras
            from humanoid_newton.rendering.episode_render import VideoWriter
            # The renderer starts in a thread while physics keeps stepping with the robot standing (its held command):
            # OVRTX's first start on an A100 node takes 60-80 s, and SONIC stops ("Lost LowState data connection")
            # when the simulation sends it no state that long. The episode's frame 0 is
            # after this; the standing robot does not move.
            # colour_look_views: each mount's per-view look (robot_cameras.view_colour_look: the LUT fitted to the real
            # D455 videos), which rendering.episode_render applies to every head and chest frame of the A1 dataset;
            # without it the live views are the renderer's raw output (at a dataset episode's own seed and pose, mean
            # |difference| to the dataset's frame 0: head 28 raw / 19 with the look, chest 20 / 9)
            init = dict(metadata=scene.metadata(), first=dict(body_q=scene.body_q()),
                        steps_per_frame=self.args.render_steps, colour_look_views=tuple(rigid_live_cameras.VIEWS))
            from humanoid_newton.rendering.robot_cameras import view_colour_look
            self.report['colour_look'] = {v: view_colour_look(v, TASK)[1] for v in rigid_live_cameras.VIEWS}
            box = {}

            def make():
                try:
                    box['cameras'] = rigid_live_cameras.LiveCameraProcess(self.output/'live_cameras', init)
                except BaseException as error:  # noqa: BLE001 (re-raised below in the main thread)
                    box['error'] = error
            thread = threading.Thread(target=make, daemon=True)
            thread.start()
            waited = 0
            while thread.is_alive():
                env.control_period(1)
                waited += 1
            if 'error' in box:
                raise box['error']
            self.cameras = box['cameras']
            self.report['camera_start_periods'] = waited
            size, views = rigid_live_cameras.SIZE, rigid_live_cameras.VIEWS
            self.writer = VideoWriter(self.output/'policy_cameras.mp4', (size[0]*len(views), size[1]), FPS//REPLAN)
            self.walls['cameras'] = time.monotonic()
        # the switch: SONIC's own current token (the reset left the robot standing in the dataset's start pose)
        token0 = self.token0 = self.sonic_token()
        for i in range(SWITCH_TICKS):
            self.send_token(token0, enter=i < 5)
            env.control_period(1)
        self.walls['switch'] = time.monotonic()

    def watch(self, k):
        """Stage events and stop conditions of policy frame k (the measured state)."""
        env, state, task = self.env, self.state, self.task
        bread = env.bread_position()
        local = env.bread_local(bread)
        touching = env.hands_touching_bread()
        touched = any(touching.values())
        lift = float(bread[2] - self.bread_z0)
        task['max_bread_lift_m'] = max(task['max_bread_lift_m'], round(lift, 4))
        task['max_door_change_deg'] = max(task['max_door_change_deg'], round(abs(env.door_deg() - self.door0), 2))
        if touched:
            self.stage('bread_touched', k, hands=[s for s, v in touching.items() if v])
        if lift >= LIFT_M:
            if state['lift_from'] is None:
                state['lift_from'], state['lift_touched'] = k, touched
            state['lift_frames'] += 1
            if state['lift_frames'] >= int(LIFT_HOLD_S*FPS) and state['lift_touched']:
                self.stage('bread_lifted', state['lift_from'])
        else:
            state['lift_from'], state['lift_frames'] = None, 0
        if 'bread_lifted' in self.seen and env.in_cavity(local, NEAR_M):
            self.stage('bread_at_microwave', k, local_m=local.round(3).tolist())
        if env.in_cavity(local) and not touched:
            self.stage('bread_placed', k, local_m=local.round(3).tolist())
        if bread[2] < FLOOR_Z_M and not env.in_cavity(local):
            if state['floor_at'] is None:
                state['floor_at'] = k
                self.stage('bread_on_floor', k, z_m=round(float(bread[2]), 3))
            if k - state['floor_at'] >= int(FLOOR_STOP_S*FPS):
                state['stop'] = 'bread on the floor'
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
        meta, out = self.policy.predict(frame=k, history_frame=k, current=images, history=images,
                                        state=self.frames['state'][k], past_actions=past, history_valid=valid,
                                        seed=(self.args.inference_seed if self.args.inference_seed is not None
                                              else self.seed*100000 + k))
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
        self.recorder = EpisodeRecorder(self.output/'episode', task_id=TASK, config_name=self.report['mode'],
                                        seed=self.seed, levels=self.levels)
        self.recorder.begin(env)
        self.bread_z0 = float(env.bread_position()[2])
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
                self.track.append(dict(base=[*map(float, position), *map(float, quat)], bread=self.bread_origin().tolist()))
            self.watch(k)
            if state['stop']:
                return
            if k >= int(round(self.args.budget_s*FPS)) - 1:
                state['stop'] = 'budget'
                return
            if replay is not None and k >= len(replay['token30']) - 1:
                state['stop'] = 'replay end'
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
                rows = len(replay['token30'])
                token = replay['token30'][min(k, rows - 1)]
                hands = np.clip(replay['hands'][min(k, rows - 1)], 0., 1.)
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
                success = bool(env.run_reward())
                report.update(success=success, task_success=success, reward=env.reward.summary(),
                              score=float(env.get_score()),
                              success_time_s=(round(self.state['success_frame']/FPS, 3)
                                              if self.state['success_frame'] is not None else None),
                              episode_s=round(max(self.state['k'], 0)/FPS, 3), sim_time_s=float(env.scene.sim_time_s),
                              task=dict(self.task, bread_local_m=env.bread_local().round(3).tolist(),
                                        door_deg=round(env.door_deg(), 2)),
                              furniture_contacts=getattr(env, 'furniture_contacts', {}),
                              timing=env.timing_summary(), notices=list(env.notices))
            except Exception as error:  # still write what was recorded
                report['reward_error'] = f'{type(error).__name__}: {error}'
            if self.recorder is not None:
                self.recorder.finish(dict(success=report.get('success'), stop_reason=report.get('stop_reason'),
                                          notices=report.get('notices', [])))
        if self.replay is not None:
            report['replay_comparison'] = replay_comparison(self.track, self.replay['sim'])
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
    p.add_argument('--seed', type=int, help='closed loop: the episode seed (L1 + L3 start); A1 plain seeds 230000-230049')
    p.add_argument('--task-text', default=None, help="the policy's instruction (default: the task config's)")
    p.add_argument('--budget-s', type=float, default=BUDGET_S, help='policy seconds (default %(default)s)')
    p.add_argument('--inference-seed', type=int, help="the policy's sampling seed on every query (the fixed suites: "
                   'evaluation/task_suites/run_suite.py sets it from the case; default seed * 100000 + frame)')
    p.add_argument('--render-steps', type=int, default=8, help='renderer steps per query frame after the first')
    p.add_argument('--replay-episode', type=int, help='replay this episode of --dataset instead of a policy')
    p.add_argument('--dataset', help='replay: an A1 LeRobot dataset folder (the untrimmed export)')
    p.add_argument('--replay-hands', choices=('cmd', 'measured'), default='cmd',
                   help='replay: the hand command (cmd: teleop.inspire_*_hand_cmd, the g1_sonic_cmd action) or the '
                        'measured openings')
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
        args.task_text = load_task_config(TASK)['instruction']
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
