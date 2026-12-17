"""Closed-loop test of a policy on task a4 (walk to the drying rack by the window and take the hanging garment down;
scene sharpa90_laundry_075), and the replay of an episode of its expert dataset through the same interface. The
evaluation interface's simulation side for a4, built from b16_policy_eval.py (itself b1's and b6's), its replay from
a9_policy_eval.py: a registered policy (evaluation/policy/<Policy>/deploy.yml, served by evaluation/serve_policy.py,
or the shared server of evaluation/eval_queue.py through HB_POLICY_SERVER_DIR) drives the G1 + INSPIRE in the task's
own environment.

Episode (`tasks/a4.py`, `configs/tasks/a4.yaml`): `reset(seed, L1 L3)` places the rack (L1: +-5 cm, +-30 deg, the
garment with it) and the robot's start (L3: +-15 cm, +-20 deg), the production's randomization: a seed gives the start
a collected episode of that seed has. The reset brings both arms to the ready posture with both hands open (thumbs
opposed) and stands until stable for 5 s, then the episode's clock starts: the dataset's frame 0 is that standing
pose (the stall trim keeps its last ready frame). SONIC then enters streamed motion with its own current token
(g1_debug) for 0.5 s, and the policy starts at its frame 0 (30 fps, the dataset's rate):

- at a query frame (every REPLAN frames, earlier when the chunk is shorter) physics pauses, the head and chest views
  render (garment_live_cameras.py: rigid_live_cameras' stage, 640 x 480, the project's splat profile, the mounts'
  colour LUT as the dataset videos have it, the garment as the offline renderer's linen mesh from the live particles)
  and the policy gets them with state44 (body 29, measured INSPIRE openings 6 + 6, projected gravity) and the
  executed rows before the frame (token, measured openings); the request's sampling seed is seed * 100000 + frame, or
  with --inference-seed that one seed on every query (the fixed suites' rule, evaluation/task_suites: 42-391);
- each 20 ms SONIC tick takes its frame's chunk row (ZMQ protocol v4): token 64, and the row's hands (the contract
  g1_sonic_cmd: the commanded INSPIRE openings) as the hand command (RobotManager.set_hands).

The grip pin (--grip-pin): the garment runtime pins the pinched cloth to the palm once a closed hand has held it
through its checks (engine/home_soft/garment.py). The default leaves it as the task's configuration has it, which is
the environment the a4 data were collected in (the pin on); a dataset replay needs it so (the recorded hand does not hold the registered garment
without it). Policy evaluations run without the grip pin: `--grip-pin off`
runs that; with one-way cloth coupling a closing hand squeezes the fabric out and a garment off its hook slips out of
the hand. With the pin the judgement is the task's own run_reward; without it "held in the hand"
is the runtime's enclosure (the right hand closed with the cloth between thumb or palm and a finger at its latest
check), since the task's held_by() is the pin.

The episode is judged at every frame and ends at the first frame of success, at the budget (--budget-s, 60 policy
seconds: the standard pipeline's; the training episodes take 10-14 s), 2 s after the garment lies on the floor or the rack
falls, or when the robot falls. Stage events, each at its first frame: garment_woke (a hand within the runtime's 10 cm),
hand_at_garment (a hand body within AT_GARMENT_M of a garment particle), garment_enclosed (a closed hand with the
cloth between thumb or palm and a finger, the runtime's check), garment_pinned (the grip pin holds it), garment_off_rack
(its top has left the hook's branch), garment_held_off (off the rack and held: pinned to the right hand, or enclosed by
it without the pin), success; garment_on_floor, rack_fallen, robot_fell when they happen.

Outputs (as b16_policy_eval.py): policy_result.json (written last: eval_queue.py's completion mark), episode/ (the
recorder's states.jsonl, frames.jsonl, garment_states.npz, metadata.json, result.json), policy_cameras.mp4 (the query
frames, head | chest, as the policy saw them), policy_trace.jsonl (per query), policy_arrays.npz, policy_server.log /
.json. A rollout whose policy views have grey (splatless) frames is marked invalid (re-run the same seed).

    bwrap --dev-bind / / --unshare-net -- bash -c 'PXR_WORK_THREAD_LIMIT=1 \\
      PYTHONPATH=src:whole_body_controller:whole_body_controller/external_dependencies/unitree_sdk2_python:evaluation/runners:evaluation \\
      .venv_sim/bin/python evaluation/runners/a4_policy_eval.py --policy <Policy>/<checkpoint> --seed 230000 \\
        --output data/eval/a4/<Policy>/<checkpoint>/check/s230000'

Many rollouts: evaluation/eval_queue.py with --runner 'evaluation/runners/a4_policy_eval.py --policy {policy} --seed {seed}
--task-text {task} --output {output}' (a4 plain seeds 230000 up: the production's own randomization, seeds no
collected episode has: the collections used 1000-1191 and 2000-2383). evaluation/runners/task_data/a4/tools/policy_eval/README.md is
the quick start.

Dataset replay (--replay-episode E --dataset <dataset>): the interface's check with the training data. The episode's
own seed, so the reset draws the episode's start again (compared with the dataset's record: start_matches_dataset);
after the same 0.5 s switch each frame's ticks take that row's action as a policy's would be taken: the recorded
token and the recorded commanded openings (the contract's action76), open loop. The last row is held up to
REPLAY_HOLD_S; same judgement, stop rules and outputs, plus:
- replay_comparison: the deviation from the episode's recorded simulation states, frame by frame (pelvis, joints,
  rack), and when the episode succeeded against the record;
- observation_check (unless --no-views): at every query frame the views rendered for the policy against the
  dataset's video frame of that row (mean absolute difference, mean colour) and state44 against the recorded one;
  replay_views.mp4 shows them (top: rendered now, bottom: the dataset's);
- shadow_policy (with --policy): the policy is asked at every query frame, once with the interface's observation and
  once with the dataset's own frame and state of that row, and both answers are compared with the recorded rows
  (its answers are not executed). An interface whose observations are the training data's gives both the same error.
"""
import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np

FPS = 30
REPLAN = 12          # rows between queries (b6_policy_eval.py: the real client's 2.5 Hz)
HISTORY_ROWS = 40    # the interface's past_actions rows
SWITCH_TICKS = 25    # 0.5 s of the switch token before the first action
BUDGET_S = 60.       # policy seconds (the standard evaluation pipeline's)
AT_GARMENT_M = .04   # hand_at_garment: a hand body this near a garment particle
FLOOR_TOP_M, STOP_AFTER_S = .30, 2.  # garment_on_floor: its highest point below this; the episode stops this long
                                     # after it lies there or the rack has fallen
REPLAY_HOLD_S = 3.   # replay: the last row held at most this long
GREY_VOID, VOID_GREY, GREY_RANGE = .3, 162, 30  # a view with more than this share on one flat grey has no splats
VIDEO_KEYS = dict(ego_view='observation.images.ego_view', chest='observation.images.chest')
RACK_COLUMN = 'sim.object_pose.objects/clothes_rack/EKRAR'  # the sim sidecar's rack pose (x y z qw qx qy qz)
SIDE = 'right'       # the hand of the task's judgement (success.hand)


def success_rule(pin):
    if pin:
        return ('tasks/a4.py run_reward (the garment off the rack, held by the right hand: the grip pin, its lowest '
                'point 5 cm above the floor, the rack within 10 deg of upright, standing); judged at every frame')
    return ('tasks/a4.py run_reward with "held" = the right hand enclosing the cloth (the runtime\'s check: closed, '
            'the cloth between thumb or palm and a finger), no grip pin; judged at every frame')


def grey_share(image):
    """Share of the frame on the renderer's flat background grey: the fullest three neighbouring levels among its
    neutral pixels near VOID_GREY (evaluation/runners/task_data/a9/tools/splat_check.py, the check a4's dataset videos passed)."""
    a = np.asarray(image, int)
    neutral = (np.abs(a[..., 0] - a[..., 1]) < 4) & (np.abs(a[..., 1] - a[..., 2]) < 4)
    levels = a[..., 0][neutral & (np.abs(a[..., 0] - VOID_GREY) <= GREY_RANGE)]
    counts = np.bincount(levels - (VOID_GREY - GREY_RANGE), minlength=2*GREY_RANGE + 1)
    return float(np.convolve(counts, np.ones(3, int), 'same').max()/a[..., 0].size)


def parquet_columns(path, names):
    import pyarrow.parquet as pq
    table = pq.read_table(path, columns=list(names))
    return {name: np.asarray(table[name].to_pylist(), np.float64) for name in names}


def video_frames(path):
    import av
    with av.open(str(path)) as container:
        return np.stack([frame.to_ndarray(format='rgb24') for frame in container.decode(video=0)])


def stats(values):
    values = np.asarray(values, float)
    return dict(mean=round(float(values.mean()), 4), max=round(float(values.max()), 4), end=round(float(values[-1]), 4))


def load_replay(dataset, ep, views=True):
    """A dataset episode: its seed and randomization, its 30 Hz rows (the contract's action76 and state44), its
    recorded simulation states (the sim sidecar) and, with ``views``, its two dataset videos decoded."""
    d = Path(dataset)
    info = json.loads((d/'meta/info.json').read_text())
    meta = {row['episode_index']: row for row in map(json.loads, (d/'meta/sim_episodes.jsonl').open())}[ep]
    where = dict(episode_chunk=ep//int(info.get('chunks_size', 1000)), episode_index=ep)
    rows = parquet_columns(d/info['data_path'].format(**where), [
        'action.motion_token', 'teleop.inspire_left_hand_cmd', 'teleop.inspire_right_hand_cmd', 'observation.state',
        'observation.inspire_left_hand_state', 'observation.inspire_right_hand_state', 'observation.projected_gravity'])
    sim = parquet_columns(d/'sim'/Path(info['data_path'].format(**where)).relative_to('data'),
                          ['sim.base_pose_world', 'sim.success', RACK_COLUMN])
    out = dict(seed=int(meta['seed']), levels=list(meta.get('levels') or ['L1', 'L3']), meta=meta,
               action=np.c_[rows['action.motion_token'], rows['teleop.inspire_left_hand_cmd'],
                            rows['teleop.inspire_right_hand_cmd']].astype(np.float32),
               state44=np.c_[rows['observation.state'][:, :29], rows['observation.inspire_left_hand_state'],
                             rows['observation.inspire_right_hand_state'],
                             rows['observation.projected_gravity']].astype(np.float32),
               sim=dict(base=sim['sim.base_pose_world'], rack=sim[RACK_COLUMN], success=sim['sim.success'] > .5))
    if views:
        out['video'] = {view: video_frames(d/info['video_path'].format(video_key=key, **where))
                        for view, key in VIDEO_KEYS.items()}
        short = {view: len(frames) for view, frames in out['video'].items() if len(frames) != len(out['action'])}
        if short:
            raise SystemExit(f'episode {ep}: {len(out["action"])} rows, decoded video frames {short}')
    return out


def chunk_error(predicted, rows):
    """A predicted chunk against the recorded rows of its frames: the token's RMSE and cosine, the hands' largest
    difference (openings, 0..1)."""
    n = min(len(predicted), len(rows))
    if n == 0:
        return None
    p, r = np.asarray(predicted[:n], float), np.asarray(rows[:n], float)
    cos = (p[:, :64]*r[:, :64]).sum(1)/(np.linalg.norm(p[:, :64], axis=1)*np.linalg.norm(r[:, :64], axis=1) + 1e-9)
    return dict(rows=n, token_rmse=float(np.sqrt(((p[:, :64] - r[:, :64])**2).mean())), token_cos=float(cos.mean()),
                hand_abs_max=float(np.abs(p[:, 64:76] - r[:, 64:76]).max()))


class Run:
    """One a4 episode and its outputs in ``output``; ``replay``: a loaded dataset episode instead of a policy."""

    def __init__(self, args, output, replay=None):
        self.args, self.output, self.replay = args, Path(output), replay
        self.output.mkdir(parents=True)
        self.seed = replay['seed'] if replay is not None else args.seed
        self.levels = list(replay['levels']) if replay is not None else ['L1', 'L3']  # the production's (a4.yaml)
        self.pin_option = args.grip_pin                       # config | on | off
        self.pin = args.grip_pin != 'off'                     # confirmed from the built scene in setup()
        self.views = replay is None or not args.no_views
        self.report = dict(task='a4', mode='replay' if replay is not None else 'policy', policy=args.policy,
                           seed=self.seed, levels=self.levels, task_text=args.task_text, grip_pin_option=args.grip_pin,
                           replan=REPLAN, render_steps=args.render_steps, budget_s=args.budget_s, frame_fps=FPS,
                           stages=[], inference_seed=getattr(args, 'inference_seed', None))
        if replay is not None:
            self.report.update(replay_episode=args.replay_episode, dataset=str(args.dataset), rows=len(replay['action']),
                               randomization_dataset=replay['meta'].get('randomization', {}).get('values'))
        self.trace = (self.output/'policy_trace.jsonl').open('x')
        self.frames = dict(state={}, dfx={}, token={})
        self.chunks, self.queries, self.track, self.observed, self.shadow = [], [], [], [], []
        self.env = self.policy = self.recorder = self.cameras = self.writer = self.pair_writer = None
        self.walls = dict(started=time.monotonic())
        self.seen, self.sent, self.token0 = set(), 0, None
        self.state = dict(k=-1, stop=None, floor_at=None, fallen_at=None, success_frame=None)
        self.task = dict(min_hand_to_garment_m=9., max_rack_moved_m=0., max_rack_tilt_deg=0., max_pinned=0)

    # hooks (a generalization runner overrides them) -------------------------------------------------------------------

    def configure(self, env):
        """The loaded task before its scene builds: with --grip-pin on / off the grip pin so on every garment (the
        default leaves the task's configuration: the collection's environment)."""
        if self.pin_option != 'config':
            for garment in env.config['layout'].get('add_garments', []):
                garment['grip_pin'] = self.pin_option == 'on'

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

    def judge(self):
        """(success, checks): the task's checks, "held" as the grip pin (on) or the right hand's enclosure (off)."""
        from humanoid_newton.tasks.a4 import GarmentView as Garment
        env = self.env
        off, held, clear, upright, standing = env._checks()
        enclosed = SIDE in Garment(env).enclosed_by()
        holds = held if self.pin else enclosed
        checks = dict(off_rack=bool(off), held=bool(holds), pinned_right=bool(held), enclosed_right=bool(enclosed),
                      off_floor=bool(clear), rack_upright=bool(upright), standing=bool(standing))
        return all((off, holds, clear, upright, standing)), checks

    # episode --------------------------------------------------------------------------------------------------------

    def setup(self):
        from humanoid_newton.env.registry import load_task
        env = self.env = load_task('a4', dict(name=self.report['mode'], output_dir=str(self.output), frame_fps=FPS))
        env.config['episode']['max_duration_s'] = self.args.budget_s + 15.
        self.configure(env)
        if self.args.policy is not None:
            from policy_client import PolicyClient
            self.policy = PolicyClient(self.output, policy=self.args.policy, task=self.args.task_text)  # before SONIC
            self.report['policy_server'] = self.policy.report
            self.walls['policy'] = time.monotonic()
            # Load the camera and video backends before SONIC starts its state heartbeat.
            import av  # noqa: F401
            import rigid_live_cameras  # noqa: F401
            import humanoid_newton.rendering.episode_render  # noqa: F401
            import garment_live_cameras  # noqa: F401
            gc.collect()
        env.setup()
        self.walls['setup'] = time.monotonic()
        env.reset(self.seed, self.levels)
        self.walls['reset'] = time.monotonic()
        randomization = env.episode['randomization']
        self.report['randomization'] = randomization['values']
        self.report['robot_start'] = randomization.get('robot_start')
        self.report['start_standing'] = randomization.get('start_standing')
        pins = {g.name: bool(g.grip_pin) for g in env.scene.garments.garments}
        self.pin = all(pins.values())
        self.report.update(grip_pin_garments=pins, grip_pin=self.pin, success_rule=success_rule(self.pin))
        if self.replay is not None:  # the same seed must draw the dataset episode's start
            recorded = self.replay['meta'].get('randomization', {}).get('values') or {}
            pairs = [(randomization['values'].get('L3', {}).get(key), recorded.get('L3', {}).get(key))
                     for key in ('dx_m', 'dy_m', 'dyaw_deg')]
            pairs += [(randomization['values'].get('L1', {}).get('clothes_rack', {}).get(key),
                       recorded.get('L1', {}).get('clothes_rack', {}).get(key)) for key in ('dx_m', 'dy_m', 'dyaw_deg')]
            known = [(a, b) for a, b in pairs if a is not None and b is not None]
            worst = max((abs(float(a) - float(b)) for a, b in known), default=None)
            self.report['start_matches_dataset'] = dict(compared=len(known), of=len(pairs), max_abs_difference=worst,
                                                        equal=len(known) == len(pairs) and worst < 1e-9)

    def start(self):
        """Up to the policy's (the replay's) frame 0: the live cameras, SONIC in streamed motion with its own token."""
        env, robot, scene = self.env, self.env.robot, self.env.scene
        if self.views:
            from garment_live_cameras import GarmentLiveCameras, garment_frames
            from rigid_live_cameras import SIZE, VIEWS, LiveCameraProcess
            from humanoid_newton.rendering.episode_render import VideoWriter
            self.cameras = LiveCameraProcess(self.output/'live_cameras', dict(
                metadata=scene.metadata(), first=dict(body_q=scene.body_q(), garments=garment_frames(scene)),
                steps_per_frame=self.args.render_steps, colour_look_views=VIEWS), camera_class=GarmentLiveCameras)
            self.writer = VideoWriter(self.output/'policy_cameras.mp4', (SIZE[0]*len(VIEWS), SIZE[1]), FPS//REPLAN)
            if self.replay is not None:
                self.pair_writer = VideoWriter(self.output/'replay_views.mp4', (SIZE[0]*len(VIEWS), SIZE[1]*2),
                                               FPS//REPLAN)
            self.walls['cameras'] = time.monotonic()
        token0 = self.token0 = self.sonic_token()
        if self.replay is not None:  # the first row's hands before the first tick (the reset left them so already)
            hands = np.clip(self.replay['action'][0, 64:76], 0., 1.)
            robot.set_hands(left=hands[:6], right=hands[6:])
        for i in range(SWITCH_TICKS):
            self.send_token(token0, enter=i < 5)
            env.control_period(1)
        self.walls['switch'] = time.monotonic()

    def watch(self, k):
        """Stage events and stop conditions of policy frame k (the measured state)."""
        from humanoid_newton.tasks.a4 import GarmentView as Garment
        env, state, task = self.env, self.state, self.task
        garment = Garment(env)
        points = garment.points()
        rack = env._rack_state()
        hands = np.asarray(env.scene.body_q(), float)[env.scene.garments.hand_bodies, :3]
        near = float(np.min(np.linalg.norm(points[:, None] - hands[None], axis=2))) if len(hands) else 9.
        task['min_hand_to_garment_m'] = min(task['min_hand_to_garment_m'], round(near, 4))
        task['max_rack_moved_m'] = max(task['max_rack_moved_m'], round(float(rack.get('moved_m', 0.)), 4))
        task['max_rack_tilt_deg'] = max(task['max_rack_tilt_deg'], round(float(rack.get('tilt_deg', 0.)), 2))
        task['max_pinned'] = max(task['max_pinned'], garment.pinned())
        if garment.state != 'frozen':
            self.stage('garment_woke', k)
        if near <= AT_GARMENT_M:
            self.stage('hand_at_garment', k, distance_m=round(near, 3))
        enclosed = garment.enclosed_by()
        if enclosed:
            self.stage('garment_enclosed', k, hands=sorted(enclosed))
        if garment.held_by() is not None:
            self.stage('garment_pinned', k, hand=garment.held_by(), particles=garment.pinned())
        off = garment.state == 'free'
        if off:
            self.stage('garment_off_rack', k)
            if (garment.held_by() == SIDE) if self.pin else (SIDE in enclosed):
                self.stage('garment_held_off', k)
            if float(points[:, 2].max()) < FLOOR_TOP_M:
                if state['floor_at'] is None:
                    state['floor_at'] = k
                    self.stage('garment_on_floor', k, highest_m=round(float(points[:, 2].max()), 3))
                if k - state['floor_at'] >= int(STOP_AFTER_S*FPS):
                    state['stop'] = 'garment on the floor'
            else:
                state['floor_at'] = None
        if float(rack.get('tilt_deg', 0.)) > float(env.config['success']['rack_tilt_max_deg']):
            if state['fallen_at'] is None:
                state['fallen_at'] = k
                self.stage('rack_fallen', k, tilt_deg=round(float(rack['tilt_deg']), 1))
            if k - state['fallen_at'] >= int(STOP_AFTER_S*FPS):
                state['stop'] = 'rack fallen'
        if k > 0 and off:
            success, checks = self.judge()
            if success:
                state['success_frame'] = k
                self.stage('success', k, **checks)
                state['stop'] = 'success'

    def render(self, k):
        """The policy's views of frame k as the policy gets them, written to policy_cameras.mp4."""
        from rigid_live_cameras import VIEWS
        frame = dict(index=k, body_q=self.env.scene.body_q(),
                     particle_q=np.asarray(self.env.scene.host('particle_q'), np.float32).copy())
        images = self.cameras.render(frame, timeout_s=900. if k == 0 else 300.)
        grey = max(grey_share(images[v]) for v in VIEWS)  # on the rendered views, before any image condition
        images = {v: self.post_image(v, images[v], k) for v in VIEWS}
        self.writer.write(np.concatenate([images[v] for v in VIEWS], axis=1))
        if grey > GREY_VOID:
            self.report.setdefault('grey_frames', []).append(dict(frame=k, share=round(grey, 2)))
        return images, grey

    def predict(self, k, images, state, seed_frame):
        past = np.zeros((HISTORY_ROWS, 76), np.float32)
        valid = np.zeros(HISTORY_ROWS, np.float32)
        for row, f in enumerate(range(k - HISTORY_ROWS, k)):
            if f in self.frames['token'] and f in self.frames['dfx']:
                past[row], valid[row] = np.r_[self.frames['token'][f], self.frames['dfx'][f]], 1.
        t0 = time.monotonic()
        fixed = getattr(self.args, 'inference_seed', None)
        meta, out = self.policy.predict(frame=k, history_frame=k, current=images, history=images, state=state,
                                        past_actions=past, history_valid=valid,
                                        seed=fixed if fixed is not None else self.seed*100000 + seed_frame)
        rows = int(meta['execution_steps'])
        return np.asarray(out['action'], np.float32)[:rows], dict(
            execution_steps=rows, wall_s=round(time.monotonic() - t0, 3), head_s=meta.get('head_s'),
            history_rows=int(valid.sum()))

    def query(self, k, chunk):
        """Closed loop: the policy's chunk from frame k's observation."""
        images, grey = self.render(k)
        action, entry = self.predict(k, images, self.frames['state'][k], k)
        entry = dict(frame=k, **entry, grey=round(grey, 3), pelvis=self.env.robot.pelvis_pose()[0].round(3).tolist())
        self.queries.append(entry)
        self.trace.write(json.dumps(entry, default=float) + '\n')
        self.chunks.append((k, action.copy()))
        chunk.update(start=k, action=action, next=k + max(1, min(REPLAN, len(action))))

    def check_observation(self, k, chunk):
        """Replay: frame k's observation as the interface gives it against the dataset's row k, and (with a policy)
        the policy's answer to each against the recorded rows; nothing of it is executed."""
        from rigid_live_cameras import VIEWS
        ep = self.replay
        chunk['next'] = k + REPLAN
        if k >= len(ep['action']):
            return
        images, grey = self.render(k)
        recorded = {v: ep['video'][v][k] for v in VIEWS}
        self.pair_writer.write(np.concatenate([np.concatenate([images[v] for v in VIEWS], axis=1),
                                               np.concatenate([recorded[v] for v in VIEWS], axis=1)], axis=0))
        live_state, data_state = self.frames['state'][k], ep['state44'][k]
        entry = dict(frame=k, grey=round(grey, 3), grey_dataset=round(max(grey_share(recorded[v]) for v in VIEWS), 3),
                     state_abs_max=dict(
            body_rad=float(np.abs(live_state[:29] - data_state[:29]).max()),
            hands=float(np.abs(live_state[29:41] - data_state[29:41]).max()),
            gravity=float(np.abs(live_state[41:44] - data_state[41:44]).max())))
        for v in VIEWS:
            a, b = images[v].astype(float), recorded[v].astype(float)
            entry[v] = dict(mean_abs_difference=round(float(np.abs(a - b).mean()), 2),
                            mean_rgb_live=a.reshape(-1, 3).mean(0).round(1).tolist(),
                            mean_rgb_dataset=b.reshape(-1, 3).mean(0).round(1).tolist())
        if self.policy is not None:
            rows = ep['action'][k:]
            live, timing = self.predict(k, images, live_state, k)
            data, _ = self.predict(k, recorded, data_state, k)  # the same sampling seed: only the observation differs
            entry['shadow'] = dict(timing, live=chunk_error(live, rows), dataset=chunk_error(data, rows),
                                   live_vs_dataset=chunk_error(live, data))
            self.chunks.append((k, live.copy()))
            self.shadow.append(entry['shadow'])
        self.observed.append(entry)
        self.queries.append(dict(frame=k))
        self.trace.write(json.dumps(entry, default=float) + '\n')

    def play(self):
        from humanoid_newton.collect.recorder import EpisodeRecorder
        from humanoid_newton.env.task_env import EpisodeTimeout, ExpertFailure
        from humanoid_newton.tasks.a4 import GarmentView as Garment
        from humanoid_newton.expert.grasp import object_bodies
        from humanoid_newton.tasks.a4 import RACK
        from policy_client import state44
        env, robot, state, replay = self.env, self.env.robot, self.state, self.replay
        self.recorder = EpisodeRecorder(self.output/'episode', task_id='a4', config_name=self.report['mode'],
                                        seed=self.seed, levels=self.levels)
        self.recorder.begin(env)
        self.start()
        env.stage = self.report['mode']
        start_frame = env._frame_index + 1
        chunk = dict(start=None, action=None, next=0)
        last = len(replay['action']) - 1 if replay is not None else None
        rack_body = object_bodies(env, RACK)[0]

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
                garment = Garment(env)
                self.track.append(dict(base=[*map(float, position), *map(float, quat)],
                                       body_q=np.asarray(obs['body_q'], float)[:29].tolist(),
                                       rack=np.asarray(env.scene.body_q()[rack_body], float)[:3].tolist(),
                                       garment=garment.state, held_by=garment.held_by()))
            self.watch(k)
            if state['stop']:
                return
            if replay is not None and k >= last + int(REPLAY_HOLD_S*FPS):
                state['stop'] = f'end of the episode (the last row held {REPLAY_HOLD_S:g} s)'
                return
            if k >= int(round(self.args.budget_s*FPS)) - 1:
                state['stop'] = 'budget'
                return
            if k == chunk['next']:
                if replay is None:
                    self.query(k, chunk)
                elif self.views:
                    self.check_observation(k, chunk)

        env.on_frame.append(on_frame)
        gc.freeze()
        gc.disable()  # a full collection can starve SONIC's LowState heartbeat (b6_policy_eval.py)
        while not state['stop']:
            k = max(state['k'], 0)
            if replay is not None:
                row = replay['action'][min(k, last)]
                token, hands = row[:64], np.clip(row[64:76], 0., 1.)
            elif chunk['action'] is None:  # frame 0 not emitted yet: the switch token, hands as they are
                token, hands = self.token0, None
            else:
                row = int(np.clip(k - chunk['start'], 0, len(chunk['action']) - 1))
                token, hands = chunk['action'][row, :64], np.clip(chunk['action'][row, 64:76], 0., 1.)
            if state['k'] >= 0:
                self.frames['token'][k] = np.asarray(token, np.float32)
            self.send_token(token)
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

    def replay_comparison(self):
        """Deviation of the replay from the episode's recorded simulation states, frame by frame (the frames the
        episode has), and when the garment came off the rack and the episode succeeded in each."""
        sim, track = self.replay['sim'], self.track
        n = min(len(track), len(sim['base']))
        if not n:
            return None
        base = np.array([t['base'] for t in track[:n]])
        body = np.array([t['body_q'] for t in track[:n]])
        rack = np.array([t['rack'] for t in track[:n]])

        def first(flags):
            hits = np.flatnonzero(np.asarray(flags))
            return int(hits[0]) if len(hits) else None
        return dict(frames=n, replay_frames=len(track),
                    base_xy_err_m=stats(np.linalg.norm(base[:, :2] - sim['base'][:n, :2], axis=1)),
                    base_xy_err_first_frame_m=round(float(np.linalg.norm(base[0, :2] - sim['base'][0, :2])), 4),
                    body_q_err_rad=stats(np.abs(body - self.replay['state44'][:n, :29]).max(1)),
                    body_q_err_first_frame_rad=round(float(np.abs(body[0] - self.replay['state44'][0, :29]).max()), 4),
                    rack_err_m=stats(np.linalg.norm(rack - sim['rack'][:n, :3], axis=1)),
                    garment_off_rack_frame=first([t['garment'] == 'free' for t in track]),
                    garment_pinned_frame=first([t['held_by'] is not None for t in track]),
                    success_frame=dict(dataset=first(sim['success']), replay=self.state['success_frame']))

    def observation_summary(self):
        from rigid_live_cameras import VIEWS
        rows = self.observed
        if not rows:
            return None
        out = dict(query_frames=len(rows), grey_max=dict(live=max(r['grey'] for r in rows),
                                                         dataset=max(r['grey_dataset'] for r in rows)),
                   state_abs_max={key: round(max(r['state_abs_max'][key] for r in rows), 4)
                                  for key in ('body_rad', 'hands', 'gravity')},
                   state_abs_max_first_frame={key: round(rows[0]['state_abs_max'][key], 4)
                                              for key in ('body_rad', 'hands', 'gravity')})
        for v in VIEWS:
            out[v] = dict(mean_abs_difference=stats([r[v]['mean_abs_difference'] for r in rows]),
                          mean_abs_difference_first_frame=rows[0][v]['mean_abs_difference'],
                          mean_rgb_live=np.mean([r[v]['mean_rgb_live'] for r in rows], 0).round(1).tolist(),
                          mean_rgb_dataset=np.mean([r[v]['mean_rgb_dataset'] for r in rows], 0).round(1).tolist())
        return out

    def shadow_summary(self):
        rows = [r for r in self.shadow if r['live'] is not None]
        if not rows:
            return None
        return dict(queries=len(rows), **{
            source: {key: round(float(np.mean([r[source][key] for r in rows])), 4)
                     for key in ('token_rmse', 'token_cos', 'hand_abs_max')}
            for source in ('live', 'dataset', 'live_vs_dataset')})

    def finish(self):
        """policy_result.json (last: the queue's completion mark) and the other outputs, also after an error."""
        report, walls, env = self.report, self.walls, self.env
        gc.enable()
        walls['ended'] = time.monotonic()
        if env is not None and env.scene is not None:
            try:
                success = self.state['success_frame'] is not None
                _, checks = self.judge()
                report.update(success=success, task_success=success, checks_at_end=checks,
                              run_reward_at_end=bool(env.run_reward()), reward=env.reward.summary(),
                              score=float(env.get_score()),
                              success_time_s=(round(self.state['success_frame']/FPS, 3)
                                              if self.state['success_frame'] is not None else None),
                              episode_s=round(max(self.state['k'], 0)/FPS, 3), sim_time_s=float(env.scene.sim_time_s),
                              task=dict(self.task, garment_end=env._garment_state(), rack_end=env._rack_state()),
                              garment_events=env.scene.garments.events[-20:],
                              timing=env.timing_summary(), notices=list(env.notices))
            except Exception as error:  # still write what was recorded
                report['reward_error'] = f'{type(error).__name__}: {error}'
            if self.recorder is not None:
                self.recorder.finish(dict(success=report.get('success'), stop_reason=report.get('stop_reason'),
                                          notices=report.get('notices', [])))
            if self.replay is not None:
                try:
                    report['replay_comparison'] = self.replay_comparison()
                    report['observation_check'] = self.observation_summary()
                    report['shadow_policy'] = self.shadow_summary()
                except Exception as error:
                    report['replay_error'] = f'{type(error).__name__}: {error}'
        if report.get('grey_frames'):
            report['invalid'] = f"grey policy views at {len(report['grey_frames'])} query frame(s): re-run the seed"
        report['wall_s'] = {k: round(v - walls['started'], 1) for k, v in walls.items()}
        report['queries'] = len(self.queries)
        if self.cameras is not None:
            report['mean_render_s'] = round(float(np.mean(self.cameras.render_seconds or [0.])), 3)
        self.trace.close()
        for closer in (self.writer.close if self.writer is not None else None,
                       self.pair_writer.close if self.pair_writer is not None else None,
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
            width = max((len(a) for _, a in chunks), default=16)  # a chunk cut by the episode's end is padded
            np.savez_compressed(self.output/'policy_arrays.npz', frame=np.array(order),
                                state44=np.stack([frames['state'][f] for f in order]),
                                dfx12=np.stack([frames['dfx'][f] for f in order]),
                                token=np.stack([frames['token'].get(f, np.full(64, np.nan, np.float32)) for f in order]),
                                query_frame=np.array([f for f, _ in chunks]),
                                chunk=(np.stack([np.pad(a, ((0, width - len(a)), (0, 0)), constant_values=np.nan)
                                                 for _, a in chunks]) if chunks else np.zeros((0, 16, 76))))
        (self.output/'policy_result.json').write_text(json.dumps(report, indent=1, default=float))
        print(json.dumps({k: report.get(k) for k in (
            'success', 'success_time_s', 'stop_reason', 'invalid', 'queries', 'grip_pin', 'task',
            'start_matches_dataset', 'replay_comparison', 'observation_check', 'shadow_policy', 'wall_s')},
            default=float), flush=True)
        print('output', self.output, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--policy', help='<Policy>[/<checkpoint>] of evaluation/policy (closed loop; replay: asked in '
                                    'shadow, its answers compared with the recorded rows and not executed)')
    p.add_argument('--seed', type=int, help='closed loop: the episode seed (L1 + L3 start); a4 plain seeds 230000 up')
    p.add_argument('--inference-seed', type=int, help="the policy's sampling seed on every query (the fixed suites: "
                   'the case\'s position in the suite, 42-391); default: seed * 100000 + frame')
    p.add_argument('--grip-pin', choices=['config', 'on', 'off'], default='config',
                   help="the garment runtime's grip pin. config (default): as configs/tasks/a4.yaml, the environment "
                        "the data were collected in (on); off: the owner's rule for policy evaluations")
    p.add_argument('--task-text', default=None, help="the policy's instruction (default: configs/tasks/a4.yaml's)")
    p.add_argument('--budget-s', type=float, default=BUDGET_S, help='policy seconds (default %(default)s)')
    p.add_argument('--render-steps', type=int, default=8, help='renderer steps per query frame after the first')
    p.add_argument('--replay-episode', type=int, help='replay this dataset episode instead of a policy')
    p.add_argument('--dataset', help='replay: the a4 expert dataset folder (LeRobot v2.1 with the sim sidecar)')
    p.add_argument('--no-views', action='store_true',
                   help='replay: no rendering (no observation check, no shadow policy): the action side only')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    replay = None
    if args.replay_episode is not None:
        if not args.dataset:
            p.error('--replay-episode needs --dataset')
        if args.no_views and args.policy:
            p.error('--no-views leaves nothing to ask the policy with: drop --policy or --no-views')
        replay = load_replay(args.dataset, args.replay_episode, views=not args.no_views)
    elif args.policy is None or args.seed is None:
        p.error('closed loop needs --policy and --seed (or --replay-episode)')
    if args.task_text is None:
        from humanoid_newton.env.registry import load_task_config
        args.task_text = load_task_config('a4')['instruction']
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
