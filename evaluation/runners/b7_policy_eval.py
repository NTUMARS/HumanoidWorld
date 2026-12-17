"""Closed-loop test of a registered policy on task b7, BlackLinen sub-task (scene eai_room_fridge_001, clothes layout:
walk to the EKRAR stand, take the black garment off its hook, drop it into the beige hamper): the policy
(evaluation/policy/<Policy>/deploy.yml, served by evaluation/serve_policy.py; first GR00T_N17/b7black_b512_s4000 and
PSI0/b7black_e20) drives the G1 + INSPIRE in the expert's own simulation instead of the scripted expert
eai_clothes_pick_fine_v20.py, as c6_policy_eval.py does for c6 (its generic helpers come from b6_policy_eval.py and the
clothes runner eai_clothes_aura_eval.py). One episode per process.

The episode starts as the b7 black v1 expert dataset's episodes did (hf://datasets/humanoid-benchmark/
b7-black-clothes-hamper-expert-v1 @1bb002ae, 107 episodes; both checkpoints trained on episodes 0-99):
- the expert's simulation set-up from the dataset's own command line (meta/sim_episodes.jsonl provenance.argv,
  EXPERT_ARGV), parsed by eai_clothes_pick_fine_v20.py's own parser so every default is the expert's: the cloth
  (eai_cloth_runtime.install with the expert's ClothSet options: hand-cloth friction 1.0, the coarse mesh and VBD
  iterations, rigid hook tops, relax_top_free, hand hulls, hold_closure 0.25, bag_wall_sectors 48; the settled hang
  settled_garments.npz), the scene, SONIC (seed_sonic), the standing arms REAL_START_ARMS_RAD (--start-arms real),
  both hands vendor open (HANDS_OPEN), the 2.5 s garment pre-settle, then the garments frozen at rest. The one
  exception is --cloth-grip-pin: the expert's own help says "expert data only, never policy evaluation"; the policy's grasp holds the fabric by contact alone (KNOWN_DIFFERENCES).
- the robot start of the seed: expert_black_v1/shard*.sh's draw (random.Random(seed): x -2.28 + U(-0.15, 0.25), y
  -3.058 + U(-0.12, 0.12), yaw U(-8, 8) deg, rounded as there; reproduces every dataset episode's --start). The 107
  dataset seeds are refused (B7_SEEDS): an evaluation seed is a new start (default seeds from 700000; the b7 black
  collections used < 510000).
- the dataset's frame 0 is the first frame after the pre-settle (meta/cutpoints.jsonl cut_sim_time_s 2.5, nothing cut;
  the walk starts at frame 91). This runner keeps exactly that, then switches SONIC into streamed motion with its own
  current token (g1_debug token_state) held SWITCH_TICKS (0.5 s); the policy starts at its frame 0 (30 fps), still
  inside the dataset's standing frames. start_check in policy_result.json measures what the switch changed.
- inputs as the training saw them: state44 (body 29, measured DFX6 left + right, projected gravity;
  policy_client.state44), the head (ego_view) and chest D455 views rendered live every frame by the same renderer the
  dataset videos came from (eai_robot_camera_live.LiveRobotCameras: one renderer step per frame, hand dent 3 mm, splat
  garments), then the dataset's real D455 look frame by frame (r2s_look/real_look_live.py = real_look.py with
  render_queue.sh's per-view LUT, exposure and static blur; motion blur from the previous frame), the dataset
  instruction B7_INSTRUCTION.
- control as c6: a query every REPLAN frames (0.4 s, fewer when the chunk is shorter); each 20 ms SONIC tick takes its
  frame's chunk row (token, ZMQ protocol v4); the hands take that row's predicted measured openings as the PD targets
  of the expert's INSPIRE gains (INSPIRE_SIM_KP/KD, as v20 drove them), both hands.

Stages (first occurrence; sim time and policy frame): switch, garment_woke (the cloth solver wakes it: a hand within
10 cm), grasp (a hand with >= 2 garment vertices within AT_HAND_M of its grasp centre and its four fingers' mean
opening below CLOSING_OPENING), off_hook (the solver frees it from the hook), held (off the hook, at a hand), release
(off the hook and clear of both hands for RELEASE_FRAMES; held or knocked off), other_garment_off_hook (GreenLinen),
success, robot_fell.

Success (the rule for policy evaluations: only the task's object outcome counts):
SUCCESS_RULE, checked every policy second after the release, and at the end. Beside it: the garment's outline share at
the end, the strict share (>= 0.95, the expert screen's), each prop's largest displacement (stand, hamper, side table;
up to 5 cm is fine, reported), GreenLinen's state. The episode ends at success, the budget (--budget-s, default
45 policy seconds; the dataset episodes last 27-31 s), --after-release-s after the release, or a fall.

Outputs in --output: the expert's recording files (result.json, states.jsonl, cloth_states.npz, metadata.json,
route_walk.json: render_review.sh and eai_route_walk_render.py read them), policy_cameras.mp4 (every policy frame, head
| chest, as the policy saw it), policy_trace.jsonl, policy_arrays.npz, policy_result.json, policy_server.log,
live_cameras/, SONIC's logs. Review render: evaluation/runners/task_data/clothes_to_hamper/tools/expert_r2s/render_review.sh RUN.

    bwrap --dev-bind / / --unshare-net -- bash -c 'PXR_WORK_THREAD_LIMIT=1 \\
      PYTHONPATH=src:whole_body_controller:whole_body_controller/external_dependencies/unitree_sdk2_python:evaluation/runners:evaluation \\
      .venv_sim/bin/python evaluation/runners/b7_policy_eval.py --policy ACT/b7black_leaddrop_b512_s4000 --seed 700000'

--dry-run (CPU only) prints the resolved protocol, the expert options and the seed's start without a policy server,
simulation or renderer. Queue and analysis tools: evaluation/runners/task_data/clothes_to_hamper/tools/policy_eval/.
"""
import argparse
from datetime import datetime
import gc
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO/'evaluation'))
sys.path.insert(0, str(Path(__file__).parent))
import control_rate  # noqa: E402  (evaluation/control_rate.py)
sys.path.insert(0, str(REPO/'evaluation/runners/task_data/clothes_to_hamper/tools/r2s_look'))

TASK = 'b7'
GARMENT, OTHER_GARMENT = 'BlackLinen', 'GreenLinen'
B7_INSTRUCTION = ('Walk to the clothes stand, take the black garment off the hanger with the right hand and drop it '
                  'into the laundry hamper.')  # meta/tasks.jsonl of the dataset (the robot grasps with the left hand)
B7_DATASET = ('hf://datasets/humanoid-benchmark/b7-black-clothes-hamper-expert-v1 @1bb002ae (107 episodes, 93,490 '
              'frames, 811-941 frames each; GR00T and Psi0 trained on episodes 0-99, 87,417 frames)')
# Episode seeds in episode_index order 0-106: meta/sim_episodes.jsonl `seed` at revision 1bb002ae
B7_SEEDS = (
    21032, 21059, 21067, 22032, 22033, 22053, 24054, 25009, 25033, 27034, 29043, 30000, 30014, 30046, 31058, 34050,
    35018, 36036, 37008, 37013, 38023, 39059, 41042, 42003, 43028, 45029, 48033, 50016, 50028, 51041, 100023, 103007,
    103012, 106021, 106049, 107018, 111006, 112033, 113025, 114006, 114031, 115009, 117047, 118001, 119053, 128016,
    128027, 129002, 130025, 131003, 131026, 131037, 131046, 132040, 133013, 134005, 135008, 135022, 135037, 136034,
    138027, 139049, 140001, 143041, 148043, 149017, 150028, 155024, 155049, 156006, 156011, 156040, 157023, 160010,
    162029, 163013, 165006, 183000, 300011, 300045, 302003, 302012, 303022, 303024, 307058, 402022, 402026, 404011,
    404035, 405015, 406038, 407002, 407020, 408067, 409009, 409033, 411005, 411015, 411045, 412027, 413035, 415048,
    415053, 501040, 503000, 503041, 506011)
EVAL_SEEDS = (700000, 710000)  # [first, end): above every b7 black collection seed (seed_base + 1000*shard + k < 510000)
# The expert's command line of the dataset episodes (meta/sim_episodes.jsonl provenance.argv of episode 0 without
# --port and --start; 106 of the 107 episodes, episode 11 / seed 30000 ran without the --cloth-option)
EXPERT_ARGV = (
    '--fine-speed .17 --fine-correct-speed .17 --fine-lateral-tolerance .08 --fine-axis-only --fine-tolerance-far .06 '
    '--dock-calm-ticks 12 --dock-turn-update-ticks 25 --fast-hand --face-max-off-deg 35 --tuck-near-m .45 '
    '--grasp-elevations 0,15 --grasp-natural --grasp-min-clearance .03 --release-natural --wrist-feedback-weight .25 '
    '--wrist-feedback-limit-deg 8 --arm-only-raise --release-tilt-deg 30 --release-max-flex-deg 30 --tuck-ahead-m .3 '
    '--tuck-posture v7 --release-wrist-free --tuck-from-walk --tuck-hysteresis-m .03 --release-withdraw-arm '
    '--grasp-prefer-depth .03 --lower-direct --lower-side --pre-settle-s 2.5 --palm-check-m .025 --release-back-m .10 '
    '--release-palm-down --outline-share --continuous-reach --orient-s 1.6 --approach-s 1.4 --fine-tolerance .09 '
    '--arc-to-stance --arrive-turn-deg 0 --close-s .6 --gaze --palm-advance-max-m .06 --dock-graspable '
    '--arrive-right-back-deg 10 --walk-stand-arms --raise-s .6 --arc-end-direct --dock-check-full --drop-toward .10 '
    '--carry-over --drop-right -.04 --face-done-m .25 --stop-phase --end-rest-s 1.0 --release-max-roll-deg 75 '
    '--cloth-relax-top-free --palm-advance-once --arrive-speed .18 --release-open-opposed --release-max-roll-deg 70 '
    '--cloth-hand-hulls --wrist-human-range --lower-margin-m .06 --dock-axis-reach --close-force-limit 630 '
    '--release-open-withdraw --hold-closure .25 --dock-stop-tolerance-m .007 --grip-hold-force --stop-phase-wait '
    '--hold-confirm-s .5 --hand left --garment BlackLinen --side left --start-arms real --pull-along-branch --pull-s 3.0 '
    '--cloth-grip-pin --cloth-option bag_wall_sectors=48').split()
NOT_IN_EVALUATION = ('--cloth-grip-pin',)  # v20 --cloth-grip-pin help: expert data only, never policy evaluation
BUDGET_S = 45.            # policy seconds; the dataset episodes last 27-31 s
AFTER_RELEASE_S = 3.      # the episode ends this long after the release (the garment has landed by then)
SHARE_MIN, SHARE_STRICT = .5, .95  # outline share in the hamper: success / the expert screen's PASS_STD
PROP_NAMES = ('ekrar_hanging_clothes', 'beige_hamper', 'black_side_table')
SUCCESS_RULE = (f'{GARMENT} off its hook, at least {SHARE_MIN:g} of its vertices inside the hamper outline '
                '(eai_clothes_pick_fine_v20.outline_share, the expert\'s measure) and clear of both hands (no vertex '
                'within AT_HAND_M of either grasp centre)')
KNOWN_DIFFERENCES = (
    'no grip pin: the expert data were made with --cloth-grip-pin (fabric in a confirmed pinch followed the palm, the '
    'pinching fingers stopped there), which its own help limits to expert data; here the grasp holds '
    'the garment by contact only, so a hold the training data showed may slip',
    'SONIC decodes the policy\'s streamed tokens (ZMQ protocol v4) where the expert drove its planner and streamed '
    'upper-body targets; the dataset tokens are the planner\'s own encoder tokens',
    'policy frame 0 is about 0.5 s after the dataset\'s frame 0 (the switch hold on SONIC\'s own token; the dataset '
    'stands until frame 91)',
    'the policy sees the uncompressed look of each rendered frame; the dataset videos went through H.264 twice (the '
    'live render, then real_look.py at crf 20) and the LeRobot export',
    'the policy\'s hand rows (trained on measured openings) are executed as PD targets; the expert commanded its own '
    'targets (and stopped the pinching fingers at the grip pin)',
    'SONIC: the stock binary (LowState watchdog 0.5 s); the production nodes ran a 2.1 s watchdog build '
    '(target/lockstep2s, not on this machine)')
CLOSING_OPENING, RELEASE_FRAMES, AT_HAND_M = .7, 15, .06  # eai_clothes_aura_eval.py's values


def seed_split(seed):
    return 'unseen' if seed not in B7_SEEDS else f'dataset episode {B7_SEEDS.index(seed)}'


def seed_start(seed):
    """The robot start of `seed`: expert_black_v1/shard*.sh's draw (x, y, yaw_deg)."""
    r = random.Random(seed)
    return round(-2.28+r.uniform(-.15, .25), 3), round(-3.058+r.uniform(-.12, .12), 3), round(r.uniform(-8, 8), 1)


def expert_args(argv):
    """eai_clothes_pick_fine_v20.py's own parser on `argv` (main() builds it, then parse_args stops it here): the
    expert's namespace with every default it ran with."""
    import eai_clothes_pick_fine_v20 as v20

    class Parsed(Exception):
        pass
    original = argparse.ArgumentParser.parse_args

    def grab(self, args=None, namespace=None):
        raise Parsed(original(self, list(argv), namespace))
    argparse.ArgumentParser.parse_args = grab
    try:
        v20.main()
    except Parsed as parsed:
        return parsed.args[0]
    finally:
        argparse.ArgumentParser.parse_args = original
    raise RuntimeError('eai_clothes_pick_fine_v20.main() returned before parsing its arguments')


def cloth_install_options(args):
    """eai_cloth_runtime.install keyword arguments from the expert's namespace: eai_clothes_pick_fine_v20.main's
    cloth_options block, verbatim (grip_pin as the namespace says)."""
    cloth_options = dict(coarse_vertices=args.cloth_vertices, iterations=args.cloth_iterations,
                         self_contact_within=args.cloth_self_contact_within, hook_rigid_top=not args.hook_per_vertex,
                         shape_relax_s=args.cloth_shape_relax_s, shape_cluster_m=args.cloth_shape_cluster_m)
    if args.cloth_particle_radius_m is not None:
        cloth_options['particle_radius_m'] = args.cloth_particle_radius_m
    if args.cloth_self_contact_gap_m is not None:
        cloth_options['self_contact_gap_m'] = args.cloth_self_contact_gap_m
    cloth_options.update({k: json.loads(v) for k, v in (o.split('=', 1) for o in args.cloth_option)})
    if args.cloth_relax_top_free:
        cloth_options['relax_top_free'] = True
    if args.hand_shell_mu is not None:
        cloth_options['hand_shell_mu'] = args.hand_shell_mu
    if args.hand_cloth_radius_m is not None:
        cloth_options.update(hand_contact_radius_m=args.hand_cloth_radius_m, hand_contact_parts=args.hand_cloth_parts)
    if args.cloth_hand_hulls:
        cloth_options['hand_hulls'] = True
    if args.hold_closure is not None:
        cloth_options['hold_closure'] = args.hold_closure
    if args.cloth_grip_pin:
        cloth_options['grip_pin'] = True
    cloth_options['friction'] = args.friction
    if args.cloth_hand_margin > 0:
        cloth_options['hand_margin_m'] = args.cloth_hand_margin
    return cloth_options


def resolve_expert(grip_pin=False):
    """(the expert's namespace as evaluated, its cloth install options, a record of both); `grip_pin`: keep the
    expert's --cloth-grip-pin (diagnostic --grip-pin)."""
    argv = [a for a in EXPERT_ARGV if grip_pin or a not in NOT_IN_EVALUATION]
    args = expert_args(argv)
    if args.garment != GARMENT or args.start_arms != 'real' or args.hand != 'left' or args.pre_settle_s != 2.5:
        raise RuntimeError(f'expert argv resolves to garment {args.garment}, start arms {args.start_arms}, hand '
                           f'{args.hand}, pre-settle {args.pre_settle_s}: not the b7 black v1 set-up')
    options = cloth_install_options(args)
    return args, options, dict(argv=argv, removed=[] if grip_pin else list(NOT_IN_EVALUATION), cloth_install=options,
                               pre_settle_s=args.pre_settle_s, start_arms=args.start_arms, hand=args.hand)


REPLAY_DATASET = Path(os.environ.get('HB_B7_REPLAY_DATASET', REPO / 'data/b7black_v1_data_1bb002ae'))  # local LeRobot copy @1bb002ae


class ReplayClient:
    """Diagnostic stand-in for a policy (--replay-episode): each query returns the dataset episode's recorded rows from
    the query's recorded frame (SONIC token | measured left DFX6 | measured right DFX6, the training targets' layout),
    so the evaluation's execution path (streamed tokens, hand rows as PD targets, no grip pin) plays what the expert
    did. `offset`: recorded frame of policy frame 0 (set when the policy starts)."""
    layout, oom_retries, rows_per_query = 'feedback76', 0, 16

    def __init__(self, episode, root=REPLAY_DATASET, hands='measured'):
        import pyarrow.parquet as pq
        keys = (('observation.inspire_left_hand_state', 'observation.inspire_right_hand_state') if hands == 'measured'
                else ('teleop.inspire_left_hand_cmd', 'teleop.inspire_right_hand_cmd'))  # 'command': the expert's own
        t = pq.read_table(root/f'data/chunk-000/episode_{episode:06d}.parquet',
                          columns=['action.motion_token', *keys]).to_pydict()
        self.rows = np.concatenate([np.asarray(t['action.motion_token'], np.float32),
                                    np.asarray(t[keys[0]], np.float32), np.asarray(t[keys[1]], np.float32)], axis=1)
        self.offset = 0
        self.report = dict(policy=f'replay dataset episode {episode} ({hands} hands)', history_length=1, video_frames=0,
                           image_inputs='current', frames=len(self.rows), hands=hands)

    def predict(self, *, frame, **_):
        index = np.clip(np.arange(frame, frame+self.rows_per_query)+self.offset, 0, len(self.rows)-1)
        return (dict(kind='action', frame=frame, execution_steps=self.rows_per_query),
                dict(action=self.rows[index]))

    def close(self):
        pass


def check_policy(policy, report):
    if policy.layout != 'feedback76':
        raise RuntimeError(f'b7 black drives SONIC tokens and measured INSPIRE openings (sonic_dfx6), not {policy.layout}')
    report['policy_server'] = policy.report
    history, video = int(policy.report.get('history_length') or 1), int(policy.report.get('video_frames') or 0)
    if video or (history > 1 and policy.report.get('image_inputs') != 'current'):
        raise RuntimeError(f"history_length {history}, video_frames {video}: b7_policy_eval.py feeds the current frame")


def connect_simulation_relay(sonic, domain, output):
    """Keep simulation DDS publication independent of the first cloth render."""
    if not 100 <= domain < 180:
        return None  # Private namespaces use their native publisher.
    from lowstate_relay import LowStateRelay
    relay = LowStateRelay(domain, output / 'controller')
    try:
        # Route every sample through the same loopback writer as the A10 runner.
        # The relay repeats only the latest unchanged SDK payload during pauses.
        sonic.bridge.low_state_puber.Write = relay.write
    except BaseException:
        relay.close()
        raise
    return relay


def run_episode(args, protocol, expert, cloth_options, output):
    """One policy episode into `output` (the expert's recording files and the policy's); returns the report."""
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation
    from gear_sonic.utils.mujoco_sim.unitree_sdk2py_bridge import INSPIRE_SIM_KD, INSPIRE_SIM_KP
    from gear_sonic.utils.video import H264Writer
    from humanoid_newton.env.robot import controller_endpoint
    from humanoid_newton.env.task_env import frame_physics_step
    from humanoid_newton.runtime.project_catalog import REPO_ROOT, asset_file, load_project_task
    from humanoid_newton.runtime.project_scene import project_simulation
    from humanoid_newton.runtime.scene_initialization import resolve_scene_initialization
    from humanoid_newton.teleop.project_session import seed_sonic
    import eai_cloth_runtime
    from b6_policy_eval import FPS, GREY_VOID, HISTORY_ROWS, REPLAN, SWITCH_TICKS, grey_share
    from eai_clothes_aura_eval import TokenSonic, dfx_targets, left_wrist_naturalness, measured_dfx
    from eai_clothes_pick_fine_v20 import (HANDS_OPEN, REAL_START_ARMS_RAD, SCENARIO, StageFailure, outline_share,
                                           wrist_naturalness, write_run)
    from eai_freezer_stance_screen import CENTER
    from eai_prop_clearance import robot_clouds, to_world
    from eai_robot_camera_live import COARSE_FIELDS, MOUNTS, RobotCameraProcess
    from policy_client import PolicyClient, state44
    from real_look_live import view_looks

    outline_share = case_outline_share(outline_share, protocol)
    looks, protocol['view_look_record'] = view_looks()
    render = args.replay_episode is None  # a replay needs no camera
    if render:
        # RealLook uses OpenCV on frame zero. Load its native modules before SONIC.
        import cv2
        cv2.setNumThreads(1)
    holder = eai_cloth_runtime.install(**cloth_options)
    task, source_scene = load_project_task(SCENARIO, hand='inspire')
    source_scene = eai_cloth_runtime.clothes_scene(source_scene)
    scene = resolve_scene_initialization(source_scene, task=task, enabled=False, lighting_enabled=False)
    x0, y0, yaw0 = seed_start(args.seed)
    scene['robot_initial_pose'] = dict(position=[x0, y0, .793], rotation_deg=[0., 0., yaw0])
    task['physics']['cuda_graph'] = False  # the garment solver replays its own graphs (as the expert)
    task['physics']['contact_overrides'] = (list(task['physics'].get('contact_overrides', []))
                                            + eai_cloth_runtime.PROP_CONTACT_OVERRIDES)
    report = dict(task=TASK, garment=GARMENT, policy=args.policy, seed=args.seed, start=[x0, y0, yaw0],
                  task_text=args.task_text, replan=REPLAN, budget_s=args.budget_s, after_release_s=args.after_release_s,
                  protocol=protocol, success_rule=SUCCESS_RULE, stages=[], level='policy_evaluation')
    snapshots, cloth_frames = [], dict(time_s=[], positions=[], awake=[])
    frames = dict(state={}, dfx={}, token={}, time={}, blur={})
    chunks, queries, seen = [], [], set()
    walls = dict(started=time.monotonic())
    sonic = policy = cameras = subscriber = writer = early_sonic = relay = None
    run_state = {}
    trace = (output/'policy_trace.jsonl').open('x')
    try:
        policy = (ReplayClient(args.replay_episode, hands=args.replay_hands) if args.replay_episode is not None
                  else PolicyClient(output, policy=args.policy, task=args.task_text))  # loads before SONIC starts
        check_policy(policy, report)
        walls['policy_loaded'] = time.monotonic()
        # SONIC starts here, before the scene is built (sonic_upper_body.launch_sonic, as TaskEnv does for b6): loading
        # its TensorRT engines (~30 s) needs no simulation state, so it overlaps the scene build. Same process, DDS domain, ports and files as
        # TokenSonic would start itself; physics still starts only at CONTROL. HB_EARLY_SONIC=0: the old order.
        if os.environ.get('HB_EARLY_SONIC', '1') != '0':
            from sonic_upper_body import launch_sonic
            early_sonic = launch_sonic(task, output/'controller', port=controller_endpoint()[1])
        report['early_sonic'] = early_sonic is not None
        with project_simulation(task, scene, output, render=False) as (sim, _):
            manager, model = sim.physics_manager, sim.physics_manager.get_model()
            solver, cloths = manager._solver, holder['cloths']
            run_state['solver'] = solver
            dt = task['physics']['dt_s']
            view, sonic_config = seed_sonic(sim, task, scene)
            names = list(view.groups['body'])
            obs = view.prepare_obs()
            q_stand = np.asarray(obs['body_q'], float).copy()
            for joint, value in REAL_START_ARMS_RAD.items():  # --start-arms real
                q_stand[names.index(joint)] = value
            labels = list(model.body_label)
            report['body_labels'] = labels
            body = {label.rsplit('/', 1)[-1]: i for i, label in enumerate(labels) if '/g1/' in label}
            mjcf = asset_file(task['robot_asset'], task['robot_mjcf_field'])
            palm_points = {side: robot_clouds(mjcf, spacing=.004)[1][f'{side}_hand_base_link'] for side in ('right', 'left')}
            garments = [g.name for g in cloths.garments]
            k_g, k_o = garments.index(GARMENT), garments.index(OTHER_GARMENT)
            lo, hi = (r-cloths.start for r in cloths.ranges[k_g])
            body_now = lambda: manager.get_state_0().body_q.numpy().astype(float)
            garment_q = lambda: manager.get_state_0().particle_q.numpy()[lo:hi].astype(float)
            cloth_now = lambda: manager.get_state_0().particle_q.numpy()[cloths.start:cloths.stop].astype(np.float32)
            prop_rows = {}
            for name in PROP_NAMES:
                rows = [i for i, label in enumerate(labels) if f'/objects/{name}/' in label+'/']
                if rows:
                    prop_rows[name] = rows[0]
            domain, port, out_port = controller_endpoint()
            sonic = TokenSonic(task, view, sonic_config, output/'controller', port=port, process=early_sonic)
            relay = connect_simulation_relay(sonic, domain, output)
            report['lowstate_transport'] = 'loopback_relay' if relay is not None else 'direct'
            sonic.start(obs, q_stand)
            from gear_sonic.utils.data_collection.zmq_state_subscriber import ZMQStateSubscriber
            subscriber = ZMQStateSubscriber(host='127.0.0.1', port=out_port)
            state = dict(step=0, stage='settle', rec0=0, recording=False, new_frame=None)
            goals = dict(left_hand=HANDS_OPEN.copy(), right_hand=HANDS_OPEN.copy())

            def record():
                """One 30 Hz frame (the expert's frame ticks from the recording's start): body poses and the cloth."""
                s = manager.get_state_0()
                k = len(snapshots)
                snapshots.append(dict(frame_index=k, sim_time=state['step']*dt, stage=state['stage'],
                                      body_q=s.body_q.numpy().copy()))
                cloth_frames['time_s'].append(state['step']*dt)
                cloth_frames['positions'].append(s.particle_q.numpy().astype(np.float32))
                cloth_frames['awake'].append(solver.awake())
                state['new_frame'] = k

            finger_stop = {}  # --grip-pin (diagnostic): hand group -> sim joint limits while it holds pinned fabric

            def physics_step():
                nonlocal obs
                commands = sonic.body_commands(obs, state['step'])
                if args.grip_pin:  # eai_clothes_pick_fine_v20 physics_tick with --cloth-grip-pin, verbatim: from the pin
                    # on the pinching fingers (thumb pitch, index, middle: sim joints 1-3) close no further; opening is
                    # free; the pin's release follows the commanded closure (command_closure)
                    holding = {f'{side}_hand' for side, _ in solver.grip.values()}
                    for group in holding-set(finger_stop):
                        finger_stop[group] = np.full(6, np.inf)
                        finger_stop[group][1:4] = obs[group+'_q'][1:4]
                    for group in set(finger_stop)-holding:
                        del finger_stop[group]
                for group, goal in goals.items():  # the expert's INSPIRE PD (eai_clothes_pick_fine_v20 physics_tick)
                    if group in finger_stop:
                        solver.command_closure[group.split('_')[0]] = float(np.mean(np.asarray(goal)[2:4]/1.344277))
                        goal = np.minimum(goal, finger_stop[group])
                    elif args.grip_pin:
                        solver.command_closure.pop(group.split('_')[0], None)
                    tau = INSPIRE_SIM_KP*(goal-obs[group+'_q'])-INSPIRE_SIM_KD*obs[group+'_dq']
                    commands.update({n: float(np.clip(v, -view.limits[n], view.limits[n]))
                                     for n, v in zip(view.groups[group], tau)})
                view.write_named_controls(commands)
                sim.step(render=False)
                obs = view.prepare_obs()
                state['step'] += 1
                if state['recording'] and state['step']-state['rec0'] >= frame_physics_step(len(snapshots), dt):
                    record()
                if obs['floating_base_pose'][2] < .6:
                    raise StageFailure(f'robot fell: pelvis at {obs["floating_base_pose"][2]:.2f} m')

            def tick(row=None, token=None, enter=False):
                """One SONIC period (four physics steps): the planner standing on `row`, or a streamed `token`."""
                if token is None:
                    sonic.send(row, np.zeros_like(row))
                else:
                    sonic.token(token, enter=enter)
                for _ in range(4):
                    physics_step()

            def stage(name, k=None, **evidence):
                entry = dict(name=name, t=round(state['step']*dt, 3), **({} if k is None else dict(frame=k)), **evidence)
                report['stages'].append(entry)
                seen.add(name)
                print(json.dumps(entry, default=float), flush=True)

            def hand_at(side, bq, x):
                """Garment vertices within AT_HAND_M of the hand's grasp centre (eai_clothes_aura_eval.py)."""
                pose = bq[body[f'{side}_hand_base_link']]
                centre = pose[:3]+Rotation.from_quat(pose[3:7]).apply(CENTER[side])
                return int((np.linalg.norm(x-centre, axis=1) < AT_HAND_M).sum())

            ev = dict(k=-1, clear_since=None, stop_frame=None, success=False)
            props = {name: 0. for name in prop_rows}
            s0 = None
            try:
                # the expert's pre-settle (v16): garments hang awake 2.5 s, robot standing with the real arms, then frozen
                lo_, hi_ = cloths.ranges[0][0]-cloths.start, cloths.ranges[-1][1]-cloths.start
                before = manager.get_state_0().particle_q.numpy()[lo_:hi_].astype(float).copy()
                for k_ in range(len(cloths.garments)):
                    solver.set_state(k_, eai_cloth_runtime.HANGING, state['step']*dt)
                for _ in range(int(expert.pre_settle_s*50)):
                    tick(q_stand)
                after = manager.get_state_0().particle_q.numpy()[lo_:hi_].astype(float)
                speed = np.linalg.norm(manager.get_state_0().particle_qd.numpy()[lo_:hi_], axis=1)
                for k_ in range(len(cloths.garments)):
                    solver.set_state(k_, eai_cloth_runtime.FROZEN, state['step']*dt)
                for st_ in (manager._state_0, manager._state_1):
                    if st_ is not None and st_.particle_qd is not None:
                        qd_ = st_.particle_qd.numpy()
                        qd_[lo_:hi_] = 0.
                        st_.particle_qd.assign(qd_)
                moved_ = np.linalg.norm(after-before, axis=1)
                report['pre_settle'] = dict(seconds=expert.pre_settle_s,
                                            moved_median_cm=round(float(np.median(moved_))*100, 2),
                                            moved_max_cm=round(float(moved_.max())*100, 2),
                                            final_peak_speed_cm_s=round(float(speed.max())*100, 2))
                print('pre_settle', json.dumps(report['pre_settle']), flush=True)
                state['recording'], state['rec0'] = True, state['step']
                record()  # frame 0 at the recording's first tick: the dataset's frame 0
                state['new_frame'] = None
                q_reset = np.asarray(obs['body_q'], float).copy()
                reset_dfx = np.r_[measured_dfx(obs['left_hand_q']), measured_dfx(obs['right_hand_q'])]
                reset_pelvis = obs['floating_base_pose'][:3].copy()
                first_q = body_now()
                report['reset_frame'] = dict(pelvis=reset_pelvis.round(4).tolist(), dfx=reset_dfx.round(3).tolist(),
                                             arms_error_max_deg=round(float(np.degrees(np.abs(
                                                 q_reset-q_stand)[15:].max())), 3))
                meta = dict(body_labels=labels, scene=scene, task_layout=eai_cloth_runtime.CLOTHES_TASK,
                            robot_mjcf=str(mjcf.relative_to(REPO_ROOT)))
                coarse = {f'{name}{k}': np.asarray(getattr(cg, name)) for k, cg in enumerate(cloths.coarse)
                          for name in COARSE_FIELDS}
                ranges = np.array(eai_cloth_runtime.display_ranges(cloths))-cloths.start
                first = dict(index=-1, time_s=state['step']*dt, body_q=first_q, cloth=cloth_now(),
                             free_at=[np.inf]*len(cloths.garments))
                # the dataset videos' renderer settings (render_review.sh: LiveRobotCameras defaults, hand dent 3 mm,
                # both garments dented, one renderer step per frame)
                if render:
                    cameras = RobotCameraProcess(output/'live_cameras', dict(meta=meta, first=first, coarse_arrays=coarse,
                                                                             ranges=ranges, hand_dent=.003,
                                                                             cloth_display='splats', steps_per_frame=1))
                walls['cameras'] = time.monotonic()
                # SONIC's own current token (g1_debug), standing on the real arms meanwhile
                token0 = None
                for _ in range(100):
                    msg = subscriber.get_msg()
                    if msg is not None and np.asarray(msg.get('token_state', [])).size == 64:
                        token0 = np.asarray(msg['token_state'], np.float32).ravel()
                        break
                    tick(q_stand)
                if token0 is None:
                    raise RuntimeError('SONIC published no 64-d token_state on g1_debug')
                state['stage'] = 'switch'
                for i in range(SWITCH_TICKS):
                    tick(token=token0, enter=i < 5)
                stage('switch', seed_token_absmax=round(float(np.abs(token0).max()), 4),
                      pelvis=obs['floating_base_pose'][:3].round(3).tolist())
                report['seed_token'] = [round(float(v), 6) for v in token0]
                walls['switch'] = time.monotonic()

                # the policy: frame k = recorded frame start_frame + k
                state['stage'] = 'policy'
                state['new_frame'] = None
                start_frame = len(snapshots)
                report['policy_frame0_recorded_frame'] = start_frame
                if isinstance(policy, ReplayClient):  # dataset frame = recorded frame (both from the pre-settle's end)
                    policy.offset = start_frame
                s0 = state['step']
                chunk = dict(start=None, action=None, next=0, poly=None, t0=None)
                execution = control_rate.Execution(FPS)  # control-rate execution (evaluation/control_rate.py, FLASH)
                report['execution'] = execution.record
                if render:
                    writer = H264Writer(output/'policy_cameras.mp4', FPS, 640*len(MOUNTS), 480)
                budget_frames = int(round(args.budget_s*FPS))

                def query(k, images):
                    past = np.zeros((HISTORY_ROWS, 76), np.float32)
                    valid = np.zeros(HISTORY_ROWS, np.float32)
                    for row, f in enumerate(range(k-HISTORY_ROWS, k)):
                        if f in frames['token'] and f in frames['dfx']:
                            past[row] = np.r_[frames['token'][f], frames['dfx'][f]]
                            valid[row] = 1.
                    t0 = time.monotonic()
                    meta_, out = policy.predict(frame=k, history_frame=k, current=images, history=images,
                                                state=frames['state'][k], past_actions=past, history_valid=valid,
                                                seed=args.seed*100000+k)
                    action = out['action']
                    rows = int(meta_['execution_steps'])
                    hands = action[:rows, 64:76]
                    entry = dict(frame=k, sim_time=round(state['step']*dt, 3), execution_steps=rows,
                                 wall_s=round(time.monotonic()-t0, 3), history_rows=int(valid.sum()),
                                 token_absmax=round(float(np.abs(action[:rows, :64]).max()), 4),
                                 hand_out_of_range=int(((hands < 0) | (hands > 1)).sum()),
                                 left_hand_mean=round(float(hands[:, 0:4].mean()), 3),
                                 right_hand_mean=round(float(hands[:, 6:10].mean()), 3))
                    queries.append(entry)
                    chunks.append((k, action[:rows].copy()))
                    chunk.update(start=k, action=action[:rows], next=k+max(1, min(REPLAN, rows)),
                                 poly=execution.query(meta_, out), t0=state['step']*dt)

                def policy_frame(k, f):
                    """Policy frame k (recorded frame f): observe, render, look, maybe query, watch the task."""
                    bq, x = body_now(), garment_q()
                    dfx = np.r_[measured_dfx(obs['left_hand_q']), measured_dfx(obs['right_hand_q'])]
                    frames['dfx'][k] = dfx.astype(np.float32)
                    frames['state'][k] = state44(obs['body_q'], dfx[:6], dfx[6:], obs['floating_base_pose'][3:7])
                    frames['time'][k] = state['step']*dt
                    ev['k'] = k
                    if k == 0:
                        change = np.degrees(np.abs(np.asarray(obs['body_q'], float)-q_reset))
                        report['start_check'] = dict(
                            note='recorded frame 0 = the dataset\'s frame 0; policy frame 0 after the switch hold',
                            policy_frame0_recorded_frame=f, body_change_max_deg=round(float(change.max()), 3),
                            body_change_joint=names[int(change.argmax())],
                            hands_change_max=round(float(np.abs(dfx-reset_dfx).max()), 4),
                            pelvis_moved_m=round(float(np.linalg.norm(obs['floating_base_pose'][:2]-reset_pelvis[:2])), 4),
                            hands_frame0=np.round(dfx, 3).tolist())
                    free_at = [next((e['time_s'] for e in solver.events if e['garment'] == g and e['state'] == 'free'),
                                    np.inf) for g in garments]
                    images, grey = None, 0.
                    if render:
                        cameras.submit(dict(index=k, time_s=state['step']*dt, body_q=bq, cloth=cloth_now(),
                                            free_at=free_at))
                        raw = cameras.wait(k)
                        cameras.forget_before(k)
                        grey = max(grey_share(raw[m]) for m in MOUNTS)  # on the renderer's own output
                        looked = {m: looks[m](raw[m]) for m in MOUNTS}
                        frames['blur'][k] = [round(looked[m][1], 2) for m in MOUNTS]
                        images = dict(ego_view=looked['head'][0], chest=looked['chest'][0])
                        writer.write(np.concatenate([images['ego_view'], images['chest']], axis=1))
                    if grey > GREY_VOID:  # OVRTX drew no splats (too little GPU memory): the run is invalid
                        report.setdefault('grey_frames', []).append(dict(frame=k, share=round(grey, 2)))
                        print(f'NOTICE live frame {k}: {grey:.2f} of a view renderer-background grey', flush=True)
                    if k == chunk['next']:
                        query(k, images)
                    # the task
                    at = {side: hand_at(side, bq, x) for side in ('right', 'left')}
                    palm = {side: round(float(cKDTree(to_world(palm_points[side], bq[body[f'{side}_hand_base_link']]))
                                              .query(x)[0].min()), 4) for side in ('right', 'left')}
                    g_state, o_state = solver.states[k_g], solver.states[k_o]
                    for name, row in prop_rows.items():
                        props[name] = max(props[name], float(np.linalg.norm(bq[row, :3]-first_q[row, :3]))*100)
                    q_body = np.asarray(obs['body_q'], float)
                    trace.write(json.dumps(dict(frame=k, sim_time=round(state['step']*dt, 4), garment=g_state,
                                                at_hand=at, palm_gap_m=palm, dfx=np.round(dfx, 3).tolist(),
                                                wrist=dict(right=round(float(wrist_naturalness(q_body, names)), 3),
                                                           left=round(float(left_wrist_naturalness(q_body, names)), 3)),
                                                pelvis=obs['floating_base_pose'][:3].round(4).tolist(),
                                                query=k == chunk['start'], grey=round(grey, 3),
                                                blur=frames['blur'].get(k)))+'\n')
                    if 'garment_woke' not in seen and g_state != eai_cloth_runtime.FROZEN:
                        stage('garment_woke', k, at_hand=at, palm_gap_m=palm)
                    for side in ('left', 'right'):
                        opening = float(np.mean(dfx[(0 if side == 'left' else 6):(0 if side == 'left' else 6)+4]))
                        if 'grasp' not in seen and at[side] >= 2 and opening < CLOSING_OPENING:
                            stage('grasp', k, hand=side, palm_gap_m=palm[side], vertices_at_hand=at[side],
                                  opening=round(opening, 3))
                    if 'off_hook' not in seen and g_state == eai_cloth_runtime.FREE:
                        stage('off_hook', k, at_hand=at, garment_centroid=x.mean(0).round(3).tolist())
                    if 'other_garment_off_hook' not in seen and o_state == eai_cloth_runtime.FREE:
                        stage('other_garment_off_hook', k, garment=OTHER_GARMENT)
                    if 'off_hook' in seen and 'held' not in seen and max(at.values()) >= 2:
                        stage('held', k, at_hand=at, garment_centroid_z=round(float(x.mean(0)[2]), 3))
                    if 'off_hook' in seen and 'release' not in seen:
                        ev['clear_since'] = ((ev['clear_since'] if ev['clear_since'] is not None else k)
                                             if max(at.values()) == 0 else None)
                        if ev['clear_since'] is not None and k-ev['clear_since'] >= RELEASE_FRAMES:
                            share = outline_share(x)
                            stage('release', k, released_frame=ev['clear_since'], held='held' in seen,
                                  garment_in_hamper=round(share, 3))
                            ev['stop_frame'] = k+int(round(args.after_release_s*FPS))
                    if 'release' in seen and k % FPS == 0 and max(at.values()) == 0:
                        share = outline_share(x)
                        if share >= SHARE_MIN:
                            ev['success'] = True
                            stage('success', k, garment_in_hamper=round(share, 3))
                            report['stop_reason'] = 'success'
                            return True
                    if k >= budget_frames:
                        report['stop_reason'] = f'budget: {args.budget_s:g} policy seconds'
                        return True
                    if ev['stop_frame'] is not None and k >= ev['stop_frame']:
                        report['stop_reason'] = f'{args.after_release_s:g} s after the release'
                        return True
                    return False

                gc.freeze()  # no full collection during the policy (it can starve SONIC's LowState heartbeat)
                gc.disable()
                done = False
                while not done:
                    f = state['new_frame']
                    if f is not None and f >= start_frame:
                        state['new_frame'] = None
                        done = policy_frame(f-start_frame, f)
                        if done:
                            break
                    k = max(ev['k'], 0)
                    if chunk['action'] is None:
                        if (state['step']-s0) % 4 == 0:
                            sonic.token(token0)
                    else:
                        row = int(np.clip(k-chunk['start'], 0, len(chunk['action'])-1))
                        token, hands = chunk['action'][row, :64], np.clip(chunk['action'][row, 64:76], 0., 1.)
                        frames['token'][k] = token.astype(np.float32)  # the executed history: the 30 Hz row
                        if chunk['poly'] is None:
                            goals['left_hand'], goals['right_hand'] = dfx_targets(hands[:6]), dfx_targets(hands[6:])
                        if (state['step']-s0) % 4 == 0:
                            value = execution.period(chunk['poly'], state['step']*dt - chunk['t0'])
                            if value is not None:  # FLASH: the polynomial at this 20 ms tick, held over its 4 steps
                                token, hands = value[:64].astype(np.float32), np.clip(value[64:76], 0., 1.)
                                goals['left_hand'], goals['right_hand'] = (dfx_targets(hands[:6]),
                                                                           dfx_targets(hands[6:]))
                            sonic.token(token)
                    physics_step()
            except StageFailure as failure:
                report['stop_reason'] = f'failure: {failure}'
                if 'robot fell' in str(failure):
                    stage('robot_fell', ev['k'], reason=str(failure))
                print('STOP:', failure, flush=True)
            # the outcome (SUCCESS_RULE on the final state)
            gc.enable()
            x = garment_q()
            bq = body_now()
            at = {side: hand_at(side, bq, x) for side in ('right', 'left')}
            share = outline_share(x)
            report['outcome'] = dict(garment_in_hamper=round(share, 3), garment_state=solver.states[k_g],
                                     other_garment_state=solver.states[k_o], at_hand_end=at,
                                     garment_centroid=x.mean(0).round(3).tolist(),
                                     strict_share=bool(share >= SHARE_STRICT),
                                     props_max_moved_cm={n: round(v, 2) for n, v in props.items()},
                                     stages=sorted(seen))
            report['success'] = bool(solver.states[k_g] == eai_cloth_runtime.FREE and share >= SHARE_MIN
                                     and max(at.values()) == 0)
            if ev['success'] != report['success']:
                print(f"NOTICE success at the stop {ev['success']}, on the final state {report['success']}", flush=True)
            report['policy'] = dict(frames=ev['k']+1, seconds=round((state['step']-s0)*dt, 3) if s0 is not None else 0.,
                                    queries=len(queries),
                                    mean_query_wall_s=round(float(np.mean([q['wall_s'] for q in queries] or [0.])), 3),
                                    mean_render_s=round(float(np.mean(cameras.render_seconds or [0.])), 3)
                                    if cameras is not None else None,
                                    hand_out_of_range=int(sum(q['hand_out_of_range'] for q in queries)),
                                    oom_retries=getattr(policy, 'oom_retries', None), query_log=queries)
            report.setdefault('stop_reason', 'ended')
    except BaseException as error:
        report['stop_reason'] = f'error: {type(error).__name__}: {error}'
        raise
    finally:
        walls['ended'] = time.monotonic()
        report['wall_s'] = {k: round(v-walls['started'], 1) for k, v in walls.items()}
        if 'solver' in run_state:
            solver_ = run_state['solver']
            report['cloth_events'] = list(solver_.events)
            report['grip_events'] = list(getattr(solver_, 'grip_events', []))  # pin / release (grip_pin runs)
            log_ = [c for c in getattr(solver_, 'contact_log', []) if c.get('garment') == GARMENT]
            report['hand_contact_log'] = dict(  # the enclosure check's evidence (eai_cloth_runtime _enclosed)
                checks=len(log_), max_angle_deg=max((c['max_angle_deg'] for c in log_), default=None),
                max_closure=max((c['closure'] for c in log_), default=None), tail=log_[-40:])
        trace.close()
        if sonic is None and early_sonic is not None:  # failed before TokenSonic took the early SONIC over
            early_sonic.close()
        for closer in (writer.release if writer is not None else None, subscriber.close if subscriber is not None else None,
                       sonic.close if sonic is not None else None, relay.close if relay is not None else None,
                       cameras.close if cameras is not None else None,
                       policy.close if policy is not None else None):
            if closer is not None:
                try:
                    closer()
                except Exception as error:
                    print('close failed:', error, flush=True)
        rows = [dict(row, body_q=row['body_q'].tolist()) for row in snapshots]
        write_run(output, report, rows, cloth_frames, holder.get('cloths'), task, scene)
        if frames['state']:
            order = sorted(frames['state'])
            np.savez_compressed(output/'policy_arrays.npz', frame=np.array(order),
                                time_s=np.array([frames['time'][f] for f in order]),
                                state44=np.stack([frames['state'][f] for f in order]),
                                dfx12=np.stack([frames['dfx'][f] for f in order]),
                                token=np.stack([frames['token'].get(f, np.full(64, np.nan)) for f in order]),
                                query_frame=np.array([f for f, _ in chunks]),
                                chunk=np.stack([a for _, a in chunks]) if chunks and len({len(a) for _, a in chunks}) == 1
                                else np.zeros((0, 1, 76)))
        summary = {k: v for k, v in report.items() if k != 'body_labels'}
        (output/'policy_result.json').write_text(json.dumps(summary, indent=1, default=float))
        print(json.dumps({k: report.get(k) for k in ('success', 'stop_reason', 'outcome', 'wall_s')}, default=float))
        print('output', output)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--policy', default='ACT/b7black_leaddrop_b512_s4000', help='<Policy>/<checkpoint> of a deploy.yml')
    p.add_argument('--seed', type=int, default=EVAL_SEEDS[0], help='robot start (expert_black_v1 shard draw) and '
                   f'sampling seed base (per query seed*100000 + frame); evaluation seeds {EVAL_SEEDS[0]}-{EVAL_SEEDS[1]-1}')
    p.add_argument('--allow-dataset-seed', action='store_true', help='allow one of the 107 dataset seeds')
    p.add_argument('--dry-run', action='store_true', help='print the resolved protocol, the expert options and the '
                   'seed\'s start (CPU only) and exit')
    p.add_argument('--task-text', default=B7_INSTRUCTION, help="the policy's instruction (default: the dataset's)")
    p.add_argument('--budget-s', type=float, default=BUDGET_S, help='policy seconds before the episode stops')
    p.add_argument('--after-release-s', type=float, default=AFTER_RELEASE_S)
    p.add_argument('--output', type=Path, help='run directory (new); default results/outputs/b7_policy_<time>_<seed>')
    p.add_argument('--replay-episode', type=int, metavar='EPISODE', help='diagnostic, no policy and no cameras: play '
                   'this dataset episode\'s recorded tokens and measured hands through the evaluation\'s execution path '
                   'from its own start (its seed; --seed is ignored)')
    p.add_argument('--replay-hands', choices=('measured', 'command'), default='measured',
                   help='with --replay-episode: the hand rows replayed: the measured openings (the policies\' training '
                   'target) or the expert\'s own INSPIRE commands (teleop.inspire_*_hand_cmd)')
    p.add_argument('--grip-pin', action='store_true', help='DIAGNOSTIC, not the evaluation protocol: keep the expert '
                   'data\'s grip pin (eai_cloth_runtime grip_pin and v20\'s finger stop), recorded as a deviation')
    args = p.parse_args()
    if args.replay_episode is not None:
        args.seed, args.allow_dataset_seed = B7_SEEDS[args.replay_episode], True
        args.policy = f'replay/episode{args.replay_episode}'
    if args.seed in B7_SEEDS and not args.allow_dataset_seed:
        p.error(f'--seed {args.seed} is the seed of b7 black v1 dataset episode {B7_SEEDS.index(args.seed)}; evaluation '
                f'seeds: {EVAL_SEEDS[0]}-{EVAL_SEEDS[1]-1} (--allow-dataset-seed to replay it)')
    expert, cloth_options, expert_record = resolve_expert(args.grip_pin)
    protocol = dict(name='b7_black_v1', dataset=B7_DATASET, instruction=B7_INSTRUCTION, task_text=args.task_text,
                    seed_split=seed_split(args.seed), start=seed_start(args.seed), budget_s=args.budget_s,
                    expert=expert_record, success_rule=SUCCESS_RULE, known_differences=list(KNOWN_DIFFERENCES),
                    view_look='real_look_live (render_queue.sh real_look.py settings)')
    deviations = {}
    if args.task_text != B7_INSTRUCTION:
        deviations['task_text'] = args.task_text
    if args.grip_pin:
        deviations['grip_pin'] = 'on (diagnostic: the expert data\'s grip pin)'
    if args.seed in B7_SEEDS:
        deviations['seed'] = f'{args.seed}: {seed_split(args.seed)}'
    elif not EVAL_SEEDS[0] <= args.seed < EVAL_SEEDS[1]:
        print(f'NOTICE seed {args.seed} is outside the evaluation range {EVAL_SEEDS[0]}-{EVAL_SEEDS[1]-1}', flush=True)
    protocol['deviations'] = deviations
    for k, v in deviations.items():
        print(f'NOTICE b7 protocol with {k} = {v!r}', flush=True)
    output = (args.output or REPO/'results/outputs'/f'b7_policy_{datetime.now():%H%M%S}_{args.seed}').resolve()
    if args.replay_episode is None and len(str(output/'policy.sock').encode()) > 107:  # AF_UNIX path limit
        p.error(f'{output}: run directory path too long for the policy socket; choose a shorter --output')
    if args.dry_run:
        print(json.dumps(dict(protocol, policy=args.policy, seed=args.seed, output=str(output)), indent=1, default=float))
        return
    output.mkdir(parents=True)
    run_episode(args, protocol, expert, cloth_options, output)


def case_outline_share(nominal_share, protocol):
    """Score B2 world vertices in the registered hamper frame at every evaluation point."""
    case = protocol.get('generalization', {}).get('case')
    if case is None:
        return nominal_share
    from b7_generalization import prop_shift
    shift = prop_shift(case)
    if shift is None:
        return nominal_share
    # B2 translates the stand and hamper together, without rotating either. The expert's
    # outline function still applies the nominal hamper pose and its original tolerances.
    offset = np.asarray(shift, dtype=float)
    return lambda vertices: nominal_share(np.asarray(vertices) - offset)


if __name__ == '__main__':
    main()
