"""Closed-loop test of a real-robot AURA checkpoint (GR00T N1.7 + AURA head, feedback76) on the eai clothes task:
take the green garment (GreenLinen) off the stand's right branch and put it in the beige hamper.

Same episode set-up as the scripted expert eai_clothes_pick_fine_v20.py (fair comparison): scene
eai_room_fridge_001 (scenario eai_fridge_pico_collection, INSPIRE hands), start (-2.25, -3.058, 0 deg), garments as
eai_cloth_runtime cloth, pre-settle 2.5 s then frozen at rest, 3 s planner settle with the standing arms, the same SONIC
binary in simulation-clock lockstep, the same recording files (states.jsonl, cloth_states.npz, metadata.json,
result.json with cloth_events, route_walk.json) and the expert's outline_share. Only the controller differs:

- AURA (evaluation/policy/GR00T_N17, served in its own environment, loaded before SONIC starts) sees, per 30 fps policy frame (the real
  dataset's rate), the head (ego_view) and chest D455 views rendered live (eai_robot_camera_live.py: the offline
  render's stage and splat profile) at the frame and 15 frames earlier, state44 (body joints, measured DFX6 per hand
  from the finger joints, gravity in the pelvis frame) and the last 40 executed actions (SONIC tokens and measured
  DFX6, strictly before the frame), with the real dataset's only task text;
- body: its 64-d SONIC tokens go to SONIC's decoder by ZMQ protocol v4 (the official VLA path, run_vla_inference.py),
  one per 20 ms tick: the chunk row of the tick's 30 fps frame. Streamed motion is entered with SONIC's own current
  standing token (its g1_debug output) after the planner settle;
- hands: the predicted DFX6 openings (future measured feedback, clipped to [0, 1]) interpolated in time from the
  opening measured at the query, as PD targets with the expert's INSPIRE_SIM_KP/KD;
- synchronous: physics pauses while each frame renders and while the policy infers (SONIC keeps its lease; a renderer
  running beside physics made SONIC lose LowState); queries follow the real client (run_vla_inference.py, --rate 2.5):
  a new query every 0.4 s (12 rows) replaces the chunk, earlier when AURA's own execution budget is shorter (as on
  the real robot). Inference takes no sim time, so each chunk starts at its first row (the real
  client's latency-compensated index at zero latency).
Other policies through the same runner (registered in evaluation/policy/*/deploy.yml, evaluation/README.md): the GR00T baseline 222049 (feedback76,
current frame only, 40-row chunks) as above; the Delta-flow ImageWAM `deltaflow60` (dfx78: 64-d token
plus a 7D virtual hand per side, current frame only, 40-row chunks): each 30 fps frame's chunk row is converted by
the real robot's G1ToInspireHandConverter (inspire_virtual_hand.py) to its DFX6 command, held over the frame as the
hands' PD targets (the real client publishes it at 30 Hz, no slew limit for dfx78); its history is the executed tokens
and virtual hands (the real ExecutedActionHistory for dfx78); the cloth FastWAM `clothwam_state76`
(evaluation/policy/clothwam_state76/model.py, feedback76): the 33 head and chest frames t-32..t (every frame rendered), the last 32
history rows, 32-row chunks.
The episode ends --budget-s after the policy starts, --after-release-s after the lifted garment leaves both hands, or
when the robot falls. Extra outputs: policy_trace.jsonl (per policy frame), policy_cameras.mp4 (what the policy saw).

    bwrap --dev-bind / / --unshare-net -- bash -c 'PXR_WORK_THREAD_LIMIT=1 \\
      PYTHONPATH=src:whole_body_controller:whole_body_controller/external_dependencies/unitree_sdk2_python:evaluation/runners \\
      .venv_sim/bin/python evaluation/runners/eai_clothes_aura_eval.py'
"""
import argparse
import gc
from datetime import datetime
import json
from pathlib import Path
import os
import sys
import time

import numpy as np

from humanoid_newton.rendering.scene_appearance import (
    add_appearance_arguments, appearance_from_args, appearance_metadata, write_appearance_record,
)
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from gear_sonic.utils.mujoco_sim.unitree_sdk2py_bridge import INSPIRE_JOINT_RANGES, INSPIRE_SIM_KD, INSPIRE_SIM_KP
from humanoid_newton.runtime.project_catalog import REPO_ROOT, asset_file, load_project_task
from humanoid_newton.runtime.project_scene import project_simulation
from humanoid_newton.runtime.scene_initialization import resolve_scene_initialization
from humanoid_newton.teleop.project_session import seed_sonic

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'evaluation'))
import eai_cloth_runtime  # noqa: E402
from policy_client import PolicyClient, state44  # noqa: E402
from eai_clothes_pick_fine_v20 import (HANDS_OPEN, SCENARIO, SNAPSHOT_STEPS, StageFailure, StreamingSonic,  # noqa: E402
                                       outline_share, wrist_naturalness, write_run)
from eai_freezer_stance_screen import CENTER  # noqa: E402
from eai_prop_clearance import robot_clouds, to_world  # noqa: E402
from eai_real_replay import INSPIRE_TO_SIM  # noqa: E402
from eai_robot_camera_live import COARSE_FIELDS, MOUNTS, RobotCameraProcess  # noqa: E402
from inspire_virtual_hand import G1ToInspireHandConverter  # noqa: E402

TASK_TEXT = 'get the cloth and place it into the blanket'  # wb_my_task_sonic_v11 meta/tasks.jsonl (73 bytes)
FPS, HORIZON, STRIDE = 30, 40, 15   # real dataset rate, action horizon, observation history offset (frames)
REPLAN = 12  # rows between queries: the real client's inference every 0.4 s (run_vla_inference.py rate 2.5 Hz)
BODY29 = [f'{side}_{joint}_joint' for side in ('left', 'right') for joint in
          ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll')] + \
         ['waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint'] + \
         [f'{side}_{joint}_joint' for side in ('left', 'right') for joint in
          ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw')]
UPPER_SIM = np.array([INSPIRE_JOINT_RANGES[h][1] for h in INSPIRE_TO_SIM])  # per sim hand joint (0 = open)
FOOT_SPHERES = np.array([[-.05, .025, -.03], [-.05, -.025, -.03], [.12, .03, -.03], [.12, -.03, -.03]])  # MJCF foot
FOOT_SPHERE_R = .005                                                            # contacts on each ankle_roll_link
AT_HAND_M = .06          # garment vertices this close to a hand's grasp centre count as at that hand (expert's at_hand)
RELEASE_FRAMES = 15      # both hands clear of the lifted garment this long: released
CLOSING_OPENING = .7     # mean measured opening of pinky..index below this: the hand is closing
DATASET = Path(os.environ.get('HB_B7_AURA_DATASET', Path(__file__).resolve().parents[2] / 'data/wb_my_task_sonic_v11'))  # the policies' real training data
PYARROW_PYTHON = os.environ.get('HB_PYARROW_PYTHON', str(Path(__file__).resolve().parents[2] / '.venvs/baselines/bin/python'))  # reads the parquet (.venv_sim has no pyarrow)
UPPER17 = ('waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint', 'left_shoulder_pitch_joint',
           'right_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'right_shoulder_roll_joint', 'left_shoulder_yaw_joint',
           'right_shoulder_yaw_joint', 'left_elbow_joint', 'right_elbow_joint', 'left_wrist_roll_joint',
           'right_wrist_roll_joint', 'left_wrist_pitch_joint', 'right_wrist_pitch_joint', 'left_wrist_yaw_joint',
           'right_wrist_yaw_joint')  # run_vla_inference.UPPER_BODY_JOINT_NAMES
GROUP = [3, 4, 5, 6, 0, 1, 2]  # 7D virtual hand: recorded (actuated) order -> the policies' group order


class ReplayClient:
    """Stands in for a policy server: each query returns the real episode's recorded rows from the query frame
    (SONIC token, measured DFX6 one frame later, the feedback76 layout), so the simulated robot executes what the real
    robot executed. Tells whether recorded tokens reproduce the real route in simulation."""
    layout, oom_retries = 'feedback76', 0

    def __init__(self, episode, root=DATASET, actions=None):
        import subprocess, tempfile
        if actions is not None:  # a stitched action sequence instead (e.g. a policy's predictions on the real episode)
            data = np.load(actions)
            self.rows, self.layout = np.asarray(data['rows'], np.float32), str(data['layout'])
            self.report = dict(policy=f'replay {actions}', history_length=1, frames=len(self.rows))
            return
        path = root/f'data/chunk-{episode//1000:03d}/episode_{episode:06d}.parquet'
        with tempfile.NamedTemporaryFile(suffix='.npz') as f:
            code = ('import sys, numpy as np, pyarrow.parquet as pq; t = pq.read_table(sys.argv[1]).to_pydict(); '
                    'np.savez(sys.argv[2], token=np.array(t["action.motion_token"], np.float32), '
                    'left=np.array(t["observation.inspire_left_hand_state"], np.float32), '
                    'right=np.array(t["observation.inspire_right_hand_state"], np.float32))')
            subprocess.run([PYARROW_PYTHON, '-c', code, str(path), f.name], check=True)
            data = np.load(f.name)
            token, hands = data['token'], np.concatenate([data['left'], data['right']], axis=1)
        self.rows = np.concatenate([token, np.roll(hands, -1, axis=0)], axis=1)  # hand target = next measured
        self.rows[-1, 64:] = hands[-1]
        self.report = dict(policy=f'replay episode {episode}', history_length=1, frames=len(self.rows))

    def predict(self, *, frame, **_):
        index = np.clip(np.arange(frame, frame+HORIZON), 0, len(self.rows)-1)
        return (dict(kind='action', frame=frame, execution_steps=HORIZON, sampling_steps=0, encode_s=0., head_s=0.),
                dict(action=self.rows[index], router=np.zeros(self.rows.shape[1], np.float32)))

    def close(self):
        pass


def dataset_first_frame(episode, root=DATASET):
    """The real client's command `o` (run_vla_inference.load_dataset_first_frame_init): the episode's first SONIC token,
    its 17 waist/arm joints and hands (measured DFX6 per side; the 7D virtual hands, recorded order); also all 29 body
    joints and the pelvis IMU gravity for the whole-body start pose (pose_first_frame)."""
    import subprocess
    columns = ['action.motion_token', 'observation.state', 'observation.inspire_left_hand_state',
               'observation.inspire_right_hand_state', 'teleop.left_hand_joints', 'teleop.right_hand_joints',
               'observation.projected_gravity']
    code = ('import json, sys, pyarrow.parquet as pq; t = pq.read_table(sys.argv[1], columns=sys.argv[2:]).slice(0, 1)'
            '.to_pydict(); print(json.dumps({k: v[0] for k, v in t.items()}))')
    path = root/f'data/chunk-{episode//1000:03d}/episode_{episode:06d}.parquet'
    row = json.loads(subprocess.run([PYARROW_PYTHON, '-c', code, str(path), *columns], capture_output=True, text=True,
                                    check=True).stdout)
    names = json.loads((root/'meta/info.json').read_text())['features']['observation.state']['names']
    state = dict(zip(names, row['observation.state']))
    return dict(episode=episode, token=np.asarray(row['action.motion_token'], np.float32),
                upper={n: float(state[n]) for n in UPPER17}, body={n: float(state[n]) for n in BODY29},
                gravity=np.asarray(row['observation.projected_gravity'], float),
                dfx=np.r_[row['observation.inspire_left_hand_state'], row['observation.inspire_right_hand_state']],
                hand7_recorded=(np.asarray(row['teleop.left_hand_joints'], float),
                                np.asarray(row['teleop.right_hand_joints'], float)))


def pose_first_frame(manager, first, start):
    """Whole-body start pose from the dataset's first frame: its 29 body joints and the pelvis tilt
    of its IMU gravity at the start position and yaw, lowered so the lowest foot contact sphere touches the floor. Only
    the waist and arms set, the feet would stand as SONIC's default (toes about 6 deg apart, the robot's about
    16 deg) and the first replayed token would twist the pelvis 9-11 deg over the planted feet."""
    import newton
    from scipy.spatial.transform import Rotation
    from humanoid_newton.engine.initial_pose import apply_initial_pose
    model = manager.get_model()
    q = manager.get_state_0().joint_q.numpy().copy()
    starts = dict(zip(model.joint_label, model.joint_q_start.numpy()))
    for name, angle in first['body'].items():
        q[starts['g1/' + name]] = angle
    for state in (manager.get_state_0(), manager.get_state_1()):
        state.joint_q.assign(q)
        state.joint_qd.zero_()
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    gx, gy, _ = first['gravity']  # gravity in the pelvis frame = R^T (0, 0, -1) for extrinsic xyz (roll, pitch, yaw)
    pitch = float(np.degrees(np.arcsin(np.clip(gx, -1., 1.))))
    roll = float(np.degrees(np.arcsin(np.clip(-gy/np.cos(np.radians(pitch)), -1., 1.))))
    pose = dict(position=[start[0], start[1], .793], rotation_deg=[roll, pitch, start[2]])
    apply_initial_pose(manager, pose)
    labels = list(model.body_label)
    bq = manager.get_state_0().body_q.numpy()
    lowest = min(float((bq[labels.index(f'/World/envs/env_0/g1/{side}_ankle_roll_link'), :3]
                        + Rotation.from_quat(bq[labels.index(f'/World/envs/env_0/g1/{side}_ankle_roll_link'), 3:7]).apply(FOOT_SPHERES))[:, 2].min())
                 for side in ('left', 'right'))
    pose['position'][2] = round(pose['position'][2]-(lowest-FOOT_SPHERE_R), 4)
    apply_initial_pose(manager, pose)
    return pose


def measured_dfx(q_sim):
    """Normalized opening (hardware order pinky, ring, middle, index, thumb bend, thumb rotation; 1 open) of one
    hand from its simulated joint angles, as the simulated rt/inspire/state (unitree_sdk2py_bridge)."""
    out = np.empty(6)
    out[INSPIRE_TO_SIM] = np.clip(1.-np.asarray(q_sim, float)/UPPER_SIM, 0., 1.)
    return out


def dfx_targets(dfx):
    """Simulated finger joint targets (rad, sim order) for a hardware-order opening."""
    return (1.-np.clip(np.asarray(dfx, float), 0., 1.)[INSPIRE_TO_SIM])*UPPER_SIM


def left_wrist_naturalness(q, names):
    """wrist_naturalness for the left wrist (same ranges)."""
    roll, pitch, yaw = (abs(np.degrees(q[names.index(f'left_wrist_{j}_joint')])) for j in ('roll', 'pitch', 'yaw'))
    return max(pitch/15., yaw/40., roll/60.)


class TokenSonic(StreamingSonic):
    """StreamingSonic that also streams 64-d SONIC tokens (ZMQ protocol v4, as run_vla_inference.py) in streamed-motion
    mode. A token message only replaces SONIC's external token (no motion window, no catch-up), so the heartbeat may
    resend the latest one while physics pauses: SONIC warns after 200 ms without a token."""
    tokens_sent = 0

    def token(self, token, enter=False):
        from gear_sonic.utils.teleop.zmq.zmq_planner_sender import build_command_message, pack_pose_message
        packet = pack_pose_message(dict(token_state=np.asarray(token, np.float32).reshape(1, -1),
                                        frame_index=np.array([self.tokens_sent], np.int64)), topic='pose', version=4)
        self.tokens_sent += 1
        packets = [packet]
        if enter:  # repeated for the first ticks: PUB may drop the very first message
            packets.insert(0, build_command_message(start=True, stop=False, planner=False))
        with self.lock:
            for message in packets:
                self.socket.send(message)
            self.packet, self.last_sent = packet, time.monotonic()
        time.sleep(.002)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start', nargs=3, type=float, default=(-2.28, -3.058, 0.), metavar=('X', 'Y', 'YAW_DEG'))  # 3 cm behind the original -2.25
    p.add_argument('--policy', default='213915', help='<policy>/<checkpoint>, <policy> or an earlier name, as '
                   'registered in evaluation/policy/*/deploy.yml')
    p.add_argument('--output', type=Path, help='run directory (new); default results/outputs/eai_clothes_aura_<time>')
    p.add_argument('--task-text', default=TASK_TEXT)
    p.add_argument('--seed', type=int, default=0, help='sampling seed base (per query: seed*100000 + frame)')
    p.add_argument('--budget-s', type=float, default=30.)  # policy seconds; real episodes last 17-29 s
    p.add_argument('--after-release-s', type=float, default=5.)
    p.add_argument('--pre-settle-s', type=float, default=2.5, help='as the expert (v16)')
    p.add_argument('--friction', type=float, default=2., help='cloth friction, mixed with each shape as sqrt(cloth*shape); '
                   'the hands are 1.0. Raised to 2.0 because the garment slid out of the half-closed hand at 1.0 (expert: 1.0)')
    p.add_argument('--cloth-particle-radius-m', type=float, default=.002,
                   help='garment-shape contact radius: the hand stops this far from the sheet, half a sheet\'s thickness. '
                   'Since 2026-11-01 from the owner\'s measurement: each garment squeezed tight is 16 cm round (20.4 cm2), '
                   'and the coarse skin\'s lower half is 44-55 cm round, so one skin sheet stands for 3.7-4.6 mm of '
                   'gathered fabric (2 mm each side; the package also has 2 mm). Before: 12 mm (chosen '
                   'so the half-closed hand squeezed the cloth under one-way contact)')
    p.add_argument('--cloth-self-contact-gap-m', type=float, default=.004,
                   help='distance two skin sheets keep apart (VBD self-contact radius): one sheet\'s thickness, 4 mm from '
                   'the same measurement (package: 2 mm)')
    p.add_argument('--cloth-display', choices=('splats', 'linen'), default='splats',
                   help='what the live cameras show: the scan splats, or the linen mesh of the simulated cloth '
                        '(cloth_linen_display.py)')
    p.add_argument('--cloth-shape-relax-s', type=float, default=.5,
                   help='starched linen (eai_cloth_runtime.ShapeKeeper): a bend relaxes back to the hung shape over about '
                   'this time; 0: plain VBD cloth. Stiff, bends slowly, follows the hand as a whole')
    p.add_argument('--cloth-shape-cluster-m', type=float, default=.25,
                   help='ShapeKeeper cluster radius: regions this size keep their shape, the garment bends between them '
                   '(0.25 m: about 22 clusters per garment; one cluster made a plank that flipped over the hand)')
    p.add_argument('--cloth-grip-pin', action='store_true',
                   help='fabric caught in a confirmed pinch follows the palm until the hand opens (eai_cloth_runtime), '
                   'and stops that hand\'s middle, index and thumb bend from closing further')
    p.add_argument('--cloth-option', action='append', default=[], metavar='KEY=VALUE',
                   help='any other eai_cloth_runtime.ClothSet field for install() (JSON value), e.g. bag_rim_m=0.01')
    p.add_argument('--cloth-hand-feedback', action='store_true',
                   help='two-way hand-cloth contact (eai_cloth_runtime.HandFeedback): the cloth\'s contact forces act on '
                   'the hand, so the fabric stops the closing fingers (motor stall, screw self-lock) and its weight hangs '
                   'on the hand; no action and no pinning')
    p.add_argument('--hand-torque-scale', type=float, default=1.,
                   help='experiment: scale the INSPIRE flexion motors\' torque limits (thumb bend, four '
                   'fingers; not thumb rotation) for this run only: the eval\'s clip and MuJoCo\'s actuator ranges. The '
                   'registered hand stays at 2.7 / 1.25 N m (docs/unitree_g1/01_body_and_motors.md). With one-way cloth '
                   'contact the cloth never pushes a finger, so this matters with --cloth-hand-feedback')
    p.add_argument('--cloth-vertices', type=int, default=eai_cloth_runtime.COARSE_VERTICES,
                   help='physics vertices per garment (250: 4 cm edges; 600: 2.5 cm; 1000: 2 cm)')
    p.add_argument('--cloth-iterations', type=int, default=eai_cloth_runtime.ITERATIONS,
                   help='VBD iterations per physics step (600 vertices: 15)')
    p.add_argument('--cloth-self-contact-within', action='store_true', help='self contact within each garment too')
    p.add_argument('--cloth-hook-mode', choices=('rail', 'loop'), default='rail',
                   help='rail: the hook rule (no sideways motion); loop: the garments hang by a collar band on the hook '
                        'capsules, by contact (eai_cloth_runtime.hook_loop)')
    p.add_argument('--cloth-substeps', type=int, default=1, help='cloth substeps per 5 ms physics step')
    p.add_argument('--cloth-fill-young', type=float, default=0.,
                   help='Young modulus [Pa] of the soft tetrahedra filling each garment (the folded layers inside the '
                        'scanned bundle, eai_cloth_runtime.garment_fill); 0: the hollow skin')
    p.add_argument('--cloth-hand-hulls', action=argparse.BooleanOptionalAction, default=True,
                   help='cloth meets the hands\' convex hulls, as the rigid contacts (default); '
                        '--no-cloth-hand-hulls: the vendor meshes')
    p.add_argument('--port', type=int, default=5556)
    p.add_argument('--garment', default='GreenLinen')
    p.add_argument('--replay-actions', type=Path, help='with --replay-episode: play this stitched action file (rows, '
                   'layout) instead of the recorded actions')
    p.add_argument('--replay-episode', type=int, metavar='EPISODE',
                   help='no policy: replay this real episode\'s recorded SONIC tokens and measured hands (ReplayClient)')
    p.add_argument('--dataset-init', type=int, metavar='EPISODE',
                   help='start as the real client (command o, then p): hands to the episode\'s first-frame hands, waist '
                        'and arms over --dataset-init-s (smoothstep) to its first frame, held 0.5 s, then streamed motion '
                        'from its first-frame token, which with those hands is the first history row (the real '
                        'ExecutedActionHistory)')
    p.add_argument('--dataset-init-s', type=float, default=1.5, help='waist/arm transition (the real client uses 3 s; '
                   'user 2026-10-24: 1.5 s)')
    p.add_argument('--start-hands', choices=('vendor-open', 'real'), default='vendor-open',
                   help='hands before the policy starts: vendor-open (all joints 0, thumb not rotated: measured thumb '
                        'rotation 1) or real: the real dataset\'s open hand, DFX [1,1,1,1,1,0] (thumb rotated 75 deg; '
                        'the measured rotation is 0 in 95 %% of wb_my_task_sonic_v11 frames)')
    p.add_argument('--render-frames', choices=('all', 'policy'), default='all',
                   help='live camera frames rendered: all (every 30 fps frame) or policy: only the frames a query reads '
                        '(its frame; for a two-frame history also the frame STRIDE earlier), each stepped --render-steps '
                        'times (iteration speed, user 2026-10-24)')
    p.add_argument('--render-steps', type=int, default=8, help='renderer steps per sparse frame (--render-frames policy)')
    p.add_argument('--seed-history', choices=('none', 'standing'), default='none',
                   help='history rows before policy frame 0: none (invalid, the first query sees no history) or '
                        'standing: what was executed before it, SONIC\'s standing token with the hands as measured '
                        '(dfx78: open virtual hands, the dataset\'s 0), as training sees at a recording\'s first frames')
    p.add_argument('--hand-dent', type=float, default=.003, help='live render: cell hand dent clearance (the offline '
                   'renderer\'s default) on the --garment garment; 0: off')
    add_appearance_arguments(p)
    args = p.parse_args()
    appearance = appearance_from_args(args)
    holder = eai_cloth_runtime.install(friction=args.friction, particle_radius_m=args.cloth_particle_radius_m,
                                       self_contact_gap_m=args.cloth_self_contact_gap_m,
                                       coarse_vertices=args.cloth_vertices,
                                       iterations=args.cloth_iterations,
                                       self_contact_within=args.cloth_self_contact_within,
                                       hand_hulls=args.cloth_hand_hulls, hook_mode=args.cloth_hook_mode,
                                       substeps=args.cloth_substeps,
                                       **(dict(fill=True, fill_young_pa=args.cloth_fill_young)
                                          if args.cloth_fill_young > 0 else {}),
                                       shape_relax_s=args.cloth_shape_relax_s,
                                       shape_cluster_m=args.cloth_shape_cluster_m,
                                       grip_pin=args.cloth_grip_pin, hand_feedback=args.cloth_hand_feedback,
                                       **{k: json.loads(v) for k, v in (o.split('=', 1) for o in args.cloth_option)})
    task, source_scene = load_project_task(SCENARIO, hand='inspire')
    source_scene = eai_cloth_runtime.clothes_scene(source_scene)
    scene = resolve_scene_initialization(source_scene, task=task, enabled=False, lighting_enabled=False)
    x0, y0, yaw0 = map(float, args.start)
    scene['robot_initial_pose'] = dict(position=[x0, y0, .793], rotation_deg=[0., 0., yaw0])
    task['physics']['cuda_graph'] = False  # the garment solver replays its own graphs
    task['physics']['contact_overrides'] = list(task['physics'].get('contact_overrides', []))+eai_cloth_runtime.PROP_CONTACT_OVERRIDES
    output = args.output.resolve() if args.output else REPO_ROOT/'results/outputs'/f'eai_clothes_aura_{datetime.now():%H%M%S}'
    output.mkdir(parents=True)
    report = dict(level='single_attempt_debug', controller=f'policy {args.policy}', seed_history=args.seed_history, start_hands=args.start_hands,
                  render_frames=args.render_frames, render_steps=args.render_steps,
                  dataset_init_episode=args.dataset_init,
                  cloth_display=args.cloth_display, cloth_vertices=args.cloth_vertices,
                  cloth_iterations=args.cloth_iterations, cloth_self_contact_within=args.cloth_self_contact_within,
                  cloth_hand_hulls=args.cloth_hand_hulls, cloth_hook_mode=args.cloth_hook_mode,
                  cloth_substeps=args.cloth_substeps, cloth_fill_young_pa=args.cloth_fill_young,
                  start=[x0, y0, yaw0],
                  garment=args.garment, task_text=args.task_text, seed=args.seed, budget_s=args.budget_s, stages=[])
    report['scene_appearance'] = appearance
    write_appearance_record(output, appearance)
    snapshots, cloth_frames = [], dict(time_s=[], positions=[], awake=[])
    frames = dict(state={}, dfx={}, token={}, time={}, hand7={}, command={})  # per policy frame: state44, measured
    # DFX12, executed token; dfx78: executed virtual hands (left 7, right 7, group order) and their DFX6 commands
    chunks = []  # per query: (frame, physical 40x76 chunk)
    run_state = {}
    sonic = policy = cameras = subscriber = writer = None
    trace_file = (output/'policy_trace.jsonl').open('x')
    try:
        # The model loads first: its loader refuses while any SONIC controller process runs.
        t_load = time.monotonic()
        policy = (ReplayClient(args.replay_episode, actions=args.replay_actions) if args.replay_episode is not None
                  else PolicyClient(output, policy=args.policy, task=args.task_text))
        report['policy_server'] = {k: policy.report.get(k) for k in ('policy', 'checkpoint', 'head_sha256', 'task_text',
                                                                     'frame_stride', 'load_seconds', 'checkpoint_step',
                                                                     'method', 'history_length', 'weights_sha256',
                                                                     'step', 'execution_steps')}
        layout = report['policy_layout'] = policy.layout
        width = 78 if layout == 'dfx78' else 76
        converter = G1ToInspireHandConverter() if layout == 'dfx78' else None
        print('policy loaded', round(time.monotonic()-t_load, 1), 's', flush=True)
        with project_simulation(task, scene, output, render=False) as (sim, _):
            manager, model = sim.physics_manager, sim.physics_manager.get_model()
            solver, cloths = manager._solver, holder['cloths']
            dt = task['physics']['dt_s']
            view, sonic_config = seed_sonic(sim, task, scene)
            names = list(view.groups['body'])
            if names != BODY29:
                raise RuntimeError(f'Unexpected SONIC body joint order: {names}')
            if args.hand_torque_scale != 1.:  # flexion motors of both hands, this run only
                mjm = solver.rigid.mjw_model
                ranges = {k: getattr(mjm, k).numpy() for k in ('actuator_ctrlrange', 'actuator_forcerange')}
                scaled = [n for g in ('left_hand', 'right_hand') for n in view.groups[g] if 'thumb_yaw' not in n]
                for n in scaled:
                    view.limits[n] *= args.hand_torque_scale
                    for r in ranges.values():
                        r[..., view.aindices[n], :] *= args.hand_torque_scale
                for k, r in ranges.items():
                    getattr(mjm, k).assign(r)
                print(f'Hand torque x{args.hand_torque_scale}: ' + ', '.join(f'{n} {view.limits[n]:.2f}' for n in scaled),
                      flush=True)
            report['hand_torque_scale'] = args.hand_torque_scale
            report['cloth_particle_radius_m'] = args.cloth_particle_radius_m
            report['cloth_shape_relax_s'], report['cloth_friction'] = args.cloth_shape_relax_s, args.friction
            report['cloth_shape_cluster_m'] = args.cloth_shape_cluster_m
            report['cloth_grip_pin'] = args.cloth_grip_pin
            report['cloth_hand_feedback'] = args.cloth_hand_feedback
            report['cloth_options'] = list(args.cloth_option)
            report['cloth_material'] = dict(garment_mass_kg=cloths.garment_mass_kg, contact_share=cloths.contact_share,
                                            **{k: cloths.cfg[k] for k in ('particle_radius_m', 'self_contact_gap_m',
                                                                          'edge_ke', 'tri_ke', 'contact_stiffness')})
            report['replay_actions'] = str(args.replay_actions) if args.replay_actions else None
            report['hand_feedback_log'] = []  # sampled finger cloth torques while the fabric resists (N m)
            first = dataset_first_frame(args.dataset_init) if args.dataset_init is not None else None
            if first is not None:
                report['start_pose'] = pose_first_frame(manager, first, (x0, y0, yaw0))
                view.refresh_after_seed()
            obs = view.prepare_obs()
            q_stand = np.asarray(obs['body_q'], float).copy()
            labels = list(model.body_label)
            report['body_labels'] = labels  # write_run writes the recording files only with them
            run_state['solver'] = solver
            body = {label.rsplit('/', 1)[-1]: i for i, label in enumerate(labels) if '/g1/' in label}
            mjcf = asset_file(task['robot_asset'], task['robot_mjcf_field'])
            palm_points = {side: robot_clouds(mjcf, spacing=.004)[1][f'{side}_hand_base_link'] for side in ('right', 'left')}
            k_g = [g.name for g in cloths.garments].index(args.garment)
            lo, hi = (r-cloths.start for r in cloths.ranges[k_g])
            body_now = lambda: manager.get_state_0().body_q.numpy().astype(float)
            garment_q = lambda: manager.get_state_0().particle_q.numpy()[lo:hi].astype(float)
            sonic = TokenSonic(task, view, sonic_config, output/'controller', port=args.port)
            sonic.start(obs, q_stand)
            gc.freeze()  # the scene build's objects out of every later collection
            from gear_sonic.utils.data_collection.zmq_state_subscriber import ZMQStateSubscriber
            subscriber = ZMQStateSubscriber(host='127.0.0.1', port=5557)
            start_hand = HANDS_OPEN if args.start_hands == 'vendor-open' else dfx_targets([1., 1., 1., 1., 1., 0.])
            state = dict(step=0, stage='settle', hands=dict(right_hand=start_hand.copy(), left_hand=start_hand.copy()))
            init = q_init = None
            if args.dataset_init is not None:
                init = first
                if layout == 'dfx78':  # the virtual hands through the converter, as the real client publishes them
                    init['hand7'] = np.r_[init['hand7_recorded'][0][GROUP], init['hand7_recorded'][1][GROUP]]
                    hands0 = np.r_[converter.convert(init['hand7_recorded'][0], 'left', 'actuated'),
                                   converter.convert(init['hand7_recorded'][1], 'right', 'actuated')]
                else:  # feedback76: the measured first-frame hands
                    hands0 = np.asarray(init['dfx'], float)
                state['hands'] = dict(left_hand=dfx_targets(hands0[:6]), right_hand=dfx_targets(hands0[6:]))
                q_init = q_stand.copy()
                for name, value in init['upper'].items():
                    q_init[names.index(name)] = value
                report['dataset_init'] = dict(episode=args.dataset_init, hands_dfx=np.round(hands0, 3).tolist(),
                                              upper={n: round(v, 4) for n, v in init['upper'].items()})

            def record():
                if not state.get('recording', True):  # the pre-settle is not part of the episode (expert v16)
                    return
                s = manager.get_state_0()
                # body poses kept as arrays until written (as lists, write_run's format): a minute of list snapshots is a
                # few million Python floats, and a full garbage collection over them holds the GIL long enough to starve
                # the LowState heartbeat
                snapshots.append(dict(sim_time=state['step']*dt, stage=state['stage'], body_q=s.body_q.numpy().copy()))
                cloth_frames['time_s'].append(state['step']*dt)
                cloth_frames['positions'].append(s.particle_q.numpy().astype(np.float32))
                cloth_frames['awake'].append(solver.awake())

            finger_stop = {}  # --cloth-grip-pin: hand group -> sim joint limits while it holds pinned fabric
            feedback_trace = run_state['feedback_trace'] = []  # --cloth-hand-feedback: last 60 steps (t, peak N, body, nefc)

            def physics_step(hand_goals):
                """One lockstep physics step; hands on their PD targets (expert gains); snapshot every 7 steps."""
                nonlocal obs
                commands = sonic.body_commands(obs, state['step'])
                if args.cloth_grip_pin:  # the fabric stops the pinching fingers: from the pin on,
                    # middle, index and thumb bend close no further than at the pin; opening is free
                    holding = {f'{side}_hand' for side, _ in solver.grip.values()}
                    for group in holding-set(finger_stop):
                        finger_stop[group] = np.full(6, np.inf)
                        pinch = np.asarray(INSPIRE_TO_SIM)[[2, 3, 4]]  # hardware middle, index, thumb bend
                        finger_stop[group][pinch] = obs[group+'_q'][pinch]
                    for group in set(finger_stop)-holding:
                        del finger_stop[group]
                for group, goal in hand_goals.items():
                    if group in finger_stop:
                        # the release follows the policy's command, as a real hand holding fabric lets go when told
                        # to open (the measured closure rests on the stop)
                        commanded = np.asarray(goal)[np.asarray(INSPIRE_TO_SIM)[[3, 2]]]  # hardware index, middle
                        solver.command_closure[group.split('_')[0]] = float(np.mean(
                            commanded/UPPER_SIM[np.asarray(INSPIRE_TO_SIM)[[3, 2]]]))
                        goal = np.minimum(goal, finger_stop[group])
                    elif args.cloth_grip_pin:
                        solver.command_closure.pop(group.split('_')[0], None)
                    tau = INSPIRE_SIM_KP*(goal-obs[group+'_q'])-INSPIRE_SIM_KD*obs[group+'_dq']
                    commands.update({n: float(np.clip(v, -view.limits[n], view.limits[n]))
                                     for n, v in zip(view.groups[group], tau)})
                if args.cloth_hand_feedback:  # the cloth's resistance on each finger against its motor torque
                    solver.finger_feedback(manager.get_state_0(), manager.get_control(),
                                           {n: commands[n] for g in hand_goals for n in view.groups[g]}, dt)
                    peak, body_ = solver.feedback.peak
                    feedback_trace.append((round(state['step']*dt, 3), round(peak, 2), labels[body_].rsplit('/', 1)[-1]
                                           if body_ >= 0 else '', int(solver.rigid.mjw_data.nefc.numpy()[0])))
                    del feedback_trace[:-60]
                    if state['step'] % SNAPSHOT_STEPS == 0 and solver.feedback.last:
                        report['hand_feedback_log'].append(
                            [round(state['step']*dt, 3), feedback_trace[-1][1:]]
                            + [[n.replace('_joint', ''), round(c, 3), round(a, 3)]
                               for n, (c, a) in solver.feedback.last.items() if c])
                view.write_named_controls(commands)
                sim.step(render=False)
                obs = view.prepare_obs()
                state['step'] += 1
                if state['step'] % SNAPSHOT_STEPS == 0:
                    record()
                if obs['floating_base_pose'][2] < .6:
                    raise StageFailure(f'robot fell: pelvis at {obs["floating_base_pose"][2]:.2f} m')

            def physics_tick():
                """One SONIC policy period (four physics steps) with the hands on state['hands']."""
                for _ in range(4):
                    physics_step(state['hands'])

            def stage(name, **evidence):
                entry = dict(name=name, t=round(state['step']*dt, 3), **evidence)
                report['stages'].append(entry)
                print(json.dumps(entry), flush=True)

            try:
                if args.pre_settle_s > 0:  # as the expert (v16): garments to rest in this runtime, then frozen there
                    state['recording'] = False
                    lo_, hi_ = cloths.ranges[0][0]-cloths.start, cloths.ranges[-1][1]-cloths.start
                    before = manager.get_state_0().particle_q.numpy()[lo_:hi_].astype(float).copy()
                    for k_ in range(len(cloths.garments)):
                        solver.set_state(k_, eai_cloth_runtime.HANGING, state['step']*dt)
                    for i in range(int(args.pre_settle_s*50)):
                        sonic.send(q_stand, np.zeros_like(q_stand))
                        physics_tick()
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
                    report['pre_settle'] = dict(seconds=args.pre_settle_s, moved_median_cm=round(float(np.median(moved_))*100, 2),
                                                moved_max_cm=round(float(moved_.max())*100, 2),
                                                final_peak_speed_cm_s=round(float(speed.max())*100, 2))
                    print('pre_settle', json.dumps(report['pre_settle']), flush=True)
                    state['recording'] = True
                # the live renderer starts on the first recorded frame (garments frozen) and builds during the settle
                meta = dict(body_labels=labels, scene=scene, task_layout=eai_cloth_runtime.CLOTHES_TASK,
                            robot_mjcf=str(mjcf.relative_to(REPO_ROOT)))
                coarse = {f'{name}{k}': np.asarray(getattr(cg, name)) for k, cg in enumerate(cloths.coarse)
                          for name in COARSE_FIELDS}
                ranges = np.array(eai_cloth_runtime.display_ranges(cloths))-cloths.start  # without hook loops
                cloth_now = lambda: manager.get_state_0().particle_q.numpy()[cloths.start:cloths.stop].astype(np.float32)
                first = dict(index=-1, time_s=state['step']*dt, body_q=body_now(), cloth=cloth_now(),
                             free_at=[np.inf]*len(cloths.garments))
                cameras = RobotCameraProcess(output/'live_cameras', dict(meta=appearance_metadata(meta, appearance), first=first, coarse_arrays=coarse,
                                                                         ranges=ranges, hand_dent=args.hand_dent,
                                                                         cloth_display=args.cloth_display,
                                                                         steps_per_frame=(1 if args.render_frames == 'all'
                                                                                          else args.render_steps),
                                                                         dent_garments=(args.garment,)))
                # settle: planner idle for 3 s with the standing arms (expert without --at-stance)
                if init is None:
                    for i in range(150):
                        sonic.send(q_stand, np.zeros_like(q_stand))
                        physics_tick()
                else:  # command o: waist and arms to the dataset's first frame (smoothstep), then 0.5 s held
                    ramp = max(1, int(round(args.dataset_init_s*50)))
                    for i in range(ramp+25):
                        a = min(1., (i+1)/ramp)
                        sonic.send(q_stand+a*a*(3-2*a)*(q_init-q_stand), np.zeros_like(q_stand))
                        physics_tick()
                    report['dataset_init']['upper_error_max_rad'] = round(float(np.abs(
                        np.asarray(obs['body_q'], float)-q_init)[[names.index(n) for n in UPPER17]].max()), 4)
                stage('settle', pelvis=obs['floating_base_pose'][:3].round(3).tolist())
                q_hold = q_stand if init is None else q_init

                # streamed motion with SONIC's own current token (encoder output in the planner settle)
                token0 = None
                for _ in range(100):
                    msg = subscriber.get_msg()
                    if msg is not None and np.asarray(msg.get('token_state', [])).size == 64:
                        token0 = np.asarray(msg['token_state'], np.float32).ravel()
                        break
                    sonic.send(q_hold, np.zeros_like(q_hold))
                    physics_tick()
                if token0 is None:
                    raise RuntimeError('SONIC published no 64-d token_state on g1_debug')
                state['stage'] = 'switch'
                pelvis0 = obs['floating_base_pose'][:3].copy()
                for i in range(25):  # command p seeds streamed motion with the dataset's first-frame token
                    sonic.token(token0 if init is None else init['token'], enter=i < 5)
                    physics_tick()
                stage('switch', seed_token_absmax=round(float(np.abs(token0).max()), 4),
                      pelvis=obs['floating_base_pose'][:3].round(3).tolist(),
                      pelvis_moved_m=round(float(np.linalg.norm(obs['floating_base_pose'][:2]-pelvis0[:2])), 4))

                # policy: 30 fps policy frames from s0; tokens per SONIC tick, hands per physics step
                state['stage'] = 'policy'
                s0 = state['step']
                frame_step = lambda k: s0+int(round(k/FPS/dt))
                chunk = dict(start=None, action=None, hand0=None, next=0)
                events = dict(woke=None, grasp=None, off_hook=None, held=None, release=None)
                clear_since, budget_frames, stop_frame = None, int(round(args.budget_s*FPS)), None
                queries, k, wall0 = [], 0, time.monotonic()
                from gear_sonic.utils.video import H264Writer
                writer, video_next = H264Writer(output/'policy_cameras.mp4', FPS, 640*len(MOUNTS), 480), 0

                def frame_of_step(step):
                    """The policy frame a physics step belongs to: the last k with frame_step(k) <= step."""
                    f = int(np.floor((step-s0)*dt*FPS+1e-9))
                    while frame_step(f+1) <= step:
                        f += 1
                    while f > 0 and frame_step(f) > step:
                        f -= 1
                    return f

                def hand_goal_dfx(step):
                    """Hardware-order opening (left 6, right 6) at this step: the chunk's predicted measured openings
                    (row h at frame start+1+h) interpolated from the opening measured at the query frame."""
                    u = float(np.clip((step-s0)*dt*FPS-chunk['start'], 0., HORIZON))
                    traj = np.vstack([chunk['hand0'][None], np.clip(chunk['action'][:, 64:76], 0., 1.)])
                    i = int(np.floor(u))
                    a, i1 = u-i, min(i+1, HORIZON)
                    return (1.-a)*traj[i]+a*traj[i1]

                submitted = []  # rendered frame indices, in order
                two_frames = policy.report.get('history_length', 2) >= 2  # AURA: the frame STRIDE earlier too
                video_frames = int(policy.report.get('video_frames') or 0)  # FastWAM: frames t-32..t of both cameras
                history_fallbacks = []

                def collect(upto):
                    """Rendered frames up to `upto` into policy_cameras.mp4, in order."""
                    nonlocal video_next
                    pending = [i for i in submitted if video_next <= i <= upto]
                    if pending:
                        cameras.wait(pending[-1])
                    for i in pending:
                        images = cameras.done[i]
                        writer.write(np.concatenate([images[m] for m in MOUNTS], axis=1))
                    video_next = max(video_next, upto+1)

                def query(t):
                    collect(t)
                    h = max(0, t-STRIDE)
                    if h not in cameras.done:  # sparse rendering: one-frame policies ignore it; AURA with a chunk
                        if two_frames:          # shorter than STRIDE takes the nearest earlier rendered frame
                            history_fallbacks.append(t)
                        h = max([i for i in cameras.done if i <= h] or [t])
                    to_cam = lambda images: dict(ego_view=images['head'], chest=images['chest'])
                    video = None
                    if video_frames:  # before frame 0 the earliest frame repeats (the real FastWAMCameraHistory)
                        window = range(t-video_frames+1, t+1)
                        if any(f >= 0 and f not in cameras.done for f in window):  # sparse rendering
                            history_fallbacks.append(t)
                            print(f'frame {t}: camera history incomplete, nearest earlier frames used', flush=True)
                        picks = [max([i for i in cameras.done if i <= f] or [min(cameras.done)]) for f in window]
                        video = {c: np.stack([cameras.done[i][m] for i in picks])
                                 for c, m in (('ego_view', 'head'), ('chest', 'chest'))}
                    past = np.zeros((HORIZON, width), np.float32)
                    valid = np.zeros(HORIZON, np.float32)
                    for row, f in enumerate(range(t-HORIZON, t)):
                        if f >= 0:
                            past[row, :64] = frames['token'][f]
                            past[row, 64:] = frames['hand7'][f] if layout == 'dfx78' else frames['dfx'][f]
                            valid[row] = 1.
                        elif f == -1 and init is not None:  # the row the real client records at p
                            past[row, :64] = init['token']
                            past[row, 64:] = init['hand7'] if layout == 'dfx78' else frames['dfx'][0]
                            valid[row] = 1.
                        elif args.seed_history == 'standing':
                            past[row, :64] = token0
                            past[row, 64:] = 0. if layout == 'dfx78' else frames['dfx'][0]
                            valid[row] = 1.
                    t0 = time.monotonic()
                    meta_, out = policy.predict(frame=t, history_frame=h, current=to_cam(cameras.done[t]),
                                                history=to_cam(cameras.done[h]), state=frames['state'][t],
                                                past_actions=past, history_valid=valid, seed=args.seed*100000+t,
                                                video=video)
                    action = out['action']
                    hands = action[:, 64:76] if layout == 'feedback76' else np.zeros((0, 12))  # dfx78: joint angles
                    entry = dict(frame=t, sim_time=round(state['step']*dt, 3), execution_steps=meta_['execution_steps'],
                                 sampling_steps=meta_['sampling_steps'], encode_s=meta_['encode_s'], head_s=meta_['head_s'],
                                 wall_s=round(time.monotonic()-t0, 3), history_rows=int(valid.sum()),
                                 router_max=round(float(out['router'].max()), 4),
                                 router_mean=round(float(out['router'].mean()), 4),
                                 token_absmax=round(float(np.abs(action[:, :64]).max()), 4),
                                 hand_out_of_range=int(((hands < 0) | (hands > 1)).sum()))
                    queries.append(entry)
                    chunks.append((t, action.copy()))
                    chunk.update(start=t, action=action, hand0=frames['dfx'][t].copy(),
                                 next=t+max(1, min(REPLAN, int(meta_['execution_steps']))))
                    cameras.forget_before(max(0, t+1-max(STRIDE, video_frames)))

                def hand_at(side, bq, x):
                    pose = bq[body[f'{side}_hand_base_link']]
                    centre = pose[:3]+Rotation.from_quat(pose[3:7]).apply(CENTER[side])
                    return int((np.linalg.norm(x-centre, axis=1) < AT_HAND_M).sum())

                while True:
                    if state['step'] == frame_step(k):  # policy frame k: observe, render, maybe query
                        bq, x = body_now(), garment_q()
                        dfx = np.r_[measured_dfx(obs['left_hand_q']), measured_dfx(obs['right_hand_q'])]
                        frames['dfx'][k] = dfx
                        frames['state'][k] = state44(obs['body_q'], dfx[:6], dfx[6:], obs['floating_base_pose'][3:7])
                        frames['time'][k] = state['step']*dt
                        free_at = [next((e['time_s'] for e in solver.events if e['garment'] == g.name and e['state'] == 'free'),
                                        np.inf) for g in cloths.garments]
                        if (args.render_frames == 'all' or k == chunk['next']
                                or (two_frames and k == max(0, chunk['next']-STRIDE))):
                            cameras.submit(dict(index=k, time_s=state['step']*dt, body_q=bq, cloth=cloth_now(),
                                                free_at=free_at))
                            submitted.append(k)
                        # rendered while physics pauses: the renderer running beside physics starved SONIC's lockstep
                        # (it lost LowState for 0.5 s in a physics step and stopped)
                        collect(k)
                        if k == chunk['next']:
                            query(k)
                        if layout == 'dfx78':  # this frame's chunk row: virtual hands -> DFX6 command, held over the frame
                            hand7 = chunk['action'][int(np.clip(k-chunk['start'], 0, HORIZON-1)), 64:78]
                            frames['hand7'][k] = hand7.astype(np.float32)
                            frames['command'][k] = state['command'] = np.r_[converter.convert(hand7[:7], 'left'),
                                                                            converter.convert(hand7[7:], 'right')]
                        at = {side: hand_at(side, bq, x) for side in ('right', 'left')}
                        palm = {side: round(float(cKDTree(to_world(palm_points[side], bq[body[f'{side}_hand_base_link']]))
                                                  .query(x)[0].min()), 4) for side in ('right', 'left')}
                        garment_state = solver.states[k_g]
                        q_body = np.asarray(obs['body_q'], float)
                        row = dict(frame=k, sim_time=round(state['step']*dt, 4), wall_s=round(time.monotonic()-wall0, 2),
                                   garment=garment_state, at_hand=at,
                                   palm_gap_m=palm, dfx=np.round(dfx, 4).tolist(),
                                   wrist_naturalness=dict(right=round(float(wrist_naturalness(q_body, names)), 3),
                                                          left=round(float(left_wrist_naturalness(q_body, names)), 3)),
                                   pelvis=obs['floating_base_pose'][:3].round(4).tolist(), query=k == chunk['start'])
                        trace_file.write(json.dumps(row)+'\n')
                        t_now = round(state['step']*dt, 3)
                        if events['woke'] is None and garment_state != eai_cloth_runtime.FROZEN:  # a hand within 10 cm
                            events['woke'] = dict(frame=k, t=t_now)
                            stage('garment_woke', at_hand=at, palm_gap_m=palm)
                        for side in ('right', 'left'):  # a hand closing on the garment: the grasp moment
                            opening = float(np.mean(dfx[(6 if side == 'right' else 0):(6 if side == 'right' else 0)+4]))
                            if events['grasp'] is None and at[side] >= 2 and opening < CLOSING_OPENING:
                                events['grasp'] = dict(frame=k, hand=side, palm_gap_m=palm[side],
                                                       vertices_at_hand=at[side], opening=round(opening, 3),
                                                       wrist_naturalness=row['wrist_naturalness'][side])
                                stage('grasp', **events['grasp'])
                                events['grasp']['t'] = t_now
                        if events['off_hook'] is None and garment_state == eai_cloth_runtime.FREE:
                            events['off_hook'] = dict(frame=k, t=t_now, at_hand=at)
                            stage('off_hook', at_hand=at, garment_centroid=x.mean(0).round(3).tolist())
                        if events['off_hook'] is not None and events['held'] is None and max(at.values()) >= 2:
                            events['held'] = dict(frame=k, t=t_now, at_hand=at)
                            stage('held', at_hand=at, garment_rise_m=round(float(x.mean(0)[2]), 3))
                        if events['held'] is not None and events['release'] is None:
                            clear_since = (clear_since if clear_since is not None else k) if max(at.values()) == 0 else None
                            if clear_since is not None and k-clear_since >= RELEASE_FRAMES:
                                share = outline_share(x)
                                events['release'] = dict(frame=clear_since, released_at_s=round(frame_step(clear_since)*dt, 3),
                                                         garment_in_hamper=round(share, 3))
                                stage('release', **events['release'])
                                events['release']['t'] = t_now
                                stop_frame = k+int(round(args.after_release_s*FPS))
                        if k >= budget_frames or (stop_frame is not None and k >= stop_frame):
                            break
                        k += 1
                    if (state['step']-s0) % 4 == 0:  # SONIC tick: the token of this tick's frame
                        f = frame_of_step(state['step'])
                        h = int(np.clip(f-chunk['start'], 0, HORIZON-1))
                        token = chunk['action'][h, :64]
                        frames['token'][f] = token
                        sonic.token(token)
                    goal = hand_goal_dfx(state['step']) if layout == 'feedback76' else state['command']
                    physics_step(dict(left_hand=dfx_targets(goal[:6]), right_hand=dfx_targets(goal[6:])))
                collect(k)
                x = garment_q()
                share_end = outline_share(x)
                report['policy'] = dict(frames=k+1, seconds=round((state['step']-s0)*dt, 3), queries=len(queries),
                                        mean_execution_steps=round(float(np.mean([q['execution_steps'] for q in queries])), 2),
                                        mean_query_wall_s=round(float(np.mean([q['wall_s'] for q in queries])), 3),
                                        mean_render_s=round(float(np.mean(cameras.render_seconds)), 3),
                                        hand_out_of_range=int(sum(q['hand_out_of_range'] for q in queries)),
                                        oom_retries=policy.oom_retries, rendered_frames=len(submitted),
                                        history_fallbacks=history_fallbacks,
                                        query_log=queries)
                report['events'] = events
                report['garment_in_hamper_end'] = round(share_end, 3)
                stage('end', garment_in_hamper=round(share_end, 3), garment_state=solver.states[k_g],
                      garment_centroid=x.mean(0).round(3).tolist())
                report['stop_reason'] = ('released' if stop_frame is not None and k >= stop_frame else 'budget')
            except StageFailure as failure:
                report['stop_reason'] = str(failure)
                print('STOP:', failure, flush=True)
    except BaseException as error:
        report['stop_reason'] = f'error: {type(error).__name__}: {error}'
        raise
    finally:
        if 'solver' in run_state:
            report['cloth_events'] = list(run_state['solver'].events)
            report['grip_events'] = list(getattr(run_state['solver'], 'grip_events', []))
        if run_state.get('feedback_trace'):
            report['hand_feedback_trace_tail'] = list(run_state['feedback_trace'])
        trace_file.close()
        for closer in (writer.release if writer is not None else None, subscriber.close if subscriber is not None else None,
                       sonic.close if sonic is not None else None, cameras.close if cameras is not None else None,
                       policy.close if policy is not None else None):
            if closer is not None:
                try:
                    closer()
                except Exception as error:  # keep closing the rest; the run's files are written below
                    print('close failed:', error, flush=True)
        snapshots = [dict(row, body_q=row['body_q'].tolist()) for row in snapshots]
        write_run(output, report, snapshots, cloth_frames, holder.get('cloths'), task, scene)
        if frames['state']:
            order = sorted(frames['state'])
            np.savez_compressed(output/'policy_arrays.npz', frame=np.array(order), time_s=np.array([frames['time'][f] for f in order]),
                                state44=np.stack([frames['state'][f] for f in order]),
                                dfx12=np.stack([frames['dfx'][f] for f in order]),
                                token=np.stack([frames['token'].get(f, np.full(64, np.nan)) for f in order]),
                                query_frame=np.array([f for f, _ in chunks]), chunk=np.stack([a for _, a in chunks])
                                if chunks else np.zeros((0, 40, 76)),
                                **({} if not frames['hand7'] else dict(
                                    hand7=np.stack([frames['hand7'].get(f, np.full(14, np.nan)) for f in order]),
                                    dfx_command=np.stack([frames['command'].get(f, np.full(12, np.nan)) for f in order]))))
        print(json.dumps({k: v for k, v in report.items() if k not in ('body_labels',)}, indent=1, default=str))
        print('output', output.relative_to(REPO_ROOT))


if __name__ == '__main__':
    main()
