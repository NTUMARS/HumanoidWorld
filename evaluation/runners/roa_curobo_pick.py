"""ROA + cuRobo right-hand pick of a settled bottle beside the room001 dining table.

Stages follow the mandatory hand sequence: open (both hands, while standing and
waiting for the bottles to settle), orient (cuRobo transit to an oriented
pregrasp above the measured bottle), approach (vertical line), settle, close,
lift_check. A MuJoCo-Jacobian outer loop corrects ROA arm tracking error from the
measured hand pose. Each stage has measured gates; failures stop the episode.
This is a single experimental attempt, not a qualified skill or task success.
"""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json
import hashlib
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from humanoid_newton.controllers.registry import create_reference_controller
from humanoid_newton.engine.contacts import NewtonContactReader
from gear_sonic.utils.mujoco_sim.unitree_sdk2py_bridge import INSPIRE_SIM_KD, INSPIRE_SIM_KP
from humanoid_newton.engine.scene_builder import AssetBinding
from humanoid_newton.runtime.project_catalog import REPO_ROOT, _named, _read, asset_file, load_project_task
from humanoid_newton.runtime.project_scene import project_simulation
from humanoid_newton.runtime.scene_initialization import resolve_scene_initialization
from humanoid_newton.teleop.project_session import seed_sonic

sys.path.insert(0, str(Path(__file__).parent))
from roa_curobo_table_reach import ARMS_DOWN, HAND_OPEN, TABLE_SLAB_M, TABLE_TOP_Z  # noqa: E402
from scalebfm_room001_stand import H264Recorder  # noqa: E402
from pour_props import (DROPLET_R, GLASS_HEIGHT, GLASS_INNER_R, GLASS_WALL,  # noqa: E402
                        write_pour_props)
from native_grasp_validation import NativeGraspValidation, GraspValidationFailure  # noqa: E402

RIGHT_ARM = ['right_shoulder_pitch_joint', 'right_shoulder_roll_joint', 'right_shoulder_yaw_joint',
             'right_elbow_joint', 'right_wrist_roll_joint', 'right_wrist_pitch_joint', 'right_wrist_yaw_joint']
# Official INSPIRE RH56DFX right hand base frame: fingers extend along +y, curl toward -x (palm
# normal -x), fingers spread along z and the thumb closes from +z (the Unitree model's hand frame
# rotated 180 deg about x). Centre is relative to the bottle's colliding body cylinder; chosen with
# check_inspire_cylinder_wrap.py --colliders --reference-mjcf on the colliding primitives with the
# thumb fully opposed (yaw 1.3): the open hand slides 12 cm along the fingers so the bottle enters
# the thumb-finger C gap without touching; closed to 1.344 rad, the four fingers penetrate 10-15 mm
# and the thumb 25 mm. Of the passing centres, z <= 0.004 keeps the hand (open extent down to
# z_h = -27 mm) clear of the table top: here ~1.8 cm. The Unitree-screened centre ([-.045, -.13, .02]
# in its frame) let the official middle finger hit the bottle on the approach.
GRASP_CENTER_H = np.array([-.0533, .1077, -.0040])
FINGERS_H = np.array([0., 1., 0.])  # hand-frame direction of the open fingers
APPROACH_BACK_M = .10  # horizontal slide at bottle height along the fingers (screened clear up to 12 cm)
# Thumb rotated fully into opposition (yaw limit 1.3 rad) before approach; open-hand self-contact free.
RIGHT_OPEN = np.array([1.3, 0., 0., 0., 0., 0.])
# Fingers close to the official RH56DFX limit, 1.344 rad (the Unitree model allowed 1.7; screened at 1.5).
HAND_CLOSED = np.array([1.3, .45, 1.344, 1.344, 1.344, 1.344])
# Idle left hand: vendor open (thumb yaw 0); yaw 0.7 pressed the official thumb into the hip.
LEFT_OPEN = np.zeros(6)
# Closure stops each joint at its first target contact plus a bounded squeeze, as the real hand's
# force threshold does; driving to the joint limit kept the fingers curling and pushed the bottle
# out of the grip during the lift. Right-hand joint order: thumb yaw, thumb pitch, index..pinky.
SQUEEZE_RAD = .15
HAND_LINK_JOINT = (('thumb', 1), ('index', 2), ('middle', 3), ('ring', 4), ('pinky', 5))
PREGRASP_UP_M, LIFT_M = .08, .05


FIXED_BOTTLES = {'benchmark_beverage_bottle_023': ([5.369241179633041, 0.6761033833080639], 74.87209440144564),
                 'iros_beverage_bottle_002': ([5.367060187719934, 0.8354815541728335], 233.61605561207682)}

# --pour: glass on the table left of the target bottle (robot faces +x at y 0.78). The right hand
# pronates so the bottle top tips toward +y over the glass, swinging about the bottle mouth.
GLASS_XY = (5.37, .86)
POUR_MOUTH_ABOVE_RIM_M, POUR_STREAM_OFFSET_M = .035, .02  # mouth sits slightly toward the bottle side
POUR_START_SIDE_M, POUR_START_BASE_CLEARANCE_M = .10, .06
POUR_SIDE_M, POUR_SIDE_ABOVE_RIM_M = .07, .05  # mouth parks here while the bottle tips to horizontal
POUR_FLOW_TILT_DEG, POUR_MAX_TILT_DEG = 100., 125.
POUR_MAX_RATE_HZ, POUR_OUTFLOW_M_S = 20., .1
POUR_AIM_TOLERANCE_M, POUR_AIM_GAIN = .015, .5  # flow only while the measured mouth is over its target


SONIC_BIAS_ALPHA = .2  # per-frame low-pass of the outer-loop correction sent to SONIC (~0.1 s)


class StageFailure(RuntimeError):
    pass


STAGES = ['open_hand', 'orient_hand', 'settle_hand', 'close_hand', 'lift_check', 'transit_to_glass', 'pour']


FAILURE_STAGE = {'open/settle gate': 'open_hand', 'pregrasp planning': 'orient_hand',
                 'pregrasp pose not reached': 'orient_hand', 'line IK residual': 'settle_hand',
                 'enclosure not reached': 'settle_hand', 'not inside the hand enclosure': 'settle_hand', 'no opposing': 'close_hand',
                 'not retained': 'lift_check', 'transit': 'transit_to_glass', 'pour': 'pour'}


def episode_outcome(report):
    """Label the attempt: success only when every gated stage passed."""
    reason = report.get('stop_reason') or ''
    if reason == 'all_stages_passed':
        return dict(outcome='success', failed_stage=None, video='success.mp4')
    if reason.startswith('settle_only'):
        return dict(outcome='diagnostic', failed_stage=None, video='diagnostic.mp4')
    if reason.startswith('runtime_error:'):
        return dict(outcome='diagnostic',failed_stage=report.get('validation_failed_phase'),video='diagnostic.mp4')
    if report.get('validation_failed_phase'):
        failed=report['validation_failed_phase']
        return dict(outcome='failed',failed_stage=failed,video=f'failed_{failed}.mp4')
    failed = next((stage for key, stage in FAILURE_STAGE.items() if key in reason), None)
    if failed is None:  # e.g. fall or drift: the first stage without recorded evidence
        done = {s['name'] for s in report.get('stages', [])}
        failed = next((s for s in STAGES if s not in done), 'unknown')
    return dict(outcome='failed', failed_stage=failed, video=f'failed_{failed}.mp4')


def grasp_frame(center, axis, pelvis_xy):
    """Wrap frame with finger spread (z_h) along the bottle axis and fingers (+y_h)
    pointing away from the robot. Lying bottle: palm normal (-x_h) as close to down as
    the axis allows. Upright bottle: side grasp, palm facing left, thumb up."""
    up = np.array([0., 0., 1.])
    z_h = np.asarray(axis, float)/np.linalg.norm(axis)
    x_h = up - up.dot(z_h)*z_h
    if np.linalg.norm(x_h) < .5:
        forward = np.r_[np.asarray(center[:2]) - pelvis_xy, 0.]
        forward /= np.linalg.norm(forward)
        x_h = -np.cross(up, forward)  # palm normal -x_h points left of the reach
        z_h = np.cross(x_h, forward)  # up, so the thumb (+z_h side) is up
        r = Rotation.from_matrix(np.column_stack((x_h, forward, z_h)))
        return r, np.asarray(center) - r.apply(GRASP_CENTER_H)
    x_h /= np.linalg.norm(x_h)
    if np.cross(z_h, x_h)[:2].dot(np.asarray(center[:2]) - pelvis_xy) < 0:
        z_h = -z_h
    y_h = np.cross(z_h, x_h)
    r = Rotation.from_matrix(np.column_stack((x_h, y_h, z_h)))
    return r, np.asarray(center) - r.apply(GRASP_CENTER_H)


def rot(quat_wxyz):
    return Rotation.from_quat(np.asarray(quat_wxyz, float)[[1, 2, 3, 0]])


def wxyz(rotation):
    return rotation.as_quat()[[3, 0, 1, 2]]


WAIST_TILT_LIMIT_RAD = np.radians(10.)
# User-chosen view: the original eye direction [.75, -.5] orbited 18 degrees clockwise about the
# robot, as far out as the wall allows (room floor starts at y = 0.1 m; robot at y = 0.78; keep
# 5 cm), near eye level so the waist is visible, aimed between body and bottle for the full body.
_EYE_DIR = Rotation.from_euler('z', -18., degrees=True).apply(np.array([.75, -.5, 0.])/np.hypot(.75, .5))[:2]
CAMERA_EYE_OFFSET = np.array([*(_EYE_DIR*(.78 - .15)/-_EYE_DIR[1]), .15], np.float32)
CAMERA_TARGET_OFFSET = np.array([.15, -.05, -.05], np.float32)


def axis_alignment(current, goal):
    """Rotation vector of the smallest rotation taking unit vector `current` onto `goal`."""
    cross = np.cross(current, goal)
    sin, cos = np.linalg.norm(cross), float(np.dot(current, goal))
    return np.zeros(3) if sin < 1e-9 else cross/sin*np.arctan2(sin, cos)


class ArmIK:
    """Damped least squares on the robot MJCF for the right hand; legs fixed.

    `joints` defaults to the right arm. With the waist included, roll/pitch are
    limited to +-10 degrees and weighted down so the arm moves first.
    """
    def __init__(self, mjcf, joints=RIGHT_ARM, body='right_hand_base_link'):
        self.m = mujoco.MjModel.from_xml_path(str(mjcf))
        self.d = mujoco.MjData(self.m)
        self.body = self.m.body(body).id
        self.joints = list(joints)
        self.dofs = [int(self.m.joint(n).dofadr[0]) for n in self.joints]
        self.qadr = {self.m.joint(j).name: int(self.m.joint(j).qposadr[0]) for j in range(1, self.m.njnt)}
        self.ranges = np.array([self.m.joint(n).range for n in self.joints])
        self.weights = np.ones(len(self.joints))
        for i, n in enumerate(self.joints):
            if n in ('waist_roll_joint', 'waist_pitch_joint'):
                self.ranges[i] = np.clip(self.ranges[i], -WAIST_TILT_LIMIT_RAD, WAIST_TILT_LIMIT_RAD)
            if n.startswith('waist'):
                self.weights[i] = .3

    def set(self, pelvis_wxyz, names, q):
        self.d.qpos[:7] = pelvis_wxyz
        for n, v in zip(names, q):
            self.d.qpos[self.qadr[n]] = v
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def pose(self):
        return self.d.xpos[self.body].copy(), Rotation.from_matrix(self.d.xmat[self.body].reshape(3, 3))

    def delta(self, error6, damping=.05, point=None, rot_weight=1., free=None):
        """Joint step for a 6D error; `point` (hand-frame offset) moves the position row to that point,
        `rot_weight` scales the rotation rows (the error's rotation part must be scaled alike) and `free` (0/1 per
        joint) leaves joints out of the step."""
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        if point is None:
            mujoco.mj_jacBody(self.m, self.d, jp, jr, self.body)
        else:
            p, r = self.pose()
            mujoco.mj_jac(self.m, self.d, jp, jr, p+r.apply(point), self.body)
        j = np.vstack((jp, rot_weight*jr))[:, self.dofs]*self.weights
        if free is None:
            return self.weights*(j.T @ np.linalg.solve(j @ j.T + damping**2*np.eye(6), error6))
        j = j*free
        return free*self.weights*(j.T @ np.linalg.solve(j @ j.T + damping**2*np.eye(6), error6))

    def solve(self, pelvis_wxyz, names, q, position, rotation, iterations=60, posture=None, posture_gain=.2,
              damping=.05, free_axis=None, point=None, rot_weight=1., limit_aware=False):
        """DLS to the hand pose. `posture` (dict joint -> angle) biases the redundant directions
        (task null space) toward a natural pose, so the arm does not settle wherever the start was.
        `free_axis` (world unit vector) leaves the hand's rotation about that axis free (e.g. vertical: a held
        bottle stays upright and the posture picks the turn about it). `point` (hand-frame offset, e.g. a held
        bottle) is the point brought to `position`; `rot_weight` scales the rotation error against the position
        (m vs rad: the rotation dominated); `limit_aware` leaves a joint at its limit out of a step that would push
        it further (clipped afterwards, the step was lost instead of taken by the free joints). Returns q and the
        position and (unweighted) rotation errors."""
        q = np.array(q, float)
        idx = [names.index(n) for n in self.joints]
        target = None if posture is None else np.array([posture.get(n, q[i]) for n, i in zip(self.joints, idx)])
        plain = point is None and rot_weight == 1. and not limit_aware
        for _ in range(iterations):
            self.set(pelvis_wxyz, names, q)
            p, r = self.pose()
            if point is not None:
                p = p+r.apply(point)
            e = np.concatenate((position - p, (rotation*r.inv()).as_rotvec()))
            project = None if free_axis is None else np.eye(3)-np.outer(free_axis, free_axis)
            if project is not None:  # only the hand axis that the goal puts along free_axis is aligned with it
                e[3:] = axis_alignment(r.apply(rotation.inv().apply(free_axis)), free_axis)
            done = np.linalg.norm(e[:3]) < 1e-4 and np.linalg.norm(e[3:]) < 1e-3
            if done and target is None:
                break
            if target is None and project is None and plain:
                step = self.delta(e, damping)
            else:
                jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
                if point is None:
                    mujoco.mj_jacBody(self.m, self.d, jp, jr, self.body)
                else:
                    mujoco.mj_jac(self.m, self.d, jp, jr, p, self.body)
                if project is not None:
                    jr = project @ jr
                if target is None:
                    target = q[idx]  # no posture: the null space stays where it is
                ew = e if rot_weight == 1. else np.r_[e[:3], rot_weight*e[3:]]
                free = np.ones(len(idx))
                for _pass in range(2 if limit_aware else 1):
                    jw = np.vstack((jp, rot_weight*jr if rot_weight != 1. else jr))[:, self.dofs]*self.weights
                    if limit_aware:
                        jw = jw*free
                    pinv = jw.T @ np.linalg.inv(jw @ jw.T + damping**2*np.eye(6))
                    null = np.eye(len(idx)) - pinv @ jw
                    step = self.weights*(pinv @ ew + null @ (posture_gain*(target - q[idx])/self.weights))
                    if limit_aware:
                        step = step*free
                        out = (((q[idx] <= self.ranges[:, 0]+1e-9) & (step < 0))
                               | ((q[idx] >= self.ranges[:, 1]-1e-9) & (step > 0)))
                        if not out.any():
                            break
                        free = free*~out
                if done and np.abs(step).max() < 1e-4:
                    break
            q[idx] = np.clip(q[idx] + step, self.ranges[:, 0], self.ranges[:, 1])
        return q, float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))

    def body_position(self, name):
        return self.d.xpos[self.m.body(name).id].copy()


def load_room_table_task():
    """The room_table_manipulation_001-B-02 task package was removed (commit 0629673a); rebuild
    its runtime from the shared collection runtime plus that task's removed overrides."""
    task, _ = load_project_task('household_collection', hand='inspire')
    index = _read(REPO_ROOT/'configs/index.json')
    scene = _named(index, 'scenes', 'room_table_manipulation_001', REPO_ROOT)
    task.update(scene_id=scene['id'], robot_spawn_translation_m=[3.6, 1.3, .018])
    task['physics']['njmax'] = 16384
    task['cameras'].update(renderer='ovrtx', samples_per_pixel=16)
    return task, scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # Facing +x at the long edge; the settled bottle's axis (native mesh PCA) lies across the reach.
    parser.add_argument('--stance-xy', type=float, nargs=2, default=(4.93, .78))
    parser.add_argument('--stance-yaw-deg', type=float, default=0.)
    parser.add_argument('--target', default='benchmark_beverage_bottle_023')
    parser.add_argument('--settle-only', action='store_true', help='Stop after the open/settle stage')
    parser.add_argument('--plan-seed', type=int, help='Fix cuRobo randomness (unset: varied plans for data diversity)')
    parser.add_argument('--record-video', action='store_true')
    parser.add_argument('--video-eye', type=float, nargs=3, help='Fixed world camera position [m] (with --video-target)')
    parser.add_argument('--video-target', type=float, nargs=3, help='Fixed world camera aim point [m]')
    parser.add_argument('--video-size', type=int, nargs=2, help='Recorded video width and height [px]')
    parser.add_argument('--controller', choices=('roa', 'sonic'), default='sonic',
                        help='sonic: delivered SONIC C++ policy, upper body streamed, simulation-clock lockstep')
    parser.add_argument('--pour', action='store_true',
                        help='After the lift, pour rigid water droplets from the bottle into a glass (pour_props.py)')
    parser.add_argument('--droplets', type=int, default=100)
    parser.add_argument('--arm-control', choices=('sonic', 'pd', 'kpi'), default='kpi',
                        help='With --controller sonic. kpi (default): SONIC three-point legs/waist, arm Cartesian '
                             'impedance to the commanded world pose; pd: arm PD + gravity; sonic: SONIC arms')
    parser.add_argument('--settle-correction', action='store_true',
                        help='Correct the measured hand pose only after each path ends (slow, with a deadband)')
    parser.add_argument('--no-outer-loop', action='store_true',
                        help='Disable the 10 Hz measured-hand-pose correction of the arm reference')
    parser.add_argument('--validation-protocol', type=Path,
                        help='Opt-in staged native rigid-bottle validation with registered scene poses')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--contacts', choices=('config', 'mujoco', 'newton'), default='config',
                        help='Contact backend: the runtime config value, MuJoCo contacts or Newton collision')
    parser.add_argument('--cuda-graph', action='store_true',
                        help="Keep the runtime's CUDA graph setting instead of running without it")
    parser.add_argument('--robot-variant', choices=('current', 'old'), default='current',
                        help='old: the G1 before the rev_1_0 switch (evaluation/runners/robot_variant.py)')
    args = parser.parse_args()
    if args.robot_variant == 'old':
        from robot_variant import use_old_robot
        use_old_robot()
    protocol=json.loads(args.validation_protocol.read_text()) if args.validation_protocol else None
    hand_closed=np.asarray(protocol.get('closed_hand_rad',HAND_CLOSED)) if protocol else HAND_CLOSED
    if protocol:
        if args.pour or args.controller!='sonic' or args.arm_control!='kpi':
            parser.error('Staged validation supports SONIC/KPI rigid pick only')
        args.target=protocol['target']
        args.plan_seed=protocol['plan_seed']
        args.stance_yaw_deg=protocol['stance_yaw_deg']
    if args.controller == 'sonic' and args.arm_control == 'kpi':
        args.no_outer_loop = True  # the impedance already tracks the world pose; the loop only adds shake
    task, source_scene = load_room_table_task()
    if protocol and protocol.get('registered_locked_arm'):
        from humanoid_newton.planning.arm_request import configure_arm_planner
        task['controller']='sonic'
        task.setdefault('agent_observation',{})['privileged_info']=True
        configure_arm_planner(task,'curobo')
    # Fixed scene: no object or lighting randomization. Bottles are pinned to the seed-0
    # layout used during development; template heights already rest the flat base on the table.
    scene = resolve_scene_initialization(source_scene, task=task, enabled=False, lighting_enabled=False)
    if protocol:
        if protocol['scene']!=source_scene['id']:
            raise ValueError('Validation scene does not match the registered runtime')
        target=next(i for i in scene['instances'] if i['name']==args.target)
        args.stance_xy=(np.asarray(target['position_m'][:2])+protocol['stance_offset_from_target_xy_m']).tolist()
        task['cameras'].update(samples_per_pixel=protocol['camera']['samples_per_pixel'],enable_head_camera=False)
    if args.pour:  # the glass takes the second bottle's place, in front of the robot's midline
        scene['instances'] = [i for i in scene['instances'] if i['name'] == args.target or 'bottle' not in i['name']]
    for inst in scene['instances']:
        if not protocol and inst['name'] in FIXED_BOTTLES:
            xy, yaw = FIXED_BOTTLES[inst['name']]
            inst['position_m'][:2] = xy
            inst['rotation_deg'] = [0., 0., yaw]
    floor = source_scene['randomization']['candidate_stances'][0]['position_m'][2]
    root_height=float(mujoco.MjModel.from_xml_path(str(asset_file(task['robot_asset'],task['robot_mjcf_field']))).qpos0[2]) if protocol else .793
    scene['robot_initial_pose'] = dict(position=[*args.stance_xy, root_height + floor],
                                       rotation_deg=[0., 0., args.stance_yaw_deg])
    if not args.cuda_graph:
        task['physics']['cuda_graph'] = False
    if args.contacts != 'config':
        task['physics']['use_mujoco_contacts'] = args.contacts == 'mujoco'
    # Wide pinhole third-person view for review videos (the task default reuses the narrow head
    # camera intrinsics); 105 deg horizontal fits the whole robot within the wall-limited distance.
    task['cameras'].update(left_view='third_person', overview_fov_deg=105.)
    if args.video_size:
        task['cameras'].update(width=args.video_size[0], height=args.video_size[1])

    if (args.video_eye is None) != (args.video_target is None):
        raise SystemExit('--video-eye and --video-target go together')
    if args.video_eye is not None:
        task['cameras']['overview_fov_deg'] = 55.  # close-up: narrower than the whole-robot view
    output = args.output or REPO_ROOT/'results/outputs'/(f'{args.controller}_curobo_{"pour" if args.pour else "pick"}_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    output=output.resolve()
    exchange = output/'planner'
    exchange.mkdir(parents=True)
    if protocol:
        sources=[args.validation_protocol,Path(__file__),Path(__file__).with_name('native_grasp_validation.py'),
                 Path(__file__).with_name('sonic_upper_body.py'),Path(__file__).with_name('curobo_plan_request.py'),
                 REPO_ROOT/protocol['hand_measurement_file']]
        if protocol.get('registered_locked_arm'):
            sources.extend([Path(__file__).with_name('staged_locked_arm_planner.py'),
                            REPO_ROOT/'src/humanoid_newton/planning/curobo_arm_worker.py',
                            REPO_ROOT/'src/humanoid_newton/planning/arm_request.py'])
        snapshot=output/'source_snapshot';snapshot.mkdir()
        for i,source in enumerate(sources):
            shutil.copy2(source,snapshot/f'{i:02}_{source.name}')
        (output/'resolved.json').write_text(json.dumps(dict(protocol=protocol,task=task,scene=scene,
            source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}),indent=2))
    # Spheres fitted to the official hand (mjcf_to_urdf.py + make_curobo_g1_config.py on the robot MJCF).
    robot_yml = REPO_ROOT/'results/outputs/curobo_g1_inspire_official_20261017/g1_29dof_inspire_official_curobo.yml'
    if args.robot_variant == 'old':
        from robot_variant import OLD_CUROBO as robot_yml
    # Prefer waist roll/pitch within 10 degrees; fall back to the full range if that fails.
    robot_yml_tilt = robot_yml.with_name('g1_29dof_inspire_official_curobo_tilt10.yml')
    planner_command=[str(REPO_ROOT/'.venv_curobo/bin/python'),str(Path(__file__).parent/'curobo_plan_request.py'),
                     '--exchange',str(exchange),'--robot-yml',str(robot_yml_tilt),str(robot_yml)]
    if protocol and protocol.get('registered_locked_arm'):
        planner_command=[str(REPO_ROOT/'.venv_curobo/bin/python'),str(Path(__file__).parent/'staged_locked_arm_planner.py'),
                         '--exchange',str(exchange)]
    planner = subprocess.Popen(
        planner_command,
        env=dict(os.environ, CUDA_HOME='/usr/local/cuda-12.4'), stdout=(exchange/'planner.log').open('w'),
        stderr=subprocess.STDOUT)
    requests = [0]
    sonic, audit, keepalive = None, None, [lambda: None]

    def plan(request):
        while not (exchange/'ready').exists():
            if planner.poll() is not None:
                raise RuntimeError('cuRobo planner exited; see planner/planner.log')
            time.sleep(.1)
        n = requests[0]
        requests[0] += 1
        (exchange/f'request-{n:03}.tmp').write_text(json.dumps(request))
        (exchange/f'request-{n:03}.tmp').replace(exchange/f'request-{n:03}.json')
        while not (exchange/f'response-{n:03}.json').exists():
            if planner.poll() is not None:
                raise RuntimeError('cuRobo planner exited; see planner/planner.log')
            keepalive[0]()
            time.sleep(.05)
        return json.loads((exchange/f'response-{n:03}.json').read_text())

    nav = {o['name']: o['xy_bounds_m'] for o in source_scene['randomization']['navigation']['static_obstacles']}
    furniture = [dict(name='dining_table_top', min=[*nav['dining_table_top'][:2], TABLE_TOP_Z - TABLE_SLAB_M],
                      max=[*nav['dining_table_top'][2:], TABLE_TOP_Z])]
    furniture += [dict(name=n, min=[*xy[:2], 0.], max=[*xy[2:], TABLE_TOP_Z - TABLE_SLAB_M])
                  for n, xy in nav.items() if n.startswith('dining_table_tapered_leg')]
    extra_assets = ()
    if args.pour:
        props = write_pour_props(output/'pour_props', GLASS_XY, TABLE_TOP_Z, args.droplets)
        extra_assets = [(AssetBinding('pour_props', 'mjcf', str(props), None, '/World/envs/env_0/pour_props', 'pour_props'),
                         (0., 0., 0.), (1., 0., 0., 0.))]
        glass_r = GLASS_INNER_R + GLASS_WALL
        furniture.append(dict(name='pour_glass', min=[GLASS_XY[0] - glass_r, GLASS_XY[1] - glass_r, TABLE_TOP_Z],
                              max=[GLASS_XY[0] + glass_r, GLASS_XY[1] + glass_r, TABLE_TOP_Z + GLASS_HEIGHT]))
    report = dict(level='single_pick_attempt', stance_xy=list(args.stance_xy), stance_yaw_deg=args.stance_yaw_deg,
                  target=args.target, robot_variant=args.robot_variant,
                  grasp_center_hand=GRASP_CENTER_H.tolist(), hand_closed=hand_closed.tolist(),
                  stages=[], grasp_or_task_success=False)
    series, contacts_log = [], []
    recorder = H264Recorder(output, task['cameras']['width'], task['cameras']['height'],
                            fps=10 if protocol else 20,filename='episode.mp4') if args.record_video else None
    try:
        with project_simulation(task, scene, output, render=args.record_video, extra_assets=extra_assets) as (sim, cameras):
            import newton
            import warp as wp
            manager = sim.physics_manager
            model = manager.get_model()
            dt = task['physics']['dt_s']
            view, sonic_config = seed_sonic(sim, task, scene)
            names = list(view.groups['body'])
            starts = dict(zip(model.joint_label, model.joint_q_start.numpy()))
            q = manager.get_state_0().joint_q.numpy().copy()
            # Under KPI impedance the hanging hands sit ~1 cm closer to the hips and the opening thumbs
            # hit hip_roll_link (self-contact log); abduct the shoulders 0.1 rad more for clearance.
            abduct = dict(right_shoulder_roll_joint=-.1, left_shoulder_roll_joint=.1) if args.arm_control == 'kpi' else {}
            for name, value in ARMS_DOWN.items():
                q[starts['g1/' + name]] = value + abduct.get(name, 0.)
            for state in (manager.get_state_0(), manager.get_state_1()):
                state.joint_q.assign(q)
                state.joint_qd.zero_()
                newton.eval_fk(model, state.joint_q, state.joint_qd, state)
            wp.synchronize()
            view.refresh_after_seed()
            obs = view.prepare_obs()
            q_stand = np.asarray(obs['body_q'], float).copy()
            root_ref = np.asarray(obs['floating_base_pose'], float).copy()
            horizon = 50*60
            if args.controller == 'roa':
                controller = create_reference_controller('mimiclite_roa', REPO_ROOT/'cache/mimiclite_models/roa/policy.yaml',
                                                         names, np.tile(q_stand, (horizon, 1)), np.tile(root_ref, (horizon, 1)))
            else:
                from sonic_upper_body import SonicUpperBody
                controller = SimpleNamespace(reference_q=np.tile(q_stand, (horizon, 1)))
                sonic = SonicUpperBody(task, view, sonic_config, output/'controller', arm_control=args.arm_control,
                                       mjcf=asset_file(task['robot_asset'], task['robot_mjcf_field']))
                sonic.start(obs, q_stand)
                keepalive[0] = lambda: sonic.keepalive(obs, state['step'])
            ik = ArmIK(asset_file(task['robot_asset'], task['robot_mjcf_field']))
            # Approach/lift lines may also use the waist (tilt within 10 degrees); correction stays arm-only.
            ik_reach = ArmIK(asset_file(task['robot_asset'], task['robot_mjcf_field']),
                             ['waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint', *RIGHT_ARM])
            arm = [names.index(n) for n in RIGHT_ARM]
            waist_idx = [names.index(n) for n in ('waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint')]
            body_labels = list(model.body_label)
            shape_body = model.shape_body.numpy()
            shape_labels = list(getattr(model, 'shape_label', None) or model.shape_key)
            robot_shapes = {i for i, b in enumerate(shape_body) if b >= 0 and '/g1/' in body_labels[b]}
            foot_shapes = {i for i in robot_shapes if body_labels[shape_body[i]].endswith('ankle_roll_link')}
            hand_body = next(i for i, l in enumerate(body_labels) if l.endswith('/g1/right_hand_base_link'))
            bottles = {inst['name']: next(i for i, l in enumerate(body_labels) if inst['name'] in l)
                       for inst in scene['instances'] if 'bottle' in inst.get('name', '')}
            target_name = next(n for n in bottles if args.target in n)
            target_body = bottles[target_name]
            reader = NewtonContactReader(manager)
            if protocol:
                audit=NativeGraspValidation(manager,view,target_body,output,protocol,dt)

            def body_pose(i):
                x = manager.get_state_0().body_q.numpy()[i]
                return x[:3].copy(), Rotation.from_quat(x[3:7])

            # Newton's hand body frame must match the MJCF frame used for grasp geometry and IK.
            ik.set(obs['floating_base_pose'], names, obs['body_q'])
            p_mj, r_mj = ik.pose()
            p_nt, r_nt = body_pose(hand_body)
            report['hand_frame_check'] = dict(position_diff_m=float(np.linalg.norm(p_nt - p_mj)),
                                              rotation_diff_rad=float(np.linalg.norm((r_nt*r_mj.inv()).as_rotvec())),
                                              newton_in_mjcf_rotvec=(r_mj.inv()*r_nt).as_rotvec().tolist())
            print('hand_frame_check', json.dumps(report['hand_frame_check']), flush=True)
            shape_type = model.shape_type.numpy()
            report['target_shapes'] = [dict(label=shape_labels[i], type=int(shape_type[i]),
                                            mesh=hasattr(model.shape_source[i], 'vertices'),
                                            scale=model.shape_scale.numpy()[i].tolist())
                                       for i in np.flatnonzero(shape_body == target_body)]
            print('target_shapes', json.dumps(report['target_shapes']), flush=True)
            shape_transform = model.shape_transform.numpy()
            shape_scale = model.shape_scale.numpy()

            def bottle_box(name, margin=.005):
                """Measure the bottle from its native collision meshes in world frame (PCA box)."""
                body = bottles[name]
                p, r = body_pose(body)
                points = []
                for i in np.flatnonzero(shape_body == body):
                    source = model.shape_source[i]
                    if source is None or not hasattr(source, 'vertices'):
                        continue
                    local = Rotation.from_quat(shape_transform[i][3:7]).apply(
                        np.asarray(source.vertices)*shape_scale[i]) + shape_transform[i][:3]
                    points.append(r.apply(local) + p)
                if not points:
                    raise StageFailure(f'{name}: no native collision mesh vertices')
                points = np.concatenate(points)
                mean = points.mean(0)
                _, vectors = np.linalg.eigh(np.cov((points - mean).T))
                axes = vectors[:, ::-1]  # principal axis first
                if np.linalg.det(axes) < 0:
                    axes[:, 2] = -axes[:, 2]
                proj = (points - mean) @ axes
                lo, hi = proj.min(0), proj.max(0)
                center = mean + axes @ ((lo + hi)/2)
                box = dict(name=name, center=center.tolist(), quat_wxyz=wxyz(Rotation.from_matrix(axes)).tolist(),
                           dims=(hi - lo + 2*margin).tolist())
                return box, axes[:, 0], float((hi - lo)[1:].mean()/2), points

            def bottle_colliders(name):
                """Capsule/cylinder primitives that actually collide (the visual mesh is disabled)."""
                p, r = body_pose(bottles[name])
                kinds = {int(newton.GeoType.CAPSULE): 'capsule', int(newton.GeoType.CYLINDER): 'cylinder'}
                result = []
                for i in np.flatnonzero(shape_body == bottles[name]):
                    if int(shape_type[i]) not in kinds:
                        continue
                    local = Rotation.from_quat(shape_transform[i][3:7])
                    result.append(dict(label=shape_labels[i].rsplit('/', 1)[-1], kind=kinds[int(shape_type[i])],
                                       center=(p + r.apply(shape_transform[i][:3])).tolist(),
                                       axis=(r*local).apply([0., 0., 1.]).tolist(),
                                       radius=float(shape_scale[i][0]), half_length=float(shape_scale[i][1])))
                return result

            state = dict(step=0, frame=0, bias=np.zeros(7), bias_applied=np.zeros(7), path=None, poses=None, path_start=0,
                         right_hand=(HAND_OPEN if protocol else RIGHT_OPEN).copy())

            def camera_frame():
                camera = cameras['third_person']
                # Fixed world camera (placed at the start pose): a pelvis-attached view turns body sway
                # into whole-image shake and exaggerates hand jitter in review videos.
                root = state.setdefault('camera_root', np.asarray(obs['floating_base_pose'][:3], np.float32))
                eye=protocol['camera']['eye_offset_m'] if protocol else CAMERA_EYE_OFFSET
                target=protocol['camera']['target_offset_m'] if protocol else CAMERA_TARGET_OFFSET
                if args.video_eye is not None:  # fixed world close-up, e.g. of the hand at the bottle
                    root, eye, target = np.zeros(3), np.asarray(args.video_eye), np.asarray(args.video_target)
                camera.set_world_poses_from_view(np.array([root + eye]),np.array([root + target]))
                if task['cameras'].get('renderer') == 'ovrtx':
                    sim.render()
                camera.update(dt, force_recompute=True)
                recorder.write(camera.data.output['rgb'].warp.numpy()[0])
                if audit:
                    audit.frame(state.setdefault('video_frame',0),state['step'])
                    state['video_frame']+=1

            def tick():
                """Advance one ROA period (4 physics steps) with outer-loop arm correction."""
                nonlocal obs
                f = state['frame']
                if state['path'] is not None:
                    k = min(f - state['path_start'], len(state['path']) - 1)
                    if sonic is not None and args.arm_control == 'kpi':
                        sonic.right_hand_target = state['poses'][k] if state['poses'] is not None else None
                    if f % 5 == 0 and state['poses'] is not None:
                        p_meas, r_meas = body_pose(hand_body)
                        p_des, r_des = state['poses'][k]
                        e = np.concatenate((p_des - p_meas, (r_des*r_meas.inv()).as_rotvec()))
                        # With PD arms a running correction is itself the visible shake (2-16 mm vs 0.2-0.5 mm
                        # without it), so --settle-correction only corrects once the path has ended, slowly,
                        # and stops inside a 3 mm / 0.03 rad deadband.
                        settled = k >= len(state['path']) - 1
                        outside = np.linalg.norm(e[:3]) > .003 or np.linalg.norm(e[3:]) > .03
                        if not args.no_outer_loop and (not args.settle_correction or (settled and outside)):
                            ik.set(obs['floating_base_pose'], names, obs['body_q'])
                            gain = .1 if args.settle_correction else .3
                            state['bias'] = np.clip(state['bias'] + gain*ik.delta(e), -.6, .6)
                        state['last_error'] = (float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:])))
                    for j in range(5):
                        row = state['path'][min(k + j, len(state['path']) - 1)].copy()
                        row[arm] += state['bias']
                        controller.reference_q[f + j] = row
                if sonic is None:
                    target = controller.step(state['step'], obs['body_q'], obs['body_dq'],
                                             obs['floating_base_pose'][3:7], obs['floating_base_vel'][3:6])
                else:
                    # SONIC sees only this frame's target, so feed it a smooth one: the planned
                    # path velocity (no correction steps) and a per-frame low-passed correction.
                    path, k = state['path'], min(f - state['path_start'], len(state['path']) - 1)
                    state['bias_applied'] += SONIC_BIAS_ALPHA*(state['bias'] - state['bias_applied'])
                    row = path[k].copy()
                    row[arm] += state['bias_applied']
                    velocity = (path[min(k + 1, len(path) - 1)] - path[k])*50
                    controller.reference_q[f] = row
                    sonic.send(row, velocity)
                for _ in range(4):
                    if sonic is None:
                        torque = controller.kp*(target - obs['body_q']) - controller.kd*obs['body_dq']
                        commands = {n: float(np.clip(v, -view.limits[n], view.limits[n])) for n, v in zip(names, torque)}
                    else:
                        commands = sonic.body_commands(obs, state['step'])
                    for side, goal in (('left_hand', LEFT_OPEN), ('right_hand', state['right_hand'])):
                        # Hand PD fitted to the real RH56DFX (same gains as the walking probe).
                        tau = INSPIRE_SIM_KP*(goal - obs[side + '_q']) - INSPIRE_SIM_KD*obs[side + '_dq']
                        commands.update({n: float(np.clip(v, -view.limits[n], view.limits[n]))
                                         for n, v in zip(view.groups[side], tau)})
                    view.write_named_controls(commands)
                    sim.step(render=False)
                    obs = view.prepare_obs()
                    state['step'] += 1
                    # Export current solver contacts explicitly, as production capture does: a reader
                    # registered after CUDA graph capture is not refreshed by the graph.
                    view.solver.update_contacts(manager.get_contacts(), manager.get_state_0())
                    snap = reader.capture(state['step'])
                    if audit:
                        desired=state['poses'][k] if state['poses'] is not None else None
                        audit.capture(state['step'],obs,snap,commands,row,desired)
                    for pair in snap.pairs:
                        shapes = {pair.shape_a, pair.shape_b}
                        mine = shapes & robot_shapes
                        if len(mine) == 2:  # self-contact, e.g. a finger on the thigh
                            a, b = (body_labels[shape_body[i]].split('/')[-1] for i in mine)
                            if a != b:
                                contacts_log.append((state['step'], a, 'self:' + b))
                        if len(mine) == 1 and not mine & foot_shapes:
                            other = next(iter(shapes - mine))
                            contacts_log.append((state['step'], body_labels[shape_body[next(iter(mine))]].split('/')[-1],
                                                 target_name if shape_body[other] == target_body else shape_labels[other]))
                state['frame'] += 1
                if state.get('on_frame'):
                    state['on_frame']()
                if recorder and state['frame'] % 5 == 0:
                    camera_frame()
                p_hand, _ = body_pose(hand_body)
                p_bottle, _ = body_pose(target_body)
                series.append(dict(t=state['step']*dt, root=obs['floating_base_pose'][:3].tolist(), hand=p_hand.tolist(),
                                   bottle=p_bottle.tolist(), error=state.get('last_error'),
                                   right_hand_q=obs['right_hand_q'].tolist(),
                                   waist_deg=np.degrees(obs['body_q'][waist_idx]).tolist()))
                if obs['floating_base_pose'][2] < .68:
                    raise StageFailure('robot fell: pelvis below 0.68 m')
                drift = float(np.linalg.norm(obs['floating_base_pose'][:2] - root_ref[:2]))
                if drift > .12:  # replanning handles moderate drift; this is only a safety stop
                    raise StageFailure(f'pelvis drifted {drift:.3f} m from the standing reference')

            def stage(name, **evidence):
                entry = dict(name=name, t=state['step']*dt, **evidence)
                report['stages'].append(entry)
                print(json.dumps(entry), flush=True)

            def run_path(path, poses, extra_frames=0):
                if audit and audit.phase not in ('close_hand','lift_check'):
                    audit.screen_path(path,audit.phase,state['right_hand'])
                state['path'], state['poses'], state['path_start'] = np.asarray(path), poses, state['frame']
                for _ in range(len(path) + extra_frames):
                    tick()

            def contacts_since(step, predicate):
                return [c for c in contacts_log if c[0] > step and predicate(c)]

            def line(q_start, p0, r0, p1, seconds):
                """Kinematic IK along a straight hand line at 50 Hz (no collision check)."""
                return follow(q_start, [(p0 + s*s*(3 - 2*s)*(p1 - p0), r0)
                                        for s in np.linspace(0, 1, int(seconds*50) + 1)])

            def follow(q_start, poses):
                """Kinematic IK through 50 Hz hand poses (no collision check)."""
                path, q_now = [], q_start.copy()
                pelvis = obs['floating_base_pose'].copy()
                for p, r in poses:
                    line_ik=ik if protocol and protocol.get('registered_locked_arm') else ik_reach
                    q_now, perr, rerr = line_ik.solve(pelvis, names, q_now, p, r)
                    if perr > 1e-2 or rerr > 3e-2:  # nominal only; the outer loop tracks the pose
                        raise StageFailure(f'line IK residual {perr:.4f} m / {rerr:.4f} rad')
                    path.append(q_now.copy())
                # Keep only the IK increments so the first row equals the current nominal reference.
                # Re-solving the start after pelvis drift (or via the redundant waist) otherwise jumps
                # the reference and sweeps the fingers into the bottle; the outer loop fixes absolute pose.
                offset = path[0] - q_start
                return [q - offset for q in path], poses

            def bottle_mouth():
                """Measured mouth centre, base centre and base-to-mouth axis of the target's colliders."""
                cols = bottle_colliders(target_name)
                body = next(c for c in cols if c['label'] == 'body')
                ax = np.array(body['axis'])
                if max(np.dot(np.array(c['center']) - body['center'], ax) for c in cols) < 0:
                    ax = -ax
                base = np.array(body['center']) - ax*body['half_length']
                top = max(np.dot(np.array(c['center']) - base, ax) + c['half_length'] +
                          (c['radius'] if c['kind'] == 'capsule' else 0.) for c in cols)
                neck = max(cols, key=lambda c: np.dot(np.array(c['center']) - base, ax))
                return base + ax*top, ax, base, neck['radius']

            def pour(start_row):
                """transit_to_glass (cuRobo, held bottle upright beside the glass), then pour: pronate
                about the bottle mouth, which descends over the glass. Past POUR_FLOW_TILT_DEG a droplet
                is moved from the parking ledge to just outside the mouth at a tilt-dependent rate."""
                glass_body = next(i for i, l in enumerate(body_labels) if l.endswith('/pour_glass'))
                qd_starts = dict(zip(model.joint_label, model.joint_qd_start.numpy()))
                droplets = []
                for k in range(args.droplets):
                    joint = next(l for l in starts if l.endswith(f'/droplet_{k:03}_free'))
                    droplets.append((next(i for i, l in enumerate(body_labels) if l.endswith(f'/droplet_{k:03}')),
                                     int(starts[joint]), int(qd_starts[joint])))
                p_glass0, _ = body_pose(glass_body)
                p_hand, r_hand = body_pose(hand_body)
                mouth, ax, base, _ = bottle_mouth()
                mouth_h = r_hand.inv().apply(mouth - p_hand)
                length = float(np.linalg.norm(mouth - base))
                toward = np.r_[np.asarray(GLASS_XY) - mouth[:2], 0.]
                toward /= np.linalg.norm(toward)
                tilt_axis = np.cross([0., 0., 1.], toward)
                rim = TABLE_TOP_Z + GLASS_HEIGHT
                mouth_start = np.r_[np.asarray(GLASS_XY) - POUR_START_SIDE_M*toward[:2],
                                    TABLE_TOP_Z + POUR_START_BASE_CLEARANCE_M + length]
                mouth_side = np.r_[np.asarray(GLASS_XY) - POUR_SIDE_M*toward[:2], rim + POUR_SIDE_ABOVE_RIM_M]
                mouth_pour = np.r_[np.asarray(GLASS_XY) - POUR_STREAM_OFFSET_M*toward[:2], rim + POUR_MOUTH_ABOVE_RIM_M]
                report['pour_geometry'] = dict(glass_xy=list(GLASS_XY), bottle_length_m=length, mouth_hand=mouth_h.tolist(),
                                               tilt_axis=tilt_axis.tolist(), mouth_start=mouth_start.tolist(),
                                               mouth_side=mouth_side.tolist(), mouth_pour=mouth_pour.tolist())

                # transit_to_glass: the held bottle is not in the planner model; the start pose keeps
                # its base 6 cm above the table and >= 3 cm beside the glass wall. Closing can tip the
                # bottle in the grip (40 deg seen), so the goal also turns the measured axis upright.
                upright = lambda a: Rotation.align_vectors([[0., 0., 1.]], [a])[0]
                report['pour_geometry']['lift_bottle_tilt_deg'] = float(np.degrees(np.arccos(np.clip(ax[2], -1, 1))))
                # If the fully upright goal is out of reach, upright partially; the tilt path removes the rest.
                # A full-range plan leaning the waist 30 deg made SONIC drift 13.5 cm, so such plans count as out of reach.
                pelvis_now = obs['floating_base_pose'].copy()
                for fraction in (1., .5, 0.):
                    r_goal = Rotation.from_rotvec(fraction*upright(ax).as_rotvec())*r_hand
                    try:
                        path = plan_and_track(start_row, pelvis_now, goal=(mouth_start - r_goal.apply(mouth_h), r_goal),
                                              world=furniture, label='transit', max_waist_tilt_deg=12.)
                        break
                    except StageFailure:
                        if fraction == 0.:
                            raise
                report['pour_geometry']['transit_upright_fraction'] = fraction
                mouth, ax, base, neck_r = bottle_mouth()
                p_hand, r_hand = body_pose(hand_body)
                stage('transit_to_glass', mouth_error_m=float(np.linalg.norm(mouth - mouth_start)),
                      bottle_tilt_deg=float(np.degrees(np.arccos(np.clip(ax[2], -1, 1)))),
                      bottle_slip_hand_m=float(np.linalg.norm(r_hand.inv().apply(mouth - p_hand) - mouth_h)))
                if np.linalg.norm(mouth - mouth_start) > .03:
                    raise StageFailure('transit pose not reached')
                mouth_h = r_hand.inv().apply(mouth - p_hand)  # re-measured grip for the tilt path
                r_hand = upright(ax)*r_hand  # residual tilt is removed during the first tilt segment

                def hand_pose(phi_deg, m):
                    r = Rotation.from_rotvec(np.radians(phi_deg)*tilt_axis)*r_hand
                    return m - r.apply(mouth_h), r

                # Tip to horizontal with the mouth beside the glass (the body swings away from it),
                # then carry the mouth over the glass and tip into the flow range.
                smooth = lambda n: (lambda x: x*x*(3 - 2*x))(np.linspace(0, 1, n))
                tip = [hand_pose(90.*x, mouth + x*(mouth_side - mouth)) for x in smooth(126)]
                tip += [hand_pose(90. + (POUR_FLOW_TILT_DEG - 95.)*x, mouth_side + x*(mouth_pour - mouth_side))
                        for x in smooth(51)[1:]]
                tip += [hand_pose(POUR_FLOW_TILT_DEG - 5. + (POUR_MAX_TILT_DEG - POUR_FLOW_TILT_DEG + 5.)*x, mouth_pour)
                        for x in smooth(76)[1:]]
                back = [hand_pose(POUR_MAX_TILT_DEG + (90. - POUR_MAX_TILT_DEG)*x, mouth_pour + x*(mouth_side - mouth_pour))
                        for x in smooth(76)]
                back += [hand_pose(90.*(1 - x), mouth_side + x*(mouth - mouth_side)) for x in smooth(101)[1:]]
                flow = dict(released=0, credit=0., max_tilt_deg=0., rng=np.random.default_rng(0), trace=[], release_points=[])

                def release_droplets():
                    if flow['released'] >= len(droplets):
                        return
                    m, a, _, r_neck = bottle_mouth()
                    tilt = float(np.degrees(np.arccos(np.clip(a[2], -1, 1))))
                    flow['max_tilt_deg'] = max(flow['max_tilt_deg'], tilt)
                    flow['mouth_error'] = mouth_pour[:2] - m[:2]
                    if state['frame'] % 5 == 0:
                        flow['trace'].append(dict(t=state['step']*dt, tilt_deg=tilt, mouth=m.tolist(), axis=a.tolist(),
                                                  glass=body_pose(glass_body)[0].tolist()))
                    rate = POUR_MAX_RATE_HZ*np.clip((tilt - POUR_FLOW_TILT_DEG)/(POUR_MAX_TILT_DEG - POUR_FLOW_TILT_DEG), 0, 1)
                    flow['credit'] += rate*4*dt
                    spawn_offset = a*(DROPLET_R + .004)
                    if flow['released'] and np.linalg.norm(body_pose(droplets[flow['released'] - 1][0])[0]
                                                           - (m + spawn_offset)) < 2.4*DROPLET_R:
                        return  # never spawn into the previous droplet (overlap ejects both)
                    if np.linalg.norm(flow['mouth_error']) > POUR_AIM_TOLERANCE_M:
                        flow['credit'] = min(flow['credit'], 1.)
                        return  # not aimed: hold the water back
                    if flow['credit'] < 1:
                        return
                    flow['credit'] = min(flow['credit'] - 1, 1.)
                    flow.setdefault('first_t', state['step']*dt)
                    _, qs, ds = droplets[flow['released']]
                    jitter = flow['rng'].normal(size=3)*.3*max(r_neck - DROPLET_R, 0.)
                    current = manager.get_state_0()
                    q, qd = current.joint_q.numpy(), current.joint_qd.numpy()
                    q[qs:qs + 7] = [*(m + spawn_offset + jitter - a*np.dot(jitter, a)), 0., 0., 0., 1.]
                    qd[ds:ds + 6] = [*(a*POUR_OUTFLOW_M_S), 0., 0., 0.]
                    current.joint_q.assign(q)
                    current.joint_qd.assign(qd)
                    flow['released'] += 1
                    flow['release_points'].append(dict(t=state['step']*dt, position=q[qs:qs + 3].tolist()))

                state['on_frame'] = release_droplets
                try:
                    try:
                        path_tip, poses_tip = follow(path[-1], tip)
                        path_back, poses_back = follow(path_tip[-1], back)
                    except StageFailure as failure:
                        raise StageFailure('pour tilt IK infeasible: ' + str(failure).replace('line IK residual', 'residual'))
                    run_path(path_tip, poses_tip)
                    aim = np.zeros(3)
                    for _ in range(int(10./(4*dt))//10):  # hold at full tilt until the bottle is empty
                        if flow['released'] >= len(droplets):
                            break
                        # Servo the measured mouth onto its target: shift the held hand pose horizontally.
                        aim[:2] = np.clip(aim[:2] + POUR_AIM_GAIN*flow.get('mouth_error', np.zeros(2)), -.05, .05)
                        p_hold, r_hold = poses_tip[-1]
                        run_path([path_tip[-1]], [(p_hold + aim, r_hold)], extra_frames=9)
                    report['pour_geometry']['aim_correction_m'] = aim.tolist()
                    held_t = state['step']*dt
                    run_path(path_back, poses_back, extra_frames=100)
                finally:
                    state['on_frame'] = None
                p_glass, r_glass = body_pose(glass_body)
                inside, landed = [], []
                for body, _, _ in droplets[:flow['released']]:
                    rel = r_glass.inv().apply(body_pose(body)[0] - p_glass)
                    landed.append(rel.tolist())
                    inside.append(bool(np.hypot(*rel[:2]) < GLASS_INNER_R and 0. < rel[2] < GLASS_HEIGHT))
                report['pour_trace'] = dict(trace=flow['trace'], release_points=flow['release_points'],
                                            droplets_in_glass_frame=landed)
                m, a, _, _ = bottle_mouth()
                p_hand, r_hand = body_pose(hand_body)
                glass_tilt = float(np.degrees(np.arccos(np.clip(r_glass.apply([0., 0., 1.])[2], -1, 1))))
                result = dict(released=flow['released'], in_glass=int(sum(inside)), spilled=len(inside) - int(sum(inside)),
                              fraction_in_glass=float(np.mean(inside)) if inside else 0., max_tilt_deg=flow['max_tilt_deg'],
                              first_release_t=flow.get('first_t'), full_tilt_end_t=held_t,
                              glass_displacement_m=float(np.linalg.norm(p_glass - p_glass0)), glass_tilt_deg=glass_tilt,
                              bottle_slip_hand_m=float(np.linalg.norm(r_hand.inv().apply(m - p_hand) - mouth_h)))
                stage('pour', **result)
                report['pour_result'] = result
                if (result['released'] < .9*len(droplets) or result['fraction_in_glass'] < .8 or glass_tilt > 10.
                        or result['bottle_slip_hand_m'] > .03):
                    raise StageFailure('pour criteria not met')

            with recorder or nullcontext():
              try:
                # open_hand + wait for the scene bottles to settle (they tip at start).
                state['path'], state['poses'] = [q_stand], None
                state['path_start'] = 0
                still, history = 0, []
                report['target_settling'] = []
                while state['frame'] < 50*8:
                    if state['frame'] % 5 == 0 and state['frame'] <= 150:
                        for bottle in bottles:
                            box, long_axis, _, _ = bottle_box(bottle)
                            report['target_settling'].append(dict(t=state['step']*dt, bottle=bottle, center=box['center'],
                                                                  long_axis=long_axis.tolist()))
                    tick()
                    # Contact chatter moves the body ~0.4 mm per frame; judge the 0.5 s span instead.
                    history = (history + [body_pose(target_body)[0]])[-25:]
                    still = len(history) if np.ptp(np.array(history), axis=0).max() < .002 else 0
                    if still >= 25 and state['frame'] >= 100:
                        break
                if args.settle_only:
                    raise StageFailure(f'settle_only: still={still}')
                if audit:
                    audit.set_phase('clear_staging')
                    staged=np.asarray(obs['body_q']).copy()
                    for name,delta in protocol['clear_staging_joint_delta_rad'].items():
                        staged[names.index(name)]+=delta
                    start=np.asarray(obs['body_q']).copy()
                    staging_path=[start+s*s*(3-2*s)*(staged-start) for s in np.linspace(0,1,151)]
                    staging_pelvis=obs['floating_base_pose'].copy()
                    staging_poses=[]
                    for row in staging_path:
                        ik.set(staging_pelvis,names,row)
                        staging_poses.append(ik.pose())
                    run_path(staging_path,staging_poses,extra_frames=100)
                    stage('clear_staging',**audit.verify_open(HAND_OPEN))
                    audit.set_phase('open_preshape')
                    audit.screen_preshape(obs['body_q'],HAND_OPEN,RIGHT_OPEN)
                    for s in np.linspace(0,1,101):
                        state['right_hand']=HAND_OPEN+s*(RIGHT_OPEN-HAND_OPEN)
                        tick()
                    stage('open_preshape',**audit.verify_open(RIGHT_OPEN))
                open_error = float(max(np.abs(obs['left_hand_q'] - LEFT_OPEN).max(),
                                       np.abs(obs['right_hand_q'] - RIGHT_OPEN).max()))
                if still < 25 or open_error > .05:
                    raise StageFailure(f'open/settle gate failed: still={still}, open_error={open_error:.3f}')
                boxes = [bottle_box(n) for n in bottles]
                colliders = bottle_colliders(target_name)
                main = next(c for c in colliders if c['label'] == 'body')
                center, axis = np.array(main['center']), np.array(main['axis'])
                bottle_origin0, _ = body_pose(target_body)  # push check compares body origins
                stage('open_hand', open_error_rad=open_error, grasp_collider=main, colliders=colliders)
                if protocol and protocol.get('use_measured_support_geometry'):
                    furniture=[o for o in furniture if o['name']!='dining_table_top']+audit.measured_support_obstacles()

                pelvis = obs['floating_base_pose'].copy()
                r_grasp, p_grasp = grasp_frame(center, axis, pelvis[:2])
                if audit:
                    audit.set_phase('grasp_goal_screen')
                    proposal,perr,rerr=ik.solve(pelvis,names,np.asarray(obs['body_q']).copy(),p_grasp,r_grasp,iterations=250,
                        posture=protocol.get('goal_posture_rad'),posture_gain=.15)
                    if perr>.01 or rerr>.03:
                        raise StageFailure(f'Grasp proposal IK residual {perr} m / {rerr} rad')
                    stage('grasp_goal_screen',**{k:v for k,v in audit.closure_admission(RIGHT_OPEN,hand_closed,row=proposal,admit=False).items() if k!='name'})
                # Colliding primitives in the planned hand frame, for offline wrap screening.
                (output/'target_colliders_hand.json').write_text(json.dumps([
                    dict(c, center=r_grasp.inv().apply(np.array(c['center']) - p_grasp).tolist(),
                         axis=r_grasp.inv().apply(c['axis']).tolist()) for c in colliders], indent=1))
                # Approach along the palm normal, starting above/behind the palm.
                # With the thumb opposed, the bottle enters the C gap as the hand slides along
                # its fingers at the bottle's height.
                p_pre = p_grasp - APPROACH_BACK_M*r_grasp.apply(FINGERS_H)  # back along the fingers
                def collider_box(name):
                    # Box around the colliding primitives only; never larger than the bottle mesh.
                    cols = bottle_colliders(name)
                    body = next(c for c in cols if c['label'] == 'body')
                    ax = np.array(body['axis'])
                    base = np.array(body['center']) - ax*body['half_length']
                    top = max(np.dot(np.array(c['center']) - base, ax) + c['half_length'] for c in cols)
                    width = 2*max(c['radius'] for c in cols)
                    return dict(name=name, center=(base + ax*top/2).tolist(),
                                quat_wxyz=wxyz(Rotation.align_vectors([ax], [[0., 0., 1.]])[0]).tolist(),
                                dims=[width, width, float(top)])
                obstacles = furniture + [collider_box(n) for n in bottles]
                start_q = {n: float(v) for n, v in zip(names, q_stand)}
                def plan_and_track(start_row, pelvis_now, goal=None, world=None, label='pregrasp', max_waist_tilt_deg=None):
                    p_goal, r_goal = goal or (p_pre, r_grasp)
                    request=dict(robot_yml=str(robot_yml), pelvis_pose_wxyz=pelvis_now.tolist(),
                                         start_q={n: float(v) for n, v in zip(names, start_row)},
                                         obstacles=obstacles if world is None else world,
                                         goal_pose_world=dict(position=p_goal.tolist(),
                                         quat_wxyz=wxyz(r_goal).tolist()), hold_links=['left_hand_base_link'],
                                         duration_s=3., seed=args.plan_seed)
                    registered=protocol and protocol.get('registered_locked_arm')
                    if registered:
                        measured=dict(zip(names,np.asarray(obs['body_q']).tolist()))
                        for side in ('left_hand','right_hand'):
                            measured.update(zip(view.groups[side],np.asarray(obs[side+'_q']).tolist()))
                        converted=[]
                        for obstacle in request['obstacles']:
                            if 'min' in obstacle:
                                lo,hi=np.asarray(obstacle['min']),np.asarray(obstacle['max'])
                                converted.append(dict(name=obstacle['name'],center=((lo+hi)/2).tolist(),
                                                      dims=(hi-lo).tolist(),quat_wxyz=[1,0,0,0]))
                            else:
                                converted.append(obstacle)
                        hand_p,hand_r=body_pose(hand_body)
                        request=dict(registered_config=task['arm_planning'],native_request=dict(
                            model_sha256=task['arm_planning']['model_sha256'],start_q=measured,
                            planned_joint_names=RIGHT_ARM,locked_q={n:v for n,v in measured.items() if n not in RIGHT_ARM},
                            pelvis_pose_world_xyz_xyzw=np.r_[pelvis_now[:3],pelvis_now[[4,5,6,3]]].tolist(),
                            hand_pose_world_xyz_xyzw=np.r_[hand_p,hand_r.as_quat()].tolist(),obstacles=converted,
                            collision_scope=task['arm_planning']['collision_scope'],goal=dict(side='right',
                            position_world_m=p_goal.tolist(),quaternion_world_xyzw=r_goal.as_quat().tolist(),duration_s=3.)))
                    response=plan(request)
                    summary = {k: v for k, v in response.items() if k not in
                               ('positions', 'right_hand_base_pelvis', 'right_hand_quat_wxyz_pelvis')}
                    report.setdefault(f'{label}_plans', []).append(summary)
                    if not response['success']:
                        raise StageFailure(f'{label} planning failed: {response["status"]}')
                    if registered:
                        summary['max_waist_tilt_deg']=float(np.degrees(np.abs(start_row[waist_idx[1:]]).max()))
                    else:
                        tilt = [response['joint_names'].index(j) for j in ('waist_roll_joint', 'waist_pitch_joint')]
                        summary['max_waist_tilt_deg'] = float(np.degrees(np.abs(np.array(response['positions'])[:, tilt]).max()))
                    if max_waist_tilt_deg is not None and summary['max_waist_tilt_deg'] > max_waist_tilt_deg:
                        raise StageFailure(f'{label} planning failed: waist tilt {summary["max_waist_tilt_deg"]:.0f} deg')
                    upper = [names.index(n) for n in response['joint_names']]
                    path = np.tile(start_row, (len(response['positions']), 1))
                    path[:, upper] = response['positions']
                    rotation = rot(pelvis_now[3:7])
                    # Per-frame planned hand pose; correcting toward the final orientation early fights the plan.
                    if registered:
                        poses=[]
                        for row in path:
                            ik.set(pelvis_now,names,row);poses.append(ik.pose())
                    else:
                        poses = [(rotation.apply(h) + pelvis_now[:3], rotation*rot(qh)) for h, qh in
                                 zip(response['right_hand_base_pelvis'], response['right_hand_quat_wxyz_pelvis'])]
                    run_path(path, poses, extra_frames=100)
                    return path

                # ROA may step back while the arm moves; the plan is world-fixed, so replan from the
                # current state (fresh pelvis frame, current reference, zeroed bias) when that happens.
                path, start_row, pelvis_now = None, q_stand.copy(), pelvis
                if audit:
                    audit.set_phase('orient_hand')
                    start_row=np.asarray(obs['body_q']).copy()
                if protocol and protocol.get('orientation_raise_m'):
                    p_high=p_pre+np.array([0.,0.,protocol['orientation_raise_m']])
                    high_path=plan_and_track(start_row,pelvis_now,goal=(p_high,r_grasp),label='raised_orientation')
                    p_hand,r_hand=body_pose(hand_body)
                    if np.linalg.norm(p_hand-p_high)>.015 or (r_grasp*r_hand.inv()).magnitude()>.1:
                        raise StageFailure('Raised orientation pose not reached')
                    stage('raised_orientation',position_error_m=float(np.linalg.norm(p_hand-p_high)),
                          orientation_error_rad=float((r_grasp*r_hand.inv()).magnitude()))
                    path,poses=line(high_path[-1],p_high,r_grasp,p_pre,3.)
                    run_path(path,poses,extra_frames=100)
                    p_hand,r_hand=body_pose(hand_body)
                    pos_error=float(np.linalg.norm(p_hand-p_pre));orient_error=float((r_grasp*r_hand.inv()).magnitude())
                    if pos_error>.015 or orient_error>.1:
                        raise StageFailure('pregrasp pose not reached')
                    stage('orient_hand',attempt=0,position_error_m=pos_error,orientation_error_rad=orient_error)
                    report['pregrasp_plan']=report['raised_orientation_plans'][-1]
                    orientation_attempts=[]
                else:
                    orientation_attempts=range(1)
                for attempt in orientation_attempts:
                    path = plan_and_track(start_row, pelvis_now)
                    p_hand, r_hand = body_pose(hand_body)
                    orient_error = float(np.linalg.norm((r_grasp*r_hand.inv()).as_rotvec()))
                    pos_error = float(np.linalg.norm(p_hand - p_pre))
                    drift = float(np.linalg.norm(obs['floating_base_pose'][:2] - pelvis_now[:2]))
                    stage('orient_hand', attempt=attempt, position_error_m=pos_error, orientation_error_rad=orient_error,
                          pelvis_drift_m=drift, bias_rad=state['bias'].tolist())
                    # The hand lands 1-2 cm off the pregrasp pose; the approach line below corrects it and the
                    # enclosure check decides. A replan from here starts with the hand on the table and fails.
                    if pos_error > .03 or orient_error > .2:
                        raise StageFailure('pregrasp pose not reached')
                if orientation_attempts:
                    report['pregrasp_plan'] = report['pregrasp_plans'][-1]

                # approach_object: slide into the opposed-thumb C gap at bottle height.
                step0 = state['step']
                if audit:
                    audit.set_phase('approach_object')
                    audit.object_before_approach=np.asarray(audit.rows[-1]['object_pose_xyz_xyzw'])
                # The hand settles 0.5-1.6 cm sideways of the pregrasp pose and keeps that offset on the line,
                # so the fingers hit and push the bottle; aim the line by the measured horizontal offset the
                # other way. Height is left alone: the low hand is resting on the table.
                shift = np.zeros(3)
                if orientation_attempts:
                    shift[:2] = p_hand[:2] - p_pre[:2]
                report['approach_shift_m'] = shift.tolist()
                path, poses = line(path[-1], p_pre - shift, r_grasp, p_grasp - shift, 4.)
                run_path(path, poses, extra_frames=0)
                if audit:
                    stage('approach_object',native_clearance_passed=True)
                    audit.set_phase('settle_hand')
                # settle_hand: hold and verify.
                run_path([path[-1]], [poses[-1]], extra_frames=40)
                p_bottle, _ = body_pose(target_body)
                pushed = float(np.linalg.norm(p_bottle - bottle_origin0))  # recorded only
                # Enclosure check: the bottle's colliding body must sit where the wrap was screened,
                # in the measured hand frame, and still stand upright. A small push is acceptable.
                body_now = next(c for c in bottle_colliders(target_name) if c['label'] == 'body')
                p_hand, r_hand = body_pose(hand_body)
                center_h = r_hand.inv().apply(np.array(body_now['center']) - p_hand)
                offset = center_h - GRASP_CENTER_H
                tilt = float(np.degrees(np.arccos(min(1., abs(np.dot(body_now['axis'], [0., 0., 1.]))))))
                enclosed = np.linalg.norm(offset[:2]) <= .015 and abs(offset[2]) <= .02 and tilt < 10.
                table_hits = contacts_since(step0, lambda c: c[2] != target_name)
                stage('settle_hand', bottle_center_hand=center_h.tolist(), enclosure_offset_m=offset.tolist(),
                      bottle_tilt_deg=tilt, bottle_displacement_m=pushed,
                      non_target_contacts=len(table_hits), first_non_target=table_hits[:3])
                if not enclosed:
                    raise StageFailure('bottle not inside the hand enclosure')
                if audit:
                    audit.verify_stopped('settle_hand')
                    audit.closure_admission(RIGHT_OPEN,hand_closed)
                    stage('closure_admission',measured_enclosure=True,stopped=True)
                    audit.set_phase('close_hand')

                # close_hand: ramp closure over 1.5 s while holding the arm; each joint stops at first
                # target contact + SQUEEZE_RAD and holds that target through the lift.
                step0 = state['step']
                capped = {}
                for i in range(76):
                    goal = RIGHT_OPEN + min(1., i/75)*(hand_closed - RIGHT_OPEN)
                    for link in {c[1] for c in contacts_since(state['step'] - 4, lambda c: c[2] == target_name)}:
                        joint = next((j for part, j in HAND_LINK_JOINT if part in link), None)
                        if joint is not None and joint not in capped:
                            capped[joint] = float(obs['right_hand_q'][joint]) + SQUEEZE_RAD
                    for joint, cap in capped.items():
                        goal[joint] = min(goal[joint], cap)
                    state['right_hand'] = goal
                    tick()
                report['closure_caps_rad'] = {str(j): round(v, 4) for j, v in capped.items()}
                run_path([path[-1]], [poses[-1]], extra_frames=25)
                touching = contacts_since(state['step'] - 20, lambda c: c[2] == target_name)
                links = sorted({c[1] for c in touching})
                thumb = any('thumb' in l for l in links)
                fingers = any(k in l for l in links for k in ('index', 'middle', 'ring', 'pinky'))
                joint_q = manager.get_state_0().joint_q.numpy()
                stage('close_hand', target_contact_links=links, thumb=thumb, fingers=fingers,
                      right_hand_q=obs['right_hand_q'].tolist(),
                      right_hand_all_joints={label.split('/')[-1]: float(joint_q[starts[label]])
                                             for label in starts if 'right_hand' in label})
                if not (thumb and fingers):
                    raise StageFailure('no opposing thumb/finger contact on the target')
                if audit:
                    audit.verify_closure()
                    stage('verified_closure',force_supported_wrap=True,contact_dwell_s=protocol['gates']['contact_dwell_s'])

                # lift_check: small lift then hold.
                p_bottle0, _ = body_pose(target_body)
                p_hand0, _ = body_pose(hand_body)
                lift_start=state['step']
                if audit:
                    audit.set_phase('lift_check')
                path_lift, poses_lift = line(path[-1], p_grasp, r_grasp, p_grasp + [0, 0, LIFT_M], 2.)
                run_path(path_lift, poses_lift, extra_frames=50)
                p_bottle1, _ = body_pose(target_body)
                p_hand1, _ = body_pose(hand_body)
                rise = float(p_bottle1[2] - p_bottle0[2])
                slip = float(np.linalg.norm((p_bottle1 - p_hand1) - (p_bottle0 - p_hand0)))
                stage('lift_check', bottle_rise_m=rise, hand_rise_m=float(p_hand1[2] - p_hand0[2]),
                      relative_slip_m=slip)
                # --pour re-checks retention with the bottle tipped, so the lift only needs a clear hold.
                if rise < .03 or slip > (.025 if args.pour else .015):
                    raise StageFailure('bottle not retained through lift')
                if audit:
                    stage('verified_lift',**audit.verify_lift(lift_start))
                if args.pour:
                    pour(path_lift[-1])
                report['stop_reason'] = 'all_stages_passed'
              except (StageFailure,GraspValidationFailure) as failure:
                report['stop_reason'] = str(failure)
                if audit:
                    report['validation_failed_phase']=audit.phase
                print('STOP:', failure, flush=True)
    except Exception as error:
        if protocol:
            report['runtime_error']=repr(error)
            report['stop_reason']='runtime_error:'+repr(error)
            if audit:
                report['validation_failed_phase']=audit.phase
        raise
    finally:
        if audit is not None:
            audit.close()
        if sonic is not None:
            sonic.close()
        if planner.poll() is None:
            (exchange/f'request-{requests[0]:03}.json').write_text(json.dumps(dict(stop=True)))
            try:
                planner.wait(timeout=20)
            except subprocess.TimeoutExpired:
                planner.kill()
        report.update(sim_time_s=series[-1]['t'] if series else 0., series=series,
                      contacts=[dict(step=s, robot=r, other=o) for s, r, o in contacts_log[:2000]],
                      **episode_outcome(report))
        (output/'result.json').write_text(json.dumps(report, indent=1))
        if (output/'episode.mp4').exists():
            (output/'episode.mp4').rename(output/report['video'])
        print(json.dumps({k: v for k, v in report.items() if k not in ('series', 'contacts')}, indent=1))
        print('output', output.relative_to(REPO_ROOT))


if __name__ == '__main__':
    main()
