"""Current-state, agent-selected arm goals for the isolated cuRobo worker.

This module loads no GPU library and chooses no object grasp posture. Goal
poses are world xyz + xyzw for the selected INSPIRE hand_base_link. Native
scalar joints are resolved by label/q_start, never by scene-list position.
An opt-in named-joint profile supplies its own joint groups and end effectors;
it does not use the G1 action wire format or imply a production robot backend.
"""
from copy import deepcopy
import hashlib
import math
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET

import numpy as np

from humanoid_newton.runtime.project_catalog import REPO_ROOT, _inside, _named, _read, asset_file
from humanoid_newton.runtime.task_audit import encoded
from humanoid_newton.runtime.task_predicates import rotation_xyzw
from humanoid_newton.teleop.benchmark_action import BODY_JOINT_NAMES, UPPER_BODY_JOINT_NAMES, prepare_action


FINGER_SUFFIXES = ('thumb_yaw', 'thumb_pitch', 'index', 'middle', 'ring', 'pinky')
FINGER_JOINT_NAMES = tuple(f'{side}_hand_{name}_joint' for side in ('left', 'right')
                         for name in FINGER_SUFFIXES)


def digest(value):
    return hashlib.sha256(encoded(value).encode()).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify_model_files(config, repo_root=REPO_ROOT):
    """Reject changed planning/native source files before building a solver."""
    root = Path(repo_root).resolve()
    for name, relative in config['files'].items():
        if file_digest(_inside(root, relative)) != config['model_sha256'][name]:
            raise ValueError('cuRobo planning model checksum mismatch: '+relative)
    provenance = _read(_inside(root, config['files']['provenance']))
    for relative, expected in provenance['source_hashes'].items():
        if file_digest(_inside(root, relative)) != expected:
            raise ValueError('cuRobo robot model source checksum mismatch: '+relative)


def configure_arm_planner(task, backend='off', *, repo_root=REPO_ROOT):
    """Resolve registered model/runtime files before creating an environment."""
    if backend == 'off':
        task.pop('arm_planning', None)
        return
    if backend != 'curobo':
        raise ValueError('Unsupported arm planner: '+backend)
    if (task.get('robot_asset') != 'robot:g1' or task.get('hand') != 'inspire'
            or task.get('controller') != 'sonic'):
        raise ValueError('cuRobo arm execution requires the registered G1/INSPIRE/SONIC model')
    if not task.get('agent_observation', {}).get('privileged_info'):
        raise ValueError('World-frame cuRobo arm goals currently require --privileged-info')
    task['arm_planning'] = resolve_arm_planner(repo_root)


def resolve_arm_planner(repo_root=REPO_ROOT, *, python=None, source_directory=None, check_runtime=True,
                        profile_id='g1_inspire_curobo'):
    """A registered profile with its model files checked against their provenance (G1 by default).

    ``python`` and ``source_directory`` override the registered interpreter and cuRobo source checkout (absolute
    paths; a linked git worktree uses the main checkout's environments). ``check_runtime=False`` skips the
    interpreter and source-revision checks (request building without a planner process, CPU tests)."""
    root = Path(repo_root).resolve()
    index = _read(root/'configs/index.json')
    config = _named(index, 'arm_planners', profile_id, root)
    # The optional compiler can live under the checkout; workers need an absolute CUDA_HOME.
    config['cuda_home'] = str((root/config['cuda_home']).resolve())
    if python is not None:
        config['python'] = str(Path(python))
    if check_runtime:
        interpreter = root/config['python']
        if not interpreter.is_file():
            raise FileNotFoundError('Registered cuRobo Python environment is unavailable: '+str(interpreter))
        source = Path(source_directory) if source_directory is not None else root/config['source_directory']
        commit = subprocess.run(['git', '-C', str(source), 'rev-parse', 'HEAD'],
                                capture_output=True, text=True, check=True).stdout.strip()
        if commit != config['source_commit']:
            raise ValueError('cuRobo source revision differs from the registered planner')
    fields = config.get('model_asset_fields',
                        {name: 'inspire_arm_planner_' + name for name in ('config', 'urdf', 'provenance')})
    if set(fields) != {'config', 'urdf', 'provenance'}:
        raise ValueError('Registered planner model fields must name config, urdf and provenance')
    files = {name: asset_file(config.get('robot_asset', 'robot:g1'), fields[name], root)
             for name in ('config', 'urdf', 'provenance')}
    provenance = _read(files['provenance'])
    for relative, expected in provenance['source_hashes'].items():
        if file_digest(_inside(root, relative)) != expected:
            raise ValueError('cuRobo robot model source checksum mismatch: '+relative)
    config['files'] = {name: str(path.relative_to(root)) for name, path in files.items()}
    config['model_sha256'] = {name: file_digest(path) for name, path in files.items()}
    config['collision_scope'] = provenance['collision_scope']
    return config


def finite_vector(value, count, name):
    if (not isinstance(value, (list, tuple)) or len(value) != count
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in value)):
        raise ValueError(f'{name} requires {count} finite values')
    return [float(v) for v in value]


def unit_quaternion(value, name):
    q = finite_vector(value, 4, name)
    norm = math.sqrt(sum(v*v for v in q))
    if abs(norm - 1.) > .001:
        raise ValueError(name+' must be a unit quaternion')
    return [v/norm for v in q]


def joint_positions(snapshot, names):
    return joint_values(snapshot, names, 'joint_q', 'joint_q_start')


def joint_velocities(snapshot, names):
    return joint_values(snapshot, names, 'joint_qd', 'joint_qd_start')


def joint_values(snapshot, names, value_key, start_key):
    native = snapshot.get('privileged_info', {}).get('native_state', {})
    labels, starts, q = (native.get(key, []) for key in ('joint_labels', start_key, value_key))
    if len(starts) not in (len(labels), len(labels)+1):
        raise ValueError('Native scalar joint layout is unavailable')
    result = {}
    for name in names:
        matches = [i for i, label in enumerate(labels) if re.split(r'[/.:|]', label)[-1] == name]
        if len(matches) != 1:
            raise ValueError('Missing or ambiguous native joint: '+name)
        i = matches[0]
        start = starts[i]
        end = starts[i+1] if i+1 < len(starts) else len(q)
        if type(start) is not int or end-start != 1 or not 0 <= start < len(q):
            raise ValueError('Native joint is not a scalar: '+name)
        result[name] = finite_vector([q[start]], 1, name)[0]
    return result


def body_pose(snapshot, name):
    native = snapshot.get('privileged_info', {}).get('native_state', {})
    labels, poses = native.get('body_labels', []), native.get('body_q', [])
    matches = [i for i, label in enumerate(labels) if re.split(r'[/.:|]', label)[-1] == name]
    if not matches and name in native.get('frame_poses_world_xyz_xyzw', {}):
        pose = finite_vector(native['frame_poses_world_xyz_xyzw'][name], 7, name+' xyz+xyzw')
        pose[3:] = unit_quaternion(pose[3:], name+' xyzw')
        return pose
    if len(matches) != 1 or matches[0] >= len(poses):
        raise ValueError('Missing or ambiguous native body: '+name)
    pose = finite_vector(poses[matches[0]], 7, name+' xyz+xyzw')
    pose[3:] = unit_quaternion(pose[3:], name+' xyzw')
    return pose


def validate_motion_action(action, config):
    """Separate a high-level goal from the unchanged SONIC wire action."""
    if not isinstance(action, dict) or 'arm_motion' not in action:
        raise ValueError('Arm motion request is missing')
    base = {k: deepcopy(v) for k, v in action.items() if k != 'arm_motion'}
    if 'upper_body_position' in base:
        raise ValueError('arm_motion and upper_body_position are mutually exclusive')
    if config.get('request_contract') == 'named_joints_v1':
        if base:
            raise ValueError('Named-joint planning takes only an arm goal; posture comes from measured state')
    else:
        prepare_action(base)
        if base['mode'] not in (0, 4):
            raise ValueError('cuRobo arm motion requires a stationary idle or settled squat')
    goal = action['arm_motion']
    required = {'side', 'position_world_m', 'quaternion_world_xyzw', 'duration_s'}
    if not isinstance(goal, dict) or set(goal) != required or goal['side'] not in ('left', 'right'):
        raise ValueError('Invalid agent-selected arm goal fields')
    goal = deepcopy(goal)
    goal['position_world_m'] = finite_vector(goal['position_world_m'], 3, 'position_world_m')
    goal['quaternion_world_xyzw'] = unit_quaternion(goal['quaternion_world_xyzw'], 'quaternion_world_xyzw')
    duration = finite_vector([goal['duration_s']], 1, 'duration_s')[0]
    if not config['interpolation_dt_s'] <= duration <= config['max_motion_duration_s']:
        raise ValueError('Arm duration exceeds registered planner bounds')
    goal['duration_s'] = duration
    return base, goal


def build_request(snapshot, action, config, *, request_id, session_id, repo_root=REPO_ROOT):
    base, goal = validate_motion_action(action, config)
    if type(snapshot.get('step')) is not int or snapshot['step'] < 0:
        raise ValueError('Arm planning requires a current simulation step')
    named = config.get('request_contract') == 'named_joints_v1'
    pelvis = body_pose(snapshot, config.get('base_link', 'pelvis'))
    hand = body_pose(snapshot, config.get('ee_links', {}).get(goal['side'], goal['side']+'_hand_base_link'))
    live = config.get('execution_mode') == 'measured_mpc'
    if named:
        if live:
            raise ValueError('Named-joint profile requires the complete-path trajectory contract')
        measured_names = tuple(config['measured_joint_names'])
        if not measured_names or len(set(measured_names)) != len(measured_names):
            raise ValueError('Named-joint profile needs unique measured joint names')
    else:
        measured_names = (*BODY_JOINT_NAMES, *FINGER_JOINT_NAMES) if live else (
            *UPPER_BODY_JOINT_NAMES, *FINGER_JOINT_NAMES)
    joints = joint_positions(snapshot, measured_names)
    velocities = joint_velocities(snapshot, measured_names) if live else None
    obstacles = []
    privileged = snapshot.get('privileged_info') or {}
    for item in privileged.get('obstacles', []):
        position = finite_vector(item['position_m'], 3, 'obstacle position')
        size = finite_vector(item['size_m'], 3, 'obstacle size')
        yaw = finite_vector([item.get('yaw_deg', 0)], 1, 'obstacle yaw')[0]*math.pi/180
        if min(size) <= 0:
            raise ValueError('Obstacle dimensions must be positive')
        obstacles.append(dict(name='scene/'+item['name'], center=position, dims=size,
                              quat_wxyz=[math.cos(yaw/2), 0., 0., math.sin(yaw/2)]))
    if not obstacles:
        raise ValueError('Current scene primitive collision geometry is unavailable')
    # Keep the target in the collision world. Planning does not authorize
    # penetration or attachment; finger closure/contact remains a separate action.
    for name, item in privileged.get('objects', {}).items():
        if item.get('representation', 'rigid') != 'rigid':
            raise ValueError('cuRobo arm world does not yet support particle object geometry: '+name)
        points = np.asarray(item.get('extent_points_m'), dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
            raise ValueError('Current object collision bounds are unavailable: '+name)
        lo, hi = points.min(0), points.max(0)
        if np.any(hi <= lo):
            raise ValueError('Degenerate object collision bounds: '+name)
        pose = finite_vector(item['pose_world_xyz_xyzw'], 7, 'object pose')
        q = unit_quaternion(pose[3:], 'object xyzw')
        center = np.asarray(pose[:3])+rotation_xyzw(q)@((lo+hi)/2)
        obstacles.append(dict(name='object/'+name, center=center.tolist(), dims=(hi-lo).tolist(),
                              quat_wxyz=[q[3], *q[:3]]))
    model = _read(Path(repo_root)/config['files']['config'])['robot_cfg']
    waist_mode = config.get('waist_mode', 'planned')
    if waist_mode not in ('planned', 'locked_measured'):
        raise ValueError('Unsupported cuRobo waist mode')
    if named:
        planned = list(config.get('planned_joint_names', {}).get(
            goal['side'], model['kinematics']['cspace']['joint_names']))
        if (not planned or len(set(planned)) != len(planned)
                or not set(planned) <= set(model['kinematics']['cspace']['joint_names'])
                or not set(planned) <= set(measured_names)):
            raise ValueError('Named planned joints must be a unique measured subset of the registered cspace')
    else:
        planned = [name for name in model['kinematics']['cspace']['joint_names']
                   if name.startswith(goal['side']+'_') or (waist_mode == 'planned' and name.startswith('waist_'))]
    locked_limits = {}
    if waist_mode == 'locked_measured' and not named:
        # Retain a settled SONIC squat instead of applying the optional waist
        # search band. Check the locked posture against native hard limits.
        native = ET.parse(asset_file('robot:g1', 'inspire_controller_mjcf', repo_root))
        compiler = native.find('compiler')
        if compiler is None or compiler.get('angle') != 'radian':
            raise ValueError('Native waist limits must be expressed in radians')
        for joint in native.findall('.//joint'):
            name = joint.get('name', '')
            if name.startswith('waist_'):
                bounds = finite_vector([float(v) for v in joint.attrib['range'].split()], 2, 'native waist limits')
                if not bounds[0] <= joints[name] <= bounds[1]:
                    raise ValueError('Measured waist exceeds the native joint limits: '+name)
                locked_limits[name] = bounds
        if set(locked_limits) != {n for n in UPPER_BODY_JOINT_NAMES if n.startswith('waist_')}:
            raise ValueError('Native waist joint limits are incomplete')
    urdf = ET.parse(Path(repo_root)/config['files']['urdf'])
    limits = {}
    for joint in urdf.findall('joint'):
        name = joint.attrib['name']
        if name in planned:
            limit = joint.find('limit')
            limits[name] = [float(limit.attrib[key]) for key in ('lower', 'upper')]
    if set(limits) != set(planned):
        raise ValueError('Registered arm model is missing finite joint limits')
    for name, bounds in limits.items():
        finite_vector(bounds, 2, 'registered joint limits')
        if not bounds[0] <= joints[name] <= bounds[1]:
            raise ValueError('Measured start exceeds the registered planner joint limits: '+name)
    locked = {name: value for name, value in joints.items() if name not in planned}
    request = dict(schema_version=1, session_id=session_id, request_id=request_id,
        step=snapshot['step'], environment_id=snapshot.get('environment_id'),
        snapshot_sha256=digest(snapshot), model_sha256=config['model_sha256'],
        start_q=joints, planned_joint_names=planned, joint_limits_rad=limits, locked_q=locked,
        locked_joint_limits_rad=locked_limits,
        pelvis_pose_world_xyz_xyzw=pelvis, hand_pose_world_xyz_xyzw=hand,
        goal=goal, action=base, obstacles=obstacles,
        collision_scope=config['collision_scope'])
    if live:
        request.update(execution_mode='measured_mpc', sim_time_s=snapshot['sim_time_s'],
            start_qd=velocities, body_state=dict(joint_names=list(BODY_JOINT_NAMES),
                position_rad=[joints[n] for n in BODY_JOINT_NAMES],
                velocity_rad_s=[velocities[n] for n in BODY_JOINT_NAMES]),
            state_update_dt_s=config['interpolation_dt_s'])
    return request


def validate_response(request, response, config):
    """Reject stale/wrong-model plans before translating any joint target."""
    for key in ('schema_version', 'session_id', 'request_id', 'step', 'environment_id', 'model_sha256'):
        if type(response.get(key)) is not type(request[key]) or response[key] != request[key]:
            raise ValueError('cuRobo response identity mismatch: '+key)
    if response.get('request_sha256') != digest(request):
        raise ValueError('cuRobo response request checksum mismatch')
    encoded(response)
    if type(response.get('success')) is not bool:
        raise ValueError('cuRobo response must declare planning success')
    if finite_vector([response.get('planning_wall_time_s')], 1, 'planning wall time')[0] < 0:
        raise ValueError('cuRobo planning wall time must be nonnegative')
    if not response['success']:
        if not isinstance(response.get('status'), str) or not response['status']:
            raise ValueError('Failed planning response needs a reason')
        return response
    names = response.get('joint_names')
    if names != request['planned_joint_names']:
        raise ValueError('cuRobo trajectory joint order mismatch')
    dt = response.get('interpolation_dt_s')
    if type(dt) not in (int, float) or dt != config['interpolation_dt_s']:
        raise ValueError('cuRobo trajectory timebase mismatch')
    positions = response.get('positions')
    if not isinstance(positions, list) or not 2 <= len(positions) <= math.ceil(config['max_motion_duration_s']/dt)+1:
        raise ValueError('cuRobo trajectory length exceeds registered bounds')
    for row in positions:
        finite_vector(row, len(names), 'trajectory joint positions')
        if any(not request['joint_limits_rad'][name][0]-1e-5 <= value <= request['joint_limits_rad'][name][1]+1e-5
               for name, value in zip(names, row)):
            raise ValueError('cuRobo trajectory exceeds the registered joint limits')
    if max(abs(a-request['start_q'][n]) for n, a in zip(names, positions[0])) > .002:
        raise ValueError('cuRobo trajectory does not start at the measured joints')
    if response.get('collision_screen_passed') is not True:
        raise ValueError('cuRobo trajectory failed its configured collision screen')
    live = request.get('execution_mode') == 'measured_mpc'
    if live:
        if (response.get('execution_mode') != 'measured_mpc' or len(positions) != 2
                or response.get('body_state_sha256') != digest(request['body_state'])):
            raise ValueError('cuRobo MPC command does not match the latest measured body input')
    for key, maximum in (('fk_position_error_m', .003), ('fk_rotation_error_rad', .02),
                         ('position_error_m', .005), ('rotation_error_rad', .03)):
        if live and key in ('position_error_m', 'rotation_error_rad'):
            continue  # An MPC step advances toward the goal; it is not a complete path.
        value = finite_vector([response.get(key)], 1, key)[0]
        if not 0 <= value <= maximum:
            raise ValueError('cuRobo pose screen failed: '+key)
    for key in ('start_collision_cost', 'dense_collision_cost'):
        if max(finite_vector(response.get(key), 2, key)) > 1e-6:
            raise ValueError('cuRobo collision screen failed: '+key)
    duration = finite_vector([response.get('duration_s')], 1, 'trajectory duration')[0]
    if abs(duration-(len(positions)-1)*dt) > 1e-8 or (not live and duration+1e-8 < request['goal']['duration_s']):
        raise ValueError('cuRobo trajectory duration differs from its samples or accelerates the request')
    if response.get('locked_q') != request['locked_q']:
        raise ValueError('cuRobo locked joints differ from the measured hand/opposite arm')
    return response
