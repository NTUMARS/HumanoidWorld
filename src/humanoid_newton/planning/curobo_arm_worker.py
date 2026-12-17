"""Isolated pinned cuRobo process for registered, agent-selected hand-frame goals.

Run with the registered Python 3.10 environment. No simulator, DDS, task policy,
object attachment or gripper command is created here. See the pinned v0.7.7
MotionGen example and the backend provenance recorded with each session.
"""
import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import time
import traceback
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from curobo.geom.types import Cuboid, WorldConfig
from curobo.geom.sdf.world import CollisionCheckerType
from curobo.rollout.rollout_base import Goal
from curobo.types.base import TensorDeviceType
from curobo.types.math import Pose
from curobo.types.state import JointState
from curobo.types.robot import RobotConfig
from curobo.wrap.model.robot_world import RobotWorld, RobotWorldConfig
from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig, MotionGenPlanConfig
from curobo.wrap.reacher.mpc import MpcSolver, MpcSolverConfig

from humanoid_newton.planning.arm_request import digest, verify_model_files
from humanoid_newton.planning.transport import write_atomic
from humanoid_newton.runtime.project_catalog import REPO_ROOT, _read


def rotation(q_xyzw):
    return Rotation.from_quat(np.asarray(q_xyzw, float))


def pose_in_pelvis(pelvis, position, q_xyzw):
    inverse = rotation(pelvis[3:]).inv()
    return inverse.apply(np.asarray(position)-pelvis[:3]), (inverse*rotation(q_xyzw)).as_quat()


def collision_cost(checker, q):
    world, self_collision = checker.get_world_self_collision_distance_from_joints(q)
    return [float(world.max()), float(self_collision.max())]


_VERIFIED = {}


def verify_model_files_cached(config, root=REPO_ROOT):
    """verify_model_files, hashed again only when a checked file's size or modification time changed."""
    files = [root/relative for relative in config['files'].values()]
    files += [root/relative for relative in _read(root/config['files']['provenance'])['source_hashes']]
    stamp = tuple((str(f), f.stat().st_size, f.stat().st_mtime_ns) for f in files)
    key = (str(root), json.dumps(config['model_sha256'], sort_keys=True))
    if _VERIFIED.get(key) != stamp:
        verify_model_files(config, root)
        _VERIFIED[key] = stamp


def model_for_request(request, config, root=REPO_ROOT):
    """Include every measured body/finger joint in current kinematic context."""
    if request['model_sha256'] != config['model_sha256']:
        raise ValueError('Requested robot model differs from the worker configuration')
    verify_model_files_cached(config, root)
    model = deepcopy(_read(root/config['files']['config'])['robot_cfg'])
    kinematics = model['kinematics']
    kinematics['urdf_path'] = str(root/config['files']['urdf'])
    kinematics['asset_root_path'] = str(root / config.get('asset_root_path', ''))
    kinematics['ee_link'] = config.get('ee_links', {}).get(
        request['goal']['side'], request['goal']['side']+'_hand_base_link')
    kinematics['lock_joints'] = request['locked_q']
    # The pinned BODex fork allocates its self-collision link mask before
    # expanding locked-joint parent/child links. Include that expansion up
    # front; otherwise locking the opposite arm can index beyond the mask.
    # This adds kinematic links without changing any collision pair or sphere.
    tree = ET.parse(kinematics['urdf_path'])
    link_names = list(kinematics['link_names'])
    for joint in tree.findall('joint'):
        mimic = joint.find('mimic')
        if (joint.attrib['name'] in request['locked_q']
                or mimic is not None and mimic.attrib['joint'] in request['locked_q']):
            link_names.extend([joint.find('parent').attrib['link'], joint.find('child').attrib['link']])
    kinematics['link_names'] = list(dict.fromkeys(link_names))
    names = request['planned_joint_names']
    cspace = kinematics['cspace']
    original_names = cspace['joint_names']
    for key in ('retract_config', 'null_space_weight', 'cspace_distance_weight'):
        cspace[key] = [cspace[key][original_names.index(name)] for name in names]
    cspace['joint_names'] = names
    if config.get('self_collision_scope') == 'planned_arm':
        planned_arm_self_collision(kinematics, tree, names, request['goal']['side'])
    return model


def planned_arm_self_collision(kinematics, tree, planned, side):
    """Self-collision of a one-arm plan only between the links the planned joints move and the body they can reach:
    pairs of links that do not move relative to each other (neither moves: waist, the other arm and all fingers are
    locked) cannot change during the plan, and the planned arm against the other arm is left out (a cross-body
    reach; the expert's grasp ranking excludes them). It keeps the self-collision pairs of the arm against the
    pelvis and torso within cuRobo's fast kernel (fewer than 32 x 512 checks)."""
    children = {}
    for joint in tree.findall('joint'):
        children.setdefault(joint.find('parent').attrib['link'], []).append(
            (joint.attrib['name'], joint.find('child').attrib['link']))
    moving, stack = set(), []
    for parent, rows in children.items():
        stack += [child for name, child in rows if name in planned]
    while stack:
        link = stack.pop()
        if link not in moving:
            moving.add(link)
            stack += [child for _, child in children.get(link, [])]
    other = 'left_' if side == 'right' else 'right_'
    links = list(kinematics['collision_link_names'])
    ignore = {link: list(kinematics['self_collision_ignore'].get(link, [])) for link in links}
    for i, a in enumerate(links):
        for b in links[i+1:]:
            fixed = a not in moving and b not in moving
            cross = (a in moving and b.startswith(other)) or (b in moving and a.startswith(other))
            if (fixed or cross) and b not in ignore[a] and a not in ignore[b]:
                ignore[a].append(b)
    kinematics['self_collision_ignore'] = {link: values for link, values in ignore.items() if values}


def world_for_request(request):
    pelvis = np.asarray(request['pelvis_pose_world_xyz_xyzw'], float)
    cuboids = []
    for obstacle in request['obstacles']:
        w, x, y, z = obstacle['quat_wxyz']
        position, q = pose_in_pelvis(pelvis, obstacle['center'], [x, y, z, w])
        cuboids.append(Cuboid(name=obstacle['name'], pose=[*position, q[3], *q[:3]], dims=obstacle['dims']))
    return WorldConfig(cuboid=cuboids)


def build_planners(model, world, config, cache_size):
    """A complete-path MotionGen and its dense-path RobotWorld checker for one robot model and world."""
    tensor = TensorDeviceType()
    motion = MotionGen(MotionGenConfig.load_from_robot_config(
        model, world, tensor, interpolation_dt=config['interpolation_dt_s'],
        collision_activation_distance=config['collision_activation_distance_m'],
        collision_cache={'obb': cache_size}, use_cuda_graph=False, maximum_trajectory_dt=.5))
    # The pinned fork has historical failed-warmup state problems. The first
    # real plan initializes its solver; do not execute a synthetic warmup goal.
    checker = RobotWorld(RobotWorldConfig.load_from_config(
        model, world, collision_activation_distance=0., n_cuboids=cache_size))
    return motion, checker


class WarmMotionGen:
    """Complete-path planners kept warm across requests (one per arm: planned and locked joint names).

    Building MotionGen dominates a cold request (about 85 s). A later request with the same joint
    signature and no more obstacles than the cache reuses it: the measured locked joints are copied into every
    rollout's kinematics (as MeasuredArmMpc does; locked joints live in the fixed transforms) and checked, and the
    world is replaced in place (``MotionGen.update_world``). More obstacles than the cache rebuild the entry.
    """
    def __init__(self, config, root=REPO_ROOT):
        self.config, self.root = config, root
        self.entries = {}

    def planners(self, request, model, world):
        tensor = TensorDeviceType()
        signature = (request['goal']['side'], tuple(request['planned_joint_names']), tuple(sorted(request['locked_q'])))
        entry = self.entries.get(signature)
        if entry is not None and len(world.cuboid) <= entry['cache_size']:
            robot = RobotConfig.from_dict(model, tensor)
            fresh = robot.kinematics.kinematics_config
            models = {id(m): m for m in (entry['motion'].kinematics, entry['checker'].kinematics)}
            for rollout in entry['motion'].get_all_rollout_instances():
                kinematics = getattr(getattr(rollout, 'dynamics_model', None), 'robot_model', None)
                if kinematics is not None:
                    models[id(kinematics)] = kinematics
            for kinematics in models.values():
                MeasuredArmMpc._refresh_kinematics(kinematics, fresh)
                if not torch.allclose(kinematics.kinematics_config.lock_jointstate.position,
                                      fresh.lock_jointstate.position) or not torch.allclose(
                        kinematics.kinematics_config.fixed_transforms, fresh.fixed_transforms):
                    raise ValueError('cuRobo kinematics kept stale locked joints after a refresh')
            entry['motion'].update_world(world)
            entry['checker'].update_world(world)
            entry['requests'] += 1
            return entry['motion'], entry['checker'], True
        cache_size = max(512, len(world.cuboid) + 64)
        motion, checker = build_planners(model, world, self.config, cache_size)
        self.entries[signature] = dict(motion=motion, checker=checker, cache_size=cache_size, requests=1)
        return motion, checker, False

    def solve(self, request):
        return solve(request, self.config, self.root, warm=self)


def solve(request, config, root=REPO_ROOT, *, warm=None):
    """Complete-path solver (a fresh MotionGen, or ``warm``'s cached one); live execution uses MeasuredArmMpc."""
    started = time.monotonic()
    model = model_for_request(request, config, root)
    tensor = TensorDeviceType()
    names = request['planned_joint_names']
    pelvis = np.asarray(request['pelvis_pose_world_xyz_xyzw'], float)
    world = world_for_request(request)
    if warm is None:
        motion, checker = build_planners(model, world, config, max(64, len(world.cuboid)+8))
        reused = False
    else:
        motion, checker, reused = warm.planners(request, model, world)
    setup_s = time.monotonic() - started
    if motion.kinematics.joint_names != names or checker.kinematics.joint_names != names:
        raise ValueError('cuRobo kinematic order differs from the named measured joints')
    start = torch.tensor([[request['start_q'][name] for name in names]], **tensor.as_torch_dict())
    start_pose = motion.kinematics.get_state(start)
    expected_position, expected_quat = pose_in_pelvis(
        pelvis, request['hand_pose_world_xyz_xyzw'][:3], request['hand_pose_world_xyz_xyzw'][3:])
    measured_p = start_pose.ee_position[0].detach().cpu().numpy().copy()
    measured_wxyz = start_pose.ee_quaternion[0].detach().cpu().numpy().copy()
    fk_position = float(np.linalg.norm(measured_p-expected_position))
    fk_rotation = float((rotation(measured_wxyz[[1, 2, 3, 0]]).inv()*rotation(expected_quat)).magnitude())
    response = dict(fk_position_error_m=fk_position, fk_rotation_error_rad=fk_rotation,
                    start_collision_cost=collision_cost(checker, start), joint_names=names,
                    solver_reused=reused, setup_s=setup_s)
    if fk_position > .003 or fk_rotation > .02:
        return dict(response, success=False, status='ROBOT_MODEL_FK_MISMATCH')
    if max(response['start_collision_cost']) > 1e-6:
        return dict(response, success=False, status='START_STATE_IN_COLLISION')
    position, q = pose_in_pelvis(pelvis, request['goal']['position_world_m'],
                               request['goal']['quaternion_world_xyzw'])
    target = Pose(torch.tensor([position], **tensor.as_torch_dict()),
                  torch.tensor([[q[3], *q[:3]]], **tensor.as_torch_dict()))
    plan_started = time.monotonic()
    result = motion.plan_single(JointState.from_position(start, joint_names=names), target,
        MotionGenPlanConfig(max_attempts=config['max_attempts'], enable_graph_attempt=4,
                            enable_finetune_trajopt=True,
                            timeout=math.inf if config['planning_timeout_s'] is None else config['planning_timeout_s']))
    response.update(success=bool(result.success.item()), plan_s=time.monotonic() - plan_started)
    response['status'] = 'SUCCESS' if response['success'] else str(result.status)
    if not response['success']:
        return response
    path = result.get_interpolated_plan().position.detach().cpu().numpy()
    dt = config['interpolation_dt_s']
    # Only dilate time: never accelerate the generated path to fit a shorter
    # requested duration. Recheck every resulting controller-rate sample.
    duration = max(request['goal']['duration_s'], (len(path)-1)*dt, float(result.motion_time))
    samples = math.ceil(duration/dt)+1
    if (samples-1)*dt > config['max_motion_duration_s']:
        return dict(response, success=False, status='PLANNED_DURATION_EXCEEDS_EXECUTION_BUDGET')
    indices = np.linspace(0, len(path)-1, samples)
    positions = np.stack([np.interp(indices, np.arange(len(path)), path[:, i]) for i in range(len(names))], axis=1)
    dense = torch.tensor(positions, **tensor.as_torch_dict())
    cost = collision_cost(checker, dense)
    endpoint = motion.kinematics.get_state(dense[-1:])
    endpoint_p = endpoint.ee_position[0].detach().cpu().numpy().copy()
    endpoint_q = endpoint.ee_quaternion[0].detach().cpu().numpy().copy()
    position_error = float(np.linalg.norm(endpoint_p-position))
    rotation_error = float((rotation(endpoint_q[[1, 2, 3, 0]]).inv()*rotation(q)).magnitude())
    if max(cost) > 1e-6 or position_error > .005 or rotation_error > .03:
        from humanoid_newton.planning.arm_diagnostics import minimum_world_clearance
        spheres = checker.kinematics.get_state(dense).link_spheres_tensor.detach().cpu().numpy().copy()
        spheres[..., :3] = spheres[..., :3] @ rotation(pelvis[3:]).as_matrix().T + pelvis[:3]
        kinematics = checker.kinematics.kinematics_config
        links = {value: name for name, value in kinematics.link_name_to_idx_map.items()}
        sphere_links = [links.get(int(index), f'link_index_{int(index)}')
                        for index in kinematics.link_sphere_idx_map.cpu().numpy().reshape(-1)]
        return dict(response, success=False, status='DENSE_PATH_OR_ENDPOINT_SCREEN_FAILED',
                    dense_collision_cost=cost, position_error_m=position_error, rotation_error_rad=rotation_error,
                    min_world_clearance=minimum_world_clearance(spheres, request['obstacles'], sphere_links),
                    diagnostic_trajectory=dict(positions=positions.tolist(), interpolation_dt_s=dt,
                                               evidence_status='rejected_path_never_execute'))
    response.update(collision_screen_passed=True, dense_collision_cost=cost,
        positions=positions.tolist(), interpolation_dt_s=dt, duration_s=(samples-1)*dt,
        planned_motion_time_s=float(result.motion_time), position_error_m=position_error,
        rotation_error_rad=rotation_error, locked_q=request['locked_q'],
        collision_scope=request['collision_scope'], evidence_status='planned_not_executed')
    return response


class MeasuredArmMpc:
    """Persistent MPC, refreshed from measured 29-body-joint state each call.

    Legs, waist, opposite arm and fingers provide measured kinematic context;
    only the selected arm is optimized. No native robot state is modified.
    """
    def __init__(self, config, root=REPO_ROOT):
        self.config, self.root = config, root
        self.solver = self.checker = self.goal_buffer = None
        self.signature = None

    def solve(self, request):
        model = model_for_request(request, self.config, self.root)
        tensor = TensorDeviceType()
        names = request['planned_joint_names']
        world = world_for_request(request)
        signature = (request['goal']['side'], tuple(names), tuple(request['locked_q']),
                     tuple(o['name'] for o in request['obstacles']))
        robot = RobotConfig.from_dict(model, tensor)
        if signature != self.signature:
            self.solver = MpcSolver(MpcSolverConfig.load_from_robot_config(
                robot, world, tensor_args=tensor, step_dt=self.config['interpolation_dt_s'],
                collision_checker_type=CollisionCheckerType.PRIMITIVE,
                collision_cache={'obb': max(64, len(request['obstacles'])+8)},
                collision_activation_distance=self.config['collision_activation_distance_m'],
                use_cuda_graph=False, use_cuda_graph_metrics=False, store_rollouts=False))
            self.checker = RobotWorld(RobotWorldConfig.load_from_config(
                model, world, collision_activation_distance=0.,
                n_cuboids=max(64, len(request['obstacles'])+8)))
            self.signature, self.goal_buffer = signature, None
        else:
            # Every optimizer/metrics rollout must see the same current locks.
            rollouts = [self.solver.rollout_fn,
                        *self.solver.solver.get_all_rollout_instances()]
            updated = set()
            for rollout in rollouts:
                kinematics = rollout.dynamics_model.robot_model
                if id(kinematics) not in updated:
                    self._refresh_kinematics(kinematics, robot.kinematics.kinematics_config)
                    updated.add(id(kinematics))
            self._refresh_kinematics(self.checker.kinematics, robot.kinematics.kinematics_config)
            self.solver.update_world(world)
            self.checker.update_world(world)
        if self.solver.joint_names != names or self.checker.kinematics.joint_names != names:
            raise ValueError('MPC kinematic order differs from the named measured joints')
        measured_names = list(request['start_q'])
        self.measured_state = JointState.from_position(torch.tensor(
            [[request['start_q'][n] for n in measured_names]], **tensor.as_torch_dict()),
            joint_names=measured_names)
        self.measured_state.velocity.copy_(torch.tensor(
            [[request['start_qd'][n] for n in measured_names]], **tensor.as_torch_dict()))
        state = self.solver.get_active_js(self.measured_state)
        q = state.position
        pelvis = np.asarray(request['pelvis_pose_world_xyz_xyzw'], float)
        position, quaternion = pose_in_pelvis(pelvis, request['goal']['position_world_m'],
                                             request['goal']['quaternion_world_xyzw'])
        target = Pose(torch.tensor(position[None], **tensor.as_torch_dict()),
                      torch.tensor([[quaternion[3], *quaternion[:3]]], **tensor.as_torch_dict()))
        start_pose = self.solver.kinematics.get_state(q)
        expected_p, expected_q = pose_in_pelvis(pelvis, request['hand_pose_world_xyz_xyzw'][:3],
                                               request['hand_pose_world_xyz_xyzw'][3:])
        actual_p = start_pose.ee_position[0].detach().cpu().numpy()
        actual_q = start_pose.ee_quaternion[0].detach().cpu().numpy()[[1, 2, 3, 0]]
        fk_p = float(np.linalg.norm(actual_p-expected_p))
        fk_q = float((rotation(actual_q).inv()*rotation(expected_q)).magnitude())
        response = dict(execution_mode='measured_mpc', joint_names=names,
            body_state_sha256=digest(request['body_state']),
            fk_position_error_m=fk_p, fk_rotation_error_rad=fk_q,
            start_collision_cost=collision_cost(self.checker, q),
            measured_body_joint_count=len(request['body_state']['joint_names']),
            locked_q=request['locked_q'])
        if fk_p > .003 or fk_q > .02:
            return dict(response, success=False, status='ROBOT_MODEL_FK_MISMATCH')
        if max(response['start_collision_cost']) > 1e-6:
            return dict(response, success=False, status='START_STATE_IN_COLLISION')
        if self.goal_buffer is None:
            self.goal_buffer = self.solver.setup_solve_single(Goal(
                current_state=state, goal_state=state.clone(), goal_pose=target), 1)
        else:
            self.goal_buffer.goal_pose.copy_(target)
            self.goal_buffer.goal_state.copy_(state)
        self.solver.update_goal(self.goal_buffer)
        result = self.solver.step(state, max_attempts=self.config['max_attempts'])
        command = result.action.position.detach().cpu().numpy().reshape(-1)
        if not np.isfinite(command).all() or not bool(torch.all(result.metrics.feasible).item()):
            return dict(response, success=False, status='MPC_STEP_INFEASIBLE')
        # Screen the short command, including intermediate physical-step samples.
        start = q[0].detach().cpu().numpy()
        dense = torch.tensor(np.linspace(start, command, 5), **tensor.as_torch_dict())
        cost = collision_cost(self.checker, dense)
        if max(cost) > 1e-6:
            return dict(response, success=False, status='MPC_COMMAND_COLLISION', dense_collision_cost=cost)
        return dict(response, success=True, status='SUCCESS', positions=[start.tolist(), command.tolist()],
            interpolation_dt_s=self.config['interpolation_dt_s'], duration_s=self.config['interpolation_dt_s'],
            collision_screen_passed=True, dense_collision_cost=cost,
            evidence_status='measured_state_mpc_command_not_grasp_success')

    @staticmethod
    def _refresh_kinematics(kinematics, config):
        kinematics.update_kinematics_config(config)
        # In the pinned fork, KinematicsTensorConfig.copy_ ignores the return
        # from JointState.copy_. A missing velocity/acceleration returns a new
        # JointState instead of mutating the old one. Preserve that returned
        # object so subsequent MPC cycles cannot retain the first measured locks.
        current = kinematics.kinematics_config
        current.lock_jointstate = current.lock_jointstate.copy_(config.lock_jointstate)


def run(exchange, config_path):
    config = _read(config_path)
    parent = os.getppid()
    mpc = MeasuredArmMpc(config) if config.get('execution_mode') == 'measured_mpc' else WarmMotionGen(config)
    write_atomic(exchange/'ready.json', dict(schema_version=1, backend='curobo',
        source_commit=config['source_commit'], torch_version=torch.__version__, cuda=torch.version.cuda))
    for number in range(1, 1000000):
        path = exchange/f'request-{number:06d}.json'
        while not path.exists():
            # A persistent worker (one per TaskEnv) must not outlive its owner: stop.json, or the parent is gone.
            if (exchange/'stop.json').exists() or os.getppid() != parent:
                return
            time.sleep(.02)
        request = _read(path)
        response = {key: request[key] for key in ('schema_version', 'session_id', 'request_id', 'step',
                                                 'environment_id', 'model_sha256')}
        response['request_sha256'] = digest(request)
        started = time.monotonic()
        try:
            response.update(mpc.solve(request))
        except Exception:
            response.update(success=False, status='CUROBO_WORKER_ERROR', error=traceback.format_exc())
        response['planning_wall_time_s'] = time.monotonic()-started
        write_atomic(exchange/f'response-{number:06d}.json', response)
        print(json.dumps({key: response.get(key) for key in ('request_id', 'success', 'status', 'planning_wall_time_s')}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exchange', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    args = parser.parse_args()
    run(args.exchange, args.config)


if __name__ == '__main__':
    main()
