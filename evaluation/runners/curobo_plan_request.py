"""Answer upper-body planning requests from a paused Newton run. Run in .venv_curobo.

Request JSON: robot_yml, start_q {joint: rad}, pelvis_pose_wxyz [x y z qw qx qy qz]
(world), obstacles [{name, min, max} axis-aligned or {name, center, quat_wxyz, dims}]
in world, goal as goal_q {joint: rad} (FK of start_q updated by goal_q) or
goal_pose_world {position, quat_wxyz} for the ee link, hold_links [link], duration_s.
Alternatively, goal_js {joint: rad} requests a joint-space endpoint; repair_goal
may solve IK near it after planning failure. In this mode hold_links are used
only during IK repair, not as constraints along the joint-space path.
Response: 50 Hz joint trajectory stretched to duration_s plus collision diagnostics.
--exchange serves request-NNN.json -> response-NNN.json until a {"stop": true} request.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import yaml
from curobo.geom.types import Cuboid, WorldConfig
from curobo.types.base import TensorDeviceType
from curobo.types.math import Pose
from curobo.types.state import JointState
from curobo.wrap.model.robot_world import RobotWorld, RobotWorldConfig
from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig, MotionGenPlanConfig
from scipy.spatial.transform import Rotation


def world_to_pelvis(pelvis_wxyz, obstacles):
    p = np.asarray(pelvis_wxyz, float)
    inverse = Rotation.from_quat(p[[4, 5, 6, 3]]).inv()
    cuboids = []
    for o in obstacles:
        if 'min' in o:
            lo, hi = np.asarray(o['min'], float), np.asarray(o['max'], float)
            center, rotation, dims = (lo + hi)/2, Rotation.identity(), hi - lo
        else:
            center, dims = np.asarray(o['center'], float), np.asarray(o['dims'], float)
            rotation = Rotation.from_quat(np.asarray(o['quat_wxyz'], float)[[1, 2, 3, 0]])
        local = inverse*rotation
        cuboids.append(Cuboid(name=o['name'], pose=[*inverse.apply(center - p[:3]), *local.as_quat()[[3, 0, 1, 2]]],
                              dims=dims.tolist()))
    return WorldConfig(cuboid=cuboids)


class Planner:
    def __init__(self, robot_yml):
        self.t = TensorDeviceType()
        self.robot = yaml.safe_load(Path(robot_yml).read_text())['robot_cfg']
        self.names = self.robot['kinematics']['cspace']['joint_names']
        self.motion_gen = self.checker = None

    def set_world(self, world):
        if self.motion_gen is None:
            self.motion_gen = MotionGen(MotionGenConfig.load_from_robot_config(
                self.robot, world, self.t, interpolation_dt=.02, collision_activation_distance=.005,
                collision_cache={'obb': 32}, use_cuda_graph=False,
                # Plans are re-timed to duration_s afterwards; allow slow optimised profiles.
                maximum_trajectory_dt=.5))
            # No warmup: in the SIMPLE fork a failed warmup solve poisons later plans.
            self.checker = RobotWorld(RobotWorldConfig.load_from_config(
                self.robot, world, collision_activation_distance=0., n_cuboids=32))
            assert self.motion_gen.kinematics.joint_names == self.names
        else:
            self.motion_gen.update_world(world)
            self.checker.update_world(world)

    def collision(self, q):
        w, s = self.checker.get_world_self_collision_distance_from_joints(q)
        return float(w.max()), float(s.max())

    def solve(self, request, finetune=True):
        if request.get('seed') is not None:
            # Same request + seed -> same plan (sampler, trajopt noise and graph seeds).
            import random
            random.seed(request['seed'])
            np.random.seed(request['seed'])
            torch.manual_seed(request['seed'])
            torch.cuda.manual_seed_all(request['seed'])
        names, t = self.names, self.t
        pelvis = np.asarray(request['pelvis_pose_wxyz'], float)
        self.set_world(world_to_pelvis(pelvis, request['obstacles']))
        kin = self.motion_gen.kinematics
        start = torch.tensor([[request['start_q'][n] for n in names]], **t.as_torch_dict())
        response = dict(joint_names=names, start_collision=self.collision(start))
        if 'goal_js' in request:
            goal = None
        elif 'goal_q' in request:
            goal_q = start.clone()
            for name, value in request['goal_q'].items():
                goal_q[0, names.index(name)] = value
            state = kin.get_state(goal_q)
            goal = Pose(state.ee_position.clone(), state.ee_quaternion.clone())
            response['goal_collision'] = self.collision(goal_q)
        else:
            rotation = Rotation.from_quat(pelvis[[4, 5, 6, 3]])
            target = request['goal_pose_world']
            local = rotation.inv()*Rotation.from_quat(np.asarray(target['quat_wxyz'])[[1, 2, 3, 0]])
            position = rotation.inv().apply(np.asarray(target['position']) - pelvis[:3])
            goal = Pose(torch.tensor([position], **t.as_torch_dict()),
                        torch.tensor([local.as_quat()[[3, 0, 1, 2]]], **t.as_torch_dict()))
        state = kin.get_state(start)
        holds = {link: Pose(state.link_poses[link].position.clone(), state.link_poses[link].quaternion.clone())
                 for link in request['hold_links']}
        if 'goal_js' in request:
            # Joint-space goal: the caller fixes the final configuration (e.g. a natural-posture IK
            # solution) and cuRobo only plans the collision-free path; unlisted joints keep the start.
            goal_js = start.clone()
            for name, value in request['goal_js'].items():
                goal_js[0, names.index(name)] = value
            response['goal_collision'] = self.collision(goal_js)
            result = self.motion_gen.plan_single_js(JointState.from_position(start, joint_names=names),
                                                    JointState.from_position(goal_js, joint_names=names),
                                                    MotionGenPlanConfig(max_attempts=20, enable_graph_attempt=4, enable_finetune_trajopt=False))
            if request.get('repair_goal') and not bool(result.success.item()):
                # The natural-posture goal can sit inside the planner's 5 mm activation margin ("Start or End
                # state in collision"): re-solve IK for the same hand pose seeded and regularised at that goal
                # (cuRobo IK keeps the margin), then plan to the repaired configuration.
                goal_state = kin.get_state(goal_js)
                ik = self.motion_gen.ik_solver.solve_single(
                    Pose(goal_state.ee_position.clone(), goal_state.ee_quaternion.clone()),
                    retract_config=goal_js, seed_config=goal_js.view(1, 1, -1), link_poses=holds)
                response['goal_repair'] = dict(ik_success=bool(ik.success.item()),
                                               position_error_m=float(ik.position_error.max()),
                                               max_joint_change_rad=float((ik.solution.view(1, -1) - goal_js).abs().max()))
                if bool(ik.success.item()):
                    goal_js = ik.solution.view(1, -1)
                    result = self.motion_gen.plan_single_js(
                        JointState.from_position(start, joint_names=names), JointState.from_position(goal_js, joint_names=names),
                        MotionGenPlanConfig(max_attempts=20, enable_graph_attempt=4, enable_finetune_trajopt=False))
        else:
            result = self.motion_gen.plan_single(JointState.from_position(start, joint_names=names), goal,
                                                 MotionGenPlanConfig(max_attempts=20, enable_finetune_trajopt=finetune, enable_graph_attempt=4),
                                                 link_poses=holds)
        response.update(success=bool(result.success.item()), status=str(result.status))
        if response['success']:
            path = result.get_interpolated_plan().position.cpu().numpy()
            # Uniform time dilation keeps the collision-checked path and zero end velocity.
            index = np.linspace(0, len(path) - 1, int(round(request['duration_s']*50)) + 1)
            positions = np.stack([np.interp(index, np.arange(len(path)), path[:, j]) for j in range(len(names))], 1)
            dense = torch.tensor(positions, **t.as_torch_dict())
            ee = kin.get_state(dense)
            response.update(planned_motion_time_s=float(result.motion_time), positions=positions.tolist(),
                            right_hand_base_pelvis=ee.ee_position.cpu().numpy().tolist(),
                            right_hand_quat_wxyz_pelvis=ee.ee_quaternion.cpu().numpy().tolist(),
                            dense_collision=self.collision(dense),
                            position_error_m=None if result.position_error is None else float(result.position_error),
                            rotation_error=None if result.rotation_error is None else float(result.rotation_error))
        return response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path)
    parser.add_argument('--response', type=Path)
    parser.add_argument('--exchange', type=Path)
    parser.add_argument('--robot-yml', type=Path, nargs='+',
                        help='Robot configs tried in order until one plans, e.g. tilt-limited then full')
    args = parser.parse_args()
    if args.exchange is None:
        request = json.loads(args.request.read_text())
        response = Planner(request['robot_yml']).solve(request)
        args.response.write_text(json.dumps(response))
        print(json.dumps({k: v for k, v in response.items() if k not in ('positions', 'right_hand_base_pelvis')}))
        return
    planners = [Planner(path) for path in args.robot_yml]
    (args.exchange/'ready').write_text('ok')
    n = 0
    while True:
        path = args.exchange/f'request-{n:03}.json'
        while not path.exists():
            time.sleep(.05)
        request = json.loads(path.read_text())
        if request.get('stop'):
            return
        attempts = []
        # cuRobo seeds IK/trajopt randomly and these goals sit near the feasibility edge,
        # so retry each config; later retries skip the smoothing-only finetune stage.
        for path, planner in zip(args.robot_yml, planners):
            for retry in range(3):
                try:
                    response = planner.solve(request, finetune=retry == 0)
                except Exception as error:  # Report to the paused physics process instead of hanging it.
                    response = dict(success=False, status=f'error: {error!r}')
                attempts.append(dict(robot_yml=str(path), retry=retry, success=response['success'],
                                     status=response['status']))
                if response['success']:
                    break
            if response['success']:
                break
        response.update(robot_yml_used=attempts[-1]['robot_yml'] if response['success'] else None, attempts=attempts)
        temporary = args.exchange/f'response-{n:03}.tmp'
        temporary.write_text(json.dumps(response))
        temporary.replace(args.exchange/f'response-{n:03}.json')
        print(json.dumps({k: v for k, v in response.items() if k in ('success', 'status', 'start_collision',
                                                                       'dense_collision', 'position_error_m')}), flush=True)
        n += 1


if __name__ == '__main__':
    main()
