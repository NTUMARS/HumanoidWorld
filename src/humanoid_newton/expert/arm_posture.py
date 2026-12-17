"""Position-guided arm withdrawal with an explicit, untwisted wrist posture.

The empty hand is free to rotate. Solve shoulder/elbow motion together instead
of maintaining a grasp orientation and spending wrist motion to compensate.
This only creates a reference path; the caller owns collision screens and
delivery through the shared SONIC reach executor.
"""
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from humanoid_newton.env.robot import UPPER_BODY
from .hand_hold import HandPoseHold
from .reach import (ARM_SPEED, ReachPlan, arm_joint_names, execute_reach,
                    measured_joints, plan_metrics, planning_boxes, pose7)


class BodyRelativeArmPath:
    """Stream a screened joint path during walking without chasing gait sway.

    The shared hand holder supplies reference smoothing and slew limits. Its
    Cartesian target is reconstructed from each nominal row at the current
    base/waist, so walking cannot introduce a world-fixed hand correction.
    The caller retains ownership of gait commands and physical grasp checks.
    """

    def __init__(self, plan, kin, base_pose, joints, reference, *, point, residual_gain=0.):
        if (not plan.success or not len(plan.positions) or
                tuple(plan.joint_names) != arm_joint_names(plan.side)):
            raise ValueError('Body-relative streaming requires a successful single-arm path')
        self.plan, self.kin = plan, kin
        self.hold = HandPoseHold(kin, dt_s=plan.dt_s, time_scale=plan.time_scale,
                                 residual_gain=residual_gain)
        self.hold.capture(plan.side, base_pose, joints, reference, control_point_h=point)
        joint = kin.model.joint(plan.joint_names[0]).id
        arm_body = int(kin.model.jnt_bodyid[joint])
        self.torso = kin.model.body(int(kin.model.body_parentid[arm_body])).name
        self.previous_torso_rotation = kin.body_pose(self.torso)[1]

    def sample(self, elapsed_s, base_pose, joints, reference, velocity):
        phase = float(np.clip(elapsed_s/self.plan.dt_s, 0., len(self.plan.positions)-1))
        index = int(phase)
        following = min(index+1, len(self.plan.positions)-1)
        nominal = self.plan.positions[index]+(phase-index)*(
            self.plan.positions[following]-self.plan.positions[index])
        self.kin.set(base_pose, {**joints, **dict(zip(self.plan.joint_names, nominal))})
        p, r = self.kin.hand_pose(self.plan.side)
        if self.hold.residual_gain:
            # Keep filtered residual history in the arm's moving torso frame.
            # Otherwise old world-axis errors slowly counter walking sway.
            torso_rotation = self.kin.body_pose(self.torso)[1]
            turn = torso_rotation@self.previous_torso_rotation.T
            error = self.hold.hands[self.plan.side]['filtered_error']
            error[:] = np.r_[turn@error[:3], turn@error[3:]]
            self.previous_torso_rotation = torso_rotation
        self.hold.retarget(self.plan.side, p, r, nominal_joints=nominal)
        return self.hold.correct(base_pose, joints, reference, velocity)


def bar_axis_plan(kin, side, base_pose, joints, goal, point, preferred, seconds, *, dt_s=.02,
                  free_twist_axis_h=(0., 0., 1.)):
    """Share holding IK; optionally free twist, or retain a firm grasp's full pose."""
    started = time.perf_counter()
    names = list(arm_joint_names(side))
    q = np.array([joints[n] for n in names])
    holder = HandPoseHold(kin)
    holder.capture(side, base_pose, joints, [joints[n] for n in UPPER_BODY], control_point_h=point,
                   free_twist_axis_h=free_twist_axis_h, preferred_joints=preferred)
    hand = holder.hands[side]
    p0, r0 = hand['position'].copy(), hand['rotation'].copy()
    p1, r1 = goal
    turn = Rotation.from_matrix(r1@r0.T).as_rotvec()
    path = [q.copy()]
    for u in np.linspace(0., 1., max(2, int(np.ceil(seconds/dt_s))+1))[1:]:
        blend = u**3*(10.-15.*u+6.*u*u)
        holder.retarget(side, p0+blend*(p1-p0), Rotation.from_rotvec(turn*blend).as_matrix()@r0)
        solved = holder.solve_reference(side, base_pose, {**joints, **dict(zip(names, q))})
        q += np.clip(solved-q, -ARM_SPEED*dt_s, ARM_SPEED*dt_s)
        hand['ik'] = q.copy()
        path.append(q.copy())
    kin.set(base_pose, {**joints, **dict(zip(names, q))})
    p, r = kin.hand_pose(side)
    pose = pose7(p, r)
    base = np.asarray(base_pose)
    request = dict(start_q=dict(joints), planned_joint_names=names,
        pelvis_pose_world_xyz_xyzw=np.r_[base[:3], base[4:7], base[3]].tolist(),
        goal=dict(side=side, position_world_m=p.tolist(), quaternion_world_xyzw=pose[3:].tolist()))
    response = dict(success=True, status='BAR_AXIS_IK',
        tcp_residual_m=float(np.linalg.norm(p+r@point-p1-r1@point)), preferred_joints=preferred,
        free_twist_axis_hand=None if free_twist_axis_h is None else np.asarray(free_twist_axis_h).tolist())
    return ReachPlan(side, True, 'BAR_AXIS_IK', names, np.array(path), dt_s,
                     time.perf_counter()-started, pose, {}, request, response)



def match_free_axis_twist(position, rotation, actual_rotation, point, axis):
    """Match measured twist about one local axis without moving the planned TCP.

    The historical local-Z path retains its exact projection. Other axes use
    the closest pure twist, so a caller can free object yaw without freeing
    object roll or pitch. This changes a reference, never the measured state.
    """
    axis = np.asarray(axis, float)
    if axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) == 0.:
        raise ValueError('A free twist needs a finite nonzero hand-local axis')
    axis = axis/np.linalg.norm(axis)
    if np.array_equal(axis, np.array([0., 0., 1.])):
        angle = np.arctan2(rotation[:, 1]@actual_rotation[:, 0],
                           rotation[:, 0]@actual_rotation[:, 0])
    else:
        relative = rotation.T@actual_rotation
        # The closest rotation around axis maximizes trace(R(axis, t).T D).
        cosine = np.trace(relative)-axis@relative@axis
        sine = axis@np.array([relative[2, 1]-relative[1, 2],
                              relative[0, 2]-relative[2, 0],
                              relative[1, 0]-relative[0, 1]])
        # A half-turn perpendicular to axis has no defined closest twist.
        # Keep the planned twist instead of amplifying roundoff into a turn.
        angle = (0. if np.hypot(sine, cosine) <= 16.*np.finfo(float).eps
                 else np.arctan2(sine, cosine))
    adjusted = rotation@Rotation.from_rotvec(axis*angle).as_matrix()
    return position+rotation@point-adjusted@point, adjusted


def execute_bar_axis_reach(env, side, goal, record, *, point, preferred, duration_s,
                           time_scale=1.5, settle_s=2., arrival_check=None, exclude=(), arrival_after_path=False,
                           free_twist_axis_h=(0., 0., 1.)):
    """Screen and stream the free-axis nominal path through the shared executor."""
    from .box_pick import _self_clearance
    from humanoid_newton.env.task_env import ExpertFailure
    kin = env._arm_kinematics
    joints = measured_joints(env)
    plan = bar_axis_plan(kin, side, env.robot.obs['floating_base_pose'], joints, goal,
                         np.asarray(point), preferred, duration_s, free_twist_axis_h=free_twist_axis_h)
    metrics = plan_metrics(plan, kin, planning_boxes(env, exclude=exclude))
    collision = _self_clearance(plan, kin)
    record.update(backend='bar_axis_ik', plan=plan.response, metrics=metrics, self_collision=collision)
    if metrics['min_obstacle_clearance']['clearance_m'] < 0. or collision['clearance_m'] < 0.:
        raise ExpertFailure('Bar-axis reach intersects a registered collision screen')
    plan = plan.slowed(time_scale)
    record['trajectory'] = dict(joint_names=plan.joint_names, positions=plan.positions, dt_s=plan.dt_s)
    held = dict(zip(UPPER_BODY, env.robot.held_command()['upper_body'][0]))
    bias = [held[n]-joints[n] for n in plan.joint_names]

    def follow_free_twist(p, r, actual_p, actual_r):
        # Keep the planned TCP/axis, match the measured twist about that axis.
        return match_free_axis_twist(p, r, actual_r, np.asarray(point), free_twist_axis_h)

    record['execution'] = execute_reach(env, plan, initial_bias=bias,
        control_point_h=point, settle_s=settle_s, arrival_check=arrival_check,
        arrival_after_path=arrival_after_path,
        pose_target_transform=follow_free_twist if free_twist_axis_h is not None else None)
    return record['execution']


def joint_withdraw_plan(kin, side, base_pose, joints, displacement, wrist_posture, seconds, *, dt_s=.02):
    started = time.perf_counter()
    names = list(arm_joint_names(side))
    initial = np.array([joints[n] for n in names], float)
    ranges = np.array([kin.model.joint(n).range for n in names])
    kin.set(base_pose, joints)
    position, _ = kin.hand_pose(side)
    target = position+np.asarray(displacement, float)
    goal = initial.copy()
    for axis, value in wrist_posture.items():
        goal[names.index(f'{side}_wrist_{axis}_joint')] = value
    fixed = {names.index(f'{side}_wrist_{axis}_joint') for axis in wrist_posture}
    free = [i for i in range(7) if i not in fixed]

    def residual(values):
        candidate = goal.copy()
        candidate[free] = values
        kin.set(base_pose, {**joints, **dict(zip(names, candidate))})
        p, _ = kin.hand_pose(side)
        return np.r_[100.*(p-target), .3*(values-initial[free])]

    result = least_squares(residual, initial[free], bounds=(ranges[free, 0], ranges[free, 1]))
    goal[free] = result.x
    duration = max(float(seconds), 1.875*float(np.abs(goal-initial).max())/ARM_SPEED)
    alpha = np.linspace(0., 1., max(2, int(np.ceil(duration/dt_s))+1))
    blend = alpha**3*(10.-15.*alpha+6.*alpha**2)
    path = initial+blend[:, None]*(goal-initial)
    kin.set(base_pose, {**joints, **dict(zip(names, goal))})
    p, r = kin.hand_pose(side)
    pose = pose7(p, r)
    base = np.asarray(base_pose)
    request = dict(start_q=dict(joints), planned_joint_names=names,
        pelvis_pose_world_xyz_xyzw=np.r_[base[:3], base[4:7], base[3]].tolist(),
        goal=dict(side=side, position_world_m=p.tolist(), quaternion_world_xyzw=pose[3:].tolist()))
    response = dict(success=True, status='JOINT_POSTURE', target_position_m=target,
        position_residual_m=float(np.linalg.norm(p-target)), wrist_posture_rad=dict(wrist_posture),
        initial_joints=dict(zip(names, initial)), goal_joints=dict(zip(names, goal)))
    return ReachPlan(side, True, 'JOINT_POSTURE', names, path, dt_s,
                     time.perf_counter()-started, pose, {}, request, response)
