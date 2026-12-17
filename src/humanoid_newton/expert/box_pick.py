"""Experimental finite-box pinch with configured transit planning and a straight final approach.

For a small box on a support, the cylinder web projection is insufficient. This skill checks the finite box
against official hand convex hulls, opens and orients above it, approaches, physically settles, closes, and
requires opposed contacts before and after lifting. Candidate poses belong to task configuration. This is a
bounded standing reach. Transits can use the shared cuRobo planner; final approach and lift use CPU line IK.
No attachment or teleport is used.
"""
from functools import lru_cache

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from humanoid_newton.env.robot import CONTROL_STEPS, UPPER_BODY
from humanoid_newton.env.task_env import ExpertFailure
from humanoid_newton.runtime.project_catalog import _read, asset_file
from .grasp import _hand_open_check, _periods, hand_contacts, object_bodies, opposed
from .hand_frames import (FINGER_CLOSED_RAD, OPEN_THUMB_OPPOSED, THUMB_BEND_CLOSED_RAD,
                          THUMB_OPPOSED_RAD, MIN_CLOSING_FINGERS, hand_geometry, pinch_center)
from .locomotion import CALM_S, STILL_SPEED_MPS
from .reach import (ArmKinematics, collision_shapes, execute_reach, measured_joints, plan_line, plan_reach,
                    pose7, quat_xyzw_to_rotation)


@lru_cache(maxsize=22)
def _hulls(side, closure):
    geometry = hand_geometry(side, THUMB_OPPOSED_RAD, closure*THUMB_BEND_CLOSED_RAD,
                             closure*FINGER_CLOSED_RAD)
    return [(digit, vertices, ConvexHull(vertices).equations) for digit, _, vertices in geometry['geoms']]


def finite_box_screen(side, center_h, box_rotation_h, half, *, max_closure=1.):
    """Exact convex-hull/finite-box intersections through a sampled closure sweep.

    These are predicted digit intersections, never proof of physical enclosure. Actual contacts and retention
    are required later. LP feasibility avoids false positives from axis-aligned hull bounding boxes.
    """
    center, rotation, half = np.asarray(center_h), np.asarray(box_rotation_h), np.asarray(half)
    hits, open_hits = {}, []
    if not 0. < max_closure <= 1.:
        raise ValueError('The closure sweep must be within the INSPIRE command range')
    closures = np.unique(np.r_[np.arange(0., max_closure, .1), max_closure])
    for step, closure in enumerate(closures):
        for digit, vertices, equations in _hulls(side, round(float(closure), 8)):
            local = (vertices-center) @ rotation
            if np.any(local.min(0) > half) or np.any(local.max(0) < -half):
                continue
            result = linprog(np.zeros(3), A_ub=equations[:, :3] @ rotation,
                             b_ub=-equations[:, 3]-equations[:, :3] @ center,
                             bounds=list(zip(-half, half)), method='highs')
            if result.success:
                if step == 0:
                    open_hits.append(digit)
                elif digit not in hits:
                    hits[digit] = dict(closure=float(closure), point_in_box_m=result.x.tolist())
        if 'thumb' in hits and any(d in hits for d in ('index', 'middle')):
            break
    opposing = False
    if 'thumb' in hits:
        a = np.asarray(hits['thumb']['point_in_box_m'])/half
        opposing = any(float(a @ (np.asarray(hits[d]['point_in_box_m'])/half)) < 0
                       for d in ('index', 'middle') if d in hits)
    return dict(open_intersections=sorted(set(open_hits)), predicted_contacts=hits,
                opposing_prediction=opposing)


def horizontal_bar_wrap(side, center_h, box_rotation_h, half, hand_q):
    """Measured thumb/finger geometry around a finite horizontal handle's X axis.

    The full YZ bar rectangle must lie inside each projected thumb/finger hull,
    with its curled tip below the underside and thumb distal below the center.
    Projection is geometric evidence only; callers also require native loaded
    opposition and retained support separation before accepting a grasp.
    ``hand_q`` follows the registered simulated order: yaw, bend, index,
    middle, ring, pinky. No command or predicted contact is substituted here.
    """
    yaw, bend, *fingers = np.asarray(hand_q, float)
    geometry = hand_geometry(side, yaw, bend,
        finger_positions=dict(zip(('index', 'middle', 'ring', 'pinky'), fingers)))
    groups = {}
    for digit, body, vertices in geometry['geoms']:
        groups.setdefault(digit, []).append((body, (vertices-np.asarray(center_h))@box_rotation_h))
    thumb = np.vstack([v for _, v in groups['thumb']])
    distal = np.vstack([v for b, v in groups['thumb'] if b.endswith('_thumb_distal')])
    half = np.asarray(half, float)
    corners = np.array([[y, z] for y in (-half[1], half[1]) for z in (-half[2], half[2])])
    digits = {}
    for digit in ('index', 'middle', 'ring', 'pinky'):
        vertices = np.vstack([v for _, v in groups[digit]])
        hull = ConvexHull(np.vstack([vertices[:, 1:], thumb[:, 1:]]))
        margin = -float(np.max(corners@hull.equations[:, :2].T+hull.equations[:, 2]))
        below = float(-half[2]-vertices[:, 2].min())
        digits[digit] = dict(cross_section_inside_margin_m=margin,
                            tip_below_bar_underside_m=below, wrapped=margin > 0. and below > 0.)
    thumb_below = bool(distal[:, 2].mean() < 0.)
    return dict(all_fingers_wrapped=thumb_below and all(d['wrapped'] for d in digits.values()),
                thumb_below=thumb_below, digits=digits)


def retained_horizontal_wrap(wrap):
    """Holding uses the registered web's three-finger rule after all-four acquisition.

    A shorter pinky can sit higher when the bar settles under gravity. Preserve
    its full diagnostic while requiring thumb-under and the registered minimum
    number of surrounding fingers. Native load and support are checked separately.
    """
    return bool(wrap['thumb_below'] and
                sum(d['wrapped'] for d in wrap['digits'].values()) >= MIN_CLOSING_FINGERS)


def measured_box(env, label, *, body_poses=None, shape_suffix=None):
    """One authored box collider, posed from the live scene, rather than display geometry."""
    shapes = collision_shapes(env.scene.model)
    bodies = object_bodies(env, label)
    rows = [i for i, body in enumerate(shapes.body) if int(body) in bodies
            and (shape_suffix is None or shapes.labels[i].endswith('/'+shape_suffix))]
    if len(rows) != 1:
        raise ExpertFailure('Finite-box pickup requires one registered box collider')
    i = rows[0]
    pose = (env.scene.body_q() if body_poses is None else body_poses)[int(shapes.body[i])]
    rotation = quat_xyzw_to_rotation(pose[3:7])
    return (pose[:3]+rotation @ shapes.center[i],
            rotation @ quat_xyzw_to_rotation(shapes.quat_xyzw[i]), shapes.half[i].copy())


def _measured_hand(env, side):
    kin = getattr(env, '_arm_kinematics', None)
    if kin is None:
        kin = env._arm_kinematics = ArmKinematics()
    kin.set(env.robot.obs['floating_base_pose'], measured_joints(env))
    return kin.hand_pose(side)


def box_grasp_reference(parameters, box_rotation_h, half):
    """The finite block's pinch TCP in the official hand frame, or an explicitly configured legacy candidate."""
    method = parameters.get('grasp_reference', 'configured')
    if method == 'model_pinch':
        return pinch_center(parameters['hand'], box_rotation_h, half)
    if method != 'configured':
        raise ValueError(f'Unknown box grasp reference: {method!r}')
    return dict(method='configured', center_h=np.asarray(parameters['object_center_in_hand_m'], float))


def _reach(env, side, goal, record, *, exclude=(), tracking_tolerance_m=None, settle_s=None, backend='line',
           speed_mps=None, tracking='joint', control_point_h=None, time_scale=1., arrival_check=None,
           position_offset=None, advance_when=None, return_cycles=0,
           correction_every=5, position_correction_matrix=None, position_error_transform=None,
           pose_target_transform=None, plan_transform=None, preferred_joints=None):
    if backend not in ('line', 'curobo'):
        raise ValueError(f'Unknown box-pick transit planner: {backend!r}')
    _measured_hand(env, side)
    kin = env._arm_kinematics
    record['backend'] = backend
    record['tracking'] = tracking
    record['control_point_h'] = control_point_h
    record['goal_pose_world_xyz_xyzw'] = np.asarray(goal, float)
    planner = plan_reach if backend == 'curobo' else plan_line
    timing = {} if speed_mps is None else {'speed_mps': float(speed_mps)}
    if preferred_joints is not None:
        if backend != 'line':
            raise ValueError('Preferred arm posture is supported by the line planner only')
        timing['preferred_joints'] = preferred_joints
    plan = planner(env, side, goal, exclude=exclude, **timing)
    record['plan'] = plan.response
    if not plan.success:
        raise ExpertFailure(f'{env.stage}: {plan.status}')
    original_duration = plan.duration_s
    if time_scale != 1.:
        plan = plan.slowed(time_scale)
    if return_cycles:
        plan = plan.round_trip(kin, return_cycles)
        original_duration *= 2*return_cycles
    if plan_transform is not None:
        # Optional caller-owned IK posture refinement; the caller rechecks world clearance.
        # The shared self-collision check and ordinary SONIC executor still own delivery.
        plan = plan_transform(plan, kin)
        if not plan.success:
            raise ExpertFailure(f'{env.stage}: {plan.status}')
        record['plan'] = plan.response
    record['timing'] = dict(time_scale=plan.time_scale, original_duration_s=original_duration,
                            reference_duration_s=plan.duration_s)
    # Keep the actual nominal path, not just its Cartesian IK residual or the executor's final error.
    record['trajectory'] = dict(joint_names=list(plan.joint_names), positions=plan.positions,
                                dt_s=plan.dt_s, request=plan.request)
    record['self_collision'] = _self_clearance(plan, kin)
    if record['self_collision']['clearance_m'] < 0:
        raise ExpertFailure(f'{env.stage}: planned arm intersects the robot collision spheres')
    # A new measured-state plan must reproduce the command already being held at its first row.
    # Dropping the previous SONIC tracking offset makes the hand retreat at every phase boundary.
    held = env.robot.held_command().get('upper_body')
    initial_bias = None
    if held is not None and tracking == 'joint':
        command = dict(zip(UPPER_BODY, held[0]))
        initial_bias = np.array([command[name]-plan.request['start_q'][name] for name in plan.joint_names])
    record['initial_bias'] = initial_bias
    record['execution'] = execute_reach(env, plan, position_tolerance_m=tracking_tolerance_m,
                                        settle_s=settle_s, initial_bias=initial_bias, tracking=tracking,
                                        control_point_h=control_point_h, arrival_check=arrival_check,
                                        position_offset=position_offset, advance_when=advance_when,
                                        correction_every=correction_every,
                                        position_correction_matrix=position_correction_matrix,
                                        position_error_transform=position_error_transform,
                                        pose_target_transform=pose_target_transform)
    return record['execution']


def _self_clearance(plan, kin):
    """Screen moving-arm sphere pairs using the registered exclusions, including the opposite arm."""
    profile = _read(asset_file('robot:g1', 'inspire_arm_planner_config'))['robot_cfg']['kinematics']
    ignore = profile['self_collision_ignore']
    _, _, names = kin.sphere_points()
    pairs = [(i, j) for i, a in enumerate(names) for j, b in enumerate(names[:i])
             if a != b and (a.startswith(plan.side+'_') or b.startswith(plan.side+'_'))
             and b not in ignore.get(a, []) and a not in ignore.get(b, [])]
    if not pairs:
        return dict(clearance_m=float('inf'), pair=None)
    a, b = np.array(pairs).T
    base = np.asarray(plan.request['pelvis_pose_world_xyz_xyzw'])
    kin.set(np.r_[base[:3], base[6], base[3:6]], plan.request['start_q'])
    best = dict(clearance_m=float('inf'), pair=None)
    for index, row in enumerate(plan.positions):
        kin.set(joints=dict(zip(plan.joint_names, row)))
        points, radii, _ = kin.sphere_points()
        clearance = np.linalg.norm(points[a]-points[b], axis=1)-radii[a]-radii[b]
        k = int(np.argmin(clearance))
        if clearance[k] < best['clearance_m']:
            best = dict(clearance_m=float(clearance[k]), pair=[names[a[k]], names[b[k]]], row=index)
    return best


def _close_box(env, side, bodies, record, *, time_scale=1., contact_reader=None, min_command=0.):
    """Close until opposed contact persists while the command is held, rather than squeezing to full closure.

    A contact loss resumes gradual closure. This is only the grasp candidate's contact check; physical retention
    after lifting is still required. ``time_scale`` slows closure and extends its timeout;
    the opposed-contact persistence requirement stays unchanged. ``min_command`` specifies the selected grasp's
    normalized command floor; missing contact never permits further squeezing past it. Never change the other hand.
    """
    if not np.isfinite(time_scale) or time_scale < 1.:
        raise ValueError('Closure time scale must be finite and at least one')
    if not np.isfinite(min_command) or not 0. <= min_command <= 1.:
        raise ValueError('Closure minimum command must be finite and within [0, 1]')
    record['closure_min_command'] = float(min_command)
    closure, calm = 0., 0
    trace = record['close_trace'] = []
    read = contact_reader or (lambda: hand_contacts(env, side, bodies))
    contacts = read()
    for _ in range(_periods(env, 2.*time_scale)):
        if not opposed(contacts):
            closure = min(1.-min_command, closure+1./_periods(env, time_scale))
        env.robot.set_hands(**{side: np.r_[np.full(5, 1.-closure), 0.]})
        env.control_period(1)
        contacts = read()
        trace.append(dict(closure=closure, contacts=contacts))
        calm = calm+1 if opposed(contacts) else 0
        if calm >= _periods(env, .2):
            return contacts
    raise ExpertFailure('Opposed thumb/finger contacts did not persist while holding the closure command')


def close_hands(env, bodies, records, *, time_scale=1., min_command=0., contact_reader=None, preload_command=None,
                enclosure_reader=None):
    """Close both hands together; each holds its command once opposed contact persists."""
    if not np.isfinite(time_scale) or time_scale < 1. or not np.isfinite(min_command) or not 0. <= min_command <= 1.:
        raise ValueError('Synchronized closure needs time scale >= 1 and a command floor in [0, 1]')
    if preload_command is not None and (not np.isfinite(preload_command) or
                                        not min_command <= preload_command <= 1.):
        raise ValueError('Grip preload must respect the configured command floor')
    sides = ('left', 'right')
    read = contact_reader or (lambda side: hand_contacts(env, side, bodies))
    closure, calm = dict.fromkeys(sides, 0.), dict.fromkeys(sides, 0)
    contacts = {side: read(side) for side in sides}
    for side in sides:
        records[side].update(closure_min_command=float(min_command), synchronized=True, close_trace=[])
    if enclosure_reader is not None:
        # A supported hook can contain free space. Drive the authored closing
        # command smoothly and verify measured enclosure, recording forces
        # independently instead of inventing opposed contact observations.
        target = 1.-(preload_command if preload_command is not None else min_command)
        stable = 0
        for _ in range(_periods(env, 2.*time_scale)):
            for side in sides:
                closure[side] = min(target, closure[side]+1./_periods(env, time_scale))
            env.robot.set_hands(**{side: np.r_[np.full(5, 1.-closure[side]), 0.] for side in sides})
            env.control_period(1)
            contacts = {side: read(side) for side in sides}
            enclosed = {side: bool(enclosure_reader(side)) for side in sides}
            for side in sides:
                records[side]['closure_mode'] = 'measured_hook'
                records[side]['close_trace'].append(dict(closure=closure[side], contacts=contacts[side],
                                                        hook_enclosed=enclosed[side]))
            ready = all(closure[side] == target and enclosed[side] for side in sides)
            stable = stable+1 if ready else 0
            if stable >= _periods(env, .2):
                return contacts
        raise ExpertFailure('Both hands did not retain the measured backrest hook after synchronized closure')
    for _ in range(_periods(env, 2.*time_scale)):
        for side in sides:
            if not opposed(contacts[side]):
                closure[side] = min(1.-min_command, closure[side]+1./_periods(env, time_scale))
        env.robot.set_hands(**{side: np.r_[np.full(5, 1.-closure[side]), 0.] for side in sides})
        env.control_period(1)
        contacts = {side: read(side) for side in sides}
        for side in sides:
            calm[side] = calm[side]+1 if opposed(contacts[side]) else 0
            records[side]['close_trace'].append(dict(closure=closure[side], contacts=contacts[side]))
        if all(calm[side] >= _periods(env, .2) for side in sides):
            break
    else:
        raise ExpertFailure('Both hands did not retain opposed thumb/finger contacts during synchronized closure')
    if preload_command is None:
        return contacts
    targets = {side: max(closure[side], 1.-preload_command) for side in sides}
    for side in sides:
        records[side]['preload_command'] = preload_command
    stable = 0
    for _ in range(_periods(env, 2.*time_scale)):
        for side in sides:
            closure[side] = min(targets[side], closure[side]+1./_periods(env, time_scale))
        env.robot.set_hands(**{side: np.r_[np.full(5, 1.-closure[side]), 0.] for side in sides})
        env.control_period(1)
        contacts = {side: read(side) for side in sides}
        for side in sides:
            records[side]['close_trace'].append(dict(closure=closure[side], contacts=contacts[side], phase='preload'))
        loaded = all(closure[s] == targets[s] and opposed(contacts[s]) for s in sides)
        stable = stable+1 if loaded else 0
        if stable >= _periods(env, .2):
            return contacts
    raise ExpertFailure('Both hands did not retain opposed contacts after the configured grip preload')


def pick_box(env, parameters, record, *, target=None):
    """Execute the configured pinch; retain the other hand's command throughout."""
    side, label = parameters['hand'], parameters['object']
    transit_planner = parameters.get('transit_planner', 'line')
    transit_speed = parameters.get('transit_speed_mps')
    tracking = parameters.get('reach_tracking', 'joint')
    time_scale = float(parameters.get('reach_time_scale', 1.))
    completion = parameters.get('approach_completion', 'pose')
    if not np.isfinite(time_scale) or time_scale < 1.:
        raise ValueError('Reach time scale must be finite and at least one')
    if completion not in ('pose', 'enclosure'):
        raise ValueError(f'Unknown box approach completion: {completion!r}')
    if tracking != 'joint':
        raise ValueError(f'Unknown SONIC reach tracking: {tracking!r}')
    if transit_planner not in ('line', 'curobo'):
        raise ValueError(f'Unknown box-pick transit planner: {transit_planner!r}')
    bodies = target.bodies if target is not None else object_bodies(env, label)
    measure = target.frame if target is not None else lambda: measured_box(env, label)
    read_contacts = target.contacts if target is not None else lambda side: hand_contacts(env, side, bodies)
    def screen_pose(position, rotation):
        if target is not None:
            return target.screen(side, position, rotation)
        c, r, h = measure()
        return finite_box_screen(side, rotation.T@(c-position), rotation.T@r, h)
    record['planner'] = (f'{transit_planner} transit; CPU line IK approach/lift; '
                         'scene and full moving-arm self-collision sphere screens')
    record['parameters'] = dict(parameters)
    record['tracking'] = tracking
    env.stage = 'open_hand'
    env.robot.set_hands(**{side: OPEN_THUMB_OPPOSED})
    record['open_residual_rad'] = _hand_open_check(env, side, OPEN_THUMB_OPPOSED, 1.5)
    center, box_rotation, half = measure()
    start_center = center.copy()
    rotation = box_rotation @ Rotation.from_euler('xyz', parameters['hand_rotation_deg'], degrees=True).as_matrix()
    reference = box_grasp_reference(parameters, rotation.T @ box_rotation, half)
    record['grasp_reference'] = reference
    grasp_point = center+box_rotation @ np.asarray(parameters.get('grasp_point_in_box_m', [0., 0., 0.]), float)
    record['grasp_point_world_m'] = grasp_point.copy()
    goal = grasp_point-rotation @ reference['center_h']
    control_point = (reference['center_h'] if parameters.get('track_grasp_point', False) else None)
    record['candidate'] = screen_pose(goal, rotation)
    if record['candidate']['open_intersections'] or not record['candidate']['opposing_prediction']:
        raise ExpertFailure('Configured finite-box candidate does not straddle the measured block')
    env.stage = 'raise_hand'
    p, _ = _measured_hand(env, side)
    raise_rotation = box_rotation @ Rotation.from_euler(
        'xyz', parameters.get('raise_hand_rotation_deg', parameters['hand_rotation_deg']), degrees=True).as_matrix()
    _reach(env, side, pose7(p+box_rotation @ np.asarray(parameters['raise_offset_in_box_m']), raise_rotation),
           record.setdefault('raise', {}), backend=transit_planner, speed_mps=transit_speed, tracking=tracking,
           time_scale=time_scale)
    env.stage = 'orient_hand'
    pregrasp_offset = (box_rotation @ np.asarray(parameters['pregrasp_offset_in_box_m'], float)
                      if 'pregrasp_offset_in_box_m' in parameters
                      else np.array([0., 0., parameters['pregrasp_up_m']]))
    result = _reach(env, side, pose7(goal+pregrasp_offset, rotation),
                    record.setdefault('orient', {}), settle_s=parameters['orientation_settle_s'],
                    backend=transit_planner, speed_mps=transit_speed, tracking=tracking, control_point_h=control_point,
                    time_scale=time_scale)
    # Position tracking is a notice, not an extra centimetre gate. The next path starts from the measured hand.
    # Rotation uses the shared executor's standard 0.10 rad target: orientation must finish before approach.
    if result['rotation_error_rad'] > .10:
        raise ExpertFailure('Hand did not finish orienting above the block')
    env.stage = 'approach_object'

    def enclosed():
        p, r = _measured_hand(env, side)
        screen = screen_pose(p, r)
        ready = not screen['open_intersections'] and screen['opposing_prediction']
        record.setdefault('approach_arrival', []).append(dict(hand_pose=pose7(p, r), screen=screen, ready=ready))
        return ready

    approach_exclude = getattr(target, 'approach_exclude', (label,))
    _reach(env, side, pose7(goal, rotation), record.setdefault('approach', {}), exclude=approach_exclude,
           tracking_tolerance_m=parameters.get('approach_tracking_tolerance_m'),
           settle_s=parameters['approach_settle_s'], tracking=tracking, control_point_h=control_point,
           time_scale=time_scale, arrival_check=enclosed if completion == 'enclosure' else None)
    env.stage = 'settle_hand'
    # Physical hold: include rotation by measuring motion of the complete open-hand surface.
    dt = CONTROL_STEPS*env.scene.dt_s
    vertices = np.vstack([vertices for _, vertices, _ in _hulls(side, 0)])
    p, r = _measured_hand(env, side)
    previous = vertices @ r.T+p
    calm, speeds = 0, []
    for _ in range(_periods(env, 2.)):
        env.control_period(1)
        p, r = _measured_hand(env, side)
        current = vertices @ r.T+p
        speed = float(np.linalg.norm(current-previous, axis=1).max()/dt)
        speeds.append(speed)
        calm = calm+1 if speed <= STILL_SPEED_MPS else 0
        previous = current
        if calm >= _periods(env, CALM_S):
            break
    record['settle'] = dict(speeds_mps=speeds, calm_periods=calm)
    if calm < _periods(env, CALM_S):
        raise ExpertFailure('Hand is still moving; mandatory stop before closure was not achieved')
    p, r = _measured_hand(env, side)
    center, box_rotation, half = measure()
    screen = screen_pose(p, r)
    record['before_close'] = dict(screen=screen, object_displacement_m=center-start_center,
                                   hand_pose=pose7(p, r))
    if screen['open_intersections'] or not screen['opposing_prediction']:
        raise ExpertFailure('Measured finite block is not between the open thumb and fingers')
    env.stage = 'close_hand'
    closure_options = {} if target is None else dict(contact_reader=lambda: read_contacts(side))
    if 'grasp_min_command' in parameters:
        closure_options['min_command'] = parameters['grasp_min_command']
    record['closed_contacts'] = _close_box(env, side, bodies, record, **closure_options)
    env.stage = 'lift_check'
    p, r = _measured_hand(env, side)
    _reach(env, side, pose7(p+[0, 0, parameters['lift_m']], r), record.setdefault('lift', {}),
           exclude=getattr(target, 'lift_exclude', (label,)),
           tracking=tracking, control_point_h=control_point, time_scale=time_scale)
    env.stage = 'hold'
    env.control_period(_periods(env, parameters['hold_s']))
    record['retained_contacts'] = read_contacts(side)
    record['rise_m'] = float(measure()[0][2]-start_center[2])
    if not opposed(record['retained_contacts']):
        raise ExpertFailure('Block was not retained by opposed contacts after lifting')
