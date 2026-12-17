"""Both hands at once through SONIC's streamed upper body: a held object carried in two hands (task b4).

``move_hands`` moves a chosen point of each hand (hand frame, e.g. a thumb tip) to a world goal pose while SONIC's
planner keeps the legs (idle or the stationary squat, its pelvis height following the same smooth path) and the waist
goes to a commanded lean. Each arm's goal joints come from ``whole_body.natural_arm_ik`` (multi-start: the wrist near
neutral, the elbow off the ribs) on the predicted end pose of the body (pelvis level at the squat height, the waist at
its goal); the arm moves there along a smoothstep path in joint space (a single seeded solve per period can settle in
a far local minimum). The hold that follows (``settle_s``) is
closed loop: ``whole_body.arm_ik`` on the measured floating base and joints every period, seeded with the command,
with a slow measured-hand correction (a world offset on each point, as ``reach.execute_reach``) that takes out
SONIC's static arm offset. Kinematic only: contacts, balance and the held object are judged on the measured state
by the caller.
"""
import math

import numpy as np
from scipy.spatial.transform import Rotation

from humanoid_newton.env.robot import CONTROL_STEPS

from .reach import ArmKinematics
from .whole_body import arm_ik, natural_arm_ik, smooth

SIDES = ('left', 'right')
WAIST = ('waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint')
CORRECT_GAIN, CORRECT_EVERY = .3, 5  # 30 % of the measured point error every 0.1 s
BIAS_LIMIT_M = .06
IK_ITERATIONS = 40
NATURAL_STARTS = 40


def support_robot_com(support_xy, robot_mass_kg, loads=()):
    """Robot COM target whose combined robot/load COM lies at ``support_xy``.

    ``loads`` contains (mass_kg, world_COM_xyz) pairs for rigidly retained loads.
    This is a quasi-static planning target, not evidence of physical retention.
    Empty loads preserve the original robot-only balance target.
    """
    support = np.asarray(support_xy, float).copy()
    mass = float(robot_mass_kg)
    if mass <= 0. or not np.isfinite(mass):
        raise ValueError('Robot mass must be finite and positive')
    target = support.copy()
    for load_mass, world_com in loads:
        load_mass = float(load_mass)
        if load_mass < 0. or not np.isfinite(load_mass):
            raise ValueError('Load mass must be finite and nonnegative')
        target += (load_mass/mass)*(support-np.asarray(world_com, float)[:2])
    return target


def _periods(env, seconds) -> int:
    return max(1, int(round(seconds/(CONTROL_STEPS*env.scene.dt_s))))


def kinematics(env) -> ArmKinematics:
    kin = getattr(env, '_arm_kinematics', None)
    if kin is None:
        kin = env._arm_kinematics = ArmKinematics()
    return kin


def measured_point(env, side, point_h, kin=None):
    """World position and rotation of ``point_h`` (hand frame) of the measured ``side`` hand."""
    kin = kin or kinematics(env)
    robot = env.robot
    kin.set(robot.obs['floating_base_pose'], dict(zip(robot.names, robot.obs['body_q'])))
    p, r = kin.hand_pose(side)
    return p + r @ np.asarray(point_h, float), r


def commanded_body(env) -> np.ndarray:
    """The 29 body joints (robot.names order): measured, with the streamed upper body where one is held."""
    robot = env.robot
    from humanoid_newton.env.robot import UPPER_BODY
    q29 = np.asarray(robot.obs['body_q'], float).copy()
    rows = robot.held_command().get('upper_body')
    if rows is not None:
        for name, value in zip(UPPER_BODY, rows[0]):
            q29[robot.names.index(name)] = value
    return q29


def _arm(names, side):
    return [n for n in names if n.startswith(f'{side}_') and ('shoulder' in n or 'elbow' in n or 'wrist' in n)]


def predicted_root(env, height=None):
    """The floating base at the end of a squat to ``height`` (level, on the measured heading and position)."""
    from scipy.spatial.transform import Rotation
    position, quat_wxyz = env.robot.pelvis_pose()
    yaw = Rotation.from_quat([*quat_wxyz[1:], quat_wxyz[0]]).as_euler('zyx')[0]
    level = Rotation.from_euler('z', yaw).as_quat()
    return np.r_[position[0], position[1], position[2] if height is None else height, level[3], level[:3]]


def move_hands(env, goals: dict, duration_s: float, *, points_h: dict, mode=None, height=None, waist=None,
               settle_s: float = 0., correct: bool = True, bias=None, rot_weight: float = .3,
               tolerance_m: float = .01, stop=None, natural: bool = True, axes_h=None,
               closed_loop: bool = False) -> dict:
    """Move ``points_h[side]`` of each hand in ``goals`` ({side: (position (3,), rotation 3x3)}, world) there in
    ``duration_s`` (smoothstep in joint space), then hold the goals ``settle_s`` closed loop. ``mode``/``height``:
    SONIC planner mode and, for the squat (4), the pelvis height at the end of the move (interpolated from the held
    one); ``waist`` ({joint: rad}) the waist at the end. ``bias`` ({side: (3,)}) continues a previous move's
    correction (added to the goals). ``stop(k)`` returning True ends the move early (e.g. contact).
    ``natural=False`` solves the goal from the arm as it is instead of the natural multi-start (a short straight move
    such as an approach: the same elbow, no swing through what the hand is next to). ``axes_h`` ({side: hand-frame
    unit vector}) constrains only that hand axis to its goal direction and leaves the turn about it free (a held edge:
    the hand may roll about it as a person's wrist does). ``closed_loop`` moves each point along the straight line
    to its goal with ``whole_body.arm_ik`` on the measured body every period (seeded with the command), for moves
    within one posture: SONIC's squat keeps sitting back while the arms move (5 cm during one approach), which a
    path fixed at the start misses. Returns the
    measured end errors, the bias, the natural solutions' wrist and elbow figures and the periods run."""
    robot = env.robot
    kin = kinematics(env)
    names = list(robot.names)
    held = robot.held_command()
    mode = held.get('mode', 0) if mode is None else int(mode)
    pelvis_z = float(robot.pelvis_pose()[0][2])
    h0 = held.get('height')
    h0 = pelvis_z if h0 is None or h0 < 0 else float(h0)
    h1 = h0 if height is None else float(height)
    q = commanded_body(env)
    waist_idx = [names.index(n) for n in WAIST]
    w0 = q[waist_idx].copy()
    w1 = w0.copy() if waist is None else np.array([waist.get(n, w0[i]) for i, n in enumerate(WAIST)])
    bias = {side: np.zeros(3) if bias is None or side not in bias else np.asarray(bias[side], float).copy()
            for side in goals}
    # goal joints on the body's end pose: as measured when the posture stays (planner mode, squat height and waist
    # unchanged; SONIC's squat sits the pelvis back of where a level prediction puts it, 5-6 cm at the shoulders),
    # else predicted
    same = (mode == held.get('mode', 0) and abs(h1 - h0) < .02 and np.allclose(w1, w0, atol=.02))
    if same:
        root = np.asarray(robot.obs['floating_base_pose'], float).copy()
        body_goal = np.asarray(robot.obs['body_q'], float).copy()
    else:
        root = predicted_root(env, h1 if mode == 4 else None)
        body_goal = q.copy()
        body_goal[waist_idx] = w1
    start_arm, goal_arm, figures_by_side = {}, {}, {}
    for side, (goal_p, goal_r) in goals.items():
        arm = _arm(names, side)
        start_arm[side] = np.array([q[names.index(n)] for n in arm])
        if closed_loop:  # solved along the way on the measured body
            continue
        axis_h = None if axes_h is None else axes_h.get(side)
        if natural:
            sol, ep, er, figures = natural_arm_ik(kin, root, body_goal, names, side, np.asarray(goal_p) + bias[side],
                                                  np.asarray(goal_r), point_h=points_h[side], axis_h=axis_h,
                                                  starts=NATURAL_STARTS)
        else:
            sol, ep, er = arm_ik(kin, root, body_goal, names, side, np.asarray(goal_p) + bias[side],
                                 np.asarray(goal_r), point_h=points_h[side], axis_h=axis_h, iterations=200)
            figures = dict(from_current=True)
            if ep > tolerance_m:
                sol = None
        if sol is None:
            sol, ep, er = arm_ik(kin, root, body_goal, names, side, np.asarray(goal_p) + bias[side],
                                 np.asarray(goal_r), point_h=points_h[side], axis_h=axis_h, iterations=200)
            figures = dict(unreached=True)
            env.notices.append(f'{side} hand goal not reached naturally from the predicted pose: best '
                               f'{ep*100:.1f} cm / {math.degrees(er):.0f} deg')
        goal_arm[side] = np.array([sol[n] for n in arm])
        figures_by_side[side] = dict(figures, position_residual_m=ep, rotation_residual_rad=er)
    moving = _periods(env, duration_s)
    total = moving + (_periods(env, settle_s) if settle_s else 0)
    start_point = {side: measured_point(env, side, points_h[side], kin) for side in goals}
    dt = CONTROL_STEPS*env.scene.dt_s
    previous = q.copy()
    k = 0
    for k in range(total):
        s = smooth(min(1., (k + 1)/moving))
        if k < moving and not closed_loop:  # joint-space path to the natural goal
            for side in goals:
                for n, value in zip(_arm(names, side), start_arm[side] + s*(goal_arm[side] - start_arm[side])):
                    q[names.index(n)] = value
        elif k < moving:  # straight line, solved on the measured body every period
            base = np.asarray(robot.obs['floating_base_pose'], float)
            body = np.asarray(robot.obs['body_q'], float).copy()
            body[waist_idx] = w0 + s*(w1 - w0)
            for side, (goal_p, goal_r) in goals.items():
                p0 = start_point[side][0]
                target = p0 + s*(np.asarray(goal_p) + bias[side] - p0)
                seed = body.copy()
                for n in _arm(names, side):
                    seed[names.index(n)] = q[names.index(n)]
                solution, _, _ = arm_ik(kin, base, seed, names, side, target, np.asarray(goal_r),
                                        point_h=points_h[side], rot_weight=rot_weight,
                                        axis_h=None if axes_h is None else axes_h.get(side), iterations=IK_ITERATIONS)
                for n, value in solution.items():
                    q[names.index(n)] = value
        else:  # closed-loop hold on the measured body
            base = np.asarray(robot.obs['floating_base_pose'], float)
            body = np.asarray(robot.obs['body_q'], float).copy()
            body[waist_idx] = w1
            for side, (goal_p, goal_r) in goals.items():
                if correct and (k - moving) % CORRECT_EVERY == 0:
                    measured, _ = measured_point(env, side, points_h[side], kin)
                    bias[side] = np.clip(bias[side] + CORRECT_GAIN*(np.asarray(goal_p) - measured),
                                         -BIAS_LIMIT_M, BIAS_LIMIT_M)
                seed = body.copy()
                for n in _arm(names, side):
                    seed[names.index(n)] = q[names.index(n)]
                solution, _, _ = arm_ik(kin, base, seed, names, side, np.asarray(goal_p) + bias[side],
                                        np.asarray(goal_r), point_h=points_h[side], rot_weight=rot_weight,
                                        axis_h=None if axes_h is None else axes_h.get(side),
                                        iterations=IK_ITERATIONS)
                for n, value in solution.items():
                    q[names.index(n)] = value
        q[waist_idx] = w0 + s*(w1 - w0)
        velocity = (q - previous)/dt
        previous = q.copy()
        robot.command(mode=mode, height=h0 + s*(h1 - h0) if mode == 4 else None, upper_body=q.copy(),
                      upper_body_velocity=velocity)
        env.control_period(1)
        if stop is not None and stop(k):
            break
    errors = {}
    for side, (goal_p, goal_r) in goals.items():
        measured, r = measured_point(env, side, points_h[side], kin)
        axis_h = None if axes_h is None else axes_h.get(side)
        if axis_h is None:
            turn = (Rotation.from_matrix(np.asarray(goal_r))*Rotation.from_matrix(r).inv()).as_rotvec()
            angle = float(np.linalg.norm(turn))
        else:
            a, b = r @ np.asarray(axis_h, float), np.asarray(goal_r) @ np.asarray(axis_h, float)
            angle = float(np.arccos(np.clip(a @ b/np.linalg.norm(a)/np.linalg.norm(b), -1., 1.)))
        errors[side] = dict(position_m=float(np.linalg.norm(np.asarray(goal_p) - measured)),
                            rotation_deg=math.degrees(angle))
    reached = all(e['position_m'] <= tolerance_m for e in errors.values())
    return dict(errors=errors, reached=reached, bias={side: b.tolist() for side, b in bias.items()}, periods=k + 1,
                natural=figures_by_side, measured_root=bool(same))


def hold_command(env, *, mode=None, height=None) -> None:
    """Keep the streamed upper body (the held objects' arm pose) and change only the planner mode/height."""
    robot = env.robot
    held = robot.held_command()
    rows = held.get('upper_body')
    robot.command(mode=held.get('mode', 0) if mode is None else mode,
                  height=height if height is not None else held.get('height'),
                  upper_body=None if rows is None else rows[0].copy(),
                  upper_body_velocity=None if rows is None else np.zeros_like(rows[0]))


# -- whole-body references with both hands (SONIC streamed motion) -----------------------------------------------------
# SONIC's stationary squat keeps the hips over the feet by sitting them back as the arms reach out (by 8-29 cm), which
# can put the pinch out of reach. A streamed whole-body reference
# chooses the crouch itself: feet planted, the COM over them, the hands on their goals, the knees kept off a plane.
MOTION_DT_S = .02
KEY_DT_S = .1


def tracked_hand_error(actual_p, actual_r, command_p, command_r, target_p, target_r, state, *, axis_h=None):
    """Track on command FK, with the measured tracking offset initialized at entry.

    Separates unlagged command kinematics from the low-passed measured
    response, extended to a full hand rotation. Optional
    ``axis_h`` retains only that hand axis, allowing rotation about it.
    """
    offset = np.asarray(actual_p)-np.asarray(command_p)
    rotation_offset = actual_r*command_r.inv()
    if not state:
        state.update(position_bias_m=offset.copy(), rotation_bias=rotation_offset)
    else:
        state['position_bias_m'] += .05*(offset-state['position_bias_m'])
        delta = rotation_offset*state['rotation_bias'].inv()
        state['rotation_bias'] = Rotation.from_rotvec(.05*delta.as_rotvec())*state['rotation_bias']
    from .whole_body import _rotation_error
    corrected_rotation = state['rotation_bias'].inv()*target_r
    return (np.asarray(target_p)-state['position_bias_m']-np.asarray(command_p),
            _rotation_error(corrected_rotation.as_matrix(),command_r.as_matrix(),axis_h))


def bounded_hand_step(jacobian, error, command, lower, upper, mobility, *, max_step=.015, damping=.03):
    """Solve coupled hand correction within command and per-tick joint bounds.

    Mobility and damping match weighted DLS when bounds are inactive. Enforcing
    bounds inside the solve lets the remaining joints compensate when another
    reaches its range, instead of clipping a coordinated motion afterwards.
    This proposes encoder inputs; native contact and anatomy remain separate.
    """
    from scipy.optimize import lsq_linear
    J,error,command = (np.asarray(v,float) for v in (jacobian,error,command))
    lower,upper,mobility = (np.broadcast_to(np.asarray(v,float),command.shape)
                            for v in (lower,upper,mobility))
    if np.any(mobility<=0.):
        raise ValueError('Hand-step mobility must be positive')
    lo,hi = np.maximum(lower-command,-max_step),np.minimum(upper-command,max_step)
    if np.any(lo>hi):
        raise ValueError('Hand command has no step within its supplied bounds')
    free = hi>lo
    step = lo.copy()
    if np.any(free):
        fixed = ~free
        rhs = error-J[:,fixed]@step[fixed]
        weighted = J[:,free]*mobility[free]
        system = np.vstack((weighted,damping*np.eye(int(free.sum()))))
        proposed = lsq_linear(system,np.r_[rhs,np.zeros(int(free.sum()))],
            bounds=(lo[free]/mobility[free],hi[free]/mobility[free]),method='bvls').x
        step[free] = mobility[free]*proposed
    return step


def guided_object_hands(object_p, object_r, target_p, target_r, hands, fraction, *, rotation_fraction=None):
    """Move a measured grasp by a fraction of the object's world-pose error.

    The caller confirms loaded enclosure before updating these targets. This
    transports the measured hand/object geometry, rather than assuming the
    initial grasp transform survived a loaded motion unchanged.
    Angular guidance can follow the planned orientation independently of the
    translation fraction; by default both fractions remain the same.
    """
    if not 0. <= fraction <= 1.:
        raise ValueError('Object guidance fraction must be in [0, 1]')
    rotation_fraction = fraction if rotation_fraction is None else rotation_fraction
    if not 0. <= rotation_fraction <= 1.:
        raise ValueError('Rotation guidance fraction must be in [0, 1]')
    delta_r = Rotation.from_rotvec(rotation_fraction*(target_r*object_r.inv()).as_rotvec())
    centre = np.asarray(object_p)+fraction*(np.asarray(target_p)-object_p)
    return {side:dict(p=centre+delta_r.apply(np.asarray(p)-object_p),
                      r=(delta_r*Rotation.from_matrix(r)).as_matrix())
            for side,(p,r) in hands.items()}


def collision_mesh_points(model, data, bodies, *, include_primitives=False):
    """Read registered collision meshes in their owning body frames after FK.

    Visual-only geoms are excluded. Mesh preprocessing and geom transforms are
    already represented by MuJoCo's compiled vertices and world geom frames,
    just as in hand_frames.hand_geometry. No collision model is rebuilt.
    Optional primitives use conservative bounds from the shared shape reader;
    the default remains mesh-only for existing callers.
    """
    import mujoco
    result = {}
    for body in bodies:
        index = model.body(body).id
        pieces = []
        for geom in np.flatnonzero(model.geom_bodyid == index):
            if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
                continue
            if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = model.geom_dataid[geom]
                start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                vertices = model.mesh_vert[start:start+count]
            elif include_primitives:
                import itertools
                from .reach import shape_box
                kinds = {mujoco.mjtGeom.mjGEOM_SPHERE:'sphere',mujoco.mjtGeom.mjGEOM_CAPSULE:'capsule',
                         mujoco.mjtGeom.mjGEOM_CYLINDER:'cylinder',mujoco.mjtGeom.mjGEOM_ELLIPSOID:'ellipsoid',
                         mujoco.mjtGeom.mjGEOM_BOX:'box'}
                bound = shape_box(kinds.get(model.geom_type[geom],''),model.geom_size[geom])
                if bound is None:
                    continue
                centre,half = bound
                vertices = centre+np.array(list(itertools.product(*zip(-half,half))))
            else:
                continue
            world = vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
            pieces.append((world-data.xpos[index]) @ data.xmat[index].reshape(3, 3))
        if pieces:
            result[body] = np.unique(np.vstack(pieces), axis=0)
    return result


def _plane_body_point(local, rotation, normal):
    """Select the most exposed body-frame mesh vertex for this world plane."""
    if local is None:
        return None
    points = np.asarray(local, float)
    if points.ndim == 1:
        return points
    return points[np.argmax(points @ rotation.inv().apply(normal))]


def solve_posture(ik, root, q, feet, *, pelvis_z, torso_pitch, hands, com_xy, heading, keep_out=(), iterations=150,
                  posture=None, hand_weight=20., pelvis_weight=4., joint_min=None, joint_max=None, torso_yaw=0.,
                  pelvis_yaw_weight=3., method='damped', torso_weight=1., avoid_boxes=(), project_axis_jacobian=False):
    """Weighted damped least squares over the floating base and the 29 body joints (whole_body.BODY_JOINTS order, as
    whole_body.WholeBodyIK.solve): ``feet`` {body: (position, Rotation)} held, the pelvis at ``pelvis_z`` and pitched
    forward by part of ``torso_pitch`` (the torso's world lean), the COM over ``com_xy``, each hand's point on its
    goal: ``hands`` {side: (position, Rotation, point_h, axis_h or None)} (``axis_h``: only that hand axis is turned
    onto the goal's, the roll about it free). ``keep_out``: (body, plane point, outward normal, clearance) half
    spaces the body's origin stays behind, or (body, body-frame point, plane point, normal, clearance) for a point
    of the body (e.g. the front of a knee's collision mesh). An Nx3 body-frame point cloud selects its most
    exposed vertex afresh at every iteration. ``torso_weight`` sets the world torso orientation
    residual weight (default 1, unchanged for existing callers). It does not change foot or COM support weights.
    ``joint_min`` / ``joint_max`` {joint: rad}: bounds inside the joints' own
    (reached at most one step per iteration from outside). Optional
    ``project_axis_jacobian`` removes the free axial turn from axis-only hand
    orientation rows as well as their errors; absent preserves the existing solve.
    ``avoid_boxes`` applies the same registered-collider signed-gap constraints
    as WholeBodyIK.solve; empty preserves the original solve.
    Returns root, q and the residuals."""
    import mujoco
    from scipy.optimize import lsq_linear
    from .whole_body import BODY_JOINTS, SQUAT_POSTURE, _rotation_error, _axis_rotation_jacobian
    if method == 'trf':
        from .posture_ik import solve_pose
        return solve_pose(ik,root,q,feet,pelvis_z=pelvis_z,
            torso_goal=Rotation.from_euler('ZY',[heading,torso_pitch]),
            pelvis_goal=Rotation.from_euler('ZY',[heading,.55*torso_pitch]),
            com_xy=np.asarray(com_xy),hands=hands,posture=posture or SQUAT_POSTURE,
            keep_out=keep_out,iterations=iterations,pelvis_weight=pelvis_weight,
            torso_weight=torso_weight,hand_weight=hand_weight,
            joint_min=joint_min,joint_max=joint_max,avoid_boxes=avoid_boxes)
    if method != 'damped':
        raise ValueError(f'Unknown posture IK method: {method}')
    posture = SQUAT_POSTURE if posture is None else posture
    root, q = np.array(root, float), np.array(q, float)
    # intrinsic: the lean about the robot's own lateral axis (an extrinsic 'zy' lean about the world y axis became a
    # 44 deg sideways roll at heading -90 deg)
    # torso_yaw: the torso turned that much off the heading (the pelvis keeps it): e.g. towards a hand the torso's
    # cameras must see
    torso_goal = Rotation.from_euler('ZY', [heading + torso_yaw, torso_pitch])
    post = np.array([posture.get(n, np.nan) for n in BODY_JOINTS])
    post_mask = ~np.isnan(post)
    post_w = np.where(['shoulder' in n or 'elbow' in n for n in np.array(BODY_JOINTS)[post_mask]], .05, .15)
    q_lo, q_hi = np.array(ik.lo, float).copy(), np.array(ik.hi, float).copy()
    for name, value in (joint_min or {}).items():
        q_lo[BODY_JOINTS.index(name)] = max(q_lo[BODY_JOINTS.index(name)], float(value))
    for name, value in (joint_max or {}).items():
        q_hi[BODY_JOINTS.index(name)] = min(q_hi[BODY_JOINTS.index(name)], float(value))
    clearance_fallbacks = 0
    for _ in range(iterations):
        ik.set(root, q)
        rows, errs, weights = [], [], []
        for body, (p_goal, r_goal) in feet.items():
            p, r = ik.pose(body)
            jp, jr = ik._jac(body)
            rows += [jp, jr]
            errs += [p_goal - p, (r_goal*r.inv()).as_rotvec()]
            weights += [60.]*6
        jp, jr = ik._jac('pelvis')
        p, r = ik.pose('pelvis')
        rows.append(jp[2:3]); errs.append([pelvis_z - p[2]]); weights.append(pelvis_weight)
        level = Rotation.from_euler('ZY', [heading, .55*torso_pitch])
        rows.append(r.inv().as_matrix() @ jr); errs.append(r.inv().apply((level*r.inv()).as_rotvec()))
        # pelvis_yaw_weight: how firmly the pelvis keeps the heading against a far hand goal (a far right-hand reach
        # turns the pelvis left to bring the shoulder forward, by 7-38 deg)
        weights += [3., 1.5, pelvis_yaw_weight]
        jc = np.zeros((3, ik.m.nv))
        mujoco.mj_jacSubtreeCom(ik.m, ik.d, jc, 1)
        rows.append(jc[:2, ik.dofs]); errs.append(com_xy - ik.com()[:2]); weights += [40., 40.]
        p, r = ik.pose('torso_link')
        _, jr = ik._jac('torso_link')
        rows.append(jr); errs.append((torso_goal*r.inv()).as_rotvec()); weights += [float(torso_weight)]*3
        for side, (p_goal, r_goal, point_h, axis_h) in hands.items():
            body = f'{side}_hand_base_link'
            p, r = ik.pose(body)
            jp, jr = ik._jac(body)
            lever = r.as_matrix() @ np.asarray(point_h, float)
            skew = np.array([[0., -lever[2], lever[1]], [lever[2], 0., -lever[0]], [-lever[1], lever[0], 0.]])
            angular = _axis_rotation_jacobian(r.as_matrix(),jr,axis_h) if project_axis_jacobian else jr
            rows += [jp - skew @ jr, angular]
            errs += [np.asarray(p_goal) - (p + lever), _rotation_error(r_goal.as_matrix(), r.as_matrix(), axis_h)]
            weights += [hand_weight]*3 + [.3*hand_weight]*3
        for item in keep_out:
            body, local, point, normal, clearance = item if len(item) == 5 else (item[0], None, *item[1:])
            p, r = ik.pose(body)
            jp, jr = ik._jac(body)
            local = _plane_body_point(local, r, normal)
            if local is not None:
                lever = r.as_matrix() @ np.asarray(local, float)
                p = p + lever
                jp = jp - np.array([[0., -lever[2], lever[1]], [lever[2], 0., -lever[0]],
                                    [-lever[1], lever[0], 0.]]) @ jr
            depth = float((p - np.asarray(point)) @ np.asarray(normal)) + clearance
            if depth > 0.:  # past the plane: pushed back along its normal
                rows.append((np.asarray(normal) @ jp)[None]); errs.append([-depth]); weights.append(30.)
        J = np.vstack(rows)
        e = np.concatenate([np.atleast_1d(x) for x in errs])
        W = np.asarray(weights)
        post_rows = np.zeros((int(post_mask.sum()), len(ik.dofs)))
        post_rows[np.arange(len(post_rows)), 6 + np.flatnonzero(post_mask)] = post_w
        A = np.vstack((J*W[:, None], .03*np.eye(len(ik.dofs)), post_rows))
        b = np.concatenate((W*e, np.zeros(len(ik.dofs)), post_w*.1*(post[post_mask] - q[post_mask])))
        step = np.full(len(ik.dofs), .1)
        lo = np.r_[-step[:6], np.minimum(np.maximum(-step[6:], q_lo - q), step[6:])]
        hi = np.r_[step[:6], np.maximum(np.minimum(step[6:], q_hi - q), -step[6:])]
        if avoid_boxes:
            from .collision import box_clearance_rows, clearance_step, integrate_clearance_step
            rows_c,errors_c,depths = box_clearance_rows(ik,avoid_boxes,include_clear=True)
            dq,fallback = clearance_step(A,b,lo,np.maximum(hi,lo+1e-9),rows_c,errors_c)
            clearance_fallbacks += int(fallback)
            root,q = integrate_clearance_step(ik,root,q,dq,avoid_boxes,depths)
            continue
        dq = lsq_linear(A, b, bounds=(lo, np.maximum(hi, lo + 1e-9)), method='bvls').x
        root[:3] += dq[:3]
        rq = Rotation.from_quat(root[[4, 5, 6, 3]])
        rq = Rotation.from_rotvec(rq.apply(dq[3:6]))*rq
        root[3:] = rq.as_quat()[[3, 0, 1, 2]]
        q = np.clip(q + dq[6:], ik.lo, ik.hi)
    ik.set(root, q)
    residual = dict(feet_m=max(float(np.linalg.norm(ik.pose(b)[0] - feet[b][0])) for b in feet),
                    com_m=float(np.linalg.norm(ik.com()[:2] - com_xy)))
    if avoid_boxes:
        residual['body_box_depth_m'] = box_clearance_rows(ik,avoid_boxes)[2]
        residual['clearance_fallbacks'] = clearance_fallbacks
    for side, (p_goal, _, point_h, _) in hands.items():
        p, r = ik.pose(f'{side}_hand_base_link')
        residual[f'{side}_hand_m'] = float(np.linalg.norm(np.asarray(p_goal) - (p + r.as_matrix() @ point_h)))
    for item in keep_out:
        body, local, point, normal, _ = item if len(item) == 5 else (item[0], None, *item[1:])
        p, r = ik.pose(body)
        local = _plane_body_point(local, r, normal)
        p = p if local is None else p + r.as_matrix() @ np.asarray(local, float)
        key = f'{body}_past_m'
        residual[key] = max(residual.get(key, -math.inf), float((p - np.asarray(point)) @ np.asarray(normal)))
    return root, q, residual


ARM_JOINTS = ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw')
LOCAL_STARTS, LOCAL_SPREAD_RAD = 8, .3
FOREARM_KEEP_RAD = 1.2
# An arm alone on the body's torso misses a goal at the edge of its reach by the body solve's own residual (6-10 mm);
# within these it is kept (the caller's closed loop takes out the rest) instead of the body solve's contorted arm.
ARM_TOL_M, ARM_TOL_RAD = .015, .06
# A hand reaching forward has the upper arm forward or by the side: the naturalness cost does not see the shoulder,
# and the search once reached forward with the upper arm swung back (shoulder pitch +1.8 rad); the robot lost its
# balance.
SHOULDER_PITCH_MAX_RAD = .5
ELBOW_LOW = True
MIRROR = dict(shoulder_pitch=1., shoulder_roll=-1., shoulder_yaw=-1., elbow=1., wrist_roll=-1., wrist_pitch=1.,
              wrist_yaw=-1.)  # the sagittal mirror: rotations about the lateral axis keep their sign


def _arm_names(side):
    return [f'{side}_{j}_joint' for j in ARM_JOINTS]


def natural_arms(kin, ik, root, q, hands, *, starts=NATURAL_STARTS, prev=None, search=True, keep_forearm=False,
                 steady=False, keep_from=None,joint_min=None,joint_max=None):
    """The goal hands' arms (BODY_JOINTS ``q``) on the base and torso of (root, q), by whole_body.natural_arm_ik
    (wrists near neutral, the elbow off the ribs) from seeds, the most natural kept. Seeds: from ``prev``'s arm
    (BODY_JOINTS q of the previous key), with its wrist bends neutral and small turns of it (from the previous arm
    alone the free turn about a held edge drifted into a 73 deg wrist flexion); with ``search``
    also ``starts`` anywhere in the arm's range, and for two hands the other arm from the sagittal mirror of each
    one's best, the pair of least summed cost kept (independent searches gave mirror-image goals a 0.6 and a 1.6 cost
    arm). ``keep_forearm``: only solutions with the forearm within FOREARM_KEEP_RAD of its turn in ``keep_from`` (or
    ``prev``): a held object (farther, the hand spun round its held edge, 3.4 rad in 0.5 s; kept per key only, the
    forearms drifted 1.5 rad through the laying's keys). A side with no solution keeps its arm, or
    takes the plain solve on from ``prev``. ``steady``: from ``prev``'s arm only (a small correction). Returns q and
    the figures per side."""
    from .whole_body import BODY_JOINTS
    q = np.array(q, float)
    names = list(BODY_JOINTS)
    rng = np.random.default_rng(0)
    sides = [side for side in SIDES if side in hands]

    def solve(side, seed):
        p_goal, r_goal, point_h, axis_h = hands[side]
        sol, ep, er, natural = natural_arm_ik(kin, root, seed, names, side, np.asarray(p_goal, float),
                                              r_goal.as_matrix(), point_h=point_h, axis_h=axis_h, starts=1,
                                              position_tol_m=ARM_TOL_M, rotation_tol_rad=ARM_TOL_RAD,
                                              joint_min=joint_min,joint_max=joint_max)
        return sol, dict(natural, position_m=ep, rotation_rad=er, found=sol is not None)

    def elbow_low(side, sol):
        """The elbow below its shoulder (world): a person's reach (the search also returned the left arm raised
        overhead, shoulder pitch -3.1 rad, elbow folded, and the robot fell)."""
        if not ELBOW_LOW:
            return True
        kin.set(root, {**dict(zip(names, q)), **sol})
        low = kin.body_pose(f'{side}_elbow_link')[0][2] < kin.body_pose(f'{side}_shoulder_pitch_link')[0][2]
        kin.set(root, dict(zip(names, q)))
        return low

    def best_of(side, seeds):
        roll = names.index(f'{side}_wrist_roll_joint')
        kept = prev if keep_from is None else keep_from
        best = None
        for seed in seeds:
            sol, fig = solve(side, seed)
            if sol is None or keep_forearm and kept is not None and \
                    abs(sol[f'{side}_wrist_roll_joint'] - kept[roll]) > FOREARM_KEEP_RAD:
                continue
            if sol[f'{side}_shoulder_pitch_joint'] > SHOULDER_PITCH_MAX_RAD or not elbow_low(side, sol):
                continue
            if best is None or fig['cost'] < best[1]['cost']:
                best = sol, fig
        return best

    def seeds_for(side):
        arm = [names.index(n) for n in _arm_names(side)]
        lo = np.array([kin.model.joint(n).range[0] for n in _arm_names(side)])
        hi = np.array([kin.model.joint(n).range[1] for n in _arm_names(side)])
        for i,name in enumerate(_arm_names(side)):
            lo[i] = max(lo[i],(joint_min or {}).get(name,lo[i]))
            hi[i] = min(hi[i],(joint_max or {}).get(name,hi[i]))
        base = q.copy()
        if prev is not None:
            base[arm] = prev[arm]
        seeds = [base.copy()]
        if steady:
            return seeds
        if prev is not None:
            neutral = base.copy()
            neutral[arm[5:]] = 0.
            seeds.append(neutral)
            for _ in range(LOCAL_STARTS):
                seed = neutral.copy()
                seed[arm[:5]] += rng.normal(0., LOCAL_SPREAD_RAD, 5)
                seeds.append(seed)
        if search:
            for _ in range(starts):
                seed = base.copy()
                seed[arm] = lo + rng.random(7)*(hi - lo)
                if keep_forearm and prev is not None:
                    seed[arm[4]] = prev[arm[4]]
                seed[arm[5:]] *= .3
                seeds.append(seed)
        return seeds

    def mirrored(sol, other):
        seed = q.copy()
        source = 'left' if other == 'right' else 'right'
        for j, name in zip(ARM_JOINTS, _arm_names(source)):
            seed[names.index(f'{other}_{j}_joint')] = MIRROR[j]*sol[name]
        return seed
    chosen = {side: best_of(side, seeds_for(side)) for side in sides}
    if search and len(sides) == 2 and all(chosen.values()):
        pairs = [(chosen['left'][1]['cost'] + chosen['right'][1]['cost'], dict(chosen))]
        for first in sides:
            other = sides[1 - sides.index(first)]
            mate = best_of(other, [mirrored(chosen[first][0], other)])
            if mate is not None:
                pairs.append((chosen[first][1]['cost'] + mate[1]['cost'], {first: chosen[first], other: mate}))
        chosen = min(pairs, key=lambda pair: pair[0])[1]
    figures = {}
    for side in sides:
        if chosen[side] is None and prev is not None:
            seed = q.copy()
            arm = [names.index(n) for n in _arm_names(side)]
            seed[arm] = prev[arm]
            sol, fig = solve(side, seed)
            chosen[side] = (sol, dict(fig, fallback=True)) if sol is not None else None
        if chosen[side] is None:
            figures[side] = dict(found=False)
            continue
        sol, fig = chosen[side]
        for name, value in sol.items():
            q[names.index(name)] = value
        figures[side] = fig
    ik.set(root, q)
    return q, figures


def build_reference(ik, root0, q0, keys, *, feet=None, com_xy=None, heading=None, keep_out=(), iterations=150,
                    kin=None):
    """A 50 Hz root/body reference (BODY_JOINTS order) from the pose (root0, q0) through key poses ``keys``: each
    (duration_s, phase, goal dict(pelvis_z, torso_pitch, hands[, posture, joint_min, joint_max, through, natural,
    body, pelvis_weight])) is solved
    from the previous one and reached along a smoothstep in that time. With ``kin`` (an ArmKinematics of the same
    model) the arms are re-solved on each key's body (natural_arms): searched on a key with ``natural``, else solved
    on from the previous key's arms (``steady``: from those only); ``keep_forearm`` (a held object) keeps the
    forearms' turn near q0's. ``body`` (root, q): the key's body given instead of solved (its arms are
    solved as above). A key with ``through`` is passed without stopping: it and the keys
    after it up to the next one without ``through`` share one smoothstep over their summed time, piecewise linear in
    the joints between them (an arc through waypoints). Feet stay where they are in (root0, q0); the COM over their
    middle unless ``com_xy``. Returns roots (N, 7 xyz wxyz), bodies (N, 29), phases (N), the key poses' residuals."""
    from .whole_body import FEET
    ik.set(root0, q0)
    feet = feet or {name: ik.pose(name) for name in FEET}
    com_xy = np.mean([p[:2] for p, _ in feet.values()], axis=0) if com_xy is None else np.asarray(com_xy, float)
    if heading is None:
        heading = Rotation.from_quat(np.asarray(root0)[[4, 5, 6, 3]]).as_euler('zyx')[0]
    roots, bodies, phases, residuals = [np.asarray(root0, float)], [np.asarray(q0, float)], [keys[0][1]], []
    from .whole_body import BODY_JOINTS, SQUAT_POSTURE
    root, q = np.asarray(root0, float), np.asarray(q0, float)
    group = [(0., root, q, keys[0][1])]  # (time, root, q, phase) of the poses one smoothstep passes through
    arm_rest = {}  # the last arm solution: the rest posture of the arms' free directions from there on
    for duration, phase, goal in keys:
        posture = dict(SQUAT_POSTURE if goal.get('posture') is None else goal['posture'], **arm_rest)
        prev = q
        if goal.get('body') is not None:
            # a given body (root, q; the arms of the goal hands solved below): e.g. back to a measured stance
            arms = [BODY_JOINTS.index(n) for side in goal['hands'] for n in _arm_names(side)]
            root, body = np.array(goal['body'][0], float), np.array(goal['body'][1], float)
            body[arms] = q[arms]
            q = body
            ik.set(root, q)
            residual = dict(feet_m=max(float(np.linalg.norm(ik.pose(b)[0] - feet[b][0])) for b in feet),
                            com_m=float(np.linalg.norm(ik.com()[:2] - com_xy)))
        else:
            root, q, residual = solve_posture(ik, root, q, feet, pelvis_z=goal['pelvis_z'],
                                              torso_pitch=goal['torso_pitch'], hands=goal['hands'], com_xy=com_xy,
                                              heading=heading, keep_out=keep_out, iterations=iterations,
                                              posture=posture, joint_min=goal.get('joint_min'),
                                              joint_max=goal.get('joint_max'), torso_yaw=goal.get('torso_yaw', 0.),
                                              pelvis_yaw_weight=goal.get('pelvis_yaw_weight', 3.),
                                              pelvis_weight=goal.get('pelvis_weight', 4.))
        if kin is not None and goal['hands']:
            # the arms on that body: searched (natural keys) or solved on from the previous key's arms; the body's
            # own arms drifted to a contorted local solution (shoulder yaw -2.6 rad, both wrists at their limits)
            q, figures = natural_arms(kin, ik, root, q, goal['hands'], prev=prev, search=bool(goal.get('natural')),
                                      keep_forearm=bool(goal.get('keep_forearm')), steady=bool(goal.get('steady')),
                                      keep_from=np.asarray(q0, float),
                                      joint_min=goal.get('arm_min'), joint_max=goal.get('arm_max'))
            arm_rest = {n: float(q[BODY_JOINTS.index(n)]) for side in goal['hands'] for n in _arm_names(side)}
            residual = dict(residual, arms=figures)
        residuals.append(dict(residual, phase=phase))
        group.append((group[-1][0] + duration, root, q, phase))
        if goal.get('through'):
            continue
        times = np.array([g[0] for g in group])
        count = max(1, int(round(times[-1]/MOTION_DT_S)))
        for i in range(1, count + 1):
            t = smooth(i/count)*times[-1]
            k = min(int(np.searchsorted(times, t, side='right')), len(group) - 1)
            (t_a, root_a, q_a, _), (t_b, root_b, q_b, phase_b) = group[k - 1], group[k]
            s = (t - t_a)/max(t_b - t_a, 1e-9)
            r = (1. - s)*root_a + s*root_b
            quat = (1. - s)*root_a[3:] + s*root_b[3:]
            r[3:] = quat/np.linalg.norm(quat)
            roots.append(r)
            bodies.append((1. - s)*q_a + s*q_b)
            phases.append(phase_b)
        group = [(0., root, q, phase)]
    if len(group) > 1:
        raise ValueError('the last key of a reference cannot be passed through')
    return np.asarray(roots), np.asarray(bodies), phases, residuals


def play_reference(env, roots, bodies_ik, phases, *, names_ik, stop=None, upper_body_transform=None) -> int:
    """Stream a reference (bodies in ``names_ik`` order) through SONIC until its last frame plays; the stage follows
    the reference's phases. The last frame is held afterwards (RobotManager.stream_motion). ``stop(frame)`` true ends
    it early: the frame playing then is held. Returns the last frame played.

    The upper body (waist and arms) also goes out every period as the planner's upper-body command, the reference's
    next frame, for compatibility with older binaries. The current local delivery clears
    that override in streamed mode, so dynamic corrections must also replace future streamed arm rows. This
    routine already includes its planned arms in the stream. Clearing it
    instead (planner periods without it before the stream) swung the arms to SONIC's own pose for 40 ms: hands down
    15-17 cm at 3 m/s and the held cushion dropped 19 cm.
    Optional ``upper_body_transform(frame, reference, velocity)`` returns the
    SONIC upper-body position/velocity inputs for that frame. Arrays are copies
    in robot joint order; the nominal whole-body stream remains unchanged.
    Default None preserves the existing delivery; no motor override is added."""
    robot = env.robot
    names = list(robot.names)
    order = [list(names_ik).index(n) for n in names]
    bodies = np.asarray(bodies_ik)[:, order]
    last = len(phases) - 1
    source_frames=np.arange(len(phases))

    def upper(frame):
        k = min(frame + 1, last)
        reference=bodies[k].copy()
        velocity=(bodies[min(k + 1, last)] - bodies[k])/MOTION_DT_S
        if upper_body_transform is not None:
            reference,velocity=upper_body_transform(int(source_frames[k]),reference,velocity)
        robot.command(mode=0, upper_body=reference,upper_body_velocity=velocity)
        robot.send_command_now()
    robot.stream_motion(roots, bodies)
    upper(0)
    while True:
        env.control_period(1)
        frame = robot.motion_frame()
        env.stage = phases[min(frame, last)]
        if frame >= last:
            upper(last)
            return last
        if stop is not None and stop(frame):  # held twice: the held frame's reference velocity is zero
            robot.extend_motion(roots[[frame, frame]], bodies[[frame, frame]], from_frame=frame + 1)
            bodies = np.concatenate((bodies[:frame + 1], bodies[[frame, frame]]))
            source_frames=np.r_[source_frames[:frame+1],np.repeat(source_frames[frame],2)]
            last = frame + 2
            upper(last)
            return frame
        upper(frame)
