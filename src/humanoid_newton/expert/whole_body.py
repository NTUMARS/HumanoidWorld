"""Whole-body kinematic references for SONIC's streamed motion (RobotManager.stream_motion): the weighted
damped least-squares IK of the G1 over the floating base and the 29 body joints, and the pedal press.

The references are kinematic only: balance, contacts and the lid are judged in physics.
"""
import mujoco
import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation, Slerp

BODY_JOINTS = [
    'left_hip_pitch_joint', 'left_hip_roll_joint', 'left_hip_yaw_joint', 'left_knee_joint',
    'left_ankle_pitch_joint', 'left_ankle_roll_joint',
    'right_hip_pitch_joint', 'right_hip_roll_joint', 'right_hip_yaw_joint', 'right_knee_joint',
    'right_ankle_pitch_joint', 'right_ankle_roll_joint',
    'waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint',
    'left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'left_shoulder_yaw_joint', 'left_elbow_joint',
    'left_wrist_roll_joint', 'left_wrist_pitch_joint', 'left_wrist_yaw_joint',
    'right_shoulder_pitch_joint', 'right_shoulder_roll_joint', 'right_shoulder_yaw_joint', 'right_elbow_joint',
    'right_wrist_roll_joint', 'right_wrist_pitch_joint', 'right_wrist_yaw_joint']
FEET = ('left_ankle_roll_link', 'right_ankle_roll_link')

SQUAT_POSTURE = dict(left_hip_roll_joint=.12, right_hip_roll_joint=-.12,
                     left_hip_yaw_joint=-.05, right_hip_yaw_joint=.05,
                     left_shoulder_pitch_joint=-.6, right_shoulder_pitch_joint=-.3,
                     left_shoulder_roll_joint=.35, right_shoulder_roll_joint=-.15,
                     left_elbow_joint=.9, right_elbow_joint=.9,
                     waist_yaw_joint=0., waist_roll_joint=0., waist_pitch_joint=.25)


class WholeBodyIK:
    def __init__(self, mjcf):
        self.path = mjcf
        self.m = mujoco.MjModel.from_xml_path(str(mjcf))
        self.d = mujoco.MjData(self.m)
        self.qadr = np.array([self.m.joint(n).qposadr[0] for n in BODY_JOINTS])
        self.dofs = np.r_[np.arange(6), [self.m.joint(n).dofadr[0] for n in BODY_JOINTS]]
        self.lo = np.array([self.m.joint(n).range[0] for n in BODY_JOINTS])
        self.hi = np.array([self.m.joint(n).range[1] for n in BODY_JOINTS])

    def set(self, root, q):
        """root: xyz + wxyz (MuJoCo free joint), q: 29 body joints in BODY_JOINTS order."""
        self.d.qpos[:7] = root
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def pose(self, body):
        i = self.m.body(body).id
        return self.d.xpos[i].copy(), Rotation.from_matrix(self.d.xmat[i].reshape(3, 3))

    def com(self):
        return self.d.subtree_com[1].copy()

    def _jac(self, body):
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        mujoco.mj_jacBody(self.m, self.d, jp, jr, self.m.body(body).id)
        return jp[:, self.dofs], jr[:, self.dofs]

    def solve(self, root, q, feet, pelvis_z, torso_pitch, hand=None, posture=SQUAT_POSTURE,
              iterations=200, com_xy=None, pelvis_weight=4., fixed=None, pelvis_share=.55, pelvis_pitch_weight=1.5,
              heading=None, torso_weight=1., pelvis_roll_weight=3., pelvis_yaw_weight=3., torso_yaw_offset=0.,
              torso_rotation_goal=None, pelvis_rotation=None, avoid_boxes=()):
        """feet: {body: (pos, Rotation)}; torso_pitch: world forward lean of torso_link (rad);
        hand: optional (pos, Rotation) for right_hand_base_link; heading: world yaw goal of pelvis and torso
        (rad; default: the yaw of `root`, which lets chained solves drift); torso_weight: weight of the torso_link
        orientation goal (the COM goal has 40), raise it to keep the torso upright.
        torso_rotation_goal: optional scipy Rotation in world coordinates; overrides the legacy world-axis
        Euler torso goal while preserving the separate pelvis heading objective. Returns root, q, residuals."""
        root, q = np.array(root, float), np.array(q, float)
        frozen = np.zeros(len(BODY_JOINTS), bool)
        for n, v in (fixed or {}).items():  # scheduled joints: set, then excluded from the solve
            q[BODY_JOINTS.index(n)] = v
            frozen[BODY_JOINTS.index(n)] = True
        if heading is None:
            heading = Rotation.from_quat(root[[4, 5, 6, 3]]).as_euler('zyx')[0]
        torso_goal = (Rotation.from_euler('zy', [heading + torso_yaw_offset, torso_pitch])
                      if torso_rotation_goal is None else torso_rotation_goal)
        post = np.array([posture.get(n, np.nan) for n in BODY_JOINTS])
        post_mask = ~np.isnan(post)
        if com_xy is None:
            com_xy = np.mean([p[:2] for p, _ in feet.values()], axis=0)
        clearance_fallbacks = 0
        for _ in range(iterations):
            self.set(root, q)
            rows, errs, weights = [], [], []
            for body, (p_goal, r_goal) in feet.items():
                p, r = self.pose(body)
                jp, jr = self._jac(body)
                rows += [jp, jr]
                errs += [p_goal - p, (r_goal*r.inv()).as_rotvec()]
                weights += [60.]*6
            jp, jr = self._jac('pelvis')
            p, r = self.pose('pelvis')
            rows.append(jp[2:3]); errs.append([pelvis_z - p[2]]); weights.append(pelvis_weight)
            # Pelvis level sideways, on heading, and pitched forward by part of the torso lean; the
            # waist flexes forward for the rest (a free pelvis pitch hinged the hips onto their limit
            # while the waist bent backward).
            level = (Rotation.from_euler('zy', [heading, pelvis_share*torso_pitch])
                     if pelvis_rotation is None else pelvis_rotation)
            e_rot = r.inv().apply((level*r.inv()).as_rotvec())  # pelvis frame: roll (x), pitch (y), yaw (z)
            rows.append(r.inv().as_matrix() @ jr); errs.append(e_rot); weights += [pelvis_roll_weight, pelvis_pitch_weight, pelvis_yaw_weight]  # pitch is a soft preference
            jc = np.zeros((3, self.m.nv))
            mujoco.mj_jacSubtreeCom(self.m, self.d, jc, 1)
            rows.append(jc[:2, self.dofs]); errs.append(com_xy - self.com()[:2]); weights += [40., 40.]
            p, r = self.pose('torso_link')
            _, jr = self._jac('torso_link')
            rows.append(jr); errs.append((torso_goal*r.inv()).as_rotvec()); weights += [torso_weight]*3
            if hand is not None:
                p, r = self.pose('right_hand_base_link')
                jp, jr = self._jac('right_hand_base_link')
                rows += [jp, jr]
                errs += [hand[0] - p, (hand[1]*r.inv()).as_rotvec()]
                weights += [20.]*6
            if avoid_boxes:
                from .collision import box_clearance_rows
                collision_rows, collision_errors, depths = box_clearance_rows(
                    self,avoid_boxes,include_clear=True)
            J = np.vstack(rows)
            e = np.concatenate([np.atleast_1d(x) for x in errs])
            W = np.asarray(weights)
            # Bounded least squares: joint limits are step bounds, not a post-hoc clip,
            # so a limited joint cannot silently drag the feet off their pose.
            post_rows = np.zeros((int(post_mask.sum()), len(self.dofs)))
            # Arms hold their relaxed posture firmly so the COM task balances with hips and legs,
            # not by swinging the arms out; the right-hand task still overrides the right arm.
            post_w = np.where(['shoulder' in n or 'elbow' in n for n in np.array(BODY_JOINTS)[post_mask]], .6, .15)
            post_rows[np.arange(len(post_rows)), 6 + np.flatnonzero(post_mask)] = post_w
            A = np.vstack((J*W[:, None], .03*np.eye(len(self.dofs)), post_rows))
            b = np.concatenate((W*e, np.zeros(len(self.dofs)), post_w*.1*(post[post_mask] - q[post_mask])))
            step = np.full(len(self.dofs), .1)
            lo = np.r_[-step[:6], np.maximum(-step[6:], self.lo - q)]
            hi = np.r_[step[:6], np.minimum(step[6:], self.hi - q)]
            lo[6:][frozen], hi[6:][frozen] = 0., 0.
            hi = np.maximum(hi,lo+1e-9)
            if avoid_boxes:
                from .collision import clearance_step, integrate_clearance_step
                dq,fallback = clearance_step(A,b,lo,hi,collision_rows,collision_errors)
                clearance_fallbacks += int(fallback)
                root,q = integrate_clearance_step(self,root,q,dq,avoid_boxes,depths)
            else:
                dq = lsq_linear(A,b,bounds=(lo,hi),method='bvls').x
                root[:3] += dq[:3]
                rq = Rotation.from_quat(root[[4,5,6,3]])
                rq = Rotation.from_rotvec(rq.apply(dq[3:6]))*rq
                root[3:] = rq.as_quat()[[3,0,1,2]]
                q = np.clip(q+dq[6:],self.lo,self.hi)
        self.set(root, q)
        res = dict(feet_m=max(float(np.linalg.norm(self.pose(b)[0] - feet[b][0])) for b in feet),
                   pelvis_z_m=float(self.pose('pelvis')[0][2] - pelvis_z),
                   com_xy_m=float(np.linalg.norm(self.com()[:2] - com_xy)))
        if hand is not None:
            res['hand_m'] = float(np.linalg.norm(self.pose('right_hand_base_link')[0] - hand[0]))
            res['hand_rad'] = float(np.linalg.norm((hand[1]*self.pose('right_hand_base_link')[1].inv()).as_rotvec()))
        if avoid_boxes:
            from .collision import box_clearance_rows
            res['body_box_depth_m'] = box_clearance_rows(self,avoid_boxes)[2]
            res['clearance_fallbacks'] = clearance_fallbacks
        return root, q, res


def smooth(s):
    return s*s*(3 - 2*s)


def interpolate_reference(root_a, root_b, q_a, q_b, count):
    for i in range(1, count + 1):
        s = i / count
        root = (1. - s) * root_a + s * root_b
        quat = (1. - s) * root_a[3:] + s * root_b[3:]
        root[3:] = quat / np.linalg.norm(quat)
        yield root, (1. - s) * q_a + s * q_b


# The heel-toe forward step onto the pedal (as the teleoperated real G1 steps).
STEP = dict(shift_s=.5, swing_up_s=.35, swing_over_s=.35, hover_s=0., touch_s=.3, weight_forward_s=.7, shift_fraction=.6,
            press_com_fraction=.45, swing_height_m=.1, over_clearance_m=.05, touch_pitch_deg=-25., press_pitch_deg=-17.,
            heel_ground_penetration_m=.01, press_pelvis_drop_m=.03, torso_weight=30., press_torso_pitch_deg=0.,
            arm_shoulder_pitch_rad=.2, arm_elbow_rad=1.4, press_heel_lift_m=0.,swing_pitch_deg=-10.)
# The validated press (18 of 21 runs opened the lid): --ankle-shift -0.18 and these STEP overrides. Measured pelvis
# window at the stream start in which it opened the lid: x -4.745..-4.705, y -1.666..-1.588, yaw 179-189 deg.
APPROVED_ANKLE_SHIFT_M = -.18
APPROVED_STEP = dict(swing_height_m=.14, over_clearance_m=.10, touch_pitch_deg=-15., press_pitch_deg=-3.,
                     press_heel_lift_m=.025, press_com_fraction=.7, weight_forward_s=1., press_pelvis_drop_m=.04)
# press_heel_lift_m raises the heel in the pressed pose so the weight goes through the ball of the foot. With the heel
# on the floor the EKO pedal (4.5 cm plate) stayed at 2-5 deg through the hold and went to 20 deg only when the heel
# lifted on the push-off.
# Arms: from the standing pose (forearms forward, hands 0.38 m in front of the pelvis at 0.62-0.74 m) the right hand
# hung over the lid front and held the lid shut while the robot leaned in (lid at 0 deg
# while the hand was there, 35 deg as soon as it left). During shift and swing_up both arms lower to hang at the
# sides (hands 0.10 m in front of the pelvis, lowest at 0.49 m, below the 0.617 m lid top); the return reverses it.


def step_reference(ik, q_stand, root_stand, body_names, *, ankle_x, hold_s, recover_s=1.5, held_arms=(),
                   land_yaw=None, land_left_m=0., land_y=None, on_key=None, hold_waist=False, foot='right',
                   hold_body_orientation=False, balance_arms=(), balance_arm_excursion_rad=1., pelvis_height_m=None,
                   knee_min_rad=None, pelvis_z_weight=60., press_knee_max_rad=None, pelvis_turn_weight=None,
                   torso_heading_offset_rad=0., iterations=35, return_speed=1., avoid_boxes=(),
                   pose_method='damped', body_heading=None, use_support_polygon=False,
                   align_pelvis_with_support=False, **step):
    """50 Hz root/body reference of a forward step onto the pedal and back (key poses solved at 10 Hz).

    The yaw goal is held at the stance heading; the left foot stays planted; arms lower to hang at the sides, except
    the `held_arms` sides ('left', 'right'), which keep their standing pose (a hand carrying an object).
    Landing (defaults: the validated press): `land_yaw` (world rad) turns the right foot to that yaw during the swing
    instead of keeping its standing yaw; `land_y` (world m) replaces the standing foot's y as the heel line;
    `land_left_m` moves the heel line to the robot's left of it. `on_key()` runs after each key pose (a caller in
    lockstep keeps the controller's state lease alive during the solve). `hold_waist` keeps the waist joints at
    their standing values (with both arms held: the whole upper body stays as it stands). `foot` 'left' mirrors the
    press: the left foot steps onto the pedal and the right one stays planted; the default
    'right' is the validated press. `knee_min_rad` keeps both knees bent at least that much in
    the solve (None: the joint limit; with the standing pelvis height the IK otherwise locks the planted knee at its
    -0.09 rad limit and flips between pressed poses), `pelvis_z_weight` weighs the pelvis height goal.
    `press_knee_max_rad` caps the pressing knee in the touch and the weight shift (None: the joint limit): from some
    starts the shift bent it to 1.0 rad with the knee 7-14 cm into the bin's front wall.
    `pelvis_turn_weight` weighs the pelvis roll and yaw goals (None: the solver's 3): from some starts the swing's key
    poses rolled the pelvis up to 40 deg and turned it 30-76 deg off the heading to reach the raised foot goal.
    `torso_heading_offset_rad` turns the torso's yaw goal from the heading by that much
    (a waist held turned, `hold_waist`, e.g. towards the bin before the press). `iterations`: solver
    iterations per key pose. The solve is local and its branch depends on it: from one stance 35 left the foot
    8.9 cm off its goal and 100 reached it to 1.4 cm, from another the reverse. `return_speed`
    plays the step back that many times faster than the step (every that-many-th row in reverse; default 1), and
    `recover_s` is the standing at the end. ``balance_arms`` optionally frees the empty arms' shoulders/elbows
    for support balance within ``balance_arm_excursion_rad`` of their initial pose; their wrists remain scheduled.
    A side in ``held_arms`` cannot be freed. Empty defaults preserve existing holding/arm-swing behavior. ``pelvis_height_m``
    optionally maintains a commanded height across sequential steps, interpolating from the measured starting
    height during the weight shift; None preserves the measured-height behavior."""
    balance_arms = tuple(balance_arms)
    if any(side not in ('left','right') for side in balance_arms):
        raise ValueError('balance_arms contains an unknown side')
    if set(balance_arms) & set(held_arms):
        raise ValueError('An arm holding an object cannot be freed for balance')
    if not np.isfinite(balance_arm_excursion_rad) or balance_arm_excursion_rad <= 0.:
        raise ValueError('balance_arm_excursion_rad must be finite and positive')
    s = STEP | step
    to_ik = [body_names.index(name) for name in BODY_JOINTS]
    root, qi = root_stand.copy(), q_stand[to_ik].copy()
    ik.set(root, qi)
    body_rotations = (dict(torso_rotation=ik.pose('torso_link')[1],
                           pelvis_rotation=ik.pose('pelvis')[1]) if hold_body_orientation else {})
    feet0 = {name: ik.pose(name) for name in FEET}
    if use_support_polygon:
        if pose_method != 'trf':
            raise ValueError('Support-region stepping requires the nonlinear pose solver')
        from scipy.spatial import ConvexHull
        from .posture_ik import foot_support_region
        support = {name:pose for name,pose in feet0.items() if name != f'{foot}_ankle_roll_link'}
        support_vertices = foot_support_region(ik,support,vertices=True)
        initial_vertices = foot_support_region(ik,feet0,vertices=True)
    left, right = (feet0[name][0].copy() for name in FEET)
    if foot not in ('left', 'right'):
        raise ValueError(f'foot must be left or right: {foot}')
    swing_name = f'{foot}_ankle_roll_link'
    stand, swing = (left, right) if foot == 'right' else (right, left)  # planted foot, pressing foot
    rot_stand = feet0[swing_name][1]
    com0 = ik.com()[:2].copy()
    heading = (Rotation.from_quat(root_stand[[4,5,6,3]]).as_euler('zyx')[0]
               if body_heading is None else float(body_heading))
    initial_heading = Rotation.from_quat(root_stand[[4,5,6,3]]).as_euler('zyx')[0]
    support_name = 'left_ankle_roll_link' if foot=='right' else 'right_ankle_roll_link'
    support_heading = feet0[support_name][1].as_euler('zyx')[0]
    def yaw_between(a,b,u):
        return a+u*((b-a+np.pi)%(2*np.pi)-np.pi)
    # landing orientation: the standing one, or turned about z to land_yaw (roll and pitch relative to its yaw kept)
    rot0 = rot_stand if land_yaw is None else (Rotation.from_euler('z', land_yaw)
                                              * Rotation.from_euler('z', rot_stand.as_euler('zyx')[0]).inv()*rot_stand)
    swing_turn = s.get('swing_up_turn_fraction',.5)
    turn = {'shift': (0., 0.), 'swing_up': (0., swing_turn),
            'swing_over': (swing_turn, 1.)}  # share of the turn at phase start/end
    fixed_arms = {name: q_stand[body_names.index(name)] for name in BODY_JOINTS
                  if any(part in name for part in ('shoulder', 'elbow', 'wrist'))}
    arms_down = dict(fixed_arms, **{f'{side}_{joint}_joint': s[f'arm_{joint}_rad'] for side in ('left', 'right')
                                    if side not in held_arms for joint in ('shoulder_pitch', 'elbow')})
    arm_ramp = {'shift': (0., .5), 'swing_up': (.5, 1.)}  # fraction of the way to arms_down at phase start/end
    waist = {name: q_stand[body_names.index(name)] for name in BODY_JOINTS if name.startswith('waist_')} if hold_waist else {}
    heel_local = np.array([-.05, 0., -.03])
    support_xy = stand[:2]+s.get('shift_support_heel_fraction',0.)*feet0[support_name][1].apply(heel_local)[:2]
    shift_com = com0 + s['shift_fraction']*(support_xy-com0)
    pitch = lambda deg: rot0*Rotation.from_euler('y', deg, degrees=True)
    turning = Slerp([0., 1.], Rotation.concatenate([rot_stand, rot0]))

    def foot_rot(deg, w):
        """Foot orientation `w` of the way from the standing to the landing yaw, pitched by `deg`."""
        return pitch(deg) if land_yaw is None or w >= 1. else turning([w])[0]*Rotation.from_euler('y', deg, degrees=True)
    toe_off = s.get('shift_toe_off_pitch_deg',0.) or s.get('shift_toe_off_roll_deg',0.)
    shifted_swing = swing.copy()
    if toe_off:
        from .bimanual import collision_mesh_points
        vertices = collision_mesh_points(ik.m,ik.d,[swing_name],include_primitives=True)[swing_name]
        sole = vertices[np.isclose(vertices[:,2],vertices[:,2].min(),rtol=0.,atol=1e-7)]
        medial = np.sign(rot_stand.inv().apply(stand-swing)[1])
        pivot_local = sole[np.lexsort((medial*sole[:,1],sole[:,0]))[-1]]
        pivot_world = swing+rot_stand.apply(pivot_local)
        roll = -medial*s.get('shift_toe_off_roll_deg',0.)
        shifted_swing = pivot_world-(rot_stand*Rotation.from_euler('y',
            s.get('shift_toe_off_pitch_deg',0.),degrees=True)*Rotation.from_euler('x',roll,degrees=True)).apply(pivot_local)
    line_y = swing[1] if land_y is None else land_y
    heel = (np.array([ankle_x, line_y, .005-s['heel_ground_penetration_m']]) + rot0.apply(heel_local)*[1, 1, 0]
            + land_left_m*np.array([-np.sin(heading), np.cos(heading), 0.]))
    touched = heel - pitch(s['touch_pitch_deg']).apply(heel_local)
    pressed = heel + [0., 0., s['press_heel_lift_m']] - pitch(s['press_pitch_deg']).apply(heel_local)
    nominal_landing = touched.copy()
    if avoid_boxes:
        from .collision import box_separation
        # A requested ankle centre can put its actual toe/heel inside a box.
        # Move the landing to a separating face using the registered foot, not
        # an invented standoff. The native achieved landing is still measured.
        for body,centre,half,rotation in avoid_boxes:
            if body != swing_name:
                continue
            for goal,angle in ((touched,s['touch_pitch_deg']),(pressed,s['press_pitch_deg'])):
                depth,_,normal = box_separation(ik,body,centre,half,rotation,
                    pose=(goal,pitch(angle).as_matrix()))
                if depth>0.:
                    touched -= depth*normal
                    pressed -= depth*normal
    over = touched + [0., 0., s['over_clearance_m']]
    mid = swing+s.get('swing_up_forward_fraction',.5)*(over-swing)+[0.,0.,s['swing_height_m']]
    press_com = stand[:2] + s['press_com_fraction']*(pressed[:2]-stand[:2])
    z0 = root_stand[2] if pelvis_height_m is None else float(pelvis_height_m)
    lean = np.radians(s['press_torso_pitch_deg'])  # forward lean while pressing; roll and yaw stay held
    # phase, seconds, com a->b, foot a->b, pitch a->b (deg), pelvis height a->b
    steps = [('shift', s['shift_s'], com0, shift_com, swing, shifted_swing, 0., s.get('shift_toe_off_pitch_deg',0.), root_stand[2], z0),
             ('swing_up', s['swing_up_s'], shift_com, shift_com, shifted_swing, mid, s.get('shift_toe_off_pitch_deg',0.), s['swing_pitch_deg'], z0, z0),
             ('swing_over', s['swing_over_s'], shift_com, shift_com, mid, over, s['swing_pitch_deg'], s['touch_pitch_deg'], z0, z0),
             # Optional hover above the pedal. SONIC lands the swing foot after about 0.4 s whatever the reference;
             # a slower swing or a hover shortened the step, a fast swing reached 87 % of it.
             ('hover', s['hover_s'], shift_com, shift_com, over, over, s['touch_pitch_deg'], s['touch_pitch_deg'], z0, z0),
             ('touch', s['touch_s'], shift_com, shift_com, over, touched, s['touch_pitch_deg'], s['touch_pitch_deg'], z0, z0),
             ('weight_forward', s['weight_forward_s'], shift_com, press_com, touched, pressed, s['touch_pitch_deg'],
              s['press_pitch_deg'], z0, z0-s['press_pelvis_drop_m'])]
    knees = [BODY_JOINTS.index(f'{side}_knee_joint') for side in ('left', 'right')]
    saved_lo, saved_hi = ik.lo.copy(), ik.hi.copy()  # the knee floor and cap hold for this solve only
    free_arms = {name for name in BODY_JOINTS if any(name.startswith(side+'_') for side in balance_arms)
                 and any(part in name for part in ('shoulder','elbow'))}
    balance_options = {}
    if free_arms:
        anchor = q_stand[to_ik]
        free = [BODY_JOINTS.index(name) for name in free_arms]
        ik.lo[free] = np.maximum(ik.lo[free],anchor[free]-balance_arm_excursion_rad)
        ik.hi[free] = np.minimum(ik.hi[free],anchor[free]+balance_arm_excursion_rad)
        balance_options = dict(posture=dict(zip(BODY_JOINTS,anchor)))
    if knee_min_rad is not None:
        ik.lo[knees] = np.maximum(ik.lo[knees], knee_min_rad)
        qi[knees] = np.maximum(qi[knees], knee_min_rad)
    roots, bodies, phases = [], [], []
    for _ in range(50):
        roots.append(root.copy()); bodies.append(q_stand.copy()); phases.append('settle')
    old_body = q_stand.copy()
    worst = dict(foot_m=0., com_m=0., pelvis_z_m=0.)
    if avoid_boxes:
        worst['body_box_depth_m'] = {}
        worst['landing_adjustment_m'] = (touched-nominal_landing).tolist()
    press_knee = BODY_JOINTS.index(f'{foot}_knee_joint')
    try:
        for phase, duration, com_a, com_b, foot_a, foot_b, pitch_a, pitch_b, z_a, z_b in steps:
            if duration <= 0.:
                continue
            if press_knee_max_rad is not None and phase in ('touch', 'weight_forward'):
                ik.hi[press_knee] = min(saved_hi[press_knee], press_knee_max_rad)
            subdivision = 1 if avoid_boxes else 5
            n = max(1,int(round(duration*10)))*(5//subdivision)
            for i in range(1, n+1):
                u = smooth(i/n)
                goals = dict(feet0)
                w0, w1 = turn.get(phase, (1., 1.))
                goals[swing_name] = (foot_a+u*(foot_b-foot_a), foot_rot(pitch_a+u*(pitch_b-pitch_a), w0+u*(w1-w0)))
                if toe_off and phase in ('shift','swing_up'):
                    if phase=='shift':
                        start = s.get('shift_toe_off_start_fraction',.5)
                        lift_u = smooth(np.clip((u-start)/(1-start),0.,1.))
                        goal_rotation = rot_stand*Rotation.from_euler('y',lift_u*s.get('shift_toe_off_pitch_deg',0.),degrees=True)
                        goal_rotation = goal_rotation*Rotation.from_euler('x',lift_u*roll,degrees=True)
                        goals[swing_name] = (pivot_world-goal_rotation.apply(pivot_local),goal_rotation)
                    else:
                        position,goal_rotation = goals[swing_name]
                        goals[swing_name] = (position,goal_rotation*Rotation.from_euler('x',(1-u)*roll,degrees=True))
                torso_pitch = lean*(u if phase == 'weight_forward' else 0.)
                a0, a1 = arm_ramp.get(phase, (1., 1.))
                arm_u = a0+u*(a1-a0)
                arms = {name: fixed_arms[name]+arm_u*(arms_down[name]-fixed_arms[name])
                        for name in fixed_arms if name not in free_arms}
                region_options = {}
                if use_support_polygon:
                    vertices = support_vertices
                    if phase == 'shift':
                        vertices = ((1-u)*initial_vertices[:,None,:]+u*support_vertices[None,:,:]).reshape(-1,2)
                    elif phase == 'weight_forward':
                        landed = foot_support_region(ik,goals,vertices=True)
                        vertices = ((1-u)*support_vertices[:,None,:]+u*landed[None,:,:]).reshape(-1,2)
                    region_options['com_region'] = ConvexHull(vertices).equations
                orientation = dict(body_rotations)
                if align_pelvis_with_support:
                    yaw = (yaw_between(initial_heading,support_heading,u) if phase=='shift' else
                           yaw_between(support_heading,heading,u) if phase=='weight_forward' else support_heading)
                    orientation.update(pelvis_rotation=Rotation.from_euler('ZY',[yaw,.55*torso_pitch]),
                        torso_rotation=Rotation.from_euler('ZY',[heading+torso_heading_offset_rad,torso_pitch]))
                next_root, next_q, residual = ik.solve(root, qi, goals, z_a+u*(z_b-z_a), torso_pitch, iterations=iterations,
                                                        com_xy=com_a+u*(com_b-com_a), pelvis_weight=pelvis_z_weight,
                                                        fixed=arms | waist, heading=heading,
                                                        torso_yaw_offset=torso_heading_offset_rad,
                                                        torso_weight=s['torso_weight'],
                                                        **(dict(avoid_boxes=avoid_boxes) if avoid_boxes else {}),
                                                        **(dict(method=pose_method) if pose_method!='damped' else {}),
                                                        **orientation, **balance_options, **region_options,
                                                        **({} if pelvis_turn_weight is None
                                                           else dict(pelvis_roll_weight=pelvis_turn_weight,
                                                                     pelvis_yaw_weight=pelvis_turn_weight)))
                worst['foot_m'] = max(worst['foot_m'], residual['feet_m'])
                worst['com_m'] = max(worst['com_m'], residual['com_xy_m'])
                worst['pelvis_z_m'] = max(worst['pelvis_z_m'], abs(residual['pelvis_z_m']))
                if avoid_boxes:
                    worst['clearance_fallbacks'] = worst.get('clearance_fallbacks',0)+residual['clearance_fallbacks']
                    for body,depth in residual['body_box_depth_m'].items():
                        worst['body_box_depth_m'][body] = max(
                            worst['body_box_depth_m'].get(body,-np.inf),depth)
                if on_key is not None:
                    on_key()
                next_body = q_stand.copy()
                next_body[to_ik] = next_q
                for row_root, row_q in interpolate_reference(root, next_root, old_body, next_body, subdivision):
                    roots.append(row_root); bodies.append(row_q); phases.append(phase)
                root, qi, old_body = next_root, next_q, next_body
    finally:
        ik.lo, ik.hi = saved_lo, saved_hi
    motion_end = len(roots)
    for _ in range(int(round(hold_s*50))):
        roots.append(root.copy()); bodies.append(old_body.copy()); phases.append('hold')
    for index in np.round(np.arange(motion_end-2, 49.5, -float(return_speed))).astype(int):
        roots.append(roots[index]); bodies.append(bodies[index]); phases.append('return_'+phases[index])
    for _ in range(int(round(recover_s*50))):
        roots.append(root_stand.copy()); bodies.append(q_stand.copy()); phases.append('recover_hold')
    return np.asarray(roots), np.asarray(bodies), phases, worst, feet0


def tracked_joint_reference(nominal, measured, commanded, state, lower, upper, *, alpha=.05, correction_step=.015):
    """Compensate measured joint-reference response without slowing nominal motion.

    ``state`` retains the filtered measured-minus-commanded offset and its
    correction. Only the correction changes at ``correction_step`` per tick;
    the scheduled trajectory retains its own velocity. Bounds are command
    ranges supplied by the caller; this never changes model limits or gains.
    """
    nominal, measured, commanded = (np.asarray(v,float) for v in (nominal,measured,commanded))
    offset = measured-commanded
    if not state:
        state.update(bias=offset.copy(),delta=np.zeros_like(nominal))
    else:
        state['bias'] += alpha*(offset-state['bias'])
    state['delta'] += np.clip(-state['bias']-state['delta'],-correction_step,correction_step)
    target = np.clip(nominal+state['delta'],lower,upper)
    state['delta'] = target-nominal
    return target


def arm_ik(kin, root, body, names, side, goal_p, goal_r, *, point_h=None, rot_weight=1., iterations=80,
           damping=.05, axis_h=None, joint_min=None, joint_max=None):
    """Joint angles of one arm (shoulder to wrist, MJCF names) putting ``point_h`` of its hand base (hand frame, m;
    default the origin) at ``goal_p`` with the hand rotation ``goal_r`` (3x3, weighted ``rot_weight`` against metres),
    the rest of the body as ``root`` (xyz + wxyz) and ``body`` (29 joints in ``names`` order) put it. ``kin``:
    expert.reach.ArmKinematics. ``axis_h`` (hand frame unit vector, e.g. a held can's axis): only that axis is
    turned onto ``goal_r @ axis_h``, the turn about it is left free (a round object). Damped least squares within the
    joint limits. Optional joint_min/joint_max narrow the command profile without
    changing model limits. Returns (joint values, position residual m, rotation residual rad: the axis' angle with axis_h)."""
    arm = [f'{side}_{j}_joint' for j in ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll',
                                          'wrist_pitch', 'wrist_yaw')]
    point_h = np.zeros(3) if point_h is None else np.asarray(point_h, float)
    joints = dict(zip(names, np.asarray(body, float)))
    lo = np.array([kin.model.joint(n).range[0] for n in arm])
    hi = np.array([kin.model.joint(n).range[1] for n in arm])
    for i,name in enumerate(arm):
        lo[i] = max(lo[i],(joint_min or {}).get(name,lo[i]))
        hi[i] = min(hi[i],(joint_max or {}).get(name,hi[i]))
    q = np.array([joints[n] for n in arm])
    if joint_min or joint_max:
        q = np.clip(q,lo,hi)
    w = np.r_[np.ones(3), rot_weight*np.ones(3)]
    for _ in range(iterations):
        kin.set(root, {**joints, **dict(zip(arm, q))})
        p, r = kin.hand_pose(side)
        lever = r @ point_h
        jac = kin.jacobian(f'{side}_hand_base_link', arm)
        jac = np.vstack((jac[:3] - np.array([[0., -lever[2], lever[1]], [lever[2], 0., -lever[0]],
                                             [-lever[1], lever[0], 0.]]) @ jac[3:], jac[3:]))
        err = np.r_[goal_p - (p + lever), _rotation_error(goal_r, r, axis_h)]
        jw = jac*w[:, None]
        q = np.clip(q + jw.T @ np.linalg.solve(jw @ jw.T + damping**2*np.eye(6), err*w), lo, hi)
    kin.set(root, {**joints, **dict(zip(arm, q))})
    p, r = kin.hand_pose(side)
    return (dict(zip(arm, q)), float(np.linalg.norm(goal_p - (p + r @ point_h))),
            float(np.linalg.norm(_rotation_error(goal_r, r, axis_h))))


# A person's arm: the wrist inside its comfortable
# range (G1 wrist pitch = sideways deviation, yaw = flexion, roll = forearm turn) and the elbow off the ribs.
NATURAL_ELBOW_OUT_M = .20  # elbow at least this far out from the torso's centre plane (torso frame)
NATURAL_WEIGHTS = dict(deviation=1., flexion=1., forearm=.2, elbow_in=100.)


def natural_arm_ik(kin, root, body, names, side, goal_p, goal_r, *, point_h=None, axis_h=None, starts=120, seed=0,
                   position_tol_m=.005, rotation_tol_rad=.02, wrist_max_rad=None, continuity_weight=0., joint_min=None,
                   joint_max=None):
    """arm_ik from ``starts`` seeded random arm poses (wrists near neutral), keeping the solutions on the goal and
    returning the one a person would take: the least wrist deviation, flexion and forearm turn, the elbow at least
    NATURAL_ELBOW_OUT_M out from the torso's centre plane. From a single start the free turn about a held can's axis
    and the elbow's swivel settle wherever the start leads: a can was lifted over a bin with the wrist flexed
    76 deg, deviated 34 deg and the elbow across the chest, where a solution with 5 and 11 deg
    and the elbow 0.21 m out existed. Returns (joint values, position residual m, rotation residual rad,
    naturalness dict); None as the joint values when no start reached the goal. ``wrist_max_rad`` ({'deviation',
    'flexion', 'forearm'}: rad, each optional) drops solutions bending a wrist joint further (no wrist pose a
    person could not take); ``continuity_weight`` adds that weight times the squared joint
    distance from the arm in ``body`` to the cost (a path of poses that stays on one branch)."""
    arm = [f'{side}_{j}_joint' for j in ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll',
                                          'wrist_pitch', 'wrist_yaw')]
    lo = np.array([kin.model.joint(n).range[0] for n in arm])
    hi = np.array([kin.model.joint(n).range[1] for n in arm])
    for i,name in enumerate(arm):
        lo[i] = max(lo[i],(joint_min or {}).get(name,lo[i]))
        hi[i] = min(hi[i],(joint_max or {}).get(name,hi[i]))
    out = 1. if side == 'left' else -1.  # the torso frame's y towards this arm's side
    rng = np.random.default_rng(seed)
    w, best = NATURAL_WEIGHTS, None
    for k in range(starts):
        start = np.array(body, float)
        guess = lo + rng.random(7)*(hi - lo)
        guess[4:] *= .3  # wrists near neutral
        if k == 0:  # the arm as it stands, too
            guess = np.array([start[names.index(n)] for n in arm])
        if joint_min or joint_max:
            guess = np.clip(guess,lo,hi)
        for name, value in zip(arm, guess):
            start[names.index(name)] = value
        sol, ep, er = arm_ik(kin, root, start, names, side, goal_p, goal_r, point_h=point_h, axis_h=axis_h,
                             iterations=150,joint_min=joint_min,joint_max=joint_max)
        if ep > position_tol_m or er > rotation_tol_rad:
            continue
        kin.set(root, {**dict(zip(names, body)), **sol})
        torso_p, torso_r = kin.body_pose('torso_link')
        elbow = torso_r.T @ (kin.body_pose(f'{side}_elbow_link')[0] - torso_p)
        natural = dict(deviation_rad=float(sol[f'{side}_wrist_pitch_joint']),
                       flexion_rad=float(sol[f'{side}_wrist_yaw_joint']),
                       forearm_rad=float(sol[f'{side}_wrist_roll_joint']), elbow_out_m=float(out*elbow[1]))
        if wrist_max_rad and any(abs(natural[f'{k}_rad']) > v for k, v in wrist_max_rad.items()):
            continue
        cost = (w['deviation']*natural['deviation_rad']**2 + w['flexion']*natural['flexion_rad']**2
                + w['forearm']*natural['forearm_rad']**2
                + w['elbow_in']*max(0., NATURAL_ELBOW_OUT_M - natural['elbow_out_m'])**2)
        if continuity_weight:
            cost += continuity_weight*sum((sol[n] - float(body[names.index(n)]))**2 for n in arm)
        if best is None or cost < best[0]:
            best = cost, sol, ep, er, dict(natural, cost=float(cost), start=k)
    kin.set(root, dict(zip(names, body)))
    if best is None:
        return None, float('inf'), float('inf'), dict(starts=starts)
    return best[1], best[2], best[3], best[4]


def _axis_rotation_jacobian(r, jacobian, axis_h=None):
    """World angular Jacobian of an axis-only orientation task (free axial turn)."""
    if axis_h is None:
        return jacobian
    axis = np.asarray(r) @ np.asarray(axis_h)
    axis = axis/np.linalg.norm(axis)
    return jacobian-np.outer(axis,axis @ jacobian)


def _rotation_error(goal_r, r, axis_h=None) -> np.ndarray:
    """World rotation vector taking ``r`` to ``goal_r``, or only its ``axis_h`` onto the goal's (the shortest turn)."""
    if axis_h is None:
        return Rotation.from_matrix(goal_r @ r.T).as_rotvec()
    a, b = r @ axis_h, goal_r @ axis_h
    c = np.cross(a, b)
    s = np.linalg.norm(c)
    return np.zeros(3) if s < 1e-12 else c/s*np.arctan2(s, float(a @ b))
