"""box_to_trolley_v2: carry the floor carton onto the low platform trolley with an open-palm side clamp.

Configuration: ``configs/tasks/box_to_trolley_v2.yaml``.
A separate expert from ``box_to_trolley``. SONIC owns every leg and balance: its slow
walk (mode 1), idle (mode 0) and streamed whole-body references (feet planted) for the low hip hinge that SONIC's own
stationary squat cannot reach (its pelvis stops at 0.50 m with the torso at 30 deg: the palms stay 12-30 cm above the
carton's side walls). The hinge poses come from ``expert.bimanual.build_reference``
(``solve_posture``: planted feet, the COM over them, the pelvis height and torso lean, both palm pads on their goals,
the knees behind the carton; ``natural_arms`` for the arms). The clamp force is the arm tracking error of open palms
commanded a few centimetres inside the carton walls, as a teleoperated robot hugs a box: no attachment, no object
force, no gain change. Both hands stay open (all six INSPIRE channels 1.0): no fist, no thumb turn.

Stages: ``open_hands``, ``ready`` (palms vertical, facing in), ``lower`` / ``reach`` (the slow hinge to the open
pre-clamp, outside the walls), ``clamp`` (palms in until both palm pads carry ``clamp_force_N``), ``lift_*`` (up to
the carry pose), ``hold``.
"""
import json
import math

import numpy as np
from scipy.spatial.transform import Rotation

from humanoid_newton.env.robot import CONTROL_STEPS, UPPER_BODY
from humanoid_newton.env.task_env import ExpertFailure, TaskEnv
from humanoid_newton.expert import hands_open, turn_to, walk_to
from humanoid_newton.expert.bimanual import build_reference, commanded_body, kinematics, move_hands, play_reference
from humanoid_newton.expert.hand_frames import palm_rotation, palm_surface, palm_surface_contains
from humanoid_newton.expert.whole_body import BODY_JOINTS, FEET, WholeBodyIK, arm_ik

FALL_PELVIS_Z_M, FALL_TRACKING_DEG = .30, 20.
SIDES = ('left', 'right')
SIGN = {'left': 1., 'right': -1.}
KNEES = ('left_knee_link', 'right_knee_link')


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return str(value)


class box_to_trolley_v2(TaskEnv):  # noqa: N801 (class name == task id)
    read_contacts = True

    def __init__(self, config, run=None):
        # The floor pickup is the deep knee-bent hip hinge of a reference video (torso ~70-80 deg forward):
        # its pelvis tilt passes the generic 60 deg fall threshold while balanced. This task detects a fall instead by
        # the pelvis dropping below FALL_PELVIS_Z_M or the measured base tilt leaving SONIC's own target base tilt by
        # more than FALL_TRACKING_DEG (on_period); the generic tilt cap stays as a last resort at 95 deg (SONIC's own
        # target reaches 91 deg in this stoop with the fingers at -45 deg: 89 stopped a balanced robot).
        run = dict(run or {})
        run.setdefault('fall_tilt_deg', 95.)
        super().__init__(config, run)

    # -- configuration helpers ----------------------------------------------------------------------------------------

    def start_upper_body(self):
        """Both arms raised forward from the start (the ready hands), not hanging at the thighs."""
        q = np.zeros(len(UPPER_BODY))
        for side, sign in SIGN.items():
            for joint, value in self.config['expert']['start_arm'].items():
                q[UPPER_BODY.index(f'{side}_{joint}_joint')] = value*sign if joint in ('shoulder_roll',
                                                                                     'shoulder_yaw') else value
        return q

    def _periods(self, seconds):
        return max(1, int(round(seconds/(CONTROL_STEPS*self.scene.dt_s))))

    def _body(self, name):
        items = [(k, v) for k, v in self.scene.object_pose().items() if name in k.split('/')]
        if len(items) != 1:
            raise ValueError(f'expected one body {name}: {[k for k, _ in items]}')
        v = np.asarray(items[0][1], float)
        return v[:3], Rotation.from_quat(v[[4, 5, 6, 3]])

    def box(self):
        """Carton centre and its width (clamped), depth and up axes (world) from the measured body pose."""
        e = self.config['expert']['carton']
        p, r = self._body(self.config['expert']['box'])
        centre = p + r.apply(e['centre_in_body_m'])
        axes = {k: r.apply(e[f'{k}_axis_in_body']) for k in ('width', 'depth', 'up')}
        return centre, axes

    # -- per-period evidence ------------------------------------------------------------------------------------------

    def on_period(self):
        if not getattr(self, '_monitor', False):
            return
        self._fall_check()
        contacts, labels = self.contacts, self.scene.labels
        pad = {s: 0. for s in SIDES}
        hand = {s: 0. for s in SIDES}  # inward force through the open hand's palm side (pad, finger and thumb pads)
        other_hand = {s: 0. for s in SIDES}
        hand_links = {}
        hand_vec = {s: np.zeros(3) for s in SIDES}  # summed force on the carton from each hand (world)
        hand_points = {s: [] for s in SIDES}  # carton-frame contact points (box centre origin, world axes)
        body_hits, cart_hits = {}, {}
        deck = 0.
        box_name, cart_name = self.config['expert']['box'], self.config['expert']['trolley']
        centre, axes = self.box()
        # inward along the robot's CURRENT left axis: self.left is the grip-time heading, during the carry turn the
        # projection fell to ~0 N with the carton still held and the loop drove the arms into the walls
        yaw = self.robot.yaw()
        current_left = np.array([-math.sin(yaw), math.cos(yaw), 0.])
        if contacts is not None and contacts.spatial_forces_native is not None:
            for i, pair in enumerate(contacts.pairs):
                a = labels[pair.body_a] if pair.body_a >= 0 else 'world'
                b = labels[pair.body_b] if pair.body_b >= 0 else 'world'
                pa, pb = a.split('/'), b.split('/')
                force = np.asarray(contacts.spatial_forces_native[i][:3])  # on body_a, world frame
                if (box_name in pa or box_name in pb) and (cart_name in pa or cart_name in pb):
                    on_box = force if box_name in pa else -force
                    deck += max(0., float(on_box[2]))
                    continue
                if box_name in pa or box_name in pb:
                    box_first = box_name in pa
                    other_label = b if box_first else a
                    other = other_label.split('/')[-1]
                    robot_local = contacts.points_b_local_m if box_first else contacts.points_a_local_m
                    on_box = force if box_first else -force
                    if '/g1/' not in other_label:
                        continue
                    side = 'left' if other.startswith('left_') else 'right' if other.startswith('right_') else None
                    if side and ('hand' in other or 'wrist' in other):
                        inward = -SIGN[side]*current_left
                        value = max(0., float(on_box @ inward))
                        if 'wrist' not in other or self.config['expert']['grip'].get('count_wrist', False):
                            hand[side] += value
                            hand_vec[side] += on_box
                            box_local = contacts.points_a_local_m if box_first else contacts.points_b_local_m
                            if box_local is not None:
                                bp, br = self._body(box_name)
                                hand_points[side].append((bp + br.apply(box_local[i]) - centre).round(3).tolist())
                        if (other == f'{side}_hand_base_link' and robot_local is not None
                                and palm_surface_contains(side, robot_local[i])):
                            pad[side] += value
                        else:
                            other_hand[side] += float(np.linalg.norm(on_box))
                        key = other if robot_local is None else f"{other}@{np.round(robot_local[i], 3).tolist()}"
                        hand_links[key] = round(hand_links.get(key, 0.) + float(np.linalg.norm(on_box)), 2)
                    else:
                        body_hits[other] = body_hits.get(other, 0.) + float(np.linalg.norm(on_box))
                elif (cart_name in pa or cart_name in pb) and (box_name in pa or box_name in pb):
                    pass
                elif cart_name in pa or cart_name in pb:
                    other_label = b if cart_name in pa else a
                    if '/g1/' in other_label:
                        other = other_label.split('/')[-1]
                        cart_hits[other] = cart_hits.get(other, 0.) + float(np.linalg.norm(force))
        self.samples.append(dict(t=round(self.scene.sim_time_s, 3), stage=self.stage,
                                 hand_N={s: round(v, 2) for s, v in hand.items()}, deck_N=round(deck, 2),
                                 pad_N={s: round(v, 2) for s, v in pad.items()},
                                 other_hand_N={s: round(v, 2) for s, v in other_hand.items()},
                                 body_hits_N={k: round(v, 2) for k, v in body_hits.items()},
                                 cart_hits_N={k: round(v, 2) for k, v in cart_hits.items()},
                                 hand_links=hand_links, box=centre.round(4).tolist(),
                                 hand_vec={k: v.round(2).tolist() for k, v in hand_vec.items()},
                                 hand_points={k: v[:6] for k, v in hand_points.items()},
                                 box_up=axes['up'].round(4).tolist()))

    def _fall_check(self):
        from humanoid_newton.env.robot import tilt_of_wxyz
        base = np.asarray(self.robot.obs['floating_base_pose'], float)
        measured = math.degrees(tilt_of_wxyz(base[3:7]))
        debug = self.robot.latest_debug() or {}
        target_q = debug.get('base_quat_target')
        target = None if target_q is None else math.degrees(tilt_of_wxyz(np.asarray(target_q, float)))
        # a grace window after the planner takes the stooped robot (its target jumps upright; the pelvis-height check
        # stays on)
        grace = self.scene.sim_time_s < getattr(self, '_fall_grace_until', -1.)
        if base[2] < FALL_PELVIS_Z_M or (not grace and target is not None and abs(measured - target) > FALL_TRACKING_DEG):
            raise ExpertFailure(f'robot fell: pelvis z {base[2]:.2f} m, tilt {measured:.0f} deg against SONIC target '
                                f'{target if target is None else round(target)} deg at {self.scene.sim_time_s:.2f} s')

    def pads_loaded(self, minimum_N, periods=3):
        """Both open hands press the carton inward with at least ``minimum_N`` for ``periods`` periods. The open
        INSPIRE fingertips and thumb stand 19-31 mm proud of the palm pad (registered geometry), so on a flat wall the
        open hand's palm side bears on its finger and thumb pads; the pad itself is logged separately (pad_N)."""
        rows = self.samples[-periods:]
        return len(rows) == periods and all(min(r['hand_N'].values()) >= minimum_N for r in rows)

    # -- poses ---------------------------------------------------------------------------------------------------------

    def palm_goals(self, centre, halfwidth, z_offset, fingers_pitch_deg, back_m=None):
        """Each palm pad's support point ``halfwidth`` from the carton's centre plane, ``z_offset`` above its centre,
        the palm vertical facing in, the fingers forward and pitched down by ``fingers_pitch_deg``."""
        back = self.config['expert']['grip'].get('back_m', 0.) if back_m is None else back_m
        pitch = math.radians(fingers_pitch_deg)
        fingers = math.cos(pitch)*self.forward + math.sin(pitch)*np.array([0., 0., 1.])
        goals = {}
        grip = self.config['expert']['grip']
        rolls = {side: grip.get(f'{side}_palm_roll_deg', grip.get('palm_roll_deg', 0.)) for side in SIDES}
        yaw = math.radians(self.config['expert']['grip'].get('palm_yaw_deg', 0.))
        for side in SIDES:
            # roll about the fingers: + tilts the top of each palm outward, so the thumb and finger pads touch together
            # then yaw about the vertical: + turns the fingers toward the carton's centre line, the wrist away from
            # the wall (the palm stays vertical, facing in)
            roll = math.radians(rolls[side])
            r = (Rotation.from_rotvec(-SIGN[side]*yaw*np.array([0., 0., 1.]))
                 * Rotation.from_rotvec(-SIGN[side]*roll*fingers)
                 * Rotation.from_matrix(palm_rotation(side, -SIGN[side]*self.left, fingers, surface=True)))
            # palm_axis_only: only the palm's normal is set (flat on the wall), the fingers' direction in the wall
            # plane is left to the arm, so the hand stays in line with the forearm (no inward wrist
            # bend; the fixed -45 deg finger pitch needed 0.5-1.0 rad wrist yaw in every posture, CPU)
            axis = palm_surface(side)['normal_h'] if grip.get('palm_axis_only') else None
            goals[side] = (np.asarray(centre, float) + SIGN[side]*halfwidth*self.left - back*self.forward
                           + [0., 0., z_offset], r,
                           palm_surface(side)['point_h'], axis)
        return goals

    def _ik(self):
        if getattr(self, '_wbik', None) is None:
            self._wbik = WholeBodyIK(kinematics(self).path)
        return self._wbik

    def _compensate(self, q):
        """The streamed command for a desired body (29 joints, robot.names order, or an (N, 29) array): SONIC executes
        deep knee, hip-pitch and waist-pitch references short of their value (recorded static holds, expert
        ``sonic_response``: commanded -> measured points per joint group); the inverse of that measured response is
        sent so the executed pose lands on the planned one. Other joints pass unchanged."""
        table = self.config['expert'].get('sonic_response')
        q = np.array(q, float, copy=True)
        if not table:
            return q
        names = list(self.robot.names) if self.robot is not None else list(BODY_JOINTS)
        ik = self._ik()
        for group, points in table.items():
            commanded, measured = np.array(points, float).T
            order = np.argsort(measured)
            for name in [n for n in names if n.endswith(group + '_joint')]:
                j = names.index(name)
                lo, hi = ik.lo[BODY_JOINTS.index(name)], ik.hi[BODY_JOINTS.index(name)]
                desired = q[..., j]
                # piecewise-linear inverse with linear extrapolation beyond the measured points
                x, y = measured[order], commanded[order]
                out = np.interp(desired, x, y)
                slope_lo, slope_hi = (y[1]-y[0])/(x[1]-x[0]), (y[-1]-y[-2])/(x[-1]-x[-2])
                out = np.where(desired < x[0], y[0] + slope_lo*(desired - x[0]), out)
                out = np.where(desired > x[-1], y[-1] + slope_hi*(desired - x[-1]), out)
                q[..., j] = np.clip(out, lo + .02, hi - .02)
        return q

    def _measured_root_q(self):
        return (np.asarray(self.robot.obs['floating_base_pose'], float).copy(),
                np.asarray(self.robot.obs['body_q'], float).copy())

    def _wrist_bounds(self, spec=None):
        """Wrists folded 1.1-1.5 rad were rejected: every arm solve keeps the wrists within
        expert.wrist_<joint>_limit_rad of neutral. A key's ``wrist_bend_limit_rad`` (pitch and yaw) overrides it for
        that key (the empty hands' descent: the loaded limit there spread the arms out straight, CPU). Returns
        (joint_min, joint_max) {joint: rad} for both arms."""
        e = self.config['expert']
        limits = {j: e.get(f'wrist_{j}_limit_rad') for j in ('roll', 'pitch', 'yaw')}
        if spec is not None and spec.get('wrist_bend_limit_rad') is not None:
            limits['pitch'] = limits['yaw'] = spec['wrist_bend_limit_rad']
        if spec is not None and spec.get('wrist_limits_rad') is not None:  # [roll, pitch, yaw]
            limits = dict(zip(('roll', 'pitch', 'yaw'), spec['wrist_limits_rad']))
        lo = {f'{s}_wrist_{j}_joint': -float(v) for s in SIDES for j, v in limits.items() if v is not None}
        return lo, {k: -v for k, v in lo.items()}

    def _key(self, spec, centre, halfwidth, bias=None):
        """A build_reference key; ``bias`` {side: (3,)} shifts each palm goal by the measured response offset."""
        g = self.config['expert']['grip']
        hands = self.palm_goals(centre, halfwidth + spec.get('hand_out_m', 0.), g['z_offset_m'] + spec.get('hand_up_m', 0.),
                                spec.get('fingers_pitch_deg', g['fingers_pitch_deg']))
        if bias is not None:
            hands = {s: (h[0] + bias[s], *h[1:]) for s, h in hands.items()}
        if spec.get('hold_body'):  # the body as the given pose (e.g. the clamp crouch); only the arms move
            natural = spec.get('natural', False)
            lo, hi = self._wrist_bounds(spec)
            return (spec['s'], spec['phase'], dict(pelvis_z=0., torso_pitch=0., hands=hands, steady=not natural,
                                                    natural=natural, body=self._hold_pose, arm_min=lo, arm_max=hi))
        return (spec['s'], spec['phase'], dict(pelvis_z=spec['pelvis_z'], torso_pitch=spec['torso_pitch'],
                                                hands=hands, natural=spec.get('natural', False),
                                                steady=spec.get('steady', False), through=spec.get('through', False),
                                                pelvis_weight=self.config['expert']['pelvis_weight'],
                                                joint_min=self._wrist_bounds(spec)[0],
                                                joint_max={**self._wrist_bounds(spec)[1],
                                                           **(self.config['expert'].get('joint_max') or {})},
                                                arm_min=self._wrist_bounds(spec)[0], arm_max=self._wrist_bounds(spec)[1]))

    def _reference(self, root0, q0, keys, label, knee_clearance_m=None):
        e = self.config['expert']
        near = self._box0 - e['carton']['depth_m']/2*self.forward
        clearance = e['knee_clearance_m'] if knee_clearance_m is None else knee_clearance_m
        keep = [(knee, near, self.forward, clearance) for knee in KNEES]
        roots, bodies, phases, residuals = build_reference(self._ik(), root0, q0, keys, feet=self._feet,
                                                           com_xy=self._com_xy, keep_out=keep,
                                                           kin=kinematics(self), iterations=250)
        self.record.setdefault('references', {})[label] = residuals
        self.record.setdefault('reference_ends', {})[label] = dict(
            pelvis_z=float(roots[-1][2]), knee=float(bodies[-1][BODY_JOINTS.index('left_knee_joint')]),
            hip=float(bodies[-1][BODY_JOINTS.index('left_hip_pitch_joint')]),
            waist=float(bodies[-1][BODY_JOINTS.index('waist_pitch_joint')]))
        return roots, bodies, phases

    # -- expert --------------------------------------------------------------------------------------------------------

    def play_expert(self) -> None:
        e = self.config['expert']
        yaw = self.robot.yaw()
        self.forward = np.array([math.cos(yaw), math.sin(yaw), 0.])
        self.left = np.array([-math.sin(yaw), math.cos(yaw), 0.])
        self.record, self.samples = {}, []
        self._monitor = True
        try:
            self._play(e)
            self.record['completed'] = True
        finally:
            self._monitor = False
            if self.out_dir is not None:
                (self.out_dir/'expert_record.json').write_text(
                    json.dumps(dict(record=self.record, samples=self.samples), indent=1, default=_plain))

    def _play(self, e):
        self.stage = 'open_hands'
        hands_open(self)
        a = e.get('approach')
        if a:
            # start farther from the carton and walk up naturally, both hands open; the stance is taken from
            # the measured carton (randomized layouts), square to it
            centre, _ = self.box()
            rad = math.radians(a['yaw_deg'])
            fwd = np.array([math.cos(rad), math.sin(rad)])
            stand = centre[:2] - a['pelvis_to_box_m']*fwd
            self.stage = 'approach'
            # a stalled walk (SONIC stepping in place from a standstill) is restarted from standing as a
            # fresh first walk (coast_m, slow arrival), not as walk_to's short goal-facing correction
            tries = []
            # approach.arms_held: walk up with the start's raised arms (start_arm, elbows bent,
            # forearms forward), not SONIC's hanging arm swing. walk_to/turn_to keep the streamed upper body (the
            # episode start streams start_upper_body) for the sides named in `holding`; both hands are already open
            # (hands_open above) and keep that command.
            arms = SIDES if a.get('arms_held') else ()
            for _ in range(int(a.get('attempts', 1))):
                out = walk_to(self, stand, a['yaw_deg'], a['speed_mps'], radius_m=a.get('radius_m'), holding=arms,
                              yaw_tol_deg=a.get('yaw_tol_deg'), final_turn=True,
                              timeout_s=a.get('timeout_s'), slow_from_m=a.get('slow_from_m'),
                              coast_m=a.get('coast_m'), max_walks=a.get('max_walks', 3),
                              slow_speed_mps=a.get('slow_speed_mps'), stall_s=a.get('stall_s'))
                tries.append(out)
                if not out.get('stalled'):
                    break
            self.record['approach'] = dict(tries[-1], attempts=len(tries), tries=tries)
            moved = float(np.linalg.norm(self.box()[0] - centre))
            if moved > .003:  # a swinging foot must not touch the carton (89-107 N kicks)
                raise ExpertFailure(f'carton moved {moved*1000:.1f} mm during the approach')
            yaw = self.robot.yaw()
            self.forward = np.array([math.cos(yaw), math.sin(yaw), 0.])
            self.left = np.array([-math.sin(yaw), math.cos(yaw), 0.])
        centre, _ = self.box()
        self._box0 = centre.copy()
        self.record['box_start'] = centre.tolist()
        W = e['carton']['width_m']/2
        g = e['grip']

        self.stage = 'ready'
        r = e['ready']
        p, _ = self.robot.pelvis_pose()
        hands = self.palm_goals(np.r_[p[:2], 0.] + r['forward_m']*self.forward, r['halfwidth_m'], r['height_m'], 0.)
        self.record['ready'] = move_hands(self, {s: (h[0], h[1].as_matrix()) for s, h in hands.items()}, r['move_s'],
                                          points_h={s: h[2] for s, h in hands.items()}, mode=0, settle_s=.3)

        if e.get('probe_kneel'):
            return self._probe_kneel(e['probe_kneel'])

        # the hinge: the feet planted as measured now, the COM over them (a little forward)
        root0, q0 = self._measured_root_q()
        ik = self._ik()
        ik.set(root0, q0)
        self._feet = {b: ik.pose(b) for b in FEET}
        mid = np.mean([pos[:2] for pos, _ in self._feet.values()], axis=0)
        self._com_xy = mid + e['com_forward_m']*self.forward[:2]
        self.record['ankle_to_box_m'] = float((centre[:2] - mid) @ self.forward[:2])

        pre = W + g['open_gap_m']
        # the palms' systematic landing offset (SONIC's arm compliance and crouch, 18 runs: the left 7 cm forward, the
        # right 10 cm out, both 2-4 cm high) taken out in the descent itself, so the aim's check passes without re-aims
        # (decisive, no repeated hesitation)
        prior = {}
        for side in SIDES:
            out, fwd, up = e.get(f'expected_aim_error_{side}_m') or (0., 0., 0.)
            prior[side] = -(out*SIGN[side]*self.left + fwd*self.forward + np.array([0., 0., up]))
        keys = [self._key(k, centre, pre, prior) for k in e['descent']]
        roots, bodies, phases = self._reference(root0, q0, keys, 'descent')
        play_reference(self, roots, self._compensate(bodies), phases, names_ik=BODY_JOINTS)
        # (curled during the descent or the aim, a finger touched the carton and moved it)
        self.control_period(self._periods(e['descent_settle_s']))
        moved = float(np.linalg.norm(self.box()[0] - self._box0))
        self.record['box_moved_before_clamp_m'] = moved
        if moved > .003:
            raise ExpertFailure(f'carton moved {moved*1000:.1f} mm before the clamp')

        # aim: measure each open palm against its pre-clamp goal and re-aim by that offset (SONIC's crouch keeps the
        # pelvis a few cm above the reference); the palms stay outside the walls. Clamp only from a verified aim.
        a = e['aim']
        self._hold_pose = (np.asarray(roots[-1], float), np.asarray(bodies[-1], float))  # aim moves only the arms
        bias = {side: prior[side].copy() for side in SIDES}
        target = self.palm_goals(centre, pre, g['z_offset_m'], g['fingers_pitch_deg'])
        aims = []
        def misses(errors):  # (lateral, forward, vertical) beyond tolerance, per side
            out = {}
            for side, v in errors.items():
                err = np.asarray(v['error_m'])
                out_ = SIGN[side]*float(err @ self.left)  # + outward, away from the wall: the force loop closes it
                out[side] = np.array([out_ < -a['lateral_tolerance_m'] or out_ > a['outward_tolerance_m'],
                                      abs(err @ self.forward) > a['forward_tolerance_m'], abs(err[2]) > a['tolerance_m']])
            return out

        for attempt in range(a['max_moves'] + 1):
            errors = self._palm_errors(target)
            miss = misses(errors)
            aims.append(dict(bias={k: v.round(4).tolist() for k, v in bias.items()}, errors=errors,
                             miss={k: v.tolist() for k, v in miss.items()}))
            if not any(m.any() for m in miss.values()) or attempt == a['max_moves']:
                break
            self.stage = 'aim'
            for side in SIDES:
                err = np.asarray(errors[side]['error_m'])
                lateral = err @ self.left
                step = err - (0. if miss[side][0] else lateral)*self.left  # leave an in-tolerance lateral offset
                # damped: each whole-body re-aim also moves the body, so full steps oscillate
                bias[side] = np.clip(bias[side] - a.get('gain', 1.)*step, -a['max_bias_m'], a['max_bias_m'])
            spec = dict(a, phase='aim')
            roots, bodies, phases = self._reference(roots[-1], bodies[-1], [self._key(spec, centre, pre, bias)],
                                                    f'aim{attempt}')
            play_reference(self, roots, self._compensate(bodies), phases, names_ik=BODY_JOINTS)
            self.control_period(self._periods(a['settle_s']))
        self.record['aim'] = aims
        self._aim_bias = bias
        if any(m.any() for m in miss.values()):
            raise ExpertFailure(f'open palms not aimed at the walls: {aims[-1]["errors"]}')
        moved = float(np.linalg.norm(self.box()[0] - self._box0))
        if moved > .003:
            raise ExpertFailure(f'carton moved {moved*1000:.1f} mm while aiming')
        if e.get('stop_after') == 'descent':
            return

        # pre-shape (four fingers slightly curled, 20-30 %, no fist, thumb not rotated): set while the
        # palms are still outside the walls, verified on the measured finger joints, then the palms move in
        shape = np.asarray(g['hand_command'], float)
        self.stage = 'preshape'
        self.robot.set_hands(left=shape, right=shape)
        from humanoid_newton.env.robot import inspire_to_sim
        goal = inspire_to_sim(shape)
        for _ in range(self._periods(1.0)):
            self.control_period(1)
            q = self.robot.hand_q_rad()
            if max(float(np.abs(q[side] - goal).max()) for side in SIDES) < .05:
                break
        self.record['preshape_residual_rad'] = max(float(np.abs(self.robot.hand_q_rad()[side] - goal).max())
                                                   for side in SIDES)
        # clamp: force control per hand on the held crouch. Each period every palm moves in along the wall normal at a
        # rate set by (target - measured inward force) and its arm is re-solved on the commanded body; done when both
        # hands hold the target. Hands stay fully open throughout.
        self.stage = 'clamp'
        inward = self._force_clamp(roots[-1], bodies[-1], target, g)
        self.record['clamp'] = dict(inward_m=inward, hands=self.samples[-1]['hand_N'],
                                    pads=self.samples[-1]['pad_N'], other_hand=self.samples[-1]['other_hand_N'])
        if not self.pads_loaded(g['lift_force_N'], periods=5):
            raise ExpertFailure(f'open hands not loaded for the lift: {self.samples[-1]["hand_N"]}')
        if e.get('stop_after') == 'clamp':
            return
        roots, bodies = roots[[-1]], self._clamp_body[None]
        frame = 0

        # lift: the carton's centre up and in toward the body, the same squeeze; positions relative to the feet
        frame = min(frame, len(roots) - 1)
        self._hold_pose = (np.asarray(roots[frame], float), np.asarray(bodies[frame], float))
        lift_from = self.box()[0]
        self.record['lift_from'] = lift_from.tolist()
        keys = []
        for spec in e['lift']:
            if 'rise_m' in spec:  # from where it stands now (measured): straight up, optionally drawn back
                c = lift_from + [0., 0., spec['rise_m']] - spec.get('draw_m', 0.)*self.forward
            else:
                c = np.r_[mid, 0.] + spec['box_forward_m']*self.forward + [0., 0., spec['box_z_m']]
            # the lateral offset keeps the squeeze; the carton itself carries the vertical one
            # each hand keeps the lateral position the force loop found (its offset from the open pre-clamp)
            keys.append(self._key(spec, c, pre, {k: (v @ self.left)*self.left - inward[k]*SIGN[k]*self.left
                                                 for k, v in bias.items()}))
        # the hug: the drawn-in carton may rest against the shins/knees (no clearance plane for the lift)
        roots, bodies, phases = self._reference(roots[frame], bodies[frame], keys, 'lift',
                                                knee_clearance_m=e.get('lift_knee_clearance_m'))
        travel = dict(inward)
        self._stream_squeezing(roots, bodies, phases, travel, inward, g)
        self.record['lift_travel_m'] = dict(travel)
        # the grip's lateral offsets as scalars along the robot's left axis: they turn with the robot
        self._grip = dict(pre=pre, travel=dict(travel),
                          lateral={k: float(v @ self.left) - inward[k]*SIGN[k] for k, v in bias.items()})
        self.stage = 'hold'
        self.robot.end_motion(upper_body=self._compensate(self._held_body))  # (handing over the stream's own arm
        # pose instead collapsed the grip at the switch)
        self._carry_arms_begin()
        from humanoid_newton.env.robot import heading_vector
        facing = heading_vector(self.robot.yaw())
        for _ in range(self._periods(e['hold_s'])):  # SONIC back on its planner, the arm loop holding the grip
            self.robot.command(mode=0, facing=facing, upper_body=self._carry_arms())
            self.control_period(1)
        c, _ = self.box()
        self.record['lifted'] = dict(box=c.tolist(), rise_m=float(c[2] - self._box0[2]),
                                     hands=self.samples[-1]['hand_N'])
        if c[2] - self._box0[2] < .15:
            raise ExpertFailure(f'carton not lifted: rise {100*(c[2]-self._box0[2]):.1f} cm')
        if e.get('stop_after') == 'lift':
            return
        self._place(e)

    def _carry_arms_begin(self):
        """Capture both palm goals in the pelvis frame (from the commanded arms on the measured body) for the carry."""
        kin, robot = kinematics(self), self.robot
        q = commanded_body(self)
        base = np.asarray(robot.obs['floating_base_pose'], float)
        kin.set(base, dict(zip(robot.names, q)))
        pelvis_p, pelvis_r = kin.body_pose('pelvis')
        pelvis_r = self._heading_frame(pelvis_r)
        self._carry = dict(q=q, travel=dict(self._grip['travel']), travel0=dict(self._grip['travel']), hands={},
                           lift=getattr(self, '_carry', {}).get('lift', 0.),
                           box_z=getattr(self, '_carry', {}).get(
                               'box_z', float(self.box()[0][2]) + self.config['expert']['grip'].get('carry_raise_m', 0.)))
        for side in SIDES:
            hp, hr = kin.hand_pose(side)
            pad = hp + hr @ palm_surface(side)['point_h']
            self._carry['hands'][side] = (pelvis_r.T @ (pad - pelvis_p), pelvis_r.T @ hr)

    @staticmethod
    def _heading_frame(rotation):
        """The yaw-only part of a 3x3 rotation: the carry holds the palms in the pelvis' heading frame, not its full
        frame - the pelvis pitch at the planner switch and in the walk turned the hands with it and tipped the carton
        30-60 deg front-up."""
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        return Rotation.from_euler('z', yaw).as_matrix()

    def _carry_arms(self, *_):
        """One period of the carry's arm loop: the palm goals held in the pelvis frame, squeezed in by the force loop
        (carry_force_N), arms re-solved on the measured body. Returns the 29-joint upper-body command."""
        g, c = self.config['expert']['grip'], self._carry
        kin, robot = kinematics(self), self.robot
        names = list(robot.names)
        # a faster loop on SONIC's planner arms: the grip decayed 16 -> 9 N in 0.3 s after the switch
        self._squeeze_update(c['travel'], getattr(self, '_carry_force_N', None) or g['carry_force_N'],
                             dict(g, force_gain_mps_per_N=g.get('carry_force_gain_mps_per_N', g['force_gain_mps_per_N']),
                                  approach_mps=g.get('carry_force_gain_mps_per_N', g['force_gain_mps_per_N'])*g['carry_force_N']))
        # one shared squeeze, as in the lift and place streams: the per-hand loops pushed the carton 12 cm sideways in
        # the walk, onto the trolley's handle (left 52 N, right 0 N; the trolley moved 12 mm)
        if g.get('symmetric_squeeze'):
            shared = float(np.mean([c['travel'][side] - c['travel0'][side] for side in SIDES]))
            for side in SIDES:
                c['travel'][side] = c['travel0'][side] + shared
        # capped near the lift's squeeze: during the turn the curled fingers carry the carton (their force is not
        # palm-inward), the loop read ~0 N and drove the arms 0.6-1.1 rad into the walls; the stiff stream at the
        # place start then squeezed 30-40 N and popped the carton up
        for side in SIDES:
            c['travel'][side] = min(c['travel'][side], c['travel0'][side] + g.get('carry_max_extra_m', .05))
        base = np.asarray(robot.obs['floating_base_pose'], float)
        body = np.asarray(robot.obs['body_q'], float).copy()
        q = c['q']
        for side in SIDES:  # the arms as commanded, the rest as measured
            for name in [n for n in names if n.startswith(side + '_') and ('shoulder' in n or 'elbow' in n or 'wrist' in n)]:
                body[names.index(name)] = q[names.index(name)]
        kin.set(base, dict(zip(names, body)))
        pelvis_p, pelvis_r = kin.body_pose('pelvis')
        pelvis_r = self._heading_frame(pelvis_r)
        left = pelvis_r[:, 1]  # the heading's left axis
        limit = g.get('carry_joint_rate_rad_s', 1.)*CONTROL_STEPS*self.scene.dt_s
        # height loop: the planner's compliant arms let the carton sag 8-10 cm after the switch, onto the swinging
        # thighs and knees (40-107 N), and SONIC stepped in place; the palms rise to hold its lift height
        dt = CONTROL_STEPS*self.scene.dt_s
        c['lift'] = float(np.clip(c['lift'] + g.get('carry_height_gain_per_s', 0.)*(c['box_z'] - float(self.box()[0][2]))*dt,
                                  0., g.get('carry_max_lift_m', 0.)))
        for side in SIDES:
            local_p, local_r = c['hands'][side]
            goal = pelvis_p + pelvis_r @ local_p - SIGN[side]*(c['travel'][side] - c['travel0'][side])*left \
                + [0., 0., c['lift']]
            sol, _, _ = arm_ik(kin, base, body, names, side, goal, pelvis_r @ local_r,
                               point_h=palm_surface(side)['point_h'], iterations=20,
                                 joint_min=self._wrist_bounds()[0], joint_max=self._wrist_bounds()[1])
            for name, value in sol.items():
                j = names.index(name)
                # rate-limited: a jump of the per-period solution released the carton in 0.15 s
                q[j] = q[j] + float(np.clip(value - q[j], -limit, limit))
                body[j] = q[j]
        return self._compensate(q)

    def _carry_turn(self, yaw_deg, rate_deg_s, tol_deg, timeout_s):
        """Turn in place (SONIC idle facing ramped at rate_deg_s) with the carry arm loop on; returns the yaw error."""
        from humanoid_newton.env.robot import heading_vector, wrap_angle
        robot = self.robot
        dt = CONTROL_STEPS*self.scene.dt_s
        facing = robot.yaw()
        goal = math.radians(yaw_deg)
        calm = 0
        for _ in range(self._periods(timeout_s)):
            # ramp the commanded facing to the goal, then keep it ahead of the measured heading by the remaining
            # error (SONIC stops a turn short: 8-10 deg)
            lead = goal + .8*float(np.clip(wrap_angle(goal - robot.yaw()), -.35, .35))  # near the goal only (an
            # unclamped lead crossed +-180 deg and turned the robot the wrong way)
            step = wrap_angle(lead - facing)
            facing += float(np.clip(step, -math.radians(rate_deg_s)*dt, math.radians(rate_deg_s)*dt))
            robot.command(mode=0, facing=heading_vector(facing), upper_body=self._carry_arms())
            self.control_period(1)
            error = math.degrees(wrap_angle(goal - robot.yaw()))
            calm = calm + 1 if abs(error) < tol_deg and np.linalg.norm(robot.base_velocity()[:2]) < .05 else 0
            if calm*dt >= .4:
                break
        return error

    def deck_target(self):
        """The carton centre placed on the trolley deck: the deck centre plus the configured offset, resting on top."""
        e = self.config['expert']
        cart, rotation = self._body(e['trolley'])
        target = cart + rotation.apply(e['place']['deck_offset_m'])
        target[2] = cart[2] + e['deck_top_m'] + e['carton']['height_m']/2
        return target

    def _place(self, e):
        p, g = e['place'], e['grip']
        target = self.deck_target()
        self.record['deck_target'] = target.tolist()
        # carry: walk with both arms held (SONIC's slow walk), stopping where the carton is ankle_to_box ahead
        self.stage = 'carry'
        yaw = math.degrees(math.atan2(self.forward[1], self.forward[0]))
        if p.get('turn_to_deck'):  # face the deck centre from where the robot stands (no step-up: SONIC would not
            pelvis = np.asarray(self.robot.pelvis_pose()[0])[:2]  # stride forward right after the turn)
            yaw = math.degrees(math.atan2(target[1] - pelvis[1], target[0] - pelvis[0]))
            self.record['carry_turn_goal_deg'] = yaw
            self.record['carry_turn'] = self._carry_turn(yaw, p['turn_rate_deg_s'], p['yaw_tol_deg'],
                                                         p.get('turn_timeout_s', 8.))
            rad = math.radians(yaw)
            self.forward = np.array([math.cos(rad), math.sin(rad), 0.])
            self.left = np.array([-math.sin(rad), math.cos(rad), 0.])
        elif p.get('turn_deg'):  # turn in place toward the trolley first (short steps; the legs stay clear of the carton)
            yaw += p['turn_deg']
            self.record['carry_turn'] = self._carry_turn(yaw, p['turn_rate_deg_s'], p['yaw_tol_deg'],
                                                         p.get('turn_timeout_s', 8.))
            rad = math.radians(yaw)
            self.forward = np.array([math.cos(rad), math.sin(rad), 0.])
            self.left = np.array([-math.sin(rad), math.cos(rad), 0.])
        stand = target[:2] - (p['ankle_to_box_m'] - p['pelvis_ahead_of_ankles_m'])*self.forward[:2]
        offset = float(np.linalg.norm(stand - np.asarray(self.robot.pelvis_pose()[0])[:2]))
        self.record['carry_stance_offset_m'] = offset
        from humanoid_newton.env.robot import heading_vector
        facing = heading_vector(math.radians(yaw))
        ahead = float((stand - np.asarray(self.robot.pelvis_pose()[0])[:2]) @ self.forward[:2])
        self.record['carry_step_m'] = ahead
        if p.get('walk_straight'):
            # straight ahead on the present heading: aiming at the deck centre from a stance a few cm aside made SONIC
            # turn first and step in place with the carton (0-6 cm in 8.5 s); the place clamps the rest
            yaw = math.degrees(self.robot.yaw())
            rad = math.radians(yaw)
            self.forward = np.array([math.cos(rad), math.sin(rad), 0.])
            self.left = np.array([-math.sin(rad), math.cos(rad), 0.])
            # aimed past the stance: SONIC's walk with the carton stops short (0.21-0.30 of 0.37-0.41 m)
            stand = np.asarray(self.robot.pelvis_pose()[0])[:2] + (ahead + p.get('walk_extra_m', 0.))*self.forward[:2]
            facing = heading_vector(rad)
        elif p.get('walk_square'):
            # square to the deck's long side, on the stance in front of the deck target, the heading held (no turn to
            # the travel direction): the straight walk veered 5-20 cm west and 3-10 deg
            cart_r = self._body(e['trolley'])[1]
            normal = -cart_r.apply([0., 1., 0.])  # trolley +y points at the robot (yaw 180)
            rad = math.atan2(normal[1], normal[0])
            yaw = math.degrees(rad)
            self.forward = np.array([math.cos(rad), math.sin(rad), 0.])
            self.left = np.array([-math.sin(rad), math.cos(rad), 0.])
            stand = target[:2] - (p['ankle_to_box_m'] - p['pelvis_ahead_of_ankles_m'])*self.forward[:2]
            ahead = float((stand - np.asarray(self.robot.pelvis_pose()[0])[:2]) @ self.forward[:2])
            facing = heading_vector(rad)
        if ahead > p.get('walk_if_over_m', 0.):
            # the short step-up: SONIC's walk_to with the arms simply held (with an arm command every period, or a
            # hand-rolled mode-1 command, SONIC stepped in place: 0-3 cm in 5 s; held arms walked)
            # squeeze harder first: walk_to holds the arms as last commanded (a per-period arm command re-plans SONIC's
            # gait into stepping in place) and the walk's bounce loosened a 20 N grip to 0-12 N and tipped
            # the carton 47 deg
            self._carry_force_N = p.get('walk_grip_force_N')
            for _ in range(self._periods(p.get('walk_grip_s', 0.))):
                self.robot.command(mode=0, facing=facing, upper_body=self._carry_arms())
                self.control_period(1)
            self._carry_force_N = None
            self.record['walk_grip_N'] = self.samples[-1]['hand_N']
            start = np.asarray(self.robot.pelvis_pose()[0])[:2].copy()
            # the grip refreshed every walk_arm_every_s while walking (held arms loosened in the steps and the carton
            # dropped in ~1 of 3 walks; an arm command every period re-planned SONIC's gait into stepping in place)
            every = p.get('walk_arm_every_s')
            if every:
                self._carry_arms_begin()
                walk_arm_state = dict(next=self.scene.sim_time_s + every)
                def walk_arm(_distance):
                    if self.scene.sim_time_s < walk_arm_state['next']:
                        return None
                    walk_arm_state['next'] = self.scene.sim_time_s + every
                    return self._carry_arms()
            else:
                walk_arm = None
            self.record['carry_walk'] = walk_to(self, stand, yaw, p['speed_mps'], holding=SIDES, radius_m=p['radius_m'],
                                                arm=walk_arm,
                                                yaw_tol_deg=p['yaw_tol_deg'], open_cmd=None,
                                                max_walks=p.get('walk_max', 1), face_travel=not p.get('walk_square'),
                                                final_turn=False, timeout_s=p['step_timeout_s'],
                                                coast_m=p.get('coast_m'), slowdown_per_s=p.get('slowdown_per_s', 1.2))
            # walk again for the rest: SONIC's carton walk stops short (0.21-0.30 of 0.37 m) and the box went down
            # 13-22 cm off the deck centre
            retries = []
            for _ in range(p.get('walk_retries', 0)):
                short = float((stand - np.asarray(self.robot.pelvis_pose()[0])[:2]) @ self.forward[:2]) \
                    - p.get('walk_extra_m', 0.)
                if short < p.get('walk_retry_over_m', .05):
                    break
                self._carry_arms_begin()
                self._carry_force_N = p.get('walk_grip_force_N')
                for _ in range(self._periods(.4)):
                    self.robot.command(mode=0, facing=facing, upper_body=self._carry_arms())
                    self.control_period(1)
                self._carry_force_N = None
                retries.append(dict(short_m=round(short, 3), walk=walk_to(
                    self, stand, yaw, p['speed_mps'], holding=SIDES, radius_m=p['radius_m'],
                    yaw_tol_deg=p['yaw_tol_deg'], open_cmd=None, max_walks=1, face_travel=not p.get('walk_square'),
                    final_turn=False, timeout_s=p['step_timeout_s'])))
            self.record['carry_walk_retries'] = retries
            moved = float((np.asarray(self.robot.pelvis_pose()[0])[:2] - start) @ self.forward[:2])
            self._carry_arms_begin()  # resume the loop from the held arms
            self.record['carry_step_moved_m'] = moved
        for _ in range(self._periods(p['settle_s'])):  # stop and settle, the grip held
            self.robot.command(mode=0, facing=facing, upper_body=self._carry_arms())
            self.control_period(1)
        self.control_period(self._periods(p['settle_s']))
        c, _ = self.box()
        if c[2] < self._box0[2] + .15:
            raise ExpertFailure(f'carton dropped while carrying: centre z {c[2]:.2f} m')
        # lower onto the deck: re-planned from the measured stance, the force loop holding the grip
        root0 = np.asarray(self.robot.obs['floating_base_pose'], float).copy()
        # the commanded body (the carry arms): starting from the measured arms or the lift's last arms
        # let the palms off the walls and the carton dropped; the carry squeeze is capped instead
        q0 = commanded_body(self)
        self.record['place_start_travel_m'] = {k: round(v, 4) for k, v in self._carry['travel'].items()}
        ik = self._ik()
        ik.set(root0, q0)
        self._feet = {b: ik.pose(b) for b in FEET}
        mid = np.mean([pos[:2] for pos, _ in self._feet.values()], axis=0)
        self._com_xy = mid + e['com_forward_m']*self.forward[:2]
        # where the carton goes: straight ahead at the pickup reach, clamped so its centre of mass stays com_margin_m
        # inside the deck (a slight overhang is allowed); aiming at the deck centre from a stance the turn drifted
        # left a 0.55 m reach and the carton toppled
        cart, cart_r = self._body(e['trolley'])
        reach = np.r_[mid + p['ankle_to_box_m']*self.forward[:2], target[2]]
        local = cart_r.inv().apply(reach - cart)
        half = np.asarray(e['deck_size_m'])/2 - p['com_margin_m']
        local[:2] = np.clip(local[:2], -half, half)
        # centred along the deck's long axis: 16 cm off (the walk's lateral drift) put a hand over the deck and its
        # fingers struck it at the release (492 N; the trolley moved 7.8 cm, the carton was pushed off)
        long_limit = p.get('long_offset_limit_m')
        if long_limit is not None:
            centre = float(p['deck_offset_m'][0])  # around the configured deck target (clear of the handle)
            local[0] = float(np.clip(local[0], centre - long_limit, centre + long_limit))
        # the depth onto the deck fixed from its near edge (trolley +y faces the robot): taken from the feet, a walk
        # that overshot pushed the carton 29 cm past the edge and the robot leaned in further; its foot then met the
        # trolley on the stand-up (220 N)
        depth = p.get('depth_past_edge_m')
        if depth is not None:
            local[1] = float(e['deck_size_m'][1])/2 - depth
        target = cart_r.apply(local) + cart
        target[2] = cart[2] + e['deck_top_m'] + e['carton']['height_m']/2
        self.record['place_target'] = target.tolist()
        self._box0 = target.copy()  # the knee plane now stands at the placed carton's near face
        self.record['place_ankle_to_box_m'] = float((target[:2] - mid) @ self.forward[:2])
        keys = []
        for spec in p['keys']:
            c = target + [0., 0., spec['above_m']]
            keys.append(self._key(spec, c, self._grip['pre'],
                                  {k: v*self.left for k, v in self._grip['lateral'].items()}))
        roots, bodies, phases = self._reference(root0, q0, keys, 'place')
        travel = dict(self._carry['travel'])
        # stop lowering once the deck carries the carton: lowered on, the palms slid down its walls and the fingers
        # struck the deck (964 N, the trolley moved 3 cm)
        def landed():
            rows = self.samples[-3:]
            if not (len(rows) == 3 and all(r.get('deck_N', 0.) > p.get('landed_deck_N', 6.) for r in rows)):
                return False
            # and the bottom down on it: the deck force alone fired on the deck's edge 5.5 cm up
            return self._deck_evidence()['bottom_above_deck_m'] < p.get('landed_bottom_m', .02)
        self._side_target, self._side_shift = np.asarray(target, float), 0.
        self._relax_N = p.get('deck_relax_N')
        try:
            stopped = self._stream_squeezing(roots, bodies, phases, travel, dict(self._grip['travel']), g, stop=landed)
        finally:
            self._relax_N = None
        self.record['place_side_shift_m'] = round(self._side_shift, 3)
        self._side_target = None
        roots, bodies = roots[:stopped + 1], bodies[:stopped + 1]
        self.control_period(self._periods(p['support_settle_s']))
        self.record['set_down'] = self._deck_evidence()  # still held: the hands share the load
        if self.record['set_down']['bottom_above_deck_m'] > .03:
            raise ExpertFailure(f'carton not down on the deck: {self.record["set_down"]}')
        # release: both arms open sideways off the walls (the body held), then SONIC stands, then the ready arms
        self.stage = 'release_open'
        from humanoid_newton.env.robot import HAND_OPEN
        self.robot.set_hands(left=HAND_OPEN, right=HAND_OPEN)  # the fingers open as the arms open
        self._hold_pose = (np.asarray(roots[-1], float), np.asarray(bodies[-1], float))
        # open until both hands are measured clear of the carton (the arm compliance swallowed an 8 cm opening and the
        # withdraw dragged the carton off the deck); never withdraw from a hand still in contact
        c, _ = self.box()
        body = self._held_body
        for attempt, open_m in enumerate(p['open_steps_m']):
            # whole-body: the body rises a little as the arms open (with the body held, the open goal was out of reach
            # and the hands kept pressing)
            # release as a plain clamp opening - the arms solved on from the clamp (steady),
            # not re-searched (the search turned the forearms inward)
            spec = dict(s=p['open_s'], phase='release_open', steady=True, hand_up_m=p['open_up_m'],
                        pelvis_z=p['open_pelvis_z'], torso_pitch=p['open_torso_pitch'],
                        wrist_limits_rad=p.get('release_wrist_limits_rad'))
            roots, bodies, phases = self._reference(roots[-1], body, [
                self._key(spec, c, e['carton']['width_m']/2 + p.get('release_gap_m', g['open_gap_m']) + open_m,
                          # the left hand (no handle on its side) opens further out: its fingers held the wall
                          # and dragged the set carton 30 deg
                          {'left': p.get('left_out_m', 0.)*self.left,
                           # the right hand (beside the trolley handle) opens back toward the robot and up, not
                           # outward into the handle post (113-289 N)
                           'right': -p.get('right_back_m', 0.)*self.forward + [0., 0., p.get('right_up_m', 0.)]
                                    + p.get('right_in_m', 0.)*self.left})],
                f'release{attempt}')
            play_reference(self, roots, self._compensate(bodies), phases, names_ik=BODY_JOINTS)
            body = bodies[-1]
            # done once both hands are clear for 0.3 s, within clear_wait_s: a fixed 0.5 s window failed on one 40 ms
            # fingertip flicker (5-10 N) that reset the count (b6_s300/s305, p1_s1000)
            clear = 0
            for _ in range(self._periods(p.get('clear_wait_s', .5))):
                self.control_period(1)
                clear = clear + 1 if sum(self.samples[-1]['hand_N'].values()) + sum(
                    self.samples[-1]['other_hand_N'].values()) < p.get('clear_N', 0.) + 1e-9 else 0
                if clear*CONTROL_STEPS*self.scene.dt_s >= .3:
                    break
            if clear*CONTROL_STEPS*self.scene.dt_s >= .3:
                break
        self.record['release_open_m'] = open_m
        if clear*CONTROL_STEPS*self.scene.dt_s < .3:
            raise ExpertFailure(f'hands not clear of the carton after opening {open_m} m: {self.samples[-1]["hand_links"]}')
        self.control_period(self._periods(p['support_settle_s']))
        support = self._deck_evidence()  # the palms off the walls: the deck alone carries it
        self.record['placed'] = support
        if not support['supported']:
            raise ExpertFailure(f'carton not supported by the deck after release: {support}')
        # withdraw: a streamed rise to standing (the empty hands up and back to the ready pose, wide of the carton),
        # then SONIC's planner; switching straight to idle from the stoop tipped the robot
        self.stage = 'withdraw'
        r = e['ready']
        mid = np.mean([pos[:2] for pos, _ in self._feet.values()], axis=0)
        keys = []
        for spec in p['withdraw_keys']:
            hands = self.palm_goals(np.r_[mid, 0.] + spec['hand_forward_m']*self.forward, spec['halfwidth_m'],
                                    spec['hand_z_m'], 0.)
            keys.append((spec['s'], spec['phase'], dict(pelvis_z=spec['pelvis_z'], torso_pitch=spec['torso_pitch'],
                                                         hands=hands, steady=True,
                                                         pelvis_weight=e['pelvis_weight'],
                                                         joint_min={**self._wrist_bounds()[0],
                                                                    **(p.get('withdraw_joint_min') or {})},
                                                         joint_max={**self._wrist_bounds()[1], **(e.get('joint_max') or {})},
                                                         arm_min=self._wrist_bounds()[0],
                                                         arm_max=self._wrist_bounds()[1])))
        roots, bodies, phases = self._reference(roots[-1], bodies[-1], keys, 'withdraw', knee_clearance_m=0.)
        play_reference(self, roots, self._compensate(bodies), phases, names_ik=BODY_JOINTS)
        # SONIC's planner straightens the robot, given the start's upper body (straight waist, ready arms): a streamed
        # final stand-up was solved with the hips and waist bent back and leaned the robot 24-35 deg back
        # (it should just stand up straight)
        self._fall_grace_until = self.scene.sim_time_s + p.get('stand_grace_s', 0.)
        self.robot.end_motion(upper_body=self.start_upper_body() if p.get('stand_with_start_arms')
                              else self._compensate(bodies[-1]))
        self.control_period(self._periods(p['final_s']))
        self.stage = 'done'
        self.record['final'] = self._deck_evidence()
        self.stage = 'done'
        self.record['final'] = self._deck_evidence()

    def _deck_evidence(self):
        e = self.config['expert']
        c, axes = self.box()
        cart, rotation = self._body(e['trolley'])
        local = rotation.inv().apply(c - cart)
        half = np.asarray(e['deck_size_m'])/2
        bottom = c[2] - e['carton']['height_m']/2*axes['up'][2]
        tilt = math.degrees(math.acos(np.clip(axes['up'][2], -1., 1.)))
        rows = self.samples[-10:]
        deck = float(np.median([r.get('deck_N', 0.) for r in rows])) if rows else 0.
        hands = float(max(sum(r['hand_N'].values()) for r in rows)) if rows else 0.
        return dict(centre_in_cart_m=local.round(4).tolist(), com_over_deck=bool(np.all(np.abs(local[:2]) <= half)),
                    bottom_above_deck_m=round(float(bottom - cart[2] - e['deck_top_m']), 4), tilt_deg=round(tilt, 2),
                    deck_N=round(deck, 2), hand_N=round(hands, 2),
                    supported=bool(deck > 3. and abs(bottom - cart[2] - e['deck_top_m']) < .02 and tilt < 6.
                                   and np.all(np.abs(local[:2]) <= half)))

    def _force_clamp(self, root, body, target, g):
        """Per-hand inward force control on the held crouch (see _play). Returns each palm's inward travel (m)."""
        robot, kin = self.robot, kinematics(self)
        names = list(robot.names)
        q = np.asarray(body, float).copy()
        dt = CONTROL_STEPS*self.scene.dt_s
        travel = {side: 0. for side in SIDES}
        dz = {side: 0. for side in SIDES}
        rot = {side: np.zeros(3) for side in SIDES}
        held = 0
        for _ in range(self._periods(g['clamp_timeout_s'])):
            self._squeeze_update(travel, g['clamp_force_N'], g)
            self._height_update(dz, {side: target[side][0][2] for side in SIDES}, g)
            self._orientation_update(rot, {side: target[side][1].as_matrix() for side in SIDES}, g)
            for side in SIDES:
                p, r, point, _ = target[side]
                goal = p - SIGN[side]*travel[side]*self.left + self._aim_bias[side] + [0., 0., dz[side]]
                r_goal = Rotation.from_rotvec(rot[side]).as_matrix() @ r.as_matrix()
                sol, _, _ = arm_ik(kin, root, q, names, side, goal, r_goal, point_h=point, iterations=30,
                                   joint_min=self._wrist_bounds()[0], joint_max=self._wrist_bounds()[1])
                for name, value in sol.items():
                    q[names.index(name)] = value
            robot.command(mode=0, upper_body=self._compensate(q))
            robot.send_command_now()
            self.control_period(1)
            last = self.samples[-1]
            tilt = math.degrees(math.acos(np.clip(last['box_up'][2], -1., 1.)))
            if tilt > g['clamp_max_tilt_deg'] or last['box'][2] - self._box0[2] > g['clamp_max_rise_m']:
                raise ExpertFailure(f'carton disturbed while clamping: tilt {tilt:.1f} deg, '
                                    f'rise {1000*(last["box"][2] - self._box0[2]):.1f} mm')
            held = held + 1 if self.pads_loaded(g['clamp_force_N'], periods=1) else 0
            if held*dt >= g['clamp_hold_s']:
                break
        self._clamp_body = q
        self._clamp_dz = dz
        self._clamp_rot = rot
        return travel

    def _measured_pads(self):
        kin = kinematics(self)
        kin.set(self.robot.obs['floating_base_pose'], dict(zip(self.robot.names, self.robot.obs['body_q'])))
        out = {}
        for side in SIDES:
            hp, hr = kin.hand_pose(side)
            out[side] = hp + hr @ palm_surface(side)['point_h']
        return out

    def _height_update(self, dz, targets_z, g):
        """Integrate each hand's vertical goal correction against its measured pad height (the squeezed hands creep up
        the wall onto the rim otherwise)."""
        dt = CONTROL_STEPS*self.scene.dt_s
        pads = self._measured_pads()
        for side in SIDES:
            dz[side] = float(np.clip(dz[side] + g['height_gain_per_s']*(targets_z[side] - pads[side][2])*dt,
                                     -g['max_height_correction_m'], g['max_height_correction_m']))
        return pads

    def _orientation_update(self, corr, desired, g):
        """Integrate each hand's orientation correction (rotation vector, world) against the measured hand frame: SONIC's
        wrists execute the palm 17-26 deg off about the forward axis under load, turning a planned two-point
        contact into a single heel point."""
        dt = CONTROL_STEPS*self.scene.dt_s
        kin = kinematics(self)
        kin.set(self.robot.obs['floating_base_pose'], dict(zip(self.robot.names, self.robot.obs['body_q'])))
        for side in SIDES:
            _, r = kin.hand_pose(side)
            error = Rotation.from_matrix(np.asarray(desired[side]) @ r.T).as_rotvec()
            c = corr[side] + g['orientation_gain_per_s']*error*dt
            angle = float(np.linalg.norm(c))
            corr[side] = c if angle <= g['max_orientation_rad'] else c*g['max_orientation_rad']/angle

    def _squeeze_update(self, travel, force_N, g):
        """One period of the per-hand inward force loop: each palm's inward travel (m) moves at approach_mps while it
        has no contact, else at force_gain x (force_N - measured inward force), within [0, gap + max_squeeze]."""
        dt = CONTROL_STEPS*self.scene.dt_s
        rows = self.samples[-3:]
        forces = {side: float(np.mean([r['hand_N'][side] for r in rows])) if rows else 0. for side in SIDES}
        touched = self.__dict__.setdefault('_touched', set())
        touched.update(side for side in SIDES if forces[side] > g.get('touch_N', .5))
        for side in SIDES:
            force = forces[side]
            if side not in touched:
                rate = g['approach_mps']
            elif len(touched) < 2:
                rate = 0.  # touched first (latched: contact readings flicker): wait for the other hand instead of
                # sliding the carton across the floor
            else:
                rate = g['force_gain_mps_per_N']*(force_N - force)
            rate = float(np.clip(rate, -g['approach_mps'], g['approach_mps']))
            travel[side] = float(np.clip(travel[side] + rate*dt, 0., g['open_gap_m'] + g['max_squeeze_m']))

    def _stream_squeezing(self, roots, bodies, phases, travel, travel_ref, g, stop=None):
        """play_reference with the force loop kept on: every period each hand of the reference's next frame is moved
        in by (travel - travel_ref) along the wall normal (arm re-solved on that frame's commanded body), travel updated
        from the measured inward force. Returns the last frame."""
        robot, kin = self.robot, kinematics(self)
        names = list(robot.names)
        point = {side: palm_surface(side)['point_h'] for side in SIDES}
        last = len(phases) - 1
        robot.stream_motion(roots, self._compensate(bodies))
        dz = dict(getattr(self, '_clamp_dz', {side: 0. for side in SIDES}))
        level = 0.  # rad about the robot's left axis, raising the carton's front against its measured pitch
        roll = 0.  # rad about the robot's forward axis, against its measured sideways tilt
        rot = {side: np.asarray(v, float).copy() for side, v in
               getattr(self, '_clamp_rot', {side: np.zeros(3) for side in SIDES}).items()}
        dt = CONTROL_STEPS*self.scene.dt_s
        self.record.setdefault('level', [])
        k = 0
        while True:
            q = np.asarray(bodies[k], float).copy()
            kin.set(roots[k], dict(zip(names, q)))
            planned = {}
            for side in SIDES:
                hp, hr = kin.hand_pose(side)
                planned[side] = (hp + hr @ point[side], hr)
            centre, axes = self.box()
            # sideways feedback (place only): both palms shift together toward the target, the measured carton centre
            # being where the arms' compliance actually holds it (planned 10-14 cm, it landed at 4-27 cm)
            side_target = getattr(self, '_side_target', None)
            # frozen once the carton is within side_freeze_m of the deck: shifted on after touchdown it dragged the
            # trolley 3.6 cm
            if side_target is not None and self._deck_evidence()['bottom_above_deck_m'] > g.get('side_freeze_m', .03):
                err = float((side_target - centre) @ self.left)
                self._side_shift = float(np.clip(getattr(self, '_side_shift', 0.) + g.get('side_gain_per_s', 0.)*err*dt,
                                                 -g.get('max_side_shift_m', .12), g.get('max_side_shift_m', .12)))
            shift = getattr(self, '_side_shift', 0.)*self.left if side_target is not None else np.zeros(3)
            # + level lifts the front (a + turn about left lowers it); + roll turns the top toward the right
            turn = Rotation.from_rotvec(roll*self.forward)*Rotation.from_rotvec(-level*self.left)
            for side in SIDES:
                hp, hr = planned[side]
                goal = hp - SIGN[side]*(travel[side] - travel_ref[side])*self.left + [0., 0., dz[side]] + shift
                goal = centre + turn.apply(goal - centre)
                hr = turn.as_matrix() @ hr
                planned[side] = (planned[side][0], hr)  # the desired hand frame for the orientation loop
                hr = Rotation.from_rotvec(rot[side]).as_matrix() @ hr
                sol, _, _ = arm_ik(kin, roots[k], q, names, side, goal, hr, point_h=point[side], iterations=25,
                                   joint_min=self._wrist_bounds()[0], joint_max=self._wrist_bounds()[1])
                for name, value in sol.items():
                    q[names.index(name)] = value
            robot.command(mode=0, upper_body=self._compensate(q))
            robot.send_command_now()
            self.control_period(1)
            frame = robot.motion_frame()
            self.stage = phases[min(frame, last)]
            # the deck relax (place only): once the deck bears on the carton the squeeze eases so a carton tilted in
            # the palms pivots level on the deck instead of resting on one edge 3-10 cm up (b1_s304/s307)
            relax = getattr(self, '_relax_N', None)
            force = g['carry_force_N']
            if relax is not None and self.samples and self.samples[-1].get('deck_N', 0.) > g.get('relax_deck_N', 4.):
                force = relax
            self._squeeze_update(travel, force, g)
            # one shared squeeze: two independent per-hand loops on the hanging carton walked it sideways in the hands
            # (5-12 cm while lowering)
            if g.get('symmetric_squeeze'):
                shared = float(np.mean([travel[side] - travel_ref[side] for side in SIDES]))
                for side in SIDES:
                    travel[side] = travel_ref[side] + shared
            self._height_update(dz, {side: planned[side][0][2] for side in SIDES}, g)
            self._orientation_update(rot, {side: planned[side][1] for side in SIDES}, g)
            up = self.box()[1]['up']
            pitch = math.atan2(float(up @ self.forward), float(up[2]))  # + front down
            level = float(np.clip(level + g['level_gain_per_s']*pitch*dt, -g['max_level_rad'], g['max_level_rad']))
            side_tilt = math.atan2(float(up @ self.left), float(up[2]))  # + top toward the robot's left
            roll = float(np.clip(roll + g['level_gain_per_s']*side_tilt*dt, -g['max_level_rad'], g['max_level_rad']))
            self.record['level'].append((round(self.scene.sim_time_s, 2), round(math.degrees(pitch), 2),
                                         round(math.degrees(level), 2), round(math.degrees(side_tilt), 2),
                                         round(math.degrees(roll), 2)))
            if stop is not None and stop():  # e.g. the deck carries the carton: no lowering past it
                self.record.setdefault('stream_stopped', []).append((round(self.scene.sim_time_s, 2), phases[min(frame, last)]))
                # hold this frame (a held two-frame stream): switching SONIC to its planner in the stoop tipped the
                # robot
                hold = min(frame, last)
                self.robot.stream_motion(np.repeat(np.asarray(roots[hold:hold + 1], float), 2, axis=0),
                                         self._compensate(np.repeat(np.asarray(bodies[hold:hold + 1], float), 2, axis=0)))
                self._held_body = q
                self._stream_last = np.asarray(bodies[min(frame, last)], float).copy()
                return min(frame, last)
            if frame >= last:
                self._held_body = q
                # SONIC tracks the stream reference's arms while streaming (its targets equal bodies[k], not the
                # per-period command): hand THAT pose to the planner, or the squeeze vanishes at the switch
                self._stream_last = np.asarray(bodies[last], float).copy()
                return last
            k = min(frame + 1, last)

    def _probe_kneel(self, holds):
        """Posture probe: SONIC's native modes with the held ready arms and a waist lean; measured geometry per hold."""
        names = list(self.robot.names)
        q = np.asarray(self.robot.held_command()['upper_body'][0], float)
        q29 = np.asarray(self.robot.obs['body_q'], float).copy()
        for n, v in zip(UPPER_BODY, q):
            q29[names.index(n)] = v
        kin = kinematics(self)
        self.record['probe'] = []
        for hold in holds:
            self.stage = f"probe_m{hold['mode']}_w{hold.get('waist_pitch', 0.):.2f}"
            q29[names.index('waist_pitch_joint')] = hold.get('waist_pitch', 0.)
            self.robot.command(mode=hold['mode'], height=hold.get('height'), upper_body=q29.copy())
            self.control_period(self._periods(hold['s']))
            kin.set(self.robot.obs['floating_base_pose'], dict(zip(names, self.robot.obs['body_q'])))
            row = dict(hold=hold, t=self.scene.sim_time_s,
                       base=np.asarray(self.robot.obs['floating_base_pose']).round(4).tolist())
            for link in ('pelvis', 'torso_link', 'left_knee_link', 'left_ankle_roll_link', 'left_shoulder_roll_link'):
                row[link] = kin.body_pose(link)[0].round(3).tolist()
            for side in SIDES:
                hp, hr = kin.hand_pose(side)
                row[side+'_palm'] = (hp + hr @ palm_surface(side)['point_h']).round(3).tolist()
            self.record['probe'].append(row)

    def _palm_errors(self, goals):
        kin = kinematics(self)
        kin.set(self.robot.obs['floating_base_pose'], dict(zip(self.robot.names, self.robot.obs['body_q'])))
        out = {}
        for side, (p, _, point, _) in goals.items():
            hp, hr = kin.hand_pose(side)
            actual = hp + hr @ point
            out[side] = dict(error_m=(actual - p).round(4).tolist(), actual=actual.round(4).tolist())
        return out

    # -- success -------------------------------------------------------------------------------------------------------

    def run_reward(self) -> bool:
        final = getattr(self, 'record', {}).get('final') or {}
        placed = bool(final.get('supported')) and final.get('hand_N', 1.) == 0.
        return self.reward.check([self.reward.custom('placed_and_released', placed, **final),
                                  self.reward.props_unmoved([self.config['expert']['trolley']]),
                                  self.reward.standing()])

    def get_score(self) -> float:
        return 100. if self.run_reward() else 0.
