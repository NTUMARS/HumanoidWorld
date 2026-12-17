"""a8: turn the microwave's power knob from Min to Med with the right hand (target 90 deg).

Configuration: ``configs/tasks/a8.yaml`` (scene hws_079_a8, the TILLREDA microwave with turning knobs in the dining
sideboard's niche, off at the start). Success (run_reward): the power knob at the click stop ``success.power_level``
(within ``success.tolerance_deg``), the right hand off the knob, standing.

Expert (expert.*): the robot starts one step behind its stance in front of the microwave and walks it (SONIC), then the
right arm rises to the knob with the hand preshaped as a key pinch (middle, ring and pinky curled, the index curled to a
hook above the knob, the thumb straight below it), slides along the knob's axis until the pinch centre is a few mm
behind the knob's front, closes the thumb onto the knob and turns the hand about the knob's axis by ``pinch.turn_deg``.
The knob is a free revolute joint with its detent, friction and damping (asset eai_ikea_tillreda_microwave_knobs_001):
it turns only by the fingers' contact. The hand path is solved here (damped least squares on the robot MJCF, the pinch
centre held on the knob axis) and streamed with the measured-hand correction (expert.reach.execute_reach). Then the
thumb opens, the hand backs off along the axis and the arm returns to its standing pose.
"""
import dataclasses
import json
import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from humanoid_newton.env.robot import CONTROL_STEPS, UPPER_BODY
from humanoid_newton.env.task_env import ExpertFailure, TaskEnv
from humanoid_newton.expert import walk_to
from humanoid_newton.expert.grasp import _hand_pose_world, hand_contacts, object_bodies
from humanoid_newton.expert.grasp_pose import pose7
from humanoid_newton.expert.reach import (ArmKinematics, _notice, arm_joint_names, dls_step, execute_reach, plan_joints,
                                         plan_line, pose_error)

POWER_PITCH_DEG = 45.  # the five power stops, 45 deg apart from Min (asset eai_ikea_tillreda_microwave_knobs_001)
SIDE = 'right'
MICROWAVE = 'microwave'
MIRRORED = ('shoulder_roll', 'shoulder_yaw', 'wrist_roll', 'wrist_yaw')  # right = -left for these joints


def _periods(env, seconds) -> int:
    return max(1, int(round(seconds/(CONTROL_STEPS*env.scene.dt_s))))


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    return str(value)


class a8(TaskEnv):  # noqa: N801 (RoboDojo rule: class name == task id)
    read_contacts = True

    def start_upper_body(self):
        """The start's arms (expert.start_arms): both upper arms hanging vertical, the forearms level
        forward (elbows 90 deg), wrists straight, waist straight; held from the reset's settle on, so the recording starts
        with the arms still in this pose."""
        arms = self.config['expert']['start_arms']
        body = []
        for name in UPPER_BODY:
            joint = name.removesuffix('_joint')
            side, _, rest = joint.partition('_')
            value = 0.
            if side in ('left', 'right'):
                value = math.radians(arms.get(f'{rest}_deg', 0.))*(-1. if side == 'right' and rest in MIRRORED else 1.)
            body.append(value)
        return body

    def play_expert(self) -> None:
        expert = self.config['expert']
        self.record = dict(power_deg=[])
        try:
            self.stage = 'start'
            self.record['start_still'] = self._still_start(expert['start_still_frames'])
            self._stand_body = np.asarray(self.robot.obs['body_q'], float).copy()
            self._mw_pose()  # the microwave's pose first: the axis (and so the pinch frame) follows it
            self._r0 = self._pinch_frame(expert['pinch'])
            self.stage = 'walk_to_stance'
            # empty hands open while walking (project hand flow)
            self.robot.set_hands(left=np.ones(6), right=np.ones(6))
            upper = np.asarray(self.start_upper_body(), float)
            stance = self._stance_world(expert)
            self.record['walk'] = walk_to(self, stance['xy_m'], stance['yaw_deg'], expert['speed_mps'],
                                          radius_m=stance['radius_m'], yaw_tol_deg=stance['yaw_tol_deg'],
                                          upper_body=upper, face_travel=stance.get('face_travel', True),
                                          max_walks=stance.get('max_walks', 3))
            self.record['stance_pelvis'] = self.robot.pelvis_pose()[0]
            # the forearm up first (pinch.tuck), then the lean: leaning with the level forearm brought the curled
            # fingers 1-3 mm into the sideboard's front
            self.stage = 'tuck'
            upper = self._tuck(upper, expert['pinch'])
            self.stage = 'lean'
            self._lean(upper, expert['lean'])
            # the key pinch preshape in free space, before the arm rises (open -> shape -> orient -> approach)
            self.stage = 'preshape'
            self.robot.set_hands(right=np.asarray(expert['pinch']['preshape'], float))
            self.control_period(_periods(self, expert['pinch']['close_s']))
            if 'poke' in expert and __import__('os').environ.get('A8_MODE') != 'pinch':
                self._poke_knob(expert['poke'])
            else:
                self._turn_knob(expert['pinch'])
            self.stage = 'lower_arm'
            self.record['lower'] = self._lower_arm()
            self.stage = 'stand'
            self.robot.command(mode=0, upper_body=self._stand_body.copy(),
                               upper_body_velocity=np.zeros(len(self._stand_body)))
            self.control_period(_periods(self, expert['final_stand_s']))
            self._log_knob('end')
        finally:
            if self.out_dir is not None:
                (self.out_dir/'expert_record.json').write_text(json.dumps(self.record, indent=1, default=_plain))
                # collection: one record per seed beside the single-run file, for the quality gates
                seed = getattr(self, 'reset_seed', None)
                if seed is not None:
                    (self.out_dir/'expert_records').mkdir(exist_ok=True)
                    (self.out_dir/'expert_records'/f'{seed}.json').write_text(json.dumps(self.record, indent=1, default=_plain))

    def _tuck(self, upper, pinch):
        """The right forearm up (pinch.tuck) by a joint path: straight from the level forearm to the raised arm the curled
        fingers passed 1 mm into the sideboard's front; through the tuck the path keeps 7 cm.
        Returns the upper body with the tucked arm."""
        names = list(arm_joint_names(SIDE))
        upper = np.asarray(upper, float).copy()
        tuck = {n: float(upper[UPPER_BODY.index(n)]) for n in names}
        tuck.update({f'{SIDE}_{k[:-4]}_joint': math.radians(v) for k, v in pinch['tuck'].items()})
        path = plan_joints(self, SIDE, tuck, speed_mps=pinch['raise_speed_mps'], clearance_m=0.)
        if not path.success:
            raise ExpertFailure(f'tuck not planned ({path.status}: {path.response.get("min_obstacle_clearance")})')
        self.record['tuck'] = execute_reach(self, path, settle=False)
        for n, v in tuck.items():
            upper[UPPER_BODY.index(n)] = v
        return upper

    def _lean(self, upper, lean):
        """The waist pitched forward (lean.waist_pitch_deg, over lean.s, then lean.hold_s still): the knob sits at the
        arm's reach from the stance; leaning 11 deg moves the shoulder 5 cm forward, and the 182 deg turn is then
        reachable with the pelvis anywhere from x -0.49 to -0.41 (upright only to -0.43: a stop at
        -0.43 and missed the grasp by 12-15 mm)."""
        upper = np.asarray(upper, float).copy()
        i = UPPER_BODY.index('waist_pitch_joint')
        start, goal = upper[i], math.radians(lean['waist_pitch_deg'])
        n = _periods(self, lean['s'])
        for k in range(1, n + 1):
            t = k/n
            upper[i] = start + (goal - start)*t*t*(3. - 2.*t)
            self.robot.command(mode=0, upper_body=upper.copy(), upper_body_velocity=np.zeros(len(upper)))
            self.control_period(1)
        self.control_period(_periods(self, lean['hold_s']))
        self._upper = upper.copy()
        body = np.asarray(self.robot.obs['body_q'], float)
        self.record['lean_waist_pitch_deg'] = math.degrees(float(body[list(self.robot.names).index('waist_pitch_joint')]))

    def reset(self, seed, levels=()):
        """The shared reset, then unrecorded standing until the robot and the
        microwave have been still for run.start_stable_frames recorded-frame periods (5 x 1/30 s): every body joint
        below 0.05 rad/s, the pelvis below 1 cm/s, the microwave cabinet below 2 mm/s; at most 3 s (a notice). The
        recording, its clock and the reward's start poses restart from that still state."""
        obs = super().reset(seed, levels)
        # the arm joint bias of _drive is per episode (one hb collect process plays many: the last episode's bias,
        # up to bias_max_deg, jumped the arm at the start of the next raise, tripping the twitch gate)
        self.__dict__.pop('_jbias', None)
        need_s = float(self.run.get('start_stable_frames', 5))/30.
        period_s = CONTROL_STEPS*self.scene.dt_s
        self._recording = False
        labels = list(self.scene.labels)
        cab = labels[object_bodies(self, 'cabinet')[0]]
        prev_q = np.asarray(self.robot.obs['body_q'], float).copy()
        prev_b = np.asarray(self.robot.pelvis_pose()[0], float).copy()
        prev_c = np.asarray(self.scene.body_pose(cab)[0], float).copy()
        calm, waited = 0., 0.
        while waited < 3.:
            self.control_period(1)
            waited += period_s
            q = np.asarray(self.robot.obs['body_q'], float)
            b = np.asarray(self.robot.pelvis_pose()[0], float)
            c = np.asarray(self.scene.body_pose(cab)[0], float)
            still = (np.abs(q - prev_q).max()/period_s < .05 and np.linalg.norm(b - prev_b)/period_s < .01
                     and np.linalg.norm(c - prev_c)/period_s < .002)
            prev_q, prev_b, prev_c = q.copy(), b.copy(), c.copy()
            calm = calm + period_s if still else 0.
            if calm >= need_s - 1e-9:
                break
        else:
            self.notices.append(f'start: not still for {need_s:.2f} s within 3 s')
        self.episode['stable_wait_s'] = round(waited, 3)
        self.scene.reset_clock()
        self.episode['start_object_pose'] = self.scene.object_pose()
        self.reward.reset()
        self._frame_index, self._next_frame_step = -1, 0
        self._recording = True
        return dict(self.get_obs(), randomization=obs.get('randomization'))

    def _still_start(self, frames):
        """Hold the start pose for ``frames`` recorded frames (control periods) and measure that it is still: the
        largest joint speed of the body over them (rad/s)."""
        names = list(self.robot.names)
        prev, worst = np.asarray(self.robot.obs['body_q'], float).copy(), 0.
        for _ in range(int(frames)):
            self.control_period(1)
            now = np.asarray(self.robot.obs['body_q'], float)
            worst = max(worst, float(np.abs(now - prev).max())/(CONTROL_STEPS*self.scene.dt_s))
            prev = now.copy()
        return dict(frames=int(frames), max_joint_speed_rad_s=worst, joints=len(names))

    # the knob --------------------------------------------------------------------------------------------------------

    def _log_knob(self, label):
        entry = dict(label=label, t=round(self.scene.sim_time_s, 3), power_deg=round(self.power_deg(), 2),
                     lamp=self.lamp_on())
        self.record['power_deg'].append(entry)
        return entry

    def _knob_contacts(self):
        return hand_contacts(self, SIDE, object_bodies(self, 'power_knob'))

    def _kin(self):
        kin = getattr(self, '_arm_kinematics', None)
        if kin is None:
            kin = self._arm_kinematics = ArmKinematics()
        return kin

    def _set_measured(self, kin):
        kin.set(np.asarray(self.robot.obs['floating_base_pose'], float),
                dict(zip(self.robot.names, np.asarray(self.robot.obs['body_q'], float))))

    def _mw_pose(self):
        """The microwave cabinet's simulated position and yaw (L1 randomizes them): self._mw = (xy, yaw_rad)."""
        labels = list(self.scene.labels)
        p, q = self.scene.body_pose(labels[object_bodies(self, 'cabinet')[0]])
        yaw = float(Rotation.from_quat(np.asarray(q, float)[[1, 2, 3, 0]]).as_euler("xyz")[2])  # body_pose: wxyz
        self._mw = (np.asarray(p, float)[:2], yaw)
        self.record['microwave_pose'] = dict(xy_m=self._mw[0].round(4).tolist(), yaw_deg=round(math.degrees(yaw), 2))
        return self._mw

    def _stance_world(self, expert):
        """expert.stance in the world: rel_m / rel_yaw_deg in the microwave's frame when given, else xy_m / yaw_deg."""
        st = dict(expert['stance'])
        if 'rel_m' in st and getattr(self, '_mw', None) is not None:
            (c, yaw) = self._mw
            R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
            st['xy_m'] = (c + R @ np.asarray(st['rel_m'], float)).tolist()
            st['yaw_deg'] = math.degrees(yaw) + st['rel_yaw_deg']
            st['yaw_deg'] = (st['yaw_deg'] + 180.) % 360. - 180.
            self.record['stance_world'] = dict(xy_m=np.round(st['xy_m'], 4).tolist(), yaw_deg=round(st['yaw_deg'], 2))
        return st

    def _axis(self):
        """The knob axis in the world, horizontal, into the oven's front panel: pinch.axis_rel in the microwave's
        frame when given (the microwave randomized), else expert.pinch.axis_xy."""
        pinch = self.config['expert']['pinch']
        if 'axis_rel' in pinch and getattr(self, '_mw', None) is not None:
            yaw = self._mw[1]
            a = np.asarray(pinch['axis_rel'], float)
            a = np.r_[math.cos(yaw)*a[0] - math.sin(yaw)*a[1], math.sin(yaw)*a[0] + math.cos(yaw)*a[1], 0.]
        else:
            a = np.r_[np.asarray(pinch['axis_xy'], float), 0.]
        return a/np.linalg.norm(a)

    def _pinch_frame(self, pinch):
        """R0: the hand rotation with the knob axis in the hand (axis_h) along world +x (into the panel), the pinch
        direction (hand z) vertical; turning the hand by theta about world +x turns the knob clockwise as seen from
        the front, the knob's positive sense."""
        axis_h = np.asarray(pinch['axis_h'], float)
        axis_h = axis_h/np.linalg.norm(axis_h)
        if "u_h" in pinch:  # tip pinch: the thumb-to-fingers line (u_h) vertical
            b = np.asarray(pinch["u_h"], float); b = b - axis_h*(b @ axis_h)
        else:
            b = np.cross(axis_h, [1., 0., 0.])
        b /= np.linalg.norm(b)
        hand_basis = np.stack([axis_h, b, np.cross(axis_h, b)], 1)
        x_w = self._axis()
        world_basis = np.stack([x_w, [0., 0., 1.], np.cross(x_w, [0., 0., 1.])], 1)
        return world_basis @ hand_basis.T

    def _side_vec(self, pinch, rot):
        """The thumb-to-fingers line (u_h) in the world for hand rotation ``rot``, across the knob axis."""
        side_h = pinch.get('side_h', pinch.get('u_h'))
        if side_h is None:
            return np.zeros(3)
        u = rot @ (np.asarray(side_h, float)/np.linalg.norm(side_h))
        u = u - np.dot(u, self._axis())*self._axis()
        return u/max(np.linalg.norm(u), 1e-9)

    def _pinch_pose(self, pinch, theta_deg, back_m=0., side_m=None):
        """Hand base pose (position, rotation) with the pinch centre ``back_m`` in front of the grasp point, shifted
        ``side_m`` (default self._side) along the thumb-to-fingers line: positive keeps the fingers off the knob."""
        rot = Rotation.from_rotvec(math.radians(theta_deg)*self._axis()).as_matrix() @ self._r0
        side = getattr(self, '_side', 0.) if side_m is None else side_m
        point = np.asarray(pinch['knob_point_m'], float) - back_m*self._axis() + side*self._side_vec(pinch, rot)
        return point - rot @ np.asarray(pinch['mid_h'], float), rot

    def _ik(self, kin, names, q, pos, rot, iters=300):
        ranges = np.array([kin.model.jnt_range[kin.model.joint(n).id] for n in names])
        for _ in range(iters):
            kin.set(None, dict(zip(names, q)))
            p, r = kin.hand_pose(SIDE)
            e = pose_error(pos, rot, p, r)
            if np.linalg.norm(e[:3]) < 3e-4 and np.linalg.norm(e[3:]) < 3e-3:
                break
            q = np.clip(q + dls_step(kin.jacobian(f'{SIDE}_hand_base_link', names), e, damping=.03),
                        ranges[:, 0], ranges[:, 1])
        kin.set(None, dict(zip(names, q)))
        p, r = kin.hand_pose(SIDE)
        e = pose_error(pos, rot, p, r)
        return q, float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))

    def _probe(self, poses):
        """Diagnostics (A8_PROBE): hold each commanded right-arm pose (deg, arm order) 1.5 s, record the measured arm."""
        names = list(arm_joint_names(SIDE))
        upper = np.asarray(self._upper, float).copy()
        out = []
        for pose in poses:
            for n, v in zip(names, np.radians(pose)):
                upper[UPPER_BODY.index(n)] = v
            self.robot.command(mode=0, upper_body=upper.copy(), upper_body_velocity=np.zeros(len(upper)))
            self.control_period(_periods(self, 1.5))
            out.append(dict(cmd=list(pose), meas=np.degrees(self._arm_now(names)).round(1).tolist(),
                            touches=self._hand_touches()))
        self.record['probe'] = out
        raise ExpertFailure('probe done')

    # fingertip turning (expert.poke) ----------------------------------------------------------------------------------

    def _poke_rot(self, poke):
        """Hand rotation: the index's axis (poke.axis_h) along the knob axis, tilted up by elev_deg and left by
        yaw_deg, rolled roll_deg about itself. mode top: the fingers (axis_h) along the knob axis into the niche,
        tilted down by elev_deg (negative: up) and left by yaw_deg, the palm (palm_h) down, rolled roll_deg about the
        fingers"""
        ax = self._axis()
        if poke.get('mode') in ('top', 'side'):
            f = Rotation.from_euler('zy', [poke['yaw_deg'], poke['elev_deg']], degrees=True).apply(ax)
            # top: the palm down; side: the palm toward the knob's right side (the hand upright, fingers into the niche)
            pd = np.array([0., 0., -1.]) if poke.get('mode') == 'top' else -np.cross(ax, np.array([0., 0., 1.]))
            dn = pd - (pd @ f)*f
            dn /= np.linalg.norm(dn)
            a = np.asarray(poke['axis_h'], float); a /= np.linalg.norm(a)
            n = np.asarray(poke['palm_h'], float); n = n - (n @ a)*a; n /= np.linalg.norm(n)
            A = np.c_[a, n, np.cross(a, n)]
            B = np.c_[f, dn, np.cross(f, dn)]
            return Rotation.from_rotvec(math.radians(poke['roll_deg'])*f).as_matrix() @ B @ A.T
        d = Rotation.from_euler('zy', [poke['yaw_deg'], -poke['elev_deg']], degrees=True).apply(ax)
        a = np.asarray(poke['axis_h'], float)
        a = a/np.linalg.norm(a)
        v = np.cross(a, d)
        s_, c = np.linalg.norm(v), float(a @ d)
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + vx + vx @ vx*((1 - c)/(s_*s_)) if s_ > 1e-9 else np.eye(3)
        return Rotation.from_rotvec(math.radians(poke['roll_deg'])*d).as_matrix() @ R

    def _poke_pose(self, poke, phi_deg, radius_m, out_m):
        """Hand base pose with the fingertip (poke.tip_h) at angle phi (from 12 o'clock, clockwise seen from the front),
        radius_m from the knob axis and out_m out of the panel (the knob body origin)."""
        ax = self._axis()
        up = np.array([0., 0., 1.])
        right = np.cross(ax, up)  # seen from the front (looking along the axis): up = +z, right = axis x up
        if poke.get('mode') == 'top':
            # the fingertip pads pressed onto the knob's top (radius_m above the axis), slid to the right (phi_deg:
            # the lateral offset in m, toward the right seen from the front): rack and pinion on the top
            tip = self._knob_origin - out_m*ax + radius_m*up + phi_deg*right
        elif poke.get('mode') == 'side':
            # the finger pads pressed onto the knob's right side (radius_m right of the axis), slid down (phi_deg: m
            # down from the axis height): the right side moving down turns the knob clockwise, the hand upright
            tip = self._knob_origin - out_m*ax + radius_m*right - phi_deg*up
        elif poke.get('mode') == 'line':
            # a straight upward push on the knob's left side (phi_deg: the height in m along the panel from the knob's
            # centre): the pressed fingertip rolls the knob like a rack its pinion, no centring on the axis needed
            tip = self._knob_origin - out_m*ax - radius_m*right + phi_deg*up
        else:
            p = math.radians(phi_deg)
            radial = math.sin(p)*right + math.cos(p)*up
            tip = self._knob_origin - out_m*ax + radius_m*radial
        R = self._poke_R
        return tip - R @ np.asarray(poke['tip_h'], float), R

    def _poke_knob(self, poke):
        """Turn the power knob with the index fingertip (the microwave in the sideboard niche, knob
        1.235 m, above the G1's shoulder; a key pinch turning the hand 180 deg about the axis there needs arm poses
        SONIC does not follow). The hand points the index (the others and the thumb curled), the finger
        tilted up poke.elev_deg toward the knob's side; per stroke the fingertip comes in along the axis outside the
        knob (clear_m), presses onto its side (radius_m: 2 mm into the knob's ribs), sweeps sweep_deg clockwise about
        the axis with the hand's rotation held (translation only: the arm's IK residual 0.1-0.2 mm over the
        stroke at stances 4 cm apart), backs off radially and along the axis and returns to phi0 outside. The knob
        turns by the fingertip's contact only; strokes repeat until it is at the level."""
        import os
        if os.environ.get('A8_POKE'):  # test variants only; recorded
            poke = dict(poke, **json.loads(os.environ['A8_POKE']))
            self.record['poke_override'] = json.loads(os.environ['A8_POKE'])
        kin, names = self._kin(), list(arm_joint_names(SIDE))
        pinch = self.config['expert']['pinch']
        labels = list(self.scene.labels)
        p_knob, _ = self.scene.body_pose(labels[object_bodies(self, 'power_knob')[0]])
        self._knob_origin = np.asarray(p_knob, float)
        self.record['knob_body_m'] = self._knob_origin.tolist()
        self._poke_R = self._poke_rot(poke)
        self._offset = np.zeros(3)
        self._closed, self._cart = poke.get('closed_loop'), np.zeros(3)
        target = self.config['success']['power_level']*POWER_PITCH_DEG
        phi0, clear, rt, out, back = poke['phi0_deg'], poke['clear_m'], poke['radius_m'], poke['out_m'], poke['back_m']
        line = poke.get('mode') in ('line', 'top', 'side')
        if poke.get('mode') in ('top', 'side'):
            phi0 = poke['top_from_m']
        elif line:
            phi0 = -poke['line_half_m']
        self._log_knob('start')
        # the pointing hand in free space, before the arm rises
        self.stage = 'point'
        self.robot.set_hands(right=np.asarray(poke['hand'], float))
        self.control_period(_periods(self, poke['shape_s']))
        # the start pose (fingertip outside the knob at phi0, back along the axis): solved on the measured body;
        # none: a corrective step, then lean further
        self.stage = 'solve_arm'
        lean = self.config['expert']['lean']
        expert = self.config['expert']
        q_start, rewalked = None, False
        for extra in range(lean['retries'] + 2):
            q_start, worst = self._poke_solve(poke, kin, names, phi0, clear, out + back)
            if worst < 3e-3:
                break
            self.record.setdefault('poke_solve_retries', []).append(round(1e3*worst, 1))
            if extra == lean['retries'] + 1:
                raise ExpertFailure(f'poke start pose IK: {1e3*worst:.1f} mm')
            if not rewalked:
                rewalked = True
                self.stage = 'restep'
                st = expert['stance']
                self.record['restep'] = walk_to(self, st['xy_m'], st['yaw_deg'], expert['speed_mps'],
                                                radius_m=pinch['restep_radius_m'], yaw_tol_deg=st['yaw_tol_deg'],
                                                upper_body=np.asarray(self._upper, float))
            else:
                self.stage = 'lean_more'
                self._lean(self._upper, dict(lean, waist_pitch_deg=lean['waist_pitch_deg'] + extra*lean['step_deg']))
            self.stage = 'solve_arm'
        # raise: a checked joint path to the start pose (poke.raise_via [back, up] m: first to the start pose's hand
        # rotation that far back along the axis and up, the hand clear of the sideboard's front; side mode)
        self.stage = 'raise'
        if poke.get('raise_via'):
            pos_v, rot_v = self._poke_pose(poke, phi0, clear, out + back)
            pos_v = pos_v - poke['raise_via'][0]*self._axis() + np.array([0., 0., poke['raise_via'][1]])
            self._set_measured(kin)
            q_via, ep_v, er_v = self._hik(kin, names, q_start, pos_v, rot_v, iters=300)
            self.record['raise_via'] = dict(mm=round(1e3*ep_v, 1), rad=round(er_v, 3), q_deg=np.degrees(q_via).round(1).tolist())
            via = plan_joints(self, SIDE, dict(zip(names, q_via)), speed_mps=pinch['raise_speed_mps'], clearance_m=0.)
            if not via.success:
                raise ExpertFailure(f'raise via not planned ({via.status}: {via.response.get("min_obstacle_clearance")})')
            self.record['raise_via_drive'] = self._drive(list(np.asarray(via.positions, float)), 0.)
        path = plan_joints(self, SIDE, dict(zip(names, q_start)), speed_mps=pinch['raise_speed_mps'], clearance_m=0.)
        if not path.success:
            raise ExpertFailure(f'raise not planned ({path.status}: {path.response.get("min_obstacle_clearance")})')
        self.record['raise'] = self._drive(list(np.asarray(path.positions, float)), pinch['converge_s'],
                                           converge_deg=pinch['converge_deg'])
        q = np.asarray(q_start, float)
        self.record['strokes'] = []
        for k in range(poke['max_strokes']):
            remaining = target - self.power_deg()
            if remaining < poke['done_within_deg']:
                break
            sweep = (poke['top_to_m'] - poke['top_from_m'] if poke.get('mode') in ('top', 'side') else 2*poke['line_half_m']) if line else min(poke['sweep_deg'], remaining + poke['overturn_deg'] + 20.)
            info = dict(stroke=k, start_deg=self.power_deg(), sweep_deg=sweep)
            self.stage = f'poke_in_{k}'
            q_a = q.copy()
            q = self._stream('poke_in', lambda u: self._poke_pose(poke, phi0, clear, out + back*(1. - u)),
                             back/poke['move_mps'] + .2, lambda u: q_a, q, tol=1e-2,
                             settle_s=pinch['converge_s'], converge_deg=pinch['converge_deg'])
            # the fingertip measured against its target outside the knob, the joints converged: the remaining error is
            # the arm's (about 1 cm from 1 deg at the shoulder); shift every target by it (up to fix_rounds)
            if poke.get('fresh_offset'):
                self._offset = np.zeros(3)
            for _ in range(poke['fix_rounds']):
                err = self._tip_error(poke, phi0, clear, out)
                info.setdefault('tip_error_mm', []).append((1e3*err).round(1).tolist())
                if np.linalg.norm(err) < poke['fix_tol_m']:
                    break
                self._offset = self._offset - poke.get('fix_gain', 1.)*err  # damped: a full step overshot
                q_f = q.copy()
                q = self._stream('poke_fix', lambda u: self._poke_pose(poke, phi0, clear, out), .5, lambda u: q_f, q,
                                 tol=1e-2, settle_s=pinch['converge_s'], converge_deg=pinch['converge_deg'])
            q_b = q.copy()
            q = self._stream('poke_press', lambda u: self._poke_pose(poke, phi0, clear + (rt - clear)*u, out),
                             (clear - rt)/poke['press_mps'] + .2, lambda u: q_b, q, tol=1e-2,
                             settle_s=pinch['converge_s'], converge_deg=pinch['converge_deg'])
            info['press_touches'] = self._hand_touches()
            self.stage = f'poke_{k}'
            ticks = [0]

            def watch():
                ticks[0] += 1
                if ticks[0] % 10 == 0:
                    self._log_knob('turning')
                return False
            q_c = q.copy()
            q = self._stream('poke_sweep', lambda u: self._poke_pose(poke, phi0 + sweep*u, rt, out),
                             (sweep/poke['line_mps'] if line else sweep/poke['sweep_dps']), lambda u: q_c, q, tol=1e-2,
                             stop=watch)
            info['end_deg'] = self.power_deg()
            self._log_knob(f'poked_{k}')
            self.stage = f'poke_out_{k}'
            q_d = q.copy()
            q = self._stream('poke_out', lambda u: self._poke_pose(poke, phi0 + sweep, rt + (clear - rt)*u, out + back*u),
                             back/poke['move_mps'] + .2, lambda u: q_d, q, tol=2e-2)
            info['after_deg'] = self.power_deg()
            self.record['strokes'].append(info)
            if target - self.power_deg() < poke['done_within_deg']:
                break
            self.stage = f'poke_back_{k}'
            q_e = q.copy()
            q = self._stream('poke_back', lambda u: self._poke_pose(poke, phi0 + sweep*(1. - u), clear, out + back),
                             (sweep/poke['move_mps'] if line else sweep/poke['return_dps']), lambda u: q_e, q, tol=2e-2)
        self.robot.set_hands(right=np.ones(6))
        self._log_knob('backed_off')

    def _tip_error(self, poke, phi, radius, out):
        """Measured fingertip minus its target (world): the simulated hand base and the configured tip_h."""
        kin = self._kin()
        self._set_measured(kin)
        p, r = kin.hand_pose(SIDE)
        tip = p + r @ np.asarray(poke['tip_h'], float)
        pos, rot = self._poke_pose(poke, phi, radius, out)
        return tip - (pos + rot @ np.asarray(poke['tip_h'], float))

    def _poke_solve(self, poke, kin, names, phi, radius, out):
        """Arm joints for the fingertip pose on the measured body (40 starts about pinch.arm_ref_deg, in range); the
        stroke at radius_m from phi0 checked by continuation. Returns (q at the given pose, the worst residual)."""
        self._set_measured(kin)
        ref = np.radians(np.asarray(self.config['expert']['pinch']['arm_ref_deg'], float))
        rng = np.random.default_rng(0)
        best = None
        pos, rot = self._poke_pose(poke, phi, radius, out)
        for k in range(40):
            q, ep, er = self._hik(kin, names, ref + (rng.uniform(-.6, .6, len(ref)) if k else 0.), pos, rot, iters=300)
            if best is None or ep + .05*er < best[0]:
                best = (ep + .05*er, q)
            if ep < 5e-4 and er < 5e-3:
                break
        q0 = best[1]
        worst = best[0]
        qq = q0.copy()
        if poke.get('mode') in ('top', 'side'):
            stroke = np.linspace(poke['top_from_m'], poke['top_to_m'], 9)
        elif poke.get('mode') == 'line':
            stroke = np.linspace(-poke['line_half_m'], poke['line_half_m'], 9)
        else:
            stroke = np.arange(poke['phi0_deg'], poke['phi0_deg'] + poke['sweep_deg'] + .1, 10.)
        for a in stroke:
            qq, ep, er = self._hik(kin, names, qq, *self._poke_pose(poke, a, poke['radius_m'], poke['out_m']), iters=150)
            worst = max(worst, ep + .05*er)
        self.record.setdefault('poke_solve', []).append(dict(worst_mm=round(1e3*worst, 2), q_deg=np.degrees(q0).round(1).tolist()))
        return q0, worst

    def _turn_knob(self, pinch):
        import os
        if os.environ.get('A8_PROBE'):
            self._probe(json.loads(os.environ['A8_PROBE']))
        """Raise, then turn the knob in stages of up to pinch.stage_turn_deg (a person re-grips a stiff knob): each stage
        approaches along the knob axis, closes the thumb, checks thumb and finger on the knob (a first touch is not a
        grasp), turns the hand about the knob axis (the knob follows by contact only), opens the thumb, backs off along
        the axis and turns the open hand back. The knob's detent and friction hold it between stages. One grip cannot
        turn 182 deg at this knob height (1.20 m, the G1's chin) with the arm in a person's range (a8hum.py: 24 mm short
        at best); 92 deg can (0.3 mm). Every arm pose comes from _hik (shoulder and wrist clamped to pinch.arm_range_deg)
        on the measured pelvis and body, streamed open loop (b6); one measured offset of the pinch point, taken in free
        space at the pre-approach pose, is added to every later target."""
        kin, names = self._kin(), list(arm_joint_names(SIDE))
        th0, span, back = pinch['start_deg'], pinch['stage_turn_deg'], pinch['approach_m']
        target = self.config['success']['power_level']*POWER_PITCH_DEG
        # the pinch target from the simulated knob: its body origin, the front face knob_front_m out of the panel along
        # the axis, the pinch knob_depth_m behind the face (the configured knob_point_m is a fallback and a check)
        labels = list(self.scene.labels)
        p_knob, q_knob = self.scene.body_pose(labels[object_bodies(self, 'power_knob')[0]])
        point = np.asarray(p_knob, float) - (pinch['knob_front_m'] - pinch['knob_depth_m'])*self._axis()
        self.record['knob_body_m'] = np.asarray(p_knob, float).tolist()
        self.record['knob_point_config_m'] = list(pinch['knob_point_m'])
        self.record['knob_point_m'] = point.tolist()
        pinch = dict(pinch, knob_point_m=point.tolist())
        self._log_knob('start')
        self.stage = 'solve_arm'
        lean = self.config['expert']['lean']
        expert = self.config['expert']
        rewalked = False
        for extra in range(lean['retries'] + 2):
            try:
                # several grasp angles on the knob: the first whose grasp and turn keys are in range (the niche knob
                # above the shoulder: the in-range start angle moves with the 1-3 cm stance error)
                fails = []
                for th in pinch.get('start_candidates_deg', [pinch['start_deg']]):
                    try:
                        keys = self._human_keys(dict(pinch, start_deg=float(th)), kin, names)
                        th0, pinch = float(th), dict(pinch, start_deg=float(th))
                        self.record['start_deg_used'] = th0
                        break
                    except ExpertFailure as f:
                        fails.append(f'{th}: {f}')
                else:
                    raise ExpertFailure('; '.join(fails))
                break
            except ExpertFailure as failure:
                if extra == lean['retries'] + 1:
                    raise
                self.record.setdefault('lean_retries', []).append(str(failure))
                if not rewalked:
                    # first: a corrective step onto the stance, the arm held as it is (the walk ended
                    # 2-7 cm off the stance and no arm pose reached the knob in about half the episodes)
                    rewalked = True
                    self.stage = 'restep'
                    st = self._stance_world(expert)
                    self.record['restep'] = walk_to(self, st['xy_m'], st['yaw_deg'], expert['speed_mps'],
                                                    radius_m=pinch['restep_radius_m'], yaw_tol_deg=st['yaw_tol_deg'],
                                                    upper_body=np.asarray(self._upper, float))
                    self.record['restep_pelvis'] = self.robot.pelvis_pose()[0]
                else:
                    self.stage = 'lean_more'
                    self._lean(self._upper, dict(lean, waist_pitch_deg=lean['waist_pitch_deg'] + extra*lean['step_deg']))
                self.stage = 'solve_arm'
        self._offset = np.zeros(3)
        if 'offset0_m' in pinch:  # feed-forward of the measured pinch bias [across, out of the panel, up]
            ax = self._axis(); up = np.array([0., 0., 1.]); across = np.cross(ax, up)
            b = np.asarray(pinch['offset0_m'], float)
            self._offset = -(b[0]*across - b[1]*ax + b[2]*up)
        angles, qs = np.asarray(keys['angles'], float), np.asarray(keys['turn'], float)

        def seed_turn(a):
            return np.array([np.interp(a, angles, qs[:, j]) for j in range(qs.shape[1])])
        # 1. raise: a checked joint path to the lift pose (above and behind the pre-approach pose, the hand clear of
        # the sideboard's front), then straight to the pre-approach pose
        self.stage = 'raise'
        path = plan_joints(self, SIDE, dict(zip(names, keys['lift'])), speed_mps=pinch['raise_speed_mps'], clearance_m=0.)
        if not path.success:
            raise ExpertFailure(f'raise not planned ({path.status}: {path.response.get("min_obstacle_clearance")})')
        self.record['raise'] = self._drive(list(np.asarray(path.positions, float)), 0.)
        self.record['raise_touches'] = self._hand_touches()
        q_lift, q_pre = np.asarray(keys['lift'], float), np.asarray(keys['pre'], float)
        p_lift, p_pre = keys['p_lift'], self._pinch_pose(pinch, th0, back_m=back)[0]
        r_pre = self._pinch_pose(pinch, th0, back_m=back)[1]
        q = self._stream('to_pre', lambda u: (p_lift + (p_pre - p_lift)*u, r_pre),
                         float(np.linalg.norm(p_pre - p_lift))/pinch['approach_speed_mps']*.5 + .4,
                         lambda u: (1. - u)*q_lift + u*q_pre, q_lift, offset=False)
        # 2. hold the pre-approach pose until SONIC's arm has converged on it (the joint-space bias): with the joints on
        # their commands the model's hand is the real one (FK against the simulated hand 0.0 mm); a Cartesian
        # offset on top of the converging bias overshot 10 cm
        q_hold = q.copy()
        q = self._stream('hold_pre', lambda u: (p_pre, r_pre), .1, lambda u: q_hold, q, settle_s=pinch['converge_s'],
                         converge_deg=pinch['converge_deg'])
        self.record['pre_error_m'] = self._pinch_error(pinch, back_m=back)
        # 3. the stages
        self.record['stages'] = []
        th_end = th0  # a stage loop left at once (the knob already done) has no retreat angle
        for k in range(pinch['max_stages']):
            remaining = target - self.power_deg()
            if remaining < pinch['done_within_deg']:
                break
            turn = min(span, remaining + pinch['overturn_deg'])
            info = dict(stage=k, start_deg=self.power_deg(), turn_deg=turn)
            self.stage = f'approach_{k}'
            near = pinch['near_m']
            info['attempts'] = []
            for attempt in range(pinch['pinch_attempts']):
                self._side = float(pinch.get('side_shift_m', 0.))
                q_from = q.copy()
                q = self._stream('approach', lambda u: self._pinch_pose(pinch, th0, back_m=back + (near - back)*u),
                                 max(.3, (back - near)/pinch['raise_speed_mps']*2. + .3),
                                 lambda u: (1. - u)*q_from + u*qs[0], q, tol=5e-2,
                                 settle_s=pinch['converge_s'], converge_deg=pinch['converge_deg'])
                near_err = self._pinch_error(pinch, back_m=near)
                # free-space correction at the near pose (pinch.near_fix_rounds): the hand stopped 2.7-3.7 cm
                # above its target there and the pinch missed; shift the targets by the measured error, re-aim
                for _ in range(int(pinch.get('near_fix_rounds', 0))):
                    if np.linalg.norm(near_err) < pinch['offset_tol_m']:
                        break
                    self._offset = self._offset - pinch.get('near_fix_gain', .7)*np.asarray(near_err, float)
                    q_fix = q.copy()
                    q = self._stream('near_fix', lambda u: self._pinch_pose(pinch, th0, back_m=near), .6,
                                     lambda u: q_fix, q, tol=5e-2, settle_s=pinch['converge_s'],
                                     converge_deg=pinch['converge_deg'])
                    near_err = self._pinch_error(pinch, back_m=near)
                    info.setdefault('near_fix_m', []).append(np.round(np.asarray(near_err, float), 4).tolist())
                q_near = q.copy()
                q = self._stream('approach', lambda u: self._pinch_pose(pinch, th0, back_m=near*(1. - u)),
                                 near/pinch['approach_speed_mps'], lambda u: (1. - u)*q_near + u*qs[0], q,
                                 settle_s=pinch['converge_s'], converge_deg=pinch['converge_deg'])
                err = np.asarray(self._pinch_error(pinch), float)
                # the same free-space correction at the pinch pose itself, across the axis only (the fingers around the
                # knob, not yet closed): the 12 mm slide from the near pose drifted 1-2 cm sideways
                for _ in range(int(pinch.get('pinch_fix_rounds', 0))):
                    across = err - np.dot(err, self._axis())*self._axis()
                    if np.linalg.norm(across) < pinch['offset_tol_m']:
                        break
                    self._offset = self._offset - pinch.get('near_fix_gain', .7)*across
                    q_fix = q.copy()
                    q = self._stream('pinch_fix', lambda u: self._pinch_pose(pinch, th0), .4, lambda u: q_fix, q, tol=5e-2,
                                     settle_s=pinch['converge_s'], converge_deg=pinch['converge_deg'])
                    err = np.asarray(self._pinch_error(pinch), float)
                    info.setdefault('pinch_fix_m', []).append(np.round(err, 4).tolist())
                if pinch.get('side_shift_m'):
                    # the fingers slid sideways onto the knob's side (a radial approach: nothing in their way), then the
                    # thumb closes on the other side
                    s0, s1 = self._side, float(pinch.get('side_press_m', 0.))
                    q_side = q.copy()
                    reached = [s1]

                    def touched():
                        # a guarded move: stop where the index first presses on the knob's side
                        return pinch.get('side_guard', False) and 'index' in self._knob_contacts()['fingers']
                    q = self._stream('side', lambda u: self._pinch_pose(pinch, th0, side_m=s0 + (s1 - s0)*u),
                                     abs(s0 - s1)/pinch.get('side_speed_mps', .05) + .1, lambda u: q_side, q, stop=touched)
                    # hold where the index touched: the measured pinch centre then sets the side offset
                    if pinch.get('side_guard', False):
                        e = np.asarray(self._pinch_error(pinch), float)
                        sv = self._side_vec(pinch, _hand_pose_world(self, SIDE)[1])
                        reached[0] = float(self._side + np.dot(e, sv))
                    self._side = reached[0]
                    info.setdefault('side_reached_m', []).append(round(reached[0], 4))
                    info.setdefault('side_touches', []).append(self._hand_touches())
                self.stage = f'pinch_{k}'
                self.robot.set_hands(right=np.asarray(pinch['close'], float))
                self.control_period(_periods(self, pinch['close_s']))
                contacts = self._knob_contacts()
                info['attempts'].append(dict(near_error_m=near_err, pinch_point_error_m=err.tolist(), contacts=contacts,
                                             touches=self._hand_touches(), offset_m=self._offset.tolist()))
                self._log_knob(f'pinched_{k}_{attempt}')
                middle = 'middle' in contacts['fingers']
                if contacts['thumb'] and 'index' in contacts['fingers'] and not middle:
                    break
                if attempt == pinch['pinch_attempts'] - 1 and contacts['thumb'] and contacts['fingers']:
                    break  # the last attempt: turn with what holds
                # the middle finger on the knob jams it (every stage with it turned 0-12 deg, the index-thumb
                # pinches 41-51): shift the hand away from the middle finger, across the axis
                # missed: open the thumb, back off to the near pose and shift the targets by the measured pinch error
                # across the knob axis (the joints have converged: this is the model's or the knob's own offset)
                self.robot.set_hands(right=np.asarray(pinch['preshape'], float))
                self.control_period(_periods(self, pinch['release_s']))
                across = err - np.dot(err, self._axis())*self._axis()
                self._offset = self._offset - pinch['retry_gain']*across
                if middle:
                    pm = np.asarray(self.scene.body_pose(f'g1/{SIDE}_hand_middle_proximal')[0], float)
                    away = np.asarray(pinch['knob_point_m'], float) - pm
                    away = away - np.dot(away, self._axis())*self._axis()
                    self._offset = self._offset + pinch['middle_shift_m']*away/max(np.linalg.norm(away), 1e-6)
                self._side = float(pinch.get('side_shift_m', 0.))
                q_miss = q.copy()
                q = self._stream('retry_back', lambda u: self._pinch_pose(pinch, th0, back_m=back*u), back/pinch['approach_speed_mps'],
                                 lambda u: q_miss, q)
            info['contacts'] = contacts
            info['pinch_point_error_m'] = err.tolist()
            if not (contacts['thumb'] and contacts['fingers']):
                self.record['stages'].append(info)
                if target - self.power_deg() < pinch['done_within_deg']:
                    # the knob already at Max (the missed pinches nudged it there): open the hand and finish
                    self.robot.set_hands(right=np.asarray(pinch['release'], float))
                    self.control_period(_periods(self, pinch['release_s']))
                    q_miss = q.copy()
                    q = self._stream('retreat', lambda u: self._pinch_pose(pinch, th0, back_m=back*u),
                                     back/pinch['approach_speed_mps'], lambda u: q_miss, q)
                    break
                raise ExpertFailure(f'stage {k}: thumb and finger not both on the knob ({contacts})')
            # the close itself turns the knob (the thumb lands off its centre line): turn only what is left
            turn = float(np.clip(target - self.power_deg() + pinch['overturn_deg'], 0., span))
            info['turn_after_close_deg'] = turn
            self.stage = f'turn_{k}'
            ticks = [0]

            def watch():
                ticks[0] += 1
                if ticks[0] % 10 == 0:
                    self._log_knob('turning')
                return False
            q = self._stream('turn', lambda u: self._pinch_pose(pinch, th0 + u*turn), turn/pinch['turn_speed_dps'],
                             lambda u: seed_turn(th0 + u*turn), q, stop=watch)
            info['end_deg'] = self.power_deg()
            self._log_knob(f'turned_{k}')
            self.stage = f'release_{k}'
            self.robot.set_hands(right=np.asarray(pinch['release'], float))
            self.control_period(_periods(self, pinch['release_s']))
            info['released_deg'] = self.power_deg()
            q_end = q.copy()
            q = self._stream('retreat', lambda u: self._pinch_pose(pinch, th0 + turn, back_m=back*u),
                             back/pinch['approach_speed_mps'], lambda u: q_end, q)
            th_end = th0 + turn
            self.record['stages'].append(info)
            if target - self.power_deg() < pinch['done_within_deg']:
                break
            self.stage = f'turn_back_{k}'
            q_back = q.copy()
            q = self._stream('turn_back', lambda u: self._pinch_pose(pinch, th0 + turn*(1. - u), back_m=back),
                             turn/pinch['turn_speed_dps'],
                             lambda u: q_back + (q_pre - q_back)*u, q)
            th_end = th0
        # straight out along the knob axis before the hand opens and the arm lowers (the lowering swept the
        # fingers across the timer knob below: 5-25 deg)
        out = float(pinch.get('clear_out_m', 0.))
        if out > 0.:
            self.stage = 'clear_out'
            q_out = q.copy()
            q = self._stream('retreat', lambda u: self._pinch_pose(pinch, th_end, back_m=back + out*u),
                             out/pinch['approach_speed_mps'], lambda u: q_out, q)
        self.robot.set_hands(right=np.ones(6))
        self._log_knob('backed_off')

    def _hik(self, kin, names, q, pos, rot, iters=200, ns=.05, lim_deg=None):
        """Arm IK in a person's range: DLS with the shoulder and wrist joints clamped to pinch.arm_range_deg and a
        null-space pull to pinch.arm_ref_deg (natural_arm_ik's free solutions turned the shoulder 150-177 deg, which
        SONIC did not follow: the hand ended 20-37 cm off)."""
        p = self.config['expert']['pinch']
        lim = np.radians(np.asarray(lim_deg if lim_deg is not None else p['arm_range_deg'], float).reshape(-1, 2))
        ref = np.radians(np.asarray(p['arm_ref_deg'], float))
        q = np.clip(np.asarray(q, float), lim[:, 0], lim[:, 1])
        for _ in range(iters):
            kin.set(None, dict(zip(names, q)))
            ph, rh = kin.hand_pose(SIDE)
            e = pose_error(pos, rot, ph, rh)
            if np.linalg.norm(e[:3]) < 3e-4 and np.linalg.norm(e[3:]) < 3e-3:
                break
            jac = kin.jacobian(f'{SIDE}_hand_base_link', names)
            dq = dls_step(jac, e, damping=.03)
            if ns:
                dq = dq + ns*(np.eye(len(q)) - np.linalg.pinv(jac) @ jac) @ (ref - q)
            q = np.clip(q + dq, lim[:, 0], lim[:, 1])
        kin.set(None, dict(zip(names, q)))
        ph, rh = kin.hand_pose(SIDE)
        e = pose_error(pos, rot, ph, rh)
        return q, float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))

    def _human_keys(self, pinch, kin, names):
        """The arm's key poses on the measured pelvis and body: the grasp at start_deg (40 starts around arm_ref_deg),
        the turn keys every 13 deg by continuation, the pre-approach pose (approach_m along the axis) and the lift pose
        (raise_back_m behind, raise_above_m above it) by continuation in 5 mm steps."""
        self._set_measured(kin)
        th0, span, back = pinch['start_deg'], pinch['stage_turn_deg'], pinch['approach_m']
        ref = np.radians(np.asarray(pinch['arm_ref_deg'], float))
        rng = np.random.default_rng(0)
        best = None
        p0, r0 = self._pinch_pose(pinch, th0)
        for k in range(40):
            q, ep, er = self._hik(kin, names, ref + (rng.uniform(-.6, .6, len(ref)) if k else 0.), p0, r0, iters=400)
            if best is None or ep + .01*er < best[0]:
                best = (ep + .01*er, q, ep, er)
            if ep < 5e-4 and er < 5e-3:
                break
        _, q, ep, er = best
        root = np.asarray(self.robot.obs['floating_base_pose'], float)
        if ep > pinch.get('grasp_tol', [2e-3, .02])[0] or er > pinch.get('grasp_tol', [2e-3, .02])[1]:
            raise ExpertFailure(f'grasp IK in range: {1e3*ep:.1f} mm / {er:.3f} rad (pelvis {root[:3].round(3).tolist()})')
        angles = [float(a) for a in np.arange(th0, th0 + span, 13.)] + [float(th0 + span)]
        qs, worst = [], 0.
        for a in angles:
            q, ep, er = self._hik(kin, names, q, *self._pinch_pose(pinch, a))
            worst = max(worst, ep + .05*er)
            qs.append(q.copy())
        if worst > pinch.get('turn_tol_m', 6e-3):
            raise ExpertFailure(f'turn keys in range: {1e3*worst:.1f} mm (pelvis {root[:3].round(3).tolist()})')
        q = qs[0].copy()
        for b in np.arange(.005, back + 1e-6, .005):
            q, ep, er = self._hik(kin, names, q, *self._pinch_pose(pinch, th0, back_m=float(b)))
        if ep > 3e-2 or er > .15:  # a free-space waypoint: the approach re-solves every row
            raise ExpertFailure(f'pre-approach IK: {1e3*ep:.1f} mm / {er:.3f} rad')
        q_pre = q.copy()
        p_pre, r_pre = self._pinch_pose(pinch, th0, back_m=back)
        p_lift = p_pre - pinch['raise_back_m']*self._axis() + np.array([0., 0., pinch['raise_above_m']])
        n = 12
        # the lift pose is a free-space waypoint the joint path passes on its way up: its wrist kept nearer neutral
        # (pinch.lift_wrist_deg), the raise brought the wrist flexion to 55.4 deg with the full range
        lift_lim = np.asarray(pinch['arm_range_deg'], float).copy()
        w = pinch['lift_wrist_deg']
        lift_lim[10:12] = [-w[0], w[0]]
        lift_lim[12:14] = [-w[1], w[1]]
        q = np.clip(q, np.radians(lift_lim[0::2]), np.radians(lift_lim[1::2]))
        for i in range(1, n + 1):
            q, ep, er = self._hik(kin, names, q, p_pre + (p_lift - p_pre)*i/n, r_pre, lim_deg=lift_lim)
        if ep > 4e-2 or er > .4:  # a waypoint in free space only
            raise ExpertFailure(f'lift IK: {1e3*ep:.1f} mm / {er:.3f} rad')
        self.record['arm_keys'] = dict(angles_deg=angles, q_deg=[np.degrees(x) for x in qs], pre_deg=np.degrees(q_pre),
                                       lift_deg=np.degrees(q), worst_turn=worst)
        return dict(angles=angles, turn=qs, pre=q_pre, lift=q, p_lift=p_lift)

    def _hand_touches(self):
        """Pairs (right hand link, other body) in contact now: where the hand is blocked."""
        snapshot, labels, out = self.contacts, self.scene.labels, set()
        if snapshot is None:
            return []
        for pair in snapshot.pairs:
            for mine, other in ((pair.body_a, pair.body_b), (pair.body_b, pair.body_a)):
                if mine >= 0 and f'/g1/{SIDE}_hand_' in labels[mine] or (mine >= 0 and f'/g1/{SIDE}_wrist' in labels[mine]):
                    name = labels[other] if other >= 0 else 'world'
                    if '/g1/' not in name:
                        out.add((labels[mine].split('/')[-1], name.split('/')[-1] if '/' in name else name))
        return sorted(out)

    def _drive(self, rows, settle_s, stop=None, converge_deg=None):
        """Stream right-arm joint rows (one per control period) through SONIC's upper-body command with a joint-space
        integral bias: SONIC under-tracks the arm in a steady way (measured: shoulder yaw 30 -> 10-14 deg, 60 ->
        17-25; the elbow sags 10-15 deg; the wrist 5-10 deg), so every period the bias grows by ki times the error of
        the row lag periods back against the measured arm (bounded by bias_max_deg); it carries over between streams.
        Then holds the last row settle_s. Returns the final joint error (deg) and the bias."""
        p = self.config['expert']['pinch']
        names = list(arm_joint_names(SIDE))
        idx = [UPPER_BODY.index(n) for n in names]
        upper = np.asarray(self._upper, float).copy()
        bias = getattr(self, '_jbias', np.zeros(len(names)))
        lim, ki, lag = math.radians(p['bias_max_deg']), p['bias_ki'], int(p['bias_lag'])
        rows = [np.asarray(r, float) for r in rows]
        seq = rows + [rows[-1]]*_periods(self, settle_s)
        stopped, trace = False, []
        wcap = np.radians(np.asarray(p['wrist_command_cap_deg'], float))
        iw = [names.index(f'{SIDE}_wrist_pitch_joint'), names.index(f'{SIDE}_wrist_yaw_joint')]
        for k, row in enumerate(seq):
            if converge_deg is not None and k >= len(rows) and k % 5 == 0 and                     np.abs(np.degrees(row - np.asarray(self._arm_now(names), float))).max() < converge_deg:
                break
            cmd_q = row + bias
            # the wrist command capped (pinch.wrist_command_cap_deg): the bias pushed the wrist flexion past the
            # natural limit on the raise (55.4 deg)
            cmd_q[iw] = np.clip(cmd_q[iw], -wcap, wcap)
            upper[idx] = cmd_q
            self.robot.command(mode=0, upper_body=upper.copy(), upper_body_velocity=np.zeros(len(upper)))
            self.control_period(1)
            meas = np.asarray(self._arm_now(names), float)
            ref = seq[max(0, k - lag)]
            bias = np.clip(bias + ki*(ref - meas), -lim, lim)
            if k % 10 == 0:
                trace.append(dict(k=k, ref=np.degrees(row).round(0).tolist(), cmd=np.degrees(row + bias).round(0).tolist(),
                                  meas=np.degrees(meas).round(0).tolist(), touch=self._hand_touches()))
            if stop is not None and stop():
                stopped = True
                break
        self._jbias = bias
        self._upper = upper.copy()
        self._upper[idx] = seq[-1]
        err = np.degrees(seq[-1] - np.asarray(self._arm_now(names), float))
        return dict(joint_error_deg=err.round(1).tolist(), bias_deg=np.degrees(bias).round(1).tolist(),
                    periods=len(seq), stopped=stopped, trace=trace)

    def _arm_now(self, names):
        body = dict(zip(self.robot.names, np.asarray(self.robot.obs['body_q'], float)))
        return [float(body[n]) for n in names]

    def _stream(self, label, pose_at, seconds, seed_at, q_prev, offset=True, tol=None, **kw):
        """Stream the right hand along pose_at(s) (s 0..1, minimum-jerk in time), the measured offset added to every
        target, open loop: each row solved by DLS from seed_at(s) (an interpolation of natural key poses) blended with
        the previous row, so the path stays on the keys' branch. Records the result, the wrist's worst bend and the
        hand's contacts; returns the last row."""
        kin, names = self._kin(), list(arm_joint_names(SIDE))
        self._set_measured(kin)
        steps = max(2, int(round(seconds/.02)))
        rows, worst, q = [], 0., np.asarray(q_prev, float)
        cl = getattr(self, '_closed', None)
        if cl and label.startswith('poke'):
            # closed loop on the hand (poke.closed_loop): the arm joints track within 1-2 deg but the body sways
            # the raised hand 1-2 cm; every chunk periods the hand is measured and a Cartesian correction (ki per
            # chunk, at most max_m) added to the targets, the rows re-solved on the measured body
            tol_ = tol if tol is not None else 1e-2
            corr = np.asarray(getattr(self, '_cart', np.zeros(3)), float)
            k, chunk, result, last = 1, int(cl.get('chunk', 5)), None, None
            while k <= steps:
                self._set_measured(kin)
                if last is not None:
                    ph_, _ = _hand_pose_world(self, SIDE)
                    corr = corr + cl.get('ki', .3)*(last - ph_)
                    nrm = np.linalg.norm(corr)
                    if nrm > cl.get('max_m', .02):
                        corr *= cl.get('max_m', .02)/nrm
                part = []
                for j in range(k, min(k + chunk - 1, steps) + 1):
                    t = j/steps
                    u = t*t*t*(10. - 15.*t + 6.*t*t)
                    pos, rot = pose_at(u)
                    q0 = .5*q + .5*np.asarray(seed_at(u), float)
                    q, ep, er = self._hik(kin, names, q0, pos + (self._offset if offset else 0.) + corr, rot,
                                          iters=150, ns=0.)
                    worst = max(worst, ep)
                    part.append(q.copy())
                if worst > tol_:
                    raise ExpertFailure(f'{label}: IK residual {1e3*worst:.1f} mm (closed loop)')
                last = pos + (self._offset if offset else 0.)
                rows += part
                result = self._drive(part, 0., stop=kw.get('stop'))
                if result['stopped']:
                    break
                k += chunk
            if not result['stopped']:
                result = self._drive([rows[-1]], kw.get('settle_s', self.config['expert']['pinch']['settle_s']),
                                     converge_deg=kw.get('converge_deg'))
            self._cart = corr
            result['cart_corr_mm'] = (1e3*corr).round(1).tolist()
            return self._stream_record(label, result, rows, pos, offset, kin, names)
        for k in range(1, steps + 1):
            t = k/steps
            u = t*t*t*(10. - 15.*t + 6.*t*t)
            pos, rot = pose_at(u)
            q0 = .5*q + .5*np.asarray(seed_at(u), float)
            q, ep, er = self._hik(kin, names, q0, pos + (self._offset if offset else 0.), rot, iters=150, ns=0.)
            worst = max(worst, ep)
            rows.append(q.copy())
        if worst > (tol if tol is not None else {'raise': 1.5e-2, 'to_pre': 3e-2, 'retreat': 5e-2, 'turn_back': 5e-2,
                                                 'retry_back': 5e-2, 'hold_pre': 1.5e-2}.get(label, 1e-2)):
            raise ExpertFailure(f'{label}: IK residual {1e3*worst:.1f} mm')
        result = self._drive(rows, kw.get('settle_s', self.config['expert']['pinch']['settle_s']), stop=kw.get('stop'),
                             converge_deg=kw.get('converge_deg'))
        return self._stream_record(label, result, rows, pos, offset, kin, names)

    def _stream_record(self, label, result, rows, pos, offset, kin, names):
        ph, rh = _hand_pose_world(self, SIDE)
        result['position_error_m'] = float(np.linalg.norm(ph - pos - (self._offset if offset else 0.)))
        result['cmd_last_deg'] = np.degrees(rows[-1]).round(1).tolist()
        result['measured_deg'] = np.degrees(self._arm_now(names)).round(1).tolist()
        result['arm_names'] = names
        self._set_measured(kin)
        pm, rm = kin.hand_pose(SIDE)
        ph, rh = _hand_pose_world(self, SIDE)
        result['fk_vs_sim_m'] = float(np.linalg.norm(pm - ph))
        result['fk_goal_m'] = float(np.linalg.norm(pm - pos))
        wrist = np.degrees(np.abs(np.array(rows)[:, [names.index(f'{SIDE}_wrist_pitch_joint'),
                                                    names.index(f'{SIDE}_wrist_yaw_joint')]])).max(0)
        result['wrist_max_deg'] = dict(deviation=float(wrist[0]), flexion=float(wrist[1]))
        self.record.setdefault(label, []).append(result)
        self.record.setdefault(f'{label}_touches', []).append(self._hand_touches())
        return np.asarray(rows[-1], float).copy()

    def _pinch_error(self, pinch, back_m=0.):
        """Measured pinch centre minus its target (pinch.knob_point_m, back_m in front)."""
        p, r = _hand_pose_world(self, SIDE)
        point = p + r @ np.asarray(pinch['mid_h'], float)
        target = np.asarray(pinch['knob_point_m'], float) - back_m*self._axis() + getattr(self, '_side', 0.)*self._side_vec(pinch, r)
        return (point - target).tolist()

    def _lower_arm(self) -> dict:
        names = list(self.robot.names)
        goal = {n: float(self._stand_body[names.index(n)]) for n in arm_joint_names(SIDE)}
        path = plan_joints(self, SIDE, goal, speed_mps=self.config['expert']['pinch']['raise_speed_mps'],
                           exclude_bodies=object_bodies(self, MICROWAVE), clearance_m=0.)
        if not path.success:
            _notice(self, f'lowering the arm not planned ({path.status})')
            return dict(status=path.status)
        # streamed through _drive like the raise, keeping the joint bias continuous (execute_reach dropped it:
        # a 6-8 deg wrist out-and-back at the start of the lowering, the twitch gate)
        return self._drive(list(np.asarray(path.positions, float)), self.config['expert']['pinch']['settle_s'])

    # state and reward --------------------------------------------------------------------------------------------------

    def power_deg(self):
        return math.degrees(float(self.scene.joint_q(self.config['expert']['power_joint'])))

    def timer_deg(self):
        return math.degrees(float(self.scene.joint_q(self.config['expert']['timer_joint'])))

    def lamp_on(self) -> bool:
        """The oven lamp rule of the asset (interaction.lamp.on_when): the power knob above 85 deg, the door shut."""
        door = math.degrees(float(self.scene.joint_q(self.config['expert']['door_joint'])))
        return self.power_deg() > 85. and door > -2.

    def power_at_level(self):
        success = self.config['success']
        deg = self.power_deg()
        target = success['power_level']*POWER_PITCH_DEG
        return self.reward.custom('power_at_level', abs(deg - target) <= success['tolerance_deg'],
                                  power_deg=round(deg, 2), target_deg=target)

    def hand_released(self):
        contacts = self._knob_contacts() if self.contacts is not None else dict(thumb=False, fingers=[], palm=False)
        touching = contacts['thumb'] or bool(contacts['fingers']) or contacts['palm']
        return self.reward.custom('hand_released', not touching, contacts=contacts)

    def task_state(self) -> dict:
        return dict(power_deg=self.power_deg(), timer_deg=self.timer_deg(), lamp_on=self.lamp_on())

    def run_reward(self) -> bool:
        return self.reward.check([self.power_at_level(), self.hand_released(), self.reward.standing()])

    def get_score(self) -> float:
        """100: the power knob at the level, the hand off it, standing."""
        return self.reward.score([(100., [self.power_at_level(), self.hand_released(), self.reward.standing()])])
