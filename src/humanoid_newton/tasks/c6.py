"""c6: open the latched bathroom door, take the tea bottle from the vanity, put it on the dining table.

Scene ``kosmo_home_crossroom_001`` (Kosmo v1 home_1). Configuration: ``configs/tasks/c6.yaml``.

Door opening (right hand, ``expert.door.hand``): the arm rises to a natural pose with the hand flat (palm down) above
the lever's bar (expert.whole_body.natural_arm_ik; only the palm-down axis is held, the hand's turn about the vertical is
the natural one: the fingers cross the bar diagonally), comes down onto the bar and presses the lever until it turns
past the latch's release (measured lever angle), leans the waist forward with the lever held down so the leaf opens a
few degrees (measured hinge angle; expert.bimanual.move_hands), lifts straight off the lever, puts the open palm on the
leaf and walks through the doorway with the arm held, pushing the leaf open, then lowers the arm and walks to the
vanity. The hand moves are straight paths (expert.reach.plan_line) relative to the measured hand.
"""
import json
import math

import numpy as np

from humanoid_newton.env.robot import CONTROL_STEPS, HAND_OPEN, UPPER_BODY
from humanoid_newton.env.task_env import ExpertFailure, TaskEnv
from humanoid_newton.expert import hands_open, stand, walk_to
from humanoid_newton.expert.bimanual import WAIST, commanded_body, move_hands
from humanoid_newton.expert.grasp import _hand_pose_world, quat_xyzw_to_rotation, grasp, hand_contacts, object_bodies, object_geometry
from humanoid_newton.expert.locomotion import turn_to
from humanoid_newton.expert.grasp_pose import pose7
from humanoid_newton.expert.hand_frames import OPEN_THUMB_OPPOSED
from humanoid_newton.expert.reach import (ArmKinematics, ReachPlan, arm_joint_names, execute_reach, measured_joints,
                                         plan_joints, plan_line, plan_reach)
from humanoid_newton.expert.whole_body import arm_ik, natural_arm_ik
from scipy.spatial.transform import Rotation

DOOR = 'bathroom_door'
BOTTLE = 'tea_bottle'
HINGE, LEVER = f'{DOOR}/physics/hinge', f'{DOOR}/physics/handle_joint'
# Door asset geometry (assets/articulated/project/kosmo_home_bathroom_door_001, leaf frame: x along the closed leaf from
# the hinge, y the corridor face's normal, z up from the leaf's bottom).
LEVER_AXIS_LOCAL = np.array([.617, 0., .993])
BAR_TOP_LOCAL = np.array([.525, .060, .995])  # top of the corridor-side lever bar (capsule radius 7 mm), 9.2 cm out
# from the lever axis (2 cm from its tip): the hand 4.8 cm clear of the latch-side jamb. At 0.540 the
# hand rested on the jamb's V9 box (0-2 mm) and stayed 2-6 cm off above the bar; the fingers landing towards
# the tip are held by the closed-loop settle above the bar and the curl over it instead.
LEAF_FACE_Y = .025
LEAF_BOX_LOCAL = (np.array([.01, -.025, .02]), np.array([.655, .025, 2.218]))  # the leaf's collision box, leaf frame
# INSPIRE hand points (hand_base_link frame, the right hand mirrors the left about its palm): the finger pads 15 cm out
# along the fingers (palm side) and the fingertips. At 12 cm the tips (18 cm) reached 7 mm into the leaf behind the bar
# (6 cm off its face): the reach above the bar stalled 57 mm short against the door.
FINGER_CONTACT_H = dict(left=np.array([.021, .15, -.015]), right=np.array([-.021, .15, .012]))
FINGERTIP_H = dict(left=np.array([.005, .18, -.015]), right=np.array([-.005, .18, .012]))
# The palm normal side (left +x_h, right -x_h) held pointing down; the hand's turn about the vertical is free (axis_h).
PALM_AXIS_H = dict(left=np.array([1., 0., 0.]), right=np.array([-1., 0., 0.]))
PALM_DOWN = dict(left=np.column_stack([[0., 0., -1.], [1., 0., 0.], [0., -1., 0.]]),
                 right=np.column_stack([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]]))
# The palm (the side the fingers close to), its centre 6 cm up the hand: the palm that pushes the leaf from the doorway.
PALM_H = dict(left=np.array([.03, .06, -.015]), right=np.array([-.03, .06, .012]))
UNLATCH_MARGIN_RAD = math.radians(21.)  # press until the lever is this far down (the latch releases at 18 deg)
UNLATCHED_OPEN_RAD = math.radians(1.)  # or the leaf has already moved this far off its stop (the bolt is out)


def _periods(env, seconds) -> int:
    return max(1, int(round(seconds/(CONTROL_STEPS*env.scene.dt_s))))


def _plain(value):
    return value.tolist() if isinstance(value, np.ndarray) else float(value)


class c6(TaskEnv):  # noqa: N801 (RoboDojo rule: class name == task id)
    read_contacts = True

    def play_expert(self) -> None:
        expert, success = self.config['expert'], self.config['success']
        self.record = {}
        self._bottle_up_index = None
        self._lower_pending = None
        self._arm_cmd = None
        self._bottle_up()  # the bottle stands at the start: its up axis
        try:
            self.stage = 'open_hands'
            hands_open(self)
            self._stand_body = np.asarray(self.robot.obs['body_q'], float).copy()
            self.stage = 'walk_to_door'
            door = expert['door_stance_lever'] if expert['door'].get('first_push_with') == 'lever' else expert['door_stance']
            # the walk aims walk_offset_m past the stance: its single walk stopped 5-15 cm short along the approach
            # from the corridor, putting the bar out of the arm's reach
            aim = np.asarray(door['xy_m'], float) + np.asarray(door.get('walk_offset_m', [0., 0.]), float)
            arm_cb = self._quiet_arms(within_m=door.get('quiet_arms_within_m', 1.0))
            if door.get('narrow_on_walk'):
                # the corridor has walls on both sides: SONIC's arm swing brushed them;
                # the arms come in from the first step and stay in to the stance
                arm_cb = self._narrow_arms(door.get('narrow_s', self.config['expert']['timing'].get('lower_on_walk_s', 1.2)))
            # (raised on the whole last metre the hand slowed SONIC's walk to the door 8 -> 10 s, up to 22 s: the
            # door walk keeps the arms quiet; raise_on_door_walk)
            if expert['door'].get('mode') == 'palm' and expert['door'].get('raise_on_door_walk'):
                # the push planned at the stance before the walk: the hand comes up to its ready pose on the last metre
                plan = self._plan_palm_push(expert['door']['palm_push'], self._predicted_root(door['xy_m'], door['yaw_deg']),
                                            np.asarray(self.robot.obs['body_q'], float), -self.scene.joint_q(HINGE))
                if plan is not None and plan[3] is not None:
                    arm_cb = self._raise_arm(plan[3], within_m=door.get('quiet_arms_within_m', 1.0),
                                             seconds=expert['door'].get('raise_s', 1.2))
            self.record['walk_to_door'] = self._walk(aim, door['yaw_deg'], expert['speed_mps'], stance=door,
                                                  arm=arm_cb,
                                                  radius_m=door['radius_m'], yaw_tol_deg=door['yaw_tol_deg'],
                                                  via=[tuple(v) for v in np.reshape(door.get('via_xy_m', []), (-1, 2))],
                                                  slow_from_m=door.get('slow_from_m'), slow_speed_mps=door.get('slow_speed_mps'))
            # lever mode: a correction only where the bar is outside the arm's pressing range (door.reach_range_m)
            if expert['door'].get('mode') == 'palm':
                self.record['door_stance_corrections'] = self._stance_corrections(door, expert['speed_mps'])
                self._open_door_by_palm()
            else:
                self._open_door_lever(expert)
            self.record['door_after_walk_in_start'] = self._door_state()
            self.stage = 'walk_in'
            inside = expert['inside']
            # aimed aim_ahead_m beyond the stance along its heading: the walks in stopped 11-21 cm short of it and the
            # correction then took 2-5 s before the grasp
            yaw_in = math.radians(inside['yaw_deg'])
            aim_in = np.asarray(inside['xy_m'], float) + inside.get('aim_ahead_m', 0.)*np.array([math.cos(yaw_in), math.sin(yaw_in)])
            self.record['walk_in'] = self._walk(aim_in, inside['yaw_deg'], expert['speed_mps'], stance=inside,
                                             radius_m=inside['radius_m'], yaw_tol_deg=inside['yaw_tol_deg'],
                                             via=[tuple(v) for v in np.reshape(inside.get('via_xy_m', []), (-1, 2))],
                                             slow_from_m=inside.get('slow_from_m'), slow_speed_mps=inside.get('slow_speed_mps'),
                                             open_cmd=OPEN_THUMB_OPPOSED,
                                             **({'arm': self._narrow_arms(expert['timing']['lower_on_walk_s'])}
                                                if expert['door'].get('mode') == 'palm' else {}))
            # a correction only when the walk stopped short of the stance by more than inside['short_max_m'] along its
            # heading: every straight-approach failure (22) came from 7.7-19 cm short, the grasps that worked
            # from -18 to +6.5 cm; a full correction took 2.5 s for 1.5 cm
            short = float((np.asarray(inside['xy_m'], float) - self.robot.pelvis_pose()[0][:2])
                          @ np.array([math.cos(yaw_in), math.sin(yaw_in)]))
            self.record['inside_short_m'] = short
            self.record['inside_corrections'] = (self._stance_corrections(dict(inside, corrections=1), expert['speed_mps'])
                                                 if short > inside.get('short_max_m', 9.) else [])
            self._take_bottle()
            self._walk_out_to_table()
            self._place_bottle()
            self.stage = 'stand'
            # the standing arms held (SONIC's own idle upper body ended with the right wrist 47 deg sideways)
            self.robot.command(mode=0, upper_body=np.asarray(self._stand_body, float),
                               upper_body_velocity=np.zeros(len(self._stand_body)))
            self.control_period(_periods(self, expert['final_stand_s']))
        finally:  # evidence of the expert's steps, also when one fails
            self.record['door_end'] = self._door_state()
            if self.out_dir is not None:
                (self.out_dir/'expert_record.json').write_text(json.dumps(self.record, indent=1, default=_plain))

    # door geometry ---------------------------------------------------------------------------------------------------

    def _door_frame(self):
        item = next(o for o in self.scene.definition['fixed_objects'] if o['name'] == DOOR)
        yaw = math.radians(item['rotation_deg'][2])
        return (np.asarray(item['position_m'], float), np.array([math.cos(yaw), math.sin(yaw), 0.]),
                np.array([-math.sin(yaw), math.cos(yaw), 0.]))

    def _door_point(self, local, hinge_rad=0., lever_rad=0.):
        """World point of a leaf-local point with the leaf at ``hinge_rad`` and, for a point on the lever, the lever at
        ``lever_rad`` (both joint angles: negative opens / presses down)."""
        origin, x, y = self._door_frame()
        p = np.asarray(local, float).copy()
        if lever_rad:
            d = p - LEVER_AXIS_LOCAL
            c, s = math.cos(lever_rad), math.sin(lever_rad)
            p = LEVER_AXIS_LOCAL + np.array([c*d[0] + s*d[2], d[1], -s*d[0] + c*d[2]])
        c, s = math.cos(hinge_rad), math.sin(hinge_rad)
        xr, yr = c*x + s*y, -s*x + c*y
        return origin + p[0]*xr + p[1]*yr + np.array([0., 0., p[2]])

    def _door_state(self) -> dict:
        try:
            return dict(hinge_deg=math.degrees(self.scene.joint_q(HINGE)), lever_deg=math.degrees(self.scene.joint_q(LEVER)))
        except Exception as error:  # noqa: BLE001 (evidence only)
            return dict(error=str(error))

    def _stance_corrections(self, stance, speed, holding=()) -> list:
        """Short walks facing the stance's heading (no turn) while the pelvis is outside the stance's radius: the
        final in-place turn of walk_to moved the pelvis up to 11 cm off the door stance."""
        out = []
        for _ in range(stance.get('corrections', 2)):
            position, _ = self.robot.pelvis_pose()
            error = float(np.linalg.norm(np.asarray(stance['xy_m'], float) - position[:2]))
            if error <= stance['radius_m']:
                break
            self.stage = 'stance_correction'
            extra = dict(open_cmd=OPEN_THUMB_OPPOSED) if stance.get('open_thumb') else {}
            if not holding and not getattr(self, '_lower_pending', None):
                extra['arm'] = self._quiet_arms()
            out.append(dict(before_m=error, walk=self._walk(stance['xy_m'], stance['yaw_deg'], max(speed*.5, .2), **extra,
                                                         radius_m=stance['radius_m'], yaw_tol_deg=stance['yaw_tol_deg'],
                                                         face_travel=False, max_walks=1, holding=holding)))
        return out

    # door opening ----------------------------------------------------------------------------------------------------

    def _kin(self):
        kin = getattr(self, '_arm_kinematics', None)
        if kin is None:
            kin = self._arm_kinematics = ArmKinematics()
        return kin

    def _sag(self, side, point_h) -> np.ndarray:
        """Where the commanded arm puts a hand point (forward kinematics on the measured body) minus where it is
        measured: the arm's give under its load (here the lever's spring), world metres."""
        names, kin = list(self.robot.names), self._kin()
        body = np.asarray(self.robot.obs['body_q'], float).copy()
        cmd = commanded_body(self)
        for n in arm_joint_names(side):
            body[names.index(n)] = cmd[names.index(n)]
        kin.set(np.asarray(self.robot.obs['floating_base_pose'], float), dict(zip(names, body)))
        p, r = kin.hand_pose(side)
        kin.set(np.asarray(self.robot.obs['floating_base_pose'], float), dict(zip(names, np.asarray(self.robot.obs['body_q'], float))))
        measured, _, _ = self._measured_point(side, point_h)
        return p + r @ point_h - measured

    def _shoulder_to_bar(self) -> float:
        """The measured right (door hand) shoulder's distance to the lever bar's top, m."""
        side, kin, names = self.config['expert']['door']['hand'], self._kin(), list(self.robot.names)
        kin.set(np.asarray(self.robot.obs['floating_base_pose'], float),
                dict(zip(names, np.asarray(self.robot.obs['body_q'], float))))
        shoulder = kin.body_pose(f'{side}_shoulder_pitch_link')[0]
        return float(np.linalg.norm(self._door_point(BAR_TOP_LOCAL) - shoulder))

    def _measured_point(self, side, point_h):
        p, r = _hand_pose_world(self, side)
        return p + r @ point_h, p, r

    def _line(self, side, start, delta, speed, *, correct, stop=None, settle=True, label='', settle_s=None,
              settle_kw=None, initial_bias=None):
        """Straight move of the hand by ``delta`` (world, m) from the commanded pose ``start`` (position, rotation);
        returns the new commanded pose and the execution record."""
        goal = (start[0] + delta, start[1])
        plan = plan_line(self, side, pose7(*goal), start_pose=pose7(*start), speed_mps=speed,
                         start_arm=getattr(self, '_arm_cmd', None), exclude_bodies=object_bodies(self, DOOR), clearance_m=0.)
        if not plan.success:
            raise ExpertFailure(f'{label}: the {side} hand line was not planned ({plan.status})')
        result = self._exec(plan, correct=correct, stop=stop, settle=settle,
                            **({} if settle_s is None else dict(settle_s=settle_s)), **(settle_kw or {}),
                            **({} if initial_bias is None else dict(initial_bias=np.asarray(initial_bias, float))))
        return goal, dict(result, door=self._door_state())

    def _exec(self, plan, **kw):
        """execute_reach with the task's short settle (expert.timing.reach_settle_s): the default 2 s settle held every
        reach still for up to 2 s, visible pauses between key actions."""
        kw.setdefault('settle_s', self.config['expert']['timing']['reach_settle_s'])
        result = execute_reach(self, plan, **kw)
        # the next straight line starts from this command, not from the still-moving measured arm: with the short
        # settle the touch planned from the measured arm jumped 2.4 rad onto another IK branch
        # the plan's own end joints (the command adds the correction's bias: chaining from it gave press lines without
        # IK)
        # lines are planned from the measured arm (chaining them from the last plan's joints or command gave touch /
        # press lines without IK in 2-4 of 6 attempts); the reaches that must land settle longer instead
        # (expert.door.bar_settle_s)
        self._arm_cmd = None
        return result

    def _mh(self, *args, **kw):
        """move_hands; the arm's command is then no longer a plan's end."""
        self._arm_cmd = None
        result = move_hands(self, *args, **kw)
        self._arm_cmd = None
        return result

    def _walk(self, xy, yaw_deg, speed, **kw):
        """walk_to with the task's short settle after a stop, the arm lowered on the way when a lowering is pending."""
        timing = self.config['expert']['timing']
        self._arm_cmd = None
        stance = kw.pop('stance', None)
        if stance is not None:
            # one walk per stance, the stop accepted (a re-walk and a correction of the last 5-11 cm took 2-7 s and did
            # not get closer: SONIC's short walks), and per-stance walk options
            for key in ('face_goal_within_m', 'max_walks', 'face_travel', 'final_turn', 'timeout_s', 'settle_s'):
                if stance.get(key) is not None:
                    kw.setdefault(key, stance[key])
        kw.setdefault('settle_s', timing['walk_settle_s'])
        if getattr(self, '_lower_pending', None) and 'arm' not in kw and 'holding' not in kw:
            kw['arm'] = self._lowering_arm(timing['lower_on_walk_s'])
        # no SONIC arm swing on the walk's final turn either: there the free left hand rose towards the door
        # (it read as reaching with the left hand) and the right hand into the vanity's edge
        kw.setdefault('arm_on_turn', True)
        return walk_to(self, xy, yaw_deg, speed, **kw)

    def _narrow_body(self):
        """The standing body with both arms drawn in for a doorway (expert.narrow_arms: shoulder pitch forward, roll in,
        elbow bent, the wrists as they stand): the hanging hands reached 0.27 m out, the doorway is 0.66 m wide with its
        jambs' V9 boxes 2-4 cm proud, and the step in stuck with a hand on each jamb."""
        n = self.config['expert'].get('narrow_arms')
        body = np.asarray(self._stand_body, float).copy()
        if not n:
            return body
        names = list(self.robot.names)
        for side, out in (('left', 1.), ('right', -1.)):
            body[names.index(f'{side}_shoulder_pitch_joint')] -= n['pitch_rad']
            body[names.index(f'{side}_shoulder_roll_joint')] -= out*n['roll_in_rad']
            body[names.index(f'{side}_elbow_joint')] += n['elbow_rad']
        return body

    def _narrow_arms(self, seconds=0.8, right_back=None):
        """A walk_to arm callback bringing both arms (and the waist) from the command to the narrow doorway pose over
        ``seconds`` (smoothstep), the wrists first, then holding it."""
        names = list(self.robot.names)
        idx = [names.index(n) for n in list(arm_joint_names('left')) + list(arm_joint_names('right')) + list(WAIST)]
        wrist = [names.index(n) for n in list(arm_joint_names('left')) + list(arm_joint_names('right')) if 'wrist' in n]
        start = commanded_body(self).copy()
        goal = start.copy()
        goal[idx] = self._narrow_body()[idx]
        if right_back:
            # the right arm a little back and in instead (the step in: its drawn-in hand, 0.10 m ahead of the pelvis,
            # met the coasting leaf at the end of the step in most knocks; back 0.2 / in 0.2 / elbow 0.2 rad puts it
            # 0.07 m behind the pelvis at the same 0.15 m to the right, offline FK)
            for joint, key in (('shoulder_pitch', 'pitch_rad'), ('shoulder_roll', 'roll_in_rad'), ('elbow', 'elbow_rad')):
                k = names.index(f'right_{joint}_joint')
                goal[k] = self._stand_body[k] + right_back.get(key, 0.)
        t0 = self.scene.sim_time_s

        def arm(distance):
            elapsed = self.scene.sim_time_s - t0
            f = min(1., elapsed/seconds)
            f = f*f*(3. - 2.*f)
            row = (1. - f)*start + f*goal
            g = min(1., elapsed/(0.35*seconds))
            g = g*g*(3. - 2.*g)
            row[wrist] = (1. - g)*start[wrist] + g*goal[wrist]
            return row
        self._lower_pending = None
        return arm

    def _quiet_arms(self, seconds=0.5, within_m=None):
        """A walk_to arm callback holding both arms (and the waist) at the standing pose, blended there from where they
        are measured over ``seconds``; with ``within_m`` SONIC swings the arms until the remaining distance falls under
        it. On the short corrective steps at the door SONIC's own swing lifted the free left hand towards the leaf, which
        read as reaching for the door with the left hand first (its pinky touched the latch-side
        jamb)."""
        names = list(self.robot.names)
        idx = [names.index(n) for n in list(arm_joint_names('left')) + list(arm_joint_names('right')) + list(WAIST)]
        state = {}

        def arm(distance):
            if within_m is not None and distance > within_m and not state:
                return None
            if not state:
                state['t0'] = self.scene.sim_time_s
                state['row'] = commanded_body(self).copy()
                state['start'] = np.asarray(self.robot.obs['body_q'], float)[idx].copy()
            f = min(1., (self.scene.sim_time_s - state['t0'])/seconds)
            f = f*f*(3. - 2.*f)
            row = state['row'].copy()
            row[idx] = (1. - f)*state['start'] + f*self._stand_body[idx]
            return row
        return arm

    def _lowering_arm(self, seconds):
        """A walk_to arm callback bringing the pending arm from its command to the standing pose over ``seconds``
        (smoothstep) while the robot walks: the arm is lowered on the way instead of before it."""
        side = self._lower_pending
        self._lower_pending = None
        names = list(self.robot.names)
        start = commanded_body(self).copy()
        goal = start.copy()
        for n in list(arm_joint_names(side)) + list(WAIST):
            goal[names.index(n)] = self._stand_body[names.index(n)]
        t0 = self.scene.sim_time_s
        wrist = [names.index(n) for n in arm_joint_names(side) if 'wrist' in n]

        def arm(distance):
            elapsed = self.scene.sim_time_s - t0
            f = min(1., elapsed/seconds)
            f = f*f*(3. - 2.*f)
            row = (1. - f)*start + f*goal
            # the wrist straightens first (in the first 35 % of the lowering): from the palm-forward push pose the
            # straight joint blend held it bent 52-88 deg through the walk (30 in an approved run)
            g = min(1., elapsed/(0.35*seconds))
            g = g*g*(3. - 2.*g)
            row[wrist] = (1. - g)*start[wrist] + g*goal[wrist]
            return row
        return arm

    def _unlatched(self) -> bool:
        return self.scene.joint_q(LEVER) <= -UNLATCH_MARGIN_RAD or self.scene.joint_q(HINGE) <= -UNLATCHED_OPEN_RAD

    def _open_door_by_palm(self) -> None:
        """The door stands ajar (the scan shows a gap at the latch side, so the door is left ajar and
        pushed open with the right palm, no lever): from the door stance the palm pushes the leaf from its few degrees
        along its arc (expert.door.palm_push), the hand comes off, the robot steps in onto the inner stance with the arm
        coming down, and the palm pushes the leaf on to its stop (expert.door.inner_push). Every palm pose is a natural
        arm pose within the wrist limits (expert.door.wrist_limits: a rule against a person's impossible
        wrist), the push a joint path through them."""
        expert = self.config['expert']['door']
        record = self.record['door'] = {}
        waist0 = {n: float(v) for n, v in zip(WAIST, commanded_body(self)[[list(self.robot.names).index(n) for n in WAIST]])}
        if expert.get('first_push_with') == 'lever':
            # variant: the first push with the hand on the lever (as the first version, the door here
            # ajar and unlatched, so the lever needs no press), the second with the palm
            self._reach_bar(record, '')
            self._push_lever(record, 'push', expert['lever_push'], waist0)
            self._release_lever(record, 'release', waist0)
        else:
            self._palm_push(record, 'push', expert['palm_push'], waist0)
        # the leaf swings on after the thrown push: wide open (walk_in_open_deg), the robot walks in from where it stands
        self.control_period(_periods(self, expert.get('swing_wait_s', .5)))
        record['after_push'] = self._door_state()
        if -math.degrees(self.scene.joint_q(HINGE)) >= expert.get('walk_in_open_deg', 70.):
            record['after_release'] = self._door_state()
            return
        step_min = expert.get('step_min_deg')
        if step_min:
            # the step in catches the leaf unless it is open far enough when the step starts: of 17 successes
            # all 10 that stepped below 23 deg knocked the door (knocking the door must never happen),
            # 6 of 7 from 24 deg up did not. The coasting leaf (about 20 deg/s just after the push) is given up
            # to step_wait_max_s; a door still short of step_min_deg ends the run (it would be screened out after
            # another minute of simulation).
            end = self.scene.sim_time_s + expert.get('step_wait_max_s', .6)
            while -math.degrees(self.scene.joint_q(HINGE)) < step_min and self.scene.sim_time_s < end:
                self.control_period(1)
            record['before_step'] = self._door_state()
            opened = -math.degrees(self.scene.joint_q(HINGE))
            if opened < step_min:
                raise ExpertFailure(f'the first push left the door at {opened:.0f} deg (< {step_min:.0f}): the step in '
                                    'would knock it')
        inner = self.config['expert']['inner']
        self.stage = 'step_in'
        arm_cb = self._narrow_arms(self.config['expert']['timing']['lower_on_walk_s'], right_back=inner.get('right_back'))
        if expert.get('raise_on_walk'):
            # the second push planned at the inner stance before the step: the right hand goes from the first push
            # straight to its ready pose on the step (lowered and raised again, the arm took 2 s more)
            plan = self._plan_palm_push(expert['inner_push'], self._predicted_root(inner['xy_m'], inner['yaw_deg']),
                                        np.asarray(self.robot.obs['body_q'], float), -self.scene.joint_q(HINGE))
            if plan is not None and plan[3] is not None:
                arm_cb = self._raise_arm(plan[3], seconds=expert.get('raise_s', 1.2), narrow_left=True)
        inner_xy = self._inner_clear_xy(inner, record)
        record['to_inner'] = dict(self._walk(inner_xy, inner['yaw_deg'], self.config['expert']['speed_mps'], stance=inner,
                                             radius_m=inner['radius_m'], yaw_tol_deg=inner['yaw_tol_deg'], arm=arm_cb),
                                  door=self._door_state())
        if -math.degrees(self.scene.joint_q(HINGE)) < expert['inner_push']['goal_deg'] - expert['inner_push'].get('skip_within_deg', 8.):
            self._palm_push(record, 'inner_push', expert['inner_push'], waist0)
        record['after_release'] = self._door_state()

    def _inner_clear_xy(self, inner, record):
        """The inner stance moved back along its heading (steps of 2 cm, up to inner['back_max_m']) until both arms in
        the narrow doorway pose stand inner['leaf_clearance_m'] off the leaf at its present angle (privileged scene
        geometry; the leaf only swings on, away from the robot). From the fixed stance the step caught up with the
        coasting leaf and the right hand knocked it open (knocking the door must never happen;
        the hand on the leaf in 9 of 9 audited knocks)."""
        xy = np.asarray(inner['xy_m'], float)
        need = inner.get('leaf_clearance_m')
        if not need:
            return xy
        yaw = math.radians(inner['yaw_deg'])
        back = -np.array([math.cos(yaw), math.sin(yaw)])
        names, body, hinge = list(self.robot.names), self._narrow_body(), self.scene.joint_q(HINGE)
        step = .02
        for k in range(int(round(inner.get('back_max_m', .2)/step)) + 1):
            cand = xy + step*k*back
            root = self._predicted_root(cand, inner['yaw_deg'])
            clear = min(self._leaf_clearance(side, root, body, list(arm_joint_names(side)),
                                             [body[[names.index(n) for n in arm_joint_names(side)]]], hinge)
                        for side in ('right', 'left'))
            if clear >= need:
                break
        record['inner_back_m'], record['inner_leaf_clearance_m'] = round(step*k, 3), round(clear, 3)
        return cand

    def _joint_seconds(self, a, b):
        """Duration of a straight joint path: its largest joint move at expert.timing.joint_rad_s (the wrist overshot
        its path at 3.6 rad/s), at least expert.timing.joint_min_s."""
        timing = self.config['expert']['timing']
        return max(timing.get('joint_min_s', .8), float(np.abs(np.asarray(b) - np.asarray(a)).max())/timing.get('joint_rad_s', 1.))

    def _wrist_limits(self):
        return {k[:-4]: math.radians(v) for k, v in self.config['expert']['door']['wrist_limits'].items()}

    def _joint_plan(self, side, poses, seconds, dt=.02, throw=False):
        """A ReachPlan streaming the arm through ``poses`` (rows of arm_joint_names(side)) in ``seconds``: piecewise
        linear in joint space, smoothstep in time; ``throw``: speeding up over the first 40 % and then on at 1.25 times
        the mean speed to the end (a push that lets the leaf swing on, as a person pushes a door open)."""
        arm = list(arm_joint_names(side))
        poses = np.asarray(poses, float)
        n = max(2, int(round(seconds/dt)))
        u = np.linspace(0., 1., n)
        if throw:
            t1, a = .4, 1./(.4*1.6)
            u = np.where(u < t1, a*u*u, a*t1*t1 + 2.*a*t1*(u - t1))*(len(poses) - 1)
        else:
            u = u*u*(3. - 2.*u)*(len(poses) - 1)
        lo = np.minimum(np.floor(u).astype(int), len(poses) - 2)
        frac = (u - lo)[:, None]
        rows = poses[lo]*(1. - frac) + poses[lo + 1]*frac
        position, quat_wxyz = self.robot.pelvis_pose()
        request = dict(pelvis_pose_world_xyz_xyzw=np.r_[position, quat_wxyz[1:], quat_wxyz[0]].tolist(),
                       start_q=measured_joints(self), planned_joint_names=arm)
        return ReachPlan(side=side, success=True, status='JOINT_PATH', joint_names=arm, positions=rows, dt_s=dt,
                         planning_wall_time_s=0., goal_pose=np.zeros(7), limits={}, request=request, response={})

    def _palm_pose_on_leaf(self, push, opening_rad, depth):
        """The right palm's pose on the leaf open ``opening_rad``: its point push['s_m'] from the hinge, push['z_m'] up,
        ``depth`` off the corridor face (negative: into it), the palm facing the leaf."""
        side = self.config['expert']['door']['hand']
        origin, x, yd = self._door_frame()
        hinge_rad = -opening_rad
        c, sn = math.cos(hinge_rad), math.sin(hinge_rad)
        normal = -(-sn*x + c*yd)
        p = self._door_point([push['s_m'], LEAF_FACE_Y + depth, push['z_m']], hinge_rad)
        xh = -normal if side == 'right' else normal
        return p, np.column_stack([xh, [0., 0., 1.], np.cross(xh, [0., 0., 1.])])

    def _predicted_root(self, xy, yaw_deg):
        """The floating base pose the robot will have standing at ``xy`` facing ``yaw_deg`` (its present height and
        tilt kept): to plan an arm pose before arriving."""
        root = np.asarray(self.robot.obs['floating_base_pose'], float).copy()
        tilt = Rotation.from_quat([root[4], root[5], root[6], root[3]])
        turn = Rotation.from_euler('z', math.radians(yaw_deg) - self.robot.yaw())
        q = (turn*tilt).as_quat()
        root[0], root[1] = xy
        root[3:7] = [q[3], q[0], q[1], q[2]]
        return root

    def _plan_palm_push(self, push, root, body, start):
        """Natural arm poses within the wrist limits along the leaf's arc from ``start`` (opening, rad) for the robot
        at ``root`` (body ``body``): the risen pose rise_gap_m off the leaf, the contact (gap_m) and the push into it
        (press_in_m) step_deg apart to goal_deg, from the contact in push['contacts'] going furthest; and the ready pose
        (the risen hand drawn back towards the body and down, solved next to it). Returns (poses, reached, first,
        ready) or None."""
        expert = self.config['expert']['door']
        side, kin, names = expert['hand'], self._kin(), list(self.robot.names)
        # push['wrist_limits'] overrides the door's for this push (a margin for the wrist's growth along the arc and
        # SONIC's overshoot: second rises measured 41-68 deg bend against a planned 50 at most)
        limits = {k[:-4]: math.radians(v) for k, v in push.get('wrist_limits', expert['wrist_limits']).items()}
        goal = math.radians(push['goal_deg'])
        angles = [start] + list(np.arange(start, goal, math.radians(push.get('step_deg', 5.)))) + [goal]
        arm = list(arm_joint_names(side))
        body0 = np.asarray(body, float)
        results = []
        for s_m, z_m in push.get('contacts', [[push['s_m'], push['z_m']]]):
            contact = dict(push, s_m=s_m, z_m=z_m)
            body = body0.copy()
            poses, reached, first = [], start, None
            for k, opening in enumerate(angles):
                p, r = self._palm_pose_on_leaf(contact, opening, push['rise_gap_m'] if k == 0 else
                                               (push['gap_m'] if k == 1 else -push['press_in_m']))
                sol, ep, er, info = natural_arm_ik(kin, root, body, names, side, p, r, point_h=PALM_H[side],
                                                   axis_h=PALM_AXIS_H[side], starts=80 if k == 0 else 25,
                                                   wrist_max_rad=limits, continuity_weight=0. if k == 0 else 2.)
                if sol is None:
                    break
                if k == 0:
                    first = dict(info, residual_m=ep, rot_rad=er, s_m=s_m, z_m=z_m)
                poses.append(np.array([sol[n] for n in arm]))
                for n, v in sol.items():
                    body[names.index(n)] = v
                reached = opening
            if poses:
                results.append((poses, reached, first))
            if reached >= goal - 1e-6 and poses:
                break
        if not results:
            return None
        # the first contact in push['contacts'] (ordered low to high: the hand low in front of the chest is seen whole
        # by the chest camera; at 1.0 m up it was in view in 0-65 % of the push frames, at 0.9 m 72-100 %) whose
        # path goes within prefer_within_deg of the furthest one
        furthest = max(r[1] for r in results)
        poses, reached, first = next(r for r in results
                                     if r[1] >= furthest - math.radians(push.get('prefer_within_deg', 10.)))
        ready = None
        if push.get('ready'):
            # the risen hand drawn back towards the body and down, solved next to the risen pose in joint space (a free
            # natural solve took a far branch: the forearm turned 113 deg and the wrist swung 93 deg)
            yaw = math.atan2(2*(root[3]*root[6] + root[4]*root[5]), 1 - 2*(root[5]**2 + root[6]**2))
            ahead = np.array([math.cos(yaw), math.sin(yaw), 0.])
            near = body0.copy()
            for n, v in zip(arm, poses[0]):
                near[names.index(n)] = v
            kin.set(root, dict(zip(names, near)))
            p0, rot0 = kin.hand_pose(side)
            sol, ep, er, info = natural_arm_ik(kin, root, near, names, side,
                                               p0 - push['ready']['back_m']*ahead - [0., 0., push['ready']['down_m']],
                                               rot0, wrist_max_rad=limits, rotation_tol_rad=.2, starts=20,
                                               continuity_weight=5.)
            if sol is not None:
                ready = np.array([sol[n] for n in arm])
        kin.set(np.asarray(self.robot.obs['floating_base_pose'], float),
                dict(zip(names, np.asarray(self.robot.obs['body_q'], float))))
        return poses, reached, first, ready

    def _raise_arm(self, ready, within_m=None, seconds=1.0, narrow_left=False):
        """A walk_to arm callback: the right (door) arm from its command to ``ready`` (arm joints) over ``seconds``
        once the remaining distance is under ``within_m`` (None: at once), the left arm and the waist to the standing
        pose (or the narrow doorway pose): the hand comes up on the way, as a person's does walking up to a door, so
        the push needs no standing rise (no idle time between the door's sub-actions)."""
        side = self.config['expert']['door']['hand']
        names = list(self.robot.names)
        other = 'left' if side == 'right' else 'right'
        rest = self._narrow_body() if narrow_left else np.asarray(self._stand_body, float)
        idx_side = [names.index(n) for n in arm_joint_names(side)]
        idx_other = [names.index(n) for n in list(arm_joint_names(other)) + list(WAIST)]
        state = {}

        def arm(distance):
            if within_m is not None and distance > within_m and not state:
                return None
            if not state:
                state['t0'] = self.scene.sim_time_s
                state['start'] = commanded_body(self).copy()
            f = min(1., (self.scene.sim_time_s - state['t0'])/seconds)
            f = f*f*(3. - 2.*f)
            row = state['start'].copy()
            row[idx_side] = (1. - f)*state['start'][idx_side] + f*np.asarray(ready, float)
            row[idx_other] = (1. - f)*state['start'][idx_other] + f*rest[idx_other]
            return row
        self._lower_pending = None
        return arm

    def _arm_points(self, side):
        """The forearm, wrist and hand collision meshes of ``side`` on the kinematics model: (geom id, sampled local
        vertices, radius) once per process."""
        cache = getattr(self, '_arm_points_cache', {})
        if side not in cache:
            kin = self._kin()
            m = kin.model
            rng = np.random.default_rng(0)
            out = []
            for g in range(m.ngeom):
                if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
                    continue
                body = m.body(m.geom_bodyid[g]).name
                if not body.startswith((f'{side}_hand', f'{side}_wrist', f'{side}_elbow')):
                    continue
                if m.geom_type[g] == 7:
                    mid = m.geom_dataid[g]
                    v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                    if len(v) > 30:
                        v = v[rng.choice(len(v), 30, replace=False)]
                    out.append((g, np.asarray(v, float), 0.))
                else:
                    out.append((g, np.zeros((1, 3)), float(m.geom_rbound[g])))
            cache[side] = out
            self._arm_points_cache = cache
        return cache[side]

    def _leaf_clearance(self, side, root, body, arm, rows, hinge_rad):
        """The smallest distance (m) of the arm's forearm, wrist and hand to the door leaf's box along the joint rows
        (privileged scene geometry)."""
        kin, names = self._kin(), list(self.robot.names)
        origin, x, yd = self._door_frame()
        c, sn = math.cos(hinge_rad), math.sin(hinge_rad)
        xr, yr = c*x + sn*yd, -sn*x + c*yd
        rot = np.column_stack([xr, yr, [0., 0., 1.]])
        lo, hi = LEAF_BOX_LOCAL
        centre, half = origin + rot @ ((lo + hi)/2), (hi - lo)/2
        worst = 9.
        q = np.asarray(body, float).copy()
        for row in rows:
            for n, v in zip(arm, row):
                q[names.index(n)] = v
            kin.set(root, dict(zip(names, q)))
            for g, local, radius in self._arm_points(side):
                pts = kin.data.geom_xpos[g] + local @ kin.data.geom_xmat[g].reshape(3, 3).T
                d = np.abs((pts - centre) @ rot) - half
                dist = np.linalg.norm(np.maximum(d, 0.), axis=1) + np.minimum(d.max(axis=1), 0.)
                worst = min(worst, float(dist.min()) - radius)
        kin.set(np.asarray(self.robot.obs['floating_base_pose'], float),
                dict(zip(names, np.asarray(self.robot.obs['body_q'], float))))
        return worst

    def _rise_via(self, side, now, target, push):
        """A via pose for the arm's rise from ``now`` to ``target`` keeping the forearm and hand off the leaf: each joint
        a fraction of the way (random search, seeded, plus the shape a person's rise takes: the elbow bent and the
        shoulder turned before it lifts). A straight joint path from the hanging arm swept the back of the hand through
        the leaf on the way up (it read as knocking the door by
        accident). Returns (via or None, clearance m)."""
        names, arm = list(self.robot.names), list(arm_joint_names(side))
        root = np.asarray(self.robot.obs['floating_base_pose'], float)
        body = np.asarray(self.robot.obs['body_q'], float)
        hinge = self.scene.joint_q(HINGE)

        def clear(way):
            rows = []
            for a, b in zip(way[:-1], way[1:]):
                rows += [(1. - t)*a + t*b for t in np.linspace(0., 1., 12)]
            return self._leaf_clearance(side, root, body, arm, rows, hinge)
        best = (clear([now, target]), None)
        rng = np.random.default_rng(push.get('via_seed', 0))
        fracs = [np.array([.15, .5, 1., 1., .5, .5, .4])]
        fracs += [rng.choice([0., .25, .5, .75, 1.], 7) for _ in range(push.get('via_samples', 150))]
        for k, fr in enumerate(fracs):
            via = now + fr*(target - now)
            if push.get('via_elbow', True) and (k == 0 or rng.random() < .5):
                # (push.via_elbow false: no bent-elbow override. With it, the elbow swung from +1.0 to -0.3 rad in
                # 0.8 s on the first rise and SONIC's wrist deviation ran to 45-53 deg against a commanded 11)
                via[arm.index(f'{side}_elbow_joint')] = rng.uniform(-.95, -.6) if k else -.85
            c = clear([now, via, target])
            if c > best[0]:
                best = (c, via)
        return best[1], best[0]

    def _palm_push(self, record, key, push, waist0):
        expert = self.config['expert']['door']
        side, names = expert['hand'], list(self.robot.names)
        root = np.asarray(self.robot.obs['floating_base_pose'], float)
        body = np.asarray(self.robot.obs['body_q'], float).copy()
        start = -self.scene.joint_q(HINGE)
        plan = self._plan_palm_push(push, root, body, start)
        if plan is None:
            raise ExpertFailure(f'no natural {side}-arm pose with the palm at the leaf within the wrist limits')
        poses, reached, first, ready = plan
        record[key + '_natural_palm'] = first
        record[key + '_arc_deg'] = [math.degrees(start), math.degrees(reached)]
        if len(poses) < 2:
            raise ExpertFailure(f'the palm push has no natural path past {math.degrees(start):.0f} deg')
        arm = list(arm_joint_names(side))
        self.stage = 'palm_to_leaf'
        now = np.array([commanded_body(self)[names.index(n)] for n in arm])
        # from where the arm is (raised on the walk: at the ready pose already) through the ready pose, out to the risen
        # pose: a straight joint path per leg, slow enough for SONIC's wrist (at 1.5 rad/s with the measured-hand
        # correction on, the wrist swung 48 deg flexed and 76 deg sideways), open loop
        way = [now] + ([ready] if ready is not None and np.abs(ready - now).max() > .15 else []) + [poses[0]]
        if push.get('rise_via', False) and len(way) == 2:
            via, clearance = self._rise_via(side, now, poses[0], push)
            record[key + '_rise_clearance_m'] = clearance
            if via is not None:
                way = [now, via, poses[0]]
            if clearance < push.get('rise_clearance_min_m', .01):
                self._notice(f'{key}: the rise passes {1e3*clearance:.0f} mm from the leaf')
        seconds = sum(self._joint_seconds(a, b) for a, b in zip(way[:-1], way[1:]))
        record[key + '_palm'] = dict(self._exec(self._joint_plan(side, way, seconds), correct=False,
                                                settle_s=0.), door=self._door_state())
        # the push: the natural poses along the arc as one joint path over push['s']
        self.stage = 'push_door_open'
        travel = float(np.abs(np.diff(np.asarray(poses), axis=0)).sum(axis=0).max())  # the largest joint's path, rad
        seconds = max(push['s'], travel/self.config['expert']['timing'].get('push_rad_s', 1.2))
        record[key] = dict(self._exec(self._joint_plan(side, poses, seconds, throw=push.get('throw', False)),
                                      correct=False, settle_s=0.), door=self._door_state())
        self.stage = 'off_door'
        point, _, rot = self._measured_point(side, PALM_H[side])
        heading = self.robot.yaw()
        back = -np.array([math.cos(heading), math.sin(heading), 0.])
        record[key + '_off_door'] = dict(self._mh({side: (point + expert['release_back_m']*back, rot)},
                                                    self.config['expert']['timing']['off_door_s'],
                                                    points_h={side: PALM_H[side]}, axes_h={side: PALM_AXIS_H[side]},
                                                    waist=waist0, natural=False, correct=False), door=self._door_state())
        self._lower_pending = side

    def _open_door_lever(self, expert) -> None:
        self.record['door_reach_m'] = reach = self._shoulder_to_bar()
        low, high = expert['door'].get('reach_range_m', (0., 9.))
        door = expert['door_stance']
        self.record['door_stance_corrections'] = (self._stance_corrections(door, expert['speed_mps'])
                                                  if not low <= reach <= high else [])
        self._open_door()

    def _open_door(self) -> None:
        """Push the latched door open as a person does it with one hand on the lever: press the lever, push the leaf a
        good way open with the hand riding the bar, let go, step up to the doorway, push it again from there until it
        swings wide, let go and lower the arm (the robot then walks in with its arms down). Each push leans the waist
        in while the hand follows the bar along the leaf's arc; the leaf swings on by itself (hinge damping only).
        Walking with the arm held out ahead stalled SONIC's walk in place; the leaf beyond about 25 deg
        is out of the arm's reach from the door stance, so the second push is from the doorway."""
        expert = self.config['expert']['door']
        side = expert['hand']
        record = self.record['door'] = {}
        waist0 = {n: float(v) for n, v in zip(WAIST, commanded_body(self)[[list(self.robot.names).index(n) for n in WAIST]])}
        # the measured finger point onto the bar's top, then the press at once (the touch's 2 s settle held the hand on
        # the bar 2.5 s before the press; now timing.reach_settle_s). Pressing straight on
        # from above without the touch landed the fingers on the bar's edge: the hand slid, three tries took 3.6 s and
        # the lever sprang back off the hand in the push
        commanded = self._reach_bar(record, '')
        # press the lever down past the latch's release
        self.stage = 'press_lever'
        curl = expert.get('press_curl_cmd')
        self._curled = curl is not None and not self._unlatched()
        if self._curled:
            # the fingers curl over the round bar as a person's do (the hand hooks it): pressed with the flat hand, the
            # arm's give pulled the fingers back off the bar's front (7 mm back, the lever sprang up)
            self.robot.set_hands(**{side: np.asarray(curl, float)})
        lever_goal = -math.radians(expert['press_deg'])
        if self._unlatched():
            record['unlatched_by_touch'] = True
        for attempt in range(expert['press_tries'] if not self._unlatched() else 0):
            point, _, _ = self._measured_point(side, FINGER_CONTACT_H[side])
            target = self._door_point(BAR_TOP_LOCAL, 0., lever_goal) - [0., 0., expert['press_extra_m']*(attempt + 1)]
            # the commanded finger point overshoots the target by the measured shortfall (the arm's give), at most
            # press_overshoot_max_m below it: carried over every try, the shortfall compounded until the third press
            # line aimed 10-15 cm below the bar and had no IK
            cp, cr = commanded
            # vertically only (a try after a short one goes on down by its shortfall, at most press_overshoot_max_m):
            # the horizontal error doubled moved the goal 2 cm towards the latch-side jamb (press lines 2-3 mm into
            # its box); the horizontal aim is the bar's own, the measured-hand correction takes the arm's give out
            goal = target.copy()
            if attempt:
                goal[2] -= min(expert.get('press_overshoot_max_m', 0.04), max(0., point[2] - target[2]))
            commanded, record[f'press_{attempt}'] = self._line(
                # with the measured-hand correction: SONIC's arm stalled 29 mm above an open-loop goal with the lever at
                # 8.5 deg; the correction keeps pressing until the hand is down or the lever has turned
                # the first try as before (from the touch's command by the measured finger's offset to the target)
                side, commanded, (target - point) if not attempt else goal - (cp + cr @ FINGER_CONTACT_H[side]),
                expert['press_speed_mps'], correct=True,
                label='press', stop=self._unlatched)
            if self._unlatched():
                break
        if not self._unlatched():
            raise ExpertFailure(f'lever pressed only to {math.degrees(self.scene.joint_q(LEVER)):.1f} deg')
        self._push_lever(record, 'push', expert['first_push'], waist0)
        if self.scene.joint_q(HINGE) > -math.radians(2.):
            raise ExpertFailure(f'door opened only {-math.degrees(self.scene.joint_q(HINGE)):.1f} deg with the lever down')
        self._release_lever(record, 'release', waist0)
        # up to the doorway, arms down, the leaf ajar ahead of the body
        self.stage = 'step_to_doorway'
        threshold = self.config['expert']['threshold']
        record['to_threshold'] = dict(self._walk(threshold['xy_m'], threshold['yaw_deg'], self.config['expert']['speed_mps'], stance=threshold,
                                              radius_m=threshold['radius_m'], yaw_tol_deg=threshold['yaw_tol_deg'],
                                              slow_from_m=threshold.get('slow_from_m'),
                                              slow_speed_mps=threshold.get('slow_speed_mps')),
                                      door=self._door_state())
        record['threshold_corrections'] = self._stance_corrections(threshold, self.config['expert']['speed_mps'])
        self._palm_sweep(record, waist0, expert['sweep'])
        # in through the doorway onto the inner stance, then the open palm pushes the leaf on to its stop: from the
        # doorway the leaf ends 56-77 deg open (the palm is out of reach past about 70), and the walk to the vanity
        # pushed it the rest of the way with the right arm (screen.py: 7-39 deg in 20 of 21 walks in)
        step_min = expert.get('step_min_deg')
        if step_min:
            # the step in catches the leaf unless it is open far enough when the step starts: of 17 successes
            # all 10 that stepped below 23 deg knocked the door (knocking the door must never happen),
            # 6 of 7 from 24 deg up did not. The coasting leaf (about 20 deg/s just after the push) is given up
            # to step_wait_max_s; a door still short of step_min_deg ends the run (it would be screened out after
            # another minute of simulation).
            end = self.scene.sim_time_s + expert.get('step_wait_max_s', .6)
            while -math.degrees(self.scene.joint_q(HINGE)) < step_min and self.scene.sim_time_s < end:
                self.control_period(1)
            record['before_step'] = self._door_state()
            opened = -math.degrees(self.scene.joint_q(HINGE))
            if opened < step_min:
                raise ExpertFailure(f'the first push left the door at {opened:.0f} deg (< {step_min:.0f}): the step in '
                                    'would knock it')
        inner = self.config['expert']['inner']
        self.stage = 'step_in'
        inner_xy = self._inner_clear_xy(inner, record)
        record['to_inner'] = dict(self._walk(inner_xy, inner['yaw_deg'], self.config['expert']['speed_mps'], stance=inner,
                                          radius_m=inner['radius_m'], yaw_tol_deg=inner['yaw_tol_deg'],
                                          slow_from_m=inner.get('slow_from_m'), slow_speed_mps=inner.get('slow_speed_mps')),
                                  door=self._door_state())
        record['inner_corrections'] = self._stance_corrections(inner, self.config['expert']['speed_mps'])
        self._palm_sweep(record, waist0, expert['inner_sweep'], key='inner_sweep')
        record['after_release'] = self._door_state()

    def _palm_sweep(self, record, waist0, sweep, key='sweep'):
        """From the doorway the open palm goes onto the ajar leaf (its turn about the palm normal free) and pushes it
        along its arc to expert.door.sweep.goal_deg; the hand then comes back and the arm down. At the doorway the
        palm-on-leaf arm is natural (natural_arm_ik cost 0.2-0.4, in the chest camera, 13-18 cm from the boxes)
        unlike at the door stance (1.3-3.3). Brisk reaches meant for the bar instead knocked the leaf about
        (25 -> 49 deg, then dragged back to 30 and swung to 57)."""
        expert = self.config['expert']['door']
        side, kin, names = expert['hand'], self._kin(), list(self.robot.names)
        axis = {side: PALM_AXIS_H[side]}

        def palm_pose(hinge_rad, depth):
            origin, x, yd = self._door_frame()
            c, sn = math.cos(hinge_rad), math.sin(hinge_rad)
            normal = -(-sn*x + c*yd)  # into the leaf, away from the robot
            p = self._door_point([sweep['s_m'], LEAF_FACE_Y + depth, sweep['z_m']], hinge_rad)
            xh = -normal if side == 'right' else normal
            return p, np.column_stack([xh, [0., 0., 1.], np.cross(xh, [0., 0., 1.])])

        self.stage = 'palm_to_leaf'
        root, body = np.asarray(self.robot.obs['floating_base_pose'], float), np.asarray(self.robot.obs['body_q'], float)
        goal_p, goal_r = palm_pose(self.scene.joint_q(HINGE), sweep['gap_m'])
        sol, ep, er, natural = natural_arm_ik(kin, root, body, names, side, goal_p, goal_r, point_h=PALM_H[side],
                                              axis_h=PALM_AXIS_H[side])
        record[key + '_natural_palm'] = dict(natural, residual_m=ep, rot_rad=er)
        if sol is None:
            raise ExpertFailure(f'no natural {side}-arm pose with the palm at the leaf')
        path = plan_joints(self, side, sol, speed_mps=expert['reach_speed_mps'], exclude_bodies=object_bodies(self, DOOR),
                           clearance_m=0.)
        if not path.success:
            raise ExpertFailure(f'{side} palm to the leaf not planned ({path.status})')
        record[key + '_palm'] = dict(self._exec(path), door=self._door_state())
        self.stage = 'push_door_open'
        goal = math.radians(sweep['goal_deg'])
        record[key] = dict(self._mh({side: palm_pose(-goal, -0.01)}, sweep['s'], points_h={side: PALM_H[side]},
                                          axes_h=axis, natural=False, correct=False,
                                          waist={**waist0, 'waist_pitch_joint': waist0['waist_pitch_joint']
                                                 + expert['push_waist_pitch_rad']}),
                               door=self._door_state())
        self.stage = 'off_door'
        point, _, rot = self._measured_point(side, PALM_H[side])
        heading = self.robot.yaw()
        back = -np.array([math.cos(heading), math.sin(heading), 0.])
        record[key + '_off_door'] = dict(self._mh({side: (point + expert['release_back_m']*back, rot)},
                                                    self.config['expert']['timing']['off_door_s'],
                                             points_h={side: PALM_H[side]}, axes_h=axis, waist=waist0, natural=False,
                                             correct=False), door=self._door_state())
        self._lower_pending = side  # lowered on the next walk (self._walk)

    def _reach_bar(self, record, prefix, *, touch=True, speed=None, above=None, touch_press=True):
        """The arm to its natural pose ``above`` (default expert.door.above_m) the lever's bar at the leaf's present angle
        (the hand flat, palm down) at ``speed`` (default reach_speed_mps), then with ``touch`` the measured finger point
        down onto the bar's top. Returns the commanded hand pose."""
        expert = self.config['expert']['door']
        side, kin, names = expert['hand'], self._kin(), list(self.robot.names)
        self.stage = 'reach_lever'
        hinge, lever = self.scene.joint_q(HINGE), self.scene.joint_q(LEVER)
        bar = self._door_point(BAR_TOP_LOCAL, hinge, lever)
        root, body = np.asarray(self.robot.obs['floating_base_pose'], float), np.asarray(self.robot.obs['body_q'], float)
        sol, ep, er, natural = natural_arm_ik(kin, root, body, names, side,
                                              bar + [0., 0., expert['above_m'] if above is None else above],
                                              PALM_DOWN[side], point_h=FINGER_CONTACT_H[side], axis_h=PALM_AXIS_H[side],
                                              wrist_max_rad=self._wrist_limits() if expert.get('first_push_with') == 'lever'
                                              else None)
        record[prefix + 'natural_above'] = dict(natural, residual_m=ep, rot_rad=er)
        if sol is None:
            raise ExpertFailure(f'no natural {side}-arm pose above the lever')
        kin.set(root, {**dict(zip(names, body)), **sol})
        commanded = kin.hand_pose(side)
        kin.set(root, dict(zip(names, body)))
        # the joint-space path to the natural pose; where it sweeps through the doorway's jamb, cuRobo round it
        speed = expert['reach_speed_mps'] if speed is None else speed
        path = plan_joints(self, side, sol, speed_mps=speed, exclude_bodies=object_bodies(self, DOOR), clearance_m=0.)
        record[prefix + 'reach_planner'] = 'joint path'
        if not path.success:
            record[prefix + 'reach_planner'] = f'cuRobo ({path.status} in joint space)'
            path = plan_reach(self, side, pose7(*commanded), speed_mps=speed, exclude=(DOOR,))
        if not path.success:
            raise ExpertFailure(f'{side} arm transit to the lever not planned ({path.status})')
        # closed loop on the finger point until it is within bar_tolerance_m (or bar_settle_s): ended at 0.7 s, the
        # reach left it 1-5 cm off and the touch landed beside the bar
        # closed loop on the finger point above the bar and down onto it (the touch then landed 1.2-2.7 cm off and
        # pressed the lever 7-22 deg; open loop above it, the touch rose 9 cm off the bar)
        if expert.get('bar_closed_loop', False):
            settle = dict(settle_s=expert.get('bar_settle_s', 1.0), position_tolerance_m=expert.get('bar_tolerance_m', .008),
                          rotation_tolerance_rad=.1, point_h=FINGER_CONTACT_H[side], point_rot_weight=.3)
        else:  # the earlier settle (expert.door.bar_closed_loop false: the closed loop did not press more often)
            settle = dict(settle_s=expert.get('bar_settle_s', 0.7))
        record[prefix + 'reach'] = self._exec(path, **settle)
        if not touch:
            return commanded
        self.stage = 'touch_lever'
        point, _, _ = self._measured_point(side, FINGER_CONTACT_H[side])
        hinge = self.scene.joint_q(HINGE)
        bar = self._door_point(BAR_TOP_LOCAL, hinge, self.scene.joint_q(LEVER))
        press = touch_press and not prefix and expert.get('touch_press', False)
        if press:
            # one closed-loop move down onto the bar and on to the pressed lever (expert.door.press_deg), ended once the
            # latch is out: the touch then the press as two lines reset the correction between them and the lever the
            # touch had pressed 7-22 deg sprang back
            bar = self._door_point(BAR_TOP_LOCAL, hinge, -math.radians(expert['press_deg'])) - [0., 0., expert['press_extra_m']]
        if expert.get('first_push_with') == 'lever':
            # down onto the bar as a joint path to the natural pose within the wrist limits (next to the one above it):
            # the straight line from the limit-bound pose above had no IK in 16 of 28
            names_ = list(self.robot.names)
            arm = list(arm_joint_names(side))
            root_ = np.asarray(self.robot.obs['floating_base_pose'], float)
            body_ = np.asarray(commanded_body(self), float)
            sol_t, ep_t, er_t, nat_t = natural_arm_ik(kin, root_, body_, names_, side, bar, PALM_DOWN[side],
                                                      point_h=FINGER_CONTACT_H[side], axis_h=PALM_AXIS_H[side],
                                                      starts=20, wrist_max_rad=self._wrist_limits(), continuity_weight=3.)
            if sol_t is not None:
                now = np.array([body_[names_.index(n)] for n in arm])
                down = np.array([sol_t[n] for n in arm])
                seconds = max(self._joint_seconds(now, down), float(np.linalg.norm(bar - point))/expert['touch_speed_mps'])
                record[prefix + 'touch'] = dict(self._exec(self._joint_plan(side, [now, down], seconds), correct=False,
                                                           settle_s=self.config['expert']['timing']['reach_settle_s']),
                                                door=self._door_state())
                kin.set(root_, {**dict(zip(names_, body_)), **sol_t})
                commanded = kin.hand_pose(side)
                kin.set(root_, dict(zip(names_, np.asarray(self.robot.obs['body_q'], float))))
                return commanded
        # closed loop on the measured finger point (expert.door.touch_correct): open loop the fingers landed 1-6 cm off
        # the 14 mm bar and slid off it in the press (21 of 27 press failures)
        commanded, record[prefix + 'touch'] = self._line(side, commanded, bar - point, expert['touch_speed_mps'],
                                                         correct=bool(expert.get('touch_correct', False)), label='touch',
                                                         settle_kw=settle, stop=self._unlatched if press else None)
        return commanded

    def _push_lever(self, record, key, push, waist0):
        """The hand on the bar pushes the leaf along its arc towards ``push['goal_deg']`` open (or that much beyond its
        present angle with ``beyond``) in ``push['s']``, the lever pressed and the waist leaning in, stopping once the
        leaf is ``push['stop_deg']`` open. The arm's present give (the lever spring's sag) is carried into the goal:
        without it move_hands' fresh IK dropped the press's correction and the lever sprang back."""
        expert = self.config['expert']['door']
        side = expert['hand']
        self.stage = 'push_door'
        hinge = self.scene.joint_q(HINGE)
        goal_rad = (-hinge if push.get('beyond') else 0.) + math.radians(push['goal_deg'])
        stop_rad = math.radians(push['stop_deg'])
        goal = (self._door_point(BAR_TOP_LOCAL, -goal_rad, -math.radians(push.get('lever_deg', expert['press_deg'])))
                - [0., 0., expert['press_extra_m']])
        sag = self._sag(side, FINGER_CONTACT_H[side])
        record[key + '_sag_m'] = sag
        record[key] = dict(self._mh({side: (goal, PALM_DOWN[side])}, push['s'],
                                      points_h={side: FINGER_CONTACT_H[side]}, axes_h={side: PALM_AXIS_H[side]},
                                      bias={side: sag},
                                      waist={**waist0, 'waist_pitch_joint': waist0['waist_pitch_joint']
                                             + expert['push_waist_pitch_rad']},
                                      natural=False, correct=True, stop=lambda k: self.scene.joint_q(HINGE) <= -stop_rad),
                           door=self._door_state())

    def _release_lever(self, record, key, waist0):
        """Off the lever: first straight up (pressing on the bar, any move back drags the free leaf by friction: an
        up-and-back line shut the door from 13 deg), then back towards the body with the waist upright, then the arm
        down to its standing pose."""
        expert = self.config['expert']['door']
        side = expert['hand']
        self.stage = 'release_lever'
        if getattr(self, '_curled', False):
            # the hooked fingers open before the hand rises off the bar
            self.robot.set_hands(**{side: HAND_OPEN.copy()})
            self.control_period(_periods(self, expert.get('uncurl_s', 0.25)))
        commanded = _hand_pose_world(self, side)
        _, record[key] = self._line(side, commanded, np.array([0., 0., expert['release_up_m']]),
                                    expert.get('release_speed_mps', expert['touch_speed_mps']), correct=False,
                                    label='release')
        point, _, rot = self._measured_point(side, FINGER_CONTACT_H[side])
        heading = self.robot.yaw()
        back = -np.array([math.cos(heading), math.sin(heading), 0.])
        record[key + '_back'] = dict(self._mh({side: (point + expert['release_back_m']*back, rot)},
                                                self.config['expert']['timing']['release_back_s'],
                                                points_h={side: FINGER_CONTACT_H[side]}, axes_h={side: PALM_AXIS_H[side]},
                                                waist=waist0, natural=False, correct=False),
                                     door=self._door_state())
        self._lower_pending = side  # lowered on the next walk (self._walk)

    def _lower_arm(self, side) -> dict:
        """The arm from where the door left it back to its standing pose (the start's), clear of the door."""
        names = list(self.robot.names)
        goal = {n: float(self._stand_body[names.index(n)]) for n in arm_joint_names(side)}
        path = plan_joints(self, side, goal, speed_mps=self.config['expert']['door']['reach_speed_mps'],
                           exclude_bodies=object_bodies(self, DOOR), clearance_m=0.)
        tuck = self.config['expert'].get('lower_tuck')
        if not path.success and tuck is not None:
            # first the hand back beside the hip, then the joint path down: from the withdrawn pose at the table the
            # path ran 32 mm into it and SONIC's own lowering swept the fingers over its edge
            yaw = self.robot.yaw()
            pelvis, _ = self.robot.pelvis_pose()
            ahead = np.array([math.cos(yaw), math.sin(yaw), 0.])
            right = np.array([math.sin(yaw), -math.cos(yaw), 0.])
            point = np.r_[pelvis[:2], 0.] + tuck['ahead_m']*ahead + tuck['right_m']*right + [0., 0., tuck['z_m']]
            # the hand turned as it hangs at the standing pose (the present palm-forward turn kept bent the wrist 88 deg)
            kin, names = self._kin(), list(self.robot.names)
            root = np.asarray(self.robot.obs['floating_base_pose'], float)
            kin.set(root, dict(zip(names, self._stand_body)))
            rot = kin.hand_pose(side)[1]
            kin.set(root, dict(zip(names, np.asarray(self.robot.obs['body_q'], float))))
            self._mh({side: (point, rot)}, tuck['s'], points_h={side: np.zeros(3)}, natural=True, correct=False)
            path = plan_joints(self, side, goal, speed_mps=self.config['expert']['door']['reach_speed_mps'],
                               exclude_bodies=object_bodies(self, DOOR), clearance_m=0.)
        if not path.success:
            self._notice(f'lowering the {side} arm not planned ({path.status}): SONIC swings it on the walk')
            return dict(status=path.status)
        return self._exec(path)

    # the bottle -----------------------------------------------------------------------------------------------------

    def _bottle_axis(self):
        geometry = object_geometry(self, BOTTLE)
        return np.asarray(geometry['base'], float), np.asarray(geometry['axis'], float)

    def _take_bottle(self) -> None:
        """expert.grasp (the mandatory INSPIRE sequence) with the right hand, then the bottle drawn back to the
        carry pose."""
        g = self.config['expert']['grasp']
        record = self.record['grasp'] = {}
        try:
            grasp(self, BOTTLE, 'right', **g, record=record)
        except ExpertFailure as error:
            # planned from where the walk in stopped first (a correction there took 2.5 s for 1.5 cm);
            # only when no grasp plans from there (nothing has moved yet) the stance is corrected and the grasp planned
            # again (without any correction 11 of 28 had no grasp plan)
            if not str(error).startswith('no grasp of') or self.record.get('grasp_stance_retry'):
                raise
            inside = self.config['expert']['inside']
            self.record['grasp_stance_retry'] = self._stance_corrections(dict(inside, corrections=1),
                                                                         self.config['expert']['speed_mps'])
            record = self.record['grasp'] = {}
            grasp(self, BOTTLE, 'right', **g, record=record)
        self._arm_cmd = None
        self.stage = 'carry_pose'
        carry = self.config['expert']['carry']
        self.record['carry'] = self._move_to_hold('right', carry)
        names = list(self.robot.names)
        self._carry_arm = np.array([commanded_body(self)[names.index(n)] for n in arm_joint_names('right')])
        if carry.get('narrow_left'):
            # the free left arm drawn in for the walk out (expert.narrow_arms): held at the standing pose its elbow
            # brushed the corridor gate's west wall and the doorway's walls with 2-3 cm to spare
            arm = list(arm_joint_names('left'))
            now = np.array([commanded_body(self)[names.index(n)] for n in arm])
            goal = self._narrow_body()[[names.index(n) for n in arm]]
            self.record['carry_narrow_left'] = self._exec(
                self._joint_plan('left', [now, goal], self._joint_seconds(now, goal)), correct=False, settle_s=0.)

    def _hold_solution(self, hand, hold, goal=None, wrist_limits=None):
        """The 29 body joints holding the bottle upright with its base ``hold['forward_m']`` ahead of the pelvis,
        ``hold['lateral_m']`` to its left (heading frame) and ``hold['base_z_m']`` up: natural_arm_ik from the commanded
        arm (one start, a continuation) unless a multi-start solution is clearly more natural."""
        robot, names, kin = self.robot, list(self.robot.names), self._kin()
        root, body = np.asarray(robot.obs['floating_base_pose'], float), np.asarray(robot.obs['body_q'], float)
        current = body.copy()
        held = robot.held_command().get('upper_body')
        if held is not None:
            for name, value in zip(UPPER_BODY, held[0]):
                current[names.index(name)] = value
        kin.set(root, dict(zip(names, body)))
        hp, hr = kin.hand_pose(hand)
        base, axis = self._bottle_axis()
        base_h, axis_h = hr.T @ (base - hp), hr.T @ axis
        yaw = robot.yaw()
        ahead, left = np.array([math.cos(yaw), math.sin(yaw), 0.]), np.array([-math.sin(yaw), math.cos(yaw), 0.])
        if goal is None:
            goal = np.r_[root[:2], 0.] + hold['forward_m']*ahead + hold['lateral_m']*left + [0., 0., hold['base_z_m']]
        upright = Rotation.align_vectors([[0., 0., 1.]], [axis_h])[0].as_matrix()
        cont = natural_arm_ik(kin, root, current, names, hand, goal, upright, point_h=base_h, axis_h=axis_h, starts=1,
                              wrist_max_rad=wrist_limits)
        multi = natural_arm_ik(kin, root, current, names, hand, goal, upright, point_h=base_h, axis_h=axis_h,
                               wrist_max_rad=wrist_limits)
        choice = cont if cont[0] is not None and (multi[0] is None or multi[3]['cost'] >= cont[3]['cost'] - .1) else multi
        record = dict(goal=goal.tolist(), natural=choice[3], residual_m=choice[1], continuation=choice is cont)
        if choice[0] is None and wrist_limits:
            kin.set(root, dict(zip(names, body)))
            return None, record
        if choice[0] is None:
            plain, pe, pr = arm_ik(kin, root, current, names, hand, goal, upright, point_h=base_h, axis_h=axis_h,
                                   iterations=300)
            if pe > .01 or pr > .05:
                return None, record
            choice = (plain, pe, pr, dict(plain_ik=True))
        kin.set(root, dict(zip(names, body)))
        return choice[0], record

    def _move_to_hold(self, hand, hold) -> dict:
        sol, record = self._hold_solution(hand, hold)
        if sol is None:
            self._notice(f'no arm pose holds the bottle at {np.round(record["goal"], 3).tolist()}: carried as it is')
            return record
        path = plan_joints(self, hand, sol, speed_mps=hold['speed_mps'], exclude_bodies=object_bodies(self, BOTTLE),
                           clearance_m=0.)
        if not path.success:
            self._notice(f'bottle to the carry pose not planned ({path.status}): carried as it is')
            return dict(record, status=path.status)
        moved = self._exec(path)
        return dict(record, moved=moved, contacts=hand_contacts(self, hand, object_bodies(self, BOTTLE)))

    def _walk_out_to_table(self) -> None:
        """Turn towards the doorway with the bottle held, walk out through it and along the corridor and the living
        room to the stance at the dining table's south end."""
        expert = self.config['expert']
        out = expert['exit']
        self.stage = 'turn_to_door'
        self.record['turn_out'] = turn_to(self, out['turn_yaw_deg'], out['turn_tol_deg'], holding=('right',))
        self.stage = 'walk_to_table'
        stop = out.get('stop')
        if stop is not None:
            # out of the doorway to a stop in the corridor's wide part, turned there towards the narrow part north: a
            # turn on the walk swung the carried bottle into the corridor's east wall (25 mm)
            self.record['walk_out'] = self._walk(stop['xy_m'], stop['yaw_deg'], expert['speed_mps'], stance=stop,
                                                 radius_m=stop['radius_m'], yaw_tol_deg=stop['yaw_tol_deg'],
                                                 holding=('right',),
                                                 via=[tuple(v) for v in np.reshape(stop.get('via_xy_m', []), (-1, 2))])
        gap = out.get('gap')
        if gap is not None:
            # through the corridor's 0.62 m narrow part slowly, without a stop's turn at its end: at 0.4 m/s the first
            # strides from the stop swung the pelvis 12 cm east and the carried hand brushed the east wall
            self.record['walk_gap'] = self._walk(gap['xy_m'], gap['yaw_deg'], gap['speed_mps'], stance=gap,
                                                 radius_m=gap['radius_m'], yaw_tol_deg=gap['yaw_tol_deg'],
                                                 holding=('right',), settle_s=0.,
                                                 via=[tuple(v) for v in np.reshape(gap.get('via_xy_m', []), (-1, 2))])
        table = expert['table_stance']
        self.record['walk_to_table'] = self._walk(table['xy_m'], table['yaw_deg'], expert['speed_mps'], stance=table,
                                               radius_m=table['radius_m'], yaw_tol_deg=table['yaw_tol_deg'],
                                               holding=('right',),
                                               via=[tuple(v) for v in np.reshape(out['via_xy_m'], (-1, 2))],
                                               slow_from_m=table.get('slow_from_m'), slow_speed_mps=table.get('slow_speed_mps'))
        # a correction only when no natural arm pose within the place's wrist limits holds the bottle over the place
        # point from where the walk stopped: the corrections took 3.3-4.1 s for 1.5-5 cm (and
        # there must be no idle time between sub-actions)
        place = expert['place']
        over = np.r_[place['xy_m'], place['table_top_z_m'] + place['above_m']]
        limits = {k[:-4]: math.radians(v) for k, v in place['wrist_limits'].items()}
        if self._hold_solution('right', None, goal=over, wrist_limits=limits)[0] is None:
            self.record['table_corrections'] = self._stance_corrections(table, expert['speed_mps'], holding=('right',))
        else:
            self.record['table_corrections'] = []

    def _place_bottle(self) -> None:
        """Over the place point, down until the bottle stands on the table, open the hand, the hand back and up, the arm
        down to its standing pose."""
        place = self.config['expert']['place']
        side = 'right'
        record = self.record['place'] = {}
        self.stage = 'over_table'
        top = place['table_top_z_m']
        target = np.r_[place['xy_m'], top]
        base, _ = self._bottle_axis()
        limits = {k[:-4]: math.radians(v) for k, v in place['wrist_limits'].items()}
        sol, record['over_natural'] = self._hold_solution(side, None, goal=target + [0., 0., place['above_m']],
                                                          wrist_limits=limits)
        if sol is not None:
            # a natural arm pose within the wrist limits over the place point and a straight joint path to it: the
            # straight hand line there with the grasp's hand turn kept bent the wrist 33 deg sideways
            arm = list(arm_joint_names(side))
            names = list(self.robot.names)
            now = np.array([commanded_body(self)[names.index(n)] for n in arm])
            goal = np.array([sol[names.index(n)] if not isinstance(sol, dict) else sol[n] for n in arm])
            seconds = max(self._joint_seconds(now, goal),
                          float(np.linalg.norm(target + [0., 0., place['above_m']] - base))/place['move_speed_mps'])
            record['over'] = self._exec(self._joint_plan(side, [now, goal], seconds), correct=False)
            commanded = _hand_pose_world(self, side)
        else:
            self._notice('no natural arm pose over the place point within the wrist limits: the straight line')
            hp, hr = _hand_pose_world(self, side)
            commanded, record['over'] = self._line_bottle(side, (hp, hr), target + [0., 0., place['above_m']] - base,
                                                          place['move_speed_mps'], correct=True, label='over the table')
        self.stage = 'lower_bottle'
        base, _ = self._bottle_axis()
        touched = lambda: self._bottle_axis()[0][2] <= top + place['touch_m']  # noqa: E731
        # down onto the table as a joint path to the natural arm pose with the bottle on it (next to the pose over it):
        # the straight line down from where the over-table move ended (2 cm / 0.1-0.2 rad off) had no IK in 9 of 28;
        # the line stays the fallback
        sol, record['lower_natural'] = self._hold_solution(side, None, goal=target - [0., 0., place['press_m']],
                                                           wrist_limits=limits)
        if sol is not None:
            arm = list(arm_joint_names(side))
            names = list(self.robot.names)
            now = np.array([commanded_body(self)[names.index(n)] for n in arm])
            down = np.array([sol[n] for n in arm])
            seconds = max(self._joint_seconds(now, down), float(base[2] - top)/place['lower_speed_mps'])
            record['lower'] = self._exec(self._joint_plan(side, [now, down], seconds), correct=False, stop=touched)
        else:
            commanded, record['lower'] = self._line_bottle(
                side, commanded, target - [0., 0., place['press_m']] - base, place['lower_speed_mps'], correct=False,
                label='lower', stop=touched)
        self.control_period(_periods(self, place['settle_s']))
        # release as task b6 does: the grip relaxes first (each finger's command to where it stands, the thumb's rotation
        # kept), then the fingers open with the thumb still opposed, and the hand leaves only once nothing touches the
        # bottle. Opened straight to HAND_OPEN for 0.6 s the hand still held it and the retract carried the bottle off
        # the table onto the floor
        self.stage = 'release'
        relax = np.asarray(self.robot.hand_state()[side], float)
        relax[5] = self.robot.hand_cmd()[side][5]
        self.robot.set_hands(**{side: relax})
        self.control_period(_periods(self, place['relax_s']))
        self.robot.set_hands(**{side: OPEN_THUMB_OPPOSED})
        bodies = object_bodies(self, BOTTLE)
        for k in range(_periods(self, place['open_s'])):
            self.control_period(1)
            contacts = hand_contacts(self, side, bodies)
            if k*CONTROL_STEPS*self.scene.dt_s >= place['open_min_s'] and not (
                    contacts['thumb'] or contacts['fingers'] or contacts['palm']):
                break
        record['released_contacts'] = contacts
        if contacts['thumb'] or contacts['fingers'] or contacts['palm']:
            self._notice(f"the hand still touches the bottle {place['open_s']:.1f} s after opening: retracting anyway")
        # the open hand first leaves the bottle's side horizontally, from its axis towards the hand (task b6's release
        # pull), from the measured hand; only then back and up. Drawn straight back towards the body the open fingers,
        # still along the bottle's side, tipped it over on the table
        self.stage = 'retract'
        base, _ = self._bottle_axis()
        hp, hr = _hand_pose_world(self, side)
        away = np.r_[(hp - base)[:2], 0.]
        away /= max(float(np.linalg.norm(away)), 1e-6)
        commanded, record['clear'] = self._line_bottle(side, (hp, hr), place['clear_m']*away, place['clear_speed_mps'],
                                                       correct=False, label='clear')
        # the opposed thumb unwinds only off the bottle (6 cm off, the thumb still beside it hooked the bottle on the
        # way back, lifted it 6 cm and dropped it off the table)
        self.robot.set_hands(**{side: HAND_OPEN})
        self.control_period(_periods(self, place['thumb_s']))
        yaw = self.robot.yaw()
        back = -np.array([math.cos(yaw), math.sin(yaw), 0.])
        bodies = object_bodies(self, BOTTLE)

        def touching():
            c = hand_contacts(self, side, bodies)
            return bool(c['thumb'] or c['fingers'] or c['palm'])

        # the open hand up off the bottle, then straight back towards the body at that height until its fingertips are
        # behind the table's edge, then the arm down to the standing pose as a straight joint path (the fingers turn
        # down on the way, as a person's hand drops). Back through the carry pose the hand turned palm-forward with the
        # fingers up (a wave) and its fingers, still over the edge, came down on the table top and stayed there
        # (never a joint pose a person cannot make)
        names = list(self.robot.names)
        arm = list(arm_joint_names(side))
        stand_arm = np.array([self._stand_body[names.index(n)] for n in arm])
        point, _, rot = self._measured_point(side, np.zeros(3))
        record['lift_off'] = self._mh({side: (point + [0., 0., place.get('lift_off_m', .08)], rot)}, .5,
                                      points_h={side: np.zeros(3)}, natural=False, correct=False, stop=lambda k: touching())
        if touching():
            self._notice('the retracting hand touched the bottle again')
        yaw = self.robot.yaw()
        ahead = np.array([math.cos(yaw), math.sin(yaw), 0.])
        steps = []
        pulled = self._retract_pose(side, place.get('retract_pose'), ahead)
        if pulled is not None:
            # one natural pose back towards the body (fingers forward and down, the wrist within limits) and a joint
            # path to it: the back steps kept the hand's turn while the forearm swung back, bending the wrist 44-58 deg
            # sideways (9 of 11 successes; never a joint pose a person cannot make)
            now = np.array([commanded_body(self)[names.index(n)] for n in arm])
            record['pulled'] = self._exec(self._joint_plan(side, [now, pulled], self._joint_seconds(now, pulled)),
                                          correct=False, settle_s=0.)
        for _ in range(0 if pulled is not None else place.get('back_steps', 6)):
            pelvis, _ = self.robot.pelvis_pose()
            tip, _, rot = self._measured_point(side, FINGERTIP_H[side])
            if float((tip - np.asarray(pelvis, float))[:2] @ ahead[:2]) <= place['tips_ahead_max_m']:
                break
            hand, _, rot = self._measured_point(side, np.zeros(3))
            steps.append(self._mh({side: (hand - place.get('back_step_m', .05)*ahead, rot)}, place.get('back_step_s', .3),
                                  points_h={side: np.zeros(3)}, natural=False, correct=False))
        record['back'] = dict(steps=len(steps))
        self.stage = 'lower_arm_end'
        now = np.array([commanded_body(self)[names.index(n)] for n in arm])
        record['lower_arm'] = self._exec(self._joint_plan(side, [now, stand_arm], self._joint_seconds(now, stand_arm)),
                                         correct=False, settle_s=0.)

    def _retract_pose(self, side, pose, ahead):
        """The arm's natural pose with the hand pulled back towards the body after the release, or None (no ``pose``,
        or no candidate clear: a notice, the back steps instead). Candidates in order: the hand ``back_m`` back,
        ``up_m`` up, its fingers ``down_deg`` below the heading (lists), the wrist within ``deviation_deg`` /
        ``flexion_deg`` (natural_arm_ik); the first whose joint path from now to it and on to the hanging arm keeps the
        hand (palm to fingertips) ``clearance_m`` off the bottle and the table (privileged scene geometry; SONIC's hand
        sagged 4.6 cm below such a path, whose fingertips tipped the bottle off the table). Offline on
        20 releases of two runs: 15 found, wrist deviation 8-20 deg, 4-14 cm off table and bottle."""
        if not pose:
            return None
        kin, names = self._kin(), list(self.robot.names)
        arm = list(arm_joint_names(side))
        root, body = np.asarray(self.robot.obs['floating_base_pose'], float), np.asarray(self.robot.obs['body_q'], float)
        idx = [names.index(n) for n in arm]
        now = body[idx].copy()
        stand = np.asarray(self._stand_body, float)[idx]
        kin.set(root, dict(zip(names, body)))
        hp, _ = kin.hand_pose(side)
        axis_h = FINGERTIP_H[side]/np.linalg.norm(FINGERTIP_H[side])
        base, axis = self._bottle_axis()
        corners = np.asarray(self.scene.definition['kosmo_authoring']['dining_table']['corners_xy_m'], float)
        top = float(self.scene.definition['kosmo_authoring']['dining_table']['top_z_m'])
        u, n = corners[1] - corners[0], corners[3] - corners[0]
        t_rot = np.column_stack([np.r_[u/np.linalg.norm(u), 0.], np.r_[n/np.linalg.norm(n), 0.], [0., 0., 1.]])
        t_c = np.r_[corners.mean(axis=0), top/2]
        t_half = np.array([np.linalg.norm(u)/2, np.linalg.norm(n)/2, top/2])
        need = pose.get('clearance_m', .04)

        def clearance(mid):
            worst = 9.
            q = body.copy()
            for a, b in ((now, mid), (mid, stand)):
                for t in np.linspace(0., 1., 16):
                    q[idx] = (1. - t)*a + t*b
                    kin.set(root, dict(zip(names, q)))
                    p, r = kin.hand_pose(side)
                    tip = p + r @ FINGERTIP_H[side]
                    pts = np.array([p + s*(tip - p) + dx*r[:, 2] for s in np.linspace(0., 1., 6) for dx in (-.04, 0., .04)])
                    d = np.abs((pts - t_c) @ t_rot) - t_half
                    table = np.linalg.norm(np.maximum(d, 0.), axis=1) + np.minimum(d.max(axis=1), 0.)
                    rel = pts - base
                    along = np.clip(rel @ axis, 0., .135)
                    bottle = np.linalg.norm(rel - along[:, None]*axis, axis=1) - .032
                    worst = min(worst, float(table.min()), float(bottle.min()))
            return worst

        def listed(key, default):
            v = pose.get(key, default)
            return list(v) if isinstance(v, (list, tuple)) else [v]
        limits = {'deviation': math.radians(pose.get('deviation_deg', 20.)),
                  'flexion': math.radians(pose.get('flexion_deg', 45.))}
        found, tried = None, []
        for back_m in listed('back_m', .18):
            for up_m in listed('up_m', 0.):
                for down_deg in listed('down_deg', 0.):
                    down = math.radians(down_deg)
                    direction = math.cos(down)*ahead - math.sin(down)*np.array([0., 0., 1.])
                    goal_r = Rotation.align_vectors([direction], [axis_h])[0].as_matrix()
                    kin.set(root, dict(zip(names, body)))
                    sol, _, _, _ = natural_arm_ik(kin, root, body, names, side, hp - back_m*ahead + [0., 0., up_m],
                                                  goal_r, axis_h=axis_h, starts=pose.get('starts', 40),
                                                  wrist_max_rad=limits)
                    if sol is None:
                        tried.append((back_m, up_m, down_deg, None))
                        continue
                    mid = np.array([sol[n] if isinstance(sol, dict) else sol[names.index(n)] for n in arm])
                    c = clearance(mid)
                    tried.append((back_m, up_m, down_deg, round(c, 3)))
                    if c >= need:
                        found = mid
                        break
                if found is not None:
                    break
            if found is not None:
                break
        kin.set(root, dict(zip(names, body)))
        self.record.setdefault('place', {})['retract_candidates'] = tried
        if found is None:
            self._notice('retract: no natural pulled-back pose clear of the bottle and the table, stepping the hand back '
                         'instead')
        return found

    def _line_bottle(self, side, start, delta, speed, *, correct, stop=None, label=''):
        goal = (start[0] + delta, start[1])
        plan = plan_line(self, side, pose7(*goal), start_pose=pose7(*start), speed_mps=speed,
                         start_arm=getattr(self, '_arm_cmd', None), exclude_bodies=object_bodies(self, BOTTLE),
                         clearance_m=0.)
        if not plan.success:
            raise ExpertFailure(f'{label}: the {side} hand line was not planned ({plan.status})')
        result = self._exec(plan, correct=correct, stop=stop)
        base, axis = self._bottle_axis()
        return goal, dict(result, bottle_base=base.tolist(), tilt_deg=math.degrees(math.acos(min(1., abs(axis[2])))))

    def _notice(self, text):
        self.notices.append(text)
        print('NOTICE', text, flush=True)

    def _bottle_up(self):
        """The bottle's own up axis (world unit vector), the body axis that was vertical at the episode's start:
        object_geometry takes the body axis nearest the vertical now, so a bottle lying on its side read as upright
        (two 'succeeded' with the bottle knocked over)."""
        body = object_bodies(self, BOTTLE)[0]
        r = quat_xyzw_to_rotation(np.asarray(self.scene.body_q()[body], float)[3:7])
        if getattr(self, '_bottle_up_index', None) is None:
            k = int(np.argmax(np.abs(r[2])))
            self._bottle_up_index = (k, 1. if r[2, k] > 0 else -1.)
        k, sign = self._bottle_up_index
        return sign*r[:, k]

    def run_reward(self) -> bool:
        place, reward = self.config['expert']['place'], self.reward
        base, _ = self._bottle_axis()
        tilt = math.degrees(math.acos(max(-1., min(1., float(self._bottle_up()[2])))))
        on_table = (abs(float(base[2]) - place['table_top_z_m']) <= .01 and tilt <= 10.
                    and self._on_table_footprint(base))
        contacts = hand_contacts(self, 'right', object_bodies(self, BOTTLE))
        released = not (contacts['thumb'] or contacts['fingers'] or contacts['palm'])
        open_deg = -math.degrees(self.scene.joint_q(HINGE))
        return reward.check([reward.custom('door_open', open_deg >= 30., open_deg=open_deg),
                             reward.custom('bottle_on_table', on_table, base=base.tolist(), tilt_deg=tilt),
                             reward.custom('released', released, **contacts),
                             reward.standing()])

    def _on_table_footprint(self, point) -> bool:
        corners = np.asarray(self.scene.definition['kosmo_authoring']['dining_table']['corners_xy_m'], float)
        u, n = corners[1] - corners[0], corners[3] - corners[0]
        rel = np.asarray(point[:2], float) - corners[0]
        a, b = rel @ u/(u @ u), rel @ n/(n @ n)
        return bool(.03 < a < .97 and .03 < b < .97)
