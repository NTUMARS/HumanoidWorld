"""a1_bread_microwave: pick the bread from the desk, carry it to the open microwave, put it inside, let go.

Configuration: ``configs/tasks/a1_bread_microwave.yaml``. The expert opens both
hands and walks straight to the pick stance in front of the desk; over the walk's last metres the left hand opens with
the thumb opposed and the arm rises to the grasp's pre-grasp (open and orient before the
approach), so the grasp needs only a short straight transit. ``expert.grasp`` (``grasp_axis='longest'``: the hand
wraps round the lying roll from above) slides in, checks the enclosure, closes, lifts. The arm brings the bread to the
carry pose in front of the left hip, the robot walks facing its travel to the stance in front of the microwave and
turns to it; the hand carries the bread level through the opening along straight lines (entry in front of the cavity,
in, down), the fingers relax, open, the hand withdraws and the arm comes down. Every arm motion is streamed to SONIC
as its planner's upper body and every hand motion is an INSPIRE command, so the exported actions replay it.

Success: the bread inside the cavity, resting on the turntable, released; the desk and the microwave cabinet unmoved,
the door where it started; standing.
"""
import json
import math

import numpy as np
from scipy.spatial.transform import Rotation

from humanoid_newton.env.robot import CONTROL_STEPS, HAND_OPEN, UPPER_BODY, heading_vector, wrap_angle
from humanoid_newton.env.task_env import ExpertFailure, TaskEnv
from humanoid_newton.expert import hands_open, turn_to, walk_to
from humanoid_newton.expert.grasp import grasp, hand_contacts, object_bodies, object_geometry
from humanoid_newton.expert.grasp_pose import cylinder_grasp_candidates, quat_xyzw_to_rotation
from humanoid_newton.expert.hand_frames import OPEN_THUMB_OPPOSED, THUMB_OPPOSED_RAD, web_frame
from humanoid_newton.expert.reach import (ArmKinematics, arm_joint_names, execute_reach, plan_joints, plan_line,
                                          pose7)
from humanoid_newton.expert.whole_body import NATURAL_ELBOW_OUT_M, NATURAL_WEIGHTS, arm_ik, smooth

DOOR = 'microwave/physics/door_hinge'
# the microwave's cavity in its package frame (asset.json geometry.cavity_m) and the turntable's top
CAVITY_M = dict(x=(-.215, .0914), y=(-.139, .1689), z=(.04, .245))
READY_CANDIDATES, READY_STARTS = 8, 40  # ranked grasps whose arm poses the pick compares; IK starts each
CARRY_STARTS = 60
HAND_VIEWS, HAND_VIEW_SIZE, HAND_VIEW_MARGIN_PX = ('ego_view', 'chest'), (640, 480), 20.
ARRIVE_STILL_MPS, ARRIVE_TURN_RAD_S, ARRIVE_YAW_DEG, ARRIVE_ARM_RAD_S = .12, .2, 8., .15  # the arrival's stillness
# _natural_arm: natural_arm_ik's wrist and elbow-out costs, plus a shoulder raised sideways (roll outward beyond
# ROLL_FREE_RAD) and an elbow above the shoulder less ELBOW_DROP_M: ranked by natural_arm_ik alone, the left arm took
# the bread from above with the shoulder rolled 1.86 rad out, the upper arm level with the shoulder
ROLL_FREE_RAD, ELBOW_DROP_M, ROLL_WEIGHT, ELBOW_HIGH_WEIGHT = .5, .08, 4., 100.
# the elbow kept from swinging back behind the shoulder (a carrying arm drawn in with the elbow back looks cramped):
# the elbow back, cramped): beyond ELBOW_BACK_FREE_M behind the shoulder (torso frame) it costs elbow_back_weight/m^2
# (the carry and the entry only, _level_arm's ``elbow_back_weight``)
ELBOW_BACK_FREE_M = .02
# the wrist straighter than natural_arm_ik's own weights keep it (otherwise the wrist bent 25-48 deg in
# the carry and at the cavity's entry): the carry and the entry weigh its deviation and flexion ``wrist_weight``
# times, and each beyond ``wrist_cap_rad`` costs WRIST_CAP_WEIGHT/rad^2 more (expert.arm_natural)
WRIST_CAP_WEIGHT = 50.
# the held roll's long axis is kept level; its heading is free (the cavity takes the 13 cm roll at any heading): the
# carry and the entry try these headings, relative to the pelvis heading, and keep the most natural arm (holding the
# grasp's heading bent the wrist 25-45 deg)
AXIS_HEADINGS_DEG = (0., 30., 60., 90., 120., 150.)
HEADING_STARTS = 25
REST_WINDOW_PERIODS = 25  # 0.5 s of 20 ms periods: the rest check's window
PICK_STEP_M, MIN_WALK_MPS = .15, .2  # the corrective step onto the pick stance from this far off it; nearer, the arm


def _plain(value):
    return value.tolist() if isinstance(value, np.ndarray) else float(value)


def _periods(env, seconds) -> int:
    return max(1, int(round(seconds/(CONTROL_STEPS*env.scene.dt_s))))


def _rotation_wxyz(quat_wxyz) -> np.ndarray:
    return quat_xyzw_to_rotation([*quat_wxyz[1:], quat_wxyz[0]])


class a1_bread_microwave(TaskEnv):  # noqa: N801 (RoboDojo rule: class name == task id)
    read_contacts = True  # the grasp is confirmed by opposed contacts, the release by none

    # start ----------------------------------------------------------------------------------------------------------
    # Start as the real operators do: both forearms raised in front with the thumbs opposed from the first frame
    # (expert.start_arms, the medians of real teleop demos). The reset's unrecorded settle reaches that pose
    # (TaskEnv.start_upper_body / start_hands), so frame 0 is the ready pose and the evaluator's reset starts from the
    # same one. expert.start_arms absent: SONIC's own standing arms and the vendor open hands.

    def start_upper_body(self):
        """Both forearms raised in front (expert.start_arms.left / right, rad), the waist at zero; None without it."""
        arms = self.config['expert'].get('start_arms')
        if not arms:
            return None
        q = np.zeros(len(UPPER_BODY))
        for side in ('left', 'right'):
            for joint, value in arms[side].items():
                q[UPPER_BODY.index(f'{side}_{joint}_joint')] = float(value)
        return q

    def start_hands(self):
        """Open with the thumbs opposed with expert.start_arms (the real teleop hand), else the vendor open hands."""
        if self.config['expert'].get('start_arms'):
            return np.asarray(OPEN_THUMB_OPPOSED, float), np.asarray(OPEN_THUMB_OPPOSED, float)
        return super().start_hands()

    def reset(self, *args, **kwargs):
        """expert.start_arms.settle_s lengthens the reset's settle (run.settle_s, default 1 s) so the raised arms are
        still at frame 0."""
        settle = (self.config['expert'].get('start_arms') or {}).get('settle_s')
        if settle is not None:
            self.run['settle_s'] = max(float(self.run.get('settle_s', 1.)), float(settle))
        return super().reset(*args, **kwargs)

    def _open_cmd(self):
        """The free hands' open command on the walks: the thumb opposed with expert.start_arms (a real teleop hand
        never rotates the thumb out), else walk_to's default (the vendor open hand)."""
        return OPEN_THUMB_OPPOSED if self.config['expert'].get('start_arms') else None

    def _free_arm_body(self, body, hand) -> np.ndarray:
        """``body`` (29 joints) with the free arm at expert.free_arm_carry[<free side>] (hanging)."""
        names, q = list(self.robot.names), np.asarray(body, float).copy()
        other = 'right' if hand == 'left' else 'left'
        for joint, value in self.config['expert']['free_arm_carry'][other].items():
            q[names.index(f'{other}_{joint}_joint')] = float(value)
        return q

    # expert ---------------------------------------------------------------------------------------------------------

    def play_expert(self) -> None:
        expert = self.config['expert']
        hand, label = expert['hand'], expert['object']
        self.record = {}
        self.furniture_contacts = {}
        self._bread_history = []
        try:
            self.stage = 'open_hands'
            if expert.get('start_arms'):
                # the reset left both forearms raised and the hands open, thumbs opposed (start_upper_body /
                # start_hands): the standing body the ready arm is solved on keeps the holding arm raised and the free
                # arm hanging, as it will be at the pick (it comes down on the walk, _walk_and_pick)
                self._stand_body = self._free_arm_body(self._commanded_body(), hand)
                self.record['start_arms'] = dict(settle_s=self.episode.get('settle_s'))
            else:
                hands_open(self)
                self._stand_body = np.asarray(self.robot.obs['body_q'], float).copy()  # SONIC's own standing body
            self._walk_and_pick(hand, label)
            self._carry_pose(hand, label)
            self._walk_to_microwave(hand)
            self._place(hand, label)
            self.stage = 'stand'
            self.control_period(_periods(self, expert.get('end_stand_s', 1.)))
            self.record['end'] = self._end_state()
        finally:  # evidence of the expert's steps, also when one fails
            self.record['furniture_contacts'] = getattr(self, 'furniture_contacts', {})
            if self.out_dir is not None:  # the latest, and one per seed (a collecting process plays many)
                text = json.dumps(self.record, indent=1, default=_plain)
                (self.out_dir/'expert_record.json').write_text(text)
                if self.episode is not None:
                    (self.out_dir/f'expert_record_seed{self.episode["seed"]}.json').write_text(text)

    def _notice(self, text):
        self.notices.append(text)
        print('NOTICE', text, flush=True)

    def on_period(self) -> None:
        """Every period: robot links touching the desk or the microwave (cabinet or door), per link the first time,
        the stages and the periods in contact (the body must not hit furniture; a light brush is reviewed)."""
        if self._recording:  # the bread's position history for the rest check (run_reward)
            history = getattr(self, '_bread_history', None)
            if history is None or (history and history[-1][0] > self.scene.sim_time_s):
                history = self._bread_history = []
            body = getattr(self, '_bread_body', None)
            if body is None:
                body = self._bread_body = object_bodies(self, self.config['expert']['object'])[0]
            history.append((self.scene.sim_time_s, np.asarray(self.scene.body_q()[body][:3], float).copy()))
            del history[:-REST_WINDOW_PERIODS]
        snapshot = self.contacts
        if snapshot is None:
            return
        labels = self.scene.labels
        furniture = getattr(self, '_furniture_bodies', None)
        if furniture is None:
            furniture = self._furniture_bodies = {i for i, name in enumerate(labels)
                                                  if '/b3_desk/' in f'/{name}/' or '/microwave/' in f'/{name}/'}
            self.furniture_contacts = {}
        points = snapshot.points_a_local_m, snapshot.points_b_local_m
        body_q = None
        for index, pair in enumerate(snapshot.pairs):
            for k, (mine, other) in enumerate(((pair.body_a, pair.body_b), (pair.body_b, pair.body_a))):
                if mine < 0 or other not in furniture or '/g1/' not in f'/{labels[mine]}/':
                    continue
                link = labels[mine].split('/')[-1]
                entry = self.furniture_contacts.setdefault(link, dict(first_s=self.scene.sim_time_s, periods=0,
                                                                      stages=[], furniture=[]))
                entry['periods'] += 1
                per = entry.setdefault('stage_periods', {})  # per stage
                per[self.stage] = per.get(self.stage, 0) + 1
                if self.stage not in entry['stages']:
                    entry['stages'].append(self.stage)
                thing = labels[other].split('/objects/')[-1]  # e.g. microwave/cabinet, b3_desk
                if thing not in entry['furniture']:
                    entry['furniture'].append(thing)
                where = entry.setdefault('where', {})
                if self.stage not in where and points[k] is not None:  # the first touch of each stage, world m
                    body_q = self.scene.body_q() if body_q is None else body_q
                    xq = np.asarray(body_q[mine], float)
                    world = xq[:3] + Rotation.from_quat(xq[3:7]).apply(np.asarray(points[k][index], float))
                    where[self.stage] = dict(t=round(self.scene.sim_time_s, 2), point_m=np.round(world, 3).tolist(),
                                             link_m=np.round(xq[:3], 3).tolist())

    def _kin(self) -> ArmKinematics:
        kin = getattr(self, '_arm_kinematics', None) or ArmKinematics()
        self._arm_kinematics = kin
        return kin

    def _commanded_body(self) -> np.ndarray:
        """The measured 29 body joints with the held planner upper body (the commanded arms and waist) put in."""
        body = np.asarray(self.robot.obs['body_q'], float).copy()
        held = self.robot.held_command().get('upper_body')
        if held is not None:
            names = list(self.robot.names)
            for name, value in zip(UPPER_BODY, held[0]):
                body[names.index(name)] = value
        return body

    def _commanded_arm(self, hand) -> dict:
        body, names = self._commanded_body(), list(self.robot.names)
        return {n: float(body[names.index(n)]) for n in arm_joint_names(hand)}

    def _hand_miss(self, hand, moved):
        """The measured hand base less execute_reach's planned end (world, cm)."""
        kin, names = self._kin(), list(self.robot.names)
        kin.set(np.asarray(self.robot.obs['floating_base_pose'], float), dict(zip(names, self.robot.obs['body_q'])))
        return np.round(100*(kin.hand_pose(hand)[0] - np.asarray(moved['planned_end'], float)), 1).tolist()

    def _commanded_hand_pose(self, hand):
        """The hand base's world pose of the commanded arm on the measured pelvis and body (no SONIC lag)."""
        kin, names = self._kin(), list(self.robot.names)
        kin.set(np.asarray(self.robot.obs['floating_base_pose'], float), dict(zip(names, self._commanded_body())))
        return kin.hand_pose(hand)

    def _bread_centre(self, label):
        geometry = object_geometry(self, label, axis='longest')
        return geometry['base'] + .5*geometry['height_m']*np.asarray(geometry['axis'], float), geometry

    # pick ------------------------------------------------------------------------------------------------------------

    def _walk_and_pick(self, hand, label) -> None:
        """Walk to the pick stance facing pick.yaw_deg, the arm rising to the pre-grasp on the way; grasp and lift."""
        expert = self.config['expert']
        pick = expert['pick']
        self.stage = 'plan_pick'
        point, geometry = self._bread_centre(label)
        self._bread_half_height = float(point[2] - geometry['support_z'])
        yaw = math.radians(pick['yaw_deg'])
        ahead, left = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
        side = 1. if hand == 'left' else -1.
        # grasp.along_right_m: the grasp point that far along the roll towards the robot's right (the stance with
        # it): at the centre the left hand's fingers hung off the roll's left end, index / middle / ring / pinky
        # 2.5 / 4.5 / 6.6 / 8.6 cm along it (half length 6.5), the thumb -3.9: only thumb, index and middle held it
        # (a pinch)
        axis = np.asarray(geometry['axis'], float)
        along = float(expert['grasp'].get('along_right_m', 0.))*(1. if axis[:2] @ -left >= 0. else -1.)
        self._grasp_height = .5*geometry['height_m'] + along
        point = point + along*axis
        stance = point[:2] - pick['forward_m']*ahead - side*pick['lateral_m']*left
        up = float(expert['grasp'].get('axis_up_m', 0.))  # grasp.axis_up_m: the window's axis over the roll's
        # pick.walk_up_m: the arm carried that much higher on the walk only (aim_hand then lowers it to the
        # pre-grasp): at the pre-grasp height the stop's coast put the thumb into the roll, 18.8 mm pushed at
        # arrive (the hand touched before the grasp)
        walk_up = float(pick.get('walk_up_m', 0.))
        ready, info = self._ready_arm(hand, point + [0., 0., up], np.asarray(geometry['axis'], float),
                                      geometry['support_z'], stance, yaw, pick['ready_back_m'],
                                      pick['ready_up_m'] + walk_up)
        self.record['pick'] = dict(stance_m=stance.tolist(), bread_centre_m=(point - along*axis).tolist(),
                                   grasp_point_m=point.tolist(), ready=info)
        arm = None
        if ready is not None:
            arm = self._arm_ramp(ready, pick['raise_s'], from_distance_m=pick['raise_from_m'],
                                 on_start=lambda: self.robot.set_hands(**{hand: OPEN_THUMB_OPPOSED}))
        else:
            self._notice('no natural ready pose of the arm at the pick stance: the grasp raises it at the stop')
        start = expert.get('start_arms')
        if start:
            # from the walk's first step the free arm comes down to hanging over start_arms.lower_s while the holding
            # arm stays raised until its own ramp to the ready pose (raise_from_m): a raised forearm otherwise met the
            # desk's edge on about half the walks and the microwave's front at the stance (free_arm_carry)
            lower, raise_arm = self._arm_ramp(self._stand_body, start.get('lower_s', 1.)), arm

            def arm(distance, lower=lower, raise_arm=raise_arm):
                row = raise_arm(distance) if raise_arm is not None else None
                return lower(distance) if row is None else row
            arm.done = (lambda: raise_arm.done()) if raise_arm is not None else (lambda: lower.done())
        self.stage = 'walk_to_desk'
        self.record['walk_to_desk'] = walk_to(
            self, stance, pick['yaw_deg'], pick.get('speed_mps', expert['speed_mps']), radius_m=pick['radius_m'],
            max_walks=1, coast_s=pick.get('coast_s', .5), coast_m=pick.get('coast_m'), slow_from_m=pick.get('slow_from_m'),
            slow_speed_mps=pick.get('slow_speed_mps'), arm=arm, settle_s=0., final_turn=False, face_travel=False,
            open_cmd=self._open_cmd())
        self.stage = 'arrive'
        self.record['arrive'] = self._arrive(arm, pick['yaw_deg'], pick.get('still_max_s', 1.), hand)
        off = stance - np.asarray(self.robot.pelvis_pose()[0][:2])
        if float(np.linalg.norm(off)) > pick.get('step_if_off_m', PICK_STEP_M):
            # a fallback with a notice, not a stop: one short walk onto the stance, the raised arm held (SONIC barely
            # steps for less than ~10 cm: smaller offsets are the arm's)
            self._notice(f'the walk stopped {100*np.linalg.norm(off):.0f} cm off the pick stance: one step onto it')
            self.stage = 'pick_step'
            self.record['pick_step'] = walk_to(self, stance, pick['yaw_deg'], MIN_WALK_MPS, radius_m=pick['radius_m'],
                                               max_walks=1, settle_s=0., final_turn=False, face_travel=False,
                                               holding=(hand,), open_cmd=self._open_cmd())
            self.stage = 'arrive'
            self.record['arrive_again'] = self._arrive(None, pick['yaw_deg'], pick.get('still_max_s', 1.), hand)
        # the raised arm re-aimed at the pre-grasp from where the pelvis measurably stands (the stop scatters 5-10 cm),
        # a collision-checked joint path, settled while the measured-hand correction learns SONIC's arm offset; the
        # grasp's straight transit then starts from that arm with that offset (transit_seed)
        self.stage = 'aim_hand'
        seed = self._aim_pregrasp(hand, label, pick)
        g = expert['grasp']
        record = {}
        try:
            grasp(self, label, hand, object_radius_m=expert['object_radius_m'], grasp_axis=expert['grasp_axis'],
                  axis_up_m=float(g.get('axis_up_m', 0.)), grasp_height_m=self._grasp_height,
                  lift_m=g['lift_m'], approach_speed_mps=g['approach_speed_mps'],
                  approach_pause_m=g.get('approach_pause_m') or None, correct_gain=g['correct_gain'],
                  pause_settle_s=g.get('pause_settle_s', 3.), push_stop_m=g.get('push_stop_m'),
                  correct_every=g['correct_every'], close_s=g['close_s'], lift_speed_mps=g.get('lift_speed_mps'),
                  lift_settle_s=g.get('lift_settle_s'), pregrasp_back_m=pick['ready_back_m'],
                  pregrasp_up_m=pick['ready_up_m'] if ready is not None else 0.,
                  approach_hint=getattr(self, '_approach_hint', None), slide_settle_s=g.get('slide_settle_s', 0.),
                  transit_settle_s=g.get('transit_settle_s'), slide_from_plan=g.get('slide_from_plan', False),
                  reaim_steps=g.get('reaim_steps', 0), hold_s=g.get('hold_s', 0.),
                  transit_line_mps=g.get('transit_line_mps'), slide_path_gain=g.get('slide_path_gain'),
                  rebias_slide=g.get('rebias_slide', False), deep_m=g.get('deep_m', 0.), transit_seed=seed,
                  allow_curobo=False,
                  close_cmd=g.get('close_cmd'), transit_min_s=g.get('transit_min_s'),
                  approach_min_s=g.get('approach_min_s'), still=g.get('still'),
                  slide_still=g.get('slide_still'), aim_offset_m=g.get('aim_offset_m'), retry=g.get('retry'), close_ramp_s=g.get('close_ramp_s', 0.), record=record)
        finally:
            self.record['grasp'] = record

    def _aim_pregrasp(self, hand, label, pick):
        """Move the arm to the pre-grasp of the grasp candidate nearest the walk's (``_approach_hint``), solved at the
        measured pelvis (natural_arm_ik), along a collision-checked joint path, and settle it with the measured-hand
        correction. Returns grasp()'s ``transit_seed`` (the arm joints, the learned joint bias), or None when no
        natural pose reaches it (the grasp's own transit then runs from the commanded arm)."""
        expert = self.config['expert']
        g = expert['grasp']
        robot, names, kin = self.robot, list(self.robot.names), self._kin()
        point, geometry = self._bread_centre(label)
        point = point + (self._grasp_height - .5*geometry['height_m'])*np.asarray(geometry['axis'], float)
        point = point + [0., 0., float(g.get('axis_up_m', 0.))]
        root, body = np.asarray(robot.obs['floating_base_pose'], float), self._commanded_body()
        kin.set(root, dict(zip(names, body)))
        shoulder = self.scene.body_pose(f'g1/{hand}_shoulder_pitch_link')[0]
        frame = web_frame(hand, expert['object_radius_m'], THUMB_OPPOSED_RAD)
        candidates = [c for c in cylinder_grasp_candidates(
            frame, point, np.asarray(geometry['axis'], float), shoulder=shoulder, pelvis=root[:3],
            pelvis_yaw_rad=robot.yaw(), pregrasp_back_m=pick['ready_back_m'], support_z=geometry['support_z'])
            if c.feasible]
        hint = getattr(self, '_approach_hint', None)
        tilt = g.get('approach_tilt_deg')
        if tilt is not None and hint is not None:
            # a steep approach (pick.approach_tilt_deg from straight down, towards the robot's front): the 37 deg
            # candidate nearest the walk's hint at the measured pelvis pushed the 45 g roll 11 mm forward before it
            # was in the window; the thumb keeps the hint's direction along the roll
            yaw = robot.yaw()
            down = math.sin(math.radians(tilt))*np.array([math.cos(yaw), math.sin(yaw), 0.]) \
                - math.cos(math.radians(tilt))*np.array([0., 0., 1.])
            hint = np.array([down, hint[1]])
        if hint is not None:
            candidates.sort(key=lambda c: -float(c.approach @ hint[0] + c.thumb_axis @ hint[1]))
        record = self.record['aim_hand'] = dict(candidates=len(candidates))
        for candidate in candidates[:3]:
            p = np.asarray(candidate.pregrasp_pose[:3], float) + [0., 0., pick['ready_up_m']]
            r = quat_xyzw_to_rotation(candidate.pregrasp_pose[3:])
            if g.get('aim_offset_m') is not None:  # the pre-grasp grasp() transits to (its aim_offset_m)
                p = p + r @ (g['aim_offset_m'][0]*frame.approach_h + g['aim_offset_m'][1]*frame.normal_h)
            sol, ep, er, natural = self._natural_arm(kin, root, body, names, hand, p, r, starts=READY_STARTS,
                                                     **(expert.get('arm_natural', {}).get('ready') or {}))
            if sol is None:
                continue
            plan = plan_joints(self, hand, sol, start_arm=self._commanded_arm(hand),
                               speed_mps=float(pick.get('aim_speed_mps', .15)), exclude_bodies=object_bodies(self, label),
                               clearance_m=0.)
            if not plan.success:
                record.setdefault('failed', []).append(plan.status)
                continue
            moved = execute_reach(self, plan, settle_s=float(pick.get('aim_settle_s', 1.)),
                                  gain=g['correct_gain'], correct_every=g['correct_every'],
                                  still=pick.get('aim_still'))
            self._approach_hint = np.array([candidate.approach, candidate.thumb_axis], float)
            record.update(natural=natural, approach=candidate.approach.tolist(), reached=moved['reached'],
                          position_error_m=moved['position_error_m'], rotation_error_rad=moved['rotation_error_rad'],
                          seconds=moved['periods']*CONTROL_STEPS*self.scene.dt_s)
            return dict(sol), np.asarray(moved['bias'], float)
        self._notice('no natural pre-grasp arm from the measured stance: the grasp transits from the commanded arm')
        return None

    @staticmethod
    def _natural_arm(kin, root, body, names, hand, goal_p, goal_r, *, point_h=None, axis_h=None, starts=60, seed=0,
                     wrist_weight=1., wrist_cap_rad=None, elbow_back_weight=0., hand_max_z_m=None,
                     hand_max_z_weight=0.):
        """expert.whole_body.natural_arm_ik with a person's shoulder: starts drawn in a forward-reaching range (the
        shoulder rolled out at most 0.6 rad), and the cost adds the shoulder rolled out beyond ROLL_FREE_RAD and the
        elbow higher than ELBOW_DROP_M below the shoulder. ``axis_h`` (hand frame): only that axis is turned onto
        ``goal_r @ axis_h`` (a held roll's long axis), the twist about it left to the most natural arm. Returns
        (joints, position residual, rotation residual, naturalness dict); None as the joints when no start reached."""
        arm = [f'{hand}_{j}_joint' for j in ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll',
                                             'wrist_pitch', 'wrist_yaw')]
        lo = np.array([kin.model.joint(n).range[0] for n in arm])
        hi = np.array([kin.model.joint(n).range[1] for n in arm])
        out = 1. if hand == 'left' else -1.  # shoulder roll and the torso frame's y towards this arm's side
        box_lo, box_hi = np.array([-1.3, 0., -.6, -.6, -.6, -.5, -.5]), np.array([.4, .6, .6, 1.3, .6, .5, .5])
        rng = np.random.default_rng(seed)
        w, best = NATURAL_WEIGHTS, None
        for k in range(starts):
            start = np.array(body, float)
            guess = box_lo + rng.random(7)*(box_hi - box_lo)
            guess[1] *= out
            guess[4] *= out
            if k == 0:  # the arm as it stands, too
                guess = np.array([start[names.index(n)] for n in arm])
            for name, value in zip(arm, np.clip(guess, lo, hi)):
                start[names.index(name)] = value
            sol, ep, er = arm_ik(kin, root, start, names, hand, goal_p, goal_r, point_h=point_h, axis_h=axis_h,
                                 iterations=150)
            if ep > .005 or er > .02:
                continue
            kin.set(root, {**dict(zip(names, body)), **sol})
            torso_p, torso_r = kin.body_pose('torso_link')
            elbow_w = kin.body_pose(f'{hand}_elbow_link')[0]
            shoulder_w = kin.body_pose(f'{hand}_shoulder_pitch_link')[0]
            elbow = torso_r.T @ (elbow_w - torso_p)
            roll = out*float(sol[f'{hand}_shoulder_roll_joint'])
            elbow_high = float(elbow_w[2] - (shoulder_w[2] - ELBOW_DROP_M))
            elbow_back = float((torso_r.T @ (shoulder_w - elbow_w))[0])  # > 0: the elbow behind the shoulder
            natural = dict(deviation_rad=float(sol[f'{hand}_wrist_pitch_joint']),
                           flexion_rad=float(sol[f'{hand}_wrist_yaw_joint']),
                           forearm_rad=float(sol[f'{hand}_wrist_roll_joint']), elbow_out_m=float(out*elbow[1]),
                           shoulder_roll_rad=roll, elbow_over_shoulder_m=float(elbow_w[2] - shoulder_w[2]),
                           elbow_back_m=elbow_back, hand_z_m=float(kin.hand_pose(hand)[0][2]))
            wrist = (natural['deviation_rad'], natural['flexion_rad'])
            cost = (wrist_weight*(w['deviation']*wrist[0]**2 + w['flexion']*wrist[1]**2)
                    + (0. if wrist_cap_rad is None else
                       WRIST_CAP_WEIGHT*sum(max(0., abs(v) - wrist_cap_rad)**2 for v in wrist))
                    + w['forearm']*natural['forearm_rad']**2
                    + w['elbow_in']*max(0., NATURAL_ELBOW_OUT_M - natural['elbow_out_m'])**2
                    + ROLL_WEIGHT*max(0., roll - ROLL_FREE_RAD)**2 + ELBOW_HIGH_WEIGHT*max(0., elbow_high)**2
                    + elbow_back_weight*max(0., elbow_back - ELBOW_BACK_FREE_M)**2
                    + (0. if hand_max_z_m is None else hand_max_z_weight*max(0., natural['hand_z_m'] - hand_max_z_m)**2))
            if best is None or cost < best[0]:
                best = cost, sol, ep, er, dict(natural, cost=float(cost), start=k)
        kin.set(root, dict(zip(names, body)))
        if best is None:
            return None, float('inf'), float('inf'), dict(starts=starts)
        return best[1], best[2], best[3], best[4]

    def _ready_arm(self, hand, point, axis, support_z, stance_xy, yaw, back_m, up_m):
        """The body (29 joints: SONIC's standing body, the grasping arm by natural_arm_ik) whose open hand, with the
        pelvis standing at ``stance_xy`` facing ``yaw``, holds a ranked grasp's orientation ``back_m`` behind it along
        the approach and ``up_m`` above; of the first READY_CANDIDATES the one the head or chest camera sees whole at
        the ready pose and at the grasp, with the most natural arm at both."""
        robot, names, kin = self.robot, list(self.robot.names), self._kin()
        base = np.asarray(robot.obs['floating_base_pose'], float)
        root = np.r_[stance_xy, base[2], Rotation.from_euler('z', yaw).as_quat(scalar_first=True)]
        body = np.asarray(self._stand_body, float)
        kin.set(root, dict(zip(names, body)))
        shoulder = kin.body_pose(f'{hand}_shoulder_pitch_link')[0]
        frame = web_frame(hand, self.config['expert']['object_radius_m'], THUMB_OPPOSED_RAD)
        tried, best = [], None
        for candidate in cylinder_grasp_candidates(frame, point, axis, shoulder=shoulder, pelvis=root[:3],
                                                   pelvis_yaw_rad=yaw, pregrasp_back_m=back_m, support_z=support_z):
            if not candidate.feasible or len(tried) >= READY_CANDIDATES:
                break
            p = np.asarray(candidate.pregrasp_pose[:3], float) + [0., 0., up_m]
            r = quat_xyzw_to_rotation(candidate.pregrasp_pose[3:])
            row = dict(cost=candidate.cost, approach=np.round(candidate.approach, 3).tolist(),
                       thumb_axis=np.round(candidate.thumb_axis, 3).tolist(), hand_m=p.tolist())
            tried.append(row)
            weights = self.config['expert'].get('arm_natural', {}).get('ready') or {}
            sol, _, _, natural = self._natural_arm(kin, root, body, names, hand, p, r, starts=READY_STARTS, **weights)
            at_grasp = self._natural_arm(kin, root, body, names, hand, np.asarray(candidate.hand_pose[:3], float),
                                      quat_xyzw_to_rotation(candidate.hand_pose[3:]), starts=READY_STARTS, **weights)
            if sol is None or at_grasp[0] is None:
                row['ik'] = 'failed'
                continue
            in_view = [self._hand_in_view(kin, root, body, names, hand, q) for q in (sol, at_grasp[0])]
            margin = [self._hand_in_view(kin, root, body, names, hand, q, HAND_VIEW_MARGIN_PX)
                      for q in (sol, at_grasp[0])]
            row.update(ready=natural, grasp=at_grasp[3], in_view=in_view, in_view_margin=margin)
            # the hand must stay in view while it reaches and grasps: the grasp pose first (the pre-grasp held
            # 10 cm up and back is above the head camera's view for every forward reach; ranked on it, only the
            # straight-down grasp qualified and SONIC missed it by 8 cm)
            key = (not margin[1], not in_view[1], not in_view[0], natural['cost'] + at_grasp[3]['cost'])
            if best is None or key < best[0]:
                best = (key, sol, candidate)
        kin.set(root, dict(zip(names, body)))
        if best is None:
            return None, dict(candidates=tried)
        if best[0][1]:
            self._notice('no grasp with the whole hand in the head or chest image: the most natural one')
        q = body.copy()
        for name, value in best[1].items():
            q[names.index(name)] = value
        self._approach_hint = np.array([best[2].approach, best[2].thumb_axis], float)
        return q, dict(candidates=tried, chosen=dict(approach=best[2].approach.tolist(),
                                                      thumb_axis=best[2].thumb_axis.tolist(), cost=best[0][3]))

    @staticmethod
    def _hand_in_view(kin, root, body, names, hand, sol, margin_px: float = 0.) -> bool:
        """Whether the head or the chest camera sees the whole hand (wrist and hand bodies) of ``sol``."""
        from humanoid_newton.rendering.robot_cameras import points_in_image
        kin.set(root, {**dict(zip(names, body)), **sol})
        model = kin.model
        links = [f'{hand}_wrist_yaw_link'] + [model.body(i).name for i in range(model.nbody)
                                              if model.body(i).name.startswith(f'{hand}_hand')]
        points = np.array([kin.body_pose(name)[0] for name in links])
        torso_p, torso_r = kin.body_pose('torso_link')
        for view in HAND_VIEWS:
            uv, inside = points_in_image(points, torso_p, torso_r, view, HAND_VIEW_SIZE)
            if (inside.all() and (uv.min(axis=0) >= margin_px).all()
                    and (uv.max(axis=0) <= np.subtract(HAND_VIEW_SIZE, margin_px)).all()):
                return True
        return False

    def _arm_ramp(self, goal, seconds, *, from_distance_m=None, on_start=None, late=(), late_start=.5):
        """walk_to's ``arm``: from the walk's remaining distance ``from_distance_m`` the upper body moves smoothly from
        its present command (the measured body while SONIC swings the arms) to ``goal`` (29 body joints) over
        ``seconds``; None before. The joints named in ``late`` start
        at ``late_start`` of the ramp and end with it (e.g. the elbow after the shoulder's twist)."""
        state, goal = {}, np.asarray(goal, float)
        names = list(self.robot.names)
        late_rows = np.array([names.index(n) for n in late], int)

        def arm(distance):
            if 'q0' not in state:
                if from_distance_m is not None and distance > from_distance_m:
                    return None
                state.update(q0=self._commanded_body(), t0=self.scene.sim_time_s)
                if on_start is not None:
                    on_start()
            s = min(1., (self.scene.sim_time_s - state['t0'])/seconds)
            state['s'] = s
            w = np.full(len(goal), smooth(s))
            if len(late_rows):
                w[late_rows] = smooth(min(1., max(0., (s - late_start)/(1. - late_start))))
            return state['q0'] + w*(goal - state['q0'])
        arm.done = lambda: 't0' in state and state.get('s', 0.) >= 1.
        return arm

    def _arrive(self, arm, yaw_deg, max_s, hand) -> dict:
        """After the walk's stop: the arm's ramp goes on to its end while SONIC's steps coast out, until the pelvis is
        still within ARRIVE_YAW_DEG of ``yaw_deg``, the ramp done and the arm still, at most ``max_s``."""
        robot, t0 = self.robot, self.scene.sim_time_s
        facing = heading_vector(math.radians(yaw_deg))
        names = list(robot.names)
        arm_rows = [names.index(n) for n in arm_joint_names(hand)]
        done = arm is None
        for _ in range(_periods(self, max_s)):
            if arm is not None:
                row = arm(0.)
                robot.command(mode=0, facing=facing, upper_body=row, upper_body_velocity=np.zeros(len(row)))
                done = arm.done()
            self.control_period(1)
            velocity = robot.base_velocity()
            turned = abs(math.degrees(wrap_angle(math.radians(yaw_deg) - robot.yaw())))
            arm_rate = float(np.abs(np.asarray(robot.obs['body_dq'], float)[arm_rows]).max())
            if (done and np.linalg.norm(velocity[:2]) < ARRIVE_STILL_MPS and abs(velocity[5]) < ARRIVE_TURN_RAD_S
                    and turned <= ARRIVE_YAW_DEG and arm_rate < ARRIVE_ARM_RAD_S):
                break
        return dict(seconds=self.scene.sim_time_s - t0, pelvis_xy_m=robot.pelvis_pose()[0][:2].tolist(),
                    yaw_error_deg=math.degrees(wrap_angle(math.radians(yaw_deg) - robot.yaw())))

    # carry -----------------------------------------------------------------------------------------------------------

    def _held_axis(self, hand, label):
        """The bread centre and its long axis in the commanded hand's frame, and the long axis made horizontal in the
        world (its direction kept): the carry and the place keep the roll level and let the hand twist about it."""
        centre, geometry = self._bread_centre(label)
        p_hand, q_hand = self.scene.body_pose(f'g1/{hand}_hand_base_link')
        r_hand = _rotation_wxyz(q_hand)
        axis = np.asarray(geometry['axis'], float)
        level = np.array([axis[0], axis[1], 0.])
        level /= max(float(np.linalg.norm(level)), 1e-9)
        return r_hand.T @ (centre - p_hand), r_hand.T @ axis, level

    @staticmethod
    def _axis_goal(axis_h, level) -> np.ndarray:
        """A hand rotation that turns ``axis_h`` onto the world direction ``level`` (arm_ik's ``axis_h`` goal)."""
        return Rotation.align_vectors([level], [axis_h])[0].as_matrix()

    def _level_arm(self, kin, root, body, names, hand, goal_p, point_h, axis_h, yaw, weights=None, headings=None):
        """_natural_arm holding the roll's centre at ``goal_p`` with its long axis level at each of AXIS_HEADINGS_DEG
        (or ``headings``) from the pelvis heading ``yaw``: the most natural of them (the naturalness dict gains
        ``axis_heading_deg``)."""
        best = None
        for heading in (AXIS_HEADINGS_DEG if headings is None else headings):
            a = yaw + math.radians(heading)
            level = np.array([math.cos(a), math.sin(a), 0.])
            sol, ep, er, natural = self._natural_arm(kin, root, body, names, hand, goal_p, self._axis_goal(axis_h, level),
                                                     point_h=point_h, axis_h=axis_h, starts=HEADING_STARTS,
                                                     **(weights or {}))
            if sol is not None and (best is None or natural['cost'] < best[3]['cost']):
                best = sol, ep, er, dict(natural, axis_heading_deg=heading)
        return best if best is not None else (None, float('inf'), float('inf'), {})

    def _carry_pose(self, hand, label) -> None:
        """The arm brings the held bread to carry.forward_m ahead, lateral_m to the hand's side of the pelvis at
        carry.centre_z_m, the roll level, the hand's twist about it the most natural (_natural_arm with ``axis_h``):
        held at the grasp's orientation instead, the wrist flexed 76 deg."""
        expert = self.config['expert']
        carry = expert['carry']
        self.stage = 'carry_pose'
        robot, names, kin = self.robot, list(self.robot.names), self._kin()
        point_h, axis_h, level = self._held_axis(hand, label)
        yaw = robot.yaw()
        ahead, left = np.array([math.cos(yaw), math.sin(yaw), 0.]), np.array([-math.sin(yaw), math.cos(yaw), 0.])
        side = 1. if hand == 'left' else -1.
        pelvis = robot.pelvis_pose()[0]
        goal = pelvis + carry['forward_m']*ahead + side*carry['lateral_m']*left
        goal[2] = carry['centre_z_m']
        root, body = np.asarray(robot.obs['floating_base_pose'], float), self._commanded_body()
        sol, ep, er, natural = self._level_arm(kin, root, body, names, hand, goal, point_h, axis_h, yaw,
                                               weights=expert.get('arm_natural', {}).get('carry'))
        self.record['carry_pose'] = dict(goal_m=goal.tolist(), natural=natural, ik_residual_m=ep)
        if sol is None:
            self._notice('no natural carry pose: the bread stays where the lift left it')
            return
        plan = plan_joints(self, hand, sol, start_arm=self._commanded_arm(hand), speed_mps=carry['speed_mps'],
                           exclude_bodies=object_bodies(self, label), clearance_m=0.)
        if not plan.success:
            self._notice(f'carry pose not planned ({plan.status}): the bread stays where the lift left it')
            return
        move = execute_reach(self, plan, correct=False, settle_s=.2)
        self.record['carry_pose']['move'] = {k: move[k] for k in ('reached', 'position_error_m', 'rotation_error_rad',
                                                                  'periods')}
        self._carry_heading_deg = natural['axis_heading_deg']

    def _near_arm(self, hand, label):
        """(carry body, near body) for the arrival's guard (expert.carry_near, _arrival_turn): the near arm holds the
        bread ``forward_m`` ahead at ``centre_z_m`` (the carry's roll heading). None without ``carry_near`` or a carry
        pose. A ramp to it over the walk's last 0.25-0.45 m stopped the fingers on the cavity's frame but
        drew the elbow 9-12 cm behind the shoulder for the whole arrival (cramped)."""
        expert = self.config['expert']
        near, heading = expert.get('carry_near'), getattr(self, '_carry_heading_deg', None)
        if not near or heading is None:
            return None
        robot, names, kin = self.robot, list(self.robot.names), self._kin()
        carry = expert['carry']
        point_h, axis_h, _ = self._held_axis(hand, label)
        yaw = robot.yaw()
        side = 1. if hand == 'left' else -1.
        ahead, left = np.array([math.cos(yaw), math.sin(yaw), 0.]), np.array([-math.sin(yaw), math.cos(yaw), 0.])
        goal = robot.pelvis_pose()[0] + near['forward_m']*ahead + side*carry['lateral_m']*left
        goal[2] = near['centre_z_m']
        root, base = np.asarray(robot.obs['floating_base_pose'], float), self._commanded_body()
        sol, ep, er, natural = self._level_arm(kin, root, base, names, hand, goal, point_h, axis_h, yaw,
                                               weights=expert.get('arm_natural', {}).get('carry'),
                                               headings=(heading,))
        self.record['carry_near'] = dict(natural=natural, ik_residual_m=ep, blend=0.)
        if sol is None:
            self._notice('no natural near carry arm: the bread stays at the carry pose on the arrival')
            return None
        target = base.copy()
        for name, value in sol.items():
            target[names.index(name)] = value
        return base, target

    def _guard_step(self, label) -> float:
        """One period of the carry's guard (expert.carry_near): the held bread's centre y, predicted lead_s ahead from
        its last 5 periods; while that is past plane_y_m (the microwave's front faces +y) the blend towards the near
        arm grows by 1/ramp_s per second, never back. Returns the blend (self._guard keeps it across the walk's end
        and the in-place turn)."""
        cfg = self.config['expert'].get('carry_near') or {}
        g = self._guard
        centre = self._bread_centre(label)[0]
        y = float(centre[1])
        history = g['history']
        history.append(y)
        velocity = (history[-1] - history[max(0, len(history) - 6)])/max(1, min(5, len(history) - 1))
        # carry_near.min_x_m: only in front of the microwave (the desk's front is at the same y: a plane at -4.86
        # blended the near arm in from the pick on, the whole walk cramped)
        near_microwave = float(centre[0]) > cfg.get('min_x_m', -np.inf)
        # carry_near.within_m: also once the bread is that close to the plane in front of the microwave; the walk's
        # turn swings it in at 0.5-0.6 m/s from the side and the lead_s prediction alone started the blend 0.6 s
        # before the closest point, the roll 1.3 cm from the knob panel)
        crossing = y + _periods(self, cfg.get('lead_s', .4))*velocity < cfg['plane_y_m']
        close = y < cfg['plane_y_m'] + cfg.get('within_m', -np.inf)
        if near_microwave and (crossing or close) and g['w'] < 1.:
            g['w'] = min(1., g['w'] + 1./(cfg.get('ramp_s', .5)*_periods(self, 1.)))
            info = self.record.setdefault('carry_near', {})
            info['blend'] = round(g['w'], 3)
            info.setdefault('first_s', round(self.scene.sim_time_s, 2))
        return g['w']

    def _arrival_turn(self, hand, label, near, stance) -> float:
        """The in-place turn to the microwave after the walk's stop, the commanded heading moving at
        place_stance.turn_rate_deg_s (a fast turn swings the held bread), then turn_to at that rate. Guard: while
        the held bread's centre, predicted carry_near.lead_s ahead from its measured motion, crosses
        carry_near.plane_y_m (the microwave's front faces +y), the arm blends towards the near arm (at most
        1/ramp_s per second, never back): only as far as the stop needs (a stop 4 cm past the stance swept the roll
        onto the front plane, the fingers on the cavity's frame)."""
        robot = self.robot
        rate = stance.get('turn_rate_deg_s')
        goal = math.radians(stance['yaw_deg'])
        step = math.radians(rate)*CONTROL_STEPS*self.scene.dt_s if rate else math.pi
        commanded = robot.yaw()
        fix = stance.get('correct') or {}
        # correct.turn_step (the robot should pull the right foot back and reach rather than turn at the waist): no
        # turn here, the heading held where the walk stopped while the arm's walk
        # offset fades and the pelvis settles; the stance step (always taken) turns to the microwave in its stride.
        # The walk stops mid-stride, the right foot 26 cm ahead of the left: turned here first the pelvis twisted
        # -55 -> -80 deg over both planted feet for 2 s before the step squared them
        turn_step = bool(fix.get('turn_step'))
        if turn_step:
            goal = commanded
        done = 0
        upper = robot.held_command().get('upper_body')
        held = None if upper is None else self._commanded_body()
        offset = getattr(self, '_walk_offset', np.zeros(len(robot.names)))
        if near is not None:  # its bodies taken while walking: the offset in the carry's, not the near arm's
            near = (near[0] - offset, near[1])
        off_periods = max(1, _periods(self, stance.get('offset_off_s', .6)))
        row = None
        for i in range(_periods(self, stance.get('turn_max_s', 6.))):
            left = wrap_angle(goal - commanded)
            commanded = goal if abs(left) <= step else commanded + math.copysign(step, left)
            if near is not None:
                w = self._guard_step(label)
                base, target = near
                row = base + smooth(w)*(target - base)
            elif held is not None:
                row = held - offset
            if row is not None:
                row = row + (1. - smooth(min(1., (i + 1)/off_periods)))*offset
                robot.command(mode=0, facing=heading_vector(commanded), upper_body=row,
                              upper_body_velocity=np.zeros(len(row)))
            else:
                robot.command(mode=0, facing=heading_vector(commanded))
            self.control_period(1)
            if commanded == goal:  # the ramp's end, then turn_stand_s standing: SONIC stops 4-6 deg short of a
                # slowly turned heading and waiting for it there drifted the pelvis 15 cm back
                done += 1
                if done >= _periods(self, stance.get('turn_stand_s', .5)) and i + 1 >= off_periods:
                    break
        # correct.skip_calm_m: a pelvis that far outside correct.window steps at once (the step's own walk faces the
        # microwave, turn_to after it): turn_to's calm before it waited 1.2-2.9 s for the turn's sway to end, the stop
        # to the insert 5.4-8.4 s
        if fix.get('skip_calm_m') is not None or turn_step:
            # judged on a still pelvis (correct.still_mps for still_s, at most still_max_s, the heading held): judged
            # while the turn's sway carried the pelvis 0.2 m/s, the step aimed 9 cm too far in and SONIC's forward
            # stride went 28 cm, the pelvis 18 cm from the window
            still, waited = 0, 0
            while waited < _periods(self, fix.get('still_max_s', 1.)):
                still = still + 1 if float(np.linalg.norm(robot.base_velocity()[:2])) < fix.get('still_mps', .05) else 0
                if still >= _periods(self, fix.get('still_s', .1)):
                    break
                if near is not None:
                    row = near[0] + smooth(self._guard_step(label))*(near[1] - near[0])
                if row is not None:
                    robot.command(mode=0, facing=heading_vector(goal), upper_body=row,
                                  upper_body_velocity=np.zeros(len(row)))
                else:
                    robot.command(mode=0, facing=heading_vector(goal))
                self.control_period(1)
                waited += 1
            else:
                still = -1
            if turn_step or (still >= 0 and self._window_miss(fix) > fix['skip_calm_m']):
                self.record['walk_to_microwave_skip_calm'] = dict(t_s=round(self.scene.sim_time_s, 2),
                                                                  waited_s=round(waited*CONTROL_STEPS*self.scene.dt_s, 2),
                                                                  turn_step=turn_step, still=still >= 0)
                return math.degrees(wrap_angle(math.radians(stance['yaw_deg']) - robot.yaw()))
        # the last degrees: turn_to's corrections (its own ramp would start again from the measured heading)
        return turn_to(self, stance['yaw_deg'], stance['yaw_tol_deg'], holding=(hand,),
                       step_s=stance.get('turn_step_s', 1.), calm_s=stance.get('turn_calm_s', .5),
                       max_lead_deg=stance.get('turn_max_lead_deg'))

    def _foot_landed(self, ahead, lift_m: float = .006, down_m: float = .003):
        """correct.turn_one_step: a check for walk_to's ``until``, True once either foot has lifted lift_m and
        come down within down_m of its height at the start: the turning step is one step (the right foot back,
        the foot further ahead along the stance's facing ``ahead`` at the stop), the walk then stopped. Walked on to its
        target SONIC added a 30 cm lunge of the other foot and back; the right
        foot's step back lifts only 1-1.5 cm (a 1.2 cm threshold missed it)."""
        scene = self.scene
        pelvis = self.robot.pelvis_pose()[0][:2]
        feet = {side: scene.body_pose(f'g1/{side}_ankle_roll_link')[0] for side in ('left', 'right')}
        front = max(feet, key=lambda k: float((feet[k][:2] - pelvis) @ ahead))
        ground = {side: float(p[2]) for side, p in feet.items()}
        lifted = set()

        def landed():
            for side in ground:
                z = float(scene.body_pose(f'g1/{side}_ankle_roll_link')[0][2])
                if z > ground[side] + lift_m:
                    lifted.add(side)
                    landed.lifted = True
                elif side in lifted and z < ground[side] + down_m:
                    landed.record.update(side=side, t_s=round(scene.sim_time_s, 2))
                    return True
            return False
        landed.record, landed.lifted = dict(front=front, side=None, t_s=None), False
        return landed

    def _window_miss(self, fix) -> float:
        """How far (m) the pelvis stands outside correct.window (0 inside, inf without a window)."""
        box = fix.get('window')
        if not box:
            return float('inf')
        x, y = self.robot.pelvis_pose()[0][:2]
        dx = max(box['x_m'][0] - x, 0., x - box['x_m'][1])
        dy = max(box['y_m'][0] - y, 0., y - box['y_m'][1])
        return float(math.hypot(dx, dy))

    def _walk_to_microwave(self, hand) -> None:
        """Step back from the desk (facing it, step_back.distance_m), walk facing the travel to the place stance,
        turning to the microwave over the walk's last face_goal_within_m, the arm holding the bread. Turning left at
        the pick stance, 22 cm from the desk's edge, swung the free right wrist and the right ankle into the desk
        (seen in the contact log); the in-place turn at the end drifted the pelvis 10 cm from the stance.
        ``place_stance.slowdown_per_s`` (0: off) keeps the walking speed to the stop: the slowed sideways finish
        stalled SONIC 15-24 cm short."""
        expert = self.config['expert']
        stance = expert['place_stance']
        back = expert.get('step_back') or {}
        arm = None
        free = expert.get('free_arm_carry')
        names = list(self.robot.names)
        # the holding arm's walking offset (carry.walk_offset, rad per joint): with the same command SONIC's gait
        # holds the shoulder 0.3 rad further back than standing (measured 0.45-0.59 against 0.14), the
        # elbow 7-9 cm behind the shoulder; commanded forward by it while walking, taken off in _arrival_turn
        offset = np.zeros(len(names))
        for joint, value in (expert['carry'].get('walk_offset') or {}).items():
            offset[names.index(f'{hand}_{joint}_joint')] = value
        self._walk_offset = offset
        if free or offset.any():
            goal = self._commanded_body() + offset
        if free:
            # the free arm in front of the belly while carrying (as a real operator holds it,
            # expert.real_arms.start_<side>): hanging, its wrist brushed the desk's edge as the robot turned away
            other = 'right' if hand == 'left' else 'left'
            for joint, value in free[other].items():
                goal[names.index(f'{other}_{joint}_joint')] = value
            # the shoulder's twist first, the elbow and the shoulder's pitch after: interpolated together from the
            # hanging arm, the hand swung forward over the desk's edge on the way up
            arm = self._arm_ramp(goal, free.get('seconds', .8), late=[f'{other}_{j}_joint' for j in free.get('late', ())],
                                 late_start=free.get('late_start', .5))
        elif offset.any():
            arm = self._arm_ramp(goal, 1.)
        if back.get('distance_m'):
            self.stage = 'step_back'
            yaw = self.robot.yaw()
            pelvis = np.asarray(self.robot.pelvis_pose()[0][:2], float)
            goal = pelvis - back['distance_m']*np.array([math.cos(yaw), math.sin(yaw)])
            self.record['step_back'] = walk_to(
                self, goal, math.degrees(yaw), back.get('speed_mps', .25), radius_m=back.get('radius_m', .05),
                holding=(hand,), open_cmd=self._open_cmd(), max_walks=1, face_travel=False, final_turn=False, settle_s=back.get('settle_s', 0.),
                coast_m=back.get('coast_m'), arm=arm)
        self.stage = 'walk_to_microwave'
        near, t0 = self._near_arm(hand, expert['object']), self.scene.sim_time_s
        self._guard = dict(w=0., history=[])
        walk_arm = None
        if near is not None and (stance.get('face_goal_turn_m') or stance.get('via') or not stance.get('face_travel', True)):
            # turning while walking (place_stance.face_goal_turn_m) swings the bread towards the microwave before the
            # stop: the guard runs in the walk too, the walk offset kept on the near arm
            def walk_arm(distance, label=expert['object'], base=near[0], target=near[1] + offset):
                return base + smooth(self._guard_step(label))*(target - base)
        self.record['walk_to_microwave'] = walk = walk_to(
            self, stance['xy_m'], stance['yaw_deg'], stance.get('speed_mps', expert['speed_mps']),
            radius_m=stance['radius_m'], yaw_tol_deg=stance['yaw_tol_deg'], holding=(hand,), open_cmd=self._open_cmd(),
            max_walks=stance.get('max_walks', 2), face_travel=stance.get('face_travel', True), arm=walk_arm,
            face_goal_within_m=stance.get('face_goal_within_m'), face_goal_turn_m=stance.get('face_goal_turn_m', 0.),
            via=[tuple(p) for p in stance.get('via', ())], facing_rate_deg_s=stance.get('facing_rate_deg_s'),
            coast_m=stance.get('coast_m'),
            **({'slowdown_per_s': stance['slowdown_per_s'] or None} if 'slowdown_per_s' in stance else {}),
            settle_s=0., final_turn=False)
        walk['yaw_error_deg'] = self._arrival_turn(hand, expert['object'], near, stance)
        fix = stance.get('correct') or {}
        # correct.xy_m (default the walk's xy_m): the step's own target, the walk's turn schedule kept on xy_m
        target = np.asarray(fix.get('xy_m', stance['xy_m']), float)
        pelvis = self.robot.pelvis_pose()[0][:2]
        miss = target - pelvis
        # correct.window {x_m, y_m}: step only from outside that box (the place's reach), else from trigger_m off
        # (from 3 cm off nearly every run stepped, 5-8 s from the walk's stop to the insert against 1.5-3 s without:
        # a long pause before the bread goes in)
        box = fix.get('window')
        off = (not (box['x_m'][0] <= pelvis[0] <= box['x_m'][1] and box['y_m'][0] <= pelvis[1] <= box['y_m'][1])
               if box else float(np.linalg.norm(miss)) > fix.get('trigger_m', np.inf)) or bool(fix.get('turn_step'))
        walk['stance_off'] = bool(off)
        step_arm = None
        if near is not None:  # the carry's guard goes on in the step (the standing near arm, the walk offset off)
            def step_arm(distance, label=expert['object'], base=near[0] - offset, row=near[1]):
                return base + smooth(self._guard_step(label))*(row - base)
        if fix and off:
            # a short step to the stance facing the microwave (some starts end out of reach): the walk's stop
            # and the turn after it spread the pelvis x -1.66..-1.99 (target -1.78, 41 runs); from x <= -1.87 the
            # left arm no longer reached the cavity's left half, closer than -1.70 the arms met the open door
            self.stage = 'stance_step'
            # correct.gain {lateral, forward}: each step one walk to the miss scaled in the stance's frame, at most
            # correct.steps of them while the miss (the pelvis settled over the feet) stays over trigger_m.
            # The stop on coast_s of the approach speed can fire on the pelvis's sway before a foot lifts (two
            # steps, the feet <= 1 cm, the pelvis back where it was); correct.coast_m 0 (walking until within
            # radius_m, at most timeout_s) overshot and lunged into the microwave, so the
            # config keeps the coast stop and one step aimed at the place window's middle
            gain = fix.get('gain') or {}
            yaw = math.radians(stance['yaw_deg'])
            ahead, left = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
            steps, start = [], (target - miss).tolist()
            for _ in range(fix.get('steps', 1)):
                pelvis = self.robot.pelvis_pose()[0][:2]
                if box and fix.get('inset_m') is not None:
                    # correct.inset_m: the nearest point inset_m inside the window, an axis already inside kept: aimed
                    # at the window's middle the step went 11 cm back where only x was out, the pelvis 4 cm behind
                    # the window after)
                    # correct.aim_y_m (default: the nearest inset y): a fixed y instead, SONIC's sideways step and the
                    # turn after it went 3-11 cm back (+y) whatever was asked
                    m = fix['inset_m']
                    target = np.array([np.clip(pelvis[0], box['x_m'][0] + m, box['x_m'][1] - m),
                                       fix.get('aim_y_m', np.clip(pelvis[1], box['y_m'][0] + m, box['y_m'][1] - m))])
                if fix.get('turn_step') and fix.get('turn_back_m') is not None:
                    # correct.turn_back_m / turn_window: the turning step aimed turn_back_m behind the pelvis
                    # (the microwave's facing), x kept, both kept inside turn_window: aimed forward-left into the place
                    # window (inset, aim_y_m) SONIC stepped the back (left) foot 22 cm forward and the pelvis went
                    # 9 cm in, out of the place's reach; backwards the front (right) foot comes back
                    tw = fix.get('turn_window') or box
                    target = pelvis - fix['turn_back_m']*ahead
                    target = np.array([np.clip(target[0], *tw['x_m']), np.clip(target[1], *tw['y_m'])])
                miss = target - pelvis
                if steps and float(np.linalg.norm(miss)) <= fix.get('trigger_m', 0.):
                    break
                goal = pelvis + gain.get('lateral', 1.)*float(miss @ left)*left \
                    + gain.get('forward', 1.)*float(miss @ ahead)*ahead
                landed = self._foot_landed(ahead) if fix.get('turn_step') and fix.get('turn_one_step') else None
                # correct.turn_hold_s: the heading held where the walk stopped until a foot lifts (at most that
                # long): given the microwave's facing at once, SONIC turned the pelvis 25-30 deg over the planted feet
                # in the 0.8-1.2 s before its first step
                hold = None
                if landed is not None and fix.get('turn_hold_s'):
                    until_s = self.scene.sim_time_s + fix['turn_hold_s']

                    def hold(landed=landed, until_s=until_s):
                        return not landed.lifted and self.scene.sim_time_s < until_s
                step = walk_to(self, goal, stance['yaw_deg'], fix.get('speed_mps', .25),
                               radius_m=fix.get('radius_m', .04), yaw_tol_deg=stance['yaw_tol_deg'], holding=(hand,), open_cmd=self._open_cmd(),
                               max_walks=1, face_travel=False, final_turn=False, settle_s=fix.get('settle_s', .3),
                               coast_s=fix.get('coast_s', .5), coast_m=fix.get('coast_m'),
                               timeout_s=fix.get('timeout_s'), slowdown_per_s=None, arm=step_arm,
                               coast_after_s=fix.get('coast_after_s', 0.), until=landed, hold_facing=hold)
                steps.append(dict(from_xy_m=pelvis.tolist(), goal_xy_m=goal.tolist(), seconds=step['seconds'],
                                  pelvis_xy_m=step['pelvis_xy_m'],
                                  **({'foot': landed.record} if landed is not None else {})))
            yaw_error = turn_to(self, stance['yaw_deg'], stance['yaw_tol_deg'], holding=(hand,),
                                step_s=stance.get('turn_step_s', 1.), calm_s=stance.get('turn_calm_s', .5),
                                max_lead_deg=stance.get('turn_max_lead_deg'))
            walk['correct'] = dict(from_xy_m=start, steps=steps, walks=len(steps), yaw_error_deg=yaw_error,
                                   distance_m=float(np.linalg.norm(target - self.robot.pelvis_pose()[0][:2])))
            walk['yaw_error_deg'] = yaw_error
        position = self.robot.pelvis_pose()[0][:2]
        walk.update(distance_m=float(np.linalg.norm(np.asarray(stance['xy_m'], float) - position)),
                    pelvis_xy_m=position.tolist(), seconds=self.scene.sim_time_s - t0)

    # place -------------------------------------------------------------------------------------------------------------

    def _place(self, hand, label) -> None:
        """The bread level into the cavity: a joint path to the entry in front of the opening (the roll level, the
        hand's twist the most natural, _natural_arm with ``axis_h``), then straight lines at that hand orientation: in
        along the cavity's depth (the deepest of place.depths_m the arm reaches), down to the release height; the
        fingers relax and open, the hand rises a little, withdraws along the depth and the arm comes down to SONIC's
        standing arm."""
        expert = self.config['expert']
        place = expert['place']
        robot, names, kin = self.robot, list(self.robot.names), self._kin()
        exclude = object_bodies(self, label)
        point_h, axis_h, level = self._held_axis(hand, label)
        # the bread's x in the cavity follows where the pelvis stands (place.lateral_m to the hand's side), within the
        # cavity's width less the roll's half length and a margin: at a fixed x a stop 6 cm aside rolled the shoulder
        # out 0.87 rad and the insert's line clipped the open door
        yaw = robot.yaw()
        side = 1. if hand == 'left' else -1.
        pelvis = robot.pelvis_pose()[0]
        cx = float(np.clip(pelvis[0] + side*place['lateral_m']*(-math.sin(yaw)), *place['centre_x_range_m']))
        top = place['turntable_top_z_m']
        z_in = top + place['above_turntable_m'] + self._bread_half_height
        z_release = top + place['release_above_m'] + self._bread_half_height
        self.record['place'] = legs = {}
        self.stage = 'to_entry'
        entry = np.array([cx, place['entry_y_m'], z_in])
        root, body = np.asarray(robot.obs['floating_base_pose'], float), self._commanded_body()
        sol, ep, er, natural = self._level_arm(kin, root, body, names, hand, entry, point_h, axis_h, yaw,
                                               weights=expert.get('arm_natural', {}).get('entry'))
        legs['entry_arm'] = dict(natural=natural, ik_residual_m=ep, centre_x_m=cx)
        if sol is None:
            raise ExpertFailure('to_entry: no natural arm holds the bread at the cavity entry')
        plan = plan_joints(self, hand, sol, start_arm=self._commanded_arm(hand), speed_mps=place['entry_speed_mps'],
                           exclude_bodies=exclude, clearance_m=.005)
        if not plan.success:
            raise ExpertFailure(f'to_entry: joint path not planned ({plan.status})')
        # (a measured-hand correction settled at the entry with its bias carried into the cavity put the hand 3 cm
        # low inside, the fingers caught the opening's lower edge)
        moved = execute_reach(self, plan, correct=False, settle_s=.2)
        legs['to_entry'] = dict({k: moved[k] for k in ('reached', 'position_error_m', 'rotation_error_rad', 'periods')},
                                miss_cm=self._hand_miss(hand, moved))
        kin.set(root, {**dict(zip(names, body)), **sol})
        p_e, r_e = kin.hand_pose(hand)

        def hand_pose(centre):
            return pose7(np.asarray(centre, float) - r_e @ point_h, r_e)
        start_pose, start_arm = pose7(p_e, r_e), dict(sol)
        for name, centres, speed in (('insert', [(cx, y, z_in) for y in place['depths_y_m']], place['insert_speed_mps']),
                                     ('lower', None, place['lower_speed_mps'])):
            self.stage = name
            if centres is None:  # straight down from where the insert ended (half way when that does not plan)
                centres = [np.asarray(start_pose[:3], float) + r_e @ point_h + [0., 0., f*(z_release - z_in)]
                           for f in (1., .5)]
            plan = None
            for centre in centres:
                plan = plan_line(self, hand, hand_pose(centre), start_pose=start_pose, start_arm=start_arm,
                                 speed_mps=speed, exclude_bodies=exclude, clearance_m=.005)
                if plan.success:
                    break
                legs.setdefault(f'{name}_tried', []).append([list(map(float, centre)), plan.status])
            if not plan.success and name == 'lower':
                # released at the insert's height, 7 mm higher: with the roll held centred in the hand the thumb's
                # tip at the release height met the turntable in the plan (LINE_COLLISION) while the insert's line,
                # that much higher, had planned
                legs['lower'] = dict(skipped=plan.status)
                continue
            if not plan.success:
                raise ExpertFailure(f'{name}: straight hand line not planned ({plan.status})')
            moved = execute_reach(self, plan, correct=False, settle_s=.2)
            legs[name] = dict({k: moved[k] for k in ('reached', 'position_error_m', 'rotation_error_rad', 'periods')},
                              centre_m=list(map(float, centre)), miss_cm=self._hand_miss(hand, moved))
            start_pose, start_arm = hand_pose(centre), plan.end_joints()
        # lowered on by the measured excess (place.lower_correct): SONIC's arm stood 1-3 cm over its line in the
        # cavity, rising ~2 cm as the lower's line ended (the roll let go 3-6 cm over the turntable,
        # the hand base's top 7 mm into the visible bezel, whose front 4 cm hang 2.4 cm under the collision box)
        low = place.get('lower_correct') or {}
        for _ in range(int(low.get('steps', 0))):
            measured = float(self._bread_centre(label)[0][2])
            hand_z = float(self.scene.body_pose(f'g1/{hand}_hand_base_link')[0][2])
            excess = max(measured - z_release, hand_z - low.get('hand_max_z_m', np.inf))
            entry = dict(bread_excess_cm=round(100*(measured - z_release), 1), hand_z_m=round(hand_z, 3))
            legs.setdefault('lower_correct', []).append(entry)
            if excess <= low.get('tolerance_m', .006):
                break
            drop = min(low.get('gain', 1.)*excess, low.get('max_m', .03))
            # the commanded line is below the release pose by the measured excess: the planned hand meets the cavity's
            # floor (LINE_COLLISION at 0.9 cm) while the measured one stands that much over it; the
            # microwave left out of this vertical line's check (the walls stay out of reach of a drop)
            free = list(exclude) + [i for i, n in enumerate(self.scene.labels) if '/microwave/' in n or n.endswith('/microwave')]
            for scale in (1., .6, .3):
                goal_c = np.asarray(centre, float) - [0., 0., scale*drop]
                plan = plan_line(self, hand, hand_pose(goal_c), start_pose=start_pose, start_arm=start_arm,
                                 speed_mps=place['lower_speed_mps'], exclude_bodies=free, clearance_m=0.)
                if plan.success:
                    break
            entry['drop_cm'] = round(100*scale*drop, 1)
            if not plan.success:
                entry['status'] = plan.status
                break
            moved = execute_reach(self, plan, correct=False, settle_s=low.get('settle_s', .2))
            entry['miss_cm'] = self._hand_miss(hand, moved)
            centre = goal_c
            start_pose, start_arm = hand_pose(centre), plan.end_joints()
        self.stage = 'release'
        state = robot.hand_state()[hand]
        robot.set_hands(**{hand: np.asarray(state, float)})  # no squeeze: the fingers held where they stopped
        self.control_period(_periods(self, place['relax_s']))
        # fully open, the thumb rotated out of opposition: opened with the thumb opposed, it stayed on the roll's near
        # side and the withdrawal dragged the roll 7.5 cm back to the cavity's mouth
        # place.open_ramp_s (the 50 Hz action-idle trim allows at most 6 rows of an unchanged action): the
        # open command eased (smoothstep) from the held fingers to HAND_OPEN over it, the INSPIRE hand's own ~0.4 s
        # opening (a stepped command stayed constant for 24 rows while the hand opened and the roll dropped
        # 65 mm, and the trim cut both); 0 = the stepped open
        held, ramp = np.asarray(robot.hand_cmd()[hand], float).copy(), _periods(self, place.get('open_ramp_s', 0.))
        if not ramp:
            robot.set_hands(**{hand: HAND_OPEN})
        for k in range(max(_periods(self, place['open_s']), ramp)):
            if k < ramp:
                robot.set_hands(**{hand: held + smooth((k + 1)/ramp)*(np.asarray(HAND_OPEN, float) - held)})
            self.control_period(1)
        legs['released_contacts'] = hand_contacts(self, hand, exclude)
        self.stage = 'withdraw'
        # out of the cavity: up, then straight out; when the straight line out collides (a stance 6-8 cm off reaches
        # in stretched and the open hand stayed at the cavity's mouth to the end), the same line 3 cm
        # towards the cavity's centre or 1.5 cm lower, then the joint path back to the entry arm (place.to_entry's
        # checked pose, outside the opening)
        yaw = robot.yaw()
        inward = (1. if hand == 'left' else -1.)*np.array([-math.sin(yaw), math.cos(yaw), 0.])
        # place.withdraw_inward_m: the open hand first steps that far towards the cavity's centre: rotated out of
        # opposition the opened thumb's tip stands on the left wall (x -1.692) and the withdrawal dragged it along
        # the wall
        # (without the step when the arm does not reach it: the step and so the rise skipped, the hand
        # drawn out low dragged the roll off the turntable to the floor)
        for step in (place.get('withdraw_inward_m', 0.), 0.):
            p_up = np.asarray(start_pose[:3], float) + [0., 0., place['withdraw_up_m']] + step*inward
            plan = plan_line(self, hand, pose7(p_up, r_e), start_pose=start_pose, start_arm=start_arm,
                             speed_mps=place['withdraw_speed_mps'], exclude_bodies=exclude, clearance_m=0.)
            if plan.success or not step:
                break
            legs['withdraw_inward_tried'] = plan.status
        # place.withdraw_settle_s (default 0: none): each withdrawal leg held still that long before the next: streamed
        # back to back, SONIC's arm (0.5-1 s behind) was still deep in the cavity when the tuck began and the hand
        # scraped the left wall on its way out
        wsettle = float(place.get('withdraw_settle_s', 0.))
        wkw = dict(settle_s=wsettle) if wsettle > 0. else dict(settle=False)
        if plan.success:
            moved = execute_reach(self, plan, correct=False, **wkw)
            legs['withdraw_up'] = dict({k: moved[k] for k in ('position_error_m', 'periods')},
                                       miss_cm=self._hand_miss(hand, moved))
            start_pose, start_arm = pose7(p_up, r_e), plan.end_joints()
        else:
            legs['withdraw_up'] = dict(status=plan.status)
        p0 = np.asarray(start_pose[:3], float)
        out = None
        # first sloping down by place.withdraw_drop_m to the withdrawal's end: risen 4 cm and drawn straight out, the
        # back of the hand scraped the opening's top edge (z 0.995, SONIC's arm 3-5 cm off the line)
        drop = np.array([0., 0., -place.get('withdraw_drop_m', 0.)])
        tries = ((('down', drop), ('inward_down', .03*inward + drop)) if drop[2] else ()) + (
            ('straight', np.zeros(3)), ('inward', .03*inward), ('lower', np.array([0., 0., -.015])))
        for label, shift in tries:
            goal = pose7(np.r_[p0[0] + shift[0], place['withdraw_y_m'], p0[2] + shift[2]], r_e)
            plan = plan_line(self, hand, goal, start_pose=start_pose, start_arm=start_arm,
                             speed_mps=place['withdraw_speed_mps'], exclude_bodies=exclude, clearance_m=0.)
            legs.setdefault('withdraw_out_tried', []).append([label, plan.status])
            if plan.success:
                out = goal
                break
        if out is None:
            plan = plan_joints(self, hand, sol, start_arm=start_arm, speed_mps=place['withdraw_speed_mps'],
                               exclude_bodies=exclude, clearance_m=0.)
            legs['withdraw_out_tried'].append(['entry_arm', plan.status])
            out = pose7(p_e, r_e) if plan.success else None
        if out is None:
            self._notice('withdraw_out: no withdrawal planned; the arm comes down from here')
        else:
            moved = execute_reach(self, plan, correct=False, **wkw)
            legs['withdraw_out'] = dict({k: moved[k] for k in ('position_error_m', 'periods')},
                                        miss_cm=self._hand_miss(hand, moved))
            start_pose, start_arm = out, plan.end_joints()
        # the open hand back towards the body over the desk's height (place.tuck_*), then down to SONIC's standing
        # arm: straight down from the cavity's mouth the forearm swept through the desk top
        self.stage = 'arm_down'
        yaw = robot.yaw()
        ahead, left = np.array([math.cos(yaw), math.sin(yaw), 0.]), np.array([-math.sin(yaw), math.cos(yaw), 0.])
        side = 1. if hand == 'left' else -1.
        pelvis = robot.pelvis_pose()[0]
        tuck = pelvis + place['tuck_forward_m']*ahead + side*place['tuck_lateral_m']*left
        tuck[2] = place['tuck_z_m']
        plan = plan_line(self, hand, pose7(tuck, r_e), start_pose=start_pose, start_arm=start_arm,
                         speed_mps=place['withdraw_speed_mps'], exclude_bodies=exclude, clearance_m=0.)
        if plan.success:
            moved = execute_reach(self, plan, correct=False, settle=False)
            legs['tuck'] = {k: moved[k] for k in ('position_error_m', 'periods')}
            start_arm = plan.end_joints()
        else:
            legs['tuck'] = dict(status=plan.status)
        # the end: a step back from the microwave while both forearms come up in front (expert.end_arms: the real
        # operators' end, the median of real demos). Raised at the stance, the hands reached
        # the microwave's front 0.345 m ahead and the end arm path once pushed the open door 22 deg;
        # the planned joint path to the raised arm often did not plan (the arm stayed out, a hand on the cabinet)
        end = expert['end_arms']
        names = list(robot.names)
        goal = self._commanded_body()
        for arm_side in ('left', 'right'):
            for joint, value in end[arm_side].items():
                goal[names.index(f'{arm_side}_{joint}_joint')] = value
        back = expert.get('end_step_back') or {}
        # end_arms.late (joint names without the side, default none): those joints start late_start into the ramp:
        # interpolated together from the tuck, the extending elbow swung the open left hand forward and down onto the
        # desk's edge and the cabinet's foot
        # end_step_back.arm_from_m (default None: at once): the ramp waits until that much of the step back is left:
        # begun at the cavity the open hand's fingertips (0.34 m ahead of the pelvis at the tuck) came down onto the
        # cabinet's foot and the desk's edge
        arm = self._arm_ramp(goal, back.get('arm_s', 1.2), from_distance_m=back.get('arm_from_m'),
                             late=[f'{s}_{j}_joint' for s in ('left', 'right') for j in end.get('late', ())],
                             late_start=end.get('late_start', .5))
        self.stage = 'arm_down'
        if back.get('distance_m'):
            yaw = robot.yaw()
            pelvis = np.asarray(robot.pelvis_pose()[0][:2], float)
            legs['end_step_back'] = walk_to(
                self, pelvis - back['distance_m']*np.array([math.cos(yaw), math.sin(yaw)]), math.degrees(yaw),
                back.get('speed_mps', .25), radius_m=back.get('radius_m', .05), max_walks=1,
                face_travel=False, final_turn=False, settle_s=0., arm=arm,
                # the tucked arms held until the ramp starts (holding: walk_to keeps the streamed upper body): with
                # none held SONIC's walking arms took over at the first step, the open left hand dropping 9 cm in
                # 0.1 s onto the desk's front
                holding=(hand,), open_cmd=self._open_cmd())
        hold = robot.held_command()
        for _ in range(_periods(self, back.get('arm_s', 1.2) + .2)):  # the ramp's rest, standing
            if arm.done():
                break
            q = arm(0.)
            robot.command(mode=hold.get('mode', 0), height=hold.get('height'), upper_body=q,
                          upper_body_velocity=np.zeros(len(q)))
            self.control_period(1)
        legs['arm_down'] = dict(done=bool(arm.done()))

    # success ---------------------------------------------------------------------------------------------------------

    def _microwave_frame(self):
        """World pose (position, rotation) of the microwave cabinet body (the fixed object's root)."""
        label = getattr(self, '_cabinet_label', None)
        if label is None:
            rows = [i for i, name in enumerate(self.scene.labels) if '/microwave/' in f'/{name}/'
                    and 'door' not in name.lower()]
            if not rows:
                raise ValueError('no microwave cabinet body')
            label = self._cabinet_label = self.scene.labels[rows[0]]
        p, q = self.scene.body_pose(label)
        return p, _rotation_wxyz(q)

    def _bread_in_cavity(self):
        success = self.config['success']
        label = self.config['expert']['object']
        centre, geometry = self._bread_centre(label)
        p, r = self._microwave_frame()
        local = r.T @ (centre - p)
        margin = success['cavity_margin_m']
        inside = all(lo + margin <= local[i] <= hi - margin for i, (lo, hi) in enumerate(CAVITY_M.values()))
        turntable = self.config['expert']['place']['turntable_top_z_m']
        above = float(geometry['support_z'] - turntable)
        # at rest: the bread moved at most rest_move_m over the last REST_WINDOW_PERIODS (0.5 s); Newton's body_qd is
        # a spatial twist, its linear part taken at the world origin 5 m away (a 0.05 rad/s rock read 0.27 m/s while
        # the bread stood still)
        history = getattr(self, '_bread_history', None) or []
        moved = (float(max(np.linalg.norm(p - history[-1][1]) for _, p in history)) if len(history) >= 2
                 else float('inf'))
        resting = above <= success['rest_above_m'] and moved <= success['rest_move_m']
        return self.reward.custom('bread_in_microwave', inside and resting, centre_local_m=local.tolist(),
                                  base_above_turntable_m=above, moved_last_0_5_s_m=moved)

    def _released(self):
        expert = self.config['expert']
        contacts = hand_contacts(self, expert['hand'], object_bodies(self, expert['object']))
        touching = contacts['thumb'] or bool(contacts['fingers']) or contacts['palm']
        return self.reward.custom('released', not touching, **contacts)

    def _door_kept(self):
        door = math.degrees(self.scene.joint_q(DOOR))
        start = next(o for o in self.config['layout']['add_fixed_objects']
                     if o['name'] == 'microwave')['initial_joint_deg']['door_hinge']
        return self.reward.custom('door_kept', abs(door - start) <= self.config['success']['door_tol_deg'],
                                  door_deg=door)

    def _end_state(self) -> dict:
        centre, _ = self._bread_centre(self.config['expert']['object'])
        p, r = self._microwave_frame()
        return dict(bread_centre_m=centre.tolist(), bread_in_microwave_frame_m=(r.T @ (centre - p)).tolist(),
                    door_deg=math.degrees(self.scene.joint_q(DOOR)))

    def _checks(self):
        reward = self.reward
        return [self._bread_in_cavity(), self._released(), self._door_kept(),
                reward.props_unmoved(['b3_desk', self._microwave_frame_label()]), reward.standing()]

    # evaluation helpers (evaluation/runners/a1_policy_eval.py; the names of tasks/b1.py's) -----------------------------------

    def bread_position(self):
        """The bread roll's geometric centre, world metres."""
        return self._bread_centre(self.config['expert']['object'])[0]

    def bread_local(self, position=None):
        """A world point (default the bread's centre) in the microwave cabinet's frame (the frame of CAVITY_M)."""
        p, r = self._microwave_frame()
        point = self.bread_position() if position is None else np.asarray(position, float)
        return r.T @ (point - p)

    def in_cavity(self, local, margin_m=0.):
        """``local`` (cabinet frame) inside the cooking cavity box CAVITY_M, widened by ``margin_m`` on every side."""
        return all(lo - margin_m <= local[i] <= hi + margin_m for i, (lo, hi) in enumerate(CAVITY_M.values()))

    def hands_touching_bread(self):
        """{side: bool}: the hand's thumb, fingers or palm in contact with the bread (this control period)."""
        rows = object_bodies(self, self.config['expert']['object'])
        out = {}
        for side in ('left', 'right'):
            c = hand_contacts(self, side, rows)
            out[side] = bool(c['thumb'] or c['fingers'] or c['palm'])
        return out

    def door_deg(self):
        return math.degrees(float(self.scene.joint_q(DOOR)))

    def _microwave_frame_label(self):
        self._microwave_frame()
        return self._cabinet_label

    def run_reward(self) -> bool:
        return self.reward.check(self._checks())

    def get_score(self) -> float:
        """50: the bread in the microwave; 100: also released, the door where it was, nothing else moved, standing."""
        reward = self.reward
        return reward.score([(50., [self._bread_in_cavity()]), (100., self._checks())])
