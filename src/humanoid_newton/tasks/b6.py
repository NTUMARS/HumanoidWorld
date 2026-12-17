"""b6: pick the empty bottle up from the cart, carry it to the pedal bin, press the pedal, drop it in.

Configuration: ``configs/tasks/b6.yaml``. The expert opens both hands, walks to the pick stance, runs ``expert.grasp``
(the mandatory INSPIRE sequence: thumb opposing the four fingers, a side grasp of the upright can), draws the
holding hand back towards the body, steps back from the cart and walks with the can to the press stance (planner
walking, the holding arm streamed). The press is SONIC streamed whole-body motion (``RobotManager.stream_motion``): the
approved left-foot press (``expert.whole_body.step_reference``) with the right arm's rows replaced in its hold by
the drop (waist turned towards the bin, the can's base over the opening, down, fingers open, hand up and out sideways),
then the press's own step back off the pedal and the right arm lowered; back on the planner the robot stands while the
lid closes. Success: the can inside the bin and released, the lid closed and the pedal up, the cart and the bin
unmoved, standing.
"""
import json
import math

import numpy as np
from scipy.spatial.transform import Rotation

from humanoid_newton.env.robot import CONTROL_STEPS, HAND_OPEN, heading_vector, wrap_angle
from humanoid_newton.env.task_env import ExpertFailure, TaskEnv
from humanoid_newton.expert import hands_open, stand, walk_to
from humanoid_newton.expert.locomotion import CALM_S, COAST_S, SETTLE_S, TURN_STEP_S, TURN_TIMEOUT_S, turn_to
from humanoid_newton.expert.hand_frames import OPEN_THUMB_OPPOSED
from humanoid_newton.expert.grasp_pose import PREGRASP_BACK_M
from humanoid_newton.expert.grasp import (CLOSE_S, HOLD_S as GRASP_HOLD_S, _hand_pose_world, grasp, hand_contacts, object_bodies, object_geometry,
                                          opposed, PAUSE_SETTLE_S)
from humanoid_newton.expert.reach import (ArmKinematics, _skew, arm_joint_names, dls_step, execute_reach, plan_joints,
                                          plan_line, pose7, pose_error)
from humanoid_newton.expert.whole_body import (APPROVED_STEP, WholeBodyIK, arm_ik, natural_arm_ik, smooth,
                                               step_reference)

CARRY_SPEED_MPS = .15  # straight draw-back of the holding hand
# the empty hand back to its standing pose after the release; 0.3 m/s took about 2 s over the bin and read as the
# hand hovering held out
RETRACT_SPEED_MPS = .45
# The retract in one motion stays this far from the bin's outer box (half extents along room x and y: the 280 mm
# depth with the pedal, the 334 mm width) below the closed lid's top plus a margin (eai_pedal_bin.xml).
RETRACT_BIN_HALF_M, RETRACT_BIN_MARGIN_M, RETRACT_BIN_TOP_M, RETRACT_MIN_S = np.array([.17, .167]), .05, .70, .8
RETRACT_HAND_MARGIN_M = .12  # the hand base's margin: the fingers reach about 12 cm past it
# (The fingers' own links with a 6 cm margin instead: their path out of the bin opening, below the
# closed lid's top, already counted as through the bin and the arm stayed over it until the stepwise retract.)
# The retract's rows are checked against the bin with the pelvis where the streamed reference (the hold, the step
# back off the pedal) puts it at each row; a blocked way is tried RETRACT_SLOWER times slower (the hand comes down
# as the body steps back) before a way point is left out. Checked with the pelvis of the release, the hang's way
# was blocked, the hand stopped 12 cm ahead of the pelvis for 1.5 s and then dropped at 0.6 m/s.
RETRACT_SLOWER = (1., 1.5, 2.)
RETRACT_REPLAN_PERIODS = 5  # in the streamed step back, the rest of the retract is tried again every 0.1 s
STEP_BACK_M = .15  # the step back off the bin after the press, before a stepwise retract
# The empty arm after the retract (right arm joints; the left mirrors MIRRORED): hanging at the side as the free arm
# (FREE_ARM mirrored). Earlier the forearm stayed forward 20 deg below horizontal, the open hand 19 cm
# before the pelvis, as the real G1 held it in the last second of garbage.mov; frame reviews
# (episodes 4 and 6) found the raised open hand held out for 4-5 s to the end unnatural. SONIC's own standing arm
# (elbow 1.04) hung the fingers over the bin's front edge at the press stance.
RETRACT_HANG = dict(shoulder_pitch=.15, shoulder_roll=-.22, shoulder_yaw=0., elbow=1.3, wrist_roll=0.,
                    wrist_pitch=0., wrist_yaw=0.)
# The retract's way point: the forearm forward 20 deg below horizontal (the earlier end pose), the hand out of the bin
# before it hangs. Straight from over the basket to the hang the hand passed through the bin and the retract was
# dropped, the empty hand left held out (4 of 7 episodes).
RETRACT_VIA = dict(shoulder_pitch=.3, shoulder_roll=-.25, shoulder_yaw=0., elbow=.35, wrist_roll=0.,
                   wrist_pitch=0., wrist_yaw=0.)  # the hand 13 cm before the pelvis (0.26 m with the shoulder at -0.05)
# ... then the upper arm back (the hand before the belly) before the forearm drops: from the way point straight down
# the hand passed within its margin of the bin's front where the robot stood close.
RETRACT_BACK = dict(RETRACT_VIA, shoulder_pitch=.5)
MIRRORED = ('shoulder_roll', 'shoulder_yaw', 'wrist_roll', 'wrist_yaw')
# The free (left) arm from the walk to the bin through the press: hanging at the side, the hand level with the pelvis
# and 0.25 m out (pelvis frame). SONIC's own standing arm holds that hand 0.13 m ahead of the pelvis, and leaning into
# the press it pushed the bin's front 8.6 mm (pelvis x -4.748).
FREE_ARM = dict(shoulder_pitch=.15, shoulder_roll=.22, shoulder_yaw=0., elbow=1.3, wrist_roll=0., wrist_pitch=0.,
                wrist_yaw=0.)
LOWER_IN_HOLD_S = .6  # the holding arm's lowering in the press's hold (drop.lower_in_hold_m)
# A failed grasp attempt is retried while the episode is still clean (see _waste_state): the waste upright and on
# the cart (top tier at CART_TOP_Z), the cart within RECOVER_CART_M (the collection's prop tolerance is 5 mm).
RECOVER_TILT_DEG, RECOVER_CART_M, CART_TOP_Z = 5., .003, .772
RETREAT_M, RETREAT_OPEN_S = .10, .5
DRAW_BACK_RISE_M = .02  # the can's base this far below the lift's height (expert.lift_m) rises before the draw back
WAIST_TURN_S = 1.  # the waist's turn towards the bin before the lift, and back after the drop
CART, BIN = 'three_tier_cart_001', 'env_0/garbage_bin'  # the bin's root body (its pedal and lid move)
# The ready pose's open hand over the cart at least READY_RIM_CLEAR_M above its top tier's rim (CART_RIM_Z): planned
# 1.7 cm over it, the raised arm sagged 3.8 cm (SONIC's arm offset) and the fingers pushed the cart 10 mm.
READY_RIM_CLEAR_M, CART_RIM_Z = .06, .812
# The cart's handle bars across both ends (collision Handle0/Handle2: the end 0.03 m along x, top 0.874 m) and its end
# columns, cleared by CART_HANDLE_CLEAR_M (SONIC's arm sag about 4 cm plus the arm's link radius); the box widened by
# CART_BOX_MARGIN_M: 5 cm, the elbow link's 3.5-4.5 cm radius about the sampled points (with 3 cm
# an elbow sampled 3-3.8 cm outside the box touched the east column and handle in the pick).
CART_HANDLE_TOP_Z, CART_HANDLE_ZONE_M, CART_HANDLE_CLEAR_M, CART_BOX_MARGIN_M = .874, .06, .08, .05
READY_PASS_CLEAR_M = .06
PICK_STEP_M, MIN_WALK_MPS = .07, .2  # the walk-by pick's corrective step: from this far off the stance, at this speed
# _learn_arm_bias: a step every 0.4 s (20 periods) at 0.8 of the measured error, rotation weighted 0.3, bounded.
READY_LEARN_EVERY, READY_LEARN_GAIN, READY_LEARN_ROT_WEIGHT, READY_LEARN_LIMIT_RAD = 20, .8, .3, .6
# the barrel's wall / the arm's link centres outside the cart's box: 3 cm let the wrist link (about 4 cm thick)
# come down onto the cart's south rim (8 mm)
CART_LEAVE_M, CART_LEAVE_ARM_M = .04, .06
READY_CANDIDATES, READY_STARTS = 8, 40  # ranked grasps whose arm poses the walk-by pick compares; IK starts each
CARRY_CONT_COST_MARGIN, CARRY_MAX_JUMP_RAD = .15, 1.6  # _carry_solution: prefer the continuation arm; no joint jump over this
READY_REAL_COST_MAX = .3  # _ready_arm_real: above this naturalness cost the real-start IK gives way to the multi-start one
# Hand visibility (every task): the head or the chest camera must see the whole hand while
# it reaches for the barrel. The ready arm prefers candidates whose hand (wrist and hand bodies) is inside one of the
# two images at the ready pose and at the grasp (rendering.robot_cameras.points_in_image at the dataset's size).
HAND_VIEWS, HAND_VIEW_SIZE, HAND_VIEW_MARGIN_PX = ('ego_view', 'chest'), (640, 480), 20.
CART_HALF_M = (.27, .165)  # the cart frame's half extents along room x and y (asset geometry.frame_m 0.54 x 0.33)
LID, PEDAL = 'garbage_bin/physics/cover_hinge', 'garbage_bin/physics/pedal_hinge'
BIN_INNER_HALF_M = (.095, .145)  # the basket's inner walls along room x and y (eai_pedal_bin.xml)
BIN_RIM_Z = .617
# Standing at the end until the lid has shut (the bin's 3 s soft close, from the foot's step off), at most
# LID_CLOSE_MAX_S, then LID_SHUT_STAND_S: a fixed 6 s left the robot facing the wall doing nothing.
LID_CLOSE_MAX_S, LID_SHUT_DEG, LID_SHUT_STAND_S = 5., 2., 1.
# Press reference solves tried from the measured stance: (solver iterations per key pose, waist held, pelvis turn
# weight). The IK is local and lands on different branches from nearby stances: of 7 b6 stances each solve left 1-4
# of them 4-15 cm off the foot goal, and each stance had a solve within the prototype's limits.
PRESS_SOLVES = tuple((iterations, hold_waist, turn) for iterations in (35, 60, 100) for hold_waist in (True, False)
                     for turn in (None, 10.))
PRESS_FOOT_M, PRESS_COM_M = .03, .04  # the prototype's feasibility limits of the press reference
# Of the followed solves outside those limits, the one nearest its foot goal plus this much per radian of the pelvis's
# turn (0: off). The nearest one turns the pelvis 15-22 deg towards the bin in the shift, and SONIC follows it
# (the pelvis twisted at 88 deg/s, the barrel swung 24 cm aside). With a pelvis turn weight of 40
# and 0.1 m/rad the references turned it 6-7 deg, but then the right arm could not bring the barrel over the opening:
# 'can kept' in 2 of 6 attempts (1 of 80 without it) and 2 of 2 presses failed in a test.
# The turn helps the reach over the bin; it is kept.
PRESS_TURN_M_PER_RAD = 0.
# A reference SONIC follows: in the streamed press it tracked the pelvis but held the waist (and the arms) where they
# stood, so a solve leaning the pelvis 32 deg forward with the waist bent 0.66 rad back to keep the torso upright
# leaned the whole torso forward and lowered the held can 19 cm onto the opening lid. A
# solve keeps the waist within PRESS_WAIST_RAD of its stand and tilts the pelvis at most PRESS_LEAN_RAD.
PRESS_WAIST_RAD, PRESS_LEAN_RAD = .15, .25
PRESS_ROW_STEP_RAD = .2  # a solve this smooth ends the search
ALIGN_STAND_S = .5  # standing after the foot's alignment, back under the planner (0.3 tried, dropped)
PRESS_RETRIES, PRESS_AGAIN_STAND_S = 2, .5  # presses after a missed one; standing before the next
PRESS_AIM_STEP_M = (-.03, .02)  # the next press's ankle target moves at most this far (world x) after a miss
SOLE_TOE_H = np.array([.137, 0., -.03])  # the sole outline's toe in the ankle roll link (g1_sole_outline_mjcf.py)
PLATE_X_M = (-5.026, -4.995)  # the pedal plate's strip outside the bin front (world x)
# The walk-by pick's standing pelvis; 0.05 m/s and 5 deg stood 1.0-1.5 s after the slow arrival.
ARRIVE_ARM_EXTRA_S = 2.  # _arrive: the longest wait past max_s for the arm ramp to finish
ARRIVE_STILL_MPS, ARRIVE_TURN_RAD_S, ARRIVE_YAW_DEG = .12, .2, 8.
# ... and the raised arm settled: the transit's correction then learns SONIC's sag, not the raise's lag.
ARRIVE_ARM_RAD_S = .15
# The fingers let go over the opening only while the held can moves at most RELEASE_STILL_MPS: released while the arm
# still carried it at 0.17 m/s, it flew to the basket's wall, stuck on the rim and the retracting arm swept it out onto
# the floor.
# ... and at most RELEASE_ABOVE_M over drop.release_low_m: released 7 cm higher, still moving down and aside, the barrel
# landed on the basket's rim and the retracting arm swept it out; released at 0.72-0.75 m it falls in.
RELEASE_ABOVE_M = .04
# The release and beside points' search when the arm reaches them in no natural pose (b6._plan_lift): steps
# towards the hold's pelvis and up, combined, the nearest first
RELEASE_REACH_STEPS_M = (0., .02, .04)
RELEASE_STILL_MPS = .12  # 0.05 never released: the tracked can sways 0.08-0.3 m/s over the bin
RELEASE_FALL_FRAMES = 30  # 50 Hz frames from the release to the foot's step off (the can falls 0.9 m in 0.43 s)
# ... and to the empty arm's retract: the hand's 0.13 s dead time and its fingers off the barrel. Retracted at the
# foot's step off, the open hand hung over the bin about 1 s after the release.
RELEASE_CLEAR_FRAMES = 8
# The grip's relaxation before the open command: the relax command's setpoint winds back to the fingers' contact
# (0.25 at 5 units/s, 0.05 s) and the squeeze unloads while every finger still touches. Opened from the wound-up
# closing command the thumb let go 0.1 s before the four fingers, which then pushed the barrel off at 0.4 m/s: it
# drifted 7 cm in the fall, tilted 20-40 deg and once wedged through the basket's floor.
RELEASE_RELAX_S = .1
# ... and as the fingers open the hand draws back RELEASE_PULL_M off the barrel's side (horizontally, from its axis
# towards the hand) over RELEASE_PULL_S, as a person's open hand leaves a dropped thing: the opposed thumb, which
# never closes on the barrel (bend 0.99), stayed against its side as it fell, and the drag tipped it 13-74 deg and
# once flipped it out over the front rim.
RELEASE_PULL_M, RELEASE_PULL_S = .025, .2
# The can in the press (drop.lift_in_hold), _track_can: held still at drop.beside_m while the body shifts, moved there
# over BESIDE_MOVE_S, then lifted along a straight line to drop.release_low_m at LIFT_SPEED_MPS (at least LIFT_MIN_S),
# released LIFT_SETTLE_S after the line ends once it stands in the drop window, else kept after LIFT_HOLD_MAX_S. Each
# period one damped least-squares step (TRACK_GAIN, at most TRACK_STEP_RAD per joint, the wrists weighted
# TRACK_WRIST_WEIGHT) on the commanded kinematics, the correction's turns that leave the can in place decaying by
# TRACK_DECAY towards the natural pose, the measured can's offset from the kinematics low-passed with TRACK_ALPHA, the
# can's axis held upright with CAN_UPRIGHT_WEIGHT. With gain 0.5, no decay and the wrists unweighted the arm followed
# every sway of the step (joint accelerations 50-120 rad/s^2) and the correction drifted 1.06 rad into the wrist's
# flexion; with the whole correction decaying it stalled at 0.22 rad a joint and the
# can stood 9 cm off the basket's centre.
# The hold is extended HOLD_EXTEND_FRAMES at a time, at most HOLD_EXTENDS times, while the lift is under way.
# LIFT_SPEED_MPS 0.3 and LIFT_MIN_S 0.8 (with 0.2 and 1.2 the release came 2.3-2.5 s after the lid had
# opened, the foot 3.6 s on the pedal).
BESIDE_MOVE_S, LIFT_SPEED_MPS, LIFT_MIN_S, LIFT_SETTLE_S, LIFT_HOLD_MAX_S = 1., .3, .8, .2, 1.
TRACK_GAIN, TRACK_STEP_RAD, TRACK_ALPHA, CAN_UPRIGHT_WEIGHT = .2, .03, .05, .3
TRACK_WRIST_WEIGHT, TRACK_DECAY = .25, .02
TRACK_DELTA_MAX_RAD, TRACK_LIMIT_MARGIN_RAD = .8, .05  # the correction's bound; the commanded arm inside its range
LIFT_CAN_CLEAR_M = .02  # the line's can base over the rim wherever it is over the bin's box
HOLD_EXTEND_FRAMES, HOLD_EXTENDS = 25, 4
STANCE_CORRECTIONS, STANCE_ALONG_M = 2, .04  # straight steps onto the press stance along its heading
PICK_SHORT_M, PICK_AIM_SHORT_M = .08, .03  # the pick stance: corrected only from this far short, aimed this short


def _plain(value):
    return value.tolist() if isinstance(value, np.ndarray) else float(value)


def _rows(q0, q1, n) -> list:
    """``n`` rows from ``q0`` (excluded) to ``q1`` (included), smoothly (expert.whole_body.smooth)."""
    return [q0 + (q1 - q0)*smooth(k/n) for k in range(1, n + 1)]


def _periods(env, seconds) -> int:
    return max(1, int(round(seconds/(CONTROL_STEPS*env.scene.dt_s))))


class b6(TaskEnv):  # noqa: N801 (RoboDojo rule: class name == task id)
    read_contacts = True  # the grasp is confirmed by opposed contacts

    def play_expert(self) -> None:
        expert = self.config['expert']
        hand, label = expert['hand'], expert['object']
        self.record = {}
        try:
            self.stage = 'open_hands'
            hands_open(self)
            self._stand_body = np.asarray(self.robot.obs['body_q'], float).copy()  # SONIC's own standing arms
            if expert.get('real_arms'):
                # the real operator holds both forearms raised in front from the first frame to the
                # last with the thumbs opposed; the standing body
                # the ready, carry, retract and hang poses start from is that one, reached over real_arms.start_s
                self._stand_body = self._real_arm_body(self._stand_body, 'start')
                self._stand_arms(self._stand_body, expert['real_arms'].get('start_s', 1.5))
            if expert.get('pick_walk'):
                self._walk_take_and_carry(hand, label)
            else:
                self._stance_pick_and_turn(hand, label)
            stance = self._bin_stance()
            self._stance_corrections(stance, 'walk_to_bin', (hand,),
                                     turn=expert['pick_walk'].get('bin_walk') if expert.get('pick_walk') else None)
            if stance.get('support_step'):
                self.stage = 'support_step'
                self.record['support_step'] = self._step_support_back(stance)
            self.stage = 'align_foot'
            self.record['align'] = self._align_left_foot()
            if expert['drop'].get('lift_in_hold'):
                self._press_lift_drop(hand, label)
            else:
                self._press_and_drop(hand, label)
            self.stage = 'lid_closing'
            real = expert.get('real_arms') or {}
            if real.get('end_right'):
                # the real operator ends with both forearms raised in front (the 'end' medians of 30 demos),
                # not the arm hanging at the side
                body = np.asarray(self.robot.obs['body_q'], float)
                held = self.robot.held_command().get('upper_body')
                if held is not None:
                    from humanoid_newton.env.robot import UPPER_BODY
                    names = list(self.robot.names)
                    for name, value in zip(UPPER_BODY, held[0]):
                        body[names.index(name)] = value
                self._stand_arms(self._real_arm_body(body, 'end'), real.get('end_s', 1.0), key='real_arms_end')
            else:
                self.record['hang'] = self._hang_empty_arm(hand)  # the empty arm down at the side as the lid closes
            for _ in range(_periods(self, LID_CLOSE_MAX_S)):
                if abs(math.degrees(self.scene.joint_q(LID))) <= LID_SHUT_DEG:
                    break
                self.control_period(1)
            end_after = expert.get('end_after_release_s')
            if end_after and getattr(self, '_release_time_s', None) is not None:
                # the real demos end 3.9 s after the hand opens (median of 30); the lid is shut by then
                self.control_period(max(1, _periods(self, self._release_time_s + end_after - self.scene.sim_time_s)))
            else:
                self.control_period(_periods(self, LID_SHUT_STAND_S))  # the held command: the arm stays hanging
            self.record['end'] = dict(lid_deg=math.degrees(self.scene.joint_q(LID)),
                                      pedal_deg=math.degrees(self.scene.joint_q(PEDAL)))
        finally:  # evidence of the expert's steps, also when one fails
            if self.out_dir is not None:
                (self.out_dir/'expert_record.json').write_text(json.dumps(self.record, indent=1, default=_plain))

    def _walk_take_and_carry(self, hand, label) -> None:
        """expert.pick_walk: the walk past the cart, facing ``yaw_deg`` (180: the bin's heading, no turn at all), to
        the stance that puts the barrel's grasp point ``forward_m`` ahead of the pelvis and ``lateral_m`` to its
        right; over the walk's last ``raise_from_m`` the holding hand opens with the thumb opposed and the arm rises,
        while walking, to the grasp's orientation ``ready_back_m`` behind the grasp along its approach (the
        sequence: open and orient before the approach). There the robot stops without standing or turning, and
        expert.grasp (its transit short, ``pick_walk.grasp`` overriding the grasp settings) slides in, encloses, closes
        and lifts; the hand draws the barrel back over the cart's rim and the walk goes on to the press stance, the
        arm lowering the barrel to the walking carry once it is clear of the cart (``lower_after_m`` of the walk)."""
        expert = self.config['expert']
        pick = expert['pick_walk']
        self.stage = 'walk_to_cart'
        geometry = object_geometry(self, label)
        point = np.asarray(geometry['base'], float) + expert['grasp_height_m']*np.asarray(geometry['axis'], float)
        yaw = math.radians(pick['yaw_deg'])
        ahead, left = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
        stance = point[:2] - pick['forward_m']*ahead + pick['lateral_m']*left  # the barrel to the right
        if pick.get('ready_mode') == 'real':
            # the real close arm anchors the pick: the stance puts the
            # real operator's hand on the barrel, the ready arm is the real reach arm refined onto the pre-grasp
            # (a transit from the raw real reach arm ended 24-30 mm and 0.12-0.24 rad short, the elbow in the
            # handle and the hand pushing the barrel 28 mm)
            ready, info, stance = self._ready_arm_real(hand, label, point, np.asarray(geometry['axis'], float), yaw,
                                                       pick['ready_back_m'], pick['ready_up_m'],
                                                       pick.get('ready_left_m', 0.),
                                                       tuple(pick.get('anchor_offset_m', (0., 0.))))
        else:
            ready, info = self._ready_arm(hand, label, point, np.asarray(geometry['axis'], float), stance, yaw,
                                          pick['ready_back_m'], pick['ready_up_m'])
        self.record['pick_walk'] = dict(stance_m=stance.tolist(), ready=info)
        arm = None
        if ready is not None:
            ready, ready_pass = ready
            arm = self._arm_ramp(ready_pass, pick['raise_s'], from_distance_m=pick['raise_from_m'],
                                 to_distance_m=pick.get('raise_to_m'),
                                 on_start=lambda: self.robot.set_hands(**{hand: OPEN_THUMB_OPPOSED}),
                                 learn=hand if pick.get('learn_ready_bias') else None)
            if info.get('raised_for_handles'):
                # past the east handle (the hand is west of it from about 0.16 m before the stop): down to the
                # pre-grasp over the walk's last ready_lower_from_m. The walk's arm callback ends with its coast
                # (coast_m 0.15: no call between 0.15 m and the stop), so the ramp must start before that or it
                # runs after the stop (started in _arrive, 0.4 s more standing).
                arm = self._arm_chain(arm, self._arm_ramp(ready, pick.get('ready_lower_s', .5),
                                                          from_distance_m=pick.get('ready_lower_from_m', .12),
                                                          to_distance_m=0., bias_of=arm))
        else:
            self._notice('no natural ready pose of the arm at the walking stance: the grasp raises it at the stop')
        aim = stance + np.asarray(pick.get('aim_offset_m', (0., 0.)), float)
        if pick.get('aim_back_per_start_deg_m'):
            # SONIC's stop at the cart falls nearer the barrel the more the walk turns (barrel 42.0 /
            # 41.4 / 39.4 cm ahead of the pelvis from start yaws 120-142 / 142-148 / 148-170): the aim moves back
            # along the pick heading by this much per degree of start yaw over aim_start_yaw_ref_deg (forward under it)
            turn = math.degrees(self.robot.yaw()) - pick.get('aim_start_yaw_ref_deg', 142.)
            aim = aim - pick['aim_back_per_start_deg_m']*turn*ahead
            self.record['pick_aim'] = dict(start_yaw_deg=math.degrees(self.robot.yaw()), back_m=pick['aim_back_per_start_deg_m']*turn)
        self.record['walk_to_pick'] = walk_to(self, aim, pick['yaw_deg'], pick.get('speed_mps', expert['speed_mps']),
                                              radius_m=pick['radius_m'], max_walks=1, open_cmd=self._open_cmd(),
                                              coast_s=pick.get('coast_s', COAST_S), coast_m=pick.get('coast_m'),
                                              slow_from_m=pick.get('slow_from_m'),
                                              slow_speed_mps=pick.get('slow_speed_mps'),
                                              slowdown_per_s=pick.get('slowdown_per_s', 1.2) or None,
                                              arm=arm,
                                              settle_s=pick.get('settle_s', 0.), final_turn=False,
                                              face_travel=False, facing_rate_deg_s=pick.get('facing_rate_deg_s'))
        self.stage = 'arrive'
        self.record['arrive'] = self._arrive(arm, pick['yaw_deg'], pick.get('still_max_s', 1.2),
                                             arm_still=pick.get('arrive_arm_still', True))
        off = np.asarray(stance) - np.asarray(self.robot.pelvis_pose()[0][:2])
        miss = float(np.linalg.norm(off))
        short = float(off @ ahead)  # positive: the stop fell short of the stance along the heading
        # A stop short of the stance is absorbed by the reach up to pick_walk.step_if_short_m (the short walk in
        # stops anywhere within about 15 cm, the step count; the real operator's arm absorbs it too; past the stance
        # the anchored reach cramps: no grasp line from 7 cm past it)
        past = float(np.linalg.norm(off - max(0., short)*ahead))
        if past > pick.get('step_if_off_m', PICK_STEP_M) or short > pick.get('step_if_short_m',
                                                                                  pick.get('step_if_off_m', PICK_STEP_M)):
            # A fallback with a notice, not a stop: one short step onto the stance, the raised arm held (the stop once
            # fell 12 cm short and 9 cm aside and no grasp line reached the barrel).
            self._notice(f'the walk stopped {100*miss:.0f} cm off the pick stance ({100*short:.0f} cm short): '
                         'one step onto it')
            self.stage = 'pick_step'
            self.record['pick_step'] = walk_to(self, stance, pick['yaw_deg'], MIN_WALK_MPS, radius_m=pick['radius_m'],
                                               max_walks=1, settle_s=0., final_turn=False, face_travel=False,
                                               holding=(hand,), open_cmd=self._open_cmd())  # the raised arm's command kept
            self.stage = 'arrive'
            self.record['arrive_again'] = self._arrive(None, pick['yaw_deg'], pick.get('still_max_s', 1.2))
        if ready is not None:  # diagnostics: the held arm command against the ready arm when the grasp starts
            from humanoid_newton.env.robot import UPPER_BODY
            held = self.robot.held_command().get('upper_body'); names = list(self.robot.names)
            if held is not None:
                cmd = dict(zip(UPPER_BODY, held[0]))
                learned = dict(zip(arm_joint_names(hand), getattr(arm, 'bias', ()))) if arm is not None else {}
                self.record['arrive']['held_minus_ready_rad'] = {
                    n: round(float(cmd[n]) - float(ready[names.index(n)]) - float(learned.get(n, 0.)), 3)
                    for n in arm_joint_names(hand) if n in cmd}  # against the ready arm plus the learned offset
        if arm is not None and len(arm.bias):  # the transit starts from the nominal ready arm, the learned offset
            names = list(self.robot.names)
            self._transit_seed = ({n: float(ready[names.index(n)]) for n in arm_joint_names(hand)},
                                  np.asarray(arm.bias, float).copy())
            self.record['arrive']['learned_bias_rad'] = arm.bias.tolist()
        self._grasp_with_retries(hand, label, overrides=pick.get('grasp'))
        drawn = None
        if pick.get('keep_lifted'):  # walked on with the barrel where the lift left it, over the cart's handles
            self.record['carry'] = dict(kept_lifted=True, can_base=self._waste_axis()[0].tolist())
        elif pick.get('draw_back_walking'):  # drawn back while the walk starts: no standing draw back
            out = {'base_z_m': float(self._waste_axis()[0][2]), **pick['draw_back_walking']}
            drawn, self.record['carry'] = self._carry_solution(hand, out)
            if drawn is None:
                self._notice('no natural arm pose draws the barrel back: drawn back standing')
        if drawn is None and not pick.get('keep_lifted'):
            self.stage = 'carry_pose'
            self.record['carry'] = self._draw_back(hand, label, expert['carry'])
        stance = self._bin_stance()
        to_bin = pick.get('bin_walk', {})
        aim = np.add(stance['xy_m'], to_bin.get('aim_offset_m', stance.get('aim_offset_m', (0., 0.))))
        carry_q, carry = self._carry_solution(hand, expert['walk_carry'])
        self.record['walk_carry'] = carry
        lower = None
        # pick_walk.carry_out false: the barrel stays in the drawn back hold (draw_back_walking) up to the bin
        if carry_q is not None and pick.get('carry_out', True):
            names = list(self.robot.names)
            other = 'left' if hand == 'right' else 'right'
            for joint, value in self._free_arm().items():  # the free arm at the side for the walk and the press
                carry_q[names.index(f'{other}_{joint}_joint')] = value*(-1. if other == 'right' and joint in MIRRORED
                                                                          else 1.)
            start = np.asarray(self.robot.pelvis_pose()[0][:2], float).copy()
            travel = lambda: float(np.linalg.norm(np.asarray(self.robot.pelvis_pose()[0][:2]) - start))  # noqa: E731
            carry_goal = expert['walk_carry']
            lower = self._arm_ramp(carry_q, pick['lower_s'],
                                   after=lambda: travel() >= pick['lower_after_m'] and self._waste_clear_of_cart(carry_goal))
        if drawn is not None:
            names = list(self.robot.names)
            other = 'left' if hand == 'right' else 'right'
            back_cfg = pick['draw_back_walking']
            down = None
            if back_cfg.get('down_z_m') is not None:
                # then down beside the body once the barrel is measurably off the cart, before it moves out to the
                # carry: drawn back straight to 0.78 m it came down before it left the tray and its base caught the
                # south rim, dragging the cart 94 cm
                down_q, self.record['carry_down'] = self._carry_solution(hand, dict(back_cfg,
                                                                                    base_z_m=back_cfg['down_z_m']))
                if down_q is not None:
                    down = self._arm_ramp(down_q, back_cfg['seconds'], after=self._waste_clear_of_cart)
            for q in (drawn, None if down is None else down_q):
                if q is None:
                    continue
                for joint, value in self._free_arm().items():
                    q[names.index(f'{other}_{joint}_joint')] = value*(-1. if other == 'right' and joint in MIRRORED
                                                                      else 1.)
            back = self._arm_ramp(drawn, back_cfg['seconds'], after=lambda: True)
            if back_cfg.get('level_z_m') is not None:
                # drawn back level first, at level_z_m, and to base_z_m once the barrel is off the cart (at
                # max(level_z_m, its height) the lift's overshoot to 0.95 m was held to the walk):
                # drawn back and down at once, with SONIC's 2-3 cm arm sag, its base came down to the south rim's top
                # (0.812 m) before it had crossed it and scraped it in 17 of 83 episodes and 3 of 7 in another run (202 g)
                level = dict(back_cfg, base_z_m=back_cfg['level_z_m'])
                via = self._level_via(hand, level, back_cfg.get('level_via', 0))
                level_q, self.record['carry_level'] = self._carry_solution(hand, level,
                                                                           start=via[-1] if via else None)
                if level_q is not None:
                    for q in (*via, level_q):
                        for joint, value in self._free_arm().items():
                            q[names.index(f'{other}_{joint}_joint')] = value*(
                                -1. if other == 'right' and joint in MIRRORED else 1.)
                    back = self._arm_chain(self._arm_ramp(level_q, back_cfg.get('level_s', back_cfg['seconds']),
                                                          after=lambda: True, via=via),
                                           self._arm_ramp(drawn, back_cfg['seconds'],
                                                          after=lambda: self._waste_clear_of_cart(arm=False)))
            lower = self._arm_chain(back, lower if down is None else self._arm_chain(down, lower))
        self.stage = 'walk_to_bin'
        self.record['walk_to_bin'] = walk_to(self, aim, stance['yaw_deg'], expert['speed_mps'],
                                             radius_m=stance.get('radius_m'), holding=(hand,), open_cmd=self._open_cmd(),
                                             max_walks=to_bin.get('max_walks', stance.get('max_walks', 3)),
                                             coast_s=stance.get('coast_s', COAST_S),
                                             face_travel=to_bin.get('face_travel', False), arm=lower,
                                             coast_m=to_bin.get('coast_m'), slow_from_m=to_bin.get('slow_from_m'),
                                             slow_speed_mps=to_bin.get('slow_speed_mps'),
                                             slowdown_per_s=to_bin.get('slowdown_per_s', 1.2) or None,
                                             yaw_tol_deg=to_bin.get('yaw_tol_deg'),
                                             turn_timeout_s=to_bin.get('turn_timeout_s', TURN_TIMEOUT_S),
                                             via=to_bin.get('via', ()), lead_deg=to_bin.get('lead_deg', 0.),
                                             lead_m=to_bin.get('lead_m', 0.),
                                             lead_fade_m=to_bin.get('lead_fade_m', 0.),
                                             settle_s=to_bin.get('settle_s', SETTLE_S),
                                             final_turn=not to_bin.get('turn_after_corrections', False),
                                             hold_facing=self._hold_facing_off_cart(to_bin),
                                             facing_rate_deg_s=to_bin.get('facing_rate_deg_s'))

    def _level_via(self, hand, level, count):
        """draw_back_walking.level_via: ``count`` via rows of the level draw back, the barrel's base on the
        straight line (pelvis heading frame) from where the lift left it to the level goal, each solved as the
        continuation of the one before (_carry_solution). Interpolated in joint space between the lift's arm and the
        level arm, the barrel's base dipped from 0.95 to 0.82 m on the way and scraped the top tier's north rim
        (Rim3Y0, top 0.813 m) in 17 of 57 walks off. Stops at the first via that no pose reaches."""
        if not count:
            return []
        root = np.asarray(self.robot.obs['floating_base_pose'], float)
        yaw = self.robot.yaw()
        ahead, left = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
        base = self._waste_axis()[0]
        rel = base[:2] - root[:2]
        start = np.array([rel @ ahead, rel @ left, base[2]])
        end = np.array([level['forward_m'], level['lateral_m'], level['base_z_m']])
        rows, previous = [], None
        for u in np.arange(1, count + 1)/(count + 1):
            point = start + u*(end - start)
            q, _ = self._carry_solution(hand, dict(level, forward_m=float(point[0]), lateral_m=float(point[1]),
                                                   base_z_m=float(point[2])), start=previous)
            if q is None:
                break
            rows.append(q)
            previous = q
        self.record['carry_level_via'] = dict(start=start.tolist(), end=end.tolist(), rows=len(rows), asked=count)
        return rows

    def _hold_facing_off_cart(self, to_bin):
        """pick_walk.bin_walk.hold_facing_max_s: walk_to's hold_facing for the walk off -- the pick's heading
        kept while the held barrel is over the cart (_waste_clear_of_cart(arm=False)), at most that long. Turning to the
        bin's heading at once, the barrel held 0.5 m out swept west onto the west handle (31 of 303 accepted
        episodes, 16 of 44 walks in another run, the cart pushed 36-112 mm in 13 of them)."""
        limit = to_bin.get('hold_facing_max_s')
        if not limit:
            return None
        start = self.scene.sim_time_s
        return lambda: self.scene.sim_time_s - start < limit and not self._waste_clear_of_cart(arm=False)

    def _waste_clear_of_cart(self, carry=None, arm: bool = True) -> bool:
        """The held barrel's wall (rim radius) at least CART_LEAVE_M outside the cart frame's box (measured), and so
        the carry pose ``carry`` (forward_m, lateral_m of the pelvis, heading frame) from the present pelvis: only then
        does it come down from over the handles. Lowered as the walk started, a barrel the draw back had left 6 cm
        inside the box caught the west handle and dragged the cart 73 mm; lowered to
        the carry 0.32 m right of a walk 0.30 m from the cart's side, it went under the top tier's rim and dragged the
        cart 177 mm. ``arm=False``: the barrel only."""
        centre, half = self._cart_box()
        radius = self.config['expert']['drop']['can_radius_m']
        points = [self._waste_axis()[0][:2]]
        if not arm:
            return all(float((np.abs(p - centre) - half - radius).max()) >= CART_LEAVE_M for p in points)
        # the carrying arm too (measured): with the barrel past the cart's end, lowering it brought the wrist down on
        # the cart's corner column and pushed the cart 53 mm
        robot, names = self.robot, list(self.robot.names)
        kin = getattr(self, '_arm_kinematics', None) or ArmKinematics()
        self._arm_kinematics = kin
        hand = self.config['expert']['hand']
        arm = self._arm_points(kin, np.asarray(robot.obs['floating_base_pose'], float),
                               np.asarray(robot.obs['body_q'], float), names, hand, {})
        hand_p = kin.hand_pose(hand)[0]
        if any(float((np.abs(p[:2] - centre) - half).max()) < CART_LEAVE_ARM_M for p in (*arm, hand_p)):
            return False
        if carry is not None:
            yaw = self.robot.yaw()
            ahead, left = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
            pelvis = np.asarray(self.robot.pelvis_pose()[0][:2], float)
            points.append(pelvis + carry['forward_m']*ahead + carry['lateral_m']*left)
        return all(float((np.abs(p - centre) - half - radius).max()) >= CART_LEAVE_M for p in points)

    def _bin_stance(self) -> dict:
        """expert.bin_stance, with expert.pick_walk.bin_walk.stance's overrides when the walk-by pick runs."""
        expert = self.config['expert']
        overrides = (expert.get('pick_walk') or {}).get('bin_walk', {}).get('stance', {})
        return {**expert['bin_stance'], **overrides}

    @staticmethod
    def _arm_chain(first, then):
        """walk_to's ``arm``: ``first`` (an _arm_ramp) to its end, then ``then`` (None: ``first``'s end held)."""
        def arm(distance):
            if then is not None and first.done():
                row = then(distance)
                if row is not None:
                    return row
            return first(distance)
        arm.done = lambda: first.done() and (then is None or then.done())
        arm.bias = getattr(first, 'bias', np.zeros(0))  # the walk's learned arm offset lives in the first ramp
        return arm

    def _arrive(self, arm, yaw_deg, max_s, arm_still=True) -> dict:
        """After the walk's stop: the arm's ramp goes on to its end while SONIC's steps coast out, until the pelvis is
        still (ARRIVE_STILL_MPS, ARRIVE_TURN_RAD_S) within ARRIVE_YAW_DEG of ``yaw_deg`` and the ramp done, at most
        ``max_s``: the grasp plans from a standing body (planned while the pelvis still coasted 0.27 m, no approach
        line was feasible; planned while it still turned 22 deg, the hand swept 11.5 cm across
        the barrel and tipped it 21 deg)."""
        robot, t0 = self.robot, self.scene.sim_time_s
        facing = heading_vector(math.radians(yaw_deg))
        names = list(robot.names)
        arm_rows = [names.index(n) for n in arm_joint_names(self.config['expert']['hand'])]
        done = arm is None
        # Past max_s only an unfinished arm ramp keeps the robot here, at most ARRIVE_ARM_EXTRA_S more
        # (the ready hand's lowering after the stop was cut at max_s and the transit made up the rest,
        # 0.45 rad at once: the hand jerked once or twice before the slow approach)
        limit = _periods(self, max_s)
        for k in range(_periods(self, max_s + ARRIVE_ARM_EXTRA_S)):
            if k >= limit and done:
                break
            if arm is not None:
                row = arm(0.)
                robot.command(mode=0, facing=facing, upper_body=row, upper_body_velocity=np.zeros(len(row)))
                done = arm.done()
            self.control_period(1)
            velocity = robot.base_velocity()
            turned = abs(math.degrees(wrap_angle(math.radians(yaw_deg) - robot.yaw())))
            arm_rate = float(np.abs(np.asarray(robot.obs['body_dq'], float)[arm_rows]).max())
            if (done and np.linalg.norm(velocity[:2]) < ARRIVE_STILL_MPS and abs(velocity[5]) < ARRIVE_TURN_RAD_S
                    and turned <= ARRIVE_YAW_DEG and (arm_rate < ARRIVE_ARM_RAD_S or not arm_still)):
                break
        return dict(seconds=self.scene.sim_time_s - t0, pelvis_xy_m=robot.pelvis_pose()[0][:2].tolist(),
                    yaw_error_deg=math.degrees(wrap_angle(math.radians(yaw_deg) - robot.yaw())),
                    speed_mps=float(np.linalg.norm(robot.base_velocity()[:2])))

    def _arm_ramp(self, goal, seconds, *, from_distance_m=None, after=None, on_start=None, learn=None,
                  to_distance_m=None, via=(), bias_of=None):
        """walk_to's ``arm``: from the walk's remaining distance ``from_distance_m`` (or once ``after()`` is true) the
        upper body moves smoothly from its present command (the measured body when SONIC swings the arms) to ``goal``
        (29 body joints) over ``seconds``; None before (SONIC's arm swing or the held command stays). ``learn`` (a
        hand): once there, that arm's offset is learned while it holds the pose (_learn_arm_bias); ``arm.bias``.
        ``to_distance_m`` (with ``from_distance_m``): the move follows the walk instead of the clock, done at that
        remaining distance (``seconds`` is then its shortest duration). ``via`` (29-joint rows): the move passes them
        in turn, piecewise linear in joint space on the one smooth time profile (no stop at a via row). ``bias_of``
        (an earlier ramp with ``learn``): its learned arm offset, as it stands when this ramp starts, is added to
        ``goal`` (the lowering after the stop then ends on the arm the transit starts from: ready + bias)."""
        state = {}
        via = [np.asarray(v, float) for v in via]
        goal = np.asarray(goal, float)
        names = list(self.robot.names)
        rows = [names.index(n) for n in arm_joint_names(learn)] if learn else []
        bias = np.zeros(len(rows))

        def arm(distance):
            if 'q0' not in state:
                if (from_distance_m is not None and distance > from_distance_m) or (after is not None and not after()):
                    return None
                held = self.robot.held_command().get('upper_body')
                q0 = np.asarray(self.robot.obs['body_q'], float).copy()
                if held is not None:
                    from humanoid_newton.env.robot import UPPER_BODY
                    names = list(self.robot.names)
                    for name, value in zip(UPPER_BODY, held[0]):
                        q0[names.index(name)] = value
                state.update(q0=q0, t0=self.scene.sim_time_s)
                if bias_of is not None and len(getattr(bias_of, 'bias', ())):
                    state['goal'] = goal.copy()
                    state['goal'][bias_of.rows] += bias_of.bias
                if on_start is not None:
                    on_start()
            s = min(1., (self.scene.sim_time_s - state['t0'])/seconds)
            # the walk paces the move only over a real stretch: from == to (ready_lower_from_m 0, the lowering after
            # the stop) gave a progress of 0/0 -> 0 and the ramp never moved (the transit then took
            # the whole 0.4 rad at once, the jerk before the approach); then the clock alone runs it
            if to_distance_m is not None and from_distance_m is not None and from_distance_m > to_distance_m:
                state['d'] = max(state.get('d', 0.), (from_distance_m - distance)/max(from_distance_m - to_distance_m,
                                                                                      1e-6))
                # never faster than the clock's ramp: the arrival's arm(0.) finishes a walk that stopped short
                s = min(s, state['d'], state.get('s', 0.) + CONTROL_STEPS*self.scene.dt_s/seconds)
            state['s'] = s
            s = smooth(s)
            if via:
                knots = [state['q0'], *via, goal]
                x = s*(len(knots) - 1)
                k = min(int(x), len(knots) - 2)
                row = knots[k] + (x - k)*(knots[k + 1] - knots[k])
            else:
                row = state['q0'] + s*(state.get('goal', goal) - state['q0'])
            if learn and s >= 1.:
                state['held'] = state.get('held', 0) + 1
                if state['held'] % READY_LEARN_EVERY == 0:
                    bias[:] = self._learn_arm_bias(learn, goal, rows, bias)
                row = row.copy()
                row[rows] += bias
            return row
        arm.done = lambda: 't0' in state and state.get('s', 0.) >= 1.
        arm.bias, arm.rows = bias, rows
        return arm

    def _learn_arm_bias(self, hand, goal, rows, bias) -> np.ndarray:
        """One step of the held arm's offset (joint space): the measured hand against the hand of ``goal``'s arm
        joints on the same measured body and base, so the walking body's own motion cancels; a damped least-squares
        step at READY_LEARN_GAIN, the hand's rotation weighted READY_LEARN_ROT_WEIGHT. Each step waits
        READY_LEARN_EVERY periods for SONIC to follow the last: the transit's 0.1 s steps overshot SONIC's 5 cm sag of
        the raised arm to +4 cm the other way and still hunted 2-7 cm at the grasp."""
        robot, names = self.robot, list(self.robot.names)
        kin = getattr(self, '_arm_kinematics', None) or ArmKinematics()
        self._arm_kinematics = kin
        root, body = np.asarray(robot.obs['floating_base_pose'], float), np.asarray(robot.obs['body_q'], float)
        nominal = body.copy()
        nominal[rows] = goal[rows]
        kin.set(root, dict(zip(names, nominal)))
        p_goal, r_goal = kin.hand_pose(hand)
        kin.set(root, dict(zip(names, body)))
        p, r = kin.hand_pose(hand)
        joints = [names[i] for i in rows]
        weights = np.r_[np.ones(3), np.full(3, READY_LEARN_ROT_WEIGHT)]
        step = dls_step(kin.jacobian(f'{hand}_hand_base_link', joints)*weights[:, None],
                        weights*pose_error(p_goal, r_goal, p, r))
        return np.clip(bias + READY_LEARN_GAIN*step, -READY_LEARN_LIMIT_RAD, READY_LEARN_LIMIT_RAD)

    def _ready_arm(self, hand, label, point, axis, stance_xy, yaw, back_m, up_m):
        """The body (29 joints: SONIC's standing body, the holding arm by expert.whole_body.natural_arm_ik) whose hand,
        with the pelvis standing at ``stance_xy`` facing ``yaw``, holds a ranked grasp's orientation ``back_m`` behind
        its grasp along the approach and ``up_m`` above it (expert.grasp_pose); the open hand at the ready pose and the
        arm at the ready pose and at the grasp clear of the cart (_cart_clearance); of the first READY_CANDIDATES the
        one the head or chest camera sees whole at both poses with the most natural arm. Returns ((ready body, pass
        body), info): the pass body holds the hand raised over the cart's handles for the walk in (the ready body when
        no raise is needed). (None, info) when no candidate has a natural arm pose."""
        from humanoid_newton.expert.grasp_pose import cylinder_grasp_candidates, quat_xyzw_to_rotation
        from humanoid_newton.expert.hand_frames import THUMB_OPPOSED_RAD, web_frame
        expert = self.config['expert']
        names = list(self.robot.names)
        kin = getattr(self, '_arm_kinematics', None) or ArmKinematics()
        self._arm_kinematics = kin
        base = np.asarray(self.robot.obs['floating_base_pose'], float)
        root = np.r_[stance_xy, base[2], Rotation.from_euler('z', yaw).as_quat(scalar_first=True)]
        body = np.asarray(self._stand_body, float)
        kin.set(root, dict(zip(names, body)))
        shoulder = kin.body_pose(f'{hand}_shoulder_pitch_link')[0]
        frame = web_frame(hand, expert['object_radius_m'], THUMB_OPPOSED_RAD)
        support = float(object_geometry(self, label)['base'][2])
        cart = self._cart_box()
        points_h = frame.open_hand_points_h
        tried, best = [], None
        for candidate in cylinder_grasp_candidates(frame, point, axis, shoulder=shoulder, pelvis=root[:3],
                                                   pelvis_yaw_rad=yaw, pregrasp_back_m=back_m, support_z=support):
            if not candidate.feasible or len(tried) >= READY_CANDIDATES:
                break
            p = np.asarray(candidate.pregrasp_pose[:3], float) + [0., 0., up_m]
            r = quat_xyzw_to_rotation(candidate.pregrasp_pose[3:])
            # The hand comes in over the cart's east handle: on the way in (the pass pose) its lowest point
            # READY_PASS_CLEAR_M over the handles' top (the ready hand 4 cm over it passed 0.8 cm low, SONIC's sag,
            # and pushed the cart 13 mm). Whatever the stance, the raised hand rides ahead and right of
            # the body along the walk in, which comes from the east past the handle (raised only over a handle end at
            # the stance, the fingers brushed the east handle on the way in, 9 of 34).
            # Raised, the hand sits at the top edge of the head camera's image and the wrist bends 38-49 deg to reach
            # the barrel from it, so the walk's last ready_lower_from_m lower it to the ready pose: the
            # pre-grasp itself, which the cameras see and the grasp starts from.
            lowest = float((points_h @ r.T + p)[:, 2].min())
            p_pass = p + [0., 0., max(0., CART_HANDLE_TOP_Z + READY_PASS_CLEAR_M - lowest)]
            hand_clear = min(self._cart_clearance(points_h @ r.T + q_, cart) for q_ in (p, p_pass))
            row = dict(cost=candidate.cost, approach_deg=math.degrees(math.atan2(*candidate.approach[1::-1])),
                       hand_m=p.tolist(), pass_m=p_pass.tolist(), hand_clear_m=hand_clear)
            tried.append(row)
            if hand_clear < 0.:
                continue
            # the arm a person takes at the ready pose and at the grasp (wrist deviation, flexion, elbow out): the
            # first ranked candidate held the wrist 0.95 rad deviated and 1.13 rad flexed
            sol, _, _, natural = natural_arm_ik(kin, root, body, names, hand, p, r, starts=READY_STARTS)
            at_grasp = natural_arm_ik(kin, root, body, names, hand, np.asarray(candidate.hand_pose[:3], float),
                                      quat_xyzw_to_rotation(candidate.hand_pose[3:]), starts=READY_STARTS)
            raised = not np.allclose(p_pass, p)
            at_pass = natural_arm_ik(kin, root, body, names, hand, p_pass, r, starts=READY_STARTS) if raised \
                else (sol, None, None, natural)
            if sol is None or at_grasp[0] is None or at_pass[0] is None:
                continue
            arm_clear = min(self._cart_clearance(self._arm_points(kin, root, body, names, hand, pose), cart)
                            for pose in (sol, at_grasp[0], at_pass[0]))
            row['arm_clear_m'] = arm_clear
            if arm_clear < 0.:
                continue
            row.update(ready_cost=natural['cost'], grasp_cost=at_grasp[3]['cost'], ready=natural,
                       grasp=at_grasp[3], pass_pose=at_pass[3], raised=raised,
                       in_view=[self._hand_in_view(kin, root, body, names, hand, pose) for pose in (sol, at_grasp[0])],
                       in_view_margin=[self._hand_in_view(kin, root, body, names, hand, pose, HAND_VIEW_MARGIN_PX)
                                       for pose in (sol, at_grasp[0])])
            # the most natural arm (ready, grasp and pass poses: one episode walked in with the wrist bent 46 deg
            # in a pass pose the key ignored) among those the cameras see at both poses (first with
            # HAND_VIEW_MARGIN_PX to spare: the executed reach sat up to 20 px right of the planned pose);
            # without one, the most natural
            key = (not all(row['in_view_margin']), not all(row['in_view']),
                   natural['cost'] + at_grasp[3]['cost'] + at_pass[3]['cost'])  # the pass pose is seen walking in
            if best is None or key < best[0]:
                best = (key, sol, candidate, float(p[2] - candidate.pregrasp_pose[2]), at_pass[0], raised)
        if best is None:
            return None, dict(candidates=tried)
        if best[0][1]:
            self._notice('no ready pose with the whole hand in the head or chest image at the ready pose and the grasp: '
                         'the most natural one')
        q, q_pass = body.copy(), body.copy()
        for name, value in best[1].items():
            q[names.index(name)] = value
        for name, value in best[4].items():
            q_pass[names.index(name)] = value
        self._approach_hint = np.array([best[2].approach, best[2].thumb_axis], float)
        self._ready_offsets = (back_m, best[3])  # the ready pose's back-off and rise, as the first grasp's pre-grasp
        return (q, q_pass), dict(candidates=tried, chosen_approach_deg=math.degrees(math.atan2(*best[2].approach[1::-1])),
                                 raised_for_handles=bool(best[5]))

    def _ready_arm_real(self, hand, label, point, axis, yaw, back_m, up_m, left_m=0., anchor_offset_m=(0., 0.)):
        """pick_walk.ready_mode 'real': the real operator's arm at the close (expert.real_arms.grasp_<hand>, the
        median of 30 demos) anchors the pick. The stance is where that arm's thumb-index web sits on the grasp point
        (the pelvis-to-hand geometry of the real close kept), the grasp candidate is the one nearest the real hand's
        approach and thumb axis, and the ready arm is the IK solution from the real reach arm
        (expert.real_arms.reach_<hand>) onto that candidate's pre-grasp (``back_m`` before and ``up_m`` over the
        grasp). The hand rides in at the ready pose; raised over the cart's handle ends only where the walk's last
        raise_from_m would lay it over one (a notice). Returns ((ready body, pass body), info, stance_xy), or
        (None, info, stance_xy) without an IK solution."""
        from humanoid_newton.expert.grasp_pose import cylinder_grasp_candidates, quat_xyzw_to_rotation
        from humanoid_newton.expert.hand_frames import THUMB_OPPOSED_RAD, web_frame
        expert = self.config['expert']
        names = list(self.robot.names)
        kin = getattr(self, '_arm_kinematics', None) or ArmKinematics()
        self._arm_kinematics = kin
        base = np.asarray(self.robot.obs['floating_base_pose'], float)
        quat = Rotation.from_euler('z', yaw).as_quat(scalar_first=True)
        frame = web_frame(hand, expert['object_radius_m'], THUMB_OPPOSED_RAD)
        support = float(object_geometry(self, label)['base'][2])
        cart = self._cart_box()
        points_h = frame.open_hand_points_h
        link = f'{hand}_hand_base_link'
        stand = np.asarray(self._stand_body, float).copy()
        # pick_walk.ready_waist_yaw_rad: the waist turned towards the grasping hand at the ready pose and the
        # grasp, the arm re-solved for the same hand pose: the hand moves towards the head image's centre
        # (turn the body to keep the hand in view). Without it SONIC's sagging arm pushed the hand out of the
        # image's bottom-right corner in 32-41 of 87-90 grasp frames with the waist at the stand's yaw.
        waist = self.config['expert']['pick_walk'].get('ready_waist_yaw_rad')
        if waist is not None:
            stand[names.index('waist_yaw_joint')] = float(waist)
        close_body = self._real_arm_body(stand, 'grasp')
        reach_body = self._real_arm_body(stand, 'reach')
        # the real close arm with the pelvis at the origin facing yaw: its web origin and axes in world orientation
        kin.set(np.r_[0., 0., base[2], quat], dict(zip(names, close_body)))
        hb_p, hb_r = kin.body_pose(link)
        hint = np.array([hb_r @ frame.approach_h, hb_r @ frame.axis_h], float)
        stance = np.asarray(point[:2], float) - (hb_p + hb_r @ frame.origin_h)[:2]
        best, candidates = None, 0
        for _ in range(2):  # the stance where the real hand base meets the chosen candidate's; re-ranked once there
            root = np.r_[stance, base[2], quat]
            kin.set(root, dict(zip(names, close_body)))
            shoulder = kin.body_pose(f'{hand}_shoulder_pitch_link')[0]
            feasible = [c for c in cylinder_grasp_candidates(frame, point, axis, shoulder=shoulder, pelvis=root[:3],
                                                             pelvis_yaw_rad=yaw, pregrasp_back_m=back_m,
                                                             support_z=support) if c.feasible]
            candidates = len(feasible)
            if not feasible:
                return None, dict(mode='real', candidates=0), stance
            best = max(feasible, key=lambda c: float(c.approach @ hint[0] + c.thumb_axis @ hint[1]))
            stance = stance + (np.asarray(best.hand_pose[:2], float) - kin.body_pose(link)[0][:2])
        # anchor_offset_m (ahead, left in the heading frame): the stance that far back / right of the real anchor, so
        # the hand at the close stands that much further ahead / left of the pelvis than the real median (the real
        # spread: x +0.21..+0.29, y -0.27..-0.17 at the close); the sim's head camera loses a hand nearer than about
        # 0.17 m ahead, and the ready hand must stand back from the barrel (no straddle at the stop)
        ahead = np.array([math.cos(yaw), math.sin(yaw)])
        left = np.array([-ahead[1], ahead[0]])
        stance = stance - anchor_offset_m[0]*ahead - anchor_offset_m[1]*left
        root = np.r_[stance, base[2], quat]
        # the ready hand: back_m before the grasp along the hand's approach, left_m towards the body's midline (across
        # the approach, horizontal) and up_m over it. At 3 cm before the grasp the open fingers already
        # straddle the barrel at the stop, and the walk's 5 cm stop scatter plus the arm's lowering swept them into it
        # (barrel pushed 22 cm); the real operator corrects by eye before closing in. From a safe ready pose (the
        # fingertips clear of the barrel, in the head image) the closed-loop transit does that correction.
        across = np.cross([0., 0., 1.], best.approach)
        across = across/max(1e-9, np.linalg.norm(across))  # horizontal, to the left of the approach
        p = np.asarray(best.pregrasp_pose[:3], float) + left_m*across + [0., 0., up_m]
        r = quat_xyzw_to_rotation(best.pregrasp_pose[3:])
        grasp_p, grasp_r = np.asarray(best.hand_pose[:3], float), quat_xyzw_to_rotation(best.hand_pose[3:])
        info = dict(mode='real', candidates=candidates, stance_m=stance.tolist(),
                    chosen_approach_deg=math.degrees(math.atan2(*best.approach[1::-1])),
                    real_approach_deg=math.degrees(math.atan2(*hint[0][1::-1])), hand_m=p.tolist(),
                    real_hand_m=(kin.body_pose(link)[0]).tolist(), grasp_hand_m=grasp_p.tolist())
        solved = []
        for body, goal_p, goal_r, what in ((reach_body, p, r, 'ready'), (close_body, grasp_p, grasp_r, 'grasp')):
            # from the real arm as the start, and the most natural arm from random starts where the real-start
            # solution bends the wrist (a 12 cm back-off from the real reach arm: wrist pitch -0.5..-0.8 rad, offline)
            sol, ep, er, natural = natural_arm_ik(kin, root, body, names, hand, goal_p, goal_r, starts=1)
            if sol is None or natural['cost'] > READY_REAL_COST_MAX:
                alt = natural_arm_ik(kin, root, body, names, hand, goal_p, goal_r, starts=READY_STARTS)
                if alt[0] is not None and (sol is None or alt[3]['cost'] < natural['cost']):
                    if sol is None:
                        self._notice(f'the real {what} arm does not reach the {what} pose: the most natural arm instead')
                    sol, ep, er, natural = alt
            info[what] = dict(natural, position_m=ep, rotation_rad=er) if sol is not None else None
            solved.append(sol)
        if solved[0] is None or solved[1] is None:
            return None, info, stance
        sol, at_grasp = solved
        info['hand_clear_m'] = self._cart_clearance(points_h @ r.T + p, cart)
        info['arm_clear_m'] = min(self._cart_clearance(self._arm_points(kin, root, reach_body, names, hand, pose), cart)
                                  for pose in (sol, at_grasp))
        info['in_view'] = [self._hand_in_view(kin, root, reach_body, names, hand, pose) for pose in (sol, at_grasp)]
        info['in_view_margin'] = [self._hand_in_view(kin, root, reach_body, names, hand, pose, HAND_VIEW_MARGIN_PX)
                                  for pose in (sol, at_grasp)]
        if info['hand_clear_m'] < 0. or info['arm_clear_m'] < 0.:
            self._notice(f"the real-anchored ready arm is {-100*min(info['hand_clear_m'], info['arm_clear_m']):.1f} cm "
                         'under the cart clearance at the stance')
        if not all(info['in_view']):
            self._notice('the real-anchored ready or grasp arm is not wholly in the head or chest image')
        # the pass pose: the ready hand swept back along the walk's last raise_from_m must clear the cart's handle
        # ends (the real hand rides in as it is; the raise is the fallback, with the notice)
        pick = expert['pick_walk']
        along = np.asarray(self.robot.pelvis_pose()[0][:2], float) - stance
        along = along/max(1e-6, np.linalg.norm(along))
        hand_points = points_h @ r.T + p
        sweep = min(self._cart_clearance(hand_points + np.r_[d*along, 0.], cart)
                    for d in np.linspace(0., pick.get('raise_from_m', .25), 6))
        lowest = float(hand_points[:, 2].min())
        raise_m = max(0., CART_HANDLE_TOP_Z + READY_PASS_CLEAR_M - lowest) if sweep < 0. else 0.
        if sweep < 0.:
            self._notice(f'the real-anchored ready hand would pass {-100*sweep:.1f} cm into the cart handle clearance '
                         'on the walk in: raised over it, lowered at the stop')
        # pick_walk.pass_raise_min_m: the walking arm sags and swings under SONIC's steps (the fingers
        # of a ready hand planned 5.6 cm over the north rim reached 4 cm under its top at the arrival, 10 mm into it),
        # so the hand rides in at least this much higher and comes down once the walk has stopped
        raise_m = max(raise_m, float(pick.get('pass_raise_min_m', 0.)))
        p_pass, raised = p + [0., 0., raise_m], raise_m > 0.
        at_pass = natural_arm_ik(kin, root, reach_body, names, hand, p_pass, r, starts=1)[0] if raised else sol
        if at_pass is None:
            at_pass = sol
        info.update(pass_sweep_clear_m=sweep, raised_for_handles=raised)
        q, q_pass = np.asarray(reach_body, float).copy(), np.asarray(reach_body, float).copy()
        for name, value in sol.items():
            q[names.index(name)] = value
        for name, value in at_pass.items():
            q_pass[names.index(name)] = value
        self._approach_hint = np.array([best.approach, best.thumb_axis], float)
        # with left_m 0 the ready pose is the first grasp's pre-grasp (pregrasp_at_ready); offset, the grasp's own
        # pre-grasp (grasp.pregrasp_back_m / pregrasp_up_m) is reached by the transit
        self._ready_offsets = (back_m, up_m) if not left_m else None
        info['ready_left_m'] = left_m
        return (q, q_pass), info, stance

    def _free_arm(self) -> dict:
        """The free arm's joints (left-arm values; mirrored for a right free arm): expert.free_arm (the real
        operator's raised left arm during the carry) or FREE_ARM (hanging at the side)."""
        return dict(self.config['expert'].get('free_arm') or FREE_ARM)

    def _empty_open_cmd(self):
        """The emptied hand's open command after the release: the vendor open hand, or the thumb kept opposed with
        expert.real_arms (the real teleop hand never rotates the thumb out)."""
        return OPEN_THUMB_OPPOSED if self.config['expert'].get('real_arms') else HAND_OPEN

    def _open_cmd(self):
        """The open-hand command of the free hands on the walks: the thumb opposed with expert.real_arms (the real
        teleop hand reads thumb rotation 0 in every frame), else the vendor open hand."""
        return OPEN_THUMB_OPPOSED if self.config['expert'].get('real_arms') else None

    def _real_arm_body(self, body, phase: str) -> np.ndarray:
        """``body`` (29 joints) with both arms at expert.real_arms[<phase>_left / _right] (7 joints each, the real
        medians of 30 demos at that phase; a side missing keeps the body's)."""
        names = list(self.robot.names)
        q = np.asarray(body, float).copy()
        real = self.config['expert']['real_arms']
        for side in ('left', 'right'):
            pose = real.get(f'{phase}_{side}')
            if pose:
                for joint, value in pose.items():
                    q[names.index(f'{side}_{joint}_joint')] = float(value)
        return q

    def _stand_arms(self, goal, seconds: float, key: str = 'real_arms_start') -> None:
        """Standing (planner mode 0), the upper body moves to ``goal`` over ``seconds`` and both hands take the
        thumb-opposed open command; the measured standing body is updated to the result."""
        robot = self.robot
        robot.set_hands(left=OPEN_THUMB_OPPOSED, right=OPEN_THUMB_OPPOSED)
        arm = self._arm_ramp(goal, seconds, after=lambda: True)
        facing = heading_vector(robot.yaw())
        for _ in range(_periods(self, seconds + .3)):
            row = arm(0.)
            robot.command(mode=0, facing=facing, upper_body=row, upper_body_velocity=np.zeros(len(row)))
            self.control_period(1)
        self.record[key] = dict(seconds=seconds)

    @staticmethod
    def _hand_in_view(kin, root, body, names, hand, sol, margin_px: float = 0.) -> bool:
        """Whether the head or the chest camera sees the whole hand (its wrist and hand bodies) of ``sol``, every
        point at least ``margin_px`` inside the image's edges."""
        from humanoid_newton.rendering.robot_cameras import points_in_image
        kin.set(root, {**dict(zip(names, body)), **sol})
        model = kin.model
        links = [f'{hand}_wrist_yaw_link'] + [model.body(i).name for i in range(model.nbody)
                                              if model.body(i).name.startswith(f'{hand}_hand')]
        points = np.array([kin.body_pose(name)[0] for name in links])
        torso_p, torso_R = kin.body_pose('torso_link')
        for view in HAND_VIEWS:
            uv, inside = points_in_image(points, torso_p, torso_R, view, HAND_VIEW_SIZE)
            if inside.all() and (uv.min(axis=0) >= margin_px).all() and (uv.max(axis=0) <= np.subtract(HAND_VIEW_SIZE, margin_px)).all():
                return True
        return False

    @staticmethod
    def _arm_points(kin, root, body, names, hand, sol) -> np.ndarray:
        """World points along the arm (elbow, wrist, the upper arm's and forearm's middles) of ``sol``."""
        kin.set(root, {**dict(zip(names, body)), **sol})
        shoulder, elbow, wrist = (kin.body_pose(f'{hand}_{link}_link')[0]
                                  for link in ('shoulder_pitch', 'elbow', 'wrist_yaw'))
        return np.array([elbow, wrist, (shoulder + elbow)/2, (elbow + wrist)/2])

    @staticmethod
    def _cart_clearance(points, cart) -> float:
        """The least height margin of ``points`` (world) over the cart's frame box (``cart``: _cart_box): over its
        handle ends (CART_HANDLE_ZONE_M of each end along x) at least CART_HANDLE_CLEAR_M over the handle's top,
        elsewhere READY_RIM_CLEAR_M over the top rim; points outside the box count as clear (inf if none over it).
        The handle: the forward reach from the cart's east end laid the forearm over its handle (top 0.874 m) and
        pushed the cart 18 cm."""
        rel = np.asarray(points, float)[:, :2] - cart[0]
        over = np.all(np.abs(rel) <= cart[1] + CART_BOX_MARGIN_M, axis=1)
        if not over.any():
            return math.inf
        ends = np.abs(rel[over, 0]) >= cart[1][0] - CART_HANDLE_ZONE_M
        need = np.where(ends, CART_HANDLE_TOP_Z + CART_HANDLE_CLEAR_M, CART_RIM_Z + READY_RIM_CLEAR_M)
        return float((np.asarray(points, float)[over, 2] - need).min())

    def _cart_box(self):
        """The cart frame's centre and half extents along room x and y (asset frame_m about its root), measured."""
        start = np.asarray(self.scene.body_q(), float)
        row = self.reward._rows(CART)[0]
        return start[row, :2].copy(), np.array([CART_HALF_M[0], CART_HALF_M[1]])

    def _stance_pick_and_turn(self, hand, label) -> None:
        """The stance pick (no expert.pick_walk): walk to a stance facing the cart, grasp, draw
        back, step back, turn to the bin, lower the carry, walk to the bin."""
        expert = self.config['expert']
        self.stage = 'walk_to_cart'
        for key in ('pick_approach', 'pick_stance'):
            stance = expert[key]
            speed = stance.get('speed_mps', expert['speed_mps'])
            self.record[f'walk_to_{key}'] = walk_to(self, stance['xy_m'], stance['yaw_deg'], speed,
                                                    radius_m=stance.get('radius_m'),
                                                    yaw_tol_deg=stance.get('yaw_tol_deg'),
                                                    max_walks=stance.get('max_walks', 3),
                                                    coast_s=stance.get('coast_s', COAST_S),
                                                    face_travel=key == 'pick_approach', open_cmd=self._open_cmd())
        # SONIC once did not step from the waypoint (the approach walk's residual speed met the 0.9 s coast
        # prediction at once): the pelvis stood 11 cm short, the hand reached 0.5 m and tipped the barrel over
        # Straight steps along the heading only: a sideways one next to the cart lurched
        # into it.
        self._stance_corrections(expert['pick_stance'], 'walk_to_pick_stance', (), short_only_m=PICK_SHORT_M,
                                 aim_short_m=PICK_AIM_SHORT_M)
        self._grasp_with_retries(hand, label)
        self.stage = 'carry_pose'
        self.record['carry'] = self._draw_back(hand, label, expert['carry'])
        self.stage = 'step_back'
        back = expert['pick_approach']  # facing the cart, out of its footprint before turning with the can
        self.record['step_back'] = walk_to(self, back['xy_m'], back['yaw_deg'], expert['speed_mps'],
                                           radius_m=back.get('radius_m'), max_walks=back.get('max_walks', 3),
                                           holding=(hand,), face_travel=False, open_cmd=self._open_cmd())
        # Turned towards the bin in place first, the can still drawn back (0.36 m from the pelvis, its arc 14 cm
        # off the cart's south rim), then lowered, then the walk facing the bin: lowered before the turn, the can
        # stood 6 cm off the rim and the turn swept it along the rim (cart moved 6.8 mm);
        # walking faces the stance's heading, so no turn at its end drifts the stance.
        stance = expert['bin_stance']
        self.stage = 'turn_to_bin'
        self.record['turn_to_bin'] = turn_to(self, stance['yaw_deg'], self.config['success']['yaw_tol_deg'],
                                             holding=(hand,), rate_deg_s=expert.get('turn_rate_deg_s'))
        self.stage = 'lower_carry'
        self.record['walk_carry'] = self._walk_carry(hand, label, expert['walk_carry'])
        self.stage = 'walk_to_bin'
        aim = np.add(stance['xy_m'], stance.get('aim_offset_m', (0., 0.)))  # SONIC's sideways shortfall
        self.record['walk_to_bin'] = walk_to(self, aim, stance['yaw_deg'], expert['speed_mps'],
                                             radius_m=stance.get('radius_m'), holding=(hand,),
                                             max_walks=stance.get('max_walks', 3),
                                             coast_s=stance.get('coast_s', COAST_S), face_travel=False, open_cmd=self._open_cmd())

    def _stance_corrections(self, stance, key, holding, short_only_m=None, aim_short_m=0., turn=None) -> None:
        """Short straight steps along the stance's heading while the pelvis stands more than STANCE_ALONG_M ahead of
        or behind it (the walk's record ``key`` is updated; ``holding``: walk_to's holding hands). At the press
        stance the turn at the end of the walk drifts the pelvis (45 deg turned in place, from 4.6 to 13.6 cm off),
        and the press from 13 cm back left the toe 1 mm short of the plate. Sideways it
        stays: the press plans from the measured stance (its foot lands on the pedal's line in the world), while
        SONIC's sideways steps re-centre the pelvis between the feet after the stop and two corrections took it from 8
        to 16.5 cm off, out of the press's reach. ``short_only_m``: steps only towards a stance the pelvis
        stands more than this short of, aimed ``aim_short_m`` short of it (the pick stance before the cart: SONIC's
        smallest step overshot a 4.6 cm correction by 7.6 cm into the cart and moved it 2.9 cm, while
        the grasp reaches from a few cm short). The stance's ``along_tol_m`` replaces STANCE_ALONG_M. ``turn`` (the bin
        walk's settings with ``turn_after_corrections``): the walk ended without its in-place turn; each correction
        faces the stance heading as it steps (settled ``settle_s``), and the robot turns in place only after them,
        if still outside ``yaw_tol_deg`` (correction every ``turn_step_s``, done after ``turn_calm_s`` standing).
        A stance with ``support_step`` leaves the support ankle's limit to _step_support_back."""
        expert = self.config['expert']
        heading = np.array([math.cos(math.radians(stance['yaw_deg'])), math.sin(math.radians(stance['yaw_deg']))])
        tolerance = stance.get('along_tol_m', STANCE_ALONG_M)
        corrections = []
        for _ in range(STANCE_CORRECTIONS):
            pelvis = np.asarray(self.robot.pelvis_pose()[0][:2], float)
            along = float((np.asarray(stance['xy_m'], float) - pelvis) @ heading)
            close = 0. if stance.get('support_step') else self._support_ankle_excess(stance, heading)
            if close > 0.:  # the support foot too near the bin: back by the excess and the margin
                along = min(along, -(close + stance.get('support_ankle_margin_m', 0.)))
            elif (along <= short_only_m) if short_only_m is not None else abs(along) <= tolerance:
                break
            corrections.append(dict(self.record[key], along_m=along))
            late = bool(turn and turn.get('turn_after_corrections'))
            self.record[key] = walk_to(self, pelvis + (along - aim_short_m)*heading, stance['yaw_deg'],
                                       expert['speed_mps'],
                                       radius_m=tolerance, holding=holding, max_walks=1, face_travel=False,
                                       **(dict(final_turn=False, settle_s=turn.get('settle_s', SETTLE_S)) if late
                                          else {}), open_cmd=self._open_cmd())
        if turn and turn.get('turn_after_corrections'):
            error = math.degrees(wrap_angle(math.radians(stance['yaw_deg']) - self.robot.yaw()))
            self.record[key]['yaw_before_turn_deg'] = error
            if abs(error) > turn['yaw_tol_deg']:
                self.record[key]['yaw_error_deg'] = turn_to(
                    self, stance['yaw_deg'], turn['yaw_tol_deg'], holding=holding,
                    timeout_s=turn.get('turn_timeout_s', TURN_TIMEOUT_S), step_s=turn.get('turn_step_s', TURN_STEP_S),
                    calm_s=turn.get('turn_calm_s', CALM_S))
        pelvis = np.asarray(self.robot.pelvis_pose()[0][:2], float)
        offset = np.asarray(stance['xy_m'], float) - pelvis
        self.record[key].update(before_corrections=corrections, along_m=float(offset @ heading),
                                across_m=float(offset @ np.array([-heading[1], heading[0]])))

    def _support_ankle_excess(self, stance, heading) -> float:
        """How far (m, along the stance's heading) the right (support) ankle stands past ``stance.support_ankle_max_m``
        (its position along the heading, world), or 0. By the right ankle's x at the press (125 episodes):
        from x < -4.757 the press tipped the bin or missed in 92-96 % of the episodes, from
        -4.757..-4.728 in 44-48 %, from further back in 0-12 % (the knee and the hip come over the bin's front wall as the
        weight goes forward; correlation with the pelvis's x weaker, with the left ankle's none)."""
        if stance.get('support_ankle_max_m') is None:
            return 0.
        kin = getattr(self, '_arm_kinematics', None) or ArmKinematics()
        self._arm_kinematics = kin
        kin.set(np.asarray(self.robot.obs['floating_base_pose'], float),
                dict(zip(self.robot.names, np.asarray(self.robot.obs['body_q'], float))))
        ankle = np.asarray(kin.body_pose('right_ankle_roll_link')[0][:2], float)
        return max(float(ankle @ heading) - stance['support_ankle_max_m'], 0.)

    def _step_support_back(self, stance) -> dict | None:
        """The right (support) ankle stepped back to ``support_ankle_margin_m`` behind the stance's
        ``support_ankle_max_m``, aimed ``support_step_overshoot_m`` further (SONIC lands a streamed step short), in one
        short streamed step (_stream_foot_step) when the walk left it past the limit; None when it stands behind it.
        The walk's back-off (_stance_corrections) did not move the foot: a back-off within the walk's 3.5 cm radius is
        no walk at all, SONIC's sway took a slightly longer one's pelvis into the radius without a step, and a longer
        one backed up to 25 cm for 8 cm (19 of 106 first presses started with the support ankle
        4.66-4.84 along the heading, 3 of them opened the lid)."""
        heading = np.array([math.cos(math.radians(stance['yaw_deg'])), math.sin(math.radians(stance['yaw_deg']))])
        excess = self._support_ankle_excess(stance, heading)
        if excess <= 0.:
            return None
        kin = self._arm_kinematics  # set to the measured pose by _support_ankle_excess
        ankle = kin.body_pose('right_ankle_roll_link')[0]
        back = excess + stance.get('support_ankle_margin_m', 0.) + stance.get('support_step_overshoot_m', 0.)
        aim = ankle[:2] - back*heading
        record = dict(right_ankle_before=ankle.tolist(), excess_m=excess, aim_x_m=float(aim[0]))
        worst, solve = self._stream_foot_step(kin, 'right', float(aim[0]), float(ankle[1]), 'support_', 'support step')
        kin.set(self.robot.obs['floating_base_pose'], dict(zip(self.robot.names, self.robot.obs['body_q'])))
        return dict(record, right_ankle_after=kin.body_pose('right_ankle_roll_link')[0].tolist(),
                    excess_after_m=self._support_ankle_excess(stance, heading), ik_worst=worst, **solve)

    def _grasp_with_retries(self, hand, label, overrides=None) -> None:
        """expert.grasp; after a failed attempt that left the waste upright on the cart and the cart in place, the hand
        opens, backs off RETREAT_M from the waste and the grasp plans again from the measured state (a person
        re-aims the same way). At most expert.grasp_retries more attempts; then the last failure stands.
        ``overrides`` replaces expert's grasp settings (expert.pick_walk.grasp)."""
        expert = {**self.config['expert'], **(overrides or {})}
        retries = int(expert.get('grasp_retries', 0))
        attempts = self.record['grasp_attempts'] = []
        for k in range(retries + 1):
            record = {}
            attempts.append(record)
            first = {}
            if k == 0 and expert.get('pregrasp_at_ready') and getattr(self, '_ready_offsets', None):
                # the arm raised on the way in already holds the pre-grasp: no transit to a nearer one
                first = dict(pregrasp_back_m=self._ready_offsets[0], pregrasp_up_m=self._ready_offsets[1])
            try:
                grasp(self, label, hand, object_radius_m=expert.get('object_radius_m'), other_open_cmd=self._open_cmd(),
                      grasp_height_m=expert['grasp_height_m'], lift_m=expert['lift_m'],
                      approach_speed_mps=expert['approach_speed_mps'], approach_pause_m=expert['approach_pause_m'],
                      correct_gain=expert['correct_gain'], correct_every=expert['correct_every'],
                      pause_settle_s=expert.get('pause_settle_s', PAUSE_SETTLE_S),
                      lift_speed_mps=expert.get('lift_speed_mps'), lift_settle_s=expert.get('lift_settle_s'),
                      push_stop_m=expert.get('push_stop_m'), close_s=expert.get('close_s', CLOSE_S),
                      pregrasp_back_m=first.get('pregrasp_back_m', expert.get('pregrasp_back_m', PREGRASP_BACK_M)),
                      approach_hint=getattr(self, '_approach_hint', None),
                      slide_settle_s=expert.get('slide_settle_s', 0.),
                      pregrasp_up_m=first.get('pregrasp_up_m', expert.get('pregrasp_up_m', 0.)),
                      transit_settle_s=expert.get('transit_settle_s'),
                      slide_from_plan=expert.get('slide_from_plan', False), reaim_steps=expert.get('reaim_steps', 0),
                      hold_s=expert.get('hold_s', GRASP_HOLD_S), transit_line_mps=expert.get('transit_line_mps'),
                      slide_path_gain=expert.get('slide_path_gain'),
                      transit_seed=getattr(self, '_transit_seed', None) if k == 0 else None,
                      rebias_slide=expert.get('rebias_slide', False), open_loop=expert.get('open_loop', False),
                      deep_m=expert.get('deep_m', 0.), close_cmd=expert.get('close_cmd'),
                      transit_min_s=expert.get('transit_min_s'),
                      lift_natural=expert.get('lift_natural', False),
                      record=record)
                self.record['grasp'] = record
                return
            except ExpertFailure as error:
                record['failure'] = str(error)
                state = self._waste_state()
                record['after'] = state
                if k == retries or not state['recoverable']:
                    raise
                self._notice(f'grasp attempt {k + 1} failed ({error}); the hand backs off and plans again')
                self.stage = 'regrasp_back_off'
                record['back_off'] = self._back_off(hand, label)

    def _waste_state(self) -> dict:
        """The waste upright (axis within RECOVER_TILT_DEG of vertical) and still on the cart's top tier, the cart
        within RECOVER_CART_M of its start: a further grasp attempt cannot spoil an episode that is still clean."""
        geometry = object_geometry(self, self.config['expert']['object'])
        tilt = math.degrees(math.acos(min(1., abs(float(geometry['axis'][2])))))
        base_z = float(geometry['base'][2])
        start = np.asarray(self.reward._start_body_q(), float)
        now = np.asarray(self.scene.body_q(), float)
        cart = max(float(np.linalg.norm(now[i, :3] - start[i, :3])) for i in self.reward._rows(CART))
        recoverable = tilt <= RECOVER_TILT_DEG and abs(base_z - CART_TOP_Z) <= .01 and cart <= RECOVER_CART_M
        return dict(tilt_deg=tilt, base_z_m=base_z, cart_moved_m=cart, recoverable=bool(recoverable))

    def _back_off(self, hand, label) -> dict:
        """Open the hand in the grasp preshape and move it RETREAT_M straight away from the waste's axis
        (horizontally), keeping its orientation."""
        self.robot.set_hands(**{hand: OPEN_THUMB_OPPOSED})
        self.control_period(_periods(self, RETREAT_OPEN_S))
        position, rotation = _hand_pose_world(self, hand)
        base, _ = self._waste_axis()
        away = np.r_[position[:2] - base[:2], 0.]
        away /= max(float(np.linalg.norm(away)), 1e-9)
        goal = position + RETREAT_M*away
        line = plan_line(self, hand, pose7(goal, rotation), start_pose=pose7(position, rotation),
                         speed_mps=CARRY_SPEED_MPS, exclude_bodies=object_bodies(self, label), clearance_m=0.)
        if not line.success:
            raise ExpertFailure(f'back-off of the {hand} hand not planned: {line.status}')
        return execute_reach(self, line, gain=self.config['expert']['correct_gain'],
                             correct_every=self.config['expert']['correct_every'])

    def _draw_back(self, hand, label, carry) -> dict:
        """Straight line of the holding hand to the carry pose: the can's base ``carry['forward_m']`` ahead of the
        pelvis and ``carry['lateral_m']`` to its left (heading frame) at its present height, its axis kept vertical
        (the hand pose from expert.whole_body.arm_ik on the measured body); the held can is left out of the line's
        collision world."""
        robot, names = self.robot, list(self.robot.names)
        kin = getattr(self, '_arm_kinematics', None) or ArmKinematics()
        self._arm_kinematics = kin
        rise = CART_TOP_Z + self.config['expert']['lift_m'] - self._waste_axis()[0][2]
        if rise > DRAW_BACK_RISE_M:
            # Up to the lift's height before drawing back, as a person clears the tray's rim first: lift_check's
            # 8 cm lift ended 4 cm up (SONIC's arm sags), the draw back sagged 3 cm more, and the can's base dragged
            # over the cart's rim, which moved 3.4 cm.
            p, r = _hand_pose_world(self, hand)
            up = plan_line(self, hand, pose7(p + [0., 0., rise], r), start_pose=pose7(p, r), speed_mps=CARRY_SPEED_MPS,
                           exclude_bodies=object_bodies(self, label), clearance_m=0.)
            if up.success:
                execute_reach(self, up, gain=self.config['expert']['correct_gain'],
                              correct_every=self.config['expert']['correct_every'], settle_s=LIFT_SETTLE_S)
            else:
                self._notice(f'rise of {100*rise:.1f} cm before the draw back not planned: {up.status}')
        root, body = np.asarray(robot.obs['floating_base_pose'], float), np.asarray(robot.obs['body_q'], float)
        kin.set(root, dict(zip(names, body)))
        hp, hr = kin.hand_pose(hand)
        base, axis = self._waste_axis()
        base_h, axis_h = hr.T @ (base - hp), hr.T @ axis
        pelvis, yaw = root[:3], self.robot.yaw()
        ahead, left = np.array([math.cos(yaw), math.sin(yaw), 0.]), np.array([-math.sin(yaw), math.cos(yaw), 0.])
        goal = np.r_[pelvis[:2], 0.] + carry['forward_m']*ahead + carry['lateral_m']*left + [0., 0., base[2]]
        upright = Rotation.align_vectors([[0., 0., 1.]], [axis_h])[0].as_matrix()
        # the hand turned about the can's axis as a person's arm holds it there (natural_arm_ik): from arm_ik's
        # nearest pose the wrist stood 44 deg deviated and 61 deg flexed
        sol, ep, er, _ = natural_arm_ik(kin, root, body, names, hand, goal, upright, point_h=base_h, axis_h=axis_h)
        if sol is None:
            sol, ep, er = arm_ik(kin, root, body, names, hand, goal, upright, point_h=base_h, axis_h=axis_h,
                                 iterations=150)
        kin.set(root, {**dict(zip(names, body)), **sol})
        gp, gr = kin.hand_pose(hand)
        line = plan_line(self, hand, pose7(gp, gr), start_pose=pose7(*_hand_pose_world(self, hand)),
                         speed_mps=carry.get('speed_mps', CARRY_SPEED_MPS), exclude_bodies=object_bodies(self, label),
                         clearance_m=0.)
        if not line.success:
            raise ExpertFailure(f'carry move of the {hand} hand not planned: {line.status}')
        moved = execute_reach(self, line, gain=self.config['expert']['correct_gain'],
                              correct_every=self.config['expert']['correct_every'],
                              settle_s=carry.get('settle_s'))
        return dict(moved, ik_residual_m=ep, ik_axis_rad=er, can_goal_m=goal.tolist(),
                    contacts=hand_contacts(self, hand, object_bodies(self, label)))

    def _carry_solution(self, hand, carry, start=None):
        """The body (29 joints, the measured body with the holding arm by natural_arm_ik) holding the can upright with
        its base ``carry['forward_m']`` ahead of the pelvis, ``carry['lateral_m']`` to its left (heading frame) and
        ``carry['base_z_m']`` up: the pose a person holds it in (upper arm down, forearm forward, wrist straight, elbow
        out). (None, record) when no natural pose holds it. ``start`` (29 body joints): the arm the continuation starts
        from instead of the present command (a via point's solution)."""
        robot, names = self.robot, list(self.robot.names)
        kin = getattr(self, '_arm_kinematics', None) or ArmKinematics()
        self._arm_kinematics = kin
        root, body = np.asarray(robot.obs['floating_base_pose'], float), np.asarray(robot.obs['body_q'], float)
        kin.set(root, dict(zip(names, body)))
        hp, hr = kin.hand_pose(hand)
        base, axis = self._waste_axis()
        base_h, axis_h = hr.T @ (base - hp), hr.T @ axis
        yaw = robot.yaw()
        ahead, left = np.array([math.cos(yaw), math.sin(yaw), 0.]), np.array([-math.sin(yaw), math.cos(yaw), 0.])
        goal = (np.r_[root[:2], 0.] + carry['forward_m']*ahead + carry['lateral_m']*left
                + [0., 0., carry['base_z_m']])
        upright = Rotation.align_vectors([[0., 0., 1.]], [axis_h])[0].as_matrix()
        held = robot.held_command().get('upper_body')
        current = body.copy()  # the commanded arm (the measured one carries SONIC's offset): the IK's continuation start
        if held is not None:
            from humanoid_newton.env.robot import UPPER_BODY
            for name, value in zip(UPPER_BODY, held[0]):
                current[names.index(name)] = value
        if start is not None:
            current = np.asarray(start, float).copy()
        arm = arm_joint_names(hand)
        q_now = np.array([current[names.index(n)] for n in arm])
        # The arm the hand reaches the carry from: the continuation of the present arm (one start, from it) unless it
        # is clearly less natural; a multi-start solution far from the present arm in joint space swings the arm on
        # the way (a natural solution with the shoulder pitched -2.2 rad lifted the barrel 0.45 m
        # over the head on the walk off in 1 of 4-5 episodes).
        cont = natural_arm_ik(kin, root, current, names, hand, goal, upright, point_h=base_h, axis_h=axis_h, starts=1)
        multi = natural_arm_ik(kin, root, current, names, hand, goal, upright, point_h=base_h, axis_h=axis_h)
        def jump(result):
            return float(np.abs(np.array([result[0][n] for n in arm]) - q_now).max()) if result[0] is not None else np.inf
        choice = cont
        if cont[0] is None or (multi[0] is not None and multi[3]['cost'] < cont[3]['cost'] - CARRY_CONT_COST_MARGIN
                               and jump(multi) <= CARRY_MAX_JUMP_RAD):
            choice = multi
        if choice[0] is not None and jump(choice) > CARRY_MAX_JUMP_RAD:
            choice = (None, choice[1], choice[2], choice[3])
        if choice[0] is None:
            # no natural continuation: the plain IK from the present arm (continuous by construction), accepted when it
            # reaches the goal within a small jump ('drawn back standing' in 4 of 22 fallbacks, +1-2 s at the cart)
            plain, pe, pr = arm_ik(kin, root, current, names, hand, goal, upright, point_h=base_h, axis_h=axis_h,
                                   iterations=300)
            if pe < .01 and pr < .05 and jump((plain, pe, pr, None)) <= CARRY_MAX_JUMP_RAD:
                choice = (plain, pe, pr, dict(plain_ik=True))
        sol, ep, er, natural = choice
        record = dict(goal=goal.tolist(), natural=natural, ik_residual_m=ep, ik_axis_rad=er,
                      continuation=choice is cont, max_joint_jump_rad=jump(choice) if sol is not None else None)
        if sol is None:
            return None, record
        q = body.copy()
        if held is not None:  # the commanded upper body (the measured one carries SONIC's offset)
            from humanoid_newton.env.robot import UPPER_BODY
            for name, value in zip(UPPER_BODY, held[0]):
                q[names.index(name)] = value
        for name, value in sol.items():
            q[names.index(name)] = value
        return q, record

    def _walk_carry(self, hand, label, carry) -> dict:
        """The can lowered for the walk, clear of the cart, standing (_carry_solution, planned by cuRobo)."""
        q, record = self._carry_solution(hand, carry)
        if q is None:
            self._notice(f'no arm pose holds the can upright at {np.round(record["goal"], 3).tolist()}: it is carried '
                         f'as it is')
            return dict(record, moved=None)
        names = list(self.robot.names)
        sol = {n: float(q[names.index(n)]) for n in arm_joint_names(hand)}
        path = plan_joints(self, hand, sol, speed_mps=CARRY_SPEED_MPS, exclude_bodies=object_bodies(self, label),
                           clearance_m=0.)
        if not path.success:
            self._notice(f'lowering of the can not planned ({path.status}): it is carried as it is')
            return dict(record, moved=None, status=path.status)
        moved = execute_reach(self, path, gain=self.config['expert']['correct_gain'],
                              correct_every=self.config['expert']['correct_every'])
        return dict(moved, **record, can_base=self._waste_axis()[0].tolist())

    def _waste_axis(self):
        """World base point and upward unit axis of the held waste (expert.grasp.object_geometry)."""
        geometry = object_geometry(self, self.config['expert']['object'])
        return np.asarray(geometry['base'], float), np.asarray(geometry['axis'], float)

    # the press and the drop --------------------------------------------------------------------------------------

    def _press_and_drop(self, hand, label) -> None:
        """The drop over the bin, then the press under it. In the planner, the waist turns towards the bin and the
        hand lifts the can upright over the opening, aimed at drop.release_m less the shift the press will carry it
        by (_predicted_can_shift). The press is streamed with the arms and the waist held. Once the lid is open and
        the can stands over the basket the fingers let go, and the can falls in. A press that misses the pedal or
        leaves the can outside the drop window keeps it; the hand moves it by the measured miss and the foot presses
        again (PRESS_RETRIES). After the step back, the hand draws back towards the body and the waist straightens.

        SONIC held the right arm still through every streamed drop it was given,
        so the arm moves only under the planner. The can over the bin before the lid opens is a person's way too."""
        expert = self.config['expert']
        press, drop = expert['press'], expert['drop']
        robot, names = self.robot, list(self.robot.names)
        kin = getattr(self, '_arm_kinematics', None) or ArmKinematics()
        self._arm_kinematics = kin
        self.stage = 'plan_press'
        shift = self._predicted_can_shift(kin)
        goal = np.asarray(drop['release_m'], float) - np.r_[shift, 0.]
        self.stage = 'lift_over_bin'
        self.record['over_bin'] = dict(self._over_bin(hand, label, drop, goal), predicted_shift_m=shift.tolist(),
                                       goal_m=goal.tolist())
        waist_yaw = self.record['over_bin']['waist_yaw_rad']
        self.record['press'] = []
        ankle_x = press['ankle_x_m']
        for attempt in range(1 + PRESS_RETRIES):
            self.stage = 'plan_press'
            q_now = np.asarray(robot.obs['body_q'], float).copy()
            r_now = np.asarray(robot.obs['floating_base_pose'], float).copy()
            roots, bodies, phases, worst, solve = self._step_reference(
                kin, q_now, r_now, ankle_x=ankle_x, land_y=press['line_y_m'], hold_s=drop['hold_s'],
                step=press['step'], ik=press['ik'], waist_yaw_rad=waist_yaw)
            roots, bodies, phases = self._stream_step(roots, bodies, phases, worst, solve, 'press')
            release_frame = phases.index('hold') + int(round(drop['release_after_s']*50))
            lowered = self._lower_in_hold(hand, kin, bodies, phases, drop.get('lower_in_hold_m', 0.))
            if lowered is not None:
                bodies, release_frame = lowered['bodies'], max(release_frame, lowered['done_frame'])
            self.record.setdefault('press_reference', dict(
                frames=len(phases), ik_worst=worst, release_frame=release_frame, **solve,
                phases={p: [phases.index(p), len(phases) - 1 - phases[::-1].index(p)] for p in dict.fromkeys(phases)}))
            outcome = self._stream_press(hand, kin, roots, bodies, phases, release_frame)
            self.record['press'].append(dict(outcome, ankle_x_m=ankle_x, ik_worst=worst, solve=solve['solve']))
            robot.end_motion(upper_body=np.asarray(robot.obs['body_q'], float))
            if outcome['dropped'] or attempt == PRESS_RETRIES:
                break
            if outcome['lid_open']:  # the pedal pressed, the can outside the drop window: move it by the miss
                miss = np.asarray(drop['release_m'][:2], float) - np.asarray(outcome['can_base_at_hold'][:2], float)
                goal = goal + np.r_[miss, 0.]
                self._notice(f"press {attempt + 1}: the can stood {np.round(-miss, 3).tolist()} m off the basket "
                             f"centre with the lid open: the hand moves it back and the foot presses again")
                self.stage = 'shift_can'
                self._lift_can(hand, label, goal)
            else:
                # A person who misses the pedal steps again: SONIC lands the streamed foot about 10 cm short of the
                # reference's, give or take 1.8 cm whatever the stance (14 presses), against the
                # plate's 3.1 cm strip; a reference aimed deeper put the toe 7 mm past the bin front, pushed the bin
                # and jammed the lid. The can stays over the bin in the hand meanwhile.
                # The landing's offset held from one stance (three presses 1.2 cm short): the
                # next reference aims the toe at the strip's middle from where it landed.
                aim = float(np.clip(sum(PLATE_X_M)/2 - outcome['toe_x_m'], *PRESS_AIM_STEP_M))
                ankle_x += aim
                self._notice(f"press {attempt + 1}: lid {outcome['lid_at_hold_deg']:.0f} deg in the hold, toe at x "
                             f"{outcome['toe_x_m']:.3f} (plate x {PLATE_X_M[0]}..{PLATE_X_M[1]}): the foot steps "
                             f"again, aimed {100*aim:+.1f} cm")
            self.stage = 'press_again'
            self.control_period(_periods(self, PRESS_AGAIN_STAND_S))
            waist_yaw = float(robot.obs['body_q'][names.index('waist_yaw_joint')])
        self.stage = 'retract'
        self.record['retract'] = self._retract(hand, drop)

    def _press_lift_drop(self, hand, label) -> None:
        """The real robot's order (real_task/b6_garbage/garbage.mov): the foot presses with the can still held beside
        the bin, held still in space while the body shifts (_track_can); once the lid is open the hand lifts the can
        upright along a straight line in front of the open lid to over the basket,
        the fingers let go, and the arm and the waist draw back while the foot steps off (_retract_rows). Lifted from
        where the press's shift had carried it, the can met the open lid and fell out of the hand.
        The upper body goes out every
        period as the planner's upper-body command, which the delivered SONIC binary applies through streamed motion
        (expert.bimanual.play_reference): the streamed drops before this held the arm where the
        last planner command left it, so the can went over the bin before the press (_press_and_drop). A press that
        leaves the lid shut keeps the can beside the bin; the foot steps again (PRESS_RETRIES)."""
        expert = self.config['expert']
        press, drop = expert['press'], expert['drop']
        robot, names = self.robot, list(self.robot.names)
        kin = getattr(self, '_arm_kinematics', None) or ArmKinematics()
        self._arm_kinematics = kin
        self.record['press'] = []
        ankle_x = press['ankle_x_m']
        for attempt in range(1 + PRESS_RETRIES):
            self.stage = 'plan_press'
            q_now = np.asarray(robot.obs['body_q'], float).copy()
            r_now = np.asarray(robot.obs['floating_base_pose'], float).copy()
            # The reference's torso turned towards the bin as _press_and_drop's (its toe landed on the plate; from
            # the straight torso 0.5-7 cm short); the commanded waist stays standing.
            waist_yaw = float(self._stand_body[names.index('waist_yaw_joint')] + drop['waist_turn_rad'])
            roots, bodies, phases, worst, solve = self._step_reference(
                kin, q_now, r_now, ankle_x=ankle_x, land_y=press['line_y_m'], hold_s=drop['hold_s'],
                step=press['step'], ik=press['ik'], waist_yaw_rad=waist_yaw)
            roots, bodies, phases = self._stream_step(roots, bodies, phases, worst, solve, 'press')
            lift = self._plan_lift(hand, kin, roots[phases.index('hold')], bodies[phases.index('hold')])
            self.record.setdefault('press_reference', dict(
                frames=len(phases), ik_worst=worst, **solve,
                phases={p: [phases.index(p), len(phases) - 1 - phases[::-1].index(p)] for p in dict.fromkeys(phases)}))
            outcome = self._stream_press_lift(hand, kin, roots, bodies, phases, lift)
            self.record['press'].append(dict(outcome, lift={k: v for k, v in lift.items()
                                                            if k not in ('q0', 'q_beside', 'q_beside_hold', 'q1')},
                                             ankle_x_m=ankle_x, ik_worst=worst, solve=solve['solve']))
            if outcome['dropped']:
                break
            if outcome['lifted']:
                raise ExpertFailure(f"the can stood {np.round(outcome['can_base_at_hold'], 3).tolist()} with the lid "
                                    f"at {outcome['lid_at_hold_deg']:.0f} deg after the lift: not over the basket, "
                                    f"kept")
            if attempt == PRESS_RETRIES:
                raise ExpertFailure(f'the lid did not open in {1 + PRESS_RETRIES} presses')
            # A person who misses the pedal steps again (see _press_and_drop): the toe aimed at the strip's middle.
            aim = float(np.clip(sum(PLATE_X_M)/2 - outcome['toe_x_m'], *PRESS_AIM_STEP_M))
            ankle_x += aim
            self._notice(f"press {attempt + 1}: lid {outcome['lid_at_hold_deg']:.0f} deg in the hold, toe at x "
                         f"{outcome['toe_x_m']:.3f} (plate x {PLATE_X_M[0]}..{PLATE_X_M[1]}): the robot steps back "
                         f"onto the press stance and the foot steps again, aimed {100*aim:+.1f} cm")
            self.stage = 'press_again'
            self.control_period(_periods(self, PRESS_AGAIN_STAND_S))
            # A person who misses the pedal steps closer first: each step off the plate left the pelvis 2-7 cm further
            # back, and the presses from there fell 3-5 cm short.
            self._stance_corrections(expert['bin_stance'], 'walk_to_bin', (hand,))
            self.stage = 'align_foot'
            self.record.setdefault('align_again', []).append(self._align_left_foot())
        if outcome['retracted']:
            robot.set_hands(**{hand: self._empty_open_cmd()})  # the empty hand: thumb out of opposition, or opposed with real_arms
            self.record['retract'] = dict(path='in the step off', moved=outcome['retracted'])
        else:
            self.stage = 'retract'
            self.record['retract'] = self._retract(hand, drop)

    def _held_upper(self) -> np.ndarray:
        """The 29 body joints with the upper body as last commanded (the measured ones where none was)."""
        from humanoid_newton.env.robot import UPPER_BODY
        names = list(self.robot.names)
        q = np.asarray(self.robot.obs['body_q'], float).copy()
        rows = self.robot.held_command().get('upper_body')
        if rows is not None:
            for name, value in zip(UPPER_BODY, np.asarray(rows[0], float)):
                q[names.index(name)] = value
        return q

    def _plan_lift(self, hand, kin, hold_root, hold_body) -> dict:
        """The natural arm poses of the press, solved on the planner before the stream (the control loop must not pause
        while streaming; natural_arm_ik, as _lift_can, the can upright), with the waist standing: beside the bin at
        drop.beside_m from the measured stance and from the press reference's hold (``hold_root``, ``hold_body``;
        SONIC follows the streamed pelvis and legs), and over the opening at drop.release_low_m from the hold. They are
        _track_can's nominal path, so its correction takes only what the reference misses. Planned from the stance
        before the press, the correction had to take the body's 10-12 cm shift and stalled at its 0.8 rad bound
        with the can 10 cm low; with the waist commanded turned, SONIC turned it 1.5 s late and the kinematics of
        the commanded waist drove the correction the wrong way. The lift's straight
        line keeps the can's base LIFT_CAN_CLEAR_M over the rim wherever it is over the bin's box."""
        drop = self.config['expert']['drop']
        robot, names = self.robot, list(self.robot.names)
        waist = [names.index(n) for n in ('waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint')]
        q0 = self._held_upper()
        q0[waist] = self._stand_body[waist]
        root, body = np.asarray(robot.obs['floating_base_pose'], float), np.asarray(robot.obs['body_q'], float)
        kin.set(root, dict(zip(names, body)))
        hp, hr = kin.hand_pose(hand)
        base, axis = self._waste_axis()
        base_h, axis_h = hr.T @ (base - hp), hr.T @ axis
        upright = Rotation.align_vectors([[0., 0., 1.]], [axis_h])[0].as_matrix()
        beside, goal = np.asarray(drop['beside_m'], float), np.asarray(drop['release_low_m'], float)
        hold_root, hold_body = np.asarray(hold_root, float), np.asarray(hold_body, float).copy()

        def solve(point, at, joints):
            start = joints.copy()
            start[waist] = self._stand_body[waist]
            return start, natural_arm_ik(kin, at, start, names, hand, point, upright, point_h=base_h, axis_h=axis_h)

        def within_reach(point, ats, window):
            """The configured point, else the nearest of RELEASE_REACH_STEPS_M nearer the hold's pelvis and up:
            one run found no natural pose holding the can at release_low_m in 21 % of its episodes and none at
            beside_m in 6 % (the pelvis at the hold scatters with the bin stance); a person releases where the arm
            reaches. ``window``: the point must stay over the basket (_in_drop_window)."""
            toward = np.r_[hold_root[:2] - point[:2], 0.]
            toward /= max(float(np.linalg.norm(toward)), 1e-9)
            offsets = sorted({(round(a, 3), round(z, 3)) for a in RELEASE_REACH_STEPS_M for z in RELEASE_REACH_STEPS_M},
                             key=lambda o: math.hypot(*o))
            for a, z in offsets:
                candidate = point + a*toward + [0., 0., z]
                if window and not self._in_drop_window(candidate):
                    continue
                results = []
                for at, joints in ats:
                    start, (sol, ep, er, natural) = solve(candidate, at, joints)
                    if sol is None:
                        break
                    results.append((sol, ep, er, natural))
                else:
                    return candidate, results, (a, z)
            return None

        poses = {}
        for keys, point, ats, window in ((('q_beside', 'q_beside_hold'), beside,
                                          ((root, body), (hold_root, hold_body)), False),
                                         (('q1',), goal, ((hold_root, hold_body),), True)):
            found = within_reach(point, ats, window)
            if found is not None:
                moved, results, (a, z) = found
                if a or z:
                    self._notice(f'release within reach: the can held at {moved.round(3).tolist()} '
                                 f'({100*a:.0f} cm towards the body, {100*z:.0f} cm up of {point.round(3).tolist()})')
                point = moved
            else:  # a notice and the nearest pose, not a stop (fall back with a notice)
                self._notice(f'no natural arm pose holds the can upright at {point.round(3).tolist()}: nearest pose')
                results = []
                for at, joints in ats:
                    start = joints.copy()
                    start[waist] = self._stand_body[waist]
                    sol, ep, er = arm_ik(kin, at, start, names, hand, point, upright, point_h=base_h, axis_h=axis_h,
                                         iterations=150)
                    results.append((sol, ep, er, None))
            if keys[0] == 'q_beside':
                beside = point
            else:
                goal = point
            for key, (sol, ep, er, natural) in zip(keys, results):
                q = q0.copy()
                for name, value in sol.items():
                    q[names.index(name)] = value
                poses[key] = q
                poses[key.replace('q', 'ik')] = dict(residual_m=ep, axis_rad=er, natural=natural)
        kin.set(root, dict(zip(names, body)))
        centre = np.asarray(self.scene.body_pose(BIN)[0], float)
        for u in np.linspace(0., 1., 31):
            point = beside + (goal - beside)*u
            over = np.all(np.abs(point[:2] - centre[:2]) < RETRACT_BIN_HALF_M + drop['can_radius_m'])
            if over and point[2] < BIN_RIM_Z + LIFT_CAN_CLEAR_M:
                raise ExpertFailure(f'the lift passes the can {100*(point[2] - BIN_RIM_Z):.1f} cm over the rim')
        way = float(np.linalg.norm(goal - beside))
        return dict(q0=q0, **poses, base_h=base_h, axis_h=axis_h, start_m=base.tolist(), beside_m=beside.tolist(),
                    goal_m=goal.tolist(), way_m=way, n=_periods(self, max(way/LIFT_SPEED_MPS, LIFT_MIN_S)),
                    pelvis_m=root[:3].tolist(), hold_pelvis_m=hold_root[:3].tolist())

    def _track_can(self, hand, kin, track, nominal, target, freeze_bias=False) -> np.ndarray:
        """One period of the held can's Cartesian control: the upper-body command (29 joints, the legs measured) on the
        ``nominal`` natural pose plus track['delta'] (the arm's correction), which takes one damped least-squares step
        moving the commanded kinematics' can base (the measured body with the commanded arm) to
        ``target`` (world) less track['bias'], the measured can's low-passed offset from it (SONIC's arm tracking, any
        slip), with the can's axis upright. The commanded kinematics have no lag, so the step is stable; a person
        keeps a held thing still in space while the body shifts under it. ``freeze_bias``: the offset kept (the
        released can falls away from the hand)."""
        from humanoid_newton.env.robot import UPPER_BODY
        robot, names = self.robot, list(self.robot.names)
        arm_names = arm_joint_names(hand)
        arm, upper = [names.index(n) for n in arm_names], [names.index(n) for n in UPPER_BODY]
        if 'limits' not in track:  # the arm's joint range less TRACK_LIMIT_MARGIN_RAD
            track['limits'] = np.array([kin.model.joint(n).range for n in arm_names]).T + [[TRACK_LIMIT_MARGIN_RAD],
                                                                                         [-TRACK_LIMIT_MARGIN_RAD]]
        nominal = np.asarray(nominal, float)
        # The commanded arm on the measured body, waist included: SONIC turned the waist about 1.5 s after its
        # command in the press, and a kinematics with the commanded waist drove the correction the wrong way into the
        # wrist's limit.
        q = np.asarray(robot.obs['body_q'], float).copy()
        q[arm] = np.clip(nominal[arm] + track['delta'], *track['limits'])
        kin.set(robot.obs['floating_base_pose'], dict(zip(names, q)))
        p, r = kin.hand_pose(hand)
        lever = r @ track['base_h']
        point, axis = p + lever, r @ track['axis_h']
        offset = self._waste_axis()[0] - point
        if not freeze_bias:
            track['bias'] = offset if track['bias'] is None else track['bias'] + TRACK_ALPHA*(offset - track['bias'])
        jacobian = kin.jacobian(f'{hand}_hand_base_link', arm_names)
        jacobian = np.vstack((jacobian[:3] - _skew(lever) @ jacobian[3:], CAN_UPRIGHT_WEIGHT*jacobian[3:]))
        error = np.r_[np.asarray(target, float) - track['bias'] - point,
                      CAN_UPRIGHT_WEIGHT*np.cross(axis, [0., 0., 1.])]
        weight = np.sqrt(np.r_[np.ones(4), np.full(3, TRACK_WRIST_WEIGHT)])  # shoulder and elbow first
        weighted = jacobian*weight
        step = np.clip(TRACK_GAIN*weight*dls_step(weighted, error), -TRACK_STEP_RAD, TRACK_STEP_RAD)
        null = np.eye(7) - np.linalg.pinv(weighted) @ weighted  # the arm's turns that leave the can where it is
        delta = track['delta'] + step - TRACK_DECAY*weight*(null @ (track['delta']/weight))
        track['delta'] = np.clip(nominal[arm] + np.clip(delta, -TRACK_DELTA_MAX_RAD, TRACK_DELTA_MAX_RAD),
                                 *track['limits']) - nominal[arm]
        q[upper] = nominal[upper]
        q[arm] = nominal[arm] + track['delta']
        return q

    def _stream_press_lift(self, hand, kin, roots, bodies, phases, lift) -> dict:
        """Stream one press with the upper body commanded every period (_press_lift_drop). The can goes to
        drop.beside_m over BESIDE_MOVE_S and stays there while the body presses (_track_can); with the lid open at
        least lid_open_deg (from the weight's shift forward on), it follows the straight line to drop.release_low_m;
        LIFT_SETTLE_S after the line the fingers let go if the can stands in the drop window
        (_in_drop_window), else it is kept after LIFT_HOLD_MAX_S. The hold is extended while the lift is under way
        and cut once the can has fallen; the arm and the waist then draw back during the step off (finished on the
        planner if the stream ends first). Returns the lid's peak, the lid, the can's base and the left toe at the
        release or at the end of the hold, whether the can was lifted and dropped, the retract's outcome and the last
        upper-body command."""
        expert, drop, robot = self.config['expert'], self.config['expert']['drop'], self.robot
        period = CONTROL_STEPS*self.scene.dt_s
        start, beside, goal = (np.asarray(lift[k], float) for k in ('start_m', 'beside_m', 'goal_m'))
        pelvis_start = np.asarray(lift['pelvis_m'], float)[:2]
        shift = np.asarray(lift['hold_pelvis_m'], float)[:2] - pelvis_start  # the reference's pelvis shift
        track = dict(delta=np.zeros(7), bias=None, base_h=lift['base_h'], axis_h=lift['axis_h'])
        upper, moves, prev = lift['q0'].copy(), [], lift['q0'].copy()

        def send(q, q_next):
            robot.command(mode=0, upper_body=q, upper_body_velocity=(q_next - q)/period)
            robot.send_command_now()

        self.stage = 'press'
        robot.stream_motion(roots, bodies)
        send(upper, upper)
        hold_end = len(phases) - 1 - phases[::-1].index('hold')
        last, lid_peak, at, state, k, extends = len(phases) - 1, 0., None, 'beside', 0, 0
        n_beside, retracted, prev_base, rehung = _periods(self, BESIDE_MOVE_S), None, None, False
        self._retract_blocked, pull = None, None
        nominal, target = np.asarray(lift['q0'], float), np.asarray(start, float)
        while True:
            self.control_period(1)
            frame = robot.motion_frame()
            lid = math.degrees(self.scene.joint_q(LID))
            lid_peak = max(lid_peak, abs(lid))
            is_open = abs(lid) >= expert['lid_open_deg']
            k += 1
            if state == 'beside' and is_open and phases[frame] in ('weight_forward', 'hold'):
                # the lift starts from the nominal pose and target the beside phase reached (its pelvis share v is
                # often short of 1): started from the hold's pose the command jumped and the barrel jerked down 5 cm
                # at 1-2.5 m/s in every episode
                state, k = 'lift', 0
                lift_from = (nominal.copy(), np.asarray(target, float).copy())
            if state == 'beside':  # the nominal pose follows the pelvis from the stance to the reference's hold
                u = smooth(min(k/n_beside, 1.))
                pelvis = np.asarray(robot.obs['floating_base_pose'], float)[:2]
                v = float(np.clip((pelvis - pelvis_start) @ shift/max(float(shift @ shift), 1e-6), 0., 1.))
                nominal = (lift['q0'] + (lift['q_beside'] - lift['q0'])*u
                           + (lift['q_beside_hold'] - lift['q_beside'])*v)
                target = start + (beside - start)*u
            elif state in ('lift', 'over'):
                u = smooth(min(k/lift['n'], 1.)) if state == 'lift' else 1.
                nominal = lift_from[0] + (lift['q1'] - lift_from[0])*u
                target = lift_from[1] + (goal - lift_from[1])*u
                if state == 'lift' and k >= lift['n']:
                    state, k = 'over', 0
            if state in ('beside', 'lift', 'over'):
                prev, upper = upper, self._track_can(hand, kin, track, nominal, target)
                send(upper, upper + (upper - prev))
            if state == 'over' and k >= _periods(self, LIFT_SETTLE_S):
                base = self._waste_axis()[0]
                speed = (float(np.linalg.norm(base - prev_base))/(CONTROL_STEPS*self.scene.dt_s)
                         if prev_base is not None else math.inf)
                prev_base = base
                # late: LIFT_HOLD_MAX_S over the opening, or the hold's last frame with its extensions spent (then the
                # foot steps off and the lid closes; the barrel stayed 0.88 m up and was kept)
                late = (k >= _periods(self, LIFT_SETTLE_S + LIFT_HOLD_MAX_S)
                        or (frame >= hold_end - 1 and extends >= HOLD_EXTENDS))
                if (is_open and self._in_drop_window(base) and speed <= RELEASE_STILL_MPS
                        and (base[2] <= goal[2] + RELEASE_ABOVE_M or late)):
                    if base[2] > goal[2] + RELEASE_ABOVE_M:
                        # a fallback with a notice, not a refusal: the barrel still over the opening but higher (the
                        # arm did not bring it down to the release point; it was kept and the episode failed, 'can
                        # kept' in 3 of 33 attempts)
                        self._notice(f'released {100*(base[2] - goal[2]):.0f} cm over the release point after '
                                     f'{LIFT_HOLD_MAX_S:.0f} s over the opening')
                    # The grip relaxes first: each finger's command to where it stands (the real RH56DFX's servo
                    # stops at its force threshold, so its setpoint is there already), RELEASE_RELAX_S before the
                    # open command, so every finger lets go at once (known_issues: INSPIRE windup)
                    relax = np.asarray(robot.hand_state()[hand], float)
                    relax[5] = robot.hand_cmd()[hand][5]  # the thumb's rotation stays as commanded
                    robot.set_hands(**{hand: relax})
                    # and the arm holds still: the last tracking command's velocity carried the hand on 4 cm back
                    # through the hand's 0.13 s dead time and the barrel fell onto the back rim
                    send(upper, upper)
                    state, k = 'relax', 0
                elif late:
                    state = 'kept'
            if state == 'relax' and k >= _periods(self, RELEASE_RELAX_S):
                # The fingers let go with the thumb still opposed (a person's release; see _stream_press), and the hand
                # draws back off the barrel's side as they open (RELEASE_PULL_M)
                robot.set_hands(**{hand: OPEN_THUMB_OPPOSED})
                at, state = self._press_state(frame, lid, self._waste_axis()[0]), 'fall'
                kin.set(robot.obs['floating_base_pose'], dict(zip(robot.names, robot.obs['body_q'])))
                away = (np.asarray(kin.hand_pose(hand)[0], float) - self._waste_axis()[0])[:2]
                # drop.release_pull_m / release_pull_s (default RELEASE_PULL_M / _S): the barrel falls 10 cm in
                # 0.14 s and its rim passed the opening hand 1.3-1.8 cm off in the falls that tipped 39-43 deg
                drop_cfg = self.config['expert']['drop']
                pull_m = float(drop_cfg.get('release_pull_m', RELEASE_PULL_M))
                pull = dict(k=0, n=_periods(self, float(drop_cfg.get('release_pull_s', RELEASE_PULL_S))),
                            target=np.asarray(target, float).copy(),
                            by=np.r_[pull_m*away/max(float(np.linalg.norm(away)), 1e-6), 0.])
            if state == 'fall' and pull is not None and pull['k'] < pull['n']:
                pull['k'] += 1
                prev, upper = upper, self._track_can(hand, kin, track, nominal,
                                                     pull['target'] + pull['by']*smooth(pull['k']/pull['n']),
                                                     freeze_bias=True)
                send(upper, upper + (upper - prev))
            if moves:
                upper = moves.pop(0)
                send(upper, moves[0] if moves else upper)
            # the reference's hold before the lift is the press's hold (the hand still at the carry, beside the bin):
            # 'press_hold', so the hand-view screens' release group ('over_bin', 'hold') starts with the lift
            self.stage = {'lift': 'lift_over_bin', 'over': 'over_bin', 'retract': 'retract_' + phases[frame]}.get(
                state, 'press_hold' if (state == 'beside' and phases[frame] == 'hold') else phases[frame])
            if at is None and frame >= hold_end:
                at = self._press_state(frame, lid, self._waste_axis()[0])
            if state in ('lift', 'over', 'relax') and frame >= hold_end - 1 and extends < HOLD_EXTENDS:
                # The hold goes on while the lift is under way.
                ext = list(range(frame + 1, hold_end + 1)) + [hold_end]*HOLD_EXTEND_FRAMES
                rest = list(range(hold_end + 1, len(phases)))
                robot.extend_motion(roots[ext + rest], bodies[ext + rest], from_frame=frame + 1)
                roots, bodies = roots[list(range(frame + 1)) + ext + rest], bodies[list(range(frame + 1)) + ext + rest]
                phases = phases[:frame + 1] + [phases[i] for i in ext + rest]
                hold_end, last, extends = hold_end + HOLD_EXTEND_FRAMES, len(phases) - 1, extends + 1
            if (state == 'fall' and retracted is None and not moves and (pull is None or pull['k'] >= pull['n'])
                    and frame >= at['frame'] + RELEASE_CLEAR_FRAMES):  # the empty arm draws back at once
                # checked with the pelvis as it will move: the hold up to the foot's step off, then the step back
                cut = min(at['frame'] + RELEASE_FALL_FRAMES, hold_end)
                ahead = (np.r_[roots[frame:cut + 1], roots[hold_end + 1:]] if phases[frame] == 'hold' and frame < cut
                         else roots[frame:])
                planned = self._retract_rows(hand, self._stand_body, roots=ahead)
                if planned is not None:
                    moves, retracted = planned
            if state == 'fall' and frame >= at['frame'] + RELEASE_FALL_FRAMES:
                # The foot steps off once the can has fallen (the rest of the hold cut), the arm drawing back.
                if phases[frame] == 'hold':
                    rest = slice(hold_end + 1, None)
                    robot.extend_motion(roots[rest], bodies[rest], from_frame=frame + 1)
                    roots, bodies = np.r_[roots[:frame + 1], roots[rest]], np.r_[bodies[:frame + 1], bodies[rest]]
                    phases = phases[:frame + 1] + phases[rest]
                    last = len(phases) - 1
                if retracted is None:
                    planned = self._retract_rows(hand, self._stand_body, roots=roots[frame:])
                    if planned is not None:
                        moves, retracted = planned
                state = 'retract' if retracted is not None else 'dropped'
            if state == 'retract' and not moves and not rehung and k % RETRACT_REPLAN_PERIODS == 0:
                # the rest of the retract down to the hang, which the bin check had left out while the robot still
                # leant over the pedal, as soon as its way is clear on the step back (else the arm waited forward
                # until the lid closed; replanned only once back off the pedal, the hand stopped 12 cm
                # ahead of the pelvis for 1.5 s and then dropped at 0.6 m/s)
                planned = self._retract_rows(hand, self._stand_body, roots=roots[frame:])
                if planned is not None:
                    moves = planned[0]
                    self.record.setdefault('retract_more', []).append(dict(planned[1], frame=frame))
                else:
                    rehung = self._retract_blocked is None  # nothing left to play: at the hang
            if frame >= last:
                break
        robot.end_motion(upper_body=upper)
        for i, q in enumerate(moves):  # the rest of the retract, back on the planner
            self.stage = 'retract'
            robot.command(mode=0, upper_body=q, upper_body_velocity=(moves[min(i + 1, len(moves) - 1)] - q)/period)
            self.control_period(1)
            upper = q
        dropped = state in ('fall', 'retract', 'dropped')
        lifted = state not in ('beside',)
        if not dropped and lifted:
            self._notice(f"lid {at['lid_deg']:.0f} deg, can base {np.round(at['base'], 3).tolist()} at the end of the "
                         f"hold after the lift: the can is kept")
        return dict(lid_peak_deg=lid_peak, lid_at_hold_deg=at['lid_deg'], lid_open=abs(at['lid_deg']) >=
                    expert['lid_open_deg'], can_base_at_hold=at['base'], toe_x_m=at['toe_x_m'],
                    release_frame=at['frame'], lifted=lifted, dropped=dropped, hold_extensions=extends,
                    track_delta_rad=track['delta'].tolist(), track_bias_m=np.asarray(track['bias']).tolist(),
                    retracted=retracted, upper_body=upper)

    def _press_state(self, frame, lid, base) -> dict:
        """The press at ``frame``: the lid, the can's base and the left toe's x (sole outline, world)."""
        robot, names = self.robot, list(self.robot.names)
        kin = self._arm_kinematics
        kin.set(robot.obs['floating_base_pose'], dict(zip(names, robot.obs['body_q'])))
        ankle, rotation = kin.body_pose('left_ankle_roll_link')
        self._release_time_s = float(self.scene.sim_time_s)  # the hand opens here (expert.end_after_release_s)
        return dict(frame=frame, lid_deg=lid, base=np.asarray(base, float).tolist(),
                    toe_x_m=float((ankle + rotation @ SOLE_TOE_H)[0]))

    def _lower_in_hold(self, hand, kin, bodies, phases, lower_m):
        """The press reference with the holding arm lowering the can by ``lower_m`` (upright, natural_arm_ik) over
        LOWER_IN_HOLD_S from the hold's start, the lowered arm kept to the end, or None (lower_m 0 or no arm pose).
        Experiment (drop.lower_in_hold_m): released with its base 0.28 m above the rim, the can fell
        0.86 m and now and then bounced off the back wall's top and out of the bin. Not used:
        SONIC's own target log showed the lowered arm and the measured arm did not move."""
        if not lower_m:
            return None
        robot, names = self.robot, list(self.robot.names)
        root, body = np.asarray(robot.obs['floating_base_pose'], float), np.asarray(robot.obs['body_q'], float)
        kin.set(root, dict(zip(names, body)))
        hp, hr = kin.hand_pose(hand)
        base, axis = self._waste_axis()
        base_h, axis_h = hr.T @ (base - hp), hr.T @ axis
        upright = Rotation.align_vectors([[0., 0., 1.]], [axis_h])[0].as_matrix()
        sol, *_ = natural_arm_ik(kin, root, body, names, hand, base - np.array([0., 0., lower_m]), upright,
                                 point_h=base_h, axis_h=axis_h)
        if sol is None:
            self._notice(f'no arm pose lowers the can {100*lower_m:.0f} cm in the hold: released where it is')
            return None
        arm = [names.index(n) for n in arm_joint_names(hand)]
        target = np.array([sol[names[i]] for i in arm]) if isinstance(sol, dict) else np.asarray(sol, float)[arm]
        start, n = phases.index('hold'), int(round(LOWER_IN_HOLD_S*50))
        bodies = np.array(bodies, float, copy=True)
        a = bodies[start, arm].copy()
        for k in range(start, len(phases)):
            bodies[k, arm] = a + (target - a)*smooth(min((k - start)/n, 1.))
        return dict(bodies=bodies, done_frame=start + n)

    def _predicted_can_shift(self, kin) -> np.ndarray:
        """Where the press will carry the held can (world xy, m): drop.press_shift's forward share and its gain on
        the press reference's sideways pelvis shift, from a reference solved on the measured stance."""
        press, drop = self.config['expert']['press'], self.config['expert']['drop']
        robot, names = self.robot, list(self.robot.names)
        q_now = np.asarray(robot.obs['body_q'], float)
        r_now = np.asarray(robot.obs['floating_base_pose'], float)
        roots, _, phases, _, _ = step_reference(
            WholeBodyIK(kin.path), q_now, r_now, names, foot='left', ankle_x=press['ankle_x_m'],
            land_y=press['line_y_m'], land_yaw=robot.yaw(), hold_s=.1, held_arms=('left', 'right'), hold_waist=True,
            knee_min_rad=None, torso_heading_offset_rad=float(q_now[names.index('waist_yaw_joint')]), iterations=60,
            **press['ik'], **(APPROVED_STEP | press['step']))
        pelvis = roots[phases.index('hold'), :2] - roots[0, :2]
        yaw, model = robot.yaw(), drop['press_shift']
        ahead, left = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
        return model['forward_m']*ahead + (model['lateral_gain']*float(pelvis @ left) + model['lateral_m'])*left

    def _in_drop_window(self, base) -> bool:
        """The can's axis point ``base`` over the basket with its rim drop.margin_m inside the walls (the bin
        stands square to the room)."""
        drop = self.config['expert']['drop']
        d = np.asarray(base, float)[:2] - np.asarray(self.scene.body_pose(BIN)[0], float)[:2]
        inset = drop['can_radius_m'] + drop['margin_m']
        return bool(abs(d[0]) <= BIN_INNER_HALF_M[0] - inset and abs(d[1]) <= BIN_INNER_HALF_M[1] - inset)

    def _stream_press(self, hand, kin, roots, bodies, phases, release_frame) -> dict:
        """Stream one press. From ``release_frame`` to the end of the hold the fingers let go at the first moment the
        lid is open at least lid_open_deg and the can stands in the drop window (_in_drop_window), and the can falls
        into the bin; otherwise it stays in the hand. Returns the lid's peak, the lid, the can's base and the left toe
        (sole outline) at the release or at the end of the hold, and whether the can was dropped."""
        expert, robot, names = self.config['expert'], self.robot, list(self.robot.names)
        self.stage = 'press'
        robot.stream_motion(roots, bodies)
        hold_end = len(phases) - 1 - phases[::-1].index('hold')
        dropped, cut, last, lid_peak, at = False, False, len(phases) - 1, 0., None
        while True:
            self.control_period(1)
            frame = robot.motion_frame()
            self.stage = phases[frame]
            lid = math.degrees(self.scene.joint_q(LID))
            lid_peak = max(lid_peak, abs(lid))
            if not dropped and at is None and release_frame <= frame:
                base = self._waste_axis()[0]
                if abs(lid) >= expert['lid_open_deg'] and self._in_drop_window(base) or frame >= hold_end:
                    kin.set(robot.obs['floating_base_pose'], dict(zip(names, robot.obs['body_q'])))
                    ankle, rotation = kin.body_pose('left_ankle_roll_link')
                    at = dict(frame=frame, lid_deg=lid, base=base.tolist(),
                              toe_x_m=float((ankle + rotation @ SOLE_TOE_H)[0]))
                    if abs(lid) >= expert['lid_open_deg'] and self._in_drop_window(base):
                        # The fingers let go with the thumb still opposed (a person's release): the vendor open
                        # swings the thumb out of opposition through the can's place, and it threw the 124 g barrel
                        # 22 cm up onto the open hand (7 cm and 42 deg in another run). The hand
                        # opens fully after the retract.
                        robot.set_hands(**{hand: OPEN_THUMB_OPPOSED})
                        dropped = True
            if dropped and not cut and phases[frame] == 'hold' and frame >= at['frame'] + RELEASE_FALL_FRAMES:
                # The foot steps off once the can has fallen: the rest of the hold kept the empty hand out over
                # the bin for up to 2.5 s more.
                rest = slice(hold_end + 1, None)
                # (an arm lowering in these rows: SONIC held the empty arm where it was)
                robot.extend_motion(roots[rest], bodies[rest], from_frame=frame + 1)
                phases = phases[:frame + 1] + phases[rest]
                last, cut = len(phases) - 1, True
            if frame >= last:
                break
        if not dropped:  # never drop onto the closed lid or the basket's rim: the can stays in the hand
            self._notice(f"lid {at['lid_deg']:.0f} deg, can base {np.round(at['base'], 3).tolist()} at the end of the "
                         f"hold (drop with the lid open from {expert['lid_open_deg']:.0f} deg over the basket): the "
                         f"can is kept")
        return dict(lid_peak_deg=lid_peak, lid_at_hold_deg=at['lid_deg'], lid_open=abs(at['lid_deg']) >=
                    expert['lid_open_deg'], can_base_at_hold=at['base'], toe_x_m=at['toe_x_m'],
                    release_frame=at['frame'], dropped=dropped)

    def _step_reference(self, kin, q_now, r_now, *, ankle_x, land_y, hold_s, step, ik, waist_yaw_rad, foot='left'):
        """A step reference of ``foot`` from the measured stance (expert.whole_body.step_reference: the left foot's
        press or its alignment before it, the right foot's step back): each of PRESS_SOLVES until one within the
        feasibility limits that SONIC follows (waist and pelvis tilt, PRESS_WAIST_RAD, PRESS_LEAN_RAD) and moves smoothly (PRESS_ROW_STEP_RAD between 50 Hz
        rows); else the best of them: one SONIC follows nearest its foot goal (it executes the pelvis and the legs
        and holds the waist, so a feasible solve that bends the waist is not what it plays: one
        bent it 0.66 rad and the foot landed 9 cm to the side), the feasible one with the least
        waist motion, else the one nearest its foot goal. The right arm holds the can, the left one stays as it
        stands; a held waist keeps its turn (``waist_yaw_rad``, towards the bin)."""
        ik_solver, names, best, tried = WholeBodyIK(kin.path), list(self.robot.names), None, []
        waist = [names.index(n) for n in ('waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint')]
        up0 = Rotation.from_quat(r_now[[4, 5, 6, 3]]).apply([0., 0., 1.])
        for iterations, hold_waist, turn in PRESS_SOLVES:
            try:  # one solve's least squares failed to converge on a NaN: skip it
                out = step_reference(
                    ik_solver, q_now, r_now, names, foot=foot, ankle_x=ankle_x, land_y=land_y,
                    land_yaw=self.robot.yaw(), hold_s=hold_s, held_arms=('left', 'right'), hold_waist=hold_waist,
                    knee_min_rad=None, torso_heading_offset_rad=waist_yaw_rad, iterations=iterations,
                    pelvis_turn_weight=turn, **ik, **(APPROVED_STEP | step))
            except (np.linalg.LinAlgError, ValueError) as error:
                tried.append(dict(iterations=iterations, hold_waist=hold_waist, pelvis_turn_weight=turn,
                                  error=repr(error)))
                continue
            roots, bodies, worst = out[0], out[1], out[3]
            if not (np.isfinite(roots).all() and np.isfinite(bodies).all()):
                tried.append(dict(iterations=iterations, hold_waist=hold_waist, pelvis_turn_weight=turn,
                                  error='non-finite reference'))
                continue
            feasible = worst['foot_m'] <= PRESS_FOOT_M and worst['com_m'] <= PRESS_COM_M
            row_step = float(np.abs(np.diff(bodies, axis=0)).max())
            waist_rad = float(np.abs(bodies[:, waist] - q_now[waist]).max())
            ups = Rotation.from_quat(roots[:, [4, 5, 6, 3]]).apply([0., 0., 1.])
            lean_rad = float(np.arccos(np.clip(ups @ up0, -1., 1.)).max())
            followed = waist_rad <= PRESS_WAIST_RAD and lean_rad <= PRESS_LEAN_RAD
            yaw0 = Rotation.from_quat(r_now[[4, 5, 6, 3]]).as_euler('zyx')[0]
            turn_rad = float(np.abs(np.angle(np.exp(1j*(Rotation.from_quat(roots[:, [4, 5, 6, 3]]).as_euler('zyx')[:, 0]
                                                         - yaw0)))).max())
            tried.append(dict(iterations=iterations, hold_waist=hold_waist, pelvis_turn_weight=turn, feasible=feasible,
                              followed=followed, row_step_rad=row_step, waist_rad=waist_rad, lean_rad=lean_rad,
                              pelvis_turn_deg=math.degrees(turn_rad), **{k: float(v) for k, v in worst.items()}))
            key = ((0, row_step) if feasible and followed
                   else (1, worst['foot_m'] + PRESS_TURN_M_PER_RAD*turn_rad) if followed
                   else (2, waist_rad) if feasible else (3, worst['foot_m']))
            if best is None or key < best[0]:
                best = key, out, tried[-1]
            if feasible and followed and row_step <= PRESS_ROW_STEP_RAD:
                break
        if best is None:
            raise ExpertFailure(f'no left-foot step reference solved: {tried[-1]["error"]}')
        roots, bodies, phases, worst, _ = best[1]
        return roots, bodies, phases, worst, dict(solve=best[2], solves=tried)

    def _stream_step(self, roots, bodies, phases, worst, solve, label):
        """Notices for a step reference outside the limits; the reference with its leading standing second
        (press.keep_settle: SONIC enters streamed motion from the planner during it; without it the weight shift and
        the swing were lost in the switch, the toe rose 1-3 cm instead of 13)."""
        if worst['foot_m'] > PRESS_FOOT_M or worst['com_m'] > PRESS_COM_M:  # the prototype refused these
            self._notice(f"{label} reference IK: foot {worst['foot_m']*100:.1f} cm, centre of mass "
                         f"{worst['com_m']*100:.1f} cm from their targets (best of {len(solve['solves'])} solves)")
        elif not solve['solve']['followed']:
            self._notice(f"{label} reference moves the waist {solve['solve']['waist_rad']:.2f} rad and tilts the "
                         f"pelvis {solve['solve']['lean_rad']:.2f} rad (SONIC holds the waist in streamed motion)")
        press = self.config['expert']['press']
        keep = [i for i, ph in enumerate(phases) if press.get('keep_settle') or ph != 'settle']
        if press.get('keep_settle') and press.get('settle_keep_s') is not None:  # only its last settle_keep_s
            settle = [i for i in keep if phases[i] == 'settle']
            drop = set(settle[:max(0, len(settle) - int(round(press['settle_keep_s']*50)))])
            keep = [i for i in keep if i not in drop]
        return roots[keep], bodies[keep], [phases[i] for i in keep]

    def _align_left_foot(self) -> dict:
        """The left foot onto its press start (press.align.ankle_x_m, world; aimed press.align.overshoot_m past it)
        in a short step when the walk left it more than press.align.tolerance_m ahead of or behind it; the arms and
        the waist held, the foot's line kept. From the stance SONIC stops on either foot ahead: the presses opened
        the lid with the left ankle at x -4.75..-4.65 and fell short with it at -4.60..-4.48, 12-21 cm behind the
        right one."""
        align = self.config['expert']['press']['align']
        robot, names = self.robot, list(self.robot.names)
        kin = getattr(self, '_arm_kinematics', None) or ArmKinematics()
        self._arm_kinematics = kin
        q_now = np.asarray(robot.obs['body_q'], float).copy()
        r_now = np.asarray(robot.obs['floating_base_pose'], float).copy()
        kin.set(r_now, dict(zip(names, q_now)))
        left = kin.body_pose('left_ankle_roll_link')[0]
        record = dict(left_ankle_before=left.tolist())
        if abs(left[0] - align['ankle_x_m']) <= align['tolerance_m']:
            return record
        aim = align['ankle_x_m'] + math.copysign(align['overshoot_m'], align['ankle_x_m'] - left[0])
        worst, solve = self._stream_foot_step(kin, 'left', aim, float(left[1]), 'align_', 'alignment')
        kin.set(robot.obs['floating_base_pose'], dict(zip(names, robot.obs['body_q'])))
        return dict(record, left_ankle_after=kin.body_pose('left_ankle_roll_link')[0].tolist(), ik_worst=worst,
                    **solve)

    def _stream_foot_step(self, kin, foot, ankle_x, land_y, prefix, label):
        """A short step of ``foot`` landing its ankle at world x ``ankle_x`` on the line ``land_y`` (press.align's
        step and hold, the arms and the waist held), streamed to SONIC, then ALIGN_STAND_S standing under the planner;
        stages ``prefix`` + the reference's phase. Returns the reference's IK residuals and its solve."""
        align = self.config['expert']['press']['align']
        robot, names = self.robot, list(self.robot.names)
        q_now = np.asarray(robot.obs['body_q'], float).copy()
        r_now = np.asarray(robot.obs['floating_base_pose'], float).copy()
        roots, bodies, phases, worst, solve = self._step_reference(
            kin, q_now, r_now, ankle_x=ankle_x, land_y=land_y, hold_s=align['hold_s'], step=align['step'],
            ik=self.config['expert']['press']['ik'], waist_yaw_rad=float(q_now[names.index('waist_yaw_joint')]),
            foot=foot)
        end = len(phases) - phases[::-1].index('hold')  # the step and its hold, without the step back
        roots, bodies, phases = self._stream_step(roots[:end], bodies[:end], phases[:end], worst, solve, label)
        held = robot.held_command().get('upper_body')
        robot.stream_motion(roots, bodies)
        while robot.motion_frame() < len(phases) - 1:
            self.control_period(1)
            self.stage = prefix + phases[robot.motion_frame()]
        robot.end_motion(upper_body=None if held is None else held[0])
        self.stage = prefix + 'stand'
        self.control_period(_periods(self, ALIGN_STAND_S))
        return worst, solve

    def _over_bin(self, hand, label, drop, goal) -> dict:
        """Turn the waist by drop.waist_turn_rad (left, towards the bin) over WAIST_TURN_S, then lift the can upright
        to ``goal`` (its base, world; _lift_can)."""
        robot, names = self.robot, list(self.robot.names)
        wy = names.index('waist_yaw_joint')
        held = np.asarray(robot.obs['body_q'], float).copy()
        rows = robot.held_command().get('upper_body')
        if rows is not None:  # the streamed upper body as commanded (the arm holds the can there)
            from humanoid_newton.env.robot import UPPER_BODY
            for name, value in zip(UPPER_BODY, rows[0]):
                held[names.index(name)] = value
        start = held[wy]
        n = _periods(self, WAIST_TURN_S)
        for k in range(1, n + 1):
            q = held.copy()
            q[wy] = start + smooth(k/n)*drop['waist_turn_rad']
            robot.command(mode=0, upper_body=q)
            self.control_period(1)
        self.control_period(_periods(self, .3))
        return dict(self._lift_can(hand, label, goal), waist_yaw_rad=float(robot.obs['body_q'][wy]))

    def _lift_can(self, hand, label, goal) -> dict:
        """The can upright with its base at ``goal`` (world): the arm turns its joints to the pose a person would
        take there (expert.whole_body.natural_arm_ik on the measured body: the wrist near neutral, the elbow out),
        the held can out of the path's collision world. A straight hand line to arm_ik's pose lifted the can before
        the face with the wrist flexed 76 deg and the elbow across the chest."""
        robot, names = self.robot, list(self.robot.names)
        kin = getattr(self, '_arm_kinematics', None) or ArmKinematics()
        self._arm_kinematics = kin
        root, body = np.asarray(robot.obs['floating_base_pose'], float), np.asarray(robot.obs['body_q'], float)
        kin.set(root, dict(zip(names, body)))
        hp, hr = kin.hand_pose(hand)
        base, axis = self._waste_axis()
        base_h, axis_h = hr.T @ (base - hp), hr.T @ axis
        goal = np.asarray(goal, float)
        upright = Rotation.align_vectors([[0., 0., 1.]], [axis_h])[0].as_matrix()
        sol, ep, er, natural = natural_arm_ik(kin, root, body, names, hand, goal, upright, point_h=base_h,
                                              axis_h=axis_h)
        if sol is None:
            raise ExpertFailure(f'no arm pose holds the can upright at {goal.round(3).tolist()}')
        path = plan_joints(self, hand, sol, speed_mps=CARRY_SPEED_MPS, exclude_bodies=object_bodies(self, label),
                           clearance_m=0.)
        if not path.success:
            raise ExpertFailure(f'lift of the can over the bin not planned: {path.status}')
        moved = execute_reach(self, path, gain=self.config['expert']['correct_gain'],
                              correct_every=self.config['expert']['correct_every'])
        return dict(moved, ik_residual_m=ep, ik_axis_rad=er, natural=natural, can_base=self._waste_axis()[0].tolist())

    def _retract(self, hand, drop) -> dict:
        """The empty hand back to where it hangs standing (SONIC's own arm pose, measured at the start) along a
        straight line, drawn back and down at once (with its standing orientation, else its present one, else a
        joint path), then the waist straightening and SONIC's arms. Drawn back slowly at its height first, the open
        hand stayed out before the face for 2 s; a joint path from over the bin
        dipped the hand onto the closed lid and swung the forearm into the bin's front wall."""
        robot, names = self.robot, list(self.robot.names)
        stand = getattr(self, '_stand_body', None)
        moved, status = None, 'no standing pose'
        together = self._retract_together(hand, stand) if stand is not None else None
        if together is not None:
            robot.set_hands(**{hand: self._empty_open_cmd()})
            robot.command(mode=0, upper_body=together.pop('upper_body'))  # the arm stays hanging at the side
            return dict(path='together', moved=together)
        # A step back off the bin before the hand comes down: lowered at the press stance into SONIC's own arm pose
        # (forearm forward) the fingers hung over the bin's front edge and stopped the closing lid at 14 deg
        # (with the bin's 3 s soft close the lid closes after the retract).
        self.stage = 'step_back_from_bin'
        yaw = robot.yaw()
        back = np.asarray(robot.pelvis_pose()[0][:2], float) - STEP_BACK_M*np.array([math.cos(yaw), math.sin(yaw)])
        self.record['step_back_from_bin'] = walk_to(self, back, math.degrees(yaw), self.config['expert']['speed_mps'],
                                                    radius_m=.05, max_walks=1, holding=(hand,), face_travel=False, open_cmd=self._open_cmd())
        self.stage = 'retract'
        if stand is not None:
            kin = getattr(self, '_arm_kinematics', None) or ArmKinematics()
            self._arm_kinematics = kin
            body = np.asarray(robot.obs['body_q'], float).copy()
            for name in arm_joint_names(hand):
                body[names.index(name)] = stand[names.index(name)]
            kin.set(np.asarray(robot.obs['floating_base_pose'], float), dict(zip(names, body)))
            stand_p, stand_r = kin.hand_pose(hand)
            position, rotation = _hand_pose_world(self, hand)
            tried = []
            for goal_r in (stand_r, rotation):
                line = plan_line(self, hand, pose7(stand_p, goal_r), start_pose=pose7(position, rotation),
                                 speed_mps=RETRACT_SPEED_MPS, clearance_m=0.)
                tried.append(line.status)
                if line.success:
                    moved = execute_reach(self, line, gain=self.config['expert']['correct_gain'],
                                          correct_every=self.config['expert']['correct_every'], settle=False)
                    break
            if moved is None:
                goal = {name: float(stand[names.index(name)]) for name in arm_joint_names(hand)}
                path = plan_joints(self, hand, goal, speed_mps=RETRACT_SPEED_MPS, clearance_m=0.)
                tried.append(path.status)
                if path.success:
                    moved = execute_reach(self, path, gain=self.config['expert']['correct_gain'],
                                          correct_every=self.config['expert']['correct_every'], settle=False)
            status = ', '.join(tried)
        if moved is None:
            self._notice(f'retract of the {hand} arm not planned ({status}): SONIC lowers it')
        wy = names.index('waist_yaw_joint')
        held = np.asarray(robot.held_command()['upper_body'][0], float) if robot.held_command().get('upper_body') \
            is not None else None
        if held is not None:
            from humanoid_newton.env.robot import UPPER_BODY
            q = np.asarray(robot.obs['body_q'], float).copy()
            for name, value in zip(UPPER_BODY, held):
                q[names.index(name)] = value
            start = q[wy]
            n = _periods(self, WAIST_TURN_S)
            for k in range(1, n + 1):
                q[wy] = start*(1. - smooth(k/n))
                robot.command(mode=0, upper_body=q)
                self.control_period(1)
        robot.set_hands(**{hand: self._empty_open_cmd()})  # the empty hand: thumb out of opposition, or opposed with real_arms
        robot.command(mode=0)  # SONIC's own standing arms
        return dict(path=status, moved=moved)

    def _retract_together(self, hand, stand):
        """The empty arm and the waist back to the standing pose in one motion (both interpolated smoothly in joint
        space, RETRACT_SPEED_MPS along the hand's way, at least RETRACT_MIN_S): the line back to the standing hand,
        then the waist's own turn, stopped in front of the belly for 1.5 s between the two.
        None (the caller retracts in steps) when the elbow, the wrist or the hand would pass within RETRACT_BIN_MARGIN_M
        of the bin's box below RETRACT_BIN_TOP_M (a joint path once dipped the hand onto the closed lid)."""
        planned = self._retract_rows(hand, stand)
        if planned is None:
            return None
        rows, outcome = planned
        for q in rows:
            self.robot.command(mode=0, upper_body=q)
            self.control_period(1)
        return outcome

    def _retract_rows(self, hand, stand, roots=None):
        """_retract_together's upper-body rows (one per control period) and its outcome, or None (also when the arm
        hangs already; then ``self._retract_blocked`` is None). ``roots`` (N, 7): the streamed reference's pelvis from
        this period on, for the bin check of each row (RETRACT_SLOWER); else the measured pelvis."""
        from humanoid_newton.env.robot import UPPER_BODY
        robot, names = self.robot, list(self.robot.names)
        kin = getattr(self, '_arm_kinematics', None) or ArmKinematics()
        self._arm_kinematics = kin
        root = np.asarray(robot.obs['floating_base_pose'], float)
        q0 = np.asarray(robot.obs['body_q'], float).copy()
        held = robot.held_command().get('upper_body')
        if held is not None:
            for name, value in zip(UPPER_BODY, np.asarray(held[0], float)):
                q0[names.index(name)] = value
        moving = [names.index(n) for n in (*arm_joint_names(hand), 'waist_yaw_joint', 'waist_roll_joint',
                                            'waist_pitch_joint')]
        def pose(arm):
            q = q0.copy()
            q[moving] = np.asarray(stand, float)[moving]
            for joint, value in arm.items():
                q[names.index(f'{hand}_{joint}_joint')] = value*(-1. if hand == 'left' and joint in MIRRORED else 1.)
            return q
        centre = np.asarray(self.scene.body_pose('env_0/garbage_bin')[0], float)
        links = [f'{hand}_elbow_link', f'{hand}_wrist_roll_link', f'{hand}_wrist_yaw_link', f'{hand}_hand_base_link']
        margins = [RETRACT_BIN_MARGIN_M]*(len(links) - 1) + [RETRACT_HAND_MARGIN_M]
        if roots is not None:  # the reference's pelvis as SONIC plays it: shifted onto the measured pelvis
            roots = np.asarray(roots, float).copy()
            roots[:, :3] += root[:3] - roots[0, :3]

        def length(qa, qb):
            """The hand's path length from ``qa`` to ``qb`` (joint interpolation)."""
            hand_points = []
            for u in np.linspace(0., 1., 13):
                kin.set(root, dict(zip(names, qa + (qb - qa)*u)))
                hand_points.append(kin.hand_pose(hand)[0])
            return float(np.linalg.norm(np.diff(hand_points, axis=0), axis=1).sum())

        def blocked(rows):
            """The first link through the bin's box over ``rows`` (row k with the pelvis of period k), or None."""
            for k in range(0, len(rows), 2):
                kin.set(root if roots is None else roots[min(k + 1, len(roots) - 1)], dict(zip(names, rows[k])))
                for link, margin in zip(links, margins):
                    p = np.asarray(kin.body_pose(link)[0], float)
                    if np.all(np.abs(p[:2] - centre[:2]) < RETRACT_BIN_HALF_M + margin) and p[2] < RETRACT_BIN_TOP_M:
                        return link
            return None

        def profile(points, lengths, n):
            """n rows along the way points, one smooth motion (no stop at a way point)."""
            knots = np.r_[0., np.cumsum(lengths)]/sum(lengths)
            rows = []
            for k in range(1, n + 1):
                s = smooth(k/n)
                i = min(int(np.searchsorted(knots, s, side='right')) - 1, len(lengths) - 1)
                u = (s - knots[i])/max(knots[i + 1] - knots[i], 1e-9)
                rows.append(points[i] + (points[i + 1] - points[i])*u)
            return rows

        # out of the bin, the upper arm back, then down at the side
        way_points = [pose(RETRACT_VIA), pose(RETRACT_BACK), pose(RETRACT_HANG)]
        arm = [names.index(n) for n in arm_joint_names(hand)]
        # the hang after the step back goes on from the way point the retract reached (back to the first one, the
        # hand rose again from its hang)
        reached = [i for i, q in enumerate(way_points) if np.allclose(q0[arm], q[arm], atol=.05)]
        targets = way_points[reached[-1] + 1 if reached else 0:]
        self._retract_blocked = None
        for m in range(len(targets), 0, -1):  # the most way points whose way is clear, the quickest first
            points = [q0] + targets[:m]
            lengths = [length(a, b) for a, b in zip(points[:-1], points[1:])]
            way = float(sum(lengths))
            for slower in RETRACT_SLOWER:
                n = _periods(self, max(way/RETRACT_SPEED_MPS, RETRACT_MIN_S)*slower)
                rows = profile(points, lengths, n)
                self._retract_blocked = blocked(rows)
                if self._retract_blocked is None:
                    return rows, dict(way_m=way, seconds=n*CONTROL_STEPS*self.scene.dt_s, upper_body=points[-1],
                                      way_points=m, slower=slower)
        return None

    def _hang_empty_arm(self, hand) -> dict | None:
        """After the step back off the pedal: the empty arm from the retract's way point (RETRACT_VIA) down to its
        hang at the side (RETRACT_HANG), planned from the standing body (_retract_rows' bin check). At the release the
        robot still leans over the pedal and the hang's path passed within the hand's margin of the bin's corner;
        a standing person lets the arm drop once clear."""
        planned = self._retract_rows(hand, self._stand_body)
        if planned is None:
            return None
        rows, info = planned
        robot, period = self.robot, CONTROL_STEPS*self.scene.dt_s
        for i, q in enumerate(rows):
            robot.command(mode=0, upper_body=q, upper_body_velocity=(rows[min(i + 1, len(rows) - 1)] - q)/period)
            self.control_period(1)
        return dict(way_m=info['way_m'], seconds=info['seconds'])

    def _notice(self, text):
        self.notices.append(text)
        print('NOTICE', text, flush=True)

    # reward -------------------------------------------------------------------------------------------------------

    def _waste_in_bin(self):
        """The waste's body origin inside the basket below the rim (the bin stands square to the room: the
        basket's half extents along room x and y)."""
        expert = self.config['expert']
        waste = np.asarray(self.scene.body_q()[object_bodies(self, expert['object'])[0]][:3], float)
        bin_p, _ = self.scene.body_pose(BIN)
        d = waste - bin_p
        inside = bool(abs(d[0]) <= BIN_INNER_HALF_M[0] and abs(d[1]) <= BIN_INNER_HALF_M[1] and waste[2] < BIN_RIM_Z)
        return self.reward.custom('waste_in_bin', inside, offset_m=d.tolist())

    def _released(self):
        expert = self.config['expert']
        contacts = hand_contacts(self, expert['hand'], object_bodies(self, expert['object']))
        touching = contacts['thumb'] or bool(contacts['fingers']) or contacts['palm']
        return self.reward.custom('released', not touching, **contacts)

    def _bin_closed(self):
        lid, pedal = math.degrees(self.scene.joint_q(LID)), math.degrees(self.scene.joint_q(PEDAL))
        limit = self.config['expert']['lid_closed_deg']
        return self.reward.custom('lid_closed', abs(lid) <= limit and abs(pedal) <= limit, lid_deg=lid,
                                  pedal_deg=pedal)

    def run_reward(self) -> bool:
        reward = self.reward
        return reward.check([self._waste_in_bin(), self._released(), self._bin_closed(),
                             reward.props_unmoved([CART, BIN]), reward.standing()])

    def get_score(self) -> float:
        """50: the can in the bin; 100: also released, the lid closed and the pedal up, nothing else moved,
        standing."""
        reward = self.reward
        return reward.score([(50., [self._waste_in_bin()]),
                             (100., [self._waste_in_bin(), self._released(), self._bin_closed(),
                                     reward.props_unmoved([CART, BIN]), reward.standing()])])
