"""tray_carry: carry a serving tray with two mugs from the kitchen counter to the table beside it.

Configuration: ``configs/tasks/tray_carry.yaml``.

The grip (from an offline natural-IK study): both hands palm in, thumb
up, fingers forward (straight), the wrist near its neutral; each tray lip (on top of a tall end board) rests on the
top edge of the hand (index and palm), the thumb just over it. A person carries a lipped tray the same way: fingers
under the lips, thumbs on top.

1. ``open_hands``: both hands open, verified on the measured joints (mandatory hand sequence).
2. ``walk_to_counter``: SONIC's walk to the stance facing the counter, the pelvis ``counter_reach_m`` behind the
   measured tray; the hands rise on the way, palm in, outside the lips (``_RaiseArm``, closed loop once raised).
3. ``orient_hands``: down beside the lips, the palms ``palm_gap_m + ready_out_m`` outside the end boards and the top
   edges ``under_m`` below the lips (privileged geometry: the measured tray pose and the asset's lip geometry).
4. ``approach``: straight in to ``palm_gap_m``, converged on the measured hands, checked under the lips.
5. ``close``: ``hold_cmd`` (straight fingers, the thumb bent to just over the lip).
6. ``lift``: up by ``under_m + lift_m`` closed loop and level (``_CarryArm``); both hands must touch the tray and the
   tray must rise with them.
7. ``carry_pose``: the tray level at the carry height in front of the chest.
8. ``back_off``, ``turn``, ``walk_to_table``: straight back out of the kitchen aisle, a slow turn in the open, the walk
   to the desk, the arms closed loop and the tray level all the way.
9. ``place``: straight and level over the goal and down until it rests, without a squat.
10. ``release``: the hands open, step down until no finger or palm touches, the upper arms swing back (the fingers
    leave the lips), a step back from the table, the arms down beside the body.

Success (``run_reward``, measured state only): the tray on the table top within its footprint, level, both mugs
upright on the tray, tray and mugs never dropped, all at rest and the hands clear over the last ``rest_window_s``,
the robot standing.
"""
from collections import deque
import math

import numpy as np
from scipy.spatial.transform import Rotation

from humanoid_newton.env.robot import CONTROL_STEPS, HAND_OPEN, heading_vector
from humanoid_newton.env.scene import quat_wxyz_to_xyzw
from humanoid_newton.env.task_env import ExpertFailure, TaskEnv
from humanoid_newton.expert import hands_open, turn_to, walk_to
from humanoid_newton.expert.locomotion import COAST_S
from humanoid_newton.expert.bimanual import commanded_body, kinematics, measured_point, predicted_root
from humanoid_newton.expert.whole_body import arm_ik
from humanoid_newton.expert.grasp import hand_contacts, object_bodies
from humanoid_newton.expert.hand_frames import hand_geometry

SIDES = ('left', 'right')
WAIST = ('waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint')
UP = np.array([0., 0., 1.])
LIP_CENTRE_Y_H = .155  # the lip's centre along the fingers (hand frame y): its rear edge (0.09) clears the thumb, which
# rises through the lip's height band at y_h 0.051-0.065 (thumb unrotated; a run stalled on it), with 2.5 cm for
# SONIC's forward error (up to 5 cm)
ARM_JOINTS = ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw')
# A person's arm holding a tray in front: natural_arm_ik's wrist-only cost
# chose the upper arm swung back (shoulder pitch +0.75 rad) with the elbow nearly straight (-0.31 rad) and the forearm
# rolled 0.7 rad; the closed-loop moves from it jumped to another IK branch (elbow 1.43 rad) that SONIC could not
# follow. Kept here: the upper arm not behind the torso, the elbow bent (G1's elbow: 0 is a right angle, the forearm
# level with the upper arm hanging; +1.5 rad straight; negative more bent) and below the shoulder, a little out.
SHOULDER_PITCH_MAX_RAD, ELBOW_MAX_RAD = .25, 1.2
PERSON_TIERS = ((.05, (.04, .26)), (0., (0., .32)))  # (elbow below the shoulder m, elbow out m range)
# Measured-hand correction: 30 % of the error every 0.2 s (half of it every 0.1 s against SONIC's ~0.4 s arm lag drove
# the hands away).
ARM_STARTS, CORRECT_GAIN, CORRECT_EVERY, BIAS_LIMIT_M = 100, .3, 10, .08
MAX_STEP_RAD = .05
# While the hand holds a lip only its thumb-up axis matters (it sets the tray's tilt): the fingers' heading about the
# vertical is left free so the wrist stays natural (commanded right wrists 31-64 deg with it fixed).
THUMB_AXIS_H = np.array([0., 0., 1.])
# SONIC's arm lags the command 0.3-0.45 rad for about 0.4 s: the hold corrects only after that, and
# a goal arm stays near the arm it starts from.
CORRECT_AFTER_S, PREV_WEIGHT = .4, 1.5
LATERAL_BIAS_M = .01
INHERIT_BIAS_M = .04
SHOULDER_YAW_MAX_RAD = .55
WAIST_VIEW_MAX_RAD = .2  # the grasp's waist turn towards the tray for the cameras, at most
WAIST_STEP_RAD = .01  # per period, the waist easing back to straight
ANCHOR_MAX_M = .10  # the place's world hold gives back at most this much pelvis creep
SQUARE_MAX_M = .06  # the carry pose's squaring of the tray to the body, per hand and axis
TILT_GAIN, TILT_LIMIT_RAD = .5, .25
SMOOTH = .2  # per period: a correction 89 % applied by the next (10 periods later)  # carry: the tray's tilt (its normal's horizontal part) per correction
# The lip rests on the index top, 5 mm under the palm's top edge (which ends at y_h 0.10): the grip starts with the
# fingers this much up so the tray lies level on them (it tipped ~8 deg forward and the correction reached 12.6 deg)
GRIP_PITCH_RAD = math.radians(4.)  # a closed-loop arm joint moves at most this per 20 ms period (no IK branch jump)


def _notice(env, text):
    env.notices.append(text)
    print('NOTICE', text, flush=True)


def _periods(env, seconds) -> int:
    return max(1, int(round(seconds/(CONTROL_STEPS*env.scene.dt_s))))


def _clip_bias(bias):
    return {k: np.clip(np.asarray(v, float), -INHERIT_BIAS_M, INHERIT_BIAS_M).tolist() for k, v in bias.items()}


def top_edge_point(side: str) -> np.ndarray:
    """The hand-frame point the lip rests on: the palm face's plane, ``LIP_CENTRE_Y_H`` along the fingers, at the
    top of the palm and index hulls there (open hand, thumb unrotated). The thumb is on +z_h for both hands; the
    palm faces -x_h on the right hand and +x_h on the left (hand_frames)."""
    g = hand_geometry(side, 0.)
    palm = np.vstack([v for d, _, v in g['geoms'] if d == 'palm'])
    top = np.vstack([v for d, _, v in g['geoms'] if d in ('palm', 'index')])
    band = top[(top[:, 1] > .05) & (top[:, 1] < .18)]
    face_x = float(palm[:, 0].min() if side == 'right' else palm[:, 0].max())
    return np.array([face_x, LIP_CENTRE_Y_H, float(band[:, 2].max())])


def hand_height(side: str) -> float:
    """Height (m) of the open, thumb-up hand from its top edge (top_edge_point) down to its lowest point."""
    g = hand_geometry(side, 0.)
    pts = np.vstack([v for d, _, v in g['geoms']])
    return float(top_edge_point(side)[2] - pts[:, 2].min())


class _RaiseArm:
    """walk_to's ``arm``: the joint path from the walking arms to ``raised`` while the remaining distance goes from
    ``hi`` to ``lo``; once raised, every period both top-edge points are solved (arm_ik on the measured body) for
    goals fixed to the pelvis (``reach`` ahead, ``lateral`` either side, ``edge_z`` high in the world), with the
    measured-hand correction (CORRECT_GAIN every CORRECT_EVERY periods within BIAS_LIMIT_M) taking out SONIC's sag."""

    def __init__(self, env, start, raised, reach, lateral, edge_z, lo, hi):
        self.env, self.start, self.raised = env, start, raised
        self.reach, self.lateral, self.edge_z, self.lo, self.hi = reach, lateral, edge_z, lo, hi
        # starting inside ``lo`` (an L3 start close to the stance) goes straight to the closed
        # loop: it steps from the walking arms then (MAX_STEP_RAD per period)
        self.q, self.calls = np.asarray(start, float).copy(), 0
        self.bias = {side: np.zeros(3) for side in SIDES}
        # and never faster than over raise_min_s from the first call: a start already inside ``hi`` (L3 starts 1.1-1.3
        # m from the stance) jumped the arms ~70 % of the way up in one period
        self.t0, self.min_s = None, float(env.config['expert'].get('raise_min_s', 0.))
        # once raised, each hand's lateral goal follows the tray's end instead of the pelvis, at most track_m either
        # way: SONIC's +-5 cm sideways stop moved the inner hand the same 5-10 cm inside its end and it nudged the
        # tray 1-3 cm (bar_c9-c11, 5 of 7 walks); the tray stands still until the grasp
        self.track_m = float(env.config['expert'].get('raise_track_m', 0.))
        centre, self.tray_left, _ = env._tray_frame(towards=env.robot.pelvis_pose()[0])
        self.tray_xy = centre[:2].copy()

    def __call__(self, distance):
        env = self.env
        s = float(np.clip((self.hi - distance)/(self.hi - self.lo), 0., 1.))
        if self.min_s > 0.:
            now = env.scene.sim_time_s
            self.t0 = now if self.t0 is None else self.t0
            s = min(s, (now - self.t0)/self.min_s)
        if s < 1.:
            s = s*s*(3. - 2.*s)
            self.q = self.start + s*(self.raised - self.start)
            return self.q
        robot = env.robot
        kin = kinematics(env)
        names = list(robot.names)
        base = np.asarray(robot.obs['floating_base_pose'], float)
        body = np.asarray(robot.obs['body_q'], float).copy()
        yaw = robot.yaw()
        forward = np.r_[heading_vector(yaw)[:2], 0.]
        left = np.cross(UP, forward)
        out = math.radians(float(env.config['expert']['splay_deg']))
        previous = self.q.copy()
        q = self.q.copy()
        self.calls += 1
        for side, sign in (('left', 1.), ('right', -1.)):
            rotation = splayed_rotation(side, left, forward, out)
            lateral = sign*self.lateral
            if self.track_m > 0.:
                aside = float((base[:2] - self.tray_xy) @ self.tray_left[:2])  # the pelvis left of the tray's centre
                lateral = float(np.clip(lateral - aside, lateral - self.track_m, lateral + self.track_m))
            goal = np.r_[base[:2], self.edge_z] + self.reach*forward + lateral*left
            if self.calls % CORRECT_EVERY == 0:
                measured = measured_point(env, side, env._point_h[side], kin)[0]
                self.bias[side] = np.clip(self.bias[side] + CORRECT_GAIN*(goal - measured), -BIAS_LIMIT_M, BIAS_LIMIT_M)
            seed = body.copy()
            for n in arm_names(side):
                seed[names.index(n)] = q[names.index(n)]
            sol, _, _ = arm_ik(kin, base, seed, names, side, goal + self.bias[side], rotation,
                               point_h=env._point_h[side], iterations=40)
            for n, v in sol.items():
                i = names.index(n)
                q[i] = previous[i] + float(np.clip(v - previous[i], -MAX_STEP_RAD, MAX_STEP_RAD))
        self.q = q
        return q


class _CarryArm:
    """walk_to's ``arm`` (and tray_carry._turn's / _shift's) while carrying: both top-edge points held at goals fixed
    to the pelvis (``offsets`` {side: (ahead, left, up from the pelvis)}), closed loop every period on the measured
    body. The measured tray tilt turns both hands' fingers up or down (pitch about the robot's left) and moves the
    hands apart in height (roll) until the tray is level: a tray resting on the hands' top edges tips forward
    (8-23 deg open loop). SONIC's sag under the tray is corrected by the measured-hand bias; each period's IK
    is seeded at the natural arm (person_arm) for the corrected goal, re-solved every natural_every periods. A
    joint-space sag correction, each joint's measured tracking error integrated onto
    its command was tried and dropped (it bent the wrists 59-77 deg, batch b7)."""

    def __init__(self, env, offsets):
        self.env, self.offsets = env, offsets
        self.q = commanded_body(env)
        self.bias = {side: np.zeros(3) for side in SIDES}  # measured-hand (sag) correction, world
        self.pitch, self.roll, self.calls = GRIP_PITCH_RAD, 0., 0
        self.pitch_to, self.roll_to = self.pitch, self.roll  # the corrections' targets, eased into pitch / roll / bias
        self.bias_to = {side: np.zeros(3) for side in SIDES}
        self.max_tilt_deg = 0.
        self.tilt_control = True  # off once the tray rests on the table
        # {side: 7 joints}: each period's IK seed, the natural arm (person_arm) for the sag-corrected goal re-solved every
        # natural_every periods (0: never). Plain closed-loop IK from the last arm drifted to 40-60 deg wrists while
        # the natural arm for the same goals bends them about 20 deg (batches b4-b6, seed 15 offline)
        self.posture, self.natural_every = None, 25
        # the place holds only the thumb-up axis (it sets the tray's tilt), the fingers' heading free: with the full
        # grip rotation its natural arm bent the wrists 25-46 deg, 5-10 deg less with the axis alone (offline replay of
        # production 3's place starts; 14 of its 35 wrist misses were in the release after it). Free from the lift on,
        # the grip wandered and 12 of 16 dropped the tray or tipped a mug (b35)
        self.axis_h = None
        self.waist_to = None  # a waist yaw to ease towards (rad), None: as commanded

    def __call__(self, distance=None):
        env = self.env
        robot = env.robot
        kin = kinematics(env)
        names = list(robot.names)
        base = np.asarray(robot.obs['floating_base_pose'], float)
        body = np.asarray(robot.obs['body_q'], float).copy()
        yaw = robot.yaw()
        forward = np.r_[heading_vector(yaw)[:2], 0.]
        left = np.cross(UP, forward)
        self.calls += 1
        _, r = env._tray_pose()
        normal = r[:, 2]
        self.max_tilt_deg = max(self.max_tilt_deg, math.degrees(math.acos(float(np.clip(normal[2], -1., 1.)))))
        if self.calls % CORRECT_EVERY == 0 and self.tilt_control:
            self.pitch_to = float(np.clip(self.pitch_to + TILT_GAIN*float(normal @ forward), -TILT_LIMIT_RAD,
                                          TILT_LIMIT_RAD))
            self.roll_to = float(np.clip(self.roll_to + TILT_GAIN*float(normal @ left), -TILT_LIMIT_RAD, TILT_LIMIT_RAD))
        # each correction eased in over the periods until the next (applied as steps every 0.2 s they jolted the wrists
        # by the 0.05 rad/period cap and the tray's tilt rang up until a mug tipped, batches b23-b24)
        self.pitch += SMOOTH*(self.pitch_to - self.pitch)
        self.roll += SMOOTH*(self.roll_to - self.roll)
        # fingers up when the tray's top faces forward (its far side low): turn the grip about the left axis
        rotation = Rotation.from_rotvec(-self.pitch*left).as_matrix() @ grip_rotation(left, forward)
        previous = self.q.copy()
        q = self.q.copy()
        half = float(env.config['expert']['end_face_x_m']) + float(env.config['expert']['palm_gap_m'])
        resolve = self.natural_every and self.calls % self.natural_every == 1
        for side, sign in (('left', 1.), ('right', -1.)):
            ahead, lateral, up = self.offsets[side]
            goal = base[:3] + ahead*forward + lateral*left + up*UP
            goal[2] += sign*self.roll*half  # the top facing left (left side low): the left hand up
            if self.calls % CORRECT_EVERY == 0:
                measured = measured_point(env, side, env._point_h[side], kin)[0]
                bias = np.clip(self.bias_to[side] + CORRECT_GAIN*(goal - measured), -BIAS_LIMIT_M, BIAS_LIMIT_M)
                # sideways at most LATERAL_BIAS_M: the end boards stop the hands, and a correction saturating inwards
                # squeezed the tray and flexed the wrists ~10 deg past their command (batches b5-b9)
                along = float(bias @ left)
                bias -= (along - float(np.clip(along, -LATERAL_BIAS_M, LATERAL_BIAS_M)))*left
                self.bias_to[side] = bias
            self.bias[side] = self.bias[side] + SMOOTH*(self.bias_to[side] - self.bias[side])
            idx = [names.index(n) for n in arm_names(side)]
            seed = body.copy()
            seed[idx] = q[idx]
            if resolve:  # the natural arm (person_arm) for the corrected goal, now and then: the IK's seed
                sol, _ = person_arm(kin, base, seed, names, side, goal + self.bias[side], rotation,
                                    env._point_h[side], prev=q[idx], starts=30, axis_h=self.axis_h)
                if sol is not None:
                    self.posture = self.posture or {}
                    self.posture[side] = np.array([sol[n] for n in arm_names(side)])
            if self.posture is not None and side in self.posture:
                seed[idx] = self.posture[side]
            sol, _, _ = arm_ik(kin, base, seed, names, side, goal + self.bias[side], rotation,
                               point_h=env._point_h[side], iterations=40, axis_h=self.axis_h)
            for n, v in sol.items():
                i = names.index(n)
                q[i] = previous[i] + float(np.clip(v - previous[i], -MAX_STEP_RAD, MAX_STEP_RAD))
        if self.waist_to is not None:  # the waist eased back to straight (after the grasp's turn towards the tray)
            i = names.index('waist_yaw_joint')
            q[i] += float(np.clip(self.waist_to - q[i], -WAIST_STEP_RAD, WAIST_STEP_RAD))
        self.q = q
        return q


def splayed_rotation(side, left_axis, forward, out_rad) -> np.ndarray:
    """grip_rotation with the fingers turned ``out_rad`` outwards (away from the tray) about the vertical: at the wide
    raised and pre-grasp poses 10 deg brings the wrist bend from 24-34 to 5-10 deg."""
    sign = 1. if side == 'left' else -1.
    turn = Rotation.from_rotvec(sign*out_rad*UP).as_matrix()
    f = turn @ np.asarray(forward, float)
    return grip_rotation(np.cross(UP, f), f)


def grip_rotation(left_axis, forward) -> np.ndarray:
    """hand_base_link rotation of both hands: fingers along ``forward``, thumb up, palm towards the tray's centre
    (x_h = -left_axis for both: the right palm normal -x_h points left, the left palm normal +x_h points right)."""
    x = -np.asarray(left_axis, float)
    y = np.asarray(forward, float)
    return np.column_stack((x, y, np.cross(x, y)))


def arm_names(side):
    return [f'{side}_{j}_joint' for j in ARM_JOINTS]


def person_arm(kin, root, body, names, side, goal_p, goal_r, point_h, *, prev=None, starts=ARM_STARTS, seed=0,
               axis_h=None):
    """Multi-start ``arm_ik`` keeping only a person's arm (SHOULDER_PITCH_MAX_RAD, ELBOW_MAX_RAD, the elbow below
    the shoulder and out from the torso's centre plane, PERSON_TIERS: the strict tier first, the relaxed one only
    when the strict one has no solution), the wrist nearest neutral and, given ``prev`` (that arm's joints), the
    nearest to it. ``axis_h``: only that hand axis is turned onto the goal's. Returns (joints dict or None,
    figures)."""
    arm = arm_names(side)
    lo = np.array([kin.model.joint(n).range[0] for n in arm])
    hi = np.array([kin.model.joint(n).range[1] for n in arm])
    out_sign = 1. if side == 'left' else -1.
    rng = np.random.default_rng(seed)
    base = np.asarray(body, float)
    found = []  # (values, sol, elbow below shoulder m, elbow out m)
    for k in range(starts):
        start = base.copy()
        if k == 0 and prev is not None:
            guess = np.asarray(prev, float)
        else:
            guess = lo + rng.random(7)*(hi - lo)
            guess[0] = rng.uniform(-1.2, SHOULDER_PITCH_MAX_RAD)
            guess[3] = rng.uniform(-.8, ELBOW_MAX_RAD)
            guess[4:] *= .3
        for n, v in zip(arm, guess):
            start[names.index(n)] = v
        sol, ep, er = arm_ik(kin, root, start, names, side, goal_p, goal_r, point_h=point_h, axis_h=axis_h,
                             iterations=150)
        if ep > .006 or er > .03:
            continue
        values = np.array([sol[n] for n in arm])
        if values[0] > SHOULDER_PITCH_MAX_RAD or values[3] > ELBOW_MAX_RAD:
            continue
        kin.set(root, {**dict(zip(names, base)), **sol})
        torso_p, torso_r = kin.body_pose('torso_link')
        elbow_w = kin.body_pose(f'{side}_elbow_link')[0]
        below = float(kin.body_pose(f'{side}_shoulder_pitch_link')[0][2] - elbow_w[2])
        found.append((values, sol, below, float(out_sign*(torso_r.T @ (elbow_w - torso_p))[1])))
    kin.set(root, dict(zip(names, base)))
    for tier, (min_below, (out_lo, out_hi)) in enumerate(PERSON_TIERS):
        best = None
        for values, sol, below, out in found:
            if below < min_below or not out_lo <= out <= out_hi:
                continue
            cost = float(values[5]**2 + values[6]**2 + .15*values[4]**2)
            if prev is not None:
                cost += PREV_WEIGHT*float(np.sum((values - np.asarray(prev, float))**2))
            if best is None or cost < best[0]:
                best = (cost, sol, dict(deviation_rad=float(values[5]), flexion_rad=float(values[6]),
                                        forearm_rad=float(values[4]), elbow_out_m=out, elbow_below_m=below,
                                        cost=cost, tier=tier, solutions=len(found)))
        if best is not None:
            return best[1], best[2]
    return None, dict(found=False, starts=starts, solutions=len(found))


class tray_carry(TaskEnv):  # noqa: N801 (RoboDojo rule: class name == task id)
    read_contacts = True

    # expert ----------------------------------------------------------------------------------------------------------

    def play_expert(self) -> None:
        self.expert_record = {}
        self._expert_playing = True
        try:
            self._play()
        finally:
            import json
            self._expert_playing = False
            path = self.out_dir/'expert_record.json'
            self.expert_record['track'] = getattr(self, '_track', [])
            path.write_text(json.dumps(dict(stage=self.stage, notices=list(self.notices), **self.expert_record),
                                       indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))

    def _play(self) -> None:
        e = self.config['expert']
        record = self.expert_record
        self._point_h = {side: top_edge_point(side) for side in SIDES}
        self._hand_height = max(hand_height(side) for side in SIDES)
        self._tray_bodies = object_bodies(self, e['tray'])
        # the arm IK's shoulder yaw kept where SONIC follows it: commanded past ~0.45 rad it stayed at 0.42, the
        # correction wound up to the elbow's straight limit and the hand missed its lip (batches b17-b19, 9 of 16)
        kin = kinematics(self)
        for side in SIDES:
            kin.model.joint(f'{side}_shoulder_yaw_joint').range[:] = (-SHOULDER_YAW_MAX_RAD, SHOULDER_YAW_MAX_RAD)

        self.stage = 'open_hands'
        record['open_rad'] = hands_open(self)

        self.stage = 'walk_to_counter'
        centre, left, forward = self._tray_frame(towards=self.robot.pelvis_pose()[0])
        # aimed stance_side_aim_m to the robot's left: SONIC stopped 4 cm (up to 11 cm) right of it, and the far-out
        # left hand missed its lip (batch b18: 6 of 16)
        stance = centre[:2] - float(e['counter_reach_m'])*forward[:2] + float(e['stance_side_aim_m'])*left[:2]
        yaw = math.degrees(math.atan2(forward[1], forward[0]))
        # the hands come up during the walk, palm in, high and wide: their bottoms raise_clear_m over the lips' tops,
        # the palms raise_out_m outside the lip tips (nothing to touch: contacts with the tray, the counter and a
        # cabinet made SONIC step back); closed loop on the measured hands once raised (the forward
        # arms sag ~7 cm)
        edge_z = centre[2] + float(e['lip_under_z_m']) - float(e['under_m']) + float(e['raise_above_m'])
        lateral = float(e['lip_tip_x_m']) + float(e['raise_out_m'])
        # raise_reach_m ahead of the pelvis during the walk, short of the stance's counter_reach_m: the hands, fixed to
        # the pelvis's heading 0.45 m out, swept inside the tray's end and pushed it while the robot walked in at an
        # angle (16 of 59 production-2 episodes, 1-33 cm; bar_c6 9137 13 cm); natural arms exist only from 0.38 m, so
        # the walk also faces the counter for its last face_goal_within_m (the robot was 21-32 deg off at the pushes)
        reach = float(e.get('raise_reach_m', e['counter_reach_m']))
        raised = self._raised_row(edge_z, reach, lateral, stance, yaw)
        start = np.asarray(self.robot.obs['body_q'], float).copy()
        lo, hi = map(float, e['raise_from_to_m'])
        raise_arm = _RaiseArm(self, start, raised, reach, lateral, edge_z, lo, hi)
        # holding both (open) hands: walk_to's final turn keeps the streamed arms (without it SONIC took the arms
        # back at the stop and they fell onto the counter)
        # facing the counter for the walk's last face_goal_within_m: the stop then needs no turn in place (an arrival
        # 5-20 deg off took a 2-4 s turn); counter_max_walks / counter_radius_m: one walk up to the
        # counter, no re-walks for SONIC's +-6 cm stop (the second walk and the stance correction were the fidgeting
        # before the grasp); counter_via_back_m: through a point that far back on the tray's axis, so
        # the last stretch is a straight forward walk already facing the counter (facing it while walking crabwise
        # from an off-axis start stopped 10 cm aside); counter_coast_s: SONIC coasted 0.41 s x the
        # approach speed after the stop (resid 5.6 cm over 145 counter walks), not COAST_S's 0.5: the walk
        # stopped short and half the stances needed the 4-5 s correction
        record['counter_walk'] = walk_to(self, stance, yaw, float(e['speed_mps']), arm=raise_arm, holding=SIDES,
                                         face_goal_within_m=e.get('face_goal_within_m'),
                                         max_walks=int(e.get('counter_max_walks', 3)),
                                         via=([stance - float(e['counter_via_back_m'])*forward[:2]]
                                              if e.get('counter_via_back_m') else ()),
                                         radius_m=e.get('counter_radius_m'),
                                         coast_s=float(e.get('counter_coast_s', COAST_S)),
                                         slow_from_m=float(e['slow_from_m']) or None,
                                         slow_speed_mps=float(e['slow_speed_mps']), arm_during_settle=True)
        # carried into the orient at most INHERIT_BIAS_M per axis: a raise correction saturated at 8 cm sent the next
        # IK to a straight, twisted arm SONIC could not follow and the hand missed its lip (batch b17, seeds 21-22)
        record['raise_bias'] = {k: np.clip(v, -INHERIT_BIAS_M, INHERIT_BIAS_M).tolist() for k, v in raise_arm.bias.items()}
        # one short correction only when the stance is off (b6's stance correction): 4-6 cm sideways left one hand out
        # of reach of its lip (batch b15)
        centre, left, forward = self._tray_frame(forward=forward)
        off = np.asarray(self.robot.pelvis_pose()[0][:2], float) - (centre[:2] - float(e['counter_reach_m'])*forward[:2])
        side_off, depth_off = float(off @ left[:2]), float(off @ forward[:2])
        record['stance_offset_m'] = [side_off, depth_off]
        # stance_corrections (default 1): that many corrections while the stance is still off (no hand
        # reached its lip in 7 of 7 episodes whose pelvis stayed 0.52 m or more behind the tray)
        for attempt in range(int(e.get('stance_corrections', 1))):
            if attempt:
                off = np.asarray(self.robot.pelvis_pose()[0][:2], float) - (centre[:2] - float(e['counter_reach_m'])*forward[:2])
                side_off, depth_off = float(off @ left[:2]), float(off @ forward[:2])
                record.setdefault('stance_offsets_after_m', []).append([side_off, depth_off])
            if not (abs(side_off) > float(e['stance_side_tol_m']) or abs(depth_off) > float(e['stance_depth_tol_m'])):
                break
            record['stance_correction'] = walk_to(
                self, centre[:2] - float(e['counter_reach_m'])*forward[:2], yaw, float(e['correct_speed_mps']),
                arm=raise_arm, holding=SIDES, face_travel=False, radius_m=.02, max_walks=1, final_turn=True,
                # within correct_timeout_s, then on with a notice: for a 4-5 cm step SONIC stepped in place for the
                # whole 10.8 s default budget
                timeout_s=e.get('correct_timeout_s'))
        self._stop('walk_to_counter')

        self.stage = 'orient_hands'
        record['view_waist_rad'] = self._centre_view(float(e['view_turn_s']))
        centre, left, forward = self._tray_frame(forward=forward)
        lip_z = centre[2] + float(e['lip_under_z_m'])
        out = float(e['palm_gap_m']) + float(e['ready_out_m'])
        goals = self._lip_goals(centre, left, forward, lip_z - float(e['under_m']), out,
                                math.radians(float(e['splay_deg'])))
        record['orient'] = self._move(goals, float(e['orient_s']), settle_s=float(e.get('orient_settle_s', .4)), correct=False,
                                      bias=record['raise_bias'])
        # the converges end within converge_tol_m or after *_converge_s: at 1 cm / 1.6 s they ran out in most
        # episodes (1.5-4 cm left) and the hands hunted back and forth for 3 s before the grasp
        tol = float(e.get('converge_tol_m', .01))
        record['orient_converge'] = self._converge(goals, bias=record['raise_bias'], tol_m=tol,
                                                   max_s=float(e.get('orient_converge_s', 1.6)))
        self._stop('orient_hands')

        self.stage = 'approach'
        goals = self._lip_goals(centre, left, forward, lip_z - float(e['under_m']), float(e['palm_gap_m']))
        # approach_closed_loop false: the short straight-in move as a smooth joint path (closed loop on the measured
        # body, the elbow swung +-0.1 rad every 0.2 s on the way in)
        record['approach'] = self._move(goals, float(e['approach_s']), closed_loop=bool(e.get('approach_closed_loop', True)),
                                        bias=_clip_bias(record['orient_converge']['bias']), correct=False)
        record['approach_converge'] = self._converge(goals, bias=_clip_bias(record['orient_converge']['bias']), tol_m=tol,
                                                     max_s=float(e.get('approach_converge_s', 1.6)))
        record['under_lips'] = self._under_lips()
        bad = [side for side, v in record['under_lips'].items() if not v['under']]
        # approach_retries (default 0): a hand still short of its lip gets that many more converges before the episode
        # is given up (9 of 12 lip failures were a hand 2-7 cm short when approach_converge_s ran out)
        for _ in range(int(e.get('approach_retries', 0))):
            if not bad:
                break
            record.setdefault('approach_retry', []).append(dict(bad=bad, under_lips=record['under_lips']))
            record['approach_converge'] = self._converge(goals, bias=record['approach_converge']['bias'], tol_m=tol,
                                                         max_s=float(e.get('approach_retry_s', 1.6)))
            record['under_lips'] = self._under_lips()
            bad = [side for side, v in record['under_lips'].items() if not v['under']]
        if bad:
            raise ExpertFailure(f'hands not under the lips after the approach: {bad} {record["under_lips"]}')
        self._stop('approach')

        self.stage = 'close'
        hold = np.asarray(e['hold_cmd'], float)
        self.robot.set_hands(hold, hold)
        self.control_period(_periods(self, float(e['close_s'])))
        self._stop('close')

        self.stage = 'lift'
        # closed loop from the start: the measured tray tilt turns the hands' fingers up (the lip's centre sits ahead
        # of the hands' support and the tray pitched forward 8-15 deg as it rose)
        z0 = float(self._tray_pose()[0][2])
        carry_arm = self._carry_arm()
        rise = np.r_[0., 0., float(e['under_m']) + float(e['lift_m'])]
        self._shift(carry_arm, rise, float(e['lift_s']), posture_to=self._natural_arms(rise, carry_arm))
        record['lift_level'] = self._hold(carry_arm, .4)
        record['lift_tilt_deg'] = self.tray_state()['tilt_deg']
        contacts = {side: hand_contacts(self, side, self._tray_bodies) for side in SIDES}
        risen = float(self._tray_pose()[0][2]) - z0
        record['lifted'] = dict(contacts=contacts, risen_m=risen, mugs=self._mug_state())
        if risen < .4*float(e['lift_m']) or not all(c['palm'] or c['fingers'] for c in contacts.values()):
            raise ExpertFailure(f'tray not lifted by both hands: rose {risen*100:.1f} cm, contacts {contacts}')
        self._check_mugs('lift')
        self._stop('lift')

        self.stage = 'carry_pose'
        # the tray in to the carry pose, still over the counter (its bottom carry_z_m - lip_under_z_m up)
        heading = np.r_[heading_vector(self.robot.yaw())[:2], 0.]
        pelvis = np.asarray(self.robot.pelvis_pose()[0], float)
        centre, _ = self._tray_pose()
        edges = np.mean([measured_point(self, side, self._point_h[side])[0] for side in SIDES], axis=0)
        ahead = float((centre - pelvis) @ heading)
        delta = (float(e['carry_reach_m']) - ahead)*heading + np.r_[0., 0., float(e['carry_z_m']) - edges[2]]
        carry_arm.waist_to = 0.  # straight again (turned towards the tray for the cameras during the grasp)
        # and squared to the body: both hands equally far ahead, either side of the pelvis's axis (the tray turned and
        # moved in the hands, at most SQUARE_MAX_M per hand and axis). Gripped at an angle and held there, the forward
        # hand's wrist yawed 45-63 deg through the carry (b32 seeds 18, 24, 29: the stance off the tray's axis)
        ahead_mean = float(np.mean([carry_arm.offsets[side][0] for side in SIDES]))
        lateral_mean = float(np.mean([carry_arm.offsets[side][1] for side in SIDES]))
        square = {side: np.clip(np.r_[ahead_mean - carry_arm.offsets[side][0], -lateral_mean, 0.],
                                -SQUARE_MAX_M, SQUARE_MAX_M) for side in SIDES}
        record['carry_square_m'] = {side: v.round(4).tolist() for side, v in square.items()}
        self._shift(carry_arm, delta, float(e['carry_s']), posture_to=self._natural_arms(delta, carry_arm, square),
                    per_side=square)
        self._check_mugs('carry pose')
        self._stop('carry_pose')

        # while carrying, each period's IK seed drifts towards the natural arms of the carry pose (plain closed-loop IK
        # drifted the right wrist to 52-65 deg, batch b2)
        record['carry_level'] = self._hold(carry_arm, float(e['level_s']))
        record['carry_tilt_deg'] = self.tray_state()['tilt_deg']

        if e.get('exit_turn_to_table'):
            # no walking backwards. In the open room (office bar) the robot turns in place at the
            # counter to face the table's stance, walks to it facing forward and turns to the table at the end
            goal_centre, table_forward = self._place_goal()
            yaw = math.degrees(math.atan2(table_forward[1], table_forward[0]))
            stance = goal_centre[:2] - float(e['table_reach_m'])*table_forward[:2]
            # the last table_via_back_m of the walk runs along the table's axis: arriving across it, walk_to's final
            # turn spun the robot ~40 deg in 0.3 s and the mugs slid over
            back = float(e.get('table_via_back_m', 0.))
            via = [stance - back*table_forward[:2]] if back > 0. else []
            step = float(e.get('counter_step_back_m', 0.))
            if step > 0.:
                # one short step back from the counter first (not a walk out backwards). Turning
                # right at it, the tray stayed over the island for the first ~80 deg with ~4 cm to spare; the arms'
                # sag dragged it there and it dropped off the edge and tipped a mug (3 of 8)
                self.stage = 'step_back'
                here = np.asarray(self.robot.pelvis_pose()[0][:2], float)
                facing = heading_vector(self.robot.yaw())[:2]
                top0 = {side: np.asarray(v, float).copy() for side, v in carry_arm.offsets.items()}
                share = float(e.get('step_back_lower_share', 0.))  # of carry_drop_m, once the tray clears the counter

                def step_arm(distance=None):
                    # carried high over the counter the wrists reached 42-48 deg (bar b3): lowered as soon as the
                    # tray is past the counter's edge (from 0.12 m of the step on)
                    moved = float(np.linalg.norm(np.asarray(self.robot.pelvis_pose()[0][:2]) - here))
                    u = float(np.clip((moved - .12)/max(step - .12, .05), 0., 1.))*share
                    carry_arm.offsets = {side: tuple(top0[side] - np.r_[0., 0., u*float(e['carry_drop_m'])])
                                         for side in SIDES}
                    return carry_arm() if distance is None else carry_arm(distance)

                record['step_back'] = walk_to(self, here - step*facing, math.degrees(self.robot.yaw()),
                                              float(e['back_speed_mps']), holding=SIDES, face_travel=False,
                                              radius_m=.06, final_turn=False, arm=step_arm, arm_during_settle=True)
                carry_arm.offsets = {side: tuple(top0[side] - np.r_[0., 0., share*float(e['carry_drop_m'])])
                                     for side in SIDES}
                self._check_mugs('step back')
            self.stage = 'turn'
            pelvis = np.asarray(self.robot.pelvis_pose()[0][:2], float)
            travel = math.degrees(math.atan2(*((via[0] if via else stance) - pelvis)[::-1]))
            from humanoid_newton.env.robot import wrap_angle
            yaw0 = self.robot.yaw()
            left = math.degrees(wrap_angle(math.radians(travel) - yaw0))
            legs = [math.degrees(yaw0) + left/2., travel] if abs(left) > 100. else [travel]
            top = {side: np.asarray(v, float).copy() for side, v in carry_arm.offsets.items()}
            drop = float(e['carry_drop_m'])*(1. - (float(e.get('step_back_lower_share', 0.)) if step > 0. else 0.))

            def turn_arm(distance=None):
                # the tray lowered by carry_drop_m during the turn, from a quarter of it on (clear of the counter by
                # then): carried at the counter's height all the way the wrists bent 42-54 deg
                turned = abs(math.degrees(wrap_angle(self.robot.yaw() - yaw0)))/max(abs(left), 1.)
                start = float(e.get('turn_lower_from', .25))
                u = float(np.clip((turned - start)/.6, 0., 1.))
                u = u*u*(3. - 2.*u)
                carry_arm.offsets = {side: tuple(top[side] - np.r_[0., 0., u*drop]) for side in SIDES}
                return carry_arm() if distance is None else carry_arm(distance)

            record['turn_left_deg'] = [self._turn(t, float(e['turn_rate_deg_s']), turn_arm) for t in legs]
            carry_arm.offsets = {side: tuple(top[side] - np.r_[0., 0., drop]) for side in SIDES}
            self._check_mugs('turn')
            self.stage = 'walk_to_table'
            if via:
                # to the point behind the stance, a slow turn in place onto the table's axis, then straight in: walk_to
                # rounding the via point turned 74 deg in a step and a mug slid over
                record['table_walk_via'] = walk_to(self, via[0], travel, float(e['carry_speed_mps']), holding=SIDES,
                                                   face_travel=True, final_turn=False, arm=carry_arm,
                                                   arm_during_settle=True)
                self._check_mugs('walk to the table')
                record['table_turn_left_deg'] = self._turn(yaw, float(e['turn_rate_deg_s']), carry_arm)
            record['table_walk'] = walk_to(self, stance, yaw, float(e['carry_speed_mps']), holding=SIDES,
                                           face_travel=True, arm=carry_arm, arm_during_settle=True)
            record['carry_max_tilt_deg'] = carry_arm.max_tilt_deg
            self._check_mugs('walk to the table')
            self._stop('walk_to_table')
            return self._finish(record, carry_arm)

        self.stage = 'back_off'
        # straight back out of the kitchen aisle, still facing the counter: turning in the aisle swept the tray into
        # the bar's stools and tipped the mugs
        counter_yaw = math.degrees(self.robot.yaw())
        # the tray lowered by carry_drop_m once the robot is clear of the counter (0.35-0.75 m back): the 1.0 m carry
        # over it put the hands where the wrists bend 35-47 deg up (batch b10)
        start_xy = np.asarray(self.robot.pelvis_pose()[0][:2], float).copy()
        top = {side: np.asarray(v, float).copy() for side, v in carry_arm.offsets.items()}
        drop = float(e['carry_drop_m'])

        def back_arm(distance):
            moved = float(np.linalg.norm(np.asarray(self.robot.pelvis_pose()[0][:2]) - start_xy))
            u = float(np.clip((moved - .35)/.4, 0., 1.))
            u = u*u*(3. - 2.*u)
            carry_arm.offsets = {side: tuple(top[side] - np.r_[0., 0., u*drop]) for side in SIDES}
            return carry_arm(distance)

        record['back_off'] = walk_to(self, e['back_off_xy_m'], counter_yaw, float(e['back_speed_mps']),
                                     holding=SIDES, face_travel=False, radius_m=float(e['back_off_radius_m']),
                                     final_turn=False, arm=back_arm, arm_during_settle=True)
        carry_arm.offsets = {side: tuple(top[side] - np.r_[0., 0., drop]) for side in SIDES}
        self._check_mugs('back off')

        self.stage = 'turn'
        goal_centre, table_forward = self._place_goal()
        yaw = math.degrees(math.atan2(table_forward[1], table_forward[0]))
        record['turn_left_deg'] = self._turn(yaw, float(e['turn_rate_deg_s']), carry_arm)
        self._check_mugs('turn')

        self.stage = 'walk_to_table'
        stance = goal_centre[:2] - float(e['table_reach_m'])*table_forward[:2]
        record['table_walk'] = walk_to(self, stance, yaw, float(e['carry_speed_mps']), holding=SIDES,
                                       face_travel=False, arm=carry_arm, arm_during_settle=True)
        record['carry_max_tilt_deg'] = carry_arm.max_tilt_deg
        self._check_mugs('walk to the table')
        self._stop('walk_to_table')

        return self._finish(record, carry_arm)

    def _finish(self, record, carry_arm):
        """The place and the release (and whatever followed them in run_expert)."""
        self.stage = 'place'
        record['place'] = self._place(carry_arm)
        self._stop('place')

        self.stage = 'release'
        record['release'] = self._release(carry_arm)
        self.stage = 'stand_by'
        hold_command = commanded_body(self)
        self.robot.command(mode=0, upper_body=hold_command, upper_body_velocity=np.zeros(len(hold_command)))
        self.control_period(_periods(self, 1.0))

    def _raised_row(self, edge_z, reach_m, lateral_m, stance_xy, yaw_deg) -> np.ndarray:
        """The 29 body joints (robot.names order) with both hands palm in, thumbs up, fingers forward, their top
        edges at world height ``edge_z``, ``reach_m`` ahead of and ``lateral_m`` either side of the pelvis at the
        stance (natural multi-start IK on the present body moved to the stance: only the pelvis-relative pose
        matters)."""
        robot = self.robot
        kin = kinematics(self)
        names = list(robot.names)
        body = np.asarray(robot.obs['body_q'], float).copy()
        root = np.asarray(robot.obs['floating_base_pose'], float).copy()
        yaw = math.radians(yaw_deg)
        root[:2] = stance_xy
        root[3:7] = [math.cos(yaw/2.), 0., 0., math.sin(yaw/2.)]
        forward = np.r_[heading_vector(yaw)[:2], 0.]
        left = np.cross(UP, forward)
        out = math.radians(float(self.config['expert']['splay_deg']))
        for n in WAIST:  # upright: a waist held at the walk's 0.14 rad lean made SONIC step back 8-13 cm (105639)
            body[names.index(n)] = 0.
        row = body.copy()
        for side, sign in (('left', 1.), ('right', -1.)):
            goal = np.r_[root[:2], edge_z] + reach_m*forward + sign*lateral_m*left
            sol, figures = person_arm(kin, root, body, names, side, goal, splayed_rotation(side, left, forward, out),
                                      self._point_h[side])
            if sol is None:
                raise ExpertFailure(f'no natural {side} arm for the raised hands: {figures}')
            for n, v in sol.items():
                row[names.index(n)] = v
            self.expert_record.setdefault('raised', {})[side] = figures
        return row

    def _move(self, goals, duration_s, *, mode=None, height=None, closed_loop=False, settle_s=0., bias=None,
              correct=True, axis_h=None) -> dict:
        """Move each hand's top-edge point to its goal ({side: (position, rotation)}, world) in ``duration_s``, then
        hold ``settle_s`` closed loop (bimanual.move_hands' scheme with person_arm in place of natural_arm_ik).
        Not ``closed_loop``: a smoothstep joint path to person_arm's goal arm (seeded with the present command, so
        the arm stays on its branch). ``closed_loop``: the point along the straight line, arm_ik on the measured body
        every period seeded with the command. ``mode``/``height``: SONIC's planner mode and (squat, 4) the pelvis
        height at the end, interpolated. Returns the measured end errors, the bias, the figures."""
        robot = self.robot
        kin = kinematics(self)
        names = list(robot.names)
        held = robot.held_command()
        mode = held.get('mode', 0) if mode is None else int(mode)
        pelvis_z = float(robot.pelvis_pose()[0][2])
        h0 = held.get('height')
        h0 = pelvis_z if h0 is None or h0 < 0 else float(h0)
        h1 = h0 if height is None else float(height)
        q = commanded_body(self)
        bias = {side: np.zeros(3) if not bias or side not in bias else np.asarray(bias[side], float).copy()
                for side in goals}
        same = mode == held.get('mode', 0) and abs(h1 - h0) < .02
        root = (np.asarray(robot.obs['floating_base_pose'], float).copy() if same
                else predicted_root(self, h1 if mode == 4 else None))
        body_goal = np.asarray(robot.obs['body_q'], float).copy() if same else q.copy()
        start_arm, goal_arm, figures = {}, {}, {}
        for side, (goal_p, goal_r) in goals.items():
            arm = arm_names(side)
            start_arm[side] = np.array([q[names.index(n)] for n in arm])
            if closed_loop:
                continue
            seed_body = body_goal.copy()
            for n, v in zip(arm, start_arm[side]):
                seed_body[names.index(n)] = v
            sol, fig = person_arm(kin, root, seed_body, names, side, np.asarray(goal_p) + bias[side],
                                  np.asarray(goal_r), self._point_h[side], prev=start_arm[side])
            if sol is None:
                sol, ep, er = arm_ik(kin, root, seed_body, names, side, np.asarray(goal_p) + bias[side],
                                     np.asarray(goal_r), point_h=self._point_h[side], iterations=200)
                fig = dict(fallback=True, position_m=ep, rotation_rad=er)
                _notice(self, f'{side} arm: no person-like solution, plain IK ({ep*100:.1f} cm)')
            goal_arm[side] = np.array([sol[n] for n in arm])
            figures[side] = fig
        moving = _periods(self, duration_s)
        total = moving + (_periods(self, settle_s) if settle_s else 0)
        start_point = {side: measured_point(self, side, self._point_h[side], kin)[0] for side in goals}
        dt = CONTROL_STEPS*self.scene.dt_s
        previous = q.copy()
        k = 0
        for k in range(total):
            s = min(1., (k + 1)/moving)
            s = s*s*(3. - 2.*s)
            base = np.asarray(robot.obs['floating_base_pose'], float)
            body = np.asarray(robot.obs['body_q'], float).copy()
            for side, (goal_p, goal_r) in goals.items():
                arm = arm_names(side)
                if k < moving and not closed_loop:
                    for n, v in zip(arm, start_arm[side] + s*(goal_arm[side] - start_arm[side])):
                        q[names.index(n)] = v
                    continue
                if (k >= moving + _periods(self, CORRECT_AFTER_S) and correct
                        and (k - moving) % CORRECT_EVERY == 0):
                    measured = measured_point(self, side, self._point_h[side], kin)[0]
                    bias[side] = np.clip(bias[side] + CORRECT_GAIN*(np.asarray(goal_p) - measured),
                                         -BIAS_LIMIT_M, BIAS_LIMIT_M)
                target = (start_point[side] + s*(np.asarray(goal_p) + bias[side] - start_point[side])
                          if k < moving else np.asarray(goal_p) + bias[side])
                seed = body.copy()
                for n in arm:
                    seed[names.index(n)] = q[names.index(n)]
                sol, _, _ = arm_ik(kin, base, seed, names, side, target, np.asarray(goal_r),
                                   point_h=self._point_h[side], axis_h=axis_h, iterations=40)
                for n, v in sol.items():
                    i = names.index(n)
                    q[i] = previous[i] + float(np.clip(v - previous[i], -MAX_STEP_RAD, MAX_STEP_RAD))
            velocity = (q - previous)/dt
            previous = q.copy()
            robot.command(mode=mode, height=h0 + s*(h1 - h0) if mode == 4 else None, upper_body=q.copy(),
                          upper_body_velocity=velocity)
            self.control_period(1)
        errors = {}
        for side, (goal_p, goal_r) in goals.items():
            measured, r = measured_point(self, side, self._point_h[side], kin)
            turn = Rotation.from_matrix(np.asarray(goal_r) @ r.T).as_rotvec()
            errors[side] = dict(position_m=float(np.linalg.norm(np.asarray(goal_p) - measured)),
                                rotation_deg=math.degrees(float(np.linalg.norm(turn))))
        return dict(errors=errors, bias={side: b.tolist() for side, b in bias.items()}, periods=k + 1,
                    figures=figures)

    def _level_offsets(self):
        """Height corrections (m) for the left and right hand goals that level the held tray: its long axis's
        rise towards the robot's left, split between the hands."""
        _, r = self._tray_pose()
        axis = r[:, 0]
        left = np.cross(UP, np.r_[heading_vector(self.robot.yaw())[:2], 0.])
        rise = float(axis[2]) if axis @ left > 0 else -float(axis[2])  # per metre along the axis towards the left
        half = float(self.config['expert']['end_face_x_m']) + float(self.config['expert']['palm_gap_m'])
        return {'left': -rise*half, 'right': rise*half}

    def _converge(self, goals, *, tol_m=.01, max_s=1.6, bias=None, mode=None, height=None, level=False,
                  axis_h=None) -> dict:
        """Hold the goals closed loop, correcting each hand's measured top-edge error (half of it every 0.1 s, the
        bias within BIAS_LIMIT_M), until both are within ``tol_m`` or ``max_s`` passed."""
        robot = self.robot
        kin = kinematics(self)
        names = list(robot.names)
        held = robot.held_command()
        mode = held.get('mode', 0) if mode is None else int(mode)
        bias = {side: np.zeros(3) if not bias or side not in bias else np.asarray(bias[side], float).copy()
                for side in goals}
        q = commanded_body(self)
        previous = q.copy()
        dt = CONTROL_STEPS*self.scene.dt_s
        errors, k = {}, 0
        goals = {side: (np.asarray(p, float).copy(), r) for side, (p, r) in goals.items()}
        for k in range(_periods(self, max_s)):
            if level and k % CORRECT_EVERY == 0:  # move the hands' goals in height until the tray is level
                for side, dz in self._level_offsets().items():
                    goals[side][0][2] += .5*dz
            errors = {side: np.asarray(goals[side][0]) - measured_point(self, side, self._point_h[side], kin)[0]
                      for side in goals}
            if all(np.linalg.norm(err) < tol_m for err in errors.values()) and k >= 5:
                break
            if k % CORRECT_EVERY == 0:
                for side in goals:
                    bias[side] = np.clip(bias[side] + CORRECT_GAIN*errors[side], -BIAS_LIMIT_M, BIAS_LIMIT_M)
            base = np.asarray(robot.obs['floating_base_pose'], float)
            body = np.asarray(robot.obs['body_q'], float).copy()
            for side, (goal_p, goal_r) in goals.items():
                seed = body.copy()
                for n in arm_names(side):
                    seed[names.index(n)] = q[names.index(n)]
                sol, _, _ = arm_ik(kin, base, seed, names, side, np.asarray(goal_p) + bias[side], np.asarray(goal_r),
                                   point_h=self._point_h[side], axis_h=axis_h, iterations=40)
                for n, v in sol.items():
                    i = names.index(n)
                    q[i] = previous[i] + float(np.clip(v - previous[i], -MAX_STEP_RAD, MAX_STEP_RAD))
            velocity = (q - previous)/dt
            previous = q.copy()
            robot.command(mode=mode, height=held.get('height') if mode == 4 else None, upper_body=q.copy(),
                          upper_body_velocity=velocity)
            self.control_period(1)
        return dict(errors_m={side: float(np.linalg.norm(err)) for side, err in errors.items()},
                    bias={side: b.tolist() for side, b in bias.items()}, periods=k + 1)

    def _natural_arms(self, delta, arm, per_side=None) -> dict:
        """person_arm's arms (7 joints per side) for both hands moved by ``delta`` (world) from where they measure,
        with the carry's pitch kept, on the measured body."""
        robot = self.robot
        kin = kinematics(self)
        names = list(robot.names)
        base = np.asarray(robot.obs['floating_base_pose'], float)
        body = commanded_body(self)
        forward = np.r_[heading_vector(robot.yaw())[:2], 0.]
        left = np.cross(UP, forward)
        rotation = Rotation.from_rotvec(-arm.pitch*left).as_matrix() @ grip_rotation(left, forward)
        out = {}
        for side in SIDES:
            goal = measured_point(self, side, self._point_h[side], kin)[0] + np.asarray(delta, float)
            if per_side is not None:  # (ahead, left, up) of the robot
                extra = np.asarray(per_side[side], float)
                goal = goal + extra[0]*forward + extra[1]*left + extra[2]*UP
            prev = np.array([body[names.index(n)] for n in arm_names(side)])
            sol, fig = person_arm(kin, base, body, names, side, goal, rotation, self._point_h[side], prev=prev,
                                  axis_h=arm.axis_h)
            out[side] = prev if sol is None else np.array([sol[n] for n in arm_names(side)])
            self.expert_record.setdefault('place_natural', {})[side] = fig
        return out

    def _centre_view(self, seconds) -> float:
        """Turn the waist (yaw, the arms' joints held) so the hands' widest places sit symmetrically in the head camera:
        both hands then stay whole in its view through the grasp (standing ~4 cm off the tray's
        axis the outer hand left the image by 8-16 px). Returns the commanded waist yaw (rad)."""
        from humanoid_newton.rendering.robot_cameras import USD_TO_OPENCV, mount_pose
        robot = self.robot
        kin = kinematics(self)
        names = list(robot.names)
        i = names.index('waist_yaw_joint')
        cam_p, cam_r = mount_pose('ego_view')
        e = self.config['expert']
        half = float(e['end_face_x_m']) + float(e['palm_gap_m']) + float(e['ready_out_m'])
        hand_links = {side: [kin.model.body(b).name for b in range(kin.model.nbody)
                             if kin.model.body(b).name.startswith(f'{side}_hand')] for side in SIDES}

        def offset():
            # the two hands' widest places (the orient's palms outside the end boards, at the lips' height) at equal
            # angles either side of the image centre: centred on the tray's middle, the randomized yaw put one end
            # nearer the camera and that hand 20-90 px out of the image's edge (production 2: orient median 53 %)
            kin.set(robot.obs['floating_base_pose'], dict(zip(names, robot.obs['body_q'])))
            torso_p, torso_r = kin.body_pose('torso_link')
            cam_world = torso_r @ (cam_r.as_matrix() @ USD_TO_OPENCV)
            eye = torso_p + torso_r @ np.asarray(cam_p, float)
            # and the hands' links where they are now (the walk's raised pose, wider and off-centre when the stance is
            # off: the left hand out of the image during the turn): the widest of both on each side
            position, rotation = self._tray_pose()
            points = [position + rotation @ np.r_[sign*half, 0., float(e['lip_under_z_m'])] for sign in (1., -1.)]
            points += [kin.body_pose(n)[0] for side in SIDES for n in hand_links[side]]
            local = (np.array(points) - eye) @ cam_world
            angles = np.arctan2(local[:, 0], local[:, 2])
            return .5*float(angles.min() + angles.max())  # + : the hands' middle right of the image centre

        # one pass: SONIC follows the waist yaw command only partly or not at all (seed 2048: 0.14 rad commanded, 0.09
        # measured; seed 2017: +0.11 commanded, -0.03..+0.01 measured), a second pass added 0.6 s and nothing else
        q = commanded_body(self)
        target = float(q[i])
        for _ in range(1):
            target = float(np.clip(q[i] - offset(), -WAIST_VIEW_MAX_RAD, WAIST_VIEW_MAX_RAD))
            q0, periods = q.copy(), _periods(self, seconds)
            for n in range(periods + _periods(self, .2)):
                u = min(1., (n + 1)/periods)
                u = u*u*(3. - 2.*u)
                q[i] = q0[i] + u*(target - q0[i])
                robot.command(mode=0, facing=heading_vector(robot.facing_yaw), upper_body=q,
                              upper_body_velocity=np.zeros(len(q)))
                self.control_period(1)
        return target

    def _carry_arm(self) -> '_CarryArm':
        """A _CarryArm holding the hands where they measure now relative to the pelvis."""
        base = np.asarray(self.robot.obs['floating_base_pose'], float)
        yaw = self.robot.yaw()
        forward = np.r_[heading_vector(yaw)[:2], 0.]
        left = np.cross(UP, forward)
        offsets = {}
        for side in SIDES:
            d = measured_point(self, side, self._point_h[side])[0] - base[:3]
            offsets[side] = (float(d @ forward), float(d @ left), float(d[2]))
        return _CarryArm(self, offsets)

    def _hold(self, arm, seconds) -> dict:
        """Stand (planner idle, the held facing) with ``arm`` streaming the upper body for ``seconds``."""
        robot = self.robot
        for _ in range(_periods(self, seconds)):
            row = arm()
            robot.command(mode=0, facing=heading_vector(robot.facing_yaw), upper_body=row,
                          upper_body_velocity=np.zeros(len(row)))
            self.control_period(1)
        return dict(tilt_deg=self.tray_state()['tilt_deg'], pitch_rad=arm.pitch, roll_rad=arm.roll)

    def _turn(self, yaw_deg, rate_deg_s, arm, tol_deg=8., calm_s=.3, timeout_s=4.5) -> float:
        """Turn in place to ``yaw_deg``: the commanded facing ramps at ``rate_deg_s`` from the measured heading, then
        holds until within ``tol_deg`` and still for ``calm_s``; ``arm`` streams the upper body every period."""
        from humanoid_newton.env.robot import wrap_angle
        robot = self.robot
        goal = math.radians(yaw_deg)
        commanded = robot.yaw()
        step = math.radians(rate_deg_s)*CONTROL_STEPS*self.scene.dt_s
        calm = 0
        for _ in range(_periods(self, timeout_s)):
            left = wrap_angle(goal - commanded)
            commanded = goal if abs(left) <= step else commanded + math.copysign(step, left)
            row = arm()
            robot.command(mode=0, facing=heading_vector(commanded), upper_body=row,
                          upper_body_velocity=np.zeros(len(row)))
            self.control_period(1)
            inside = abs(wrap_angle(goal - robot.yaw())) <= math.radians(tol_deg) and commanded == goal
            calm = calm + 1 if inside and np.linalg.norm(robot.base_velocity()[:2]) < .05 else 0
            if calm >= _periods(self, calm_s):
                break
        else:
            _notice(self, f'turn to {yaw_deg:.0f} deg: {math.degrees(wrap_angle(goal - robot.yaw())):.1f} deg left')
        return math.degrees(wrap_angle(goal - robot.yaw()))

    def _stop(self, stage):
        if self.config['expert'].get('stop_after') == stage:
            raise ExpertFailure(f'expert.stop_after {stage} (a development run)')

    # geometry --------------------------------------------------------------------------------------------------------

    def _tray_pose(self):
        """World position (bottom centre) and rotation matrix of the tray."""
        position, quat = self.scene.body_pose(self.scene.labels[self.scene.instance_root_body(
            self.config['expert']['tray'])])
        return position, Rotation.from_quat(quat_wxyz_to_xyzw(quat)).as_matrix()

    def _tray_frame(self, towards=None, forward=None):
        """Tray centre (bottom), the robot's left along the tray's long axis and the robot's forward (horizontal
        unit vectors). ``towards``: the robot is there (forward points from it over the tray); else ``forward``
        chooses the sign."""
        centre, r = self._tray_pose()
        across = r[:, 1].copy()
        across[2] = 0.
        across /= np.linalg.norm(across)
        if forward is None:
            ref = centre[:2] - np.asarray(towards, float)[:2]
            forward_sign = 1. if across[:2] @ ref > 0 else -1.
        else:
            forward_sign = 1. if across @ np.asarray(forward, float) > 0 else -1.
        f = forward_sign*across
        return centre, np.cross(UP, f), f

    def _lip_goals(self, centre, left, forward, edge_z, out_m, splay_rad=0.):
        """{side: (top-edge point, rotation)}: each palm face ``out_m`` outside its end board, its top edge at
        ``edge_z``, the lip's centre over the hand's ``LIP_CENTRE_Y_H``."""
        e = self.config['expert']
        lateral = float(e['end_face_x_m']) + out_m
        goals = {}
        for side, sign in (('left', 1.), ('right', -1.)):
            p = np.asarray(centre, float) + sign*lateral*left
            goals[side] = (np.r_[p[0], p[1], edge_z], splayed_rotation(side, left, forward, splay_rad))
        return goals

    def _under_lips(self) -> dict:
        """Each measured hand's top-edge point under its lip: in the lip's footprint (tray frame) and below it."""
        e = self.config['expert']
        centre, r = self._tray_pose()
        out = {}
        for side in SIDES:
            p, _ = measured_point(self, side, self._point_h[side])
            local = r.T @ (p - centre)
            ax = abs(local[0])
            under = (float(e['end_face_x_m']) < ax + .002 and ax < float(e['end_face_x_m']) + float(e['palm_gap_m']) + .02
                     and abs(local[1]) < float(e['lip_half_width_m']) and local[2] < float(e['lip_under_z_m']) + .004)
            out[side] = dict(under=bool(under), local_m=local.round(4).tolist())
        return out

    def _mug_bodies(self):
        return {name: self.scene.instance_root_body(name) for name in self.config['expert']['mugs']}

    def _mug_state(self) -> dict:
        """Each mug: tilt (deg), its centre in the tray frame (m)."""
        centre, r = self._tray_pose()
        body_q = self.scene.body_q()
        out = {}
        for name, body in self._mug_bodies().items():
            xq = body_q[body]
            rm = Rotation.from_quat(xq[3:7]).as_matrix()
            tilt = math.degrees(math.acos(float(np.clip(rm[2, 2], -1., 1.))))
            out[name] = dict(tilt_deg=tilt, local_m=(r.T @ (np.asarray(xq[:3], float) - centre)).round(4).tolist(),
                             z_m=float(xq[2]))
        return out

    def _check_mugs(self, what):
        limit = float(self.config['success']['mug_tipped_deg'])  # tipped over, not the final upright limit
        for name, state in self._mug_state().items():
            if state['tilt_deg'] > limit or state['local_m'][2] < -.02 or state['local_m'][2] > .03:
                raise ExpertFailure(f'{name} off the tray or tipped during {what}: {state}')

    def _place_goal(self):
        """The tray's goal centre on the table (bottom, at the table top) and the robot's forward there."""
        e, s = self.config['expert'], self.config['success']
        x, y = map(float, e['place_centre_xy_m'])
        return np.array([x, y, float(s['table_top_z_m'])]), np.r_[heading_vector(math.radians(float(e['place_yaw_deg'])))[:2], 0.]

    # motions ---------------------------------------------------------------------------------------------------------

    def _held_goals(self, delta):
        """Both hands' top-edge goals moved by ``delta`` (world) from where they measure now, rotations as measured
        about the vertical (the tray stays level: each hand's goal rotation keeps its z_h vertical)."""
        goals = {}
        for side in SIDES:
            p, r = measured_point(self, side, self._point_h[side])
            y = r[:, 1].copy()
            y[2] = 0.
            y /= np.linalg.norm(y)
            x = np.cross(y, UP)
            goals[side] = (p + np.asarray(delta, float), np.column_stack((x, y, UP)))
        return goals

    def _move_tray_to(self, centre_xy, edge_z, duration_s, *, mode=None, height=None, closed_loop=False):
        """Move the held tray (both hands together) so that its centre is over ``centre_xy`` and the hands' top
        edges at ``edge_z``."""
        centre, _ = self._tray_pose()
        edges = np.mean([measured_point(self, side, self._point_h[side])[0] for side in SIDES], axis=0)
        delta = np.r_[np.asarray(centre_xy, float) - centre[:2], edge_z - edges[2]]
        return self._move(self._held_goals(delta), duration_s, mode=mode, height=height,
                          closed_loop=closed_loop, settle_s=.2)

    def _place_target(self):
        """The tray's centre goal on the table from where the robot stopped: table_reach_m ahead of the measured
        pelvis, kept place_margin_m inside the table's footprint."""
        e, s = self.config['expert'], self.config['success']
        pelvis = self.robot.pelvis_pose()[0]
        forward = np.r_[heading_vector(self.robot.yaw())[:2], 0.]
        goal = np.asarray(pelvis, float) + float(e['table_reach_m'])*forward
        # place_side_m to the robot's right: the head camera sees the two hands off centre (production 4's release: the
        # left hand 32 px from the image's left edge, the right 100 px from its right, median), the left one leaving it
        goal = goal - float(e.get('place_side_m', 0.))*np.cross(UP, forward)
        frame = self._table_frame()
        if frame is not None:  # a table turned in the room (success.table_yaw_deg): clip in its own frame
            centre, axes, half = frame
            # along the table place_margin_m; across it place_margin_across_m (a narrow booth table: the tray's lips
            # span 0.54 m of its 0.68 m, so the generic margin let the tray hang 1.4 cm over its side, bar b2)
            margin = np.r_[float(e['place_margin_m']), float(e.get('place_margin_across_m', e['place_margin_m']))]
            local = np.clip((goal[:2] - centre) @ axes.T, -half + margin, half - margin)
            return np.r_[centre + local @ axes, float(s['table_top_z_m'])]
        lo = np.asarray(s['table_min_xy_m'], float) + float(e['place_margin_m'])
        hi = np.asarray(s['table_max_xy_m'], float) - float(e['place_margin_m'])
        return np.r_[np.clip(goal[:2], lo, hi), float(s['table_top_z_m'])]

    def _table_frame(self):
        """(centre xy, 2x2 rows = the table's long and short axes, half sizes) of a table given by success.table_centre_xy_m,
        table_size_xy_m and table_yaw_deg (a scanned table turned in the room); None for the axis-aligned
        table_min_xy_m / table_max_xy_m form."""
        s = self.config['success']
        if 'table_yaw_deg' not in s:
            return None
        a = math.radians(float(s['table_yaw_deg']))
        axes = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
        return np.asarray(s['table_centre_xy_m'], float), axes, np.asarray(s['table_size_xy_m'], float)/2.

    def _shift(self, arm, delta, duration_s, *, until=None, posture_to=None, height=None, anchor_xy=None,
               per_side=None) -> int:
        """Move ``arm``'s pelvis-fixed hand goals by ``delta`` (world, at the present heading) along a smoothstep in
        ``duration_s``, standing; ``until()`` True ends it early. Returns the periods run."""
        robot = self.robot
        yaw = robot.yaw()
        forward = np.r_[heading_vector(yaw)[:2], 0.]
        left = np.cross(UP, forward)
        local = np.array([float(np.asarray(delta) @ forward), float(np.asarray(delta) @ left), float(delta[2])])
        posture_from = arm.posture if arm.posture is not None else None
        if posture_to is not None and posture_from is None:
            names = list(robot.names)
            q = commanded_body(self)
            posture_from = {side: np.array([q[names.index(n)] for n in arm_names(side)]) for side in SIDES}
        start = {side: np.asarray(v, float) for side, v in arm.offsets.items()}
        periods = _periods(self, duration_s)
        held = robot.held_command().get('height')
        h0 = float(robot.pelvis_pose()[0][2]) if held is None or held < 0 else float(held)
        if height is not None:  # the goals ride on the pelvis: give back its drop so the hands move by ``delta``
            local = local + np.r_[0., 0., h0 - float(height)]
        k = 0
        for k in range(periods):
            u = (k + 1)/periods
            u = u*u*(3. - 2.*u)
            drift = np.zeros(3)
            if anchor_xy is not None:  # the goals held in the world: the pelvis's creep given back (clipped)
                d = np.asarray(anchor_xy, float) - np.asarray(robot.pelvis_pose()[0][:2], float)
                drift = np.array([float(d @ forward[:2]), float(d @ left[:2]), 0.])
                n = float(np.linalg.norm(drift))
                if n > ANCHOR_MAX_M:
                    drift *= ANCHOR_MAX_M/n
            arm.offsets = {side: tuple(start[side] + u*(local + (per_side or {}).get(side, 0.)) + drift) for side in start}
            if posture_to is not None:
                arm.posture = {side: posture_from[side] + u*(posture_to[side] - posture_from[side]) for side in SIDES}
            row = arm()
            if height is None:
                robot.command(mode=0, facing=heading_vector(robot.facing_yaw), upper_body=row,
                              upper_body_velocity=np.zeros(len(row)))
            else:  # SONIC's squat, the pelvis easing from where it is to ``height``
                robot.command(mode=4, height=h0 + u*(float(height) - h0), facing=heading_vector(robot.facing_yaw),
                              upper_body=row, upper_body_velocity=np.zeros(len(row)))
            self.control_period(1)
            if until is not None and until():
                break
        return k + 1

    def _place(self, arm) -> dict:
        e, s = self.config['expert'], self.config['success']
        top = float(s['table_top_z_m'])
        goal = self._place_target()
        centre, _ = self._tray_pose()
        # over the goal, its bottom place_above_m over the table, straight and level (closed loop), each period's IK
        # seeded towards the natural arm of the place pose (person_arm): lowered by plain closed-loop IK the elbows
        # straightened and the wrists bent 62-68 deg (seeds 7, 9); a joint-space path swung the tray and tipped the mugs
        above = np.r_[goal[:2] - centre[:2], top + float(e['place_above_m']) - centre[2]]
        squat = float(e['place_pelvis_z_m']) or None  # SONIC's squat: the shoulders lower, the arms reach less far down
        # the pelvis creeps back 4-13 cm while the tray goes down and the pelvis-fixed hands dragged the tray with it
        # (off the desk's footprint: batch b16): the goals are held in the world
        anchor = np.asarray(self.robot.pelvis_pose()[0][:2], float).copy()
        arm.axis_h = THUMB_AXIS_H
        self._shift(arm, above, float(e['place_s']), posture_to=self._natural_arms(above, arm), height=squat,
                    anchor_xy=anchor)
        rest = float(s['rest_z_tol_m'])
        # down to at most lower_extra_m under where the tray touches: 8 cm put the 8.2 cm hands into the desk top when
        # the rest check missed (the tray 7-8 mm up on its feet), the elbows straightened and the wrists bent up against
        # the desk 50-93 deg through the release (production 2: 31 of 100)
        periods = self._shift(arm, np.r_[0., 0., -float(e['place_above_m']) - float(e['lower_extra_m'])],
                              float(e['lower_s']), height=squat,
                              anchor_xy=anchor, until=lambda: self._tray_pose()[0][2] - top < rest*.5 or (
                                  self._tray_low_z() - top < rest*.5 and self._tray_pose()[0][2] - top < rest))
        # (stopped at the lowest corner alone, the tray's centre was still 13-19 mm up: seeds 21, 25, 27 of b31)
        centre, _ = self._tray_pose()
        if centre[2] - top > rest:
            raise ExpertFailure(f'tray did not come down on the table: bottom {centre[2] - top:.3f} m above it')
        return dict(goal=goal.tolist(), lower_periods=periods, tray=self._tray_pose()[0].tolist(),
                    tilt_deg=self.tray_state()['tilt_deg'])

    def _tray_low_z(self) -> float:
        """Height (m) of the tray base's lowest corner: the lowering stops when it touches. Judged by the base's centre
        a tray held 4-5 deg tilted, one end already on the desk, never came within the tolerance and the hands went on
        down, the IK straightening the elbows and bending the wrists 44-56 deg."""
        centre, r = self._tray_pose()
        corners = np.array([[sx*float(self.config['expert']['end_face_x_m']), sy*.14, 0.]
                            for sx in (-1, 1) for sy in (-1, 1)])
        return float((centre + corners @ r.T)[:, 2].min())

    def _level_goals(self, delta, out=None, splay_rad=0.):
        """Both hands' top-edge goals: where they measure now plus ``delta`` (world), plus ``out`` m outwards (away
        from the tray along the robot's lateral axis), with the level grip rotation at the present heading."""
        forward = np.r_[heading_vector(self.robot.yaw())[:2], 0.]
        left = np.cross(UP, forward)
        goals = {}
        for side, sign in (('left', 1.), ('right', -1.)):
            p = measured_point(self, side, self._point_h[side])[0] + np.asarray(delta, float)
            if out:
                p = p + sign*out*left
            goals[side] = (p, splayed_rotation(side, left, forward, splay_rad))
        return goals

    def _release(self, arm) -> dict:
        e = self.config['expert']
        robot = self.robot
        # No correction carried over from the carry: its bias held the tray's weight (upwards) and saturated inwards
        # against the end boards; added to release goals it pressed the hands into the lips (stuck, the tray dragged:
        # seeds 4-6). Each step converges on the measured hands (SONIC's static arm error is as large as these steps).
        robot.set_hands(HAND_OPEN, HAND_OPEN)
        self.control_period(_periods(self, .3))

        def step(delta, out, seconds, splay=0.):
            goals = self._level_goals(np.asarray(delta, float), out=out, splay_rad=splay)
            self._move(goals, seconds, closed_loop=True, correct=False, axis_h=THUMB_AXIS_H)
            return self._converge(goals, tol_m=.01, max_s=1.0, axis_h=THUMB_AXIS_H)

        # The hands rest at the arms' reach (0.40 m ahead, low): moves out to the sides could not be followed (seeds
        # 6-8).
        # down in steps until no finger or palm touches the tray (one 1.2 cm step left the index under the lips: pulling
        # back dragged the tray 10 cm, seed 10). The thumb is over the lip's rear corner: going down brings it onto
        # the lip (seeds 8-10), pulling back slides it off
        steps, touching = 0, {}
        held = robot.held_command()
        row = commanded_body(self)
        # the step down by SONIC's squat from the standing height (the hands open: the squat's backward creep, which
        # dragged the held tray in the place, moves nothing here, batch b16 release dx < 1.5 cm)
        height = held.get('height') if held.get('mode') == 4 else float(robot.pelvis_pose()[0][2])
        for steps in range(1, int(e['release_down_steps']) + 1):
            if height is not None:  # squatting a little deeper, the arms held: the hands drop with the body (the
                # arms' own small steps were not followed and the swing dragged the tray 5-8 cm, batch b12)
                height = float(height) - float(e['release_down_m'])
                for _ in range(_periods(self, .3)):
                    robot.command(mode=4, height=height, facing=heading_vector(robot.facing_yaw), upper_body=row,
                                  upper_body_velocity=np.zeros(len(row)))
                    self.control_period(1)
            else:
                step(np.r_[0., 0., -float(e['release_down_m'])], 0., .3)
            touching = {side: hand_contacts(self, side, self._tray_bodies) for side in SIDES}
            if not any(c['palm'] or c['fingers'] for c in touching.values()):
                break
        else:
            _notice(self, f'release: a hand still touches the tray after {steps} steps down: {touching}')
        # then joint space only (no IK: pulling the level hands back towards the body with IK bent the wrists 60-73
        # deg, seeds 7-9): the upper arms swing back (the fingers slide back out from under the lips, the wrists as
        # they are), then the arms go down beside the body; SONIC takes them
        from humanoid_newton.env.robot import ARMS_DOWN_RAD
        names = list(robot.names)

        def blend(q1, seconds, keep_squat=False):
            q0 = commanded_body(self)
            held = robot.held_command()
            squat = keep_squat and held.get('mode') == 4
            periods = _periods(self, seconds)
            for k in range(periods):
                u = (k + 1)/periods
                u = u*u*(3. - 2.*u)
                robot.command(mode=4 if squat else 0, height=held.get('height') if squat else None,
                              facing=heading_vector(robot.facing_yaw), upper_body=q0 + u*(q1 - q0),
                              upper_body_velocity=np.zeros(len(q0)))
                self.control_period(1)

        # the hands out from the end boards first (the fingers rest against them: swinging back from there dragged the
        # tray 4-11 cm towards the robot, batch b13), in joint space: each shoulder rolled outwards
        q = commanded_body(self)
        for side, sign in (('left', 1.), ('right', -1.)):
            q[names.index(f'{side}_shoulder_roll_joint')] += sign*float(e['release_roll_rad'])
        blend(q, .5, keep_squat=True)
        q = commanded_body(self)
        for side in SIDES:
            q[names.index(f'{side}_shoulder_pitch_joint')] += float(e['release_swing_rad'])
            # the wrists to neutral as the free hands swing back: held at their grip command they flopped to 43-62 deg
            # under the swing and the step back (batch b22)
            for j in ('wrist_pitch', 'wrist_yaw'):
                q[names.index(f'{side}_{j}_joint')] = 0.
        blend(q, float(e['release_s']), keep_squat=True)  # still low until the fingers are out from under the lips
        # a step back from the table with the hands still up (lowered over it, the arms hit the desk top: batch b2)
        swing = commanded_body(self)
        forward = np.r_[heading_vector(robot.yaw())[:2], 0.]
        pelvis = np.asarray(robot.pelvis_pose()[0], float)
        walk_to(self, pelvis[:2] - float(e['step_back_m'])*forward[:2], math.degrees(robot.yaw()),
                float(e['back_speed_mps']), holding=SIDES, face_travel=False, radius_m=.06, final_turn=False,
                arm=lambda distance: swing, max_walks=1)
        q = commanded_body(self)
        for side in SIDES:
            for j in ('shoulder_yaw', 'wrist_roll', 'wrist_pitch', 'wrist_yaw'):
                q[names.index(f'{side}_{j}_joint')] = 0.
        for n, v in ARMS_DOWN_RAD.items():
            q[names.index(n)] = v
        blend(q, float(e['retract_s']))  # and held (stand_by): handed to SONIC its carried arms came forward over the
        # tray again (hand clearance 0, batch b1)
        return dict(down_steps=steps, clearance_m=self._hand_clearance())

    # monitoring ------------------------------------------------------------------------------------------------------

    def _objects(self):
        e = self.config['expert']
        return [e['tray'], *e['mugs']]

    def _hand_clearance(self) -> float:
        """Smallest distance (m) from any hand link origin to the tray's lips' footprint box (cheap proxy)."""
        e = self.config['expert']
        centre, r = self._tray_pose()
        half = np.array([float(e['lip_tip_x_m']), .14, float(e['lip_top_z_m'])/2])
        mid = centre + r @ np.array([0., 0., float(e['lip_top_z_m'])/2])
        best = math.inf
        labels = self.scene.labels
        body_q = self.scene.body_q()
        for i, label in enumerate(labels):
            if '/g1/' not in label or '_hand_' not in label:
                continue
            local = np.abs(r.T @ (np.asarray(body_q[i, :3], float) - mid)) - half
            best = min(best, float(np.linalg.norm(np.maximum(local, 0.))))
        return best

    def on_period(self) -> None:
        if getattr(self, '_tracked_episode', None) != self._episodes:
            self._tracked_episode, self._dropped, self._window = self._episodes, None, deque()
            self._track = []
        if getattr(self, '_expert_playing', False):  # commanded vs measured upper body (tracking diagnosis)
            rows = self.robot.held_command().get('upper_body')
            from humanoid_newton.env.robot import UPPER_BODY
            names = list(self.robot.names)
            measured = np.asarray(self.robot.obs['body_q'], float)[[names.index(n) for n in UPPER_BODY]]
            touching = set()
            if self.contacts is not None:
                labels = self.scene.labels
                for pair in self.contacts.pairs:
                    for mine, other in ((pair.body_a, pair.body_b), (pair.body_b, pair.body_a)):
                        if mine >= 0 and '/g1/' in labels[mine] and 'ankle' not in labels[mine] and (
                                other < 0 or '/g1/' not in labels[other]):
                            touching.add(labels[mine].rsplit('/', 1)[-1] + '>' + (
                                'static' if other < 0 else labels[other].rsplit('/', 2)[-2]))
            self._track.append((round(self.scene.sim_time_s, 3), self.stage, sorted(touching),
                                None if rows is None else np.round(np.asarray(rows[0], float)[[names.index(n) for n in UPPER_BODY]] if len(rows[0]) == len(names) else rows[0], 4).tolist(),
                                np.round(measured, 4).tolist()))
        s = self.config['success']
        body_q = self.scene.body_q()
        bodies = [self.scene.instance_root_body(n) for n in self._objects()]
        low = min(float(body_q[b, 2]) for b in bodies)
        if self._dropped is None and low < float(s['drop_z_m']):
            self._dropped = self.scene.sim_time_s
            if getattr(self, '_expert_playing', False):
                raise ExpertFailure(f'tray or mug dropped at {self.scene.sim_time_s:.2f} s')
        qd = self.scene.host('body_qd')
        speed = max(float(np.linalg.norm(qd[b, :3])) for b in bodies)
        window = self._window
        window.append((self.scene.sim_time_s, speed, self._hand_clearance()))
        while window and window[0][0] < self.scene.sim_time_s - float(s['rest_window_s']) - 1e-9:
            window.popleft()

    def _rest_and_released(self):
        s = self.config['success']
        window = getattr(self, '_window', None) or ()
        span = window[-1][0] - window[0][0] if window else 0.
        speed = max((w[1] for w in window), default=math.inf)
        clearance = min((w[2] for w in window), default=0.)
        ok = (span >= float(s['rest_window_s']) - CONTROL_STEPS*self.scene.dt_s - 1e-9
              and speed < float(s['rest_speed_mps']) and clearance >= float(s['release_clearance_m']))
        return ok, speed, clearance

    # reward ----------------------------------------------------------------------------------------------------------

    def tray_state(self) -> dict:
        s = self.config['success']
        centre, r = self._tray_pose()
        lo = np.asarray(s.get('table_min_xy_m', (0., 0.)), float)
        hi = np.asarray(s.get('table_max_xy_m', (0., 0.)), float)
        e = self.config['expert']
        corners = np.array([[sx*x, sy*y, 0.] for x, y in ((float(e['lip_tip_x_m']), float(e['lip_half_width_m'])),
                                                           (float(e['end_face_x_m']), .14))
                            for sx in (-1, 1) for sy in (-1, 1)])
        world = centre + corners @ r.T
        margin = float(s['table_margin_m'])
        frame = self._table_frame()
        if frame is not None:
            tc, axes, half = frame
            local = (world[:, :2] - tc) @ axes.T
            on_table = bool(np.all(np.abs(local) <= half - margin))
        else:
            on_table = bool(np.all(world[:, :2] >= lo + margin) and np.all(world[:, :2] <= hi - margin))
        tilt = math.degrees(math.acos(float(np.clip(r[2, 2], -1., 1.))))
        return dict(centre_m=centre.round(4).tolist(), bottom_above_top_m=float(centre[2] - float(s['table_top_z_m'])),
                    on_table=on_table, tilt_deg=tilt, mugs=self._mug_state())

    def _mugs_ok(self, state) -> bool:
        s = self.config['success']
        inner = (float(self.config['expert']['end_face_x_m']) - .014, .14 - .012)
        return all(m['tilt_deg'] <= float(s['mug_tilt_max_deg']) and abs(m['local_m'][0]) <= inner[0]
                   and abs(m['local_m'][1]) <= inner[1] and -.01 < m['local_m'][2] < .03 for m in state['mugs'].values())

    def run_reward(self) -> bool:
        s, reward = self.config['success'], self.reward
        state = self.tray_state()
        resting, speed, clearance = self._rest_and_released()
        return reward.check([
            reward.custom('tray_on_table', state['on_table'] and abs(state['bottom_above_top_m']) <= float(s['rest_z_tol_m']),
                          centre_m=state['centre_m'], bottom_above_top_m=state['bottom_above_top_m']),
            reward.custom('tray_level', state['tilt_deg'] <= float(s['tray_tilt_max_deg']), tilt_deg=state['tilt_deg']),
            reward.custom('mugs_upright_on_tray', self._mugs_ok(state), mugs=state['mugs']),
            reward.custom('nothing_dropped', getattr(self, '_dropped', None) is None),
            reward.custom('at_rest_released', resting, max_speed_mps=speed, hand_clearance_m=clearance),
            reward.standing()])

    def get_score(self) -> float:
        """50: tray on the table, level, mugs upright on it, nothing dropped; 100: also at rest, released, standing."""
        s, reward = self.config['success'], self.reward
        state = self.tray_state()
        resting, _, _ = self._rest_and_released()
        placed = reward.custom('tray_on_table', state['on_table'] and abs(state['bottom_above_top_m']) <= float(s['rest_z_tol_m']))
        level = reward.custom('tray_level', state['tilt_deg'] <= float(s['tray_tilt_max_deg']))
        mugs = reward.custom('mugs_upright_on_tray', self._mugs_ok(state))
        clean = reward.custom('nothing_dropped', getattr(self, '_dropped', None) is None)
        return reward.score([(50., [placed, level, mugs, clean]),
                             (100., [placed, level, mugs, clean, resting, reward.standing()])])

    def task_state(self) -> dict:
        return dict(tray=self.tray_state())
