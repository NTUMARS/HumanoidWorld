"""a9: walk to the pedal bin, press its pedal with the left foot and hold the lid open.

Configuration: ``configs/tasks/a9.yaml`` (the bin closed and
the robot empty-handed at the start; walk up to the bin, stand with the left foot in line with the pedal, press it,
the lid reaching the specified opening). The episode ends with the foot on the pedal: the lid at least
``success.lid_open_deg`` open for ``success.hold_s``, the pedal down under the left foot, the bin unmoved, the robot
standing still.

The task is b6's walk to the bin and its press without the pick and the drop, so the class derives from ``b6`` and
reuses its stance corrections, foot alignment, press reference and their constants unchanged; the flow, the stance
(the left foot in line with the pedal, the support foot beside the bin, no turn of the body), the empty-handed press
and the reward are a9's. (The shared press belongs in ``expert/`` once b6 is changed;
until then a change of those b6 helpers changes a9.) Both arms keep the real operator's ready posture from the
first frame to the last (as in the b6 and A-task datasets): the reset brings them there (``start_upper_body``), the walks
hold them as b6 holds a carrying arm, and the streamed press sends them every period (the delivered SONIC binary
applies the planner's upper body in streamed motion). The thumbs turn in to the opposed open hand in the reset, before
the first recorded frame.
"""
import json
import math

import numpy as np
from scipy.spatial.transform import Rotation

from humanoid_newton.env.robot import CONTROL_STEPS, UPPER_BODY, heading_vector, wrap_angle, yaw_of_wxyz
from humanoid_newton.env.seed import episode_rng
from humanoid_newton.env.task_env import ExpertFailure
from humanoid_newton.expert import walk_to
from humanoid_newton.expert.hand_frames import OPEN_THUMB_OPPOSED
from humanoid_newton.expert.locomotion import COAST_S, SETTLE_S, TURN_TIMEOUT_S
from humanoid_newton.expert.reach import ArmKinematics
from humanoid_newton.expert.whole_body import APPROVED_STEP, WholeBodyIK, step_reference
from humanoid_newton.tasks.b6 import (BIN, LID, PEDAL, PLATE_X_M, PRESS_AGAIN_STAND_S, PRESS_AIM_STEP_M, PRESS_COM_M,
                                      PRESS_FOOT_M, PRESS_LEAN_RAD, PRESS_RETRIES, PRESS_ROW_STEP_RAD, PRESS_SOLVES,
                                      PRESS_WAIST_RAD, SOLE_TOE_H, _periods, _plain, b6)

BOTH = ('left', 'right')  # walk_to's ``holding``: both arms keep their commanded posture, both hands their command
ARM_JOINTS = ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw')
# Standing stable before the episode (_ready), every control period of real_arms.ready_stable_s: the measured thumb
# rotations within READY_THUMB of opposed (INSPIRE units, 0 = opposed), the arm joints slower than READY_ARM_RAD_S, the
# pelvis slower than READY_BASE_MPS, the leg joints and the pelvis's turn slower than STILL_LEG_RAD_S and
# STILL_YAW_RAD_S (below). Standing under SONIC's idle planner the robot stays at a tenth of each
# (measured: arms 0.034 rad/s, legs 0.013 rad/s, pelvis 0.004 m/s, turn 0.011 rad/s at most in 5 s).
READY_THUMB, READY_ARM_RAD_S, READY_BASE_MPS = .05, .15, .05
# The episode ends in the reference's hold at least this many 50 Hz frames before the step back follows it: SONIC's
# encoder reads MOTION_LOOKAHEAD (50) frames ahead of its playback and would start to unload the pedal.
HOLD_TAIL_FRAMES = 60
PEDAL_BODY, LEFT_FOOT = 'garbage_bin/pedal', '/g1/left_ankle_roll_link'
# a followed, smooth reference this near its (unreachable) foot goal ends the solves. 0.10: the
# goal is 16 cm past the landing by design and the first solve ends 5-8 cm from it; past 7 cm all 12 of b6's settings
# were solved (1.5 minutes of CPU) and the six that SONIC follows came out the same to the millimetre.
PRESS_FOOT_GOOD_M = .10
# Standing still (_stand_still): the leg joints, the pelvis and its turn slower than these for STILL_PERIODS periods.
STILL_LEG_RAD_S, STILL_BASE_MPS, STILL_YAW_RAD_S, STILL_PERIODS = .25, .05, .15, 5
BIN_LEVEL = 'L1'  # the randomization level (object pose) with which an episode also places the bin (_place_bin)
BIN_BODY, ROBOT_BODY = '/garbage_bin', '/g1/'  # body labels: the bin's own bodies, the robot's
FLOOR_TOP_M = .015  # a collider no higher than this is floor: the bin stands on it (its base box is 2 cm thick)
MESH_SPLIT_M = 1.  # a collision mesh wider than this is tested triangle by triangle (the room's scan)


class a9(b6):  # noqa: N801 (RoboDojo rule: class name == task id)
    read_contacts = True  # the left foot on the pedal is confirmed by contact

    def start_upper_body(self):
        """The ready posture (expert.real_arms.start_*), held from the reset's settle on: UPPER_BODY order."""
        arms = self.config['expert']['real_arms']
        q = np.zeros(len(UPPER_BODY))
        for side in BOTH:
            for joint, value in arms[f'start_{side}'].items():
                q[UPPER_BODY.index(f'{side}_{joint}_joint')] = float(value)
        return q

    def reset(self, seed: int, levels=()) -> dict:
        """TaskEnv.reset (the robot set down at the episode's randomized start, the scene restored), then, still
        before the episode: the bin at its place, both thumbs turned in to the real teleop hand's opposed open hand,
        the arms in the ready posture, and the robot standing stable for real_arms.ready_stable_s (_ready). The
        episode's clock, start poses and frames start after that: the first recorded frame shows the robot standing
        still at its randomized pose with the hands as they stay (the thumbs fixed from the start of
        the recording; recorded only after 5 s of stable standing at the randomized pose, no
        command of the initialization still acting). What the standing measured goes into the episode's randomization
        record (``start_standing``), which the collection writes to result.json and the export to the dataset."""
        obs = super().reset(seed, levels)
        self._recording = False
        try:
            self._offset = np.zeros(2)
            self._place_bin(seed, obs['randomization'])
            self._ready_record = self._ready()
            kept = ('ready', 'stable_s', 'seconds', 'stable_breaks', 'stable_worst', 'stable_drift_m',
                    'stable_turn_deg', 'facing_error_deg')
            obs['randomization']['start_standing'] = {key: self._ready_record[key] for key in kept}
        finally:  # the episode starts here, as TaskEnv.reset ends
            self.episode['settle_s'] = float(self.episode['settle_s']) + float(self.scene.sim_time_s)
            self.scene.reset_clock()
            self.episode['start_object_pose'] = self.scene.object_pose()
            self.reward.reset()
            self._frame_index, self._next_frame_step = -1, 0
            self._recording = True
        return dict(self.get_obs(), randomization=obs['randomization'])

    def _place_bin(self, seed, randomization) -> None:
        """The bin's place for this episode (+-15 cm), in the reset before the episode starts: with
        level L1 requested, the bin's root moves from its layout place by a draw from the square expert.bin_place
        (x_m and y_m ranges, world axes; the episode's own stream, so the same seed gives the same place), upright and
        square to the room as it stands. A draw is legal when the bin overlaps nothing else there (_bin_overlap: every
        other collider of the scene, expert.bin_place.clearance_m apart); an illegal draw is drawn again, at most
        max_draws times (the whole square, whatever does not overlap is a legal place). The bin
        is the scene's articulated prop, not a layout instance, so the shared L1 (instances, at most 5 cm) does not
        reach it; the draw is recorded with the episode's randomization as its L1 values, with the number of draws
        it took. Every target of the expert follows the measured bin (_bin_offset)."""
        position, quat = self.scene.body_pose(BIN)
        self._bin_home = np.asarray(position, float).copy()  # the restored start state: the layout's place
        self._bin_place_record = None
        ranges = self.config['expert'].get('bin_place')
        if not ranges or BIN_LEVEL not in randomization.get('requested_levels', ()):
            return
        rng = episode_rng(self.id, seed, 'bin_place')
        boxes = self._bin_boxes()
        reach = max(abs(float(v)) for key in ('x_m', 'y_m') for v in ranges[key])
        obstacles = self._bin_obstacles(boxes, reach + float(ranges.get('clearance_m', 0.)))
        rejected, dx, dy = [], 0., 0.
        for _ in range(int(ranges.get('max_draws', 50))):
            dx, dy = (float(rng.uniform(*ranges[key])) for key in ('x_m', 'y_m'))
            hit = self._bin_overlap(boxes, obstacles, dx, dy, float(ranges.get('clearance_m', 0.)))
            if hit is None:
                break
            rejected.append(dict(dx_m=dx, dy_m=dy, overlaps=hit))
        else:
            dx = dy = 0.
            self._notice(f"bin place: no legal place in {len(rejected)} draws; the bin stays at its layout place")
        self.scene.set_free_body_poses({BIN: (self._bin_home + np.array([dx, dy, 0.]), quat)})
        undefined = [note for note in self.notices if note.startswith(f'{BIN_LEVEL} ')]  # "... not defined by task"
        self.notices = [note for note in self.notices if note not in undefined]
        randomization['notices'] = [note for note in randomization.get('notices', []) if note not in undefined]
        randomization['levels'] = sorted({*randomization.get('levels', []), BIN_LEVEL})
        randomization.setdefault('values', {})[BIN_LEVEL] = {'garbage_bin': dict(
            dx_m=dx, dy_m=dy, dyaw_deg=0., draws=len(rejected) + 1, rejected=len(rejected))}
        self._bin_place_record = dict(dx_m=dx, dy_m=dy, draws=len(rejected) + 1, rejected=rejected[:10],
                                      obstacles=[o['label'] for o in obstacles])

    def _shape_boxes(self, keep) -> list:
        """World axis-aligned boxes of the model's colliding shapes whose body passes ``keep(body index)``: dicts with
        ``label``, ``lo`` and ``hi`` (3,). A box, sphere or capsule gives the box around its own; a mesh wider than
        MESH_SPLIT_M (the room's scan) one box per triangle, since the box around a room holds everything in it."""
        from newton import GeoType, ShapeFlags
        model = self.scene.model
        body, flags, types = model.shape_body.numpy(), model.shape_flags.numpy(), model.shape_type.numpy()
        xform, scale = model.shape_transform.numpy(), model.shape_scale.numpy()
        lower, upper = model.shape_collision_aabb_lower.numpy(), model.shape_collision_aabb_upper.numpy()
        body_q = self.scene.body_q()
        out = []
        for i in range(model.shape_count):
            if not flags[i] & ShapeFlags.COLLIDE_SHAPES or types[i] in (GeoType.PLANE, GeoType.HFIELD) or not keep(int(body[i])):
                continue
            rot, pos = Rotation.from_quat(xform[i, 3:7]).as_matrix(), np.asarray(xform[i, :3], float)
            if body[i] >= 0:  # the shape's frame is its body's
                rb = Rotation.from_quat(body_q[body[i], 3:7]).as_matrix()
                rot, pos = rb @ rot, rb @ pos + np.asarray(body_q[body[i], :3], float)
            lo, hi = np.asarray(lower[i], float), np.asarray(upper[i], float)
            label = str(model.shape_label[i])
            source = model.shape_source[i] if types[i] in (GeoType.MESH, GeoType.CONVEX_MESH) else None
            if source is not None and float((hi - lo)[:2].max()) > MESH_SPLIT_M:
                vertices = (np.asarray(source.vertices, float)*np.asarray(scale[i], float)) @ rot.T + pos
                corners = vertices[np.asarray(source.indices, int).reshape(-1, 3)]  # (T, 3, 3)
                out += [dict(label=f'{label}#triangle{k}', lo=lo_k, hi=hi_k)
                        for k, (lo_k, hi_k) in enumerate(zip(corners.min(1), corners.max(1)))]
                continue
            centre, half = rot @ ((lo + hi)/2) + pos, np.abs(rot) @ ((hi - lo)/2)
            out.append(dict(label=label, lo=centre - half, hi=centre + half))
        return out

    def _bin_boxes(self) -> list:
        """The bin's own colliders (the shell, the pedal, the lid) as world boxes at its present place."""
        labels = self.scene.labels
        return self._shape_boxes(lambda b: b >= 0 and BIN_BODY in labels[b])

    def _bin_obstacles(self, boxes, reach) -> list:
        """Everything else the bin could overlap within ``reach`` (m) of its present place: the world boxes of every
        other collider (not the robot's: it starts metres away and walks up later) that rises above FLOOR_TOP_M (the
        floor the bin stands on is no obstacle) and comes within ``reach`` of one of the bin's boxes."""
        labels = self.scene.labels
        others = self._shape_boxes(lambda b: b < 0 or (BIN_BODY not in labels[b] and ROBOT_BODY not in labels[b]))
        lo = np.min([box['lo'] for box in boxes], axis=0) - reach
        hi = np.max([box['hi'] for box in boxes], axis=0) + reach
        return [o for o in others
                if o['hi'][2] > FLOOR_TOP_M and (o['lo'][:2] < hi[:2]).all() and (o['hi'][:2] > lo[:2]).all()
                and o['lo'][2] < hi[2]]

    @staticmethod
    def _bin_overlap(boxes, obstacles, dx, dy, clearance):
        """The first obstacle (its label) that a box of the bin, moved by (dx, dy), comes nearer than ``clearance``
        to, or None when the place is free. Boxes that only meet at the floor do not count (_bin_obstacles)."""
        shift = np.array([dx, dy, 0.])
        for box in boxes:
            lo, hi = box['lo'] + shift - clearance, box['hi'] + shift + clearance
            for o in obstacles:
                if (o['lo'] < hi).all() and (o['hi'] > lo).all():
                    return o['label']
        return None

    def _bin_offset(self) -> np.ndarray:
        """The bin's measured place against the layout's (world xy, m): what the expert's world targets move by."""
        home = getattr(self, '_bin_home', None)
        if home is None:
            return np.zeros(2)
        return np.asarray(self.scene.body_pose(BIN)[0], float)[:2] - home[:2]

    def _bin_stance(self) -> dict:
        """expert.bin_stance, moved with the bin."""
        stance = dict(super()._bin_stance())
        stance['xy_m'] = (np.asarray(stance['xy_m'], float) + self._offset).tolist()
        return stance

    def _align_left_foot(self) -> dict:
        """b6._align_left_foot with press.align.ankle_x_m moved with the bin (b6 reads it from the configuration)."""
        expert = self.config['expert']
        press = expert['press']
        align = dict(press['align'], ankle_x_m=press['align']['ankle_x_m'] + float(self._offset[0]))
        expert['press'] = dict(press, align=align)
        try:
            return super()._align_left_foot()
        finally:
            expert['press'] = press

    # expert ----------------------------------------------------------------------------------------------------------

    def play_expert(self) -> None:
        expert = self.config['expert']
        self.record = {}
        self._lid_open_s, self._lid_peak_deg = 0., 0.
        self._offset = self._bin_offset()  # the bin's place this episode: the stance and the press targets follow it
        try:
            self.stage = 'ready'
            self.record['ready'] = self._stand_ready()
            self.record['bin_offset_m'] = self._offset.tolist()
            self.record['bin_place'] = getattr(self, '_bin_place_record', None)
            stance, walk = self._bin_stance(), expert['bin_walk']
            self.stage = 'walk_to_bin'
            aim, via = self._walk_way(stance, walk)
            self.record['walk_via'] = [point.tolist() for point in via]
            self.record['walk_to_bin'] = walk_to(
                self, aim, stance['yaw_deg'], expert['speed_mps'], radius_m=stance.get('radius_m'), holding=BOTH,
                max_walks=stance.get('max_walks', 1), coast_s=stance.get('coast_s', COAST_S),
                coast_m=stance.get('coast_m'),
                face_travel=walk.get('face_travel', True), slow_from_m=walk.get('slow_from_m'),
                slow_speed_mps=walk.get('slow_speed_mps'), slowdown_per_s=walk.get('slowdown_per_s') or None,
                yaw_tol_deg=walk.get('yaw_tol_deg'), turn_timeout_s=walk.get('turn_timeout_s', TURN_TIMEOUT_S),
                lead_deg=walk.get('lead_deg', 0.), lead_m=walk.get('lead_m', 0.),
                lead_fade_m=walk.get('lead_fade_m', 0.), settle_s=walk.get('settle_s', SETTLE_S),
                final_turn=not walk.get('turn_after_corrections', False), via=via,
                face_goal_within_m=walk.get('face_goal_within_m'))
            self.record['still'] = [self._stand_still(walk.get('still_max_s', 1.))]
            stood_s = self.scene.sim_time_s
            self._stance_corrections(stance, 'walk_to_bin', BOTH, turn=walk)
            if stance.get('support_step'):
                self.stage = 'support_step'
                self.record['support_step'] = self._step_support_back(stance)
            self.stage = 'align_foot'
            self.record['align'] = self._align_left_foot()
            self._stance_notices(walk)
            # a correction, a turn or a step since the stance stood still: still again before the plan. Otherwise the
            # press is planned at once (no avoidable standing while the robot does the action)
            if self.scene.sim_time_s > stood_s:
                self.stage = 'stand_at_bin'
                self.record['still'].append(self._stand_still(walk.get('still_max_s', 1.)))
            self._press_and_hold()
        finally:
            if self.robot.motion_frame() is not None:  # a failure inside a stream: back to the planner before the reset
                self.robot.end_motion(upper_body=self._held_upper())
            if self.out_dir is not None:  # evidence of the expert's steps, also when one fails
                text = json.dumps(self.record, indent=1, default=_plain)
                (self.out_dir/'expert_record.json').write_text(text)
                if self.episode is not None:  # a collection keeps every attempt's record, by seed
                    (self.out_dir/'expert_records').mkdir(exist_ok=True)
                    (self.out_dir/'expert_records'/f"{self.episode['seed']}.json").write_text(text)

    def _walk_way(self, stance, walk) -> tuple:
        """The walk's way from where the pelvis stands to the stance (from its randomized pose
        the robot goes to the bin and corrects on the way, no way round): the point walk_to heads for and its way
        points (world xy).

        One straight walk, facing the stance heading throughout (bin_walk.face_travel false: a start beside the
        stance's line is walked off on the diagonal, the body square to the bin), to the point where the walk is
        stopped: SONIC walks on after the stop command, bin_stance.coast_m less bin_walk.aim_past_m along its facing
        to the stance, but not sideways, so the diagonal ends on the stance's line that far before the stance
        (aimed at the stance itself the walk was stopped with coast_m of the diagonal left and stood 6-10 cm short
        of the line, a9.yaml bin_walk). walk_to stops its walk coast_m before the point it heads for: that point lies
        coast_m past the stop point on the diagonal. No way points. Without aim_past_m: the aim bin_walk.aim_offset_m
        from the stance (the first version, past it along its heading)."""
        target = np.asarray(stance['xy_m'], float)
        past = walk.get('aim_past_m')
        if past is None:
            return target + np.asarray(walk.get('aim_offset_m', (0., 0.)), float), []
        coast = float(stance.get('coast_m') or 0.)
        ahead = heading_vector(math.radians(stance['yaw_deg']))[:2]
        stop = target - max(coast - float(past), 0.)*ahead
        way = stop - np.asarray(self.robot.pelvis_pose()[0][:2], float)
        return stop + coast*way/max(float(np.linalg.norm(way)), 1e-9), []

    def _stance_notices(self, walk) -> None:
        """One notice per corrective motion between the walk's stop and the press (a dataset screen rejects them: a
        correction step, an in-place turn, the left foot's alignment step, the support foot's step back)."""
        record = self.record
        corrections = record['walk_to_bin'].get('before_corrections') or []
        if corrections:
            self._notice(f"{len(corrections)} stance correction step(s): the walk stopped "
                         f"{100*corrections[0]['along_m']:+.1f} cm along the heading from the press stance")
        turned = record['walk_to_bin'].get('yaw_before_turn_deg')
        if turned is not None and abs(turned) > walk['yaw_tol_deg']:
            self._notice(f'in-place turn at the bin: the heading was {turned:+.1f} deg off the press stance')
        if 'left_ankle_after' in (record.get('align') or {}):
            self._notice('alignment step: the left foot stepped onto its press start')
        if record.get('support_step'):
            self._notice('support step: the right foot stepped back from the bin')

    def _ready(self) -> dict:
        """Standing in the ready posture at the episode's randomized start, called by reset() before the episode: both
        thumbs turn in to the real teleop hand's opposed open hand (TaskEnv.reset opens the vendor hand), the arms
        settle where its settle brought them, and the robot stands until it has been stable for
        real_arms.ready_stable_s without a break (the recording starts after 5 s of detected
        stable standing, with nothing left over from the initialization, so that it can be reproduced from its first
        frame). Stable: in every control period the thumbs opposed, the arm and leg joints, the pelvis and its turn
        slower than READY_* / STILL_*. One command is sent, here, and nothing after it: the planner idle facing the
        reset's heading, the ready upper body, the opposed hands; the episode starts under that same command. Not
        stable within real_arms.ready_max_s: a notice, and the episode starts."""
        robot, names = self.robot, list(self.robot.names)
        real = self.config['expert']['real_arms']
        upper = self.start_upper_body()
        robot.set_hands(left=OPEN_THUMB_OPPOSED, right=OPEN_THUMB_OPPOSED)
        robot.command(mode=0, upper_body=upper, upper_body_velocity=np.zeros(len(upper)))  # the reset's facing kept
        arm_rows = [names.index(f'{side}_{joint}_joint') for side in BOTH for joint in ARM_JOINTS]
        leg_rows = [i for i, name in enumerate(names) if any(part in name for part in ('hip_', 'knee', 'ankle_'))]
        needed = _periods(self, real.get('ready_stable_s', 0.))
        t0, stable, breaks = self.scene.sim_time_s, 0, 0
        thumbs = arm_rate = leg_rate = speed = turn = math.inf
        worst = dict(arm_rate_rad_s=0., leg_rate_rad_s=0., pelvis_mps=0., yaw_rate_rad_s=0.)  # over the stable time
        start = None
        for _ in range(_periods(self, real.get('ready_max_s', 2.))):
            self.control_period(1)
            rates = np.abs(np.asarray(robot.obs['body_dq'], float))
            velocity = robot.base_velocity()
            thumbs = max(float(robot.hand_state()[side][5]) for side in BOTH)
            arm_rate, leg_rate = float(rates[arm_rows].max()), float(rates[leg_rows].max())
            speed, turn = float(np.linalg.norm(velocity[:2])), abs(float(velocity[5]))
            if (thumbs <= READY_THUMB and arm_rate <= READY_ARM_RAD_S and leg_rate <= STILL_LEG_RAD_S
                    and speed <= READY_BASE_MPS and turn <= STILL_YAW_RAD_S):
                if stable == 0:
                    start = np.asarray(robot.obs['floating_base_pose'], float).copy()
                    worst = dict.fromkeys(worst, 0.)
                stable += 1
                worst = dict(arm_rate_rad_s=max(worst['arm_rate_rad_s'], arm_rate),
                             leg_rate_rad_s=max(worst['leg_rate_rad_s'], leg_rate),
                             pelvis_mps=max(worst['pelvis_mps'], speed),
                             yaw_rate_rad_s=max(worst['yaw_rate_rad_s'], turn))
            else:
                breaks += stable > 0
                stable = 0
            if stable >= max(needed, 1):
                break
        ready = stable >= max(needed, 1)
        period_s = CONTROL_STEPS*self.scene.dt_s
        if not ready:
            self._notice(f'not standing stable for {real.get("ready_stable_s", 0.)} s within '
                         f'{real.get("ready_max_s", 2.)} s of the reset (stable for the last {stable*period_s:.2f} s: '
                         f'thumb rotation {thumbs:.2f}, arms {arm_rate:.2f} rad/s, legs {leg_rate:.2f} rad/s, pelvis '
                         f'{speed:.2f} m/s, turn {turn:.2f} rad/s); the episode starts')
        measured = np.asarray(robot.obs['body_q'], float)
        commanded = self._held_upper()
        pose = np.asarray(robot.obs['floating_base_pose'], float)
        drift = pose[:2] - start[:2] if start is not None else np.zeros(2)
        turned = (wrap_angle(yaw_of_wxyz(pose[3:7]) - yaw_of_wxyz(start[3:7])) if start is not None else 0.)
        return dict(seconds=float(self.scene.sim_time_s - t0), ready=ready, stable_s=float(stable*period_s),
                    stable_breaks=int(breaks), thumb_rotation=thumbs, arm_rate_rad_s=arm_rate,
                    arm_error_rad=float(np.abs(measured[arm_rows] - commanded[arm_rows]).max()),
                    stable_worst=worst, stable_drift_m=float(np.linalg.norm(drift)),
                    stable_turn_deg=float(math.degrees(turned)),
                    facing_error_deg=float(math.degrees(wrap_angle(robot.facing_yaw - robot.yaw()))))

    def _stand_ready(self) -> dict:
        """The episode's first moment: standing in the ready posture for real_arms.ready_stand_s (the datasets keep a
        few standing frames before the first step). The thumbs are opposed already (reset); a hand that is not is a
        notice, and turns in while standing."""
        robot, real = self.robot, self.config['expert']['real_arms']
        t0 = self.scene.sim_time_s
        thumbs = max(float(robot.hand_state()[side][5]) for side in BOTH)
        if thumbs > READY_THUMB:
            self._notice(f'thumb rotation {thumbs:.2f} at the first frame (opposed is 0): it turns in while standing')
            robot.set_hands(left=OPEN_THUMB_OPPOSED, right=OPEN_THUMB_OPPOSED)
        self.control_period(_periods(self, real.get('ready_stand_s', .3)))
        self._stand_body = self._held_upper()  # the measured legs with the commanded upper body
        return dict(getattr(self, '_ready_record', {}), stand_s=self.scene.sim_time_s - t0,
                    thumb_rotation_at_start=thumbs)

    def _stand_still(self, max_s) -> dict:
        """Standing after a stop until the legs and the pelvis have been still for STILL_PERIODS control periods, at
        most ``max_s``: SONIC ends a walk with a closing step, and a press planned from a foot still in the air (the
        left ankle 3.7 cm up at the plan) starts from a stance that no longer exists. The
        limits are not to be loosened to shorten this standing: with 3 periods at 0.10 m/s the press was planned as
        the trailing foot's heel rose for that closing step (ankle 0.7-0.9 cm up), the step never came and the left
        foot stayed 8-17 cm behind in three of four stops."""
        robot, names = self.robot, list(self.robot.names)
        legs = [i for i, name in enumerate(names) if any(part in name for part in ('hip_', 'knee', 'ankle_'))]
        t0, calm = self.scene.sim_time_s, 0
        rate = speed = turn = math.inf
        for _ in range(_periods(self, max_s)):
            rate = float(np.abs(np.asarray(robot.obs['body_dq'], float)[legs]).max())
            velocity = robot.base_velocity()
            speed, turn = float(np.linalg.norm(velocity[:2])), abs(float(velocity[5]))
            calm = calm + 1 if rate <= STILL_LEG_RAD_S and speed <= STILL_BASE_MPS and turn <= STILL_YAW_RAD_S else 0
            if calm >= STILL_PERIODS:
                break
            self.control_period(1)
        return dict(seconds=self.scene.sim_time_s - t0, still=calm >= STILL_PERIODS, leg_rate_rad_s=rate,
                    pelvis_mps=speed, yaw_rate_rad_s=turn)

    def _press_and_hold(self) -> None:
        """b6's left-foot press from the measured stance (b6._step_reference, b6._stream_step), streamed with both
        arms held, and held on the pedal (_stream_press_hold). A press that leaves the lid shut steps back, the next
        one aims its toe at the plate's middle from where the first landed (b6's rule), at most press.retries more."""
        press = self.config['expert']['press']
        robot, names = self.robot, list(self.robot.names)
        kin = getattr(self, '_arm_kinematics', None) or ArmKinematics()
        self._arm_kinematics = kin
        wy = names.index('waist_yaw_joint')
        retries = int(press.get('retries', PRESS_RETRIES))
        self.record['press'] = []
        dx = float(self._offset[0])  # the bin's place along x: the plate and the ankle targets move with it
        plate = (PLATE_X_M[0] + dx, PLATE_X_M[1] + dx)
        ankle_x = press['ankle_x_m'] + dx
        for attempt in range(1 + retries):
            self.stage = 'plan_press'
            q_now = np.asarray(robot.obs['body_q'], float).copy()
            r_now = np.asarray(robot.obs['floating_base_pose'], float).copy()
            kin.set(r_now, dict(zip(names, q_now)))
            left0 = np.asarray(kin.body_pose('left_ankle_roll_link')[0], float)
            right0 = np.asarray(kin.body_pose('right_ankle_roll_link')[0], float)
            target_x, land_y = self._press_target(left0, ankle_x)
            roots, bodies, phases, worst, solve = self._step_reference(
                kin, q_now, r_now, ankle_x=target_x, land_y=land_y, hold_s=press['hold_s'],
                step=press['step'], ik=press['ik'],
                waist_yaw_rad=float(q_now[wy] + press.get('torso_turn_rad', 0.)))
            roots, bodies, phases = self._stream_step(roots, bodies, phases, worst, solve, 'press')
            self.record.setdefault('press_reference', dict(
                frames=len(phases), ik_worst=worst, **solve,
                phases={p: [phases.index(p), len(phases) - 1 - phases[::-1].index(p)] for p in dict.fromkeys(phases)}))
            outcome = self._stream_press_hold(kin, roots, bodies, phases)
            self.record['press'].append(dict(outcome, ankle_x_m=ankle_x, target_x_m=target_x, land_y_m=land_y,
                                             left_ankle_start=left0.tolist(), right_ankle_start=right0.tolist(),
                                             pelvis_start=r_now[:3].tolist(), ik_worst=worst, solve=solve['solve']))
            if outcome['held']:
                return
            if attempt == retries:
                raise ExpertFailure(f'the lid did not stay open in {1 + retries} presses')
            aim = float(np.clip(sum(plate)/2 - outcome['toe_x_m'], *PRESS_AIM_STEP_M))
            ankle_x += aim
            self._notice(f"press {attempt + 1}: lid peak {outcome['lid_peak_deg']:.0f} deg, toe at x "
                         f"{outcome['toe_x_m']:.3f} (plate x {plate[0]:.3f}..{plate[1]:.3f}): the foot steps back and "
                         f"presses again, aimed {100*aim:+.1f} cm")
            self.stage = 'press_again'
            self.control_period(_periods(self, PRESS_AGAIN_STAND_S))
            self._stance_corrections(self._bin_stance(), 'walk_to_bin', BOTH)
            self.stage = 'align_foot'
            self.record.setdefault('align_again', []).append(self._align_left_foot())
            self.stage = 'stand_at_bin'
            self.record['still'].append(self._stand_still(self.config['expert']['bin_walk'].get('still_max_s', 1.)))

    def _step_reference(self, kin, q_now, r_now, *, ankle_x, land_y, hold_s, step, ik, waist_yaw_rad, foot='left'):
        """b6._step_reference's solves (PRESS_SOLVES from the measured stance) ranked for a9: a solve SONIC follows
        (the waist and the pelvis's lean within b6's limits), then one that moves smoothly up to the end of its hold
        (at most PRESS_ROW_STEP_RAD between 50 Hz rows; the step back after it is played only after a miss), then the
        nearest to its foot goal. b6 takes the followed solve nearest its foot goal whatever its smoothness: from one
        a9 stance that was a solve 9.7 cm off with a 0.64 rad jump of the left knee at the touch
        where a neighbouring start gave one 5.2 cm off and smooth (offline). The deep ankle target
        is out of reach by design, so b6's feasibility limits do not rank here. Stops at the first followed, smooth
        solve within PRESS_FOOT_GOOD_M."""
        ik_solver, names, best, tried = WholeBodyIK(kin.path), list(self.robot.names), None, []
        waist = [names.index(n) for n in ('waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint')]
        up0 = Rotation.from_quat(r_now[[4, 5, 6, 3]]).apply([0., 0., 1.])
        # press.knee_min_rad: both knees bent at least this much in the solve (a9.yaml: without it the swing leg's knee
        # locks straight from a stance with the left foot behind, and the reference barely lifts the foot)
        knee_min = self.config['expert']['press'].get('knee_min_rad')
        for iterations, hold_waist, turn in PRESS_SOLVES:
            setting = dict(iterations=iterations, hold_waist=hold_waist, pelvis_turn_weight=turn)
            try:
                out = step_reference(
                    ik_solver, q_now, r_now, names, foot=foot, ankle_x=ankle_x, land_y=land_y,
                    land_yaw=self.robot.yaw(), hold_s=hold_s, held_arms=BOTH, hold_waist=hold_waist,
                    knee_min_rad=knee_min, torso_heading_offset_rad=waist_yaw_rad, iterations=iterations,
                    pelvis_turn_weight=turn, **ik, **(APPROVED_STEP | step))
            except (np.linalg.LinAlgError, ValueError) as error:
                tried.append(dict(setting, error=repr(error)))
                continue
            roots, bodies, phases, worst = out[0], out[1], out[2], out[3]
            if not (np.isfinite(roots).all() and np.isfinite(bodies).all()):
                tried.append(dict(setting, error='non-finite reference'))
                continue
            end = len(phases) - phases[::-1].index('hold')  # the step and its hold
            row_step = float(np.abs(np.diff(bodies[:end], axis=0)).max())
            waist_rad = float(np.abs(bodies[:end, waist] - q_now[waist]).max())
            ups = Rotation.from_quat(roots[:end, [4, 5, 6, 3]]).apply([0., 0., 1.])
            lean_rad = float(np.arccos(np.clip(ups @ up0, -1., 1.)).max())
            followed = waist_rad <= PRESS_WAIST_RAD and lean_rad <= PRESS_LEAN_RAD
            smooth_rows = row_step <= PRESS_ROW_STEP_RAD
            feasible = worst['foot_m'] <= PRESS_FOOT_M and worst['com_m'] <= PRESS_COM_M
            tried.append(dict(setting, feasible=feasible, followed=followed, smooth=smooth_rows, row_step_rad=row_step,
                              waist_rad=waist_rad, lean_rad=lean_rad, **{k: float(v) for k, v in worst.items()}))
            key = (not followed, not smooth_rows, worst['foot_m'])
            if best is None or key < best[0]:
                best = key, out, tried[-1]
            if followed and smooth_rows and worst['foot_m'] <= PRESS_FOOT_GOOD_M:
                break
        if best is None:
            raise ExpertFailure(f'no {foot}-foot step reference solved: {tried[-1]["error"]}')
        roots, bodies, phases, worst, _ = best[1]
        if not best[2]['smooth']:
            self._notice(f"{foot}-foot step reference moves {best[2]['row_step_rad']:.2f} rad between rows (no smooth "
                         f"solve among {len(tried)})")
        return roots, bodies, phases, worst, dict(solve=best[2], solves=tried)

    def _press_target(self, left0, ankle_x):
        """The press reference's ankle target (world x) and heel line (world y) for a left ankle standing at
        ``left0``: ``ankle_x`` (press.ankle_x_m with the bin's place, moved by a retry), or deeper where the step
        to the landing (press.land_ankle_x_m) plus SONIC's shortfall (press.step_short_m), at least press.step_min_m,
        asks for it, at most press.ankle_x_min_m; the line that lands the toe on the pedal's middle
        (press.pedal_y_m) under SONIC's sideways response (press.line_gain, press.line_bias_m; a9.yaml), the foot
        taken to land facing the pelvis's present heading plus press.toe_lead_deg (without it: the ankle on the
        pedal's middle). The configuration's x and y are the layout's; the bin's place this episode (_bin_offset) is
        added."""
        press = self.config['expert']['press']
        dx, dy = (float(v) for v in self._offset)
        target = ankle_x
        if press.get('step_short_m') is not None:
            needed = left0[0] - (press['land_ankle_x_m'] + dx)  # the ankle's way to its landing (forward is -x)
            step = max(needed + press['step_short_m'], press.get('step_min_m', 0.))
            deepest = press['ankle_x_min_m'] + dx if press.get('ankle_x_min_m') is not None else ankle_x
            target = float(np.clip(min(ankle_x, left0[0] - step), min(deepest, ankle_x), ankle_x))
        if press.get('pedal_y_m') is None:
            return target, press.get('line_y_m')
        limit = press.get('line_max_m', .1)
        goal = press['pedal_y_m'] + dy
        if press.get('toe_lead_deg') is not None:  # the toe, not the ankle, on the pedal's middle
            goal -= SOLE_TOE_H[0]*math.sin(self.robot.yaw() + math.radians(press['toe_lead_deg']))
        shift = (goal - left0[1] + press.get('line_bias_m', 0.))/press.get('line_gain', 1.)
        return target, float(left0[1] + np.clip(shift, -limit, limit))

    def _stream_press_hold(self, kin, roots, bodies, phases) -> dict:
        """Stream one press and stay on the pedal. The episode's end: in the reference's hold, once the lid has been
        open at least success.lid_open_deg for success.hold_s + press.hold_margin_s without a break and the pelvis is
        still (success.still_mps) or the hold is HOLD_TAIL_FRAMES from its end; SONIC goes back to its planner there and
        nothing is stepped after it, so the last recorded state is the held press. A press whose lid is still below
        the opening press.miss_after_s into the hold steps back at once (the rest of the hold cut) and returns ``held``
        False. The
        upper body goes out every period as the planner's command (see the module docstring). Returns the lid's peak
        and end, the pedal, the left toe (sole outline, world) at the end of the press, and when the lid opened."""
        expert, success, robot = self.config['expert'], self.config['success'], self.robot
        names = list(robot.names)
        # press.hold_margin_s longer than the reward asks: in three replays the lid opened 0.13 s before, with and
        # 0.53 s after the source's (a9.yaml press.hold_margin_s)
        open_deg, pedal_min = float(success['lid_open_deg']), float(success['pedal_min_deg'])
        hold_n = _periods(self, success['hold_s'] + expert['press'].get('hold_margin_s', 0.))
        upper = self._held_upper()
        zero = np.zeros(len(upper))

        def send():
            robot.command(mode=0, upper_body=upper, upper_body_velocity=zero)
            robot.send_command_now()

        def at_now(frame, lid):
            kin.set(robot.obs['floating_base_pose'], dict(zip(names, robot.obs['body_q'])))
            ankle, rotation = kin.body_pose('left_ankle_roll_link')
            toe = ankle + rotation @ SOLE_TOE_H
            return dict(frame=frame, phase=phases[frame], time_s=float(self.scene.sim_time_s), lid_deg=lid,
                        pedal_deg=abs(math.degrees(self.scene.joint_q(PEDAL))), toe_x_m=float(toe[0]),
                        toe_y_m=float(toe[1]), toe_z_m=float(toe[2]), left_ankle=np.asarray(ankle, float).tolist())

        hold_start = phases.index('hold')
        hold_end = len(phases) - 1 - phases[::-1].index('hold')
        miss_frame = hold_start + int(round(expert['press'].get('miss_after_s', 1.)*50))
        self.stage = 'press'
        robot.stream_motion(roots, bodies)
        send()
        last, lid_peak, open_n, opened, at, held, cut = len(phases) - 1, 0., 0, None, None, False, False
        while True:
            self.control_period(1)
            frame = robot.motion_frame()
            self.stage = phases[frame]
            lid = abs(math.degrees(self.scene.joint_q(LID)))
            lid_peak = max(lid_peak, lid)
            # open under the foot: a toe that slips off the plate's edge leaves the lid over the opening for the 3 s
            # of its soft close (a run ended "held" with the lid at 52 deg and falling)
            pressed = (abs(math.degrees(self.scene.joint_q(PEDAL))) >= pedal_min
                       and self._foot_contacts()['left_foot_on_pedal'])
            open_n = open_n + 1 if lid >= open_deg and pressed else 0
            if open_n == 1:
                opened = dict(frame=frame, phase=phases[frame], time_s=float(self.scene.sim_time_s))
            send()
            if not cut and phases[frame] == 'hold':
                still = float(np.linalg.norm(robot.base_velocity()[:3])) <= success['still_mps']
                if open_n >= hold_n and (still or frame >= hold_end - HOLD_TAIL_FRAMES):
                    at, held = at_now(frame, lid), True
                    break
                if (frame >= miss_frame and open_n == 0) or frame >= hold_end - HOLD_TAIL_FRAMES:
                    # missed (or not held to the end): the foot steps back now, the rest of the hold cut
                    at = at_now(frame, lid)
                    rest = slice(hold_end + 1, None)
                    robot.extend_motion(roots[rest], bodies[rest], from_frame=frame + 1)
                    phases = phases[:frame + 1] + phases[rest]
                    last, cut = len(phases) - 1, True
            if frame >= last:
                break
        if at is None:
            at = at_now(frame, lid)
        robot.end_motion(upper_body=upper)
        return dict(held=held, lid_peak_deg=lid_peak, lid_deg=at['lid_deg'], pedal_deg=at['pedal_deg'],
                    toe_x_m=at['toe_x_m'], toe_y_m=at['toe_y_m'], toe_z_m=at['toe_z_m'], left_ankle=at['left_ankle'],
                    opened=opened, end=dict(frame=at['frame'], phase=at['phase'], time_s=at['time_s']),
                    bin_moved_m=self._bin_moved())

    def _bin_moved(self) -> float:
        """The bin root's displacement from its place at the episode's start (m)."""
        row = self.reward._rows(BIN)[0]
        return float(np.linalg.norm(np.asarray(self.scene.body_q()[row][:3], float)
                                    - np.asarray(self.reward._start_body_q()[row][:3], float)))

    def on_period(self) -> None:
        """The lid's unbroken time at or beyond the opening and its peak (run_reward's evidence)."""
        lid = abs(math.degrees(self.scene.joint_q(LID)))
        self._lid_peak_deg = max(getattr(self, '_lid_peak_deg', 0.), lid)
        opened = lid >= float(self.config['success']['lid_open_deg'])
        self._lid_open_s = getattr(self, '_lid_open_s', 0.) + CONTROL_STEPS*self.scene.dt_s if opened else 0.

    # reward ----------------------------------------------------------------------------------------------------------

    def _foot_contacts(self) -> dict:
        """From the latest contact read: whether the left foot touches the pedal, and the other robot bodies touching
        any body of the bin (a shin on the front wall, a hand on the lid)."""
        snapshot, labels = self.contacts, self.scene.labels
        on_pedal, others = False, set()
        for pair in (snapshot.pairs if snapshot is not None else ()):
            for mine, other in ((pair.body_a, pair.body_b), (pair.body_b, pair.body_a)):
                if mine < 0 or other < 0 or '/g1/' not in labels[mine] or 'garbage_bin' not in labels[other]:
                    continue
                if labels[mine].endswith(LEFT_FOOT) and labels[other].endswith(PEDAL_BODY):
                    on_pedal = True
                else:
                    others.add(f"{labels[mine].rsplit('/', 1)[-1]}-{labels[other].rsplit('/', 1)[-1]}")
        return dict(left_foot_on_pedal=on_pedal, other_bin_contacts=sorted(others))

    def _lid_open(self):
        success = self.config['success']
        lid, held = abs(math.degrees(self.scene.joint_q(LID))), float(getattr(self, '_lid_open_s', 0.))
        return self.reward.custom('lid_open', lid >= success['lid_open_deg'] and held >= success['hold_s'] - 1e-6,
                                  lid_deg=lid, open_for_s=held, peak_deg=float(getattr(self, '_lid_peak_deg', 0.)))

    def _pedal_pressed(self):
        pedal = abs(math.degrees(self.scene.joint_q(PEDAL)))
        contacts = self._foot_contacts()
        return self.reward.custom('pedal_pressed', pedal >= self.config['success']['pedal_min_deg']
                                  and contacts['left_foot_on_pedal'], pedal_deg=pedal, **contacts)

    def _balanced(self):
        speed = float(np.linalg.norm(self.robot.base_velocity()[:3]))
        return self.reward.custom('balanced', speed <= self.config['success']['still_mps'], pelvis_speed_mps=speed)

    def _predicates(self) -> list:
        reward, success = self.reward, self.config['success']
        return [self._lid_open(), self._pedal_pressed(), reward.props_unmoved([BIN], success.get('prop_tol_m', .005)),
                reward.standing(), self._balanced()]

    def run_reward(self) -> bool:
        return self.reward.check(self._predicates())

    def get_score(self) -> float:
        """50: the lid reached the opening during the episode; 100: it is held open on the pressed pedal at the end,
        the bin unmoved, the robot standing still."""
        reward = self.reward
        peak = float(getattr(self, '_lid_peak_deg', 0.))
        reached = reward.custom('lid_reached', peak >= self.config['success']['lid_open_deg'], peak_deg=peak)
        return reward.score([(50., [reached]), (100., self._predicates())])
