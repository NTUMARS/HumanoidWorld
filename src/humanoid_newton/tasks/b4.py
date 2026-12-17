"""b4: carry the scanned quilted cushion from the bed to the sofa chaise.

Configuration: ``configs/tasks/b4.yaml``.
The cushion is a free soft tetrahedral volume
(``object:project:tufted_cushion_scan_001``): its state is its particles, read with
``SceneManager.soft_volume_points``. The episode starts from the real start, arms included (``start_upper_body``).

The expert follows the real demo (both demo videos): the right hand alone takes, carries and
lays the cushion; the left arm stays forward over the bed while the right hand grasps, then relaxed at the side.

1. ``open_hands``: both hands open, verified on the measured joints (the real start).
2. ``approach_bed``: one or two short steps facing the bed, the arms kept as they are.
3. ``preshape``: the right hand's fingers open and its thumb rotated into opposition, verified (the
   mandatory hand sequence).
4. ``orient_hands``: a streamed squat and waist lean while the right hand goes palm-down, fingers forward, to
   ``pregrasp_back_m`` before the middle of the cushion's near (tied) edge: its thumb tip just above the bed
   (privileged geometry: the bed's collision top) and below the edge's seam (measured particles).
5. ``approach``: straight on until the thumb tip is ``thumb_in_m`` under the seam, then stop.
6. ``close``: the fingers press down on the cushion's top behind the edge (``press``), then the thumb pries the seam
   up into them (``pinch``); the hand must hold the cushion between its thumb (below) and at least two fingers
   (above), measured on the coupling's hand/particle contacts, or the expert fails.
7. ``lift``: a short lift, the hold measured again, then the robot stands up with the right hand to the carry pose;
   the cushion hangs upright from its near edge, its patterned face away from the robot.
8. ``step_back``, ``turn``, ``walk_to_sofa``: SONIC's walk with the arms kept to the stance before the chaise.
9. ``place``: forward and down from the carry height (no raise) until the cushion's lower edge rests on the seat's
   far part (measured), then the held edge is drawn back and down so the cushion lies flat, patterned face up, the
   tied edge at the seat front.
10. ``release``: the thumb opens out from under the laid edge, the hand rises off it, opens in the air, goes up and
    back clear of the cushion, and the robot straightens and stands.

Success (``run_reward``, measured state only): the cushion's bottom particles over the chaise seat (no overhang), its
centre near the demo's place, its patterned face up within ``face_up_max_deg``, no particle ever down at the floor,
every particle at rest and every hand link clear of it over the last ``rest_window_s``, the robot standing.
"""
from collections import deque
import math

import numpy as np

from humanoid_newton.env.robot import CONTROL_STEPS, UPPER_BODY, heading_vector, inspire_to_sim
from humanoid_newton.env.task_env import ExpertFailure, TaskEnv
from humanoid_newton.expert import OPEN_THUMB_OPPOSED, OPEN_TOLERANCE_RAD, THUMB_OPPOSED_RAD, walk_to
from humanoid_newton.expert.bimanual import measured_point
from scipy.spatial.transform import Rotation
from humanoid_newton.expert.hand_frames import hand_geometry
from humanoid_newton.expert.locomotion import SLOWDOWN_PER_S, turn_to

SIDES = ('left', 'right')
# The demo takes, carries and lays the cushion with the right hand alone (both demo videos); the
# left hand stays open, forward over the bed during the grasp, relaxed at the side after it.
HAND, FREE = 'right', 'left'
EDGE_AXES_H = {side: np.array([0., 0., 1.]) for side in SIDES}  # the spread axis: along the pinched edge
DIGITS = ('thumb', 'index', 'middle', 'ring', 'pinky')
# Thumb and finger contact normals at least this far apart: the seam's bottom lies at the bed (0.52 m on 0.516 m),
# the thumb meets its near face, the fingers the top, the rounded edge between them (82-89 deg with all four fingers
# on it; such pinches lifted the cushion). The lift and the carry then check retention.
OPPOSED_DEG = 75.
# Or the fingers' contacts this far above the thumb's, with two fingers on it: the normals at the rounded seam vary
# (56-169 deg); every pinch that went on to lift the cushion had the fingers 0.8-2.8 cm above the thumb.
ENCLOSE_ABOVE_M = .005
# The torso leans without twisting on the pelvis: the waist's yaw and roll stay near zero (rad). The hips' yaw stays
# free: SONIC's walk leaves the feet splayed up to 23 deg (hip yaw 0.24 and -0.15 rad), and holding it near zero
# turned the whole pelvis 20-30 deg off the bed and folded an elbow against the chest (offline, 21 recorded stances).
TORSO_LOCKS = dict(waist_yaw_joint=.03, waist_roll_joint=.03)
# Front of each shin (knee link frame, m): the most forward vertex of the registered knee collision mesh per 4 cm
# of height, kneecap down (mirror-equal for both knees).
KNEE_FRONT_H = ((.064, 0., .017), (.059, 0., -.093), (.052, 0., -.161), (.042, 0., -.201))
PINCH_CORNER_M = .03
RETAIN_WINDOW_S = .1  # contacts gathered over this long for a retention check (b4._held_over)
IN_HAND_M = .03  # or each thumb tip this close to the cushion (b4._in_hands)
CONVERGE_TOL_M, CONVERGE_GAIN = .012, .8  # closed-loop thumb placement (b4._converge)
FREE_LOCK_RAD = .02  # the left arm held at its commanded joints while the right hand lays the cushion


def _notice(env, text):
    env.notices.append(text)
    print('NOTICE', text, flush=True)


def _periods(env, seconds) -> int:
    return max(1, int(round(seconds/(CONTROL_STEPS*env.scene.dt_s))))


def pinch_geometry(side):
    """The open, thumb-opposed hand (hand frame): thumb tip, the four fingertips' centre and the palm side."""
    tips = {}
    for digit, _, vertices in hand_geometry(side, THUMB_OPPOSED_RAD)['geoms']:
        if digit == 'palm':
            continue
        tip = vertices[np.linalg.norm(vertices, axis=1).argmax()]
        if digit not in tips or np.linalg.norm(tip) > np.linalg.norm(tips[digit]):
            tips[digit] = tip
    palm = np.array([-1., 0., 0.]) if side == 'right' else np.array([1., 0., 0.])
    return tips['thumb'], np.mean([tips[d] for d in DIGITS[1:]], axis=0), palm


def grasp_thumb_tip(side, command):
    """The thumb tip (hand frame) of the INSPIRE ``command`` (INSPIRE_ORDER, 1 open; the rotation opposed)."""
    from humanoid_newton.expert.hand_frames import THUMB_BEND_CLOSED_RAD
    bend = (1. - float(command[4]))*THUMB_BEND_CLOSED_RAD
    vertices = np.concatenate([v for digit, _, v in hand_geometry(side, THUMB_OPPOSED_RAD, thumb_bend_rad=bend)['geoms']
                               if digit == 'thumb'])
    return vertices[np.linalg.norm(vertices, axis=1).argmax()]


def palm_down_rotation(side, forward, finger_pitch_rad):
    """Hand rotation with the fingers along ``forward`` pitched down by ``finger_pitch_rad`` and the palm down."""
    down = np.array([0., 0., -1.])
    f = np.asarray(forward, float)
    f = np.r_[f[:2], 0.]/np.linalg.norm(f[:2])
    u = math.cos(finger_pitch_rad)*f + math.sin(finger_pitch_rad)*down
    v = down - (down @ u)*u
    v /= np.linalg.norm(v)
    y_h = np.array([0., 1., 0.])
    _, _, palm_h = pinch_geometry(side)
    hand = np.column_stack([y_h, palm_h, np.cross(y_h, palm_h)])
    world = np.column_stack([u, v, np.cross(u, v)])
    return world @ hand.T


class _Stop(Exception):
    """expert.stop_after reached (a development run ends there)."""


def _expert_patch():
    """B4_EXPERT_PATCH: a process-local experiment (never in production), a JSON {block: {key: value} or value}
    merged into the expert config (variants side by side on the same seeds); its optional ``robot_start``
    ({position_xy_m, yaw_deg}) replaces the layout's (a start pose compared with one real demo)."""
    import json, os
    from pathlib import Path
    return json.loads(Path(os.environ['B4_EXPERT_PATCH']).read_text()) if os.environ.get('B4_EXPERT_PATCH') else None


class b4(TaskEnv):  # noqa: N801 (RoboDojo rule: class name == task id)
    restore_particles = True  # the cushion starts flat on the bed every episode

    def __init__(self, config, run=None):
        super().__init__(config, run)
        patch = _expert_patch()
        if patch:  # before the scene is composed and the first reset (the start arms, a start pose)
            if patch.get('robot_start'):
                self.config['layout']['robot_start'] = dict(patch['robot_start'])
            if patch.get('physics'):  # profile physics keys for this process only (e.g. soft_volume_hand_margin_m)
                self.run = dict(self.run or {}, physics=dict(patch['physics']))
            self._merge_patch(patch)

    def _merge_patch(self, patch):
        for block, values in patch.items():
            if block in ('robot_start', 'physics'):
                continue
            self.config['expert'][block] = dict(self.config['expert'].get(block) or {}, **values) \
                if isinstance(values, dict) else values  # a scalar or list key (e.g. stop_after) replaced

    def start_upper_body(self):
        """The real start's arms, the waist SONIC's own (zero): with L3 one real demo's first-frame arms drawn by the seed
        (expert.start_arm_samples), else the demos' medians (expert.start_arm_<side>_rad)."""
        from humanoid_newton.expert.bimanual import ARM_JOINTS
        e = self.config['expert']
        arms = {side: e[f'start_arm_{side}_rad'] for side in SIDES}
        self.start_arm_sample = None
        if 'L3' in getattr(self, 'reset_levels', ()) and e.get('start_arm_samples'):
            k = int(np.random.default_rng([int(self.reset_seed), 0xb4]).integers(len(e['start_arm_samples'])))
            sample = e['start_arm_samples'][k]
            arms, self.start_arm_sample = {'left': sample[:7], 'right': sample[7:]}, k
        q = np.zeros(len(UPPER_BODY))
        q[:3] = e.get('start_waist_rad') or (0., 0., 0.)  # waist yaw, roll, pitch
        for side in SIDES:
            for j, value in zip(ARM_JOINTS, arms[side]):
                q[UPPER_BODY.index(f'{side}_{j}_joint')] = value
        return q

    def start_hands(self):
        """Both hands as the real start (expert.start_hands): open, the thumbs opposed."""
        hands = np.asarray(self.config['expert']['start_hands'], float)
        return hands, hands.copy()

    # expert ----------------------------------------------------------------------------------------------------------

    def play_expert(self) -> None:
        self.expert_record = {}
        patch = _expert_patch()
        if patch:  # merged again each episode (idempotent; see _expert_patch)
            self._merge_patch(patch)
            self.expert_record['patch'] = patch
        self._stream_heading = None  # (a failed episode may have left the place's held heading)
        # the last streamed reference is per episode: left over, the next episode's crouch held the free (left) arm at
        # the previous release's end pose (elbow 1.03 rad) and the stand-up swung it forward at 4-5 rad/s (left hand
        # 0.85-1.04 m/s) in every episode after a process's first (60 of 68 screens)
        self._reference_body = self._reference_root = None
        self._particle_frames = []
        self.on_frame.append(self._record_particles)
        self.on_frame.append(self._watch_tets)
        self._expert_playing = True
        try:
            self._play()
        except _Stop:
            _notice(self, f'expert stopped after {self.stage} (expert.stop_after, a development run)')
        finally:
            import json
            self._expert_playing = False
            for callback in (self._record_particles, self._watch_tets):
                while callback in self.on_frame:
                    self.on_frame.remove(callback)
            tets = getattr(self, '_tet_log', None)
            if tets is not None:
                self.expert_record['tetrahedra'] = tets
                if tets['inverted_frames']:
                    _notice(self, f"cushion tetrahedra turned over in {tets['inverted_frames']} frames (lowest volume "
                                  f"ratio {tets['min_volume_ratio']} at {tets['min_at_s']} s, stage {tets['min_stage']})")
            self._write_particles()
            path = self.out_dir/'expert_record.json'
            path.write_text(json.dumps(dict(stage=self.stage, notices=list(self.notices), **self.expert_record),
                                       indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))

    def _watch_tets(self, state):
        """The cushion's tetrahedra at simulation precision every recorded frame (the recording's float16 offsets,
        about 0.1 mm at the cushion's size, cannot tell a crushed tetrahedron's sign): the lowest volume ratio and the
        frames with one turned over. Fibre fill never turns over."""
        log = getattr(self, '_tet_log', None)
        if log is None or getattr(self, '_tet_episode', None) is not self.episode:
            from humanoid_newton.runtime.project_catalog import asset_file
            name = self.config['expert']['object']
            item = next(i for i in self.scene.definition['instances'] if i['name'] == name)
            self._tet_ids = np.load(asset_file(item['asset_id'], 'deformable_volume'))['tets']
            rest = np.asarray(self.scene.soft_volume(name).points, np.float64)  # the built rest shape
            t = self._tet_ids
            self._tet_rest = np.linalg.det(np.stack([rest[t[:, i]] - rest[t[:, 0]] for i in (1, 2, 3)], -1))
            log = self._tet_log = dict(min_volume_ratio=1., min_at_s=None, min_stage=None, inverted_frames=0,
                                       below_5pct_frames=0)
            self._tet_episode = self.episode
        x = np.asarray(self._points(), np.float64)
        t = self._tet_ids
        volume = np.linalg.det(np.stack([x[t[:, i]] - x[t[:, 0]] for i in (1, 2, 3)], -1))
        ratio = volume/self._tet_rest
        low = float(ratio.min())
        if low < log['min_volume_ratio']:
            log.update(min_volume_ratio=round(low, 4), min_at_s=round(self.scene.sim_time_s, 2), min_stage=self.stage)
        log['inverted_frames'] += int(low <= 0.)
        log['below_5pct_frames'] += int(low < .05)

    def _record_particles(self, state):
        """The cushion's particles at every recorded 30 Hz frame (the deforming display's input)."""
        points = self._points()
        centre = points.mean(0)
        self._particle_frames.append((int(state['frame_index']), centre, (points - centre).astype(np.float16)))

    def _write_particles(self):
        """``soft_volume_states.npz`` beside each attached episode recorder's states.jsonl (rendering/
        soft_volume_splats.py): the volume, its asset, per frame the index, centroid and float16 offsets."""
        frames = self._particle_frames
        targets = [cb.__self__.episode_dir for cb in self.on_frame
                   if hasattr(getattr(cb, '__self__', None), 'episode_dir')]
        if not frames or not targets:
            return
        name = self.config['expert']['object']
        item = next(i for i in self.scene.definition['instances'] if i['name'] == name)
        for directory in targets:
            np.savez_compressed(directory/'soft_volume_states.npz', names=np.array([name]),
                                asset_ids=np.array([item['asset_id']]),
                                frame_index=np.array([f[0] for f in frames], np.int32),
                                centre=np.array([f[1] for f in frames]), offsets=np.stack([f[2] for f in frames]))

    def _done(self, stage):
        if self.config['expert'].get('stop_after') == stage:
            raise _Stop()

    def _play(self) -> None:
        e = self.config['expert']
        record = self.expert_record
        self._thumb_h = {side: pinch_geometry(side)[0] for side in SIDES}
        robot = self.robot

        self.stage = 'open_hands'
        record['start_arm_sample'] = getattr(self, 'start_arm_sample', None)  # index into expert.start_arm_samples
        record['open'] = self._verify_hands(np.asarray(e['start_hands'], float), 'open')

        self.stage = 'approach_bed'
        bed, grasp = e['bed'], e['grasp']
        forward = np.r_[heading_vector(math.radians(bed['yaw_deg']))[:2], 0.]
        lateral = np.array([-forward[1], forward[0], 0.])  # the robot's left
        # straight up to the bed, the pelvis stance_left_m left of the edge point the right hand takes (demo: one or
        # two short steps from the start, the right hand reaching the edge's middle)
        stance = self._pinch_place(forward, grasp) + bed['stance_left_m']*lateral
        stance = np.r_[stance[0], bed['stance_y_m']] if abs(forward[1]) > abs(forward[0]) else \
            np.r_[bed['stance_y_m'], stance[1]]
        # the right hand takes the grasp shape on the way (the upper and lower body move together)
        preshape = np.asarray(grasp['preshape'], float)
        robot.set_hands(right=preshape)
        walk_arms = None
        if bed.get('walk_arm_left_rad') is not None:
            # both forearms carried forward as the real operator does from the start (the 29 real demos' start medians,
            # the sim's arms hung at the sides), reached over arms_s on the way
            from humanoid_newton.expert.bimanual import ARM_JOINTS
            names = list(robot.names)
            arms_from = np.asarray(robot.obs['body_q'], float).copy()
            arms_to = arms_from.copy()
            right_arm = bed.get('walk_arm_right_rad')  # None: the right arm as it is (the grasp's start)
            for k, j in enumerate(ARM_JOINTS):
                arms_to[names.index(f'left_{j}_joint')] = bed['walk_arm_left_rad'][k]
                if right_arm is not None:
                    arms_to[names.index(f'right_{j}_joint')] = right_arm[k]
            arms_t0 = self.scene.sim_time_s

            def walk_arms(_distance):
                f = min(1., (self.scene.sim_time_s - arms_t0)/bed.get('arms_s', .8))
                f = f*f*(3. - 2.*f)
                return (1. - f)*arms_from + f*arms_to
        record['bed_walk'] = walk_to(self, stance.tolist(), bed['yaw_deg'], bed['speed_mps'], radius_m=bed['radius_m'],
                                     yaw_tol_deg=bed['yaw_tol_deg'], holding=SIDES, max_walks=bed['max_walks'], arm=walk_arms,
                                     coast_s=bed['coast_s'], face_travel=bed['face_travel'],
                                     slowdown_per_s=None if bed['constant_speed'] else SLOWDOWN_PER_S,
                                     settle_s=bed['settle_s'], final_turn=False)
        # the crouch follows the last step (no standing between the walk and the crouch; the stop's
        # 0.5 s settle and the in-place turn's calm check stood 0.7 s): turned only if the walk left it askew
        if abs(record['bed_walk']['yaw_error_deg']) > bed['yaw_tol_deg']:
            record['bed_walk']['yaw_error_deg'] = turn_to(self, bed['yaw_deg'], bed['yaw_tol_deg'], holding=SIDES)
        if bed.get('calm_mps'):
            # the lean starts once the pelvis has slowed (leaning at once from the short walk's
            # 0.14 m/s, SONIC stepped the pelvis back 15.5 cm median, up to 45 cm, and fell in 2 of 11; runs
            # starting near rest, 10-12 cm): at most calm_max_s, within 3 s between actions
            record['bed_calm'] = self._calm(bed['calm_mps'], bed.get('calm_max_s', 1.))
        if bed.get('foot_clear_m'):
            # a toe resting against the bed frame needs 2-3 cm of clearance (the walk's last step
            # left a toe on the frame or the low box 5 cm out of it in 36 of 36 episodes; moving the stance back
            # cost the grasp, the stance does not decide where the last step lands)
            self.stage = 'adjust_feet'
            record['adjust_feet'] = [self._clear_feet(bed)]
            if record['adjust_feet'][-1].get('foot'):  # then the other foot, if it is also too near
                record['adjust_feet'].append(self._clear_feet(bed, skip=record['adjust_feet'][-1]['foot']))

        self.stage = 'preshape'
        # The grasp's hand: fingers open and straight, the opposed thumb half bent, its tip about a cushion edge's
        # thickness below the fingers' pads (four fingers over the cushion, the palm open, press it,
        # the thumb under it, then the hand closes). Its tip is the hand's reference point until the hand has closed.
        # Shaped during the walk: verified at once.
        record['preshape'] = self._verify_hands(preshape, 'open in the grasp shape', sides=(HAND,))
        open_thumb_h = self._thumb_h[HAND]
        self._thumb_h[HAND] = grasp_thumb_tip(HAND, preshape)

        self.stage = 'orient_hands'
        heading = robot.yaw()
        forward = np.r_[heading_vector(heading)[:2], 0.]
        lateral = np.array([-forward[1], forward[0], 0.])
        up = np.array([0., 0., 1.])
        rotation = Rotation.from_matrix(palm_down_rotation(HAND, forward, math.radians(grasp['finger_pitch_deg'])))
        if grasp.get('along_follow'):
            # the pinch place along the edge follows where the robot stands: the right hand takes the edge
            # bed.stance_left_m right of the measured pelvis (the real demos' hand-to-pelvis offset at the close), as
            # a person takes the edge in front of the hand. The 1-2 step walk to the bed lands +-5-9 cm from its stance;
            # standing 3-9 cm left of it, the fixed pinch put the hand 0.26-0.34 m right of the pelvis, past the head
            # view's right edge in the close (17 of 35 under 0.9). Kept within along_follow
            # [min_m, max_m] of the edge's middle: nearer the corner (-0.13) the cushion hung from it and dropped
            centre = self._points()[self._near_edge()].mean(0)
            pelvis = np.asarray(robot.pelvis_pose()[0], float)
            follow = grasp['along_follow']
            along = float(np.clip((pelvis - centre) @ lateral - bed['stance_left_m'], follow['min_m'], follow['max_m']))
            record['pinch_along_m'] = along
            grasp = dict(grasp, along_m=along)
        target = self._pinch_target(forward, grasp)
        record['pinch_target'] = target.tolist()
        # the seam particles at the pinch place: the part of the edge the hand lifts (the rest of a one-hand edge
        # droops from it: the whole edge's mean rose 19-21 cm of the hand's 45)
        edge = self._near_edge()
        place = self._pinch_place(forward, grasp)
        self._pinched = edge[np.abs((self._points()[edge] - place) @ lateral) < grasp['seam_window_m']]
        back = -grasp['pregrasp_back_m']*forward + grasp['pregrasp_up_m']*up
        ready = -grasp['ready_back_m']*forward + grasp['ready_up_m']*up
        keep_out = self._knees_behind(np.r_[0., bed['side_y_m'], 0.] if abs(forward[1]) > abs(forward[0]) else
                                      np.r_[bed['side_y_m'], 0., 0.], forward, grasp['knee_clear_m'])
        # Both knees bent at least knee_min_rad (from a staggered stance the solve otherwise kept the front leg
        # straight and stooped); the torso leans without twisting (TORSO_LOCKS).
        crouch = dict(pelvis_z=grasp['pelvis_z_m'], torso_pitch=grasp['torso_pitch_rad'], posture=self._posture(),
                      joint_min=dict({k: -v for k, v in TORSO_LOCKS.items()},
                                     **{f'{side}_knee_joint': grasp['knee_min_rad'] for side in SIDES}),
                      joint_max=dict(TORSO_LOCKS))
        if not grasp['free_hold']:  # the left arm kept as it is, relaxed (a slight bend, natural)
            crouch = self._free_arm(crouch)
        stance = self._measured_body()  # the standing body the robot rises back to with the cushion
        # the open left hand held out forward over the bed beside the cushion, clear of it (demo: the left arm level
        # over the bed while the right hand takes the edge), its start orientation kept
        free = (target + grasp['free_left_m']*lateral + grasp['free_up_m']*up - grasp['free_back_m']*forward,
                Rotation.from_matrix(measured_point(self, FREE, self._thumb_h[FREE])[1]), self._thumb_h[FREE], None)

        def hands_at(offset, bias=None):
            shift = np.zeros(3) if bias is None else bias[HAND]
            return {HAND: (target + offset - shift, rotation, self._thumb_h[HAND], None), **({FREE: free} if grasp['free_hold'] else {})}
        # Crouch (streamed whole-body motion) with the hand oriented clear of the cushion, then to the pre-grasp,
        # closed loop on the measured thumb: SONIC leans short of a deep reference (pelvis 24 deg for 31) and sways,
        # the thumbs ended 4-10 cm off, and an offset taken from one pose overshot the next by 14 cm
        # Each pass is solved from the measured robot, its goal shifted against the remaining error.
        # Down and reaching at once in one stream (crouch while reaching): the crouch deepens through
        # the hand's ready and pre-grasp poses (crouch_ready_frac, then halfway on from it, of the pelvis drop and the
        # lean) and ends with the hand just before the seam (no contact yet), closed loop in 3D there: from the
        # pre-grasp alone the last 7 cm changed SONIC's offsets and the thumbs ended 2-2.6 cm high, on the seam.
        # Crouched fully at the ready pose, the arm alone reached on for 2.4 s.
        near = -grasp['near_back_m']*forward + grasp['near_up_m']*up
        standing_z = float(robot.pelvis_pose()[0][2])

        def part(f):
            return dict(crouch, pelvis_z=standing_z + f*(grasp['pelvis_z_m'] - standing_z),
                        torso_pitch=f*grasp['torso_pitch_rad'])
        f_ready = grasp['crouch_ready_frac']

        def to_near(bias, first):
            if first:
                return [(grasp['crouch_s'], 'crouch', dict(part(f_ready), hands=hands_at(ready, bias), natural=True,
                                                           through=True)),
                        (grasp['orient_s'], 'orient_hands', dict(part((1. + f_ready)/2.), hands=hands_at(back, bias),
                                                                 through=True)),
                        (grasp['near_s'], 'approach', dict(crouch, hands=hands_at(near, bias)))]
            return [(grasp['correct_s'], 'approach', dict(crouch, hands=hands_at(near, bias)))]
        record['crouch'], bias = self._converge(to_near, {HAND: target + near}, keep_out,
                                                passes=grasp['correct_passes'])

        # the last few cm straight on under the seam, then corrections horizontal or down (the thumb is at the seam by
        # then: raised, it would press onto the cushion's top)
        def to_pinch(bias, first):
            hold = dict(crouch, hands=hands_at(np.zeros(3), bias))
            return [(grasp['approach_s'], 'approach', hold)] if first else [(grasp['correct_s'], 'approach', hold)]
        record['approach'], bias = self._converge(to_pinch, {HAND: target}, keep_out, passes=grasp['approach_passes'],
                                                  start=bias, horizontal=True)
        record['grasp_error_m'] = self._thumb_errors({HAND: target})[HAND].tolist()
        self._done('approach')

        self.stage = 'close'
        tuck, pinch = np.asarray(grasp['tuck'], float), np.asarray(grasp['pinch'], float)

        def take():
            """The real robot's grasp: the open hand's four straight fingers on the cushion's top
            (pressing it a little), the open thumb down by the bed just off the edge; the thumb bends, its tip sweeping
            on and up under the edge (open to half bent: 2.5 cm on, 3.7 cm up), and the fingers close over the top: the
            edge held in the whole hand. The palm-down INSPIRE thumb points down, so the hand sliding on pushed the
            cushion with it instead of going under; slide_in_m and press_m stay available (0: none).
            Returns the hand's contacts after the press and after the close."""
            # on until the thumb is under the edge, closed loop on the measured thumb (horizontal): one open-loop slide
            # left it 8 mm short of the visible edge (SONIC 2 cm short of the approach and of the slide)
            slid_at, slid_bias = np.zeros(3), bias
            if grasp['slide_in_m'] > 0.:
                slid_at = grasp['slide_in_m']*forward
                record['grasp_slide'], slid_bias = self._converge(
                    lambda b, first: [(grasp['slide_s'] if first else grasp['correct_s'], 'press',
                                       dict(crouch, hands=hands_at(slid_at, b)))],
                    {HAND: target + slid_at}, keep_out, passes=grasp['slide_passes'], start=bias, horizontal=True)
            if grasp['press_m'] > 0.:
                self._stream([(grasp['press_s'], 'press', dict(crouch, hands=hands_at(slid_at - grasp['press_m']*up,
                                                                                       slid_bias)))], keep_out)
            pressed = self._hand_contacts()[HAND]
            robot.set_hands(right=tuck)
            if grasp.get('settle_wait'):  # until the measured hand has closed as far as the cushion lets it
                record.setdefault('hand_waits', []).append(self._wait_hand(tuck, grasp['tuck_s'], grasp['settle_timeout_s']))
            else:
                self.control_period(_periods(self, grasp['tuck_s']))
            robot.set_hands(right=pinch)
            # the legs rise as soon as the hand has it: enclosed after close_check_s, the rest of
            # the close goes on in the stand-up; otherwise the whole close_s, then the enclosure is judged
            if grasp.get('settle_wait'):
                record.setdefault('hand_waits', []).append(
                    self._wait_hand(pinch, grasp['close_check_s'], grasp['settle_timeout_s']))
            else:
                self.control_period(_periods(self, grasp['close_check_s']))
            held = self._hand_contacts()[HAND]
            if not (held['enclosed'] and len(held['fingers']) >= grasp['regrasp_fingers']):
                self.control_period(_periods(self, grasp['close_s'] - grasp['close_check_s']))
                held = self._hand_contacts()[HAND]
            return pressed, held
        record['pressed_contacts'], held = take()
        record['closed_contacts'] = held
        # Held by fewer than regrasp_fingers fingers: let go and take it again a little deeper (as a person adjusts a
        # loose grip): every hand that held by two fingers lost the cushion in the carry, none with three or four
        # (6 runs).
        record['regrasp'] = []
        for _ in range(grasp['regrasp_tries']):
            if len(held['fingers']) >= grasp['regrasp_fingers']:
                break
            self.stage = 'regrasp'
            robot.set_hands(right=preshape)
            self._verify_hands(preshape, 'open to take the edge again', sides=(HAND,))
            bias = {HAND: bias[HAND] - grasp['regrasp_in_m']*forward}
            self._stream([(grasp['correct_s'], 'regrasp', dict(crouch, hands=hands_at(np.zeros(3), bias)))],
                         keep_out)
            self.stage = 'close'
            pressed, held = take()
            record['regrasp'].append(dict(pressed=pressed, closed=held))
        if not held['enclosed']:
            raise ExpertFailure(f'no pinch of the cushion by the right hand: thumb {held["thumb"]} fingers '
                                f'{held["fingers"] or "none"} opposition {held["opposition_deg"]:.0f} deg')
        robot.set_hands(right=np.asarray(grasp['hold'], float))
        self._thumb_h[HAND] = open_thumb_h  # the open thumb's tip: the hand's reference point from here on
        self._done('close')

        self.stage = 'lift'
        before = self._near_edge_z()
        # Lifted by standing up, one motion from the grasp (as the hand takes it the legs are already
        # rising): to the stance it stood in (a measured balanced body: the body solve itself stayed crouched from a
        # staggered stance), the arms in joint space to the carry arms: the right hand's held edge
        # in front at chest height, the cushion hanging over the bed (demo), the left arm relaxed at the side. Solving
        # the carry hand goals on from the grasp's arms let the forearms drift 2 rad and the wrists flex 1.5 rad
        # Before: a separate 6 cm lift, checked, then the stand-up (2.8 s with its settles).
        carry = e['carry']
        from humanoid_newton.expert.bimanual import ARM_JOINTS
        from humanoid_newton.expert.whole_body import BODY_JOINTS
        lifted = self._measured_body()
        carried = stance[1].copy()
        for j, right, left in zip(ARM_JOINTS, carry['arm_right_rad'], carry['free_arm_left_rad']):
            carried[BODY_JOINTS.index(f'{HAND}_{j}_joint')] = right
            carried[BODY_JOINTS.index(f'{FREE}_{j}_joint')] = left
        keys = []
        for i in range(1, carry['stand_keys'] + 1):
            f = i/carry['stand_keys']
            root = (1 - f)*lifted[0] + f*stance[0]
            root[3:] /= np.linalg.norm(root[3:])
            keys.append((carry['stand_s']/carry['stand_keys'], 'lift' if i == 1 else 'stand_up', dict(
                pelvis_z=0., torso_pitch=0., hands={}, body=(root, (1 - f)*lifted[1] + f*carried),
                through=i < carry['stand_keys'])))
        record['stand_up'] = self._stream(keys, keep_out)
        robot.end_motion(upper_body=self._commanded_upper())
        record['carry_contacts'] = held = self._held_over(carry['settle_s'])
        record['lift_check'] = dict(contacts=held[HAND], near_edge_rise_m=self._near_edge_z() - before)
        record['thumb_to_cushion_m'] = near = self._in_hands()
        record['carried_edge_rise_m'] = rise = self._near_edge_z() - before
        if rise < carry['min_rise_m']:
            raise ExpertFailure(f'cushion not lifted standing up: its held edge rose {rise*100:.0f} cm')
        if not self._retains(held) and near > IN_HAND_M:
            raise ExpertFailure(f'cushion not retained standing up: thumb {held[HAND]["thumb"]} fingers '
                                f'{held[HAND]["fingers"]}')
        self._done('lift')

        if e['step_back_m'] > 0.:
            self.stage = 'step_back'
            pelvis, _ = robot.pelvis_pose()
            back_xy = np.asarray(pelvis[:2]) - e['step_back_m']*forward[:2]
            record['step_back'] = walk_to(self, back_xy.tolist(), math.degrees(heading), e['back_speed_mps'],
                                          radius_m=.10, yaw_tol_deg=6., holding=(HAND,), max_walks=1,
                                          face_travel=False)
        sofa = e['sofa']
        # turning towards the chaise at a person's pace first (turned by the walk itself: 120 deg in 0.5 s, the
        # hanging cushion swung out)
        self.stage = 'turn'
        record['turn'] = self._turn_walking(sofa)
        self.stage = 'walk_to_sofa'
        # the held cushion lowered from its lift over the bed to a relaxed carry at the waist as the walk starts
        # (no need to carry it at shoulder height; the whole arm turns down about the shoulder, the
        # wrist as it was)
        names = list(robot.names)
        lifted_upper = self._commanded_upper()
        walking_upper = lifted_upper.copy()
        for j, value in zip(ARM_JOINTS, carry['walk_arm_right_rad']):
            walking_upper[names.index(f'{HAND}_{j}_joint')] = value
        lower_from = self.scene.sim_time_s
        # over the walk's last ready_m the right arm reaches forward towards the place (near the
        # sofa the hand already gets ready to lay it down; arrived, it lays it down at once)
        ready_upper = walking_upper.copy()
        for j, value in zip(ARM_JOINTS, sofa['ready_arm_right_rad']):
            ready_upper[names.index(f'{HAND}_{j}_joint')] = value
        sent = [walking_upper]

        def lower_arm(distance):
            f = min(1., (self.scene.sim_time_s - lower_from)/carry['lower_s'])
            f = f*f*(3. - 2.*f)
            g = float(np.clip((sofa['ready_m'] - distance)/sofa['ready_m'], 0., 1.))
            g = g*g*(3. - 2.*g)
            sent[0] = (1. - g)*((1. - f)*lifted_upper + f*walking_upper) + g*ready_upper
            return sent[0]
        record['sofa_walk'] = walk_to(self, sofa['stance_xy_m'], sofa['yaw_deg'], e['speed_mps'], arm=lower_arm,
                                      radius_m=sofa['radius_m'], yaw_tol_deg=sofa['yaw_tol_deg'], holding=(HAND,),
                                      max_walks=sofa['max_walks'], coast_s=sofa['coast_s'], face_travel=sofa['face_travel'],
                                      settle_s=sofa['settle_s'], final_turn=False, via=(sofa['via_xy_m'],),
                                      face_goal_within_m=sofa['face_goal_within_m'])
        for name in UPPER_BODY:  # the last arm sent is the commanded upper body from here on (_commanded_upper)
            self._reference_body[BODY_JOINTS.index(name)] = sent[0][names.index(name)]
        self._check_held('the walk to the sofa')
        self._done('walk_to_sofa')

        self.stage = 'place'
        record['place'] = self._place(e['place'])

        self.stage = 'release'
        record['release'] = self._release(e['release'], e['place'])

    def _turn_walking(self, sofa) -> float:
        """Turn to the chaise at turn_deg_s while walking slowly (turn_walk_mps) towards its stance, away from the bed,
        as a person steps off while turning; returns the heading left (deg). Turned in place right by the bed, the feet
        came within 4-5 cm of its side in every run and one drift of 9 cm towards it tripped the robot
        The turn goes the configured way (turn_left) while more than 90 deg remain (a 180 deg turn has no
        shorter side): clockwise, as the real robot turns in both demos (sim and real episodes meet
        in one checkpoint, the turn must not be mirrored). It ends facing the walk's first leg (towards sofa.via_xy_m,
        the walk faces its travel), not the chaise: turned to the chaise first, the walk turned back 30 deg."""
        from humanoid_newton.env.robot import wrap_angle
        from humanoid_newton.expert.locomotion import _PlannerWalk, _held_upper_body
        robot = self.robot
        walk = _PlannerWalk(self, _held_upper_body(robot, (HAND,)))
        target = np.asarray(sofa['via_xy_m'], float)
        leg = target - np.asarray(robot.pelvis_pose()[0][:2], float)
        goal, commanded = math.atan2(leg[1], leg[0]), robot.yaw()
        step = math.radians(sofa['turn_deg_s'])*CONTROL_STEPS*self.scene.dt_s
        while True:
            left = wrap_angle(goal - commanded)
            if abs(left) > math.pi/2:
                left = abs(left) if sofa['turn_left'] else -abs(left)
            done = abs(left) <= step
            commanded = goal if done else commanded + math.copysign(step, left)
            away = target - np.asarray(robot.pelvis_pose()[0][:2], float)
            travel = away/max(float(np.linalg.norm(away)), 1e-9)
            facing = np.asarray(heading_vector(commanded)[:2], float)
            limit = sofa.get('turn_travel_max_deg')
            if limit is not None:
                # at most turn_travel_max_deg off the facing, on the turn's side: the turn starts with a side step
                # into it instead of stepping backwards (the via point lies behind the robot at the bed: a 22 cm
                # back step first)
                off = math.atan2(facing[0]*travel[1] - facing[1]*travel[0], float(facing @ travel))
                if abs(off) > math.radians(limit):
                    side = math.copysign(1., left) if abs(left) > 1e-6 else math.copysign(1., off)
                    a = math.atan2(facing[1], facing[0]) + side*math.radians(limit)
                    travel = np.array([math.cos(a), math.sin(a)])
            if sofa.get('turn_in_place'):
                # in place, as the 29 real demos turn (170 deg before the pelvis moves 0.3 m, 4-6 short steps, about
                # 2.4 s): SONIC's planner idle with the
                # facing ramped clockwise; the walk then goes straight to the sofa (walking while turning, the sim's
                # pelvis went round a 1.5 m arc)
                robot.command(mode=0, facing=(*facing, 0.), **_held_upper_body(robot, (HAND,)))
            else:
                walk(travel, facing, sofa['turn_walk_mps'])
            self.control_period(1)
            if done:
                break
        return math.degrees(wrap_angle(goal - robot.yaw()))

    def _whole_body(self):
        if getattr(self, '_wb_ik', None) is None:
            from humanoid_newton.expert.bimanual import kinematics
            from humanoid_newton.expert.whole_body import WholeBodyIK
            self._wb_ik = WholeBodyIK(kinematics(self).path)
        return self._wb_ik

    def _stream(self, keys, keep_out=(), stop=None, measured_arms=False) -> dict:
        """Solve the key poses from the measured robot and stream them (expert.bimanual.build_reference); ``stop``
        (frame) true holds the frame playing then (play_reference). The upper body starts from its command, or with
        ``measured_arms`` from the measured joints (once the cushion rests on the seat: going back to the command
        SONIC had overshot lifted its landed edge 11 cm and slid it 17 cm back)."""
        from humanoid_newton.expert.bimanual import build_reference, play_reference
        from humanoid_newton.expert.whole_body import BODY_JOINTS
        robot = self.robot
        names = list(robot.names)
        q_now = np.asarray(robot.obs['body_q'], float)[[names.index(n) for n in BODY_JOINTS]]
        r_now = np.asarray(robot.obs['floating_base_pose'], float).copy()
        # the upper body on from its command (the measured arms sag under the cushion: starting from them would step
        # the command down), the legs from the measured robot
        held = None if measured_arms else robot.held_command().get('upper_body')
        if held is not None:
            for name, value in zip(UPPER_BODY, held[0]):
                q_now[BODY_JOINTS.index(name)] = value
        from humanoid_newton.expert.bimanual import kinematics
        heading = self.__dict__.get('_stream_heading')  # the place's held heading (place.hold_heading), else measured
        roots, bodies, phases, residuals = build_reference(self._whole_body(), r_now, q_now, keys,
                                                           heading=robot.yaw() if heading is None else heading,
                                                           keep_out=keep_out,
                                                           kin=kinematics(self))
        played = play_reference(self, roots, bodies, phases, names_ik=BODY_JOINTS, stop=stop)
        self._reference_body = np.asarray(bodies[played], float)
        self._reference_root = np.asarray(roots[played], float)
        return dict(frames=len(phases), played=played, residuals=residuals)

    def _commanded_upper(self):
        """All 29 body joints (robot order) with the upper body the last streamed reference frame commanded: the
        planner keeps that, not the measured arms (they sag under the held cushion; holding the sagged pose as the
        command let the right hand sink 6 cm more and the pinch open)."""
        from humanoid_newton.expert.whole_body import BODY_JOINTS
        names = list(self.robot.names)
        q = np.asarray(self.robot.obs['body_q'], float).copy()
        for name in UPPER_BODY:
            q[names.index(name)] = self._reference_body[BODY_JOINTS.index(name)]
        return q

    def _converge(self, keys_of, goals, keep_out, *, passes, start=None, horizontal=False, measured_arms=False):
        """Stream ``keys_of(bias, first)`` (its hand goals shifted by -bias), then up to ``passes`` corrections
        while a measured thumb tip of ``goals`` {side: point} is more than CONVERGE_TOL_M off its goal, each adding
        CONVERGE_GAIN of the error to the bias (``horizontal``: its horizontal part, and down only; ``measured_arms``:
        each pass from the measured arms, see _stream). Returns the passes' record and the final bias."""
        bias = {side: np.zeros(3) for side in goals} if start is None else {s: np.array(b) for s, b in start.items()}
        record = []
        for i in range(passes + 1):
            streamed = self._stream(keys_of(bias, i == 0), keep_out, measured_arms=measured_arms)
            error = self._thumb_errors(goals)
            record.append(dict(streamed, error_m={s: e.tolist() for s, e in error.items()},
                               bias_m={s: b.tolist() for s, b in bias.items()}))
            if max(float(np.linalg.norm(e)) for e in error.values()) <= CONVERGE_TOL_M:
                break
            for side in goals:
                step = CONVERGE_GAIN*error[side]
                if horizontal:  # down onto the bed only (a thumb 1.3 cm high met the seam's face at 65 deg)
                    step[2] = max(step[2], 0.)
                bias[side] = bias[side] + step
        return record, bias

    def _thumb_errors(self, goals) -> dict:
        """Measured thumb tip minus its goal, per side (world m)."""
        return {side: measured_point(self, side, self._thumb_h[side])[0] - np.asarray(goals[side], float)
                for side in goals}

    def _wait_hand(self, command, min_s, timeout_s, side=HAND, tol=.03, still=.01, window_s=.2) -> dict:
        """Hold until the measured hand (rt/inspire/state, 15 Hz) has done what `command` asks: every commanded
        degree of freedom at its command or, after min_s, not moving any more (blocked by what it holds) over window_s.
        The real hand closes at 2.4 /s (fingers) and 1.36 /s (thumb) after 0.11 s: a fixed short close
        lifted the edge with the fingers still at 0.9 and the carry dropped it. Never past timeout_s."""
        command = np.asarray(command, float)
        start = self.robot.hand_state()[side]
        dofs = np.flatnonzero(np.abs(command - start) > tol)
        history, elapsed, period = [], 0., CONTROL_STEPS*self.scene.dt_s
        while True:
            self.control_period(1)
            elapsed += period
            now = self.robot.hand_state()[side]
            history.append((elapsed, now))
            reached = np.abs(now[dofs] - command[dofs]) <= tol
            past = [v for t, v in history if t <= elapsed - window_s]
            stopped = np.abs(now[dofs] - past[-1][dofs]) <= still if past else np.zeros(len(dofs), bool)
            if elapsed >= min_s and np.all(reached | stopped):
                return dict(s=round(elapsed, 3), state=np.round(now, 3).tolist(), timeout=False)
            if elapsed >= timeout_s:
                return dict(s=round(elapsed, 3), state=np.round(now, 3).tolist(), timeout=True)

    def _calm(self, mps, max_s, calm_s=.1):
        """Hold the current command until the pelvis's horizontal speed stays under ``mps`` for ``calm_s`` (at most
        ``max_s``); returns the time waited and the speed at the end."""
        t0, calm = self.scene.sim_time_s, 0
        speed = float(np.linalg.norm(self.robot.base_velocity()[:2]))
        for _ in range(_periods(self, max_s)):
            speed = float(np.linalg.norm(self.robot.base_velocity()[:2]))
            calm = calm + 1 if speed < mps else 0
            if calm >= _periods(self, calm_s):
                break
            self.control_period(1)
        return {'waited_s': round(self.scene.sim_time_s - t0, 3), 'speed_mps': round(speed, 3)}

    def _verify_hands(self, command, what, timeout_s=1.5, sides=SIDES):
        goal = inspire_to_sim(command)
        worst = math.inf
        for _ in range(_periods(self, timeout_s)):
            self.control_period(1)
            q = self.robot.hand_q_rad()
            worst = max(float(np.abs(q[side] - goal).max()) for side in sides)
            if worst <= OPEN_TOLERANCE_RAD:
                return worst
        raise ExpertFailure(f'hands not {what} after {timeout_s} s: a joint is {worst:.3f} rad off')

    def _cushion_local(self):
        """Rest-local coordinates of the cushion's particles (asset frame: +Y the tied edge, +Z the front)."""
        if getattr(self, '_local', None) is None:
            from scipy.spatial.transform import Rotation
            name = self.config['expert']['object']
            volume = self.scene.soft_volume(name)
            item = next(i for i in self.scene.definition['instances'] if i['name'] == name)
            rotation = Rotation.from_euler('xyz', item['rotation_deg'], degrees=True)
            self._local = rotation.inv().apply(volume.points - np.asarray(item['position_m'], float))
        return self._local

    def _points(self):
        return np.asarray(self.scene.soft_volume_points(self.config['expert']['object']), float)

    def _near_edge(self):
        """Particles of the tied edge's outer row (the seam the hands pinch)."""
        local = self._cushion_local()
        return np.flatnonzero(local[:, 1] >= local[:, 1].max() - 1e-6)

    def _near_edge_z(self):
        """Mean height of the seam particles at the pinch place."""
        return float(self._points()[self._pinched, 2].mean())

    def _support_top(self, xy, radius=.015):
        """Highest static collision top under ``xy`` (privileged scene geometry: the bed's scan boxes)."""
        shapes = getattr(self, '_static_boxes', None)
        if shapes is None:
            from humanoid_newton.expert.reach import collision_shapes
            from scipy.spatial.transform import Rotation
            all_shapes = collision_shapes(self.scene.model)
            boxes = []
            for i in range(len(all_shapes.labels)):
                if int(all_shapes.body[i]) >= 0:
                    continue
                r = Rotation.from_quat(all_shapes.quat_xyzw[i]).as_matrix()
                corners = all_shapes.center[i] + (np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1)
                                                             for c in (-1, 1)])*all_shapes.half[i]) @ r.T
                boxes.append((corners.min(0), corners.max(0)))
            shapes = self._static_boxes = boxes
        top = -math.inf
        for lo, hi in shapes:
            if lo[0] - radius <= xy[0] <= hi[0] + radius and lo[1] - radius <= xy[1] <= hi[1] + radius and hi[2] < 1.:
                top = max(top, float(hi[2]))
        return top

    def _pinch_place(self, forward, grasp):
        """The near (tied) edge's point the right hand takes: its middle, ``grasp.along_m`` to the robot's left, at
        least PINCH_CORNER_M from a corner (world, measured particles)."""
        points = self._points()[self._near_edge()]
        lateral = np.array([-forward[1], forward[0], 0.])  # the robot's left
        along = points @ lateral
        centre = points.mean(0)
        middle = float(np.clip(centre @ lateral + grasp['along_m'], along.min() + PINCH_CORNER_M,
                               along.max() - PINCH_CORNER_M))
        return centre + (middle - centre @ lateral)*lateral

    def _pinch_target(self, forward, grasp):
        """The right thumb tip's grasp target: under the near seam at the pinch place, just above the bed."""
        points = self._points()
        edge = self._near_edge()
        lateral = np.array([-forward[1], forward[0], 0.])
        place = self._pinch_place(forward, grasp)
        seam = points[edge[np.abs((points[edge] - place) @ lateral) < grasp['seam_window_m']]]
        outer = float((seam @ forward).min())  # the seam's edge towards the robot
        volume = self.scene.soft_volume(self.config['expert']['object'])
        bottom = float(seam[:, 2].min()) - (volume.edge_radius_m or volume.particle_radius_m)  # the seam's contact
        target = place + (outer + grasp['thumb_in_m'] - place @ forward)*forward
        floor = self._support_top(target[:2]) + grasp['thumb_clear_m']
        ceiling = bottom - grasp['thumb_half_m']
        target[2] = floor if floor <= ceiling else (floor + ceiling)/2
        if floor > ceiling:
            _notice(self, f'thumb: bed top {floor - grasp["thumb_clear_m"]:.3f} m leaves no room under the seam '
                          f'bottom {bottom:.3f} m; thumb tip at {target[2]:.3f} m')
        return target

    def _measured_body(self):
        """The measured floating base (xyz wxyz) and body joints (whole_body.BODY_JOINTS order)."""
        from humanoid_newton.expert.whole_body import BODY_JOINTS
        names = list(self.robot.names)
        return (np.asarray(self.robot.obs['floating_base_pose'], float).copy(),
                np.asarray(self.robot.obs['body_q'], float)[[names.index(n) for n in BODY_JOINTS]])

    @staticmethod
    def _knees_behind(point, forward, clearance):
        """Keep-out planes for the shins' fronts (KNEE_FRONT_H on the knee links' collision meshes): ``clearance``
        behind the plane through ``point`` facing ``forward``."""
        return [(f'{side}_knee_link', np.asarray(h, float), np.asarray(point, float), np.asarray(forward, float),
                 clearance) for side in SIDES for h in KNEE_FRONT_H]

    def _sofa_keep_out(self, place, forward):
        """The shins' keep-out planes at the sofa: knee_clear_m behind the frame's front panel (base_front_y_m; the
        seat cushion's front is 7 cm further in)."""
        return self._knees_behind(np.r_[place['front_xy_m'][0], place['base_front_y_m'], 0.], forward,
                                  place['knee_clear_m'])

    def _hand_contacts(self) -> dict:
        """Per hand: digits touching the cushion's particles now (the coupling's contact records), each digit's mean
        contact normal and point, and the angle between the thumb's and the fingers' mean normals (opposed: thumb and
        a finger pressing more than OPPOSED_DEG apart; enclosed: two fingers on it, opposed or above the thumb by
        ENCLOSE_ABOVE_M: the edge between them)."""
        solver = self.scene.manager._solver
        particles, shapes, normals = solver.particle_contacts()
        volume = self.scene.soft_volume(self.config['expert']['object'])
        mask = (particles >= volume.start) & (particles < volume.stop)
        if getattr(self, '_shape_body', None) is None:
            self._shape_body = self.scene.model.shape_body.numpy()
        labels = self.scene.labels
        points = np.asarray(self.scene.host('particle_q'))
        out = {}
        for side in SIDES:
            seen, where = {}, {}
            for particle, shape, normal in zip(particles[mask], shapes[mask], normals[mask]):
                body = int(self._shape_body[shape]) if 0 <= shape < len(self._shape_body) else -1
                if body < 0 or f'/g1/{side}_hand_' not in labels[body]:
                    continue
                digit = next((d for d in DIGITS if f'_hand_{d}' in labels[body]), 'palm')
                seen.setdefault(digit, []).append(normal)
                where.setdefault(digit, []).append(points[particle])
            fingers = sorted(d for d in seen if d in DIGITS[1:])
            angle = 0.
            if 'thumb' in seen and fingers:
                a = np.sum(seen['thumb'], axis=0)
                b = np.sum([n for d in fingers for n in seen[d]], axis=0)
                if np.linalg.norm(a) > 0 and np.linalg.norm(b) > 0:
                    angle = math.degrees(math.acos(float(np.clip(a @ b/np.linalg.norm(a)/np.linalg.norm(b), -1, 1))))
            digits = {d: dict(n=len(v), normal=np.round(np.mean(v, axis=0), 3).tolist(),
                              point=np.round(np.mean(where[d], axis=0), 3).tolist()) for d, v in seen.items()}
            # the fingers' contacts above the thumb's: the edge between the thumb (below) and the fingers (above)
            above = (float(np.mean([p for d in fingers for p in where[d]], axis=0)[2] - np.mean(where['thumb'], axis=0)[2])
                     if 'thumb' in seen and fingers else -math.inf)
            opposed = bool('thumb' in seen and fingers and angle > OPPOSED_DEG)
            out[side] = dict(thumb='thumb' in seen, fingers=fingers, palm='palm' in seen,
                             records=int(sum(len(v) for v in seen.values())), opposition_deg=angle,
                             opposed=opposed, fingers_above_thumb_m=above, digits=digits,
                             enclosed=bool(len(fingers) >= 2 and (opposed or above >= ENCLOSE_ABOVE_M)))
        return out

    def _held_over(self, seconds) -> dict:
        """The hands' contacts with the cushion over the next ``seconds`` (each digit seen in any period): the
        coupling's contact records flicker; at one instant the right hand's fingers were missing though they stayed
        within 1-3 mm of the held cushion."""
        seen, last = {side: (False, set(), False) for side in SIDES}, None
        for _ in range(_periods(self, seconds)):
            self.control_period(1)
            last = self._hand_contacts()
            seen = {side: (seen[side][0] or last[side]['thumb'], seen[side][1] | set(last[side]['fingers']),
                           seen[side][2] or last[side]['palm']) for side in SIDES}
        return {side: dict(last[side], thumb=seen[side][0], fingers=sorted(seen[side][1]), palm=seen[side][2])
                for side in SIDES}

    def _in_hands(self) -> float:
        """The right thumb tip's distance to the nearest cushion particle (m): the cushion moved with the hand."""
        return float(np.linalg.norm(self._points() - measured_point(self, HAND, self._thumb_h[HAND])[0], axis=1).min())

    def _check_held(self, what):
        held = self._held_over(RETAIN_WINDOW_S)
        lowest = float(self._points()[:, 2].min())
        near = self._in_hands()
        held['thumb_to_cushion_m'] = near
        # In the hand by contact, or the thumb still at the cushion: the closed grip's contact records miss the
        # fingers pressed into the cover (the cushion hanging 0.59 m up after the walk, thumb only recorded).
        if not self._retains(held) and not (near <= IN_HAND_M and lowest > float(self.config['success']['floor_z_m'])):
            raise ExpertFailure(f'cushion not retained during {what}: thumb {held[HAND]["thumb"]} fingers '
                                f'{held[HAND]["fingers"]} palm {held[HAND]["palm"]}; lowest particle {lowest:.2f} m')
        return held

    @staticmethod
    def _retains(held) -> bool:
        """The held cushion is still in the right hand: its thumb on it against a finger or the palm. The close
        confirms the enclosure (``opposed``); while carrying, the contact normals turn with the load (the left hand's
        thumb and four fingers held the lifted edge at 89 deg), and the closed grip holds the
        edge between the thumb and the palm (the cushion hanging 0.57 m up after the walk): the contacts are
        the evidence."""
        return bool(held[HAND]['thumb'] and (held[HAND]['fingers'] or held[HAND]['palm']))

    def _held_hands(self, goals):
        """Hand goals {side: point} for the thumb tips with each hand's measured rotation, free to roll about the
        held edge (EDGE_AXES_H)."""
        return {side: (np.asarray(goals[side], float), Rotation.from_matrix(measured_point(self, side,
                       self._thumb_h[side])[1]), self._thumb_h[side], EDGE_AXES_H[side]) for side in goals}

    def _relaxed_hands(self, goals, blend):
        """As _held_hands, with each hand's rotation turned by ``blend`` (0..1) from the measured one towards the one its
        measured forearm gives with the wrist pitch and yaw at zero (the wrist's roll is the forearm's turn and stays):
        the open hand drawn back from the laid edge with its rotation held bent the wrist from about 30 to 55-63 deg,
        the reference as much (screen: after the release at most 41 deg).
        ``blend`` 0 is _held_hands itself."""
        if blend <= 0.:
            return self._held_hands(goals)
        from humanoid_newton.expert.bimanual import kinematics
        from scipy.spatial.transform import Slerp
        kin = kinematics(self)
        robot = self.robot
        joints = dict(zip(robot.names, robot.obs['body_q']))
        out = {}
        for side, point in goals.items():
            kin.set(robot.obs['floating_base_pose'], joints)
            now = Rotation.from_matrix(kin.hand_pose(side)[1])
            kin.set(None, dict(joints, **{f'{side}_wrist_pitch_joint': 0., f'{side}_wrist_yaw_joint': 0.}))
            neutral = Rotation.from_matrix(kin.hand_pose(side)[1])
            kin.set(None, joints)
            turned = Slerp([0., 1.], Rotation.concatenate([now, neutral]))([min(float(blend), 1.)])[0]
            out[side] = (np.asarray(point, float), turned, self._thumb_h[side], EDGE_AXES_H[side])
        return out

    def _lower_edge(self, band_m=.01):
        """Centre of the hanging cushion's lowest particles (within ``band_m`` of the lowest)."""
        points = self._points()
        return points[points[:, 2] <= points[:, 2].min() + band_m].mean(0)

    def _free_arm(self, lean):
        """``lean`` (a key goal) with the left arm held at its commanded joints (within FREE_LOCK_RAD, its posture
        there): the free arm stays relaxed at the side while the right hand lays the cushion."""
        from humanoid_newton.expert.bimanual import ARM_JOINTS
        names = list(self.robot.names)
        # before the first streamed motion (the crouch at the bed) the measured arm
        upper = (self._commanded_upper() if getattr(self, '_reference_body', None) is not None
                 else np.asarray(self.robot.obs['body_q'], float))
        arm = {f'{FREE}_{j}_joint': float(upper[names.index(f'{FREE}_{j}_joint')]) for j in ARM_JOINTS}
        return dict(lean, posture=dict(lean['posture'], **arm),
                    joint_min=dict(lean['joint_min'], **{n: v - FREE_LOCK_RAD for n, v in arm.items()}),
                    joint_max=dict(lean['joint_max'], **{n: v + FREE_LOCK_RAD for n, v in arm.items()}))

    def _lean(self, place):
        # waist_yaw_rad (optional): the torso turned towards the right hand by that much in the lean (negative: to the
        # right), within the lock's band around it. The head or chest camera sees the whole hand
        # while it lays the cushion; both cameras ride on the torso (turn the body or choose the stance).
        low = {k: -v for k, v in TORSO_LOCKS.items()}
        high = dict(TORSO_LOCKS, waist_pitch_joint=place['waist_pitch_max_rad'])
        if place.get('waist_yaw_rad') is not None:
            yaw, band = float(place['waist_yaw_rad']), TORSO_LOCKS['waist_yaw_joint']
            low['waist_yaw_joint'], high['waist_yaw_joint'] = yaw - band, yaw + band
        return self._free_arm(dict(
            pelvis_z=place['pelvis_z_m'], torso_pitch=place['torso_pitch_rad'], posture=self._posture(),
            joint_min=low, joint_max=high, keep_forearm=True, torso_yaw=float(place.get('waist_yaw_rad') or 0.),
            pelvis_yaw_weight=float(place.get('pelvis_yaw_weight', 3.)), pelvis_weight=float(place.get('pelvis_weight', 4.))))

    def _place(self, place):
        """The demo's laying, streamed whole-body motion with the feet planted: the right hand forward and down from
        its carry height (no raise: demo) until the hanging lower edge is over the seat's far part, down until it
        rests there (measured), then the held edge along an arc about the landed edge, back and down, so the cushion
        lies flat, patterned face up, the tied edge at the seat front."""
        record = {}
        robot = self.robot
        self._sofa_stance = self._measured_body()  # the standing body the robot rises back to after the release
        # hold_heading: every streamed solve of the place and the release keeps the heading the robot arrived with
        # (pelvis_yaw_weight: how firmly). Re-read from the measured yaw at each solve and held loosely, the far reach
        # turned the pelvis left 7-38 deg in the lay (each solve starting from the last's turn), the hand ended 0.17-0.25 m
        # right of the torso's midline and out of both cameras in 25 of 28 episodes
        self._stream_heading = robot.yaw() if place.get('hold_heading') else None
        # seat_axis_deg: the place's geometry (far point, lay arc, keep-out plane) along the seat's own axis, so a stance
        # turned off it (sofa.yaw_deg, for the hand in the cameras' view) lays the cushion square to the seat; with the
        # robot's heading a 35 deg turned stance laid it 13-17 cm off the target (L1)
        heading = math.radians(place['seat_axis_deg']) if place.get('seat_axis_deg') is not None else robot.yaw()
        forward = np.r_[heading_vector(heading)[:2], 0.]
        lateral = np.array([-forward[1], forward[0], 0.])
        up = np.array([0., 0., 1.])
        centre = np.r_[place['target_xy_m'], 0.]
        adapt = place.get('adapt')
        if adapt:
            # the target where the arrival puts the lay's comfortable reach (adapt.ahead_m before the pelvis,
            # adapt.left_m to its left), at most adapt.max_m from target_xy_m (inside the success region): the walk
            # stops 0.47-0.63 m before and 0.15-0.36 m right of the fixed target, and the far or crossed reach turned
            # the pelvis, squatted or bowed the robot until it fell
            pelvis = np.asarray(robot.pelvis_pose()[0], float)
            wanted = pelvis + adapt['ahead_m']*forward + adapt['left_m']*lateral
            shift = wanted[:2] - centre[:2]
            norm = float(np.linalg.norm(shift))
            if norm > adapt['max_m']:
                shift *= adapt['max_m']/norm
            centre[:2] += shift
            record['target_shift_m'] = shift.tolist()
        seat = place['seat_z_m'] + self.scene.soft_volume(self.config['expert']['object']).particle_radius_m
        # The shins stay knee_clear_m behind the frame's front panel; the cushion is held (the forearm keeps its turn).
        keep_out = self._sofa_keep_out(place, forward)
        lean = self._lean(place)

        def thumb():
            return measured_point(self, HAND, self._thumb_h[HAND])[0]
        # where the lower edge hangs from the thumb (measured particles)
        held = thumb()
        offset = self._lower_edge() - held
        record['hang_m'] = float(-offset[2])
        far = centre + place['far_edge_m']*forward
        # along the approach only: a cushion hanging askew moved its lowest particles sideways and the hands with
        # them (laid 15 cm off the target sideways)
        over = far - (offset @ forward)*forward + (seat + place['over_clear_m'] - offset[2])*up
        # never up from the carry (the demo lays it without raising it first), except over_raise_max_m within
        # the one reach forward: carried 0.47-0.52 m over the floor, the hanging cushion touched the seat front in the
        # reach (SONIC sank the hand 6-9 cm), was dragged 14-26 cm, lifted off again and laid.
        raise_max = float(place.get('over_raise_max_m', 0.))
        if over[2] > held[2] + raise_max:
            _notice(self, f'over pose {over[2]:.2f} m above the carried thumb {held[2]:.2f} m: kept '
                          f'{raise_max*100:.0f} cm over the carry height')
            over[2] = held[2] + raise_max
        # Within the arm's reach in the lean: SONIC's stop scatters the pelvis 12 cm along the approach, and with the
        # over pose 0.68-0.75 m before the pelvis the stretched arm sank 18 cm under the hanging cushion, the edge
        # landed during the reach and the cushion was laid folded (one dragged it 20 cm); within
        # 0.67 m every run laid it. Beyond over_reach_max_m the over pose and the far point come back together (the
        # cushion lands that much nearer the seat's front), with a notice.
        reach = float((over - robot.pelvis_pose()[0]) @ forward)
        record['reach_m'] = reach
        if reach > place['over_reach_max_m']:
            short = reach - place['over_reach_max_m']
            _notice(self, f'over pose {reach:.2f} m before the pelvis: {short*100:.0f} cm nearer, within the reach')
            over, far = over - short*forward, far - short*forward
        record['over_m'] = over.tolist()

        # The hanging cushion squared to the seat as the hand reaches over it (demo: laid straight, the tied edge along
        # the seat's front): the hand turned about the vertical by the held edge's angle off the robot's lateral. Hung
        # from one pinch, the cushion follows the grip line, which the carry arms leave 40-50 deg off the lateral; laid
        # that way it lay diagonally and a corner hung over the seat's side and pulled it off (laid 46 deg
        # off). At most place['square_max_deg'], with a notice beyond; 0: off (the 40-46 deg diagonal
        # lay is fine; a 50 deg turn with the reach right and 23 cm on swung the hand 60 cm right of the pelvis and
        # laid the cushion on its side).
        edge = self._points()[self._near_edge()][:, :2]
        axis = np.linalg.svd(edge - edge.mean(0))[2][0]
        twist = math.atan2(float(axis @ lateral[:2]), float(axis @ forward[:2])) - math.pi/2
        twist = (twist + math.pi/2) % math.pi - math.pi/2
        limit = math.radians(place['square_max_deg'])
        if not limit:
            twist = 0.
        elif abs(twist) > limit:
            _notice(self, f'held edge {math.degrees(twist):.0f} deg off the lateral: squared by {place["square_max_deg"]:.0f}')
            twist = math.copysign(limit, twist)
        record['square_deg'] = math.degrees(twist)
        squared = Rotation.from_rotvec([0., 0., -twist])*Rotation.from_matrix(measured_point(self, HAND,
                                                                                             self._thumb_h[HAND])[1])

        # closed loop on the thumb: SONIC reached short of the far over pose and the edge landed 12 cm short
        def to_over(bias, first):
            hands = {HAND: (over - bias[HAND], squared, self._thumb_h[HAND], EDGE_AXES_H[HAND])}
            if first:
                return [(place['over_s'], 'place', dict(lean, hands=hands, natural=True))]
            return [(place['correct_s'], 'place', dict(lean, hands=hands))]
        # SONIC lowers the hand about 10 cm below its reference in the lean: the carried cushion (its lower edge 9 cm
        # over the seat) landed as the reach began and was dragged over the seat. The reference starts that
        # much higher (the closed loop's first bias), so the measured hand stays at its carry height.
        record['over'], _ = self._converge(to_over, {HAND: over}, keep_out, passes=place['over_passes'],
                                           start={HAND: -place['dip_comp_m']*up})
        # then the hanging lower edge itself over the far part, closed loop on its measured particles: with the thumb
        # on its over pose the edge swung and landed 14 cm beyond it, the cushion laid over the seat's back.
        # Along the approach only, like the over pose: the edge hung 5-18 cm beyond the far point after the over pose
        # in ten runs (a steady offset), while its sideways error and a second pass's error swung +-10-22 cm with the
        # hanging cushion; chasing that moved the hand 9 cm aside and laid it 15 cm off the target.
        record['edge'] = []
        for _ in range(place['edge_passes']):
            if float(self._points()[:, 2].min()) <= seat + place['land_tol_m']:
                break  # already down on the seat: moving the hand now pushes the cushion along it
            error = ((self._lower_edge() - far) @ forward)*forward
            record['edge'].append(error.tolist())
            if float(np.linalg.norm(error)) <= place['edge_tol_m']:
                break
            self._stream([(place['correct_s'], 'place', dict(lean, hands=self._held_hands({HAND: thumb() - error})))],
                         keep_out)

        # down until the lower edge rests on the seat (its lowest particles at the seat)
        def landed(_frame):
            return float(self._points()[:, 2].min()) <= seat + place['land_tol_m']
        down = thumb() - (place['over_clear_m'] + place['press_m'])*up
        record['lower'] = self._stream([(place['lower_s'], 'place', dict(lean, hands=self._held_hands({HAND: down})))],
                                       keep_out, stop=landed, measured_arms=True)
        record['landed_lowest_z_m'] = float(self._points()[:, 2].min())
        if record['landed_lowest_z_m'] > seat + place['land_tol_m']:
            _notice(self, f'lower edge {record["landed_lowest_z_m"]:.3f} m: not down on the seat at {seat:.3f} m')
        # set down on it (its weight on the far edge): laid from a touch, it slid 15 cm back to the seat front
        set_down = (place['set_down_s'], 'place', dict(lean, hands=self._held_hands(
            {HAND: thumb() - place['set_down_m']*up}), through=True))
        record['set_down'] = None  # passed through on the way into the lay (one motion)

        # the held edge round the landed edge (hinge) to just above the seat, back towards the robot
        hinge = self._lower_edge()
        hinge = hinge + ((centre - hinge) @ lateral)*lateral  # the landed edge's middle in line with the target
        v = thumb() - hinge
        a0, b0 = float(-v @ forward), float(v @ up)  # behind and above the hinge
        r0 = math.hypot(a0, b0)
        r1 = place['lay_stretch']*r0
        t0, t1 = math.atan2(b0, a0), math.atan2(place['lay_thumb_z_m'] - hinge[2], r1)
        keys = [set_down]
        for i in range(1, place['lay_keys'] + 1):
            s = i/place['lay_keys']
            radius, angle = (1 - s)*r0 + s*r1, (1 - s)*t0 + s*t1
            point = np.r_[hinge[:2], 0.] - radius*math.cos(angle)*forward + (hinge[2] + radius*math.sin(angle))*up
            # never past the seat's front (laid from a hinge that slid back, the held edge went 5 cm over it)
            inside = (np.r_[place['front_xy_m'], 0.] @ forward + place['front_margin_m']) - point @ forward
            point = point + max(inside, 0.)*forward
            keys.append((place['lay_s']/place['lay_keys'], 'place',
                         dict(lean, hands=self._held_hands({HAND: point}), through=i < place['lay_keys'])))
        keys[-1] = (keys[-1][0], keys[-1][1], dict(keys[-1][2], through=False))
        record['lay'] = self._stream(keys, keep_out, measured_arms=True)
        # the held edge down onto the seat, closed loop on the measured thumb: in the lean SONIC held the thumb 5 cm
        # above the arc's end and the held edge hung over the seat as the hand let go. Its end is absolute:
        # lay_centre_ahead_m behind the aim (the laid centre lay 12-19 cm ahead of the thumb, mean 14, in seven runs),
        # inside the seat's front; ended relative to the landed edge, the laid centre scattered +-15 cm
        end = centre - place['lay_centre_ahead_m']*forward
        inside = (np.r_[place['front_xy_m'], 0.] @ forward + place['front_margin_m']) - end @ forward
        end = end + max(inside, 0.)*forward
        end[2] = place['lay_thumb_z_m']
        record['lay_end_m'] = end.tolist()
        # each pass a small correction of the arm it has (`steady`): re-seeded, the third pass's arm swung its elbow
        # out, the thumb ended 6.4 cm beside the end and the wrist 6 mm from the chaise's arm
        record['lay_correct'], _ = self._converge(
            lambda bias, first: [(place['correct_s'], 'place', dict(lean, hands=self._held_hands({HAND: end - bias[HAND]}),
                                                                    steady=True))],
            {HAND: end}, keep_out, passes=place['lay_passes'], measured_arms=True)
        # Still holding its edge, the laid cushion slid along the seat to the aim (a person's last adjustment before
        # letting go): its laid centre scattered about 7 cm over the runs and lay over an edge.
        record['adjust'] = []
        for _ in range(place['adjust_passes']):
            error = np.asarray(self.cushion_state()['centre_m'], float) - centre
            error[2] = 0.
            record['adjust'].append(error.tolist())
            if float(np.linalg.norm(error)) <= place['adjust_tol_m']:
                break
            self._stream([(place['adjust_s'], 'place', dict(lean, hands=self._held_hands({HAND: thumb() - error})))],
                         keep_out, measured_arms=True)
        record['laid'] = self.cushion_state()
        record['laid_thumb'] = thumb()
        return record

    def _release(self, release, place):
        """The right hand lets go of the laid edge without moving it (the edge is held up in a fold between the thumb
        behind and the fingers in front), on the body held after the lay (the right arm alone moves): the thumb opens
        alone, the fingers open with the hand still and the edge drops out of the hand, the hand slides back level until
        the thumb is out from under the edge, rises straight up lift_off_m, opens fully (verified), then goes up, back
        and out, and the robot stands with both arms relaxed at the sides, streamed; SONIC's planner holds the stand.
        Earlier orders: opened at once on the edge, the curling fingers pushed it 5.5-7.8 cm; drawn back with
        the fingers curled, they dragged it; the thumb opened alone and the hand rose, the thumb pinned
        between edge and seat lifted the edge and dragged it 14-16 cm; a closed-loop draw-back
        overshot and came forward into it."""
        record = {}
        robot = self.robot
        forward = np.r_[heading_vector(math.radians(place['seat_axis_deg']) if place.get('seat_axis_deg') is not None
                                       else robot.yaw())[:2], 0.]
        keep_out = self._sofa_keep_out(place, forward)
        lateral = np.array([-forward[1], forward[0], 0.])
        up = np.array([0., 0., 1.])
        lean = self._lean(place)
        # the body as measured after the lay, kept through the release: each step solves the right arm alone on it
        # (re-solved whole, a still hand's step moved the pelvis 5-6 cm and the hand with it). The grip
        # first holds hold_s with the arm re-anchored on the hand where it is. Left on the lay's closed-loop
        # reference (biased above the sagging hand), SONIC raised the gripping hand 4.8 cm and 5 cm aside and lifted
        # the laid edge before letting go; on the lay's reference body with the arm re-anchored, the torso
        # rose back to it and the hand 4 cm with it.
        lean = dict(lean, body=self._measured_body(), steady=True)
        hand = measured_point(self, HAND, self._thumb_h[HAND])[0]
        self._stream([(release['hold_s'], 'release', dict(lean, hands=self._held_hands({HAND: hand})))], keep_out,
                     measured_arms=True)
        # `relax`: the thumb opens alone and the held edge, laid just above the seat, drops off it onto the seat (laid
        # on the seat, the thumb was pinned between the edge and the seat and dragged it)
        robot.set_hands(right=np.asarray(release['relax'], float))
        self.control_period(_periods(self, release['relax_s']))
        # then the fingers open with the hand still and the edge, held up in a fold between the thumb and the fingers,
        # drops out of the hand (curled, the slide back lifted it 3.5 cm and dragged it 3.5 cm; opened part way
        # as the hand rose 2 cm, the fold stayed on the fingertips)
        robot.set_hands(right=np.asarray(release['unhook'], float))
        self.control_period(_periods(self, release['unhook_s']))
        # back level until the relaxed thumb's tip is thumb_out_m behind the laid edge (its nearest particles' contact),
        # in passes that only go back: a fixed 5 cm left the thumb at the edge in one of two runs and the retract lifted
        # the edge on it and carried the cushion 18 cm
        relaxed_h = grasp_thumb_tip(HAND, release['unhook'])
        volume = self.scene.soft_volume(self.config['expert']['object'])
        # The first slide goes slide_extra_m past the measured need in one slower motion; a further pass only while the
        # thumb is still more than slide_tol_m under the edge. SONIC moved the hand back about 40 % of each short pass
        # and sprang it forward at each stop: three passes read as the hand twitching on the laid cushion
        # (passes of 12.8, 8.2, 6.3 cm).
        record['slide'] = []
        for i in range(release['slide_passes']):
            points = self._points()
            edge_front = float((points[self._near_edge()] @ forward).min()) - volume.particle_radius_m
            tip = measured_point(self, HAND, relaxed_h)[0]
            back = float(tip @ forward) - (edge_front - release['thumb_out_m'])
            record['slide'].append(back)
            if back <= release['slide_tol_m'] and i:
                break
            back = max(back, release['first_back_m']) + release['slide_extra_m'] if not i else back
            hand = measured_point(self, HAND, self._thumb_h[HAND])[0]
            # slide_wrist_relax (default 0): the wrist turned that far towards neutral on each pass (_relaxed_hands)
            self._stream([(release['slide_s'] if not i else place['correct_s'], 'release', dict(
                lean, hands=self._relaxed_hands({HAND: hand + (release['first_up_m'] if not i else 0.)*up
                                                 - back*forward}, release.get('slide_wrist_relax', 0.))))],
                         keep_out, measured_arms=True)
        record['contacts_slid'] = self._hand_contacts()[HAND]
        # straight up first with the thumb still opposed, the open fingertips and thumb leaving the dropped edge (rising
        # with the thumb under the edge carried the cushion 17 cm; rising, backing and going out at once, the
        # fingertips on the edge's front dragged it 3 cm towards the robot; the thumb turning out at once
        # scooped the edge)
        hand = measured_point(self, HAND, self._thumb_h[HAND])[0]
        record['lift_off'] = self._stream([(release['lift_off_s'], 'release', dict(
            lean, hands=self._relaxed_hands({HAND: hand + release['lift_off_m']*up},
                                            release.get('lift_wrist_relax', 0.))))], keep_out, measured_arms=True)
        record['contacts_lifted'] = self._hand_contacts()[HAND]
        robot.set_hands(right=OPEN_THUMB_OPPOSED)
        # A finger on the cushion or the seat may stop a few degrees short: the hand goes on opening as it rises
        # (a notice, not a failure: one finger 0.11 rad short failed a laid cushion)
        try:
            record['opened'] = self._verify_hands(OPEN_THUMB_OPPOSED, 'open after the release', sides=(HAND,))
        except ExpertFailure as short:
            record['opened'] = None
            _notice(self, f'{short}; the hand rises opening')
        record['contacts_opened'] = self._hand_contacts()[HAND]
        # the thumb stays opposed (the real demos: thumb rotation 0 the whole episode)
        # then up, back and out to the right
        goal = (measured_point(self, HAND, self._thumb_h[HAND])[0] + np.array([0., 0., release['up_m']])
                - release['back_m']*forward - release['out_m']*lateral)
        # up to the stance it stood in before the lean, both arms relaxed at the sides (release.end_arm_left_rad and
        # its mirror), passing through the retract without stopping (one motion)
        from humanoid_newton.expert.bimanual import ARM_JOINTS, MIRROR
        from humanoid_newton.expert.whole_body import BODY_JOINTS
        root, body = self._sofa_stance
        body = body.copy()
        for j, value in zip(ARM_JOINTS, release['end_arm_left_rad']):
            body[BODY_JOINTS.index(f'left_{j}_joint')] = value
            body[BODY_JOINTS.index(f'right_{j}_joint')] = MIRROR[j]*value
        for name in ('waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint'):
            body[BODY_JOINTS.index(name)] = 0.
        if release.get('retract_relaxed'):
            # The open hand, lifted off the laid edge, goes straight to the relaxed stand in joint space (one motion
            # over retract_s + stand_s). A hand goal up, back and out first bent the wrist 46-70 deg
            # (the arm's solution for that point from the lean; turning its orientation to the relaxed hand's
            # did not help); no unnatural wrist after the release (b6's limit 41 deg).
            keys = []
            if release.get('wrist_first_s'):
                # the wrist to its relaxed angles first, the arm where it is (SONIC's decode of the whole arm swinging
                # down threw the wrist pitch to 1.2-1.5 rad on the way with the wrist and arm moving together)
                at_root, at = self._measured_body()
                wrist = at.copy()
                for j in ('wrist_roll', 'wrist_pitch', 'wrist_yaw'):
                    wrist[BODY_JOINTS.index(f'{HAND}_{j}_joint')] = body[BODY_JOINTS.index(f'{HAND}_{j}_joint')]
                keys.append((release['wrist_first_s'], 'release',
                             dict(pelvis_z=0., torso_pitch=0., hands={}, body=(at_root, wrist))))
            if release.get('mid_arm_right_rad') is not None:
                # through a folded arm (the hand before the belly) to the side: two smaller swings than one from the
                # lay's reach; SONIC threw the wrist on the one long swing
                mid = body.copy()
                for j, value in zip(ARM_JOINTS, release['mid_arm_right_rad']):
                    mid[BODY_JOINTS.index(f'{HAND}_{j}_joint')] = value
                keys.append((release['retract_s'], 'release', dict(pelvis_z=0., torso_pitch=0., hands={},
                                                                   body=(root, mid))))
                keys.append((release['stand_s'], 'release', dict(pelvis_z=0., torso_pitch=0., hands={},
                                                                 body=(root, body))))
            else:
                keys.append((release['retract_s'] + release['stand_s'], 'release',
                             dict(pelvis_z=0., torso_pitch=0., hands={}, body=(root, body))))
        else:
            keys = [(release['retract_s'], 'release', dict(lean, hands=self._held_hands({HAND: goal}), through=True)),
                    (release['stand_s'], 'release', dict(pelvis_z=0., torso_pitch=0., hands={}, body=(root, body)))]
        if release.get('planner_return_s'):
            # The open hand, lifted off the edge, back to the relaxed stand in SONIC's planner (idle): the upper body
            # follows its joint command directly, interpolated here (smoothstep, joint space), the legs stand up by the
            # planner. Streamed, SONIC's decode of the arm swinging down threw the wrist to 46-82 deg after the opening
            # (7 of 9) though the reference was smooth.
            from humanoid_newton.env.robot import UPPER_BODY
            names = list(robot.names)
            if release.get('stand_first_s'):
                # first stand up streamed with the right arm held where it is (no arm swing, so no wrist throw; the feet
                # stay planted): in the planner the stand-up snapped the torso up at 140-170 deg/s and slid both feet
                # back 9-12 cm
                # joint space: the wrist to neutral and the arm stand_first_fold of the way to the folded mid arm as the
                # body stands. Held by IK at its world orientation or turned with the torso, the wrist bent
                # 45-83 deg; with the arm joints held the hand rose with the body to 1.1 m
                _, now = self._measured_body()
                held = body.copy()
                fold = float(release.get('stand_first_fold', .5))
                mid = release.get('mid_arm_right_rad') or [0.]*len(ARM_JOINTS)
                for j, value in zip(ARM_JOINTS, mid):
                    k = BODY_JOINTS.index(f'{HAND}_{j}_joint')
                    held[k] = 0. if j.startswith('wrist') else (1. - fold)*now[k] + fold*value
                record['stand_first'] = self._stream([(release['stand_first_s'], 'release', dict(
                    pelvis_z=0., torso_pitch=0., hands={}, body=(root, held)))], keep_out, measured_arms=True)
            start = np.asarray(robot.obs['body_q'], float)[[names.index(n) for n in UPPER_BODY]]
            target = np.array([body[BODY_JOINTS.index(n)] for n in UPPER_BODY])
            robot.end_motion(upper_body=start)
            # stand_height_m: the legs rise in SONIC's stationary squat (mode 4) from the lay's pelvis height to it
            # along the same smoothstep, then idle. Idle at once, the planner snapped the torso up at 140-170 deg/s and
            # slid both feet back 9-12 cm; streamed with the arm held, the
            # hand rose to 1.1 m
            h0 = float(np.clip(robot.pelvis_pose()[0][2], .5, .8))
            h1 = release.get('stand_height_m')
            count = _periods(self, release['planner_return_s'])
            for i in range(1, count + 1):
                f = i/count
                f = f*f*(3. - 2.*f)
                if h1 is None:
                    robot.command(mode=0, facing=None, upper_body=(1. - f)*start + f*target)
                else:
                    robot.command(mode=4, facing=None, height=(1. - f)*h0 + f*float(h1),
                                  upper_body=(1. - f)*start + f*target)
                self.control_period(1)
            if h1 is not None:
                robot.command(mode=0, facing=None, upper_body=target)
            record['stand'] = dict(planner_return_s=release['planner_return_s'])
            record['contacts_after'] = self._hand_contacts()[HAND]
        else:
            record['stand'] = self._stream(keys, keep_out, measured_arms=True)
            record['contacts_after'] = self._hand_contacts()[HAND]
            robot.end_motion(upper_body=self._commanded_upper())
        self.control_period(_periods(self, release['settle_s']))
        # standing by until the laid cushion rests (the episode ends with the expert: 3.2 cm/s left at its end),
        # at most rest_wait_s
        self.stage = 'stand_by'
        for _ in range(_periods(self, release['rest_wait_s'])):
            if self._rest_and_released()[0]:
                break
            self.control_period(1)
        record['rest'] = dict(zip(('at_rest', 'max_speed_mps', 'hand_clearance_m'), self._rest_and_released()))
        self._stream_heading = None
        return record

    def _furniture_boxes(self):
        """The scene's furniture colliders (collision_usd boxes; the floor's, top below 1 cm, left out) as (centre,
        rotation, half extents) arrays, loaded once."""
        if getattr(self, '_boxes', None) is None:
            from pxr import Usd, UsdGeom
            from humanoid_newton.runtime.project_catalog import asset_file
            stage = Usd.Stage.Open(str(asset_file(f"scene:project:{self.config['scene']}",
                                                  self.scene.definition.get('collision_field', 'collision_usd'))))
            cache, centres, rots, halves = UsdGeom.XformCache(), [], [], []
            for prim in stage.Traverse():
                if prim.GetTypeName() != 'Cube':
                    continue
                m = np.array(cache.GetLocalToWorldTransform(prim)).T
                size = UsdGeom.Cube(prim).GetSizeAttr().Get() or 2.
                scale = np.linalg.norm(m[:3, :3], axis=0)
                if m[2, 3] + scale[2]*size/2 < .01:
                    continue
                centres.append(m[:3, 3])
                rots.append(m[:3, :3]/scale)
                halves.append(scale*size/2)
            self._boxes = (np.array(centres), np.array(rots), np.array(halves))
        return self._boxes

    def _foot_spheres(self):
        """Each foot's collision spheres: {foot body: (local centres (n, 3), radii (n,))} from the registered MJCF."""
        if getattr(self, '_feet_geoms', None) is None:
            import mujoco
            from humanoid_newton.runtime.project_catalog import asset_file
            profile = self.scene.profile
            m = mujoco.MjModel.from_xml_path(str(asset_file(profile['robot_asset'], profile['robot_mjcf_field'])))
            out = {}
            for foot in ('left_ankle_roll_link', 'right_ankle_roll_link'):
                body = m.body(foot).id
                geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == body and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE
                         and (m.geom_contype[g] or m.geom_conaffinity[g])]
                out[foot] = (np.array([m.geom_pos[g] for g in geoms]), np.array([m.geom_size[g][0] for g in geoms]))
            self._feet_geoms = out
        return self._feet_geoms

    def _foot_clearance(self):
        """Per foot: (the smallest gap (m) between its collision spheres and a furniture box, the unit xy direction
        away from that box), on the measured pose."""
        from humanoid_newton.expert.bimanual import kinematics
        centres, rots, halves = self._furniture_boxes()
        kin = kinematics(self)
        kin.set(self.robot.obs['floating_base_pose'], dict(zip(self.robot.names, self.robot.obs['body_q'])))
        out = {}
        for foot, (local, radii) in self._foot_spheres().items():
            p, r = kin.body_pose(foot)
            world = local @ r.T + p
            near = np.flatnonzero(np.linalg.norm(centres[:, :2] - p[:2], axis=1) < .6)
            best, away = 1., np.zeros(2)
            for k in near:
                q = (world - centres[k]) @ rots[k]
                d = np.abs(q) - halves[k]
                gap = np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0) - radii
                j = int(gap.argmin())
                if gap[j] < best:
                    closest = centres[k] + rots[k] @ np.clip(q[j], -halves[k], halves[k])
                    v = (world[j] - closest)[:2]
                    best, away = float(gap[j]), v/max(np.linalg.norm(v), 1e-9)
            out[foot] = (best, away)
        return out

    def _clear_feet(self, bed, skip=None):
        """A foot closer than bed.foot_clear_m to the furniture steps away from it (bed.foot_step_extra_m further:
        SONIC lands a streamed step short, b6) in one short streamed step on the whole-body IK (weight onto the other
        foot, the foot up foot_lift_m, over, down, weight back), arms and waist held; at most one foot per call, the
        nearer. Returns the clearances before and after and the step."""
        from humanoid_newton.expert.bimanual import MOTION_DT_S, play_reference, solve_posture, kinematics
        from humanoid_newton.expert.whole_body import BODY_JOINTS, FEET, interpolate_reference
        before = self._foot_clearance()
        record = dict(before={f: round(g, 4) for f, (g, _) in before.items()})
        foot, (gap, away) = min(((f, v) for f, v in before.items() if f != skip), key=lambda kv: kv[1][0])
        need = float(bed['foot_clear_m'])
        if gap >= need:
            return record
        robot, ik = self.robot, self._whole_body()
        names = list(robot.names)
        r0 = np.asarray(robot.obs['floating_base_pose'], float).copy()
        q0 = np.asarray(robot.obs['body_q'], float)[[names.index(n) for n in BODY_JOINTS]].copy()
        held = robot.held_command().get('upper_body')
        if held is not None:
            for name, value in zip(UPPER_BODY, held[0]):
                q0[BODY_JOINTS.index(name)] = value
        ik.set(r0, q0)
        feet = {n: ik.pose(n) for n in FEET}
        other = next(n for n in FEET if n != foot)
        move = (need - gap + float(bed.get('foot_step_extra_m', .01)))*np.r_[away, 0.]
        lift = np.array([0., 0., float(bed.get('foot_lift_m', .04))])
        lock = {n: float(q0[BODY_JOINTS.index(n)]) for n in UPPER_BODY}
        mid = np.mean([p[:2] for p, _ in feet.values()], axis=0)
        support = feet[other][0][:2]
        heading = robot.yaw()
        keys = [  # (seconds, feet goals, com xy)
            (bed.get('foot_shift_s', .4), feet, mid + .75*(support - mid)),
            (bed.get('foot_swing_s', .3), dict(feet, **{foot: (feet[foot][0] + .5*move + lift, feet[foot][1])}), mid + .75*(support - mid)),
            (bed.get('foot_swing_s', .3), dict(feet, **{foot: (feet[foot][0] + move, feet[foot][1])}), mid + .75*(support - mid)),
            (bed.get('foot_shift_s', .4), dict(feet, **{foot: (feet[foot][0] + move, feet[foot][1])}), mid + .5*move[:2]),
        ]
        roots, bodies, phases = [r0], [q0], ['adjust_feet']
        root, q = r0.copy(), q0.copy()
        for seconds, goals, com in keys:
            nr, nq, _ = solve_posture(ik, root, q, goals, pelvis_z=float(r0[2]), torso_pitch=0., hands={}, com_xy=np.asarray(com),
                                      heading=heading, posture={n: float(q0[BODY_JOINTS.index(n)]) for n in BODY_JOINTS},
                                      joint_min=lock, joint_max=lock, iterations=60)
            for rr, qq in interpolate_reference(root, nr, q, nq, max(1, int(round(seconds/MOTION_DT_S)))):
                roots.append(rr); bodies.append(qq); phases.append('adjust_feet')
            root, q = nr, nq
        play_reference(self, np.array(roots), np.array(bodies), phases, names_ik=BODY_JOINTS)
        self._reference_body, self._reference_root = np.asarray(bodies[-1], float), np.asarray(roots[-1], float)
        robot.end_motion(upper_body=self._commanded_upper())
        self.control_period(_periods(self, bed.get('foot_settle_s', .2)))
        after = self._foot_clearance()
        record.update(foot=foot, gap_m=round(gap, 4), move_m=np.round(move, 3).tolist(),
                      after={f: round(g, 4) for f, (g, _) in after.items()})
        return record

    def _posture(self, upper_body=None):
        """The streamed solve's rest posture: whole_body.SQUAT_POSTURE's legs with symmetric arms and neutral wrists
        (it decides the free roll about a held edge and the elbows' swivel), or ``upper_body`` (UPPER_BODY order)."""
        from humanoid_newton.expert.whole_body import SQUAT_POSTURE
        posture = {k: v for k, v in SQUAT_POSTURE.items() if 'shoulder' not in k and 'elbow' not in k}
        if upper_body is not None:
            posture.update({n: float(v) for n, v in zip(UPPER_BODY, upper_body)})
            return posture
        for side, sign in (('left', 1.), ('right', -1.)):
            posture.update({f'{side}_shoulder_pitch_joint': -.45, f'{side}_shoulder_roll_joint': sign*.25,
                            f'{side}_elbow_joint': .9})
            posture.update({f'{side}_wrist_{axis}_joint': 0. for axis in ('roll', 'pitch', 'yaw')})
        return posture

    # cushion state ---------------------------------------------------------------------------------------------------

    def _cushion_rest(self):
        """The cushion's rest points (world, layout pose), their centre, its patterned face's rest normal and the
        bottom layer (the lowest particle of each grid column)."""
        name = self.config['expert']['object']
        if getattr(self, '_rest', None) is None or self._rest[0] != name:
            from scipy.spatial.transform import Rotation
            volume = self.scene.soft_volume(name)
            item = next(i for i in self.scene.definition['instances'] if i['name'] == name)
            rotation = Rotation.from_euler('xyz', item['rotation_deg'], degrees=True)
            local = rotation.inv().apply(volume.points - np.asarray(item['position_m'], float))
            columns = {}
            for i, (x, y, z) in enumerate(local):
                key = (round(x, 5), round(y, 5))
                if key not in columns or z < local[columns[key], 2]:
                    columns[key] = i
            self._rest = (name, volume.points.copy(), rotation.apply([0., 0., 1.]),
                          np.array(sorted(columns.values())))
        return self._rest[1:]

    def cushion_state(self) -> dict:
        """Centre, patterned-face tilt from vertical (best-fit rotation of the particles from rest), lowest particle
        and the bottom layer's share over the chaise seat."""
        success = self.config['success']
        rest, normal_rest, bottom = self._cushion_rest()
        points = np.asarray(self.scene.soft_volume_points(self.config['expert']['object']), float)
        a, b = rest - rest.mean(0), points - points.mean(0)
        u, _, vt = np.linalg.svd(a.T @ b)
        d = np.sign(np.linalg.det(vt.T @ u.T))
        rotation = vt.T @ np.diag([1., 1., d]) @ u.T
        normal = rotation @ normal_rest
        low, high = np.asarray(success['seat_min_xy_m'], float), np.asarray(success['seat_max_xy_m'], float)
        xy = points[bottom, :2]
        on_seat = np.all((xy >= low) & (xy <= high), axis=1).mean()
        centre = points.mean(0)
        return dict(centre_m=centre.tolist(), face_tilt_deg=float(np.degrees(np.arccos(np.clip(normal[2], -1., 1.)))),
                    min_z_m=float(points[:, 2].min()), on_seat_fraction=float(on_seat),
                    target_distance_m=float(np.hypot(*(centre[:2] - np.asarray(success['target_xy_m'], float)))))

    def _hand_clearance(self, points) -> float:
        """Smallest distance from a hand or wrist link origin to a cushion particle."""
        if getattr(self, '_hand_rows', None) is None:
            self._hand_rows = [i for i, label in enumerate(self.scene.labels)
                               if '/g1/' in label and ('_hand_' in label or 'wrist' in label)]
        hands = np.asarray(self.scene.body_q(), float)[self._hand_rows, :3]
        return float(np.sqrt(((points[None, :, :] - hands[:, None, :])**2).sum(-1)).min())

    def on_period(self) -> None:
        """Track a drop to the floor (any time) and the rest/release window (particle speed, hand clearance)."""
        if getattr(self, '_tracked_episode', None) != self._episodes:
            self._tracked_episode, self._dropped, self._window = self._episodes, None, deque()
        success, scene = self.config['success'], self.scene
        name = self.config['expert']['object']
        points = np.asarray(scene.soft_volume_points(name), float)
        volume = scene.soft_volume(name)
        speed = float(np.linalg.norm(np.asarray(scene.host('particle_qd'))[volume.start:volume.stop], axis=1).max())
        if self._dropped is None and points[:, 2].min() < float(success['floor_z_m']):
            self._dropped = scene.sim_time_s
            if getattr(self, '_expert_playing', False):  # the expert fails at once (a drop is a failure)
                raise ExpertFailure(f'cushion dropped to the floor at {scene.sim_time_s:.2f} s')
        if getattr(self, '_expert_playing', False) and (not np.isfinite(points).all() or np.linalg.norm(
                points - np.asarray(self.robot.pelvis_pose()[0], float), axis=1).max() > 3.):
            raise ExpertFailure(f'cushion simulation diverged at {scene.sim_time_s:.2f} s')
        window = self._window
        window.append((scene.sim_time_s, speed, self._hand_clearance(points)))
        while window and window[0][0] < scene.sim_time_s - float(success['rest_window_s']) - 1e-9:
            window.popleft()

    def _rest_and_released(self) -> tuple:
        success = self.config['success']
        window = getattr(self, '_window', None) or ()
        span = window[-1][0] - window[0][0] if window else 0.
        speed = max((w[1] for w in window), default=float('inf'))
        clearance = min((w[2] for w in window), default=0.)
        held = (span >= float(success['rest_window_s']) - CONTROL_STEPS*self.scene.dt_s - 1e-9
                and speed < float(success['rest_speed_mps']) and clearance >= float(success['release_clearance_m']))
        return held, speed, clearance

    # reward ----------------------------------------------------------------------------------------------------------

    def run_reward(self) -> bool:
        success, reward = self.config['success'], self.reward
        state = self.cushion_state()
        resting, speed, clearance = self._rest_and_released()
        dropped = getattr(self, '_dropped', None)
        return reward.check([
            reward.custom('cushion_on_seat', state['on_seat_fraction'] >= float(success['on_seat_fraction']),
                          fraction=state['on_seat_fraction']),
            reward.custom('cushion_at_target', state['target_distance_m'] <= float(success['target_radius_m']),
                          distance_m=state['target_distance_m'], centre_m=state['centre_m']),
            reward.custom('cushion_face_up', state['face_tilt_deg'] <= float(success['face_up_max_deg']),
                          tilt_deg=state['face_tilt_deg']),
            reward.custom('cushion_never_on_floor', dropped is None, first_floor_s=dropped),
            reward.custom('cushion_at_rest_released', resting, max_speed_mps=speed, hand_clearance_m=clearance),
            reward.standing()])

    def get_score(self) -> float:
        """50: the cushion on the chaise seat, face up, never on the floor; 100: also placed, at rest, released,
        robot standing."""
        success, reward = self.config['success'], self.reward
        state = self.cushion_state()
        resting, _, _ = self._rest_and_released()
        on_seat = reward.custom('cushion_on_seat', state['on_seat_fraction'] >= float(success['on_seat_fraction']))
        face_up = reward.custom('cushion_face_up', state['face_tilt_deg'] <= float(success['face_up_max_deg']))
        clean = reward.custom('cushion_never_on_floor', getattr(self, '_dropped', None) is None)
        placed = reward.custom('cushion_at_target', state['target_distance_m'] <= float(success['target_radius_m']))
        return reward.score([(50., [on_seat, face_up, clean]),
                             (100., [on_seat, face_up, clean, placed, resting, reward.standing()])])

    def task_state(self) -> dict:
        return dict(cushion=self.cushion_state())
