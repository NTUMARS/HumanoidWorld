"""a4: take the hanging garment down from the drying rack by the window; scene sharpa90_laundry_075.

Task A4 "take down the hanging garment" (HF humanoid-benchmark/task-scenes tasks.csv). Configuration
``configs/tasks/a4.yaml``; the task's page: ``evaluation/runners/task_data/a4/README.md``.

A task of its own (``class a4(TaskEnv)``, no other task's class or module behind it). This file is the task's
environment for evaluation: the episode's start and the judgement. It has no scripted expert (``play_expert`` is
TaskEnv's: not implemented), so ``hb smoke`` / ``hb collect`` do not run it; a policy is evaluated through
``python -m evaluation.task_suites.run_suite --task A4`` (runner ``evaluation/runners/a4_policy_eval.py``).

The start (``reset``): the rack with its garment and the robot placed by the seed's randomization, then the ready
posture (episode.ready_arms: both upper arms hanging, both forearms held level in front, the hands open with the
thumbs opposed), and standing until stable for episode.ready_arms.ready_stable_s (``_ready``).
The episode's clock, start poses and frames start after that.

The judgement (``run_reward``): the garment off the rack, held by the hand (success.hand), its lowest point above the
floor, the rack upright, the robot standing; the rack's displacement and turn are recorded with it.
"""
import math

import numpy as np

from humanoid_newton.env.robot import CONTROL_STEPS, UPPER_BODY, wrap_angle, yaw_of_wxyz
from humanoid_newton.env.task_env import TaskEnv
from humanoid_newton.expert.bimanual import commanded_body
from humanoid_newton.expert.grasp import object_bodies, quat_xyzw_to_rotation
from humanoid_newton.expert.hand_frames import OPEN_THUMB_OPPOSED

# Standing stable before the episode (the values task a9's reset uses): in every
# control period the thumbs' rotation, the arm joints (rad/s), the pelvis (m/s), the leg joints (rad/s) and the pelvis'
# turn (rad/s) at most these
READY_THUMB, READY_ARM_RAD_S, READY_BASE_MPS = .05, .15, .05
STILL_LEG_RAD_S, STILL_YAW_RAD_S = .25, .15
RACK = 'clothes_rack'  # the layout instance of the drying rack (the EKRAR stand)
BOTH = ('left', 'right')
ARM_JOINTS = ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw')


def _periods(env, seconds) -> int:
    """The control periods in ``seconds`` (at least one)."""
    return max(1, int(round(seconds/(CONTROL_STEPS*env.scene.dt_s))))


class GarmentView:
    """The task's garment in the garment runtime (engine/home_soft/garment.GarmentSolver), read only; ``name`` None:
    the only one."""

    def __init__(self, env, name=None):
        if env.scene.garments is None:
            raise RuntimeError('the scene has no garment (layout.add_garments)')
        self.env, self.solver = env, env.scene.garments
        self.index, self.item = env.scene.garment(name)

    def points(self) -> np.ndarray:
        """(n, 3) world particle positions now."""
        return np.asarray(self.env.scene.garment_points(self.item.name), float)

    @property
    def state(self) -> str:
        """'frozen' (not simulated until a hand comes near), 'hanging' (on its hook) or 'free'."""
        return self.solver.states[self.index]

    def held_by(self):
        """The side that holds the garment, or None: the hand whose grip pin holds it or, for a garment without the
        pin (``clamp_stall``), the hand whose squeeze carries it."""
        grip = self.solver.grip.get(self.index)
        return grip[0] if grip else self.solver.hold.get(self.index)

    def enclosed_by(self) -> set:
        """The sides whose closed hand has the cloth between thumb or palm and a finger at the runtime's latest
        check, pinned or not."""
        return set(self.solver.enclosing.get(self.index, ()))

    def pinned(self) -> int:
        """Number of particles the grip pin holds."""
        grip = self.solver.grip.get(self.index)
        return int(len(grip[1])) if grip else 0


class a4(TaskEnv):  # noqa: N801 (RoboDojo rule: class name == task id)
    # One contact read per control period, as every a4 episode and evaluation has run. Nothing of
    # the task reads self.contacts: the garment runtime reads the cloth's own contacts.
    read_contacts = True

    # the ready posture and the reset ------------------------------------------------------------------------------------

    def start_upper_body(self):
        """The ready posture (episode.ready_arms.left / right), held from the reset's settle on: UPPER_BODY order."""
        arms = self.config['episode']['ready_arms']
        q = np.zeros(len(UPPER_BODY))
        for side in BOTH:
            for joint, value in arms[side].items():
                q[UPPER_BODY.index(f'{side}_{joint}_joint')] = float(value)
        return q

    def start_hands(self):
        """Both hands open with the thumbs opposed from the reset on (the real teleop hand; tasks b6, a9)."""
        return OPEN_THUMB_OPPOSED, OPEN_THUMB_OPPOSED

    def reset(self, seed: int, levels=()) -> dict:
        """TaskEnv.reset (the robot set down at the episode's start, the scene restored, the arms brought to the ready
        posture and the thumbs opposed in its settle), then, still before the episode, standing until stable for
        episode.ready_arms.ready_stable_s (``_ready``: recorded only after 5 s of stable
        standing at the episode's pose, no command of the initialization still acting). The episode's clock, start
        poses and frames start after that; what the standing measured goes into the episode's
        randomization record (``start_standing``)."""
        obs = super().reset(seed, levels)
        self._recording = False
        try:
            self._ready_record = self._ready()
            kept = ('ready', 'stable_s', 'seconds', 'stable_breaks', 'stable_worst', 'stable_drift_m', 'stable_turn_deg')
            obs['randomization']['start_standing'] = {key: self._ready_record[key] for key in kept}
        finally:  # the episode starts here, as TaskEnv.reset ends
            self.episode['settle_s'] = float(self.episode['settle_s']) + float(self.scene.sim_time_s)
            self.scene.reset_clock()
            self.episode['start_object_pose'] = self.scene.object_pose()
            self.reward.reset()
            self._frame_index, self._next_frame_step = -1, 0
            self._recording = True
        return dict(self.get_obs(), randomization=obs['randomization'])

    def _ready(self) -> dict:
        """Standing in the ready posture until stable for episode.ready_arms.ready_stable_s without a break, at most
        ready_max_s (then a notice, and the episode starts): in every control period the thumbs opposed, the arm and
        leg joints, the pelvis and its turn slower than the READY_* / STILL_* limits. One command is sent, here,
        and nothing after it: the planner idle facing the reset's heading, the ready upper body, the opposed hands; the
        episode starts under that same command."""
        robot, names = self.robot, list(self.robot.names)
        ready = self.config['episode']['ready_arms']
        upper = self.start_upper_body()
        robot.set_hands(left=OPEN_THUMB_OPPOSED, right=OPEN_THUMB_OPPOSED)
        robot.command(mode=0, upper_body=upper, upper_body_velocity=np.zeros(len(upper)))  # the reset's facing kept
        arm_rows = [names.index(f'{side}_{joint}_joint') for side in BOTH for joint in ARM_JOINTS]
        leg_rows = [i for i, name in enumerate(names) if any(part in name for part in ('hip_', 'knee', 'ankle_'))]
        needed = max(_periods(self, float(ready['ready_stable_s'])), 1)
        t0, stable, breaks, start = self.scene.sim_time_s, 0, 0, None
        worst = dict(arm_rate_rad_s=0., leg_rate_rad_s=0., pelvis_mps=0., yaw_rate_rad_s=0.)  # over the stable time
        thumbs = arm_rate = leg_rate = speed = turn = math.inf
        for _ in range(_periods(self, float(ready['ready_max_s']))):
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
                             pelvis_mps=max(worst['pelvis_mps'], speed), yaw_rate_rad_s=max(worst['yaw_rate_rad_s'], turn))
            else:
                breaks += stable > 0
                stable = 0
            if stable >= needed:
                break
        period_s = CONTROL_STEPS*self.scene.dt_s
        if stable < needed:
            self._notice(f'not standing stable for {ready["ready_stable_s"]} s within {ready["ready_max_s"]} s of the '
                         f'reset (stable for the last {stable*period_s:.2f} s: thumb rotation {thumbs:.2f}, arms '
                         f'{arm_rate:.2f} rad/s, legs {leg_rate:.2f} rad/s, pelvis {speed:.2f} m/s, turn {turn:.2f} '
                         f'rad/s); the episode starts')
        pose = np.asarray(robot.obs['floating_base_pose'], float)
        drift = pose[:2] - start[:2] if start is not None else np.zeros(2)
        turned = wrap_angle(yaw_of_wxyz(pose[3:7]) - yaw_of_wxyz(start[3:7])) if start is not None else 0.
        measured = np.asarray(robot.obs['body_q'], float)
        return dict(seconds=float(self.scene.sim_time_s - t0), ready=stable >= needed, stable_s=float(stable*period_s),
                    stable_breaks=int(breaks), thumb_rotation=thumbs, arm_rate_rad_s=arm_rate,
                    arm_error_rad=float(np.abs(measured[arm_rows] - commanded_body(self)[arm_rows]).max()),
                    stable_worst=worst, stable_drift_m=float(np.linalg.norm(drift)),
                    stable_turn_deg=float(math.degrees(turned)))

    def _notice(self, text) -> None:
        self.notices.append(text)
        print('NOTICE', text, flush=True)

    # state -------------------------------------------------------------------------------------------------------------

    def _garment_state(self) -> dict:
        """The garment's runtime state (frozen / hanging / free), the hand whose grip holds it, the particles held, its
        lowest and highest point above the floor."""
        try:
            garment = GarmentView(self)
            points = garment.points()
            return dict(state=garment.state, held_by=garment.held_by(), pinned=garment.pinned(),
                        lowest_m=float(points[:, 2].min()), highest_m=float(points[:, 2].max()))
        except Exception as error:  # noqa: BLE001 (evidence only)
            return dict(error=str(error))

    def _rack_state(self) -> dict:
        """The rack's tilt (its upright axis from the vertical, deg), its horizontal displacement and its turn about the
        vertical since the episode's start."""
        try:
            q = np.asarray(self.scene.body_q()[object_bodies(self, RACK)[0]], float)
            rot = quat_xyzw_to_rotation(q[3:7])
            out = dict(tilt_deg=math.degrees(math.acos(float(np.clip(rot[2, 2], -1., 1.)))), moved_m=0., turned_deg=0.)
            label = next((k for k in (getattr(self, 'episode', None) or {}).get('start_object_pose', {})
                          if k.endswith(f'/{RACK}/EKRAR') or f'/{RACK}/' in f'/{k}'), None)
            if label is not None:
                start = np.asarray(self.episode['start_object_pose'][label], float)  # x y z qw qx qy qz
                start_rot = quat_xyzw_to_rotation(np.r_[start[4:7], start[3]])
                out['moved_m'] = float(np.linalg.norm(q[:2] - start[:2]))
                out['turned_deg'] = math.degrees(math.atan2(rot[1, 0], rot[0, 0])
                                                 - math.atan2(start_rot[1, 0], start_rot[0, 0]))
                out['turned_deg'] = (out['turned_deg'] + 180.) % 360. - 180.
            return out
        except Exception as error:  # noqa: BLE001 (evidence only)
            return dict(error=str(error))

    # judgement ---------------------------------------------------------------------------------------------------------

    def _checks(self):
        success, reward = self.config['success'], self.reward
        side = success['hand']
        garment, rack = self._garment_state(), self._rack_state()
        off = reward.custom('garment_off_rack', garment.get('state') == 'free', state=garment.get('state'))
        held = reward.custom('garment_in_hand', garment.get('held_by') == side, held_by=garment.get('held_by'),
                             pinned=garment.get('pinned'))
        clear = reward.custom('garment_off_floor', garment.get('lowest_m', -1.) >= success['garment_floor_clear_m'],
                              lowest_m=garment.get('lowest_m'))
        upright = reward.custom('rack_upright', rack.get('tilt_deg', 180.) <= success['rack_tilt_max_deg'], **rack)
        return off, held, clear, upright, reward.standing()

    def run_reward(self) -> bool:
        """The garment off the rack (its top has left the hook's branch), held in the hand (the hand's grip holds it),
        its lowest point success.garment_floor_clear_m above the floor; the rack within success.rack_tilt_max_deg of
        upright; the robot standing."""
        return self.reward.check(list(self._checks()))

    def get_score(self) -> float:
        """40: the garment off the rack; 70: also in the hand and off the floor; 100: everything run_reward asks."""
        off, held, clear, upright, standing = self._checks()
        return self.reward.score([(40., [off]), (70., [off, held, clear]), (100., [off, held, clear, upright, standing])])
