"""Standing starts for the A11 and A12 cases without a recorded start (``"start": "live"`` in cases.json).

The robot is placed at the case's layout and SONIC holds the standing pose until the gate below passes. The gates follow
the ones used to record the published starts. A layout that never passes raises: the case is an infrastructure error,
never a policy failure. ``check_starts.py`` finds such layouts before an evaluation.
"""
import math

import numpy as np

A11_STILL_S = 5.0  # the A11 task configuration's episode.stable_start_s
A12_STILL_PERIODS = 10  # 0.2 s
A12_LIMITS = dict(tilt_deg=10., base_speed_m_s=.04, base_angular_speed_rad_s=.08, max_leg_waist_speed_rad_s=.15,
                  max_arm_error_deg=7., max_arm_speed_deg_s=10.)
A12_PARCEL_SLIP_M = .005  # over the still window, relative to the pelvis


def is_live(case):
    return case.get('start') == 'live'


def record(env):
    """The ``start`` entry of policy_result.json."""
    return dict(source='live', settle_s=env.episode['settle_s'], physics_step=env.scene.physics_step,
                sonic_history='live_settle')


def check_record(start, case):
    """Whether a result's ``start`` entry is the one this case must have."""
    if start.get('sonic_history') != 'live_settle':
        return False
    if is_live(case):
        return start.get('source') == 'live' and start.get('settle_s', 0) > 0
    return 'source' not in start and start.get('max_restored_state_error') == 0


def _tilt_deg(env):
    from humanoid_newton.env.task_env import tilt_of_wxyz

    return math.degrees(tilt_of_wxyz(env.robot.obs['floating_base_pose'][3:7]))


def a11_class(base):
    """A11: both feet planted and the base still for five consecutive seconds."""
    class LiveStart(base):
        def _settle_episode(self, start_yaw, resolved):
            from humanoid_newton.env.robot import CONTROL_STEPS, heading_vector
            from humanoid_newton.env.task_env import RESET_MAX_S, STILL_SPEED_M_S, STILL_YAW_RATE

            robot, scene = self.robot, self.scene
            robot.reseed()
            robot.command(mode=0, facing=heading_vector(start_yaw), upper_body=self.start_upper_body())
            robot.set_hands(*self.start_hands())
            period_s = CONTROL_STEPS * scene.dt_s
            needed = math.ceil(A11_STILL_S / period_s - 1e-9)
            lowest = self.config['qa']['min_pelvis_z_m']
            ground = float((scene.definition.get('robot_initial_pose') or {}).get('ground_height_m', 0.))
            still = 0
            for i in range(math.ceil((RESET_MAX_S + A11_STILL_S) / period_s)):
                self.control_period()
                velocity = robot.base_velocity()
                standing = robot.obs['floating_base_pose'][2] - ground >= lowest and _tilt_deg(self) <= 10.
                calm = (np.linalg.norm(velocity[:3]) < STILL_SPEED_M_S
                        and np.linalg.norm(velocity[3:]) < STILL_YAW_RATE)
                still = still + 1 if standing and calm else 0
                if still >= needed:
                    return (i + 1) * period_s
            raise RuntimeError(f'No stable start: the robot did not stand still for {A11_STILL_S:g} s')

    return LiveStart


def within_a12_limits(sample):
    return bool(sample['both_feet'] and sample['parcel_held'] and all(sample[k] <= v for k, v in A12_LIMITS.items()))


def a12_settle(env):
    """A12: ten consecutive still control periods with the parcel held and not slipping. Returns the settle time."""
    from humanoid_newton.env.robot import CONTROL_STEPS, UPPER_BODY
    from humanoid_newton.env.task_env import RESET_MAX_S

    robot, scene = env.robot, env.scene
    upper = [robot.names.index(name) for name in UPPER_BODY]
    arms = upper[3:]  # UPPER_BODY starts with the three waist joints
    legs_waist = [i for i in range(len(robot.names)) if i not in arms]
    period_s = CONTROL_STEPS * scene.dt_s
    robot.initial_commands_locked = True
    window, sample = [], None
    for i in range(round(RESET_MAX_S / period_s)):
        env.control_period()
        reading = env._measure(scene.body_q())
        velocity, speed = robot.base_velocity(), robot.obs['body_dq']
        pelvis, parcel = scene.body_q()[scene.robot_root], scene.body_q()[env.parcel]
        sample = dict(
            step=(i + 1) * CONTROL_STEPS, tilt_deg=_tilt_deg(env),
            base_speed_m_s=float(np.linalg.norm(velocity[:3])),
            base_angular_speed_rad_s=float(np.linalg.norm(velocity[3:])),
            max_leg_waist_speed_rad_s=float(np.abs(speed[legs_waist]).max()),
            max_arm_error_deg=float(np.degrees(np.abs(robot.obs['body_q'][arms] - env.carry_target[3:])).max()),
            max_arm_speed_deg_s=float(np.degrees(np.abs(speed[arms])).max()),
            both_feet=len(reading['feet_on_floor']) == 2,
            parcel_held=bool(reading['hands_in_contact']),
            parcel_in_pelvis_m=_relative(pelvis, parcel).tolist())
        if reading['scene_contact_shapes']:
            raise RuntimeError(f"No stable start: contact with {reading['scene_contact_shapes']}")
        window = [*window, sample][-A12_STILL_PERIODS:] if within_a12_limits(sample) else []
        if len(window) == A12_STILL_PERIODS:
            places = np.array([row['parcel_in_pelvis_m'] for row in window])
            if np.linalg.norm(places - places[0], axis=1).max() <= A12_PARCEL_SLIP_M:
                env.ready_samples = window[-5:]
                return (i + 1) * period_s
    raise RuntimeError(f'No stable start: the loaded robot did not stand still. Last sample: {sample}')


def _relative(frame, body):
    """``body``'s position in ``frame``. Rows are Newton's [x, y, z, qx, qy, qz, qw]."""
    from scipy.spatial.transform import Rotation

    return Rotation.from_quat(frame[3:7]).inv().apply(np.asarray(body[:3]) - np.asarray(frame[:3]))
