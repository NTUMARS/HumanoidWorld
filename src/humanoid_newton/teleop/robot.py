"""The robot state API used by SIMPLE's Pico agents, backed by Newton."""
from dataclasses import asdict, is_dataclass

import numpy as np


class NewtonTeleopRobot:
    """Mixin on the existing Newton robot; never fabricates an MjData object."""

    def reset_teleop_state(self):
        self._stabilized = False
        self._stabilize_step_count = 0

    def reset(self, **kwargs):
        super().reset(**kwargs)
        self.reset_teleop_state()

    def prepare_obs(self):
        return self._teleop_state.prepare_obs()

    @property
    def stabilized(self):
        # G1Sonic.stabilized: same threshold, access count and episode latch.
        self._stabilize_step_count += 1
        if not self._stabilized and self._stabilize_step_count >= 100:
            self._stabilized = bool(np.max(np.abs(self.prepare_obs()['floating_base_vel'])) < 1e-3)
        return self._stabilized

    @property
    def pelvis_z(self):
        return float(self.prepare_obs()['floating_base_pose'][2])

    @property
    def pelvis_vz(self):
        return float(self.prepare_obs()['floating_base_vel'][2])


def attach_robot(adapter, config, *, with_fk):
    """Retain the original robot metadata/controller definitions and identity."""
    original = adapter.robot
    cls = type('NewtonSonicTeleopRobot', (NewtonTeleopRobot, type(original)), {})
    robot = cls.__new__(cls)
    robot.__dict__.update(original.__dict__)
    robot.sonic_config = dict(config)
    robot.sim_dt = config['SIMULATE_DT']
    robot.reward_dt = config.get('REWARD_DT', .02)
    robot.image_dt = config.get('IMAGE_DT', 1 / 30)
    robot.viewer_dt = config.get('VIEWER_DT', .02)
    robot.elastic_band = None
    robot.use_floating_root_link = True
    robot.reset_teleop_state()
    if with_fk:
        from gear_sonic.data.robot_model.instantiation.g1 import instantiate_g1_robot_model
        robot.sonic_robot_model = instantiate_g1_robot_model()
    adapter.robot = adapter.task.robot = robot
    return robot


def trace_value(value):
    """Serialize DDS motor commands as well as ordinary Newton trace values."""
    if hasattr(value, 'tolist'):
        return value.tolist()
    if is_dataclass(value):
        return asdict(value)
    if hasattr(value, 'motor_cmd'):
        return {'motor_cmd': [trace_value(motor) for motor in value.motor_cmd]}
    fields = ('q', 'dq', 'kp', 'kd', 'tau')
    if all(hasattr(value, field) for field in fields):
        return {field: float(getattr(value, field)) for field in fields}
    raise TypeError(f'Unserializable teleoperation trace value: {type(value)}')
