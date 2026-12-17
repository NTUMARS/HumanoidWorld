"""Simulation-side execution of joint PD commands: per-joint factors on the commanded kp and kd.

The simulation executes SONIC's LowCmd as Unitree documents PR mode, tau + kp (q* - q) + kd (dq* - dq) on serial
joints. An actuator execution model multiplies the PD part for named body joints when the simulation executes the
command, for an actuator shown to execute it differently; the command itself (and everything SONIC sees of it) is
unchanged, and nothing here reaches the robot or the controller binary. To launch SONIC as a robot started with gain
flags, use ``sonic_motor_gain_scales`` (teleop/sonic_agent_process.py; SONIC v1.1 launches with NVIDIA's tuning by
default) instead: that changes the command, as on the robot.

Off unless a physics profile or a run names one, as ``physics['actuator_execution']``:
``{'name': str, 'joints': {joint: {'kp': factor, 'kd': factor}}, 'source': str (optional)}``. Hand joints are not
body joints and are refused.
"""
import math

from humanoid_newton.teleop.tracking_protocol import G1_JOINT_NAMES


def resolve_actuator_execution(spec) -> dict[str, tuple[float, float]]:
    """Validated ``{joint: (kp_factor, kd_factor)}`` for a ``physics['actuator_execution']`` value; ``{}`` for None."""
    if spec is None:
        return {}
    if (not isinstance(spec, dict) or set(spec) - {'name', 'joints', 'source'}
            or not isinstance(spec.get('name'), str) or not spec['name']):
        raise ValueError('actuator_execution must be {name, joints[, source]} with a non-empty name')
    joints = spec.get('joints')
    if not isinstance(joints, dict) or not joints:
        raise ValueError('actuator_execution needs at least one joint')
    factors = {}
    for joint, gains in joints.items():
        if joint not in G1_JOINT_NAMES:
            raise ValueError(f'actuator_execution: {joint!r} is not one of the 29 G1 body joints')
        if not isinstance(gains, dict) or set(gains) != {'kp', 'kd'}:
            raise ValueError(f'actuator_execution: {joint} needs exactly kp and kd factors')
        for key in ('kp', 'kd'):
            value = gains[key]
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'actuator_execution: {joint} {key} factor must be a finite positive number')
        factors[joint] = (float(gains['kp']), float(gains['kd']))
    return factors
