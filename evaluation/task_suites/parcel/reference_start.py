"""Restore the native parcel start using the A3/A7 snapshot layout."""

from collections import deque
import json

import numpy as np

from ..a7.deterministic_start import transfer_observation_buffers
from ..a7.training_start_snapshot import restore_boundary


def restore_start(env, source, output):
    from humanoid_newton.collect.recorder import dumps_line

    scene, robot = env.scene, env.robot
    report = json.loads((source / 'start.json').read_text())
    reference = json.loads((source / 'hands_at_start.json').read_text())
    if json.loads(dumps_line(env.episode['randomization'])) != report['randomization']['randomization']:
        raise ValueError('Cannot restore the snapshot into a different randomized layout')
    step_difference = robot.lockstep_step - reference['lockstep_step']
    time_difference = step_difference * scene.dt_s
    restore_boundary(source, robot.view, scene)
    scene.manager.get_control().mujoco.ctrl.assign(np.load(source / 'native_ctrl.npy', allow_pickle=False))
    transfer_observation_buffers(output, robot.view.solver, source)
    robot.obs = robot.view.prepare_obs()
    actuator = reference['actuator']
    for key in ('speed_per_s', '_position', 'last_command', '_target'):
        if actuator[key] is not None:
            actuator[key] = np.asarray(actuator[key], dtype=float)
    actuator['_pending'] = deque(
        (t + time_difference, np.asarray(x, dtype=float)) for t, x in actuator['_pending']
    )
    if actuator.get('_time') is not None:
        actuator['_time'] += time_difference
    vars(robot._actuator).update(actuator)
    drive = reference['drive']
    vars(robot._drive).update(
        _time=drive['_time'] + time_difference if drive['_time'] is not None else None,
        offset={side: np.asarray(values) for side, values in drive['offset'].items()},
    )
    robot._hand_cmd = {side: np.asarray(values) for side, values in reference['hand_command'].items()}
    robot._hand_goal = {side: np.asarray(values) for side, values in reference['hand_goal'].items()}
    time, hands = reference['hand_sensor']
    robot._hand_state = (time + time_difference, {side: np.asarray(values) for side, values in hands.items()})
    actual = dict(
        base_pose=robot.obs['floating_base_pose'],
        base_velocity=robot.base_velocity(),
        body_q=robot.obs['body_q'],
        body_dq=robot.obs['body_dq'],
        initial_joint_q=scene.host('joint_q'),
        initial_joint_qd=scene.host('joint_qd'),
    )
    for key, value in actual.items():
        np.testing.assert_array_equal(report[key], value, err_msg=f'Restored {key} differs from snapshot')
    for side, value in robot.hand_state().items():
        np.testing.assert_array_equal(report['hands'][side], value)
    return dict(
        physics_step=scene.physics_step,
        lockstep_step_difference=step_difference,
        max_restored_state_error=0.0,
        sonic_history_restored=False,
    )
