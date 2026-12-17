"""Executable high-level hybrid commands, distinct from incomplete SONIC tokens.

The registered controllers recompute gravity, friction and sole support from live
measurements. No expert phase, source row, object pose or success label is a
policy input. The fixed A26 controller has no contact-force or inertia inputs.
"""
import json
import numpy as np

NAME = 'a26_g1_hybrid78_v1'
ACTION_DIM = 78
GROUPS = dict(planner=(0, 7), upper_position=(7, 24), upper_velocity=(24, 41),
              hands=(41, 53), stance_enabled=(53, 54), stance_root=(54, 61),
              stance_joints=(61, 76), reference_modes=(76, 78))


def action_from_packet(row, body_names, stance_nominal=None):
    planner = row['planner_command']
    assert planner['coordinate_frame'] == 'world'
    assert planner['upper_body'] is not None
    assert not row.get('arm_contact_force_reference')
    assert all(abs(v.get('ddq', 0.)) < 1e-10 for v in row['arm_reference_applied'].values())
    upper = np.asarray(planner['upper_body'], float)
    assert upper.shape == (2, 17)
    stance = row.get('stance_reference_target')
    nominal = np.zeros(15)
    root = np.array([0., 0., 0., 1., 0., 0., 0.])
    if stance is not None:
        if tuple(stance['support_feet']) != ('left', 'right') or stance['scope'] != 'full':
            raise ValueError(f'Unsupported stance support/scope: {stance!r}')
        assert not stance['measured_contact_loads']
        root = np.asarray(stance['root_wxyz'], float)
        applied = row['stance_reference_applied']
        if applied is None:
            # The support solver explicitly falls back to native torques when
            # infeasible; the task's frozen stance reference is still held.
            if stance_nominal is None:
                raise ValueError('Held stance target requires the episode nominal reference')
            nominal = np.asarray(stance_nominal, float)
        else:
            nominal = np.array([applied[n]['q_nominal'] for n in body_names[:15]])
            assert all(abs(applied[n]['dq']) < 1e-10 for n in body_names[:15])
            if stance_nominal is not None:
                assert np.allclose(nominal, stance_nominal, rtol=0., atol=1e-10)
    hands = np.r_[row['inspire_cmd']['left'], row['inspire_cmd']['right']]
    # A26 enables right reference friction with its stance, before finger posing.
    # Zero reference velocity naturally gives zero friction feedforward.
    result = np.r_[planner['mode'], planner['movement'], planner['facing_yaw'],
                   planner['speed'], -1. if planner['height'] is None else planner['height'],
                   upper[0], upper[1], hands, float(stance is not None), root, nominal,
                   float(stance is not None), float(stance is not None or row.get('waist_reference_applied') is not None)]
    assert result.shape == (ACTION_DIM,) and np.isfinite(result).all()
    return result


def register_baseline_contract():
    from baselines.data import Contract, CONTRACTS, _G1_STATE
    CONTRACTS[NAME] = Contract(NAME, 'g1', ('ego_view', 'chest'), _G1_STATE,
        (('action.a26_hybrid', 0, ACTION_DIM),), action_space=NAME, body_dims=29)
    return CONTRACTS[NAME]


def apply_action(env, value):
    """Apply one 20 ms row through the same reference controllers as collection."""
    from humanoid_newton.env.robot import UPPER_BODY
    value = np.asarray(value, float)
    if value.shape != (ACTION_DIM,) or not np.isfinite(value).all():
        raise ValueError('Expected one finite A26 hybrid78 command')
    robot = env.robot
    mode = int(value[0] >= .5)  # the two recorded A26 planner modes, idle/walk
    robot.command(mode=mode, movement=value[1:4], facing=[np.cos(value[4]), np.sin(value[4]), 0.],
                  speed=float(np.clip(value[5], 0., .5)),
                  height=None if value[6] < 0 else float(value[6]),
                  upper_body=value[7:24], upper_body_velocity=value[24:41])
    robot.set_hands(np.clip(value[41:47], 0., 1.), np.clip(value[47:53], 0., 1.))
    friction = value[76] >= .5
    if getattr(env, '_a26_friction', None) != friction:
        robot.set_arm_reference_friction('right' if friction else None)
        env._a26_friction = friction
    robot.set_waist_reference_pd(bool(value[77] >= .5))
    if value[53] >= .5:
        root = value[54:61].copy()
        root[3:] /= max(np.linalg.norm(root[3:]), 1e-9)
        if np.linalg.norm(root[3:]) < .9:
            raise ValueError('Predicted stance root quaternion is degenerate')
        q = np.asarray(robot.obs['body_q'], float).copy()
        for name, target in zip(UPPER_BODY, value[7:24], strict=True):
            q[robot.names.index(name)] = target
        # The stance controller owns legs AND waist. Its nominal waist must
        # take precedence over the planner's streamed upper-body waist rows.
        q[:15] = value[61:76]
        env.stance_hold = (root, q)
        env._update_stance()
    elif env.stance_hold is not None:
        env.stance_hold = None
        robot.clear_stance_reference()


def packet_from_sidecar(columns, index):
    names = ('planner_command', 'arm_reference_applied', 'stance_reference_applied',
             'stance_reference_target', 'waist_reference_applied', 'arm_contact_force_reference', 'inspire_cmd')
    return {name: json.loads(columns[f'sim.hybrid.{name}_json'][index]) for name in names}
