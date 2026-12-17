"""Apply a scene-authored robot root pose before controller initialization."""
import math


def validate_root_pose(pose):
    """Validate world metres and extrinsic XYZ Euler degrees, not joint targets."""
    for key in ('position', 'rotation_deg'):
        values = pose[key]
        if (len(values) != 3 or any(type(x) not in (int, float)
                                  or not math.isfinite(x) for x in values)):
            raise ValueError(f'Invalid root pose {key}')
    if any(abs(x) > 100 for x in pose['position']):
        raise ValueError('Root position exceeds the supported 100 metre range')


def validate_initial_pose(pose):
    validate_root_pose(pose)
    ground_height = pose.get('ground_height_m', 0.)
    if (type(ground_height) not in (int, float) or not math.isfinite(ground_height)
            or abs(ground_height) > 100):
        raise ValueError('Invalid initial robot ground height')
    if pose['position'][2] - ground_height < .25:
        raise ValueError('Invalid initial robot pelvis position')


def apply_initial_pose(manager, pose, body_name='/World/envs/env_0/g1/pelvis'):
    """Apply the robot-specific height guard before setting a free root pose."""
    validate_initial_pose(pose)
    apply_free_root_pose(manager, pose, body_name=body_name)


def apply_free_root_pose(manager, pose, *, body_name):
    """Set both state buffers coherently; preserve all non-root joint positions.

    Caller must own physics and pause stepping, recording and control first.
    Clears all velocities/forces because it establishes a new static pose.
    This does not validate balance or collision clearance at the requested pose.
    """
    import newton
    import numpy as np
    import warp as wp
    from scipy.spatial.transform import Rotation

    validate_root_pose(pose)
    model = manager.get_model()
    matches = [i for i, name in enumerate(model.body_label) if name == body_name]
    if len(matches) != 1:
        raise ValueError(f'Expected one exact root body: {body_name}')
    joints = np.flatnonzero((model.joint_child.numpy() == matches[0])
                           & (model.joint_parent.numpy() == -1))
    if len(joints) != 1 or model.joint_type.numpy()[joints[0]] != newton.JointType.FREE:
        raise ValueError('Root pose editing requires a world-parent free joint')
    joint = int(joints[0])
    desired = wp.transform(pose['position'], Rotation.from_euler(
        'xyz', pose['rotation_deg'], degrees=True).as_quat())
    parent = model.joint_X_p.numpy()[joint]
    child = model.joint_X_c.numpy()[joint]
    relative = wp.transform_multiply(wp.transform_multiply(
        wp.transform_inverse(wp.transform(parent[:3], parent[3:])), desired),
        wp.transform(child[:3], child[3:]))
    wp.synchronize()
    q = manager.get_state_0().joint_q.numpy().copy()
    start = int(model.joint_q_start.numpy()[joint])
    q[start:start + 7] = [*wp.transform_get_translation(relative),
                        *wp.transform_get_rotation(relative)]
    for state in (manager.get_state_0(), manager.get_state_1()):
        state.joint_q.assign(q)
        state.joint_qd.zero_()
        state.clear_forces()
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    wp.synchronize()
