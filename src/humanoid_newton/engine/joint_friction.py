"""Velocity-dependent joint friction, following Unitree's actuator reference.

Applied as an internal torque couple each physics substep, after motor clipping.
The selected joints' native friction and passive damping are replaced, not added.
Controller derivative gains, armature, limits and unselected hand joints are intact.
"""
import json
import math
from pathlib import Path

import numpy as np
import warp as wp


def load_joint_friction(path):
    """Resolve the registered profile to joint names and SI (Fs, Fd, Va) tuples."""
    data = json.loads(Path(path).read_text())
    if data.get('schema_version') != 1 or data.get('model') != 'unitree_tanh_viscous':
        raise ValueError('Expected version 1 Unitree tanh/viscous joint friction')
    motors, groups = data['motors'], data['joint_groups']
    result = {}
    for group in groups:
        motor = motors[group['motor']]
        fs, fd, va = (motor[key] for key in ('dry_friction_nm', 'viscous_damping_nm_s_per_rad',
                                            'activation_velocity_rad_s'))
        count = group['equivalent_motor_count']
        if (any(type(v) not in (int, float) or not math.isfinite(v) for v in (fs, fd, va))
                or min(fs, fd) < 0 or va <= 0 or type(count) is not int or count <= 0):
            raise ValueError(f'Invalid joint friction parameters: {group}')
        if not isinstance(group['joints'], list) or not group['joints']:
            raise ValueError('Joint friction groups must name their joints')
        for name in group['joints']:
            if not isinstance(name, str) or not name or name in result or '/' in name:
                raise ValueError(f'Invalid or duplicate friction joint: {name}')
            result[name] = (count * fs, count * fd, va)
    if len(result) != 29:
        raise ValueError('The G1 friction profile must cover exactly 29 body joints')
    return result


def joint_friction_application(path):
    """How the profile is simulated: 'explicit_tanh' (the reference tanh/viscous couple, JointFriction, default) or
    'mujoco_native' (dry friction as MuJoCo's frictionloss and viscous damping added to the joint damping, solved
    implicitly by the constraint solver)."""
    mode = json.loads(Path(path).read_text()).get('application', 'explicit_tanh')
    if mode not in ('explicit_tanh', 'mujoco_native'):
        raise ValueError(f'Invalid joint friction application: {mode!r}')
    return mode


def applied_joint_friction(path):
    """The profile as simulated: the reference values times the profile's ``scale`` (default 1). Scale 0 returns {}:
    no friction couples, the MJCF's native joint friction and damping stay (the full reference values keep SONIC
    from standing still or stopping, so the registered profile ships with scale 0 until a real-robot fit)."""
    scale = json.loads(Path(path).read_text()).get('scale', 1.)
    if type(scale) not in (int, float) or not math.isfinite(scale) or scale < 0:
        raise ValueError(f'Invalid joint friction scale: {scale!r}')
    if scale == 0:
        return {}
    return {name: (fs * scale, fd * scale, va) for name, (fs, fd, va) in load_joint_friction(path).items()}


def friction_torque(velocity, dry_friction_nm, viscous_damping_nm_s_per_rad, activation_velocity_rad_s):
    """Reference equation; zero at rest and dissipative for either velocity sign."""
    return (-dry_friction_nm * math.tanh(velocity / activation_velocity_rad_s)
            - viscous_damping_nm_s_per_rad * velocity)


@wp.kernel
def _apply_joint_friction(
    joint_ids: wp.array(dtype=wp.int32),
    params: wp.array2d(dtype=wp.float32),
    qd_start: wp.array(dtype=wp.int32),
    parents: wp.array(dtype=wp.int32),
    children: wp.array(dtype=wp.int32),
    joint_x_p: wp.array(dtype=wp.transform),
    axes: wp.array(dtype=wp.vec3),
    body_q: wp.array(dtype=wp.transform),
    joint_qd: wp.array(dtype=wp.float32),
    body_f: wp.array(dtype=wp.spatial_vector),
):
    i = wp.tid()
    joint = joint_ids[i]
    dof = qd_start[joint]
    velocity = joint_qd[dof]
    torque = -params[i, 0] * wp.tanh(velocity / params[i, 2]) - params[i, 1] * velocity
    parent = parents[joint]
    # The axis follows the current parent pose, including a floating/turning base.
    frame = joint_x_p[joint]
    if parent >= 0:
        frame = wp.transform_multiply(body_q[parent], frame)
    couple = torque * wp.transform_vector(frame, axes[dof])
    wp.atomic_add(body_f, children[joint], wp.spatial_vector(wp.vec3(0.0), couple))
    if parent >= 0:
        wp.atomic_add(body_f, parent, wp.spatial_vector(wp.vec3(0.0), -couple))


class JointFriction:
    """Capture-safe callback over the manager's current state; no cached velocities.

    Construct before SolverMuJoCo exports the model, register before graph capture.
    Stateless across episode resets and compatible with double-buffered states.
    """

    def __init__(self, model, specs):
        from newton import JointType

        labels = model.joint_label
        starts = model.joint_qd_start.numpy()
        kinds = model.joint_type.numpy()
        joints, parameters = [], []
        for spec in specs:
            path = spec['joint_path']
            if labels.count(path) != 1:
                raise ValueError(f'Friction joint must resolve exactly once: {path}')
            joint = labels.index(path)
            if kinds[joint] != JointType.REVOLUTE or starts[joint + 1] - starts[joint] != 1:
                raise ValueError(f'Friction requires a single hinge: {path}')
            values = spec['parameters']
            if (len(values) != 3 or not np.isfinite(values).all()
                    or min(values[:2]) < 0 or values[2] <= 0 or joint in joints):
                raise ValueError(f'Invalid or duplicate joint friction spec: {spec}')
            joints.append(joint)
            parameters.append(values)
        self.model = model
        self.count = len(joints)
        self.joint_ids = wp.array(joints, dtype=wp.int32, device=model.device)
        self.params = wp.array(np.asarray(parameters, dtype=np.float32).reshape(-1, 3),
                               dtype=wp.float32, device=model.device)
        # Replace only the selected passive terms. Do not alter servo kd or hand dynamics.
        for field in ('joint_friction', 'joint_damping'):
            array = getattr(model, field)
            values = array.numpy()
            values[[int(starts[j]) for j in joints]] = 0.0
            array.assign(values)

    def apply(self, state):
        if self.count:
            m = self.model
            wp.launch(_apply_joint_friction, dim=self.count, device=m.device,
                      inputs=[self.joint_ids, self.params, m.joint_qd_start, m.joint_parent, m.joint_child,
                              m.joint_X_p, m.joint_axis, state.body_q, state.joint_qd], outputs=[state.body_f])
